"""Chunked LM-head + categorical log-probability computation for 32K sequences.

Avoids materializing the full [response_len, vocab_size] logits tensor (~9.1 GiB
BF16 forward + ~9.1 GiB BF16 backward at 32K x 151,936). Captures final RMSNorm
hidden states via a standard PyTorch forward hook while passing an empty
logits_to_keep slice to the model, then computes lm_head matmul and exact FP32
log-softmax in token chunks. Uses only public PyTorch APIs (no method patching).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


class ChunkedLinearTokenLogProbs(torch.autograd.Function):
    """Memory-bounded linear projection + per-token log-probability."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        chunk_size: int,
        weight_grad_scale: float,
        temperature: float = 1.0,
    ):
        if hidden.ndim != 2 or weight.ndim != 2 or labels.ndim != 1:
            raise ValueError(
                f"Expected hidden [T,H], weight [V,H], labels [T]; got {hidden.shape}, {weight.shape}, {labels.shape}"
            )
        if hidden.shape[0] != labels.shape[0] or hidden.shape[1] != weight.shape[1]:
            raise ValueError(
                f"Shape mismatch: hidden={hidden.shape}, weight={weight.shape}, labels={labels.shape}"
            )
        chunk_size = max(1, int(chunk_size))
        ctx.save_for_backward(hidden, weight, labels)
        ctx.chunk_size = chunk_size
        ctx.weight_grad_scale = float(weight_grad_scale)
        ctx.temperature = temperature
        t_len = labels.shape[0]
        result = torch.empty((t_len,), device=hidden.device, dtype=torch.float32)
        for start in range(0, t_len, chunk_size):
            end = min(start + chunk_size, t_len)
            h_chunk = hidden[start:end]
            logits_chunk = F.linear(h_chunk, weight)
            lbl_chunk = labels[start:end]
            sub_res = result[start:end]
            for s0 in range(0, end - start, 128):
                s1 = min(s0 + 128, end - start)
                blk = logits_chunk[s0:s1].float()
                if temperature != 1.0:
                    blk = blk / temperature
                sub_res[s0:s1] = blk.gather(1, lbl_chunk[s0:s1, None]).squeeze(1) - blk.logsumexp(-1)
            del logits_chunk
        return result

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        hidden, weight, labels = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        weight_grad_scale = ctx.weight_grad_scale
        t_len = labels.shape[0]
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        grad_hidden = torch.empty_like(hidden) if need_h else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        for start in range(0, t_len, chunk_size):
            end = min(start + chunk_size, t_len)
            d_chunk = grad_output[start:end]
            if not torch.any(d_chunk != 0):
                if need_h:
                    grad_hidden[start:end].zero_()
                continue
            h_chunk = hidden[start:end]
            lbl_chunk = labels[start:end]
            logits_chunk = F.linear(h_chunk, weight)
            d_logits = torch.empty_like(logits_chunk)
            for s0 in range(0, end - start, 128):
                s1 = min(s0 + 128, end - start)
                d_sub = d_chunk[s0:s1]
                if not torch.any(d_sub != 0):
                    d_logits[s0:s1].zero_()
                    continue
                blk = logits_chunk[s0:s1].float()
                if ctx.temperature != 1.0:
                    blk = blk / ctx.temperature
                blk = -blk.softmax(-1)
                blk.scatter_add_(1, lbl_chunk[s0:s1, None], torch.ones_like(d_sub[:, None], dtype=torch.float32))
                if ctx.temperature != 1.0:
                    blk = blk / ctx.temperature
                d_logits[s0:s1].copy_(blk * d_sub[:, None].float())
            del logits_chunk
            if need_h:
                grad_hidden[start:end].copy_(d_logits @ weight)
            if need_w:
                grad_weight.addmm_(d_logits.T.float(), h_chunk.float())
            del d_logits

        if grad_weight is not None:
            if weight_grad_scale != 1.0:
                grad_weight.mul_(weight_grad_scale)
            if grad_weight.dtype != weight.dtype:
                grad_weight = grad_weight.to(weight.dtype)
        return grad_hidden, grad_weight, None, None, None, None


def _resolve_norm_and_lm_head(model):
    base = model
    if hasattr(base, "module") and not hasattr(base, "lm_head"):
        base = base.module
    inner = getattr(base, "model", None)
    if inner is None or not hasattr(inner, "norm") or not hasattr(base, "lm_head"):
        raise RuntimeError(f"Unsupported model structure for chunked logprob: {type(model).__name__}")
    return inner.norm, base.lm_head


def compute_chunked_response_logprobs(
    model,
    input_ids: torch.Tensor,
    response_length: int,
    *,
    chunk_size: int = 2048,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute log p(target_t | prefix) for the last `response_length` tokens without full logits."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected input_ids shape [1, seq_len], got {tuple(input_ids.shape)}")
    n = int(response_length)
    seq_len = int(input_ids.shape[1])
    if n <= 0 or n >= seq_len:
        raise ValueError(f"Invalid response_length={n} for seq_len={seq_len}")

    norm_mod, lm_head = _resolve_norm_and_lm_head(model)
    captured: list[torch.Tensor] = []

    def _capture_hook(_module, _inp, output):
        captured.append(output)

    handle = norm_mod.register_forward_hook(_capture_hook)
    try:
        empty_idx = torch.empty(0, dtype=torch.long, device=input_ids.device)
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=empty_idx)
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError(f"Expected exactly 1 final-norm hidden capture, got {len(captured)}")
    hidden_full = captured[0]
    h_resp = hidden_full[0, seq_len - n - 1 : seq_len - 1].contiguous()
    del captured, hidden_full

    targets = input_ids[0, seq_len - n :].contiguous()
    w = lm_head.weight
    weight_grad_scale = 1.0
    if hasattr(w, "full_tensor"):
        # full_tensor() treats its gradient as already reduced: by default each rank keeps
        # only the gradient of its own samples. Partial makes backward sum over ranks, and
        # 1 / world_size then matches the FSDP2 average used for every other parameter.
        from torch.distributed.tensor import Partial

        if dist.is_available() and dist.is_initialized():
            weight_grad_scale = 1.0 / float(dist.get_world_size())
        w_eff = w.to(h_resp.dtype).full_tensor(grad_placements=[Partial()] * w.device_mesh.ndim)
    else:
        w_eff = w.to(h_resp.dtype) if w.dtype != h_resp.dtype else w

    logp = ChunkedLinearTokenLogProbs.apply(
        h_resp, w_eff, targets, int(chunk_size), weight_grad_scale, float(temperature)
    )
    if torch.is_grad_enabled() and hasattr(out, "logits") and out.logits.requires_grad:
        # Keep root module output in the autograd graph so FSDP2 root pre-backward
        # all-gather fires for model.norm / embed_tokens before their backward runs.
        logp = logp + (out.logits.sum().float() * 0.0)
    return logp
