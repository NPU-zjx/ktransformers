"""Per-microbatch Attention vs MoE timing breakdown for FSDP2 + KT actor training.

Enabled only when ``KTRL_TRAIN_BREAKDOWN=1``. Never modifies tensor values,
never saves activations, and introduces zero extra ``torch.cuda.synchronize()``
calls (CUDA events are resolved after the Trainer's existing step-end sync).
"""
import functools
import json
from pathlib import Path
import re
import time

import torch

_LAYER_RE = re.compile(r'(?:^|\.)layers\.(\d+)\.(self_attn|mlp)$')


def union_ns(intervals):
    """Return total covered nanoseconds across possibly overlapping ``(start, end)`` spans."""
    result = 0
    left = right = None
    for start, end in sorted(intervals):
        if end < start:
            start, end = end, start
        if left is None:
            left, right = start, end
        elif start > right:
            result += right - left
            left, right = start, end
        else:
            right = max(right, end)
    return result + (right - left if left is not None else 0)


def _record_cuda_event(device_type):
    if device_type != 'cuda' or not torch.cuda.is_available():
        return None
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class _ProbeBegin(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, state, kind, layer_idx):
        ctx.state = state
        ctx.kind = kind
        ctx.layer_idx = layer_idx
        ctx.device_type = x.device.type
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_in):
        stack = ctx.state.open_backward.get((ctx.kind, ctx.layer_idx))
        if stack:
            bt0, bev0 = stack.pop()
            bt1 = time.monotonic_ns()
            bev1 = _record_cuda_event(ctx.device_type)
            ctx.state.raw_backward_grad[ctx.kind].append(
                (ctx.layer_idx, bt0, bt1, bev0, bev1)
            )
        return grad_in, None, None, None


class _ProbeEnd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, state, kind, layer_idx):
        ctx.state = state
        ctx.kind = kind
        ctx.layer_idx = layer_idx
        ctx.device_type = y.device.type
        return y.view_as(y)

    @staticmethod
    def backward(ctx, grad_out):
        bt0 = time.monotonic_ns()
        bev0 = _record_cuda_event(ctx.device_type)
        ctx.state.open_backward.setdefault((ctx.kind, ctx.layer_idx), []).append((bt0, bev0))
        return grad_out, None, None, None


class _BreakdownState:
    def __init__(self):
        self.phase = None
        self.meta = {}
        self.fwd_start_ns = None
        self.fwd_end_ns = None
        self.bwd_start_ns = None
        self.fwd_start_ev = None
        self.fwd_end_ev = None
        self.bwd_start_ev = None
        self.open_forward = {}
        self.open_backward = {}
        self.records = self._empty_records()
        self.raw_backward_grad = {'attention': [], 'moe': []}

    @staticmethod
    def _empty_records():
        return {
            stage: {'attention': [], 'moe': []}
            for stage in ('forward', 'backward_recompute', 'backward_grad')
        }

    def reset(self, meta):
        self.phase = None
        self.meta = dict(meta)
        self.fwd_start_ns = None
        self.fwd_end_ns = None
        self.bwd_start_ns = None
        self.fwd_start_ev = None
        self.fwd_end_ev = None
        self.bwd_start_ev = None
        self.open_forward.clear()
        self.open_backward.clear()
        self.records = self._empty_records()
        self.raw_backward_grad = {'attention': [], 'moe': []}


class TrainBreakdownProfiler:
    """Attach zero-copy Attention/MoE boundary hooks onto decoder layers."""

    def __init__(self, model):
        self.state = _BreakdownState()
        self.handles = []
        self._wrapped_forwards = []
        attn_layers = {}
        mlp_layers = {}
        for name, module in model.named_modules():
            match = _LAYER_RE.search(name)
            if not match:
                continue
            layer_idx = int(match.group(1))
            kind = 'attention' if match.group(2) == 'self_attn' else 'moe'
            if kind == 'attention':
                attn_layers[layer_idx] = module
            else:
                mlp_layers[layer_idx] = module
        common = sorted(set(attn_layers) & set(mlp_layers))
        if not common or len(attn_layers) != len(mlp_layers) or len(common) != len(attn_layers):
            raise RuntimeError(
                f'Incomplete Attention/MoE decoder modules for breakdown: '
                f'attn={len(attn_layers)}, mlp={len(mlp_layers)}, common={len(common)}'
            )
        self.layer_count = len(common)
        for layer_idx in common:
            self._attach(attn_layers[layer_idx], 'attention', layer_idx)
            self._attach(mlp_layers[layer_idx], 'moe', layer_idx)

    def _attach(self, module, kind, layer_idx):
        state = self.state
        orig_forward = module.forward

        def pre_hook(_mod, args, kwargs):
            if state.phase is None:
                return None
            tensor = None
            tensor_is_kw = False
            if args and isinstance(args[0], torch.Tensor):
                tensor = args[0]
            elif isinstance(kwargs, dict) and isinstance(kwargs.get('hidden_states'), torch.Tensor):
                tensor = kwargs['hidden_states']
                tensor_is_kw = True
            device_type = tensor.device.type if tensor is not None else 'cpu'
            t0 = time.monotonic_ns()
            ev0 = _record_cuda_event(device_type)
            state.open_forward.setdefault((kind, layer_idx), []).append((t0, ev0, device_type))
            if torch.is_grad_enabled() and tensor is not None and tensor.requires_grad:
                wrapped = _ProbeBegin.apply(tensor, state, kind, layer_idx)
                if tensor_is_kw:
                    new_kwargs = dict(kwargs)
                    new_kwargs['hidden_states'] = wrapped
                    return args, new_kwargs
                return (wrapped,) + args[1:], kwargs
            return None

        @functools.wraps(orig_forward)
        def wrapped_forward(*args, **kwargs):
            # Using finally closes forward/recompute spans even when use_reentrant=False
            # raises _StopRecomputationError mid-module before post_hook runs.
            try:
                return orig_forward(*args, **kwargs)
            finally:
                if state.phase is not None:
                    stack = state.open_forward.get((kind, layer_idx))
                    if stack:
                        t0, ev0, device_type = stack.pop()
                        t1 = time.monotonic_ns()
                        ev1 = _record_cuda_event(device_type)
                        bucket = 'forward' if state.phase == 'forward' else 'backward_recompute'
                        state.records[bucket][kind].append((layer_idx, t0, t1, ev0, ev1))

        def post_hook(_mod, _args, output):
            if state.phase is None or not torch.is_grad_enabled():
                return None
            if isinstance(output, torch.Tensor):
                if output.requires_grad:
                    return _ProbeEnd.apply(output, state, kind, layer_idx)
                return None
            if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
                if output[0].requires_grad:
                    return (_ProbeEnd.apply(output[0], state, kind, layer_idx),) + output[1:]
                return None
            return None

        module.forward = wrapped_forward
        self._wrapped_forwards.append((module, orig_forward))
        self.handles.append(module.register_forward_pre_hook(pre_hook, with_kwargs=True))
        self.handles.append(module.register_forward_hook(post_hook))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, orig_forward in self._wrapped_forwards:
            module.forward = orig_forward
        self._wrapped_forwards.clear()

    def begin_forward(self, **meta):
        self.state.reset(meta)
        self.state.phase = 'forward'
        self.state.fwd_start_ns = time.monotonic_ns()
        self.state.fwd_start_ev = _record_cuda_event('cuda' if torch.cuda.is_available() else 'cpu')

    def end_forward(self):
        if self.state.phase != 'forward':
            return
        self.state.fwd_end_ns = time.monotonic_ns()
        self.state.fwd_end_ev = _record_cuda_event('cuda' if torch.cuda.is_available() else 'cpu')
        self.state.phase = 'loss_math'

    def begin_backward(self):
        if self.state.fwd_start_ns is None:
            return
        if self.state.fwd_end_ns is None:
            self.end_forward()
        self.state.phase = 'backward'
        self.state.bwd_start_ns = time.monotonic_ns()
        self.state.bwd_start_ev = _record_cuda_event('cuda' if torch.cuda.is_available() else 'cpu')

    @staticmethod
    def _summarize_bucket(rows):
        intervals = [(t0, t1) for _, t0, t1, _, _ in rows]
        wall_sum_s = sum(max(0, t1 - t0) for _, t0, t1, _, _ in rows) / 1e9
        wall_union_s = union_ns(intervals) / 1e9
        cuda_sum = 0.0
        cuda_count = 0
        for _, _, _, ev0, ev1 in rows:
            if ev0 is not None and ev1 is not None:
                cuda_sum += ev0.elapsed_time(ev1) / 1000.0
                cuda_count += 1
        return {
            'calls': len(rows),
            'wall_sum_s': wall_sum_s,
            'wall_union_s': wall_union_s,
            'cuda_event_sum_s': cuda_sum if cuda_count else None,
        }, intervals

    def _split_recompute_from_raw_grad(self):
        """Trim nested layer recompute out of [ProbeEnd.bwd, ProbeBegin.bwd] spans."""
        st = self.state
        recompute_by_layer = {}
        for rkind in ('attention', 'moe'):
            for rlayer, rt0, rt1, rev0, rev1 in st.records['backward_recompute'][rkind]:
                recompute_by_layer.setdefault(rlayer, []).append((rt0, rt1, rev0, rev1))

        for kind in ('attention', 'moe'):
            trimmed = []
            for layer_idx, bt0, bt1, bev0, bev1 in st.raw_backward_grad[kind]:
                nested = [
                    row for row in recompute_by_layer.get(layer_idx, ())
                    if row[0] >= bt0 and row[1] <= bt1
                ]
                if nested:
                    last_rt0, last_rt1, _last_rev0, last_rev1 = max(nested, key=lambda r: r[1])
                    trimmed.append((layer_idx, last_rt1, bt1, last_rev1, bev1))
                else:
                    trimmed.append((layer_idx, bt0, bt1, bev0, bev1))
            st.records['backward_grad'][kind] = trimmed

    def end_backward_and_record(self, output_path, *, rank, microbatch):
        bwd_end_ns = time.monotonic_ns()
        bwd_end_ev = _record_cuda_event('cuda' if torch.cuda.is_available() else 'cpu')
        if bwd_end_ev is not None:
            bwd_end_ev.synchronize()

        self._split_recompute_from_raw_grad()
        st = self.state
        fwd_start = st.fwd_start_ns or bwd_end_ns
        fwd_end = st.fwd_end_ns or bwd_end_ns
        bwd_start = st.bwd_start_ns or fwd_end
        forward_wall_s = max(0, fwd_end - fwd_start) / 1e9
        loss_math_wall_s = max(0, bwd_start - fwd_end) / 1e9
        backward_wall_s = max(0, bwd_end_ns - bwd_start) / 1e9

        stages = {}
        stage_intervals = {}
        for stage in ('forward', 'backward_recompute', 'backward_grad'):
            stages[stage] = {}
            stage_intervals[stage] = {}
            for kind in ('attention', 'moe'):
                summary, ivals = self._summarize_bucket(st.records[stage][kind])
                stages[stage][kind] = summary
                stage_intervals[stage][kind] = ivals

        fwd_all = stage_intervals['forward']['attention'] + stage_intervals['forward']['moe']
        fwd_union_s = union_ns(fwd_all) / 1e9
        fwd_attn_u = stages['forward']['attention']['wall_union_s']
        fwd_moe_u = stages['forward']['moe']['wall_union_s']
        fwd_overlap_s = max(0.0, fwd_attn_u + fwd_moe_u - fwd_union_s)
        fwd_other_s = max(0.0, forward_wall_s - fwd_union_s)

        bwd_recomp_all = (
            stage_intervals['backward_recompute']['attention']
            + stage_intervals['backward_recompute']['moe']
        )
        bwd_grad_all = (
            stage_intervals['backward_grad']['attention']
            + stage_intervals['backward_grad']['moe']
        )
        bwd_recomp_union_s = union_ns(bwd_recomp_all) / 1e9
        bwd_grad_union_s = union_ns(bwd_grad_all) / 1e9
        bwd_all_union_s = union_ns(bwd_recomp_all + bwd_grad_all) / 1e9
        bwd_raw_sum_s = (
            stages['backward_recompute']['attention']['wall_sum_s']
            + stages['backward_recompute']['moe']['wall_sum_s']
            + stages['backward_grad']['attention']['wall_sum_s']
            + stages['backward_grad']['moe']['wall_sum_s']
        )
        bwd_overlap_s = max(0.0, bwd_raw_sum_s - bwd_all_union_s)
        bwd_other_fsdp_s = max(0.0, backward_wall_s - bwd_all_union_s)

        record = {
            'entry_type': 'microbatch',
            'rank': rank,
            'microbatch': microbatch,
            'layer_count': self.layer_count,
            **st.meta,
            'forward_wall_s': forward_wall_s,
            'loss_math_wall_s': loss_math_wall_s,
            'backward_wall_s': backward_wall_s,
            'forward_cuda_s': (
                st.fwd_start_ev.elapsed_time(st.fwd_end_ev) / 1000.0
                if st.fwd_start_ev is not None and st.fwd_end_ev is not None else None
            ),
            'backward_cuda_s': (
                st.bwd_start_ev.elapsed_time(bwd_end_ev) / 1000.0
                if st.bwd_start_ev is not None and bwd_end_ev is not None else None
            ),
            'stages': stages,
            'forward_summary': {
                'attn_moe_union_wall_s': fwd_union_s,
                'attn_moe_overlap_wall_s': fwd_overlap_s,
                'other_wall_s': fwd_other_s,
            },
            'backward_summary': {
                'recompute_union_wall_s': bwd_recomp_union_s,
                'grad_union_wall_s': bwd_grad_union_s,
                'all_attn_moe_union_wall_s': bwd_all_union_s,
                'recompute_and_grad_overlap_wall_s': bwd_overlap_s,
                'other_and_fsdp_wall_s': bwd_other_fsdp_s,
            },
            'unclosed_forward_hooks': sum(len(v) for v in st.open_forward.values()),
            'unclosed_backward_hooks': sum(len(v) for v in st.open_backward.values()),
            'semantics_note': (
                'backward_recompute covers gradient_checkpointing(use_reentrant=False) forward '
                'recomputation inside loss.backward(); backward_grad trims out nested layer '
                'recompute spans so recompute and grad are non-overlapping.'
            ),
            'time_unix_ns': time.time_ns(),
        }
        self._append_jsonl(output_path, record)
        st.reset({})
        return record

    @staticmethod
    def record_optimizer_step(output_path, *, rank, optimizer_step, start_ns, end_ns, grad_norm=None):
        record = {
            'entry_type': 'optimizer',
            'rank': rank,
            'optimizer_step': optimizer_step,
            'optimizer_wall_s': max(0, end_ns - start_ns) / 1e9,
            'grad_norm_preclip': grad_norm,
            'time_unix_ns': time.time_ns(),
        }
        TrainBreakdownProfiler._append_jsonl(output_path, record)
        return record

    @staticmethod
    def _append_jsonl(path, record):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
