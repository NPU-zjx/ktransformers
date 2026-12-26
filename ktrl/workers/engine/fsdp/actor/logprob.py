"""Token log probabilities from full response logits."""
import torch


class TokenLogProbs(torch.autograd.Function):
    """Categorical log probabilities with bounded FP32 softmax workspace."""

    @staticmethod
    def forward(ctx, logits, labels, temperature=1.0):
        ctx.save_for_backward(logits, labels)
        ctx.temperature = temperature
        result = torch.empty(labels.shape, device=logits.device, dtype=torch.float32)
        for start in range(0, labels.numel(), 128):
            part = slice(start, start + 128)
            block = logits[part].float()
            if temperature != 1.0:
                block = block / temperature
            result[part] = block.gather(1, labels[part, None]).squeeze(1) - block.logsumexp(-1)
        return result

    @staticmethod
    def backward(ctx, derivative):
        logits, labels = ctx.saved_tensors
        grad = torch.empty_like(logits)
        for start in range(0, labels.numel(), 128):
            part = slice(start, start + 128)
            block = logits[part].float()
            if ctx.temperature != 1.0:
                block = block / ctx.temperature
            block = -block.softmax(-1)
            # d log p(label) / d logits = (one_hot(label) - softmax(logits / T)) / T.
            block.scatter_add_(1, labels[part, None], torch.ones_like(derivative[part, None]))
            if ctx.temperature != 1.0:
                block = block / ctx.temperature
            grad[part].copy_(block * derivative[part, None])
        return grad, None, None
