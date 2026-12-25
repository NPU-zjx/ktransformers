"""Observe backward scaling and audit native joint clipping; never replace it."""
import math
import torch


def watch_loss_scale(loss, gas, record):
    """Observe d(backward_loss)/d(compute_loss) at the actual autograd boundary."""
    if gas < 1:
        raise ValueError('GAS must be positive')
    def check(incoming):
        actual = incoming.detach().float().item()
        expected = 1.0 / gas
        if not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
            raise RuntimeError(f'Backward loss scale {actual} != 1/GAS {expected}')
        record(dict(compute_loss=float(loss.detach()), gas=gas, backward_scale=actual,
                    effective_backward_loss=float(loss.detach())*actual))
        return incoming
    return loss.register_hook(check)


def local(tensor):
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def _sample_indices(numel: int, sample_elements: int, device, seed: int = 20261201) -> torch.Tensor:
    if numel <= 0:
        return torch.empty(0, dtype=torch.long, device=device)
    if numel <= sample_elements:
        return torch.arange(numel, dtype=torch.long, device=device)
    endpoints = {0, numel - 1}
    grid_count = max(2, sample_elements // 2)
    step_pts = torch.linspace(0, numel - 1, grid_count, dtype=torch.float64).long().tolist()
    chosen = set(endpoints) | set(step_pts)
    need = sample_elements - len(chosen)
    if need > 0:
        gen = torch.Generator(device='cpu')
        gen.manual_seed(seed)
        extra = torch.randint(0, numel, (need * 2,), generator=gen, dtype=torch.long).tolist()
        for idx in extra:
            chosen.add(idx)
            if len(chosen) >= sample_elements:
                break
    return torch.tensor(sorted(chosen)[:sample_elements], dtype=torch.long, device=device)


def check_gradient_structure(named_parameters, required_ids, rank=0):
    """Verify deduped parameter/gradient readiness, layout, and ownership without full element scan."""
    seen, entries = set(), []
    required_seen = set()
    for name, parameter in named_parameters:
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        required = id(parameter) in required_ids
        if required:
            required_seen.add(id(parameter))
        gradient = parameter.grad
        if gradient is None:
            if required:
                raise RuntimeError(f'CPU expert gradient not ready before clipping: {name}')
            continue
        part = local(gradient).detach()
        if not part.is_contiguous():
            raise RuntimeError(f'Unsupported noncontiguous gradient: {name}')
        flat = part.view(-1)
        if required and (part.device.type != 'cpu' or rank != 0):
            raise RuntimeError(f'Unexpected expert owner/device: {name}')
        counts = required or rank == 0
        if hasattr(gradient, 'placements'):
            placements = gradient.placements
            if len(placements) != 1 or type(placements[0]).__name__ not in ('Shard', 'Replicate'):
                raise RuntimeError(f'Unsupported distributed gradient layout: {name}: {placements}')
            counts = type(placements[0]).__name__ == 'Shard' or rank == 0
        entries.append((name, parameter, flat, required, counts))
    if required_seen != required_ids:
        raise RuntimeError('CPU experts missing from optimizer parameters')
    return entries


def gradient_snapshot(named_parameters, required_ids, rank=0, chunk=1048576, *,
                      mode='full', sample_elements=64):
    """Audit gradients before clipping: full FP64 scan/norm or lightweight deterministic sampled check."""
    if mode not in ('full', 'sampled'):
        raise ValueError(f'clip_audit_mode must be full or sampled, got {mode!r}')
    if type(sample_elements) is not int or not 4 <= sample_elements <= 1024:
        raise ValueError(f'audit_sample_elements must be int in 4..1024, got {sample_elements!r}')
    entries = check_gradient_structure(named_parameters, required_ids, rank=rank)
    rows, square_sum = [], 0.0
    for name, parameter, flat, required, counts in entries:
        if mode == 'full':
            norm2 = 0.0
            for start in range(0, flat.numel(), chunk):
                block = flat[start:start + chunk]
                if not torch.isfinite(block).all().item():
                    raise RuntimeError(f'Nonfinite gradient before clipping: {name}')
                norm2 += block.double().square().sum().item()
            if counts:
                square_sum += norm2
            indices = torch.linspace(0, max(flat.numel() - 1, 0), min(flat.numel(), sample_elements),
                                     dtype=torch.float64, device=flat.device).long()
        else:
            norm2 = None
            indices = _sample_indices(flat.numel(), sample_elements, flat.device)
            if indices.numel() and not torch.isfinite(flat[indices]).all().item():
                raise RuntimeError(f'Nonfinite sampled gradient before clipping: {name}')
        before = flat[indices].clone() if indices.numel() else flat.new_empty(0)
        rows.append(dict(
            name=name,
            parameter=parameter,
            indices=indices,
            before=before,
            norm2=norm2,
            counts=counts,
            elements=flat.numel(),
            cpu_expert=required,
        ))
    return (square_sum if mode == 'full' else None), rows


def verify_clip(rows, total_norm, returned_norm, max_norm):
    if not math.isfinite(total_norm) or not math.isclose(total_norm, returned_norm, rel_tol=.02, abs_tol=1e-7):
        raise RuntimeError(f'Native norm {returned_norm} != independently deduplicated norm {total_norm}')
    coefficient = min(1., max_norm / (returned_norm + 1e-6))
    for row in rows:
        gradient = local(row['parameter'].grad).detach().view(-1)
        actual = gradient[row['indices']]
        expected = (row['before'].float() * coefficient).to(actual.dtype)
        # BF16 native scalar multiplication can differ by a rounding unit.
        tolerance = 2 * torch.finfo(actual.dtype).eps
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=1e-10,
                                   msg=f'Joint clipping mismatch: {row["name"]}')
    return dict(
        audit_mode='full',
        full_audit_performed=True,
        preclip_norm=returned_norm,
        independently_computed_norm=total_norm,
        coefficient=coefficient,
        gradients_scanned=len(rows),
        cpu_expert_gradients_scanned=sum(r['cpu_expert'] for r in rows),
        finite_scan='all elements before native clipping',
        postclip_check='deterministic sample positions per gradient, including zeros',
    )


def verify_clip_sampled(rows, returned_norm, max_norm):
    """Lightweight post-clip contract verification when full element-wise audit is skipped."""
    if not math.isfinite(returned_norm):
        raise RuntimeError(f'Nonfinite native joint gradient norm: {returned_norm}')
    coefficient = min(1., max_norm / (returned_norm + 1e-6))
    for row in rows:
        if not row['indices'].numel():
            continue
        gradient = local(row['parameter'].grad).detach().view(-1)
        actual = gradient[row['indices']]
        if not torch.isfinite(actual).all().item():
            raise RuntimeError(f'Nonfinite sampled gradient after clipping: {row["name"]}')
        expected = (row['before'].float() * coefficient).to(actual.dtype)
        tolerance = 2 * torch.finfo(actual.dtype).eps
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=1e-10,
                                   msg=f'Joint clipping sampled mismatch: {row["name"]}')
    return dict(
        audit_mode='sampled',
        full_audit_performed=False,
        preclip_norm=returned_norm,
        independently_computed_norm=None,
        coefficient=coefficient,
        gradients_scanned=len(rows),
        cpu_expert_gradients_scanned=sum(r['cpu_expert'] for r in rows),
        finite_scan='sampled positions before/after clipping + native joint norm finiteness',
        postclip_check='deterministic sampled positions per gradient (endpoints + grid + fixed-seed)',
    )
