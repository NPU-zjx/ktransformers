"""Per-step Actor update profiler covering gradient clipping, optimizer, and callbacks."""
import json
import os
from pathlib import Path
import time
import torch


def _sum_deduped_tensor_bytes(tensors):
    seen = set()
    total = 0
    for tensor in tensors:
        if not torch.is_tensor(tensor) or tensor.is_sparse:
            continue
        try:
            storage = tensor.untyped_storage()
            key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
            nbytes = storage.nbytes()
        except Exception:
            key = (id(tensor),)
            nbytes = tensor.numel() * tensor.element_size()
        if key not in seen:
            seen.add(key)
            total += int(nbytes)
    return total


def collect_runtime_identity(optimizer, cpu_parameters, *, clip_threads, optimizer_threads,
                             cpu_optimizer_backend, clip_audit_mode, compute_copy_audit_mode,
                             reuse_grad_cast_buffer):
    owned = list(cpu_parameters)
    cpu_ids = {id(p) for _, p in owned}
    cpu_grads = [p.grad for _, p in owned if p.grad is not None]
    cpu_masters, cpu_m, cpu_v = [], [], []
    for _, p in owned:
        st = optimizer.state.get(p, {})
        if torch.is_tensor(st.get('master')):
            cpu_masters.append(st['master'])
        if torch.is_tensor(st.get('exp_avg')):
            cpu_m.append(st['exp_avg'])
        if torch.is_tensor(st.get('exp_avg_sq')):
            cpu_v.append(st['exp_avg_sq'])

    gpu_params = [
        p for group in optimizer.param_groups for p in group['params']
        if id(p) not in cpu_ids
    ]
    affinity = None
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except Exception:
        affinity = None

    return {
        'torch_version': torch.__version__,
        'optimizer_class': type(getattr(optimizer, 'optimizer', optimizer)).__name__,
        'cpu_optimizer_backend': cpu_optimizer_backend,
        'reuse_grad_cast_buffer': bool(reuse_grad_cast_buffer),
        'clip_audit_mode': clip_audit_mode,
        'compute_copy_audit_mode': compute_copy_audit_mode,
        'ambient_torch_num_threads': torch.get_num_threads(),
        'torch_num_interop_threads': torch.get_num_interop_threads(),
        'configured_clip_threads': clip_threads,
        'configured_optimizer_threads': optimizer_threads,
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        'mkl_num_threads': os.environ.get('MKL_NUM_THREADS'),
        'cpu_affinity_count': len(affinity) if affinity is not None else None,
        'cpu_affinity_head': affinity[:16] if affinity is not None else None,
        'cpu_expert_param_count': len(owned),
        'cpu_expert_param_dtypes': sorted({str(p.dtype) for _, p in owned}),
        'cpu_expert_grad_dtypes': sorted({str(g.dtype) for g in cpu_grads}),
        'cpu_expert_master_dtypes': sorted({str(t.dtype) for t in cpu_masters}),
        'cpu_expert_exp_avg_dtypes': sorted({str(t.dtype) for t in cpu_m}),
        'cpu_expert_exp_avg_sq_dtypes': sorted({str(t.dtype) for t in cpu_v}),
        'cpu_expert_compute_bytes': _sum_deduped_tensor_bytes([p for _, p in owned]),
        'cpu_expert_grad_bytes': _sum_deduped_tensor_bytes(cpu_grads),
        'cpu_expert_master_bytes': _sum_deduped_tensor_bytes(cpu_masters),
        'cpu_expert_exp_avg_bytes': _sum_deduped_tensor_bytes(cpu_m),
        'cpu_expert_exp_avg_sq_bytes': _sum_deduped_tensor_bytes(cpu_v),
        'gpu_param_count': len(gpu_params),
        'gpu_param_dtypes': sorted({str(p.dtype) for p in gpu_params}),
    }


class UpdateStepProfiler:
    """Collect the 17 required host spans and identity metadata for one optimizer step."""

    CLIP_KEYS = (
        'clip_sync',
        'clip_structure_check',
        'clip_audit_snapshot',
        'clip_audit_collective',
        'clip_native',
        'clip_postcheck',
    )
    OPT_KEYS = (
        'gpu_optimizer',
        'cpu_state_init',
        'cpu_grad_cast',
        'cpu_adam_core',
        'cpu_compute_copy',
        'cpu_copy_audit',
        'cpu_thread_scope',
    )

    def __init__(self, *, rank=0, clip_threads=None, optimizer_threads=None,
                 cpu_optimizer_backend='torch_unfused', clip_audit_mode='full',
                 compute_copy_audit_mode='full', reuse_grad_cast_buffer=False):
        self.rank = int(rank)
        self.clip_threads = clip_threads
        self.optimizer_threads = optimizer_threads
        self.cpu_optimizer_backend = cpu_optimizer_backend
        self.clip_audit_mode = clip_audit_mode
        self.compute_copy_audit_mode = compute_copy_audit_mode
        self.reuse_grad_cast_buffer = bool(reuse_grad_cast_buffer)
        self.reset()

    def reset(self):
        self.durations_ns = {}
        self.cpu_durations_ns = {}
        self.meta = {}

    def add_duration(self, key, wall_ns, cpu_ns=0):
        self.durations_ns[key] = self.durations_ns.get(key, 0) + int(wall_ns)
        if cpu_ns:
            self.cpu_durations_ns[key] = self.cpu_durations_ns.get(key, 0) + int(cpu_ns)

    def set_duration(self, key, wall_ns, cpu_ns=0):
        self.durations_ns[key] = int(wall_ns)
        if cpu_ns:
            self.cpu_durations_ns[key] = int(cpu_ns)

    def finalize_and_record(self, output_path: Path, *, optimizer, cpu_parameters,
                            optimizer_step: int, grad_norm=None, is_cold_init=False):
        clip_outer_ns = self.durations_ns.get('clip_outer', 0)
        clip_parts_ns = sum(self.durations_ns.get(k, 0) for k in self.CLIP_KEYS)
        opt_total_ns = self.durations_ns.get('optimizer_step_total', 0)
        opt_parts_ns = sum(self.durations_ns.get(k, 0) for k in self.OPT_KEYS)

        intervals_s = {k: v / 1e9 for k, v in self.durations_ns.items()}
        for required in ('clip_outer', *self.CLIP_KEYS, 'preoptimizer_callback',
                         'optimizer_step_total', *self.OPT_KEYS, 'postoptimizer_callback'):
            intervals_s.setdefault(required, 0.0)

        record = {
            'entry_type': 'update_profile',
            'rank': self.rank,
            'optimizer_step': int(optimizer_step),
            'is_cold_state_init': bool(is_cold_init),
            'grad_norm_preclip': grad_norm,
            'time_unix_ns': time.time_ns(),
            'monotonic_ns': time.monotonic_ns(),
            'intervals_s': intervals_s,
            'process_cpu_s': {k: v / 1e9 for k, v in self.cpu_durations_ns.items()},
            'unattributed_s': {
                'clip_unattributed_s': (clip_outer_ns - clip_parts_ns) / 1e9,
                'optimizer_unattributed_s': (opt_total_ns - opt_parts_ns) / 1e9,
            },
            'meta': dict(self.meta),
            'identity': collect_runtime_identity(
                optimizer,
                cpu_parameters,
                clip_threads=self.clip_threads,
                optimizer_threads=self.optimizer_threads,
                cpu_optimizer_backend=self.cpu_optimizer_backend,
                clip_audit_mode=self.clip_audit_mode,
                compute_copy_audit_mode=self.compute_copy_audit_mode,
                reuse_grad_cast_buffer=self.reuse_grad_cast_buffer,
            ),
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, allow_nan=False) + '\n')
        self.reset()
        return record
