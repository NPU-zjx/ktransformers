"""AdamW with configurable persistent weights and moments for KT and FSDP2."""
import math
import time
import torch
from torch.optim import AdamW
from torch.optim._functional import adamw

from ktrl.workers.engine.fsdp.optim.cpu_thread_scope import cpu_intraop_threads


def _local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _refuse_parked_state(state):
    # A parked CUDA storage has zero bytes. Stepping on it would read freed memory.
    for key, value in state.items():
        if torch.is_tensor(value) and value.device.type == "cuda":
            local = _local(value)
            if local.numel() and not local.untyped_storage().nbytes():
                raise RuntimeError(f"MasterAdamW.step() refused: optimizer {key} is parked on CPU; restore before stepping")


def _normalize_cpu_step(value):
    if isinstance(value, bool):
        raise ValueError(f'Invalid CPU expert optimizer step: bool {value!r}')
    if torch.is_tensor(value):
        if value.dtype == torch.bool or value.is_complex():
            raise ValueError(f'Invalid CPU expert optimizer step dtype: {value.dtype}')
        if value.ndim != 0:
            raise ValueError(f'CPU expert optimizer step must be a 0-D scalar tensor, got shape {tuple(value.shape)}')
        scalar = float(value.detach().to('cpu').item())
    elif isinstance(value, (int, float)):
        scalar = float(value)
    else:
        raise ValueError(f'Invalid CPU expert optimizer step type: {type(value).__name__}')
    if not math.isfinite(scalar) or scalar < 0.0 or scalar != math.trunc(scalar):
        raise ValueError(f'CPU expert optimizer step must be a finite non-negative integer, got {scalar!r}')
    return torch.tensor(scalar, dtype=torch.float32, device='cpu')


def assert_compute_copy(parameter, master, chunk=1048576):
    assert parameter.device.type == master.device.type == 'cpu'
    assert parameter.dtype == torch.bfloat16 and master.dtype == torch.float32
    p, m = parameter.detach().view(-1), master.view(-1)
    for start in range(0, p.numel(), chunk):
        if not torch.equal(p[start:start + chunk], m[start:start + chunk].to(p.dtype)):
            raise RuntimeError('KT BF16 compute buffer differs from rounded FP32 master')


def assert_compute_copy_sampled(parameter, master, sample_elements=64):
    """Verify deterministic sample positions of BF16 compute copy against rounded FP32 master."""
    assert parameter.device.type == master.device.type == 'cpu'
    assert parameter.dtype == torch.bfloat16 and master.dtype == torch.float32
    if type(sample_elements) is not int or not 4 <= sample_elements <= 1024:
        raise ValueError(f'audit_sample_elements must be int in 4..1024, got {sample_elements!r}')
    p, m = parameter.detach().view(-1), master.view(-1)
    numel = p.numel()
    if numel == 0:
        return
    if numel <= sample_elements:
        if not torch.equal(p, m.to(p.dtype)):
            raise RuntimeError('KT BF16 compute buffer differs from rounded FP32 master')
        return
    grid = torch.linspace(0, numel - 1, max(2, sample_elements // 2), dtype=torch.float64).long().tolist()
    chosen = {0, numel - 1} | set(grid)
    need = sample_elements - len(chosen)
    if need > 0:
        gen = torch.Generator(device='cpu')
        gen.manual_seed(20261201)
        for pos in torch.randint(0, numel, (need * 2,), generator=gen, dtype=torch.long).tolist():
            chosen.add(pos)
            if len(chosen) >= sample_elements:
                break
    idx = torch.tensor(sorted(chosen)[:sample_elements], dtype=torch.long, device='cpu')
    if not torch.equal(p[idx], m[idx].to(p.dtype)):
        raise RuntimeError('KT BF16 compute buffer differs from rounded FP32 master at sampled positions')


def probe_cpu_fused_adamw():
    """Verify that PyTorch CPU fused functional AdamW actually runs on FP32 tensors."""
    p = torch.ones(64, dtype=torch.float32, device='cpu')
    g = torch.full((64,), 0.25, dtype=torch.float32, device='cpu')
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(0.0, dtype=torch.float32, device='cpu')
    try:
        adamw([p], [g], [m], [v], [], [step],
              foreach=False, capturable=False, differentiable=False, fused=True,
              amsgrad=False, beta1=0.9, beta2=0.999, lr=1e-4, weight_decay=0.01,
              eps=1e-8, maximize=False)
    except Exception as exc:
        raise RuntimeError(f'cpu_optimizer_backend=torch_fused is not supported on this host: {exc!r}') from exc
    if not (torch.isfinite(p).all() and int(step.item()) == 1):
        raise RuntimeError('cpu_optimizer_backend=torch_fused probe returned invalid state')


class MasterAdamW(AdamW):
    def __init__(self, params, *, cpu_parameters=(), cpu_threads=48,
                 cpu_optimizer_backend='torch_unfused',
                 compute_copy_audit_mode='full',
                 audit_sample_elements=64,
                 reuse_grad_cast_buffer=False,
                 gpu_keep_fp32_master=True, cpu_keep_fp32_master=True,
                 gpu_adam_state_dtype=torch.float32, cpu_adam_state_dtype=torch.float32,
                 update_profiler=None,
                 **kwargs):
        if cpu_threads is not None and (type(cpu_threads) is not int or not 1 <= cpu_threads <= 256):
            raise ValueError(f'cpu_threads must be None or int in 1..256, got {cpu_threads!r}')
        if cpu_optimizer_backend not in ('torch_unfused', 'torch_fused'):
            raise ValueError(f'cpu_optimizer_backend must be torch_unfused or torch_fused, got {cpu_optimizer_backend!r}')
        if compute_copy_audit_mode not in ('full', 'sampled'):
            raise ValueError(f'compute_copy_audit_mode must be full or sampled, got {compute_copy_audit_mode!r}')
        if type(audit_sample_elements) is not int or not 4 <= audit_sample_elements <= 1024:
            raise ValueError(f'audit_sample_elements must be int in 4..1024, got {audit_sample_elements!r}')
        if type(reuse_grad_cast_buffer) is not bool:
            raise ValueError(f'reuse_grad_cast_buffer must be boolean, got {reuse_grad_cast_buffer!r}')

        self.cpu_ids = {id(p) for p in cpu_parameters}
        self.cpu_threads = cpu_threads
        self.cpu_optimizer_backend = cpu_optimizer_backend
        self.compute_copy_audit_mode = compute_copy_audit_mode
        self.audit_sample_elements = audit_sample_elements
        self.reuse_grad_cast_buffer = reuse_grad_cast_buffer
        for dtype in (gpu_adam_state_dtype, cpu_adam_state_dtype):
            if dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(f"Unsupported Adam state dtype: {dtype}")
        self.gpu_precision = (gpu_keep_fp32_master, gpu_adam_state_dtype)
        self.cpu_precision = (cpu_keep_fp32_master, cpu_adam_state_dtype)
        self.update_profiler = update_profiler

        if self.cpu_optimizer_backend == 'torch_fused':
            probe_cpu_fused_adamw()

        # Keep GPU shards strictly on the existing non-fused super().step() path.
        kwargs.update(foreach=False, fused=False)
        super().__init__(params, **kwargs)
        found = {id(p) for g in self.param_groups for p in g['params'] if id(p) in self.cpu_ids}
        assert found == self.cpu_ids
        for g in self.param_groups:
            assert not g['amsgrad'] and not g['maximize'] and not g['capturable'] and not g['differentiable']

    def _precision(self, p):
        return self.cpu_precision if id(p) in self.cpu_ids else self.gpu_precision

    def _check_state(self, p, state):
        keep_master, moment_dtype = self._precision(p)
        expected = {"exp_avg": moment_dtype, "exp_avg_sq": moment_dtype}
        if keep_master and p.dtype != torch.float32:
            expected["master"] = torch.float32
        if ("master" in state) != ("master" in expected):
            raise ValueError("legacy or incompatible optimizer state for the requested fp32 master mode")
        for key, dtype in expected.items():
            slot = state.get(key)
            if not torch.is_tensor(slot) or slot.shape != p.shape or slot.dtype != dtype:
                got_shape = tuple(slot.shape) if torch.is_tensor(slot) else None
                raise ValueError(
                    f"Invalid optimizer {key} layout/shape mismatch: expected shape {tuple(p.shape)} and {dtype}, got {got_shape}"
                )

    def _step_blocks(self, group, p, grad, *, fused=False):
        """Use bounded FP32 update scratch, including for BF16 weights and moments."""
        keep_master, moment_dtype = self._precision(p)
        state = self.state[p]
        if not state:
            state.update(step=torch.tensor(0.0), exp_avg=torch.zeros_like(p, dtype=moment_dtype),
                         exp_avg_sq=torch.zeros_like(p, dtype=moment_dtype))
            if keep_master and p.dtype != torch.float32:
                state["master"] = p.detach().to(torch.float32, copy=True)
        self._check_state(p, state)
        weight = _local(state.get("master", p)).view(-1)
        model_weight = _local(p).view(-1)
        gradient = _local(grad).view(-1)
        m = _local(state["exp_avg"]).view(-1)
        v = _local(state["exp_avg_sq"]).view(-1)
        for start in range(0, weight.numel(), 262144):
            span = slice(start, start + 262144)
            w32, m32, v32 = weight[span].float(), m[span].float(), v[span].float()
            adamw([w32], [gradient[span].float()], [m32], [v32], [], [state["step"].clone()],
                  foreach=False, capturable=False, differentiable=False, fused=fused,
                  amsgrad=False, beta1=group["betas"][0], beta2=group["betas"][1],
                  lr=group["lr"], weight_decay=group["weight_decay"], eps=group["eps"],
                  maximize=False)
            if weight.dtype != torch.float32:
                weight[span].copy_(w32)
            if m.dtype != torch.float32:
                m[span].copy_(m32)
                v[span].copy_(v32)
            if "master" in state:
                model_weight[span].copy_(w32)
        state["step"].add_(1)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('MasterAdamW does not support closures')
        opt_wall0 = time.perf_counter_ns()
        opt_cpu0 = time.process_time_ns()

        owned = [(g, p, p.grad) for g in self.param_groups for p in g['params'] if id(p) in self.cpu_ids]
        gpu_custom = [(g, p, p.grad) for g in self.param_groups for p in g['params']
                      if id(p) not in self.cpu_ids and p.grad is not None
                      and (p.dtype != torch.float32 or self.gpu_precision[1] != torch.float32)]
        for state in self.state.values():
            _refuse_parked_state(state)
        for _, p, grad in owned:
            if getattr(p, '_ktrl_bf16_compute_retired', False):
                raise RuntimeError('MasterAdamW.step() refused: CPU BF16 compute copy is retired; restore before stepping')
            st = self.state.get(p)
            if st:
                if 'master' in st and tuple(p.shape) != tuple(st['master'].shape):
                    raise RuntimeError('MasterAdamW.step() refused: CPU BF16 compute shape differs from FP32 master')
                if grad is not None:
                    self._check_state(p, st)
                    if 'step' not in st or not torch.is_tensor(st['step']) or st['step'].device.type != 'cpu':
                        raise RuntimeError('MasterAdamW.step() refused: invalid CPU optimizer step state')
                    _normalize_cpu_step(st['step'])

        # Let PyTorch update only GPU FP32 shards. CPU BF16 buffers must never
        # receive a second update or get native zeros_like(BF16) moment state.
        gpu_t0 = time.perf_counter_ns()
        gpu_c0 = time.process_time_ns()
        try:
            for _, p, _ in owned + gpu_custom:
                p.grad = None
            result = super().step()
        finally:
            for _, p, grad in owned + gpu_custom:
                p.grad = grad
        for group, p, grad in gpu_custom:
            self._step_blocks(group, p, grad)
        gpu_wall_ns = time.perf_counter_ns() - gpu_t0
        gpu_cpu_ns = time.process_time_ns() - gpu_c0

        state_init_ns = 0
        grad_cast_ns = 0
        adam_core_ns = 0
        compute_copy_ns = 0
        copy_audit_ns = 0
        scope_ns = 0
        cold_init = False
        use_fused = self.cpu_optimizer_backend == 'torch_fused'

        if owned:
            with cpu_intraop_threads(self.cpu_threads) as thread_info:
                cast_staging = None
                try:
                    legacy_cpu = self.cpu_precision == (True, torch.float32)
                    if self.reuse_grad_cast_buffer and legacy_cpu:
                        max_numel = max((grad.numel() for _, _, grad in owned if grad is not None), default=0)
                        if max_numel > 0:
                            cast_t0 = time.perf_counter_ns()
                            cast_staging = torch.empty(max_numel, dtype=torch.float32, device='cpu')
                            grad_cast_ns += time.perf_counter_ns() - cast_t0

                    for group, p, grad in owned:
                        if grad is None:
                            continue
                        assert p.device.type == grad.device.type == 'cpu' and p.dtype == grad.dtype == torch.bfloat16
                        if not legacy_cpu:
                            core_t0 = time.perf_counter_ns()
                            cold_init |= not bool(self.state.get(p))
                            self._step_blocks(group, p, grad, fused=use_fused)
                            adam_core_ns += time.perf_counter_ns() - core_t0
                            continue
                        state = self.state[p]
                        if not state:
                            cold_init = True
                            init_t0 = time.perf_counter_ns()
                            state.update(
                                step=torch.tensor(0.0),
                                master=p.detach().float(),
                                exp_avg=torch.zeros_like(p, dtype=torch.float32),
                                exp_avg_sq=torch.zeros_like(p, dtype=torch.float32),
                            )
                            state_init_ns += time.perf_counter_ns() - init_t0
                        for key in ('master', 'exp_avg', 'exp_avg_sq'):
                            assert state[key].dtype == torch.float32 and state[key].device.type == 'cpu'

                        cast_t0 = time.perf_counter_ns()
                        if cast_staging is not None:
                            grad_fp32 = cast_staging[:grad.numel()].view_as(grad)
                            grad_fp32.copy_(grad)
                        else:
                            grad_fp32 = grad.float()
                        grad_cast_ns += time.perf_counter_ns() - cast_t0

                        core_t0 = time.perf_counter_ns()
                        adamw(
                            [state['master']],
                            [grad_fp32],
                            [state['exp_avg']],
                            [state['exp_avg_sq']],
                            [],
                            [state['step']],
                            foreach=False,
                            capturable=False,
                            differentiable=False,
                            fused=use_fused,
                            amsgrad=False,
                            beta1=group['betas'][0],
                            beta2=group['betas'][1],
                            lr=group['lr'],
                            weight_decay=group['weight_decay'],
                            eps=group['eps'],
                            maximize=False,
                        )
                        adam_core_ns += time.perf_counter_ns() - core_t0
                        if cast_staging is None:
                            del grad_fp32

                        copy_t0 = time.perf_counter_ns()
                        p.copy_(state['master'])
                        compute_copy_ns += time.perf_counter_ns() - copy_t0

                        aud_t0 = time.perf_counter_ns()
                        if self.compute_copy_audit_mode == 'full':
                            assert_compute_copy(p, state['master'])
                        else:
                            assert_compute_copy_sampled(p, state['master'], self.audit_sample_elements)
                        copy_audit_ns += time.perf_counter_ns() - aud_t0
                finally:
                    del cast_staging
            scope_ns = thread_info['set_ns'] + thread_info['restore_ns']

        opt_wall_ns = time.perf_counter_ns() - opt_wall0
        opt_cpu_ns = time.process_time_ns() - opt_cpu0
        prof = self.update_profiler
        if prof is not None:
            prof.set_duration('optimizer_step_total', opt_wall_ns, opt_cpu_ns)
            prof.set_duration('gpu_optimizer', gpu_wall_ns, gpu_cpu_ns)
            prof.set_duration('cpu_state_init', state_init_ns)
            prof.set_duration('cpu_grad_cast', grad_cast_ns)
            prof.set_duration('cpu_adam_core', adam_core_ns)
            prof.set_duration('cpu_compute_copy', compute_copy_ns)
            prof.set_duration('cpu_copy_audit', copy_audit_ns)
            prof.set_duration('cpu_thread_scope', scope_ns)
            prof.meta['is_cold_state_init'] = cold_init
            prof.meta['cpu_optimizer_backend'] = self.cpu_optimizer_backend
        return result

    def load_state_dict(self, state_dict):
        # PyTorch's default loader casts moments to parameter dtype. Keep the
        # configured slot dtypes and validate their layout before loading.
        if len(self.param_groups) != len(state_dict["param_groups"]):
            raise ValueError("Loaded optimizer state has a different number of groups")
        preserved = []
        sanitized = dict(state_dict, state=dict(state_dict["state"]))
        for live, saved in zip(self.param_groups, state_dict["param_groups"]):
            if len(live["params"]) != len(saved["params"]):
                raise ValueError("Loaded optimizer group has a different size")
            for p, index in zip(live["params"], saved["params"]):
                if getattr(p, "_ktrl_bf16_compute_retired", False):
                    raise RuntimeError("Restore the CPU BF16 compute copy before loading Adam state")
                entry = sanitized["state"].get(index)
                if not entry:
                    continue
                self._check_state(p, entry)
                if id(p) not in self.cpu_ids and p.dtype == torch.float32 and self.gpu_precision[1] == torch.float32:
                    continue
                prepared = {k: v.to(p.device) if torch.is_tensor(v) and k != "step" else v
                            for k, v in entry.items()}
                if "step" not in entry:
                    raise ValueError("Missing required CPU optimizer step state")
                prepared["step"] = _normalize_cpu_step(_local(entry["step"]))
                if "master" in prepared:
                    live_flat = _local(p.detach()).view(-1)
                    master_flat = _local(prepared["master"]).view(-1)
                    for start in range(0, live_flat.numel(), 262144):
                        block = slice(start, start + 262144)
                        if not torch.equal(live_flat[block], master_flat[block].to(p.dtype)):
                            raise RuntimeError("Compute copy differs from restored FP32 master")
                preserved.append((p, prepared))
                sanitized["state"][index] = {}
        super().load_state_dict(sanitized)
        for p, prepared in preserved:
            self.state[p] = prepared
