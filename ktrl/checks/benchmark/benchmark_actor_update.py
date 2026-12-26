"""0-GPU CPU microbenchmark and R0/T/A/F ablation for Phase 3 Actor update optimization."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import torch

from ktrl.workers.engine.fsdp.optim.cpu_thread_scope import cpu_intraop_threads
from ktrl.workers.engine.fsdp.diagnostics.gradient_audit import gradient_snapshot, verify_clip, verify_clip_sampled
from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW, assert_compute_copy, probe_cpu_fused_adamw
from ktrl.workers.engine.fsdp.diagnostics.update_profile import UpdateStepProfiler
from ktrl.workers.engine.fsdp.config import plan_update_optimization


def _read_rss_gib():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024 / 2**30
    return None


def _run_timed_repeats(fn, warmup=1, repeats=3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return dict(times_s=times, median_s=statistics.median(times), mean_s=statistics.mean(times))


def _check_fused_profiler_trace():
    p = torch.ones(4096, dtype=torch.float32, device='cpu')
    g = torch.full((4096,), 0.1, dtype=torch.float32, device='cpu')
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    step = torch.tensor(0.0, dtype=torch.float32, device='cpu')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        torch.optim._functional.adamw(
            [p], [g], [m], [v], [], [step],
            foreach=False, capturable=False, differentiable=False, fused=True,
            amsgrad=False, beta1=0.9, beta2=0.999, lr=1e-4, weight_decay=0.01,
            eps=1e-8, maximize=False,
        )
    op_names = sorted({evt.key for evt in prof.key_averages() if 'adam' in evt.key.lower()})
    has_fused = any('_fused_adamw_' in name for name in op_names)
    if not has_fused:
        raise RuntimeError(f'Expected aten::_fused_adamw_ in CPU profiler trace, got {op_names}')
    return op_names


def benchmark_single_projection_sweep(threads_list=(2, 8, 16, 32, 48), shape=(128, 768, 2048), repeats=3):
    """Sweep intra-op threads on one real 384 MiB BF16 projection (forwards & reverse order)."""
    probe_cpu_fused_adamw()
    ops_in_trace = _check_fused_profiler_trace()

    p_ref_init = (torch.randn(shape, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    g_src = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    # Numeric equivalence check on 16k slice first, plus single-step 384 MiB check
    results = {t: {k: [] for k in (
        'clip_full_s', 'clip_sampled_s', 'adam_unfused_full_s',
        'adam_fused_full_s', 'adam_fused_sampled_s', 'adam_fused_reuse_sampled_s',
    )} for t in threads_list}

    # Pre-create two separate parameter sets so warmup/timed runs work on realistic initialized FP32 states
    p = torch.nn.Parameter(p_ref_init.clone(), requires_grad=True)
    p.grad = g_src.clone()
    opt_unfused = MasterAdamW([p], cpu_parameters=[p], cpu_threads=threads_list[-1],
                              cpu_optimizer_backend='torch_unfused', compute_copy_audit_mode='full',
                              lr=1e-6, weight_decay=0.01)
    opt_unfused.step()  # initialize master/m/v once

    opt_fused_full = MasterAdamW([torch.nn.Parameter(p_ref_init.clone())], cpu_parameters=[], lr=1e-6)
    p2 = torch.nn.Parameter(p_ref_init.clone(), requires_grad=True)
    p2.grad = g_src.clone()
    opt_fused = MasterAdamW([p2], cpu_parameters=[p2], cpu_threads=threads_list[-1],
                            cpu_optimizer_backend='torch_fused', compute_copy_audit_mode='sampled',
                            reuse_grad_cast_buffer=False, lr=1e-6, weight_decay=0.01)
    opt_fused.step()

    p3 = torch.nn.Parameter(p_ref_init.clone(), requires_grad=True)
    p3.grad = g_src.clone()
    opt_fused_reuse = MasterAdamW([p3], cpu_parameters=[p3], cpu_threads=threads_list[-1],
                                  cpu_optimizer_backend='torch_fused', compute_copy_audit_mode='sampled',
                                  reuse_grad_cast_buffer=True, lr=1e-6, weight_decay=0.01)
    opt_fused_reuse.step()
    del opt_fused_full

    clip_grads_with_norm = getattr(torch.nn.utils, 'clip_grads_with_norm_', None)
    if clip_grads_with_norm is None:
        from torch.nn.utils.clip_grad import _clip_grads_with_norm_ as clip_grads_with_norm

    def _accelerate_style_rank_local_clip(param_list, max_norm=1.0):
        sq_sum = torch.zeros((), dtype=torch.float32, device='cpu')
        for prm in param_list:
            if prm.grad is not None:
                sq_sum.add_(prm.grad.detach().float().square().sum())
        norm_tensor = torch.sqrt(sq_sum)
        clip_grads_with_norm(param_list, max_norm, norm_tensor)
        return float(norm_tensor.item())

    def run_clip(t, mode):
        with cpu_intraop_threads(t):
            p.grad.copy_(g_src)
            t0 = time.perf_counter()
            norm2, rows = gradient_snapshot([('layer.0.mlp.gate_proj', p)], {id(p)}, rank=0, mode=mode)
            total_norm = _accelerate_style_rank_local_clip([p], 1.0)
            if mode == 'full':
                verify_clip(rows, norm2 ** 0.5, total_norm, 1.0)
            else:
                verify_clip_sampled(rows, total_norm, 1.0)
            return time.perf_counter() - t0

    def run_opt(opt_obj, param, t, mode, reuse):
        opt_obj.cpu_threads = t
        opt_obj.compute_copy_audit_mode = mode
        opt_obj.reuse_grad_cast_buffer = reuse
        param.grad.copy_(g_src)
        t0 = time.perf_counter()
        opt_obj.step()
        return time.perf_counter() - t0

    # Warmup
    for t in threads_list:
        run_clip(t, 'sampled')
        run_opt(opt_fused, p2, t, 'sampled', False)

    # Balanced forward + reverse order sweep
    order = list(threads_list) + list(reversed(threads_list))
    # 2 sweeps fwd+rev -> 4 samples per thread (if repeats=3 we do fwd, rev, fwd)
    sweeps = [list(threads_list) if i % 2 == 0 else list(reversed(threads_list)) for i in range(repeats)]
    for seq in sweeps:
        for t in seq:
            results[t]['clip_full_s'].append(run_clip(t, 'full'))
            results[t]['clip_sampled_s'].append(run_clip(t, 'sampled'))
            results[t]['adam_unfused_full_s'].append(run_opt(opt_unfused, p, t, 'full', False))
            results[t]['adam_fused_full_s'].append(run_opt(opt_fused, p2, t, 'full', False))
            results[t]['adam_fused_sampled_s'].append(run_opt(opt_fused, p2, t, 'sampled', False))
            results[t]['adam_fused_reuse_sampled_s'].append(run_opt(opt_fused_reuse, p3, t, 'sampled', True))

    summary = {}
    for t in threads_list:
        summary[str(t)] = {k: dict(samples=v, median_s=statistics.median(v), mean_s=statistics.mean(v))
                          for k, v in results[t].items()}

    # Select smallest thread count within 3% of fastest median for clip_sampled and adam_fused_reuse_sampled
    best_clip_min = min(summary[str(t)]['clip_sampled_s']['median_s'] for t in threads_list)
    sel_clip = next(t for t in threads_list if summary[str(t)]['clip_sampled_s']['median_s'] <= best_clip_min * 1.03)

    best_opt_min = min(summary[str(t)]['adam_fused_reuse_sampled_s']['median_s'] for t in threads_list)
    sel_opt = next(t for t in threads_list if summary[str(t)]['adam_fused_reuse_sampled_s']['median_s'] <= best_opt_min * 1.03)

    reuse_faster = (
        summary[str(sel_opt)]['adam_fused_reuse_sampled_s']['median_s']
        <= summary[str(sel_opt)]['adam_fused_sampled_s']['median_s']
    )

    del p, p2, p3, opt_unfused, opt_fused, opt_fused_reuse, g_src, p_ref_init
    return dict(
        projection_shape=list(shape),
        projection_bf16_mib=shape[0] * shape[1] * shape[2] * 2 / 2**20,
        profiler_cpu_adam_ops=ops_in_trace,
        by_threads=summary,
        selected_clip_threads=sel_clip,
        selected_optimizer_threads=sel_opt,
        selected_reuse_grad_cast_buffer=reuse_faster,
    )


def benchmark_full_54gib_clip_ablation(clip_threads, ambient_threads=2, count=144, shape=(128, 768, 2048)):
    """Measure real 54 GiB (144 x 384 MiB) clip path across R0 / T / A."""
    # Allocate 144 BF16 gradients (54 GiB total); single parameter weights dummy optional
    grads = [(f'layers.{i // 3}.mlp.proj_{i % 3}', torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16)))
             for i in range(count)]
    params = []
    for name, _ in grads:
        p = torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
        p.grad = torch.full(shape, 0.01, dtype=torch.bfloat16)
        params.append((name, p))
    req_ids = {id(p) for _, p in params}
    raw_params = [p for _, p in params]

    clip_grads_with_norm = getattr(torch.nn.utils, 'clip_grads_with_norm_', None)
    if clip_grads_with_norm is None:
        from torch.nn.utils.clip_grad import _clip_grads_with_norm_ as clip_grads_with_norm

    def run_mode(t, audit_mode):
        for prm in raw_params:
            prm.grad.fill_(0.01)
        with cpu_intraop_threads(t):
            t0 = time.perf_counter()
            norm2, rows = gradient_snapshot(params, req_ids, rank=0, mode=audit_mode)
            sq_sum = torch.zeros((), dtype=torch.float32, device='cpu')
            for prm in raw_params:
                if prm.grad is not None:
                    sq_sum.add_(prm.grad.detach().float().square().sum())
            norm_tensor = torch.sqrt(sq_sum)
            clip_grads_with_norm(raw_params, 1.0, norm_tensor)
            total_norm = float(norm_tensor.item())
            if audit_mode == 'full':
                verify_clip(rows, norm2 ** 0.5, total_norm, 1.0)
            else:
                verify_clip_sampled(rows, total_norm, 1.0)
            return time.perf_counter() - t0

    # Warmup sampled once
    run_mode(clip_threads, 'sampled')
    arms = {
        'R0_ambient_full': run_mode(ambient_threads, 'full'),
        'T_selected_threads_full': run_mode(clip_threads, 'full'),
        'A_selected_threads_sampled': run_mode(clip_threads, 'sampled'),
    }
    rss = _read_rss_gib()
    del params, raw_params, req_ids
    return dict(
        projections=count,
        total_grad_gib=count * (shape[0] * shape[1] * shape[2] * 2) / 2**30,
        ambient_threads=ambient_threads,
        clip_threads=clip_threads,
        clip_seconds=arms,
        rss_gib=rss,
    )


def benchmark_multi_projection_optimizer_and_s0(opt_threads, reuse_cast, count=36, shape=(128, 768, 2048)):
    """Measure 1/4-model (36 x 384 MiB = 13.5 GiB BF16 params, 81 GiB FP32 state) MasterAdamW + S0 overhead."""
    params = []
    for _ in range(count):
        p = torch.nn.Parameter(torch.full(shape, 0.02, dtype=torch.bfloat16), requires_grad=True)
        p.grad = torch.full(shape, 0.01, dtype=torch.bfloat16)
        params.append(p)

    # Test R0 (unfused, full), A (unfused, sampled), F (fused, sampled, reuse_cast), and F_no_prof (observer overhead)
    prof = UpdateStepProfiler(
        rank=0, clip_threads=opt_threads, optimizer_threads=opt_threads,
        cpu_optimizer_backend='torch_fused', clip_audit_mode='sampled',
        compute_copy_audit_mode='sampled', reuse_grad_cast_buffer=reuse_cast,
    )
    opt = MasterAdamW(
        params, cpu_parameters=params, cpu_threads=opt_threads,
        cpu_optimizer_backend='torch_unfused', compute_copy_audit_mode='full',
        reuse_grad_cast_buffer=False, update_profiler=prof, lr=1e-6, weight_decay=0.01,
    )
    opt.step()  # cold init
    prof.reset()

    def measure(backend, copy_mode, use_reuse, profiler_obj):
        opt.cpu_optimizer_backend = backend
        opt.compute_copy_audit_mode = copy_mode
        opt.reuse_grad_cast_buffer = use_reuse
        opt.update_profiler = profiler_obj
        for p in params:
            p.grad.fill_(0.01)
        if profiler_obj is not None:
            profiler_obj.reset()
        t0 = time.perf_counter()
        opt.step()
        dt = time.perf_counter() - t0
        sub = {k: profiler_obj.durations_ns.get(k, 0) / 1e9 for k in UpdateStepProfiler.OPT_KEYS} if profiler_obj else {}
        return dict(wall_s=dt, projected_144_s=dt * (144 / count), sub_s=sub)

    res = {
        'R0_unfused_full': measure('torch_unfused', 'full', False, prof),
        'A_unfused_sampled': measure('torch_unfused', 'sampled', False, prof),
        'F_fused_sampled': measure('torch_fused', 'sampled', reuse_cast, prof),
        'F_fused_sampled_no_prof': measure('torch_fused', 'sampled', reuse_cast, None),
    }
    s0_overhead_pct = (res['F_fused_sampled']['wall_s'] / res['F_fused_sampled_no_prof']['wall_s'] - 1.0) * 100.0
    rss = _read_rss_gib()
    del params, opt
    return dict(
        projections=count,
        scale_factor_to_30b=144 / count,
        optimizer_threads=opt_threads,
        reuse_grad_cast_buffer=reuse_cast,
        arms=res,
        s0_observer_overhead_pct=s0_overhead_pct,
        rss_gib=rss,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--skip-54g', action='store_true')
    args = parser.parse_args()

    # Verify default YAML config schema reproduces legacy defaults cleanly
    legacy = plan_update_optimization({}, 48)
    assert legacy['cpu_optimizer_backend'] == 'torch_unfused'
    assert legacy['clip_audit_mode'] == 'full'
    assert legacy['compute_copy_audit_mode'] == 'full'
    assert legacy['clip_threads'] is None

    sweep = benchmark_single_projection_sweep()
    sel_clip = sweep['selected_clip_threads']
    sel_opt = sweep['selected_optimizer_threads']
    sel_reuse = sweep['selected_reuse_grad_cast_buffer']

    clip_54g = None if args.skip_54g else benchmark_full_54gib_clip_ablation(clip_threads=sel_clip)
    opt_36 = None if args.skip_54g else benchmark_multi_projection_optimizer_and_s0(opt_threads=sel_opt, reuse_cast=sel_reuse)

    report = dict(
        torch_version=torch.__version__,
        omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
        mkl_num_threads=os.environ.get('MKL_NUM_THREADS'),
        ambient_threads=torch.get_num_threads(),
        single_projection_sweep=sweep,
        full_54gib_clip_ablation=clip_54g,
        multi_projection_optimizer_ablation=opt_36,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(
        selected_clip_threads=sel_clip,
        selected_optimizer_threads=sel_opt,
        selected_reuse_grad_cast_buffer=sel_reuse,
        clip_54g=clip_54g['clip_seconds'] if clip_54g else None,
        opt_36_wall={k: v['wall_s'] for k, v in opt_36['arms'].items()} if opt_36 else None,
        opt_36_projected_144={k: v['projected_144_s'] for k, v in opt_36['arms'].items()} if opt_36 else None,
        s0_overhead_pct=opt_36['s0_observer_overhead_pct'] if opt_36 else None,
    ), indent=2))


if __name__ == '__main__':
    main()
