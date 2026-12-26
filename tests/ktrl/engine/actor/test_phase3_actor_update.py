"""L0 contracts for Phase 3 Actor update optimization (config, threads, audits, fused CPU AdamW, profiler)."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch

from ktrl.configs.fields import uniform_placement
from ktrl.workers.engine.fsdp.optim.cpu_thread_scope import cpu_intraop_threads
from ktrl.workers.engine.fsdp.diagnostics.gradient_audit import (
    check_gradient_structure,
    gradient_snapshot,
    verify_clip,
    verify_clip_sampled,
)
from ktrl.workers.engine.fsdp.optim.master_adamw import (
    MasterAdamW,
    assert_compute_copy,
    assert_compute_copy_sampled,
    probe_cpu_fused_adamw,
)
from ktrl.workers.engine.fsdp.diagnostics.update_profile import UpdateStepProfiler
from ktrl.workers.engine.fsdp.config import plan_actor


class Phase3ActorUpdateTest(unittest.TestCase):
    def test_config_schema_defaults_and_strict_validation(self):
        placement = uniform_placement(128, 0)
        default_plan = plan_actor({}, placement)
        uopt = default_plan['update_optimization']
        self.assertIsNone(uopt['clip_threads'])
        self.assertEqual(uopt['optimizer_threads'], 48)
        self.assertEqual(uopt['cpu_optimizer_backend'], 'torch_unfused')
        self.assertFalse(uopt['reuse_grad_cast_buffer'])
        self.assertEqual(uopt['clip_audit_mode'], 'full')
        self.assertEqual(uopt['compute_copy_audit_mode'], 'full')
        self.assertEqual(uopt['audit_sample_elements'], 64)
        self.assertFalse(uopt['profile_update'])
        self.assertEqual(uopt['clip_impl'], 'joint_sumsq')

        custom = plan_actor({
            'update_optimization': {
                'clip_threads': 32,
                'optimizer_threads': 16,
                'cpu_optimizer_backend': 'torch_fused',
                'reuse_grad_cast_buffer': True,
                'clip_audit_mode': 'sampled',
                'compute_copy_audit_mode': 'sampled',
                'audit_sample_elements': 128,
                'profile_update': True,
            }
        }, placement)['update_optimization']
        self.assertEqual(custom['clip_threads'], 32)
        self.assertEqual(custom['optimizer_threads'], 16)
        self.assertEqual(custom['cpu_optimizer_backend'], 'torch_fused')
        self.assertTrue(custom['reuse_grad_cast_buffer'])
        self.assertEqual(custom['clip_audit_mode'], 'sampled')
        self.assertEqual(custom['compute_copy_audit_mode'], 'sampled')
        self.assertEqual(custom['audit_sample_elements'], 128)
        self.assertTrue(custom['profile_update'])

        for bad in (
            {'unknown_field': 1},
            {'clip_threads': True},
            {'clip_threads': 0},
            {'optimizer_threads': False},
            {'cpu_optimizer_backend': 'deepspeed'},
            {'clip_audit_mode': 'off'},
            {'compute_copy_audit_mode': 'off'},
            {'reuse_grad_cast_buffer': 1},
            {'audit_sample_elements': 2},
            {'profile_update': 'yes'},
        ):
            with self.assertRaises(ValueError):
                plan_actor({'update_optimization': bad}, placement)

    def test_cpu_thread_scope_restores_on_normal_nested_and_exception(self):
        before = torch.get_num_threads()
        before_interop = torch.get_num_interop_threads()
        try:
            torch.set_num_threads(2)
            with cpu_intraop_threads(None) as info_none:
                self.assertEqual(torch.get_num_threads(), 2)
                self.assertEqual(info_none['active_threads'], 2)
            self.assertEqual(torch.get_num_threads(), 2)

            with cpu_intraop_threads(8) as outer:
                self.assertEqual(torch.get_num_threads(), 8)
                self.assertEqual(outer['previous_threads'], 2)
                with cpu_intraop_threads(4) as inner:
                    self.assertEqual(torch.get_num_threads(), 4)
                    self.assertEqual(inner['previous_threads'], 8)
                self.assertEqual(torch.get_num_threads(), 8)
            self.assertEqual(torch.get_num_threads(), 2)

            with self.assertRaises(RuntimeError):
                with cpu_intraop_threads(12):
                    self.assertEqual(torch.get_num_threads(), 12)
                    raise RuntimeError('boom')
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertEqual(torch.get_num_interop_threads(), before_interop)
        finally:
            torch.set_num_threads(before)

    def test_fused_probe_and_20step_multigroup_numerical_parity(self):
        probe_cpu_fused_adamw()
        gen = torch.Generator(device='cpu').manual_seed(42)

        def make_group_params():
            p1 = torch.nn.Parameter((torch.randn(1025, generator=gen) * 0.05).to(torch.bfloat16))
            p2 = torch.nn.Parameter((torch.randn(511, generator=gen) * 0.03).to(torch.bfloat16))
            p_none = torch.nn.Parameter((torch.randn(32, generator=gen) * 0.02).to(torch.bfloat16))
            return p1, p2, p_none

        u1, u2, unone = make_group_params()
        gen = torch.Generator(device='cpu').manual_seed(42)
        f1, f2, fnone = make_group_params()
        gen = torch.Generator(device='cpu').manual_seed(42)
        r1, r2, rnone = make_group_params()

        groups_u = [
            {'params': [u1, unone], 'lr': 1e-4, 'weight_decay': 0.01},
            {'params': [u2], 'lr': 3e-4, 'weight_decay': 0.0},
        ]
        groups_f = [
            {'params': [f1, fnone], 'lr': 1e-4, 'weight_decay': 0.01},
            {'params': [f2], 'lr': 3e-4, 'weight_decay': 0.0},
        ]
        groups_r = [
            {'params': [r1, rnone], 'lr': 1e-4, 'weight_decay': 0.01},
            {'params': [r2], 'lr': 3e-4, 'weight_decay': 0.0},
        ]

        opt_u = MasterAdamW(groups_u, cpu_parameters=[u1, u2, unone], cpu_threads=4,
                            cpu_optimizer_backend='torch_unfused', compute_copy_audit_mode='full')
        opt_f = MasterAdamW(groups_f, cpu_parameters=[f1, f2, fnone], cpu_threads=4,
                            cpu_optimizer_backend='torch_fused', compute_copy_audit_mode='sampled')
        opt_r = MasterAdamW(groups_r, cpu_parameters=[r1, r2, rnone], cpu_threads=4,
                            cpu_optimizer_backend='torch_fused', compute_copy_audit_mode='sampled',
                            reuse_grad_cast_buffer=True)

        g_gen = torch.Generator(device='cpu').manual_seed(99)
        max_abs_master = 0.0
        max_rel_master = 0.0
        max_abs_moment = 0.0
        nonfinite_count = 0

        for step in range(25):
            if step in (5, 6):  # explicit zero gradient with weight_decay + momentum continuation
                g1 = torch.zeros_like(u1)
                g2 = torch.zeros_like(u2)
            elif step in (10, 11):  # tiny gradients
                g1 = torch.full_like(u1, 1e-4)
                g2 = torch.full_like(u2, -1e-4)
            else:
                g1 = (torch.randn(u1.shape, generator=g_gen) * 0.2).to(torch.bfloat16)
                g2 = (torch.randn(u2.shape, generator=g_gen) * 0.2).to(torch.bfloat16)

            for p, g in ((u1, g1), (u2, g2), (f1, g1), (f2, g2), (r1, g1), (r2, g2)):
                p.grad = g.clone()
            # unone/fnone/rnone keep grad=None (must NOT be initialized or stepped as zero grad)

            opt_u.step()
            opt_f.step()
            opt_r.step()

            self.assertNotIn(unone, opt_u.state)
            self.assertNotIn(fnone, opt_f.state)
            self.assertNotIn(rnone, opt_r.state)

            for up, fp, rp in ((u1, f1, r1), (u2, f2, r2)):
                assert_compute_copy(fp, opt_f.state[fp]['master'])
                assert_compute_copy(rp, opt_r.state[rp]['master'])
                self.assertEqual(int(opt_f.state[fp]['step']), step + 1)
                # Reuse buffer vs non-reuse fused must be 100% bit-exact
                for key in ('master', 'exp_avg', 'exp_avg_sq'):
                    self.assertTrue(torch.equal(opt_f.state[fp][key], opt_r.state[rp][key]))
                self.assertTrue(torch.equal(fp, rp))

                um = opt_u.state[up]['master']
                fm = opt_f.state[fp]['master']
                if not torch.isfinite(fm).all():
                    nonfinite_count += 1
                diff_m = (um - fm).abs()
                max_abs_master = max(max_abs_master, float(diff_m.max()))
                max_rel_master = max(max_rel_master, float((diff_m / um.abs().clamp_min(1e-7)).max()))
                torch.testing.assert_close(fm, um, rtol=1e-6, atol=1e-7)
                for mkey in ('exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(opt_f.state[fp][mkey], opt_u.state[up][mkey], rtol=1e-6, atol=1e-7)
                    max_abs_moment = max(max_abs_moment, float((opt_f.state[fp][mkey] - opt_u.state[up][mkey]).abs().max()))

        self.assertEqual(nonfinite_count, 0)
        self.assertLessEqual(max_abs_master, 1e-7)
        self.assertLessEqual(max_rel_master, 1e-6)
        self.assertLessEqual(max_abs_moment, 1e-7)

    def test_cross_backend_resume_and_sampled_audit_boundaries(self):
        p = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 5000, dtype=torch.bfloat16))
        opt_u = MasterAdamW([p], cpu_parameters=[p], cpu_threads=2, cpu_optimizer_backend='torch_unfused')
        p.grad = torch.ones_like(p) * 0.25
        opt_u.step()
        saved = copy.deepcopy(opt_u.state_dict())

        p_f = torch.nn.Parameter(p.detach().clone())
        opt_f = MasterAdamW([p_f], cpu_parameters=[p_f], cpu_threads=2,
                            cpu_optimizer_backend='torch_fused', compute_copy_audit_mode='sampled')
        opt_f.load_state_dict(saved)
        self.assertEqual(opt_f.cpu_optimizer_backend, 'torch_fused')
        self.assertEqual(int(opt_f.state[p_f]['step']), 1)

        # Sampled copy audit catches corruption at endpoint (index 0), misses non-sampled interior index (1),
        # while full audit catches BOTH.
        m_copy = opt_f.state[p_f]['master'].clone()
        p_bad_end = p_f.detach().clone()
        p_bad_end[0] = p_bad_end[0] + 1.0
        with self.assertRaisesRegex(RuntimeError, 'sampled'):
            assert_compute_copy_sampled(p_bad_end, m_copy, sample_elements=64)

        # Non-sampled position 1 differs only in BF16 copy: sampled skips it, full catches it
        p_bad_inner = p_f.detach().clone()
        p_bad_inner[1] = p_bad_inner[1] + 1.0
        assert_compute_copy_sampled(p_bad_inner, m_copy, sample_elements=64)
        with self.assertRaisesRegex(RuntimeError, 'KT BF16 compute buffer differs'):
            assert_compute_copy(p_bad_inner, m_copy)

    def test_sampled_clip_contract_and_update_profiler_17_keys(self):
        cpu = torch.nn.Parameter(torch.ones(512, dtype=torch.bfloat16))
        gpu_role = torch.nn.Parameter(torch.ones(64, dtype=torch.float32))
        cpu.grad = torch.full_like(cpu, 0.5)
        gpu_role.grad = torch.full_like(gpu_role, 0.25)

        entries = check_gradient_structure([('expert', cpu), ('alias', cpu), ('nonexpert', gpu_role)], {id(cpu)}, rank=0)
        self.assertEqual(len(entries), 2)

        norm2_s, rows_s = gradient_snapshot([('expert', cpu), ('nonexpert', gpu_role)], {id(cpu)}, rank=0, mode='sampled', sample_elements=64)
        self.assertIsNone(norm2_s)
        clipped_norm = float(torch.nn.utils.clip_grad_norm_([cpu, gpu_role], 2.0))
        proof = verify_clip_sampled(rows_s, clipped_norm, 2.0)
        self.assertEqual(proof['audit_mode'], 'sampled')
        self.assertFalse(proof['full_audit_performed'])

        # NaN at sampled endpoint rejected
        cpu.grad[0] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'Nonfinite sampled gradient'):
            gradient_snapshot([('expert', cpu)], {id(cpu)}, mode='sampled', sample_elements=64)

        # Verify UpdateStepProfiler emits all 17 keys cleanly
        cpu.grad = torch.full_like(cpu, 0.1)
        prof = UpdateStepProfiler(rank=0, clip_threads=4, optimizer_threads=4,
                                  cpu_optimizer_backend='torch_fused',
                                  clip_audit_mode='sampled', compute_copy_audit_mode='sampled',
                                  reuse_grad_cast_buffer=True)
        opt = MasterAdamW([cpu], cpu_parameters=[cpu], cpu_threads=4,
                          cpu_optimizer_backend='torch_fused', compute_copy_audit_mode='sampled',
                          reuse_grad_cast_buffer=True, update_profiler=prof)
        prof.set_duration('clip_outer', 1000)
        prof.set_duration('clip_native', 800)
        prof.set_duration('preoptimizer_callback', 200)
        opt.step()
        prof.set_duration('postoptimizer_callback', 300)
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / 'update-profile-rank0.jsonl'
            rec = prof.finalize_and_record(out_path, optimizer=opt, cpu_parameters=[('expert', cpu)],
                                            optimizer_step=1, grad_norm=1.23, is_cold_init=True)
            loaded = json.loads(out_path.read_text(encoding='utf-8').splitlines()[0])
            expected_17 = {
                'clip_outer', 'clip_sync', 'clip_structure_check', 'clip_audit_snapshot',
                'clip_audit_collective', 'clip_native', 'clip_postcheck', 'preoptimizer_callback',
                'optimizer_step_total', 'gpu_optimizer', 'cpu_state_init', 'cpu_grad_cast',
                'cpu_adam_core', 'cpu_compute_copy', 'cpu_copy_audit', 'cpu_thread_scope',
                'postoptimizer_callback',
            }
            self.assertTrue(expected_17.issubset(set(loaded['intervals_s'])))
            self.assertEqual(rec['identity']['cpu_optimizer_backend'], 'torch_fused')
            self.assertEqual(rec['identity']['cpu_expert_master_dtypes'], ['torch.float32'])
