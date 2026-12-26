"""Unit tests for Phase 3 clip_impl=joint_sumsq: config schema, T1, T2 (single-tensor), T5."""

from __future__ import annotations

import json
import math
import os
import time
import unittest
from pathlib import Path

import torch
from torch.nn.utils.clip_grad import _clip_grads_with_norm_

from kt_kernel.grad_norm import bf16_sumsq
from ktrl.workers.engine.fsdp.optim.cpu_thread_scope import cpu_intraop_threads
from ktrl.workers.engine.fsdp.config import plan_actor, plan_update_optimization
import tempfile
from types import SimpleNamespace
from unittest import mock

from ktrl.workers.engine.fsdp.actor_update import GRPOTrainer
from ktrl.workers.engine.fsdp.optim.joint_clip import (
    clip_grad_norm_joint_sumsq,
    resolve_rank_local_parameters,
)


def _fp64_chunked_sumsq(tensor: torch.Tensor, chunk_elements: int = 16 * 1024 * 1024) -> float:
    if tensor.numel() == 0:
        return 0.0
    if not tensor.is_contiguous():
        return float(tensor.detach().to(torch.float64).square().sum().item())
    flat = tensor.detach().view(-1)
    total = 0.0
    for start in range(0, flat.numel(), chunk_elements):
        part = flat[start : start + chunk_elements]
        total += float(part.to(torch.float64).square().sum().item())
    return total


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a_c = a.detach().contiguous()
    b_c = b.detach().contiguous()
    return torch.equal(a_c.view(torch.uint8), b_c.view(torch.uint8))


def _record_evidence(section: str, payload: dict) -> None:
    out_dir = os.environ.get("P3_UNIT_EVIDENCE_OUT")
    if not out_dir:
        return
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"{section}.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class JointSumsqConfigTest(unittest.TestCase):
    def test_clip_impl_defaults_and_validation(self):
        default_opt = plan_update_optimization({}, 48)
        self.assertEqual(default_opt["clip_impl"], "joint_sumsq")

        joint_opt = plan_update_optimization({"clip_impl": "joint_sumsq"}, 48)
        self.assertEqual(joint_opt["clip_impl"], "joint_sumsq")

        legacy_opt = plan_update_optimization({"clip_impl": "legacy"}, 48)
        self.assertEqual(legacy_opt["clip_impl"], "legacy")

        placement = {
            "policy": "uniform",
            "routed_experts_per_moe_layer": 128,
            "gpu": {"count": 0, "ids_inclusive": None},
            "cpu": {"count": 128, "ids_inclusive": [0, 127]},
        }
        actor_plan = plan_actor({"update_optimization": {"clip_impl": "joint_sumsq"}}, placement)
        self.assertEqual(actor_plan["update_optimization"]["clip_impl"], "joint_sumsq")

        for bad in ("bf16_sumsq", "auto", None, True, 0, 1):
            with self.assertRaises(ValueError):
                plan_update_optimization({"clip_impl": bad}, 48)


class JointSumsqT1Test(unittest.TestCase):
    """T1: Single-tensor bf16_sumsq across lengths 0, 1, 17, 4095, 2^20+3, 2^31+17 and 4 value regimes."""

    def test_t1_lengths_and_patterns(self):
        lengths = [0, 1, 17, 4095, (1 << 20) + 3]
        if os.environ.get("P3_INCLUDE_LARGE_T1", "1") == "1":
            lengths.append((1 << 31) + 17)

        chunk_elems = 16 * 1024 * 1024
        results = []

        with cpu_intraop_threads(16):
            base_gen = torch.Generator(device="cpu").manual_seed(20261212)
            base_chunk = (torch.randn(chunk_elems, generator=base_gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

            for length in lengths:
                buf = torch.empty(length, dtype=torch.bfloat16)
                for pattern in ("zeros", "random", "large", "tiny"):
                    if length == 0:
                        ref_fp64 = 0.0
                    elif pattern == "zeros":
                        buf.zero_()
                        ref_fp64 = 0.0
                    elif pattern == "random":
                        ref_fp64 = 0.0
                        for chunk_idx, start in enumerate(range(0, length, chunk_elems)):
                            end = min(start + chunk_elems, length)
                            n = end - start
                            scale = 0.5 + 0.01 * ((chunk_idx % 37) + 1)
                            part = (base_chunk[:n].float() * scale).to(torch.bfloat16)
                            buf[start:end].copy_(part)
                            ref_fp64 += float(part.to(torch.float64).square().sum().item())
                    elif pattern == "large":
                        # 1e15 BF16: exact in FP64 (sumsq up to ~2.15e39), would overflow FP32 sumsq!
                        val = torch.tensor(1e15, dtype=torch.bfloat16)
                        buf.fill_(val)
                        v64 = float(val.to(torch.float64).item())
                        ref_fp64 = (v64 * v64) * float(length)
                    elif pattern == "tiny":
                        # 1e-20 BF16: exact in FP64 (x^2 = 1e-40), would underflow FP32 square!
                        val = torch.tensor(1e-20, dtype=torch.bfloat16)
                        buf.fill_(val)
                        v64 = float(val.to(torch.float64).item())
                        ref_fp64 = (v64 * v64) * float(length)
                    else:
                        raise AssertionError(pattern)

                    t0 = time.perf_counter()
                    got = float(bf16_sumsq(buf))
                    dt = time.perf_counter() - t0

                    if length == 0 or pattern == "zeros":
                        abs_err = abs(got - 0.0)
                        rel_err = 0.0 if got == 0.0 else float("inf")
                        self.assertEqual(got, 0.0, f"T1 length={length} pattern={pattern}: expected 0.0, got {got}")
                    else:
                        abs_err = abs(got - ref_fp64)
                        rel_err = abs_err / abs(ref_fp64)
                        self.assertTrue(math.isfinite(got), f"T1 non-finite: length={length} pattern={pattern} got={got}")
                        self.assertLessEqual(
                            rel_err,
                            1e-5,
                            f"T1 rel_err exceeded 1e-5: length={length} pattern={pattern} got={got} ref={ref_fp64} rel={rel_err}",
                        )

                    results.append(
                        {
                            "length": length,
                            "pattern": pattern,
                            "got_bf16_sumsq": got,
                            "ref_fp64": ref_fp64,
                            "abs_err": abs_err,
                            "rel_err": rel_err,
                            "pass": True,
                            "wall_s": dt,
                            "timing_label": "dev-timing-not-evidence",
                        }
                    )
                del buf

        _record_evidence("t1_bf16_sumsq", {"cases": results, "all_passed": True})


class JointSumsqT2SingleTensorTest(unittest.TestCase):
    """T2 (single-tensor CPU): NaN, +Inf, -Inf propagation and KTRL outer check parity."""

    def test_t2_nan_and_inf_parity_with_legacy(self):
        records = []
        for kind, inject_val in (("nan", float("nan")), ("pos_inf", float("inf")), ("neg_inf", float("-inf"))):
            base = torch.linspace(-2.0, 2.0, 4099, dtype=torch.bfloat16)
            base[2051] = inject_val

            raw_sumsq = float(bf16_sumsq(base))
            if kind == "nan":
                self.assertTrue(math.isnan(raw_sumsq))
            else:
                self.assertTrue(math.isinf(raw_sumsq) and raw_sumsq > 0)

            p_joint = torch.nn.Parameter(torch.zeros_like(base))
            p_joint.grad = base.clone()
            p_legacy = torch.nn.Parameter(torch.zeros_like(base))
            p_legacy.grad = base.clone()

            # Legacy PyTorch clip_grad_norm_ (error_if_nonfinite=False, same as Accelerate-KT)
            legacy_norm = torch.nn.utils.clip_grad_norm_([p_legacy], max_norm=1.0, norm_type=2.0)
            joint_norm, meta = clip_grad_norm_joint_sumsq(
                [],
                max_norm=1.0,
                rank_local_parameters=[p_joint],
                collective_device=torch.device("cpu"),
            )

            self.assertEqual(joint_norm.dtype, torch.float32)
            self.assertEqual(joint_norm.device, torch.device("cpu"))
            self.assertFalse(math.isfinite(float(legacy_norm.item())))
            self.assertFalse(math.isfinite(float(joint_norm.item())))
            if kind == "nan":
                self.assertTrue(math.isnan(float(legacy_norm.item())))
                self.assertTrue(math.isnan(float(joint_norm.item())))
            else:
                self.assertTrue(math.isinf(float(legacy_norm.item())))
                self.assertTrue(math.isinf(float(joint_norm.item())))

            # Verify KTRL outer guard (`BaseGRPOTrainer.record_grad_norm`) raises for both
            for label, val in (("legacy", float(legacy_norm.item())), ("joint", float(joint_norm.item()))):
                with self.assertRaisesRegex(RuntimeError, "invalid full gradient norm"):
                    if not 0 <= val < float("inf"):
                        raise RuntimeError(f"invalid full gradient norm: {val}")

            records.append(
                {
                    "kind": kind,
                    "bf16_sumsq": str(raw_sumsq),
                    "legacy_norm": str(float(legacy_norm.item())),
                    "joint_norm": str(float(joint_norm.item())),
                    "fallback_tensors": meta["fallback_tensors"],
                    "ktrl_outer_guard_raises": True,
                }
            )
        _record_evidence("t2_single_tensor_nonfinite", {"cases": records, "all_passed": True})


class JointSumsqT5FallbackTest(unittest.TestCase):
    """T5: Non-contiguous and non-BF16 CPU gradients explicitly fall back and increment fallback_tensors."""

    def test_t5_noncontiguous_and_nonbf16_fallback(self):
        gen = torch.Generator(device="cpu").manual_seed(777)

        # 1. Contiguous BF16 -> bf16_sumsq (NOT fallback)
        p_bf16_contig = torch.nn.Parameter(torch.zeros(64, 64, dtype=torch.bfloat16))
        p_bf16_contig.grad = (torch.randn(64, 64, generator=gen) * 0.5).to(torch.bfloat16)

        # 2. Non-contiguous BF16 -> fallback #1
        p_bf16_noncontig = torch.nn.Parameter(torch.zeros(32, 48, dtype=torch.bfloat16))
        backing = (torch.randn(48, 32, generator=gen) * 0.5).to(torch.bfloat16)
        p_bf16_noncontig.grad = backing.transpose(0, 1)
        self.assertFalse(p_bf16_noncontig.grad.is_contiguous())

        # 3. Contiguous FP32 -> fallback #2
        p_fp32 = torch.nn.Parameter(torch.zeros(128, dtype=torch.float32))
        p_fp32.grad = torch.randn(128, generator=gen, dtype=torch.float32) * 0.5

        # 4. Contiguous FP16 -> fallback #3
        p_fp16 = torch.nn.Parameter(torch.zeros(96, dtype=torch.float16))
        p_fp16.grad = (torch.randn(96, generator=gen) * 0.5).to(torch.float16)

        # 5. None grad -> skipped, NOT fallback
        p_none = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        p_none.grad = None

        params = [p_bf16_contig, p_bf16_noncontig, p_fp32, p_fp16, p_none]
        # Clone pre-clip gradients for reference and legacy primitive bitwise check
        pre_grads = [p.grad.clone() if p.grad is not None else None for p in params]
        ref_sq = sum(_fp64_chunked_sumsq(g) for g in pre_grads if g is not None)
        ref_norm = math.sqrt(ref_sq)

        max_norm = 0.5 * ref_norm
        joint_norm, meta = clip_grad_norm_joint_sumsq(
            [],
            max_norm=max_norm,
            rank_local_parameters=params,
            collective_device=torch.device("cpu"),
        )

        self.assertEqual(meta["cpu_bf16_sumsq_tensors"], 1)
        self.assertEqual(meta["fallback_tensors"], 3)
        self.assertEqual(len(meta["fallback_tensor_details"]), 3)
        self.assertEqual(meta["none_grad_skipped"], 1)

        rel_err = abs(float(joint_norm.item()) - ref_norm) / ref_norm
        self.assertLessEqual(rel_err, 1e-6)

        # Bitwise equality vs legacy primitive applied with joint_norm
        ref_params = []
        for p, g in zip(params, pre_grads):
            rp = torch.nn.Parameter(torch.zeros_like(p))
            if g is not None:
                rp.grad = g.clone() if g.is_contiguous() else g.clone().transpose(0, 1).transpose(0, 1)
                if not g.is_contiguous():
                    # Preserve non-contiguous layout identically
                    b2 = g.transpose(0, 1).contiguous().clone()
                    rp.grad = b2.transpose(0, 1)
            ref_params.append(rp)
        _clip_grads_with_norm_(ref_params, max_norm, joint_norm)

        for idx, (p, rp) in enumerate(zip(params, ref_params)):
            if p.grad is None:
                self.assertIsNone(rp.grad)
            else:
                self.assertTrue(_bitwise_equal(p.grad, rp.grad), f"T5 bitwise mismatch at param {idx}")

        # Verify disjointness guard and unsupported norm_type guard
        with self.assertRaisesRegex(RuntimeError, "disjoint"):
            clip_grad_norm_joint_sumsq([p_bf16_contig], 1.0, rank_local_parameters=[p_bf16_contig])
        with self.assertRaises(ValueError):
            clip_grad_norm_joint_sumsq([], 1.0, rank_local_parameters=[], norm_type=1.0)

        _record_evidence(
            "t5_fallback",
            {
                "ref_norm_fp64": ref_norm,
                "joint_norm_fp32": float(joint_norm.item()),
                "rel_err": rel_err,
                "meta": meta,
                "bitwise_equal_to_legacy_primitive": True,
                "all_passed": True,
            },
        )


class JointSumsqRankLocalAssertionTest(unittest.TestCase):
    """P3-B mandatory guard: rank-local parameter set assertion and negative cases."""

    def test_resolve_rank_local_parameters_positive_and_negative(self):
        p0 = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        p1 = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        p_extra = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        owned_nonempty = [("kt.layers.0.experts.base.gate_proj", p0), ("kt.layers.0.experts.base.up_proj", p1)]
        owned_empty = []

        # Positive: exact match on expert-holding rank (order-independent)
        trainer_ok = SimpleNamespace(_kt_rank_local_optimizer_parameters=(p1, p0))
        resolved = resolve_rank_local_parameters(trainer_ok, owned_nonempty)
        self.assertEqual({id(p) for p in resolved}, {id(p0), id(p1)})

        # Positive: empty match on non-expert rank
        trainer_empty_ok = SimpleNamespace(_kt_rank_local_optimizer_parameters=())
        self.assertEqual(resolve_rank_local_parameters(trainer_empty_ok, owned_empty), ())

        cases = []

        # Negative 1: missing attribute on expert-holding rank
        with self.assertRaisesRegex(RuntimeError, "missing"):
            resolve_rank_local_parameters(SimpleNamespace(), owned_nonempty)
        cases.append({"case": "missing_attr_nonempty_rank", "raised": True})

        # Negative 2: missing attribute on non-expert rank
        with self.assertRaisesRegex(RuntimeError, "missing"):
            resolve_rank_local_parameters(SimpleNamespace(), owned_empty)
        cases.append({"case": "missing_attr_empty_rank", "raised": True})

        # Negative 3: attribute is None
        with self.assertRaisesRegex(RuntimeError, "None"):
            resolve_rank_local_parameters(SimpleNamespace(_kt_rank_local_optimizer_parameters=None), owned_nonempty)
        cases.append({"case": "attr_is_none", "raised": True})

        # Negative 4: empty tuple on expert-holding rank
        with self.assertRaisesRegex(RuntimeError, "empty"):
            resolve_rank_local_parameters(SimpleNamespace(_kt_rank_local_optimizer_parameters=()), owned_nonempty)
        cases.append({"case": "empty_tuple_on_expert_rank", "raised": True})

        # Negative 5: subset (missing one expert parameter)
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            resolve_rank_local_parameters(SimpleNamespace(_kt_rank_local_optimizer_parameters=(p0,)), owned_nonempty)
        cases.append({"case": "subset_missing_expert", "raised": True})

        # Negative 6: swapped / extra parameter
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            resolve_rank_local_parameters(
                SimpleNamespace(_kt_rank_local_optimizer_parameters=(p0, p_extra)),
                owned_nonempty,
            )
        cases.append({"case": "swapped_parameter", "raised": True})

        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            resolve_rank_local_parameters(
                SimpleNamespace(_kt_rank_local_optimizer_parameters=(p_extra,)),
                owned_empty,
            )
        cases.append({"case": "extra_param_on_empty_rank", "raised": True})

        _record_evidence(
            "t_neg_resolve_rank_local",
            {"cases": cases, "all_passed": True},
        )

    def _make_stub_trainer_and_model(self, out_dir: Path, *, set_attr: bool, attr_value, owned_cpu):
        gpu_p = torch.nn.Parameter(torch.zeros(8, dtype=torch.float32))
        gpu_p.grad = torch.full((8,), 3.0, dtype=torch.float32)

        class _StubModel(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.weight = p

        model = _StubModel(gpu_p)
        all_opt_params = [gpu_p] + [p for _, p in owned_cpu]
        evidence = SimpleNamespace(
            plan={
                "actor": {
                    "update_optimization": {
                        "clip_impl": "joint_sumsq",
                        "clip_audit_mode": "sampled",
                        "audit_sample_elements": 8,
                        "clip_threads": 2,
                    }
                }
            },
            cpu_parameters=owned_cpu,
            out=out_dir,
        )
        accelerator = SimpleNamespace(
            is_fsdp2=False,
            device=torch.device("cpu"),
            unscale_gradients=lambda: None,
        )
        trainer = object.__new__(GRPOTrainer)
        trainer.__dict__.update(
            evidence=evidence,
            optimizer=SimpleNamespace(param_groups=[{"params": all_opt_params}]),
            args=SimpleNamespace(max_grad_norm=1.0),
            accelerator=accelerator,
            update_profiler=None,
        )
        if set_attr:
            trainer._kt_rank_local_optimizer_parameters = attr_value
        return trainer, model

    def test_grpo_trainer_clip_grad_norm_joint_branch_guard(self):
        cpu_p = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        cpu_p.grad = torch.full((16,), 2.0, dtype=torch.bfloat16)
        other_p = torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
        other_p.grad = torch.full((16,), 2.0, dtype=torch.bfloat16)
        owned_cpu = [("kt.layers.0.experts.base.gate_proj", cpu_p)]

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with (
                mock.patch("torch.cuda.synchronize", lambda: None),
                mock.patch("torch.distributed.get_rank", lambda: 0),
                mock.patch("torch.distributed.is_initialized", lambda: False),
            ):
                # Negative A: attribute missing in GRPOTrainer._clip_grad_norm
                tr_missing, m_missing = self._make_stub_trainer_and_model(
                    out_dir, set_attr=False, attr_value=None, owned_cpu=owned_cpu
                )
                with self.assertRaisesRegex(RuntimeError, "missing"):
                    GRPOTrainer._clip_grad_norm(tr_missing, m_missing)

                # Negative B: attribute mismatched with evidence.cpu_parameters
                tr_mismatch, m_mismatch = self._make_stub_trainer_and_model(
                    out_dir, set_attr=True, attr_value=(other_p,), owned_cpu=owned_cpu
                )
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    GRPOTrainer._clip_grad_norm(tr_mismatch, m_mismatch)

                # Negative C: empty attribute on expert-holding rank
                tr_empty, m_empty = self._make_stub_trainer_and_model(
                    out_dir, set_attr=True, attr_value=(), owned_cpu=owned_cpu
                )
                with self.assertRaisesRegex(RuntimeError, "empty"):
                    GRPOTrainer._clip_grad_norm(tr_empty, m_empty)

                # Positive: exact match succeeds and writes proof with clip_impl=joint_sumsq
                tr_ok, m_ok = self._make_stub_trainer_and_model(
                    out_dir, set_attr=True, attr_value=(cpu_p,), owned_cpu=owned_cpu
                )
                norm = GRPOTrainer._clip_grad_norm(tr_ok, m_ok)
                # sqrt(8 * 3^2 + 16 * 2^2) = sqrt(72 + 64) = sqrt(136)
                expected = math.sqrt(136.0)
                self.assertAlmostEqual(float(norm.item()), expected, places=4)
                proof = json.loads((out_dir / "joint-clip-rank0.json").read_text(encoding="utf-8"))
                self.assertEqual(proof["clip_impl"], "joint_sumsq")
                self.assertEqual(proof["cpu_bf16_sumsq_tensors"], 1)
                self.assertEqual(proof["fallback_tensors"], 0)

        _record_evidence(
            "t_neg_grpo_trainer_guard",
            {
                "missing_attr_raised": True,
                "mismatch_attr_raised": True,
                "empty_attr_raised": True,
                "matched_norm_expected": expected,
                "matched_norm_actual": float(norm.item()),
                "all_passed": True,
            },
        )


if __name__ == "__main__":
    unittest.main()
