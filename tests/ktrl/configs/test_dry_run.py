"""Exercise KTRL's public CLI with metadata only, without any compute runtime."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
GUARD = """
import runpy, sys
class BlockCompute:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'sglang', 'transformers', 'kt_kernel', 'accelerate', 'ray', 'verl'}:
            raise AssertionError(f'dry-run imported {fullname}')
def offline(event, args):
    if event in {'subprocess.Popen', 'os.system', 'socket.connect', 'socket.bind'}:
        raise AssertionError(event)
    if event == 'open' and str(args[0]).endswith(('.safetensors', '.bin', '.pt', '.parquet')):
        raise AssertionError(f'dry-run opened payload {args[0]}')
sys.meta_path.insert(0, BlockCompute())
sys.addaudithook(offline)
runpy.run_module('ktrl', run_name='__main__')
"""


class DryRunTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        model = self.folder / "model"
        model.mkdir()
        self.metadata = {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "text_config": {"num_hidden_layers": 40, "num_experts": 256, "num_experts_per_tok": 8},
        }
        (model / "config.json").write_text(json.dumps(self.metadata), encoding="utf-8")
        (self.folder / "train.parquet").touch()
        self.config = yaml.safe_load((ROOT / "examples/ktrl/qwen36_35b_grpo.yaml").read_text(encoding="utf-8"))
        self.config["actor_rollout_ref"]["model"]["path"] = "model"
        self.config["data"]["train_file"] = "train.parquet"

    def invoke(self, *flags, raw=None, command="run"):
        recipe = self.folder / "recipe.yaml"
        recipe.write_text(raw if raw is not None else yaml.safe_dump(self.config), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", "-c", GUARD, command, "--config", str(recipe), *flags],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )

    def test_gradient_parking(self):
        actor = self.config["actor_rollout_ref"]["actor"]
        for value in (None, {}, {"enabled": False}, {"enabled": True},
                      {"enabled": True, "overlap": False}, {"enabled": True, "min_sequence_length": 24576}):
            with self.subTest(value=value):
                if value is not None:
                    actor["gradient_parking"] = value
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 0, result.stderr)
                planned = json.loads(result.stdout)["actor"]
                if value and value.get("enabled"):
                    self.assertEqual(planned["gradient_parking"], dict(
                        enabled=True, overlap=value.get("overlap", True),
                        min_sequence_length=value.get("min_sequence_length", 1), chunk_size_mb=16))
                else:
                    self.assertNotIn("gradient_parking", planned)
        for value in ({"enabled": "true"}, {"overlap": True}, {"enabled": True, "overlap": 1},
                      {"min_sequence_length": 0}, {"chunk_size_mb": 0}, {"chunk_size_mb": 257},
                      {"unknown": 1}):
            with self.subTest(value=value):
                actor["gradient_parking"] = value
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 2)
                self.assertIn("gradient_parking", result.stderr)

    def test_defer_optimizer_restore(self):
        actor = self.config["actor_rollout_ref"]["actor"]
        key, offload = "defer_optimizer_restore", "offload_gpu_state_during_rollout"
        for value in (None, False, True):
            with self.subTest(value=value):
                actor[offload] = True
                if value is not None:
                    actor[key] = value
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 0, result.stderr)
                planned = json.loads(result.stdout)["actor"]
                if value:
                    self.assertIs(planned[key], True)
                else:
                    self.assertNotIn(key, planned)
        for value, parked in ((True, False), ("true", True), (1, True), (None, True)):
            with self.subTest(value=value, parked=parked):
                actor.update({key: value, offload: parked})
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 2)
                self.assertIn(key, result.stderr)

    def test_resume_audit_is_an_optional_boolean(self):
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIs(json.loads(result.stdout)["resume_audit"], False)
        for value in (True, False, "false", 1, None):
            with self.subTest(value=value):
                self.config["trainer"]["resume_audit"] = value
                result = self.invoke("--dry-run")
                if type(value) is bool:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIs(json.loads(result.stdout)["resume_audit"], value)
                else:
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("trainer.resume_audit must be boolean", result.stderr)

    def test_rollout_collective_keeps_cuda_graphs(self):
        rollout = self.config["actor_rollout_ref"]["rollout"]
        key = "disable_custom_all_reduce"
        for value in (None, False, True):
            with self.subTest(value=value):
                if value is not None:
                    rollout[key] = value
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 0, result.stderr)
                args = json.loads(result.stdout)["rollout"]["server_args"]
                self.assertIs(args["disable_cuda_graph"], False)
                if value is None:
                    self.assertNotIn(key, args)
                else:
                    self.assertIs(args[key], value)

    def test_rollout_collective_requires_boolean(self):
        for value in ("false", 1, None):
            with self.subTest(value=value):
                self.config["actor_rollout_ref"]["rollout"]["disable_custom_all_reduce"] = value
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 2)
                self.assertIn("rollout.disable_custom_all_reduce must be boolean", result.stderr)

    def test_verl_minibatch_epoch_plan_and_gas_validation(self):
        actor = self.config["actor_rollout_ref"]["actor"]
        actor.update(ppo_mini_batch_size=4, ppo_epochs=2)
        self.config["trainer"]["gradient_accumulation_steps"] = 2
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["actor"]["minibatch_responses"], 16)
        self.assertEqual(plan["actor"]["optimizer_steps_per_rollout"], 4)
        self.config["trainer"]["gradient_accumulation_steps"] = 4
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("GAS must equal", result.stderr)

    def test_incomplete_ppo_minibatch_fails_before_runtime(self):
        self.config["actor_rollout_ref"]["actor"]["ppo_mini_batch_size"] = 3
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("divisible", result.stderr)

    def test_optional_rollout_correction(self):
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(json.loads(result.stdout)["rollout_correction"]["rollout_is"])
        self.config["algorithm"]["rollout_correction"] = {"rollout_is": "token", "rollout_is_threshold": 1.5}
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["rollout_correction"],
                         {"bypass_mode": False, "rollout_is": "token", "rollout_is_threshold": 1.5})
        self.config["algorithm"]["rollout_correction"]["rollout_is_threshold"] = -1
        result = self.invoke("--dry-run")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("finite and positive", result.stderr)

    def test_logprob_requirements_and_sequence_is(self):
        group = self.config["actor_rollout_ref"]["rollout"]
        group["calculate_log_probs"] = False
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)["rollout"]["calculate_log_probs"])
        self.config["algorithm"]["rollout_correction"] = dict(
            rollout_is="sequence", rollout_rs="token_k1", rollout_rs_threshold=2.0)
        self.assertIn("require calculate_log_probs", self.invoke("--dry-run").stderr)
        group["calculate_log_probs"] = True
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["rollout_correction"]["rollout_rs"], "token_k1")

    def test_rollout_bypass_configuration(self):
        self.config["algorithm"]["rollout_correction"] = {"bypass_mode": True}
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)["rollout_correction"]["bypass_mode"])
        self.config["algorithm"]["rollout_correction"]["rollout_is"] = "token"
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("disable rollout_is", result.stderr)

    def test_shared_placement_and_cli_overrides(self):
        result = self.invoke("--dry-run", "--steps", "2", "--profiling", "light")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["orchestrator"], "KTRL")
        self.assertEqual(plan["active_roles"], ["rollout", "actor"])
        self.assertEqual(plan["rollout"]["backend"], "KT-SGLang")
        placement = plan["expert_placement"]
        self.assertEqual(placement["gpu"], {"count": 0, "ids_inclusive": None})
        self.assertEqual(placement["cpu"], {"count": 256, "ids_inclusive": [0, 255]})
        self.assertEqual(plan["rollout"]["expert_placement"], placement)
        self.assertEqual(plan["actor"]["expert_placement"], placement)
        self.assertFalse(plan["rollout"]["server_args"]["kt_enable_dynamic_expert_update"])
        self.assertEqual(plan["rollout"]["server_args"]["kt_gpu_prefill_token_threshold"], 0)
        self.assertEqual(plan["actor"]["strategy"], "fsdp2")
        self.assertEqual(plan["actor"]["expert_placement"]["cpu"]["count"], 256)
        self.assertEqual(plan["max_updates"], 2)
        self.assertEqual(plan["profiling"]["preset"], "light")
        self.assertEqual(plan["inputs"]["responses_per_update"], 32)
        self.assertEqual(plan['gradient_accumulation_steps'],4)
        self.assertEqual(plan['inputs']['max_response_tokens'],8192)
        self.assertEqual(plan['inputs']['context_length'],9216)
        self.assertEqual(plan["model"]["path"], str(self.folder / "model"))

    def test_legacy_recipe_and_mismatch_before_any_generation(self):
        del self.config["expert_placement"]
        group = self.config["actor_rollout_ref"]
        for name in ("actor", "rollout"):
            group[name]["kt_num_gpu_experts"] = 0
        self.assertEqual(self.invoke("--dry-run").returncode, 0)
        group["rollout"]["kt_num_gpu_experts"] = 32
        for command, flags in (
            ("run", ["--dry-run"]),
            ("rollout", ["--output-dir", str(self.folder / "unused"), "--prompt-file", str(self.folder / "prompt.json")]),
        ):
            result = self.invoke(*flags, command=command)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("same expert placement", result.stderr)
            self.assertFalse((self.folder / "unused").exists())

    def test_nonzero_shared_policy_and_different_strategy_are_rejected(self):
        self.config["expert_placement"]["gpu_experts_per_layer"] = 32
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires 0 GPU routed experts", result.stderr)
        self.config["expert_placement"]["gpu_experts_per_layer"] = 0
        self.config["actor_rollout_ref"]["rollout"]["kt_expert_placement_strategy"] = "frequency"
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("kt_expert_placement_strategy", result.stderr)

    def test_invalid_placements_and_backends(self):
        for role, key, bad in (
            ("rollout", "kt_num_gpu_experts", 257), ("rollout", "kt_num_gpu_experts", True),
            ("actor", "kt_num_gpu_experts", 1), ("actor", "strategy", "fsdp"),
            ("rollout", "name", "vllm"), ("rollout", "kt_num_gpu_exprts", 0),
        ):
            with self.subTest(role=role, key=key, bad=bad):
                options = self.config["actor_rollout_ref"][role]
                original = options.copy()
                options[key] = bad
                result = self.invoke("--dry-run")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(key, result.stderr)
                self.assertEqual(result.stdout, "")
                self.config["actor_rollout_ref"][role] = original

    def test_duplicate_keys_and_missing_metadata(self):
        result = self.invoke("--dry-run", raw="actor_rollout_ref: {}\nactor_rollout_ref: {}\n")
        self.assertEqual(result.returncode, 2)
        self.assertIn("duplicate key", result.stderr)
        (self.folder / "model/config.json").unlink()
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("config.json", result.stderr)

    def test_execution_requires_profiling_and_output(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 2)
        self.assertIn("Online execution requires --output-dir", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rejects_unimplemented_reference_role(self):
        self.config["actor_rollout_ref"]["ref"]["enabled"] = True
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 2)
        self.assertIn("ref.enabled=true is unsupported", result.stderr)

    def test_full_dataset_update_count(self):
        del self.config["trainer"]["optimizer_schedule_steps"]
        result = self.invoke("--dry-run", "--steps", "1672")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["max_updates"], 1672)
        self.assertEqual(plan["optimizer_schedule_steps"], 1672)
        self.assertEqual(plan["inputs"]["responses_per_update"], 32)

    def test_non_baseline_runtime_and_batch_shape(self):
        roles = self.config["actor_rollout_ref"]
        roles["actor"].update(world_size=2, learning_rate=0.000003)
        roles["rollout"].update(tp_size=1, mem_fraction_static=0.5)
        self.config["trainer"]["gradient_accumulation_steps"] = 3
        self.config["data"].update(prompts_per_step=2, responses_per_prompt=3,
                                   max_response_tokens=17, max_prompt_tokens=32, context_length=64,
                                   overlong_buffer_tokens=4)
        self.config["runtime"] = {"python": sys.executable, "actor_pythonpath": ["model"],
                                  "cuda_visible_devices": "3,5"}
        result = self.invoke("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["runtime"]["actor_pythonpath"], [str(self.folder / "model")])
        self.assertFalse(plan["runtime"]["require_precision_gate"])
        self.assertEqual(plan["runtime"]["cuda_visible_devices"], "3,5")
        self.assertEqual(plan["actor"]["world_size"], 2)
        self.assertEqual(plan["rollout"]["server_args"]["tp_size"], 1)
        self.assertEqual(plan["inputs"]["responses_per_update"], 6)
        self.assertEqual(plan["inputs"]["max_response_tokens"], 17)
