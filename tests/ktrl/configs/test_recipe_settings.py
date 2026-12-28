"""Recipe settings must reach the code that uses them; none may be accepted and then ignored."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from ktrl.configs.recipe import load_plan
from ktrl.trainer.algorithm.grpo import outcome_advantages, sampling_temperature
from ktrl.trainer.online_batch import prepare, score
from ktrl.trainer.online_native import Controller, generate


ROOT = Path(__file__).resolve().parents[3]
ACTOR_ENTRIES = ("ktrl/workers/engine/fsdp/actor_update.py", "ktrl/trainer/multiturn/actor_entry.py")
ACTOR_SETUP = "ktrl/workers/engine/fsdp/actor/actor_setup.py"
ACTOR_TRAINER = "ktrl/workers/engine/fsdp/actor/actor_trainer.py"
MODEL = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "num_hidden_layers": 48, "num_experts": 128, "num_experts_per_tok": 8,
}


class ResolvedPlanTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "model").mkdir()
        (self.folder / "model/config.json").write_text(json.dumps(MODEL), encoding="utf-8")
        (self.folder / "train.parquet").touch()
        self.config = yaml.safe_load((ROOT / "examples/ktrl/qwen36_35b_grpo.yaml").read_text(encoding="utf-8"))
        self.config["actor_rollout_ref"]["model"]["path"] = "model"
        self.config["data"]["train_file"] = "train.parquet"

    def plan(self, *, rollout=(), actor=(), algorithm=()):
        config = json.loads(json.dumps(self.config))
        config["actor_rollout_ref"]["rollout"].update(rollout)
        config["actor_rollout_ref"]["actor"].update(actor)
        config["algorithm"].update(algorithm)
        path = self.folder / "recipe.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return load_plan(path)

    def test_defaults_match_the_previous_fixed_values(self):
        plan = self.plan()
        self.assertEqual([plan["rollout"][k] for k in ("temperature", "top_p", "top_k", "enable_thinking")],
                         [1.0, 1.0, -1, True])
        self.assertEqual([plan["actor"][k] for k in ("weight_decay", "betas", "clip_grad", "warmup_steps")],
                         [0.01, [0.9, 0.999], 1.0, 0])
        self.assertTrue(plan["algorithm_params"]["norm_adv_by_std_in_grpo"])

    def test_non_default_values_are_resolved(self):
        rollout = dict(temperature=0.7, top_p=0.8, top_k=20, enable_thinking=False)
        actor = dict(weight_decay=0.05, betas=[0.8, 0.95], clip_grad=0.5, warmup_steps=3)
        plan = self.plan(rollout=rollout, actor=actor, algorithm=dict(norm_adv_by_std_in_grpo=False))
        self.assertEqual({k: plan["rollout"][k] for k in rollout}, rollout)
        self.assertEqual({k: plan["actor"][k] for k in actor}, actor)
        self.assertFalse(plan["algorithm_params"]["norm_adv_by_std_in_grpo"])
        self.assertEqual(sampling_temperature(plan), 0.7)

    def test_unusable_values_are_rejected(self):
        cases = [("rollout", "temperature", 0), ("rollout", "temperature", -1), ("rollout", "top_p", 0),
                 ("rollout", "top_p", 1.1), ("rollout", "top_k", 0), ("rollout", "top_k", 1.5),
                 ("rollout", "enable_thinking", "false"), ("actor", "clip_grad", 0), ("actor", "warmup_steps", -1)]
        for section, key, value in cases:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.plan(**{section: {key: value}})

    def test_dual_clip_must_exceed_one(self):
        for value in (0, 0.5, 1, True, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "clip_ratio_c"):
                self.plan(algorithm=dict(clip_ratio_c=value))
        self.assertEqual(self.plan()["algorithm_params"]["clip_ratio_c"], 3.0)
        self.assertEqual(self.plan(algorithm=dict(clip_ratio_c=1.01))["algorithm_params"]["clip_ratio_c"], 1.01)

    def test_schedule_counts_all_updates_and_respects_explicit_budget(self):
        trainer = self.config["trainer"]
        trainer.pop("optimizer_schedule_steps")
        trainer.pop("gradient_accumulation_steps")
        trainer["steps"] = 4
        actor = dict(ppo_mini_batch_size=4, ppo_epochs=2)
        self.assertEqual(self.plan(actor=actor)["optimizer_schedule_steps"], 16)
        trainer["optimizer_schedule_steps"] = 100
        self.assertEqual(self.plan(actor=actor)["optimizer_schedule_steps"], 100)
        with self.assertRaisesRegex(ValueError, "optimizer_schedule_steps"):
            load_plan(self.folder / "recipe.yaml", steps=26)

    def test_controller_forwards_effective_steps_to_actor(self):
        self.config["trainer"].pop("optimizer_schedule_steps")
        self.config["trainer"]["steps"] = 4
        self.plan()
        config = self.folder / "recipe.yaml"
        plan = load_plan(config, steps=600)
        run = SimpleNamespace(config=config, plan=plan, steps=plan["max_updates"], checkpoint=None,
                              actor_world=8, resident_actor=False, final_model_only=False, multiturn=False,
                              runtime=None, service_pgid=1, omp_threads=None)
        with patch("ktrl.trainer.online_native.run_worker") as worker:
            Controller.update_actor(run, SimpleNamespace(folder=self.folder, step=1))
        args = worker.call_args.args[2]
        self.assertIn("--steps", args)
        actor = load_plan(config, steps=int(args[args.index("--steps") + 1]))
        self.assertEqual(actor["optimizer_schedule_steps"], 600)
        self.assertEqual(actor["optimizer_schedule_steps"], plan["optimizer_schedule_steps"])

    def test_data_preparation_receives_the_reward(self):
        (self.folder / "rewards.py").touch()
        self.config["reward"] = dict(name="custom", path="rewards.py", function="score", kwargs=dict(bonus=1))
        plan = self.plan()
        run = SimpleNamespace(plan=plan, out=self.folder, multiturn=False, steps=1, inputs=plan["inputs"], runtime=None, omp_threads=None)
        (self.folder / "prompts.json").write_text("[]")
        with patch("ktrl.trainer.online_native.run_worker") as worker:
            Controller.prepare_prompts(run)
        arguments = worker.call_args.args[2]
        self.assertEqual(json.loads(arguments[arguments.index("--reward") + 1]), plan["reward"])
        self.assertEqual(plan["reward"]["path"], str(self.folder / "rewards.py"))

    def test_multiturn_recipe_with_a_reward(self):
        self.config["multiturn"] = dict(enabled=True, task="ALFWorld")
        self.assertEqual(self.plan()["reward"], dict(name="auto"))
        self.config["reward"] = dict(name="auto")
        with self.assertRaisesRegex(ValueError, "the environment gives the reward"):
            self.plan()

    def test_client_semaphore_cap_covers_the_running_requests(self):
        """The default is 32, and the service runs one request per episode unless max_running_requests says otherwise."""
        self.config["data"].update(prompts_per_step=8, responses_per_prompt=5)
        self.config["trainer"].pop("gradient_accumulation_steps", None)
        for multiturn, rollout, accepted in (({}, {}, False), (dict(client_semaphore_cap=40), {}, True), ({}, dict(max_running_requests=32), True),
                                             (dict(client_semaphore_cap=40), dict(max_running_requests=41), False)):
            self.config["multiturn"] = dict(enabled=True, task="ALFWorld", **multiturn)
            with self.subTest(multiturn=multiturn, rollout=rollout):
                if accepted:
                    self.assertEqual(self.plan(rollout=rollout)["multiturn"]["client_semaphore_cap"], multiturn.get("client_semaphore_cap", 32))
                else:
                    with self.assertRaisesRegex(ValueError, "client_semaphore_cap=.* must not be below rollout.max_running_requests=4"):
                        self.plan(rollout=rollout)
        self.config["multiturn"] = dict(enabled=False)
        self.plan()


class WiringTest(unittest.TestCase):
    """The controller loop and Actor entries need GPUs to run, so inspect their source instead."""

    def test_controller_forwards_rollout_settings(self):
        path = "ktrl/trainer/online_native.py"
        source = (ROOT / path).read_text(encoding="utf-8")
        call, = self.calls(path, "generate", owner=None)
        for key in ("temperature", "top_p", "top_k"):
            self.assertIn(key, ast.unparse(call))
        round_file, = [c for c in self.calls(path, "save") if "'round.json'" in ast.unparse(c.args[0])]
        self.assertIn("norm_adv_by_std_in_grpo", ast.unparse(round_file))
        switch, = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.If)
                   and "'--disable-thinking'" in ast.unparse(n.body[0])]
        self.assertEqual(ast.unparse(switch.test), "not plan['rollout']['enable_thinking']")

    def calls(self, path, name, owner="any"):
        """Calls to `name`; owner=None keeps plain functions and drops methods such as client.generate."""
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and (getattr(node.func, "id", None) == name
                     or owner and getattr(node.func, "attr", None) == name)]

    def test_both_actor_entries_use_the_controller_step_override(self):
        for path in ACTOR_ENTRIES:
            with self.subTest(path=path):
                call, = self.calls(path, "load_plan")
                self.assertIn("steps=steps", ast.unparse(call))
                self.assertTrue(any(ast.literal_eval(c.args[0]) == "--steps"
                                    for c in self.calls(path, "add_argument") if isinstance(c.args[0], ast.Constant)))

    def test_optimizer_arguments_come_from_the_plan(self):
        for path in ACTOR_ENTRIES:
            self.assertEqual(self.calls(path, "TrainingArguments"), [])
            self.assertEqual(len(self.calls(path, "training_arguments")), 1)
        call, = self.calls(ACTOR_SETUP, "TrainingArguments")
        values = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
        for key, source in (("learning_rate", "learning_rate"), ("weight_decay", "weight_decay"), ("adam_beta1", "betas"),
                            ("adam_beta2", "betas"), ("max_grad_norm", "clip_grad")):
            with self.subTest(key=key):
                self.assertTrue(values[key].startswith(f"actor['{source}']"), values[key])

    def test_scheduler_receives_warmup(self):
        call, = self.calls(ACTOR_TRAINER, "RolloutScheduler")
        self.assertIn("warmup_steps", ast.unparse(call))

    def test_every_logp_uses_the_sampling_temperature(self):
        single = [c for c in self.calls(ACTOR_ENTRIES[0], "apply") if ast.unparse(c.func) == "TokenLogProbs.apply"]
        checked = [c for c in single if "sampling_temperature" in ast.unparse(c)]
        # The remaining call is the startup self-check of the default path.
        self.assertEqual((len(single), len(checked)), (3, 2))
        call, = self.calls(ACTOR_ENTRIES[1], "compute_chunked_response_logprobs")
        self.assertIn("sampling_temperature", ast.unparse(call))
        call, = [c for c in self.calls("ktrl/checks/gradient/gradient_probe.py", "apply")
                 if ast.unparse(c.func) == "TokenLogProbs.apply"]
        self.assertIn("sampling_temperature", ast.unparse(call))


class SingleTurnTest(unittest.TestCase):
    def test_chat_template_receives_thinking_switch(self):
        for enabled in (True, False):
            seen = []

            def template(prompt, **kwargs):
                seen.append(kwargs["enable_thinking"])
                return [1, 2]

            auto = SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(apply_chat_template=template))
            rows = [{"prompt": "q", "data_source": "math_dapo", "reward_model": {"ground_truth": "1"}}]
            with TemporaryDirectory() as temp, patch.dict("sys.modules", transformers=SimpleNamespace(AutoTokenizer=auto)), \
                    patch("ktrl.trainer.online_batch.ParquetRows", return_value=rows), \
                    patch("ktrl.trainer.online_batch.file_sha256", return_value="0"):
                prepare(Path(temp), "model", "data", 1, 42, 16, enable_thinking=enabled)
                provenance = json.loads((Path(temp) / "prompt-provenance.json").read_text())
            self.assertEqual(seen, [enabled])
            self.assertEqual(provenance["enable_thinking"], enabled)

    def test_sampling_reaches_requests_and_unnormalized_advantages_reach_the_batch(self):
        sampling = dict(temperature=0.7, top_p=0.8, top_k=20)
        questions = [{"prompt": [1], "ground_truth": "10", "group": "a", "dataset_row": 0}]
        inputs = dict(seed=17, prompts_per_step=1, responses_per_prompt=4, responses_per_update=4,
                      max_response_tokens=8, overlong_buffer_tokens=0)
        requests = []

        class Client:
            def call(self, path, data, **kwargs):
                if path != "/generate":
                    return {}
                requests.append(data["sampling_params"])
                ids = [10 + int(data["rid"][4])]
                return {"output_ids": ids, "meta_info": {
                    "id": data["rid"], "completion_tokens": 1, "prompt_tokens": 1,
                    "finish_reason": {"type": "stop"}, "output_token_logprobs": [[-1.0, ids[0]]]}}

        tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens[0]))
        auto = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
        # Rewards 3, -1, -1, -1 have mean 0 and sample standard deviation 2.
        for normalize, scale in ((True, 2 + 1e-6), (False, 1)):
            with TemporaryDirectory() as temp, \
                    patch.dict("sys.modules", transformers=SimpleNamespace(AutoTokenizer=auto)), \
                    patch("ktrl.trainer.online_batch.compute_score",
                          side_effect=lambda text, target: {"score": 3 if text == target else -1}):
                out = Path(temp)
                (out / "prompts.json").write_text(json.dumps(questions))
                (out / "round.json").write_text(json.dumps(dict(
                    inputs, policy_version="v0", norm_adv_by_std_in_grpo=normalize)))
                generate(Client(), out / "rollout", questions, inputs, "v0", **sampling)
                score(out, "unused")
                rows = json.loads((out / "batch/fixed-rows.json").read_text())
            for row, reward in zip(rows, (3, -1, -1, -1)):
                self.assertAlmostEqual(row["advantage"], reward / scale, places=12)
        self.assertEqual(len(requests), 8)
        for request in requests:
            self.assertEqual({k: request[k] for k in sampling}, sampling)
            self.assertNotIn("sampling_seed", request)

    def test_unnormalized_advantage_keeps_reward_scale(self):
        self.assertEqual(outcome_advantages(["a"] * 4, [4, 0, 0, 0], 4, normalize_by_std=False), [3, -1, -1, -1])


class TemperedLogProbTest(unittest.TestCase):
    def check(self, apply, torch):
        torch.manual_seed(3)
        labels = torch.randint(0, 53, (301,))
        for temperature in (1.0, 0.7, 1.7):
            logits = torch.randn(301, 53, requires_grad=True)
            reference = logits.detach().clone().requires_grad_()
            weights = torch.randn(301)
            got = apply(logits, labels, temperature)
            wanted = (reference / temperature).log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
            torch.testing.assert_close(got, wanted, atol=2e-6, rtol=1e-5)
            (got * weights).sum().backward()
            (wanted * weights).sum().backward()
            torch.testing.assert_close(logits.grad, reference.grad, atol=2e-6, rtol=1e-4)

    def test_multi_turn(self):
        import torch
        from ktrl.trainer.multiturn.chunked_logprob import ChunkedLinearTokenLogProbs
        identity = torch.eye(53)
        self.check(lambda logits, labels, t: ChunkedLinearTokenLogProbs.apply(logits, identity, labels, 100, 1.0, t), torch)

    def test_single_turn(self):
        import torch
        from ktrl.workers.engine.fsdp.actor.logprob import TokenLogProbs
        self.check(TokenLogProbs.apply, torch)


if __name__ == "__main__":
    unittest.main()
