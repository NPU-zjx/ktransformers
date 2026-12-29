"""Which generated text reaches the environment, and whether the recipe describes the data that is used."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import threading
import time
import types
import unittest
from unittest.mock import patch

from ktrl.configs.recipe import _plan_multiturn
from ktrl.trainer import online_batch
from ktrl.trainer.multiturn.environment import environment_factory
from ktrl.trainer.multiturn.rollout import MultiturnAgent, run_multiturn_rollout_and_score
from ktrl.trainer.multiturn.seventask import SevenTaskEnvironment

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "ktrl"
SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]


class Tokenizer:
    """One token per character, with Qwen3's chat template: thinking off adds an empty, closed thought."""

    eos_token_id, pad_token_id = 1, 4

    def encode(self, text, add_special_tokens=False):
        parts = re.split("(" + "|".join(map(re.escape, SPECIAL)) + ")", text)
        return [i for p in parts for i in ([SPECIAL.index(p)] if p in SPECIAL else [ord(c) + 10 for c in p])]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(SPECIAL[i] if i < 10 else chr(i - 10) for i in ids)

    def convert_tokens_to_ids(self, token):
        return SPECIAL.index(token)

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=True, enable_thinking=True, **_):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n" + ("" if enable_thinking else "<think>\n\n</think>\n\n")
        return self.encode(text) if tokenize else text


class Environment:
    """Two turns. The reward counts the actions that arrived."""

    tools, max_action_tokens = None, 500

    def __init__(self, row, replies=1, fail_at=None):
        self.messages, self.actions, self.turn = list(row["prompt"]), [], 0
        self.replies, self.fail_at, self.closed = replies, fail_at, False

    def step(self, action):
        self.turn += 1
        if self.turn == self.fail_at:
            raise OSError("simulator died")
        if action is not None:
            self.actions.append(action)
        self.messages += [dict(role="assistant", content=action or "")]
        self.messages += [dict(role="user", content=f"Reply {i}.") for i in range(self.replies)]
        return self.turn == 2

    def reward(self):
        return float(len(self.actions))

    def close(self):
        self.closed = True


PROMPT = [dict(role="system", content="Play."), dict(role="user", content="A room.")]
THOUGHT = "<think>\nHm.\n</think>\n\n"


class Service:
    """Answers every request with answer(prompt text)."""

    def __init__(self, tokenizer, answer):
        self.tokenizer, self.answer, self.prompts = tokenizer, answer, []

    def call(self, path, payload, timeout):
        self.prompts.append(self.tokenizer.decode(payload["input_ids"]))
        ids = self.tokenizer.encode(self.answer(self.prompts[-1]))
        return dict(output_ids=ids, meta_info=dict(output_token_logprobs=[[-0.5, i, None] for i in ids]))


class EpisodeTest(unittest.TestCase):
    def play(self, text, *, thinking=True, extra_info=None, environment=Environment, **options):
        tokenizer, played = Tokenizer(), []
        service = Service(tokenizer, lambda prompt: text)

        def start(row):
            played.append(environment(row, **options))
            return played[-1]
        with ThreadPoolExecutor(1) as threads:
            agent = MultiturnAgent(tokenizer=tokenizer, client=service, make_environment=start, request_threads=threads,
                                   prompt_length=500, response_length=2000, sampling_params={}, enable_thinking=thinking)
            result = asyncio.run(agent.run_episode(uid="u", group="g", raw_prompt=PROMPT, policy_version="v0",
                                                   extra_info=extra_info or {}))
        self.assertEqual(result["action_turns"] * len(tokenizer.encode(text)), sum(result["response_mask"]))
        for prompt in service.prompts:
            self.assertEqual(prompt.endswith("<think>\n\n</think>\n\n"), not thinking)
        return played[0], result, service.prompts

    def outcome(self, text, thinking):
        environment, result, _ = self.play(text, thinking=thinking)
        self.assertTrue(environment.closed)
        self.assertEqual((result["action_turns"], result["stop_reason"]), (2, "env_done"))
        return environment.actions, result["unclosed_think"], result["reward"]

    def test_thinking_on(self):
        self.assertEqual(self.outcome(THOUGHT + "look<|im_end|>", True), (["look"] * 2, 0, 2.0))
        for unfinished in ("<think>\nHm.", "look<|im_end|>"):
            self.assertEqual(self.outcome(unfinished, True), ([], 2, 0.0))

    def test_thinking_off(self):
        """The prompt already closed the thought, so the whole answer is the action."""
        self.assertEqual(self.outcome("look<|im_end|>", False), (["look"] * 2, 0, 2.0))

    def test_model_thinks_although_thinking_is_off(self):
        self.assertEqual(self.outcome("<think>Hm.</think>look<|im_end|>", False), (["look"] * 2, 0, 2.0))
        self.assertEqual(self.outcome("<think>Hm.", False), ([], 2, 0.0))

    def test_every_reply_of_a_step_reaches_the_model(self):
        for replies in (1, 2):
            _, _, prompts = self.play(THOUGHT + "look<|im_end|>", replies=replies)
            expected = "".join(f"<|im_start|>user\nReply {i}.<|im_end|>\n" for i in range(replies))
            self.assertTrue(prompts[1].endswith("look<|im_end|>\n" + expected + "<|im_start|>assistant\n"), prompts[1])

    def test_step_without_a_reply_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "at least one reply"):
            self.play(THOUGHT + "look<|im_end|>", replies=0)

    def test_failure_during_an_episode(self):
        """Whichever step fails, the episode gets no reward and its environment is closed."""
        for step in (1, 2):
            with self.subTest(step), patch.object(Environment, "reward") as reward, patch.object(Environment, "close") as close:
                with self.assertRaisesRegex(OSError, "simulator died"):
                    self.play(THOUGHT + "look<|im_end|>", fail_at=step)
                reward.assert_not_called()
                close.assert_called_once_with()

    def test_reward_must_be_finite(self):
        with patch.object(Environment, "reward", lambda self: float("nan")), self.assertRaisesRegex(ValueError, "reward nan"):
            self.play(THOUGHT + "look<|im_end|>")

    def test_seventask_episode(self):
        class SharedEpisode(Environment):
            def __init__(self, task, game, split, bundle, bridge_python, env):
                super().__init__(dict(prompt=PROMPT))
                self.state, started[:] = {}, [task, game, split, bridge_python]

            def step(self, action):
                if not isinstance(action, str):
                    raise TypeError("Expected a decoded model action string")
                done = super().step(action)
                self.state = dict(done=done)
                return self.messages[-2:], None, done

            def invalid_thought(self):
                return self.messages[-2:], None, super().step(None)

            final_reward = Environment.reward
        started = []
        shared_tasks = types.SimpleNamespace(TASKS={"ALFWorld": dict(max_action_tokens=9)}, SharedEpisode=SharedEpisode, verify=lambda bundle: "x")
        row = dict(benchmark_task="ALFWorld", game="g", split="train", asset_sha256="x")
        with patch.dict(sys.modules, shared_tasks=shared_tasks), TemporaryDirectory() as bundle:
            options = dict(environment=SevenTaskEnvironment, bundle=bundle, bridge_python="python")
            environment, result, _ = self.play("<think></think>go", extra_info=row, **options)
            self.assertEqual(started, ["ALFWorld", "g", "train", "python"])
            self.assertEqual((environment.episode.actions, result["reward"], result["stop_reason"]), (["go"] * 2, 2.0, "env_done"))
            self.assertEqual((result["game"], result["benchmark_task"], result["at_token_cap_turns"]), ("g", "ALFWorld", 0))
            environment, result, _ = self.play("<think>123", extra_info=row, **options)
            self.assertEqual((environment.episode.actions, result["stop_reason"]), ([], "turn_limit"))
            with self.assertRaisesRegex(ValueError, "asset digest"):
                self.play("<think></think>go", extra_info=dict(row, asset_sha256="y"), **options)
            with self.assertRaisesRegex(ValueError, "prompts disagree"):
                SevenTaskEnvironment(dict(prompt=PROMPT[:1], extra_info=row), bundle=bundle, bridge_python="python")


BROKEN = """

class Broken(GuessNumber):
    def step(self, action):
        if self.turns_left < 8 and self.target == 75:
            raise OSError("simulator died")
        return super().step(action)
"""


class CustomEnvironmentTest(unittest.TestCase):
    """The example of examples/ktrl/README.md, from the recipe to the training batch."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)

    def plan(self, **environment):
        return _plan_multiturn(dict(enabled=True, environment={**dict(path="guess_number.py", name="GuessNumber"), **environment}), EXAMPLES)

    def round(self, multiturn, answer, answers=2):
        tokenizer = Tokenizer()
        plan = dict(multiturn=multiturn, rollout={}, rollout_correction={},
                    algorithm_params=dict(norm_adv_by_std_in_grpo=True),
                    inputs=dict(responses_per_prompt=answers, max_prompt_tokens=500, max_response_tokens=2000, seed=1))
        questions = [dict(group=f"g{n}", dataset_row=i, extra_info=dict(target=n),
                          raw_prompt=[dict(role="user", content=f"Guess {n}.")]) for i, n in enumerate((50, 75))]
        audit = run_multiturn_rollout_and_score(client=Service(tokenizer, answer), out=self.out, questions=questions,
                                                plan=plan, policy_version="v0", tokenizer=tokenizer)
        return audit, json.loads((self.out / "batch" / "rewards.json").read_text())

    @staticmethod
    def bisect(prompt):
        return THOUGHT + ("75" if prompt.endswith("Higher.<|im_end|>\n<|im_start|>assistant\n") else "50") + "<|im_end|>"

    def test_round(self):
        audit, rewards = self.round(self.plan(), self.bisect)
        self.assertEqual([(r["reward"], r["action_turns"]) for r in rewards], [(1.0, 1), (1.0, 2)] * 2)
        self.assertEqual((audit["score_histogram"], audit["stop_reason_histogram"]), ({"1.0": 4}, {"env_done": 4}))

    def test_requests_at_once(self):
        """client_semaphore_cap requests run at once, beyond the 32 threads that Python provides, and never more.

        One environment is busy until then, so requests and environments may not share threads.
        """
        for cap, answers in ((40, 25), (3, 4)):
            lock, full, running, first, started = threading.Lock(), threading.Event(), [0, 0], iter([True]), []

            def start(row):
                if next(first, False):
                    started.append(full.wait(10))
                return Environment(row)

            def answer(prompt):
                with lock:
                    running[:] = running[0] + 1, max(running[1], running[0] + 1)
                    if running[0] == cap:
                        full.set()
                full.wait(5)
                time.sleep(0.02)  # Lets a request above the cap arrive.
                with lock:
                    running[0] -= 1
                return THOUGHT + "look<|im_end|>"
            with self.subTest(cap), TemporaryDirectory() as folder, \
                    patch("ktrl.trainer.multiturn.rollout.environment_factory", return_value=start):
                self.out = Path(folder)
                audit, _ = self.round({**self.plan(), "client_semaphore_cap": cap}, answer, answers)
                self.assertEqual((running, started), ([0, cap], [True]))
                self.assertEqual(audit["stop_reason_histogram"], {"env_done": 2 * answers})

    def test_kwargs(self):
        _, rewards = self.round(self.plan(kwargs=dict(turns=1)), self.bisect)
        self.assertEqual([r["reward"] for r in rewards], [1.0, 0.0] * 2)

    def test_one_failed_episode_stops_the_round(self):
        """Question 75 needs two turns, and both answers are right. A failure in the second turn must not make one of them wrong."""
        (self.out / "env.py").write_text((EXAMPLES / "guess_number.py").read_text(encoding="utf-8") + BROKEN, encoding="utf-8")
        call, corrupted = Service.call, []

        def wrong_token(service, path, payload, timeout):
            result = call(service, path, payload, timeout)
            if service.prompts[-1].count("<|im_start|>assistant") == 2 and not corrupted:
                corrupted.append(True)
                result["meta_info"]["output_token_logprobs"][3][1] += 1
            return result
        broken = self.plan(path=str(self.out / "env.py"), name="Broken")
        for plan, service, cause in ((broken, call, "OSError: simulator died"),
                                     (self.plan(), wrong_token, "ValueError: Malformed token logprob at position 3")):
            with self.subTest(cause), patch.object(Service, "call", service):
                with self.assertRaisesRegex(RuntimeError, f"Episode m4-w[01]-q01 failed.*{cause}"):
                    self.round(plan, self.bisect)
                self.assertFalse((self.out / "batch").exists())
        self.assertTrue(corrupted)

    def test_failed_round_does_not_wait_for_running_requests(self):
        running, release, finished = threading.Event(), threading.Event(), []

        def answer(prompt):
            if "Guess 50." in prompt:
                running.set()
                release.wait(20)
                finished.append(True)
                return self.bisect(prompt)
            running.wait(20)
            raise ConnectionResetError("service died")
        try:
            with self.assertRaisesRegex(RuntimeError, "ConnectionResetError: service died"):
                self.round(self.plan(), answer)
            self.assertEqual(finished, [])
        finally:
            release.set()

    def test_file_changed_during_the_run(self):
        file = self.out / "env.py"
        file.write_bytes((EXAMPLES / "guess_number.py").read_bytes())
        plan = self.plan(path=str(file))
        environment_factory(plan)
        file.write_text(file.read_text() + "# edited\n")
        with self.assertRaisesRegex(RuntimeError, "changed after the recipe was read"):
            environment_factory(plan)

    def test_recipe_errors(self):
        for changes, message in ((dict(path="missing.py"), "environment.path: missing file"), (dict(name="not a name"), "environment.name"),
                                 (dict(kwargs=[1]), "environment.kwargs"), (dict(typo=1), "unknown field")):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                self.plan(**changes)
        with self.assertRaisesRegex(ValueError, "does not define Missing"):
            environment_factory(self.plan(name="Missing"))
        for field in ("task", "split", "shared_tasks_dir", "bundle", "bridge_python", "start_index"):
            with self.subTest(field), self.assertRaisesRegex(ValueError, f"which use {field}"):
                _plan_multiturn({"enabled": True, "environment": dict(path="guess_number.py", name="GuessNumber"), field: 0}, EXAMPLES)


class RecipeTest(unittest.TestCase):
    def plan(self, **changes):
        return _plan_multiturn(dict(enabled=True, task="ALFWorld", **changes), Path("."))

    def test_optional_fields(self):
        plan = self.plan()
        self.assertEqual((plan["task"], plan["split"], plan["start_index"], plan["observer_level"]), ("ALFWorld", None, None, "formal"))
        self.assertEqual(self.plan(start_index=24, split="rows 25 to 32")["start_index"], 24)
        self.assertEqual(_plan_multiturn(dict(enabled=True, task="My environment"), Path("."))["task"], "My environment")

    def test_values_without_effect_are_refused(self):
        for name, value in dict(observer_level="audit", disable_kt_phase_profile=False, split="", start_index=-1, task="").items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "multiturn." + name):
                _plan_multiturn({**dict(enabled=True, task="ALFWorld", split="train"), name: value}, Path("."))


class DataTest(unittest.TestCase):
    def prepare(self, rows, **options):
        with TemporaryDirectory() as folder, patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
            folder = Path(folder)
            (folder / "rows.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            online_batch.prepare_multiturn(folder, "model", folder / "rows.jsonl", 2, 500, **options)
            return json.loads((folder / "prompts.json").read_text()), json.loads((folder / "prompt-provenance.json").read_text())

    def rows(self, tasks=("ALFWorld", "ALFWorld"), first=24):
        return [dict(agent_name="seventask_shared", data_source="d", prompt=[dict(role="user", content="Hi")],
                     extra_info=dict(benchmark_task=task, split="train", index=first + i)) for i, task in enumerate(tasks)]

    def test_matching_recipe(self):
        for start_index in (24, None):
            prompts, provenance = self.prepare(self.rows(), task="ALFWorld", start_index=start_index)
            self.assertEqual([p["dataset_row"] for p in prompts], [24, 25])
            self.assertEqual((provenance["task"], provenance["splits"]), ("ALFWorld", ["train"]))

    def test_recipe_describes_other_data(self):
        with self.assertRaisesRegex(ValueError, "multiturn.task is 'EnvScaler', but row 0 .* belongs to 'ALFWorld'"):
            self.prepare(self.rows(), task="EnvScaler")
        with self.assertRaisesRegex(ValueError, "row 1 .* belongs to 'ScienceWorld'"):
            self.prepare(self.rows(("ALFWorld", "ScienceWorld")), task="ALFWorld")
        with self.assertRaisesRegex(ValueError, "start_index is 64, but rows.jsonl starts at index 24"):
            self.prepare(self.rows(), task="ALFWorld", start_index=64)

    def test_unused_rows_may_belong_to_another_environment(self):
        self.prepare(self.rows(("ALFWorld", "ALFWorld", "ScienceWorld")), task="ALFWorld")

    def test_rows_of_a_custom_environment(self):
        """Only the prompt is required, and extra_info.index has no special meaning."""
        rows = [dict(prompt=[dict(role="user", content="Hi")], extra_info=dict(index="a", target=1)), dict(prompt=[dict(role="user", content="Ho")])]
        prompts, provenance = self.prepare(rows, task=None)
        self.assertEqual([(p["dataset_row"], p["group"], p["extra_info"]) for p in prompts],
                         [(0, "dataset-row-0", dict(index="a", target=1)), (1, "dataset-row-1", {})])
        self.assertEqual((provenance["task"], provenance["splits"]), (None, None))

    def test_parquet_of_a_custom_environment(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with TemporaryDirectory() as folder, patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
            folder = Path(folder)
            pq.write_table(pa.Table.from_pylist([dict(prompt=[dict(role="user", content="Hi")])] * 2), folder / "rows.parquet")
            online_batch.prepare_multiturn(folder, "model", folder / "rows.parquet", 2, 500, task=None)
            self.assertEqual(len(json.loads((folder / "prompts.json").read_text())), 2)


if __name__ == "__main__":
    unittest.main()
