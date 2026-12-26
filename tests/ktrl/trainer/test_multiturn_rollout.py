"""Which generated text reaches the environment, and whether the recipe describes the data that is used."""

import asyncio
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

from ktrl.configs.recipe import _plan_multiturn
from ktrl.trainer import online_batch
from ktrl.trainer.multiturn.rollout import KtrlSharedAgent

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


class Episode:
    """Two turns. The reward counts the actions that arrived."""

    def __init__(self, *_):
        self.messages = [dict(role="system", content="Play."), dict(role="user", content="A room.")]
        self.tools, self.state, self.turn, self.actions = None, {}, 0, []

    def step(self, action):
        self.actions.append(action)
        return self.reply(action, "Done.")

    def invalid_thought(self):
        return self.reply("", "No action was executed.")

    def reply(self, action, observation):
        self.turn += 1
        self.messages += [dict(role="assistant", content=action), dict(role="user", content=observation)]
        self.state = dict(done=self.turn == 2)
        return self.messages[-2:], None, self.state["done"]

    def final_reward(self):
        return float(len(self.actions))

    def close(self):
        pass


class AnswerTest(unittest.TestCase):
    def play(self, text, *, thinking):
        tokenizer, prompts, episodes = Tokenizer(), [], []

        def call(path, payload, timeout):
            prompts.append(tokenizer.decode(payload["input_ids"]))
            ids = tokenizer.encode(text)
            return dict(output_ids=ids, meta_info=dict(output_token_logprobs=[[-0.5, i, None] for i in ids]))

        def start(*args):
            episodes.append(Episode(*args))
            return episodes[-1]
        shared_tasks = types.SimpleNamespace(TASKS={"New": dict(max_action_tokens=500)}, SharedEpisode=start, verify=lambda bundle: "x")
        with patch.dict(sys.modules, shared_tasks=shared_tasks), TemporaryDirectory() as bundle:
            agent = KtrlSharedAgent(tokenizer=tokenizer, client=types.SimpleNamespace(call=call), semaphore=asyncio.Semaphore(1),
                                    prompt_length=500, response_length=2000, sampling_params={}, enable_thinking=thinking,
                                    bundle=bundle, bridge_python="python")
            result = asyncio.run(agent.run_episode(
                uid="u", group="g", raw_prompt=Episode().messages, policy_version="v0", base_seed=1,
                extra_info=dict(benchmark_task="New", game="g", split="train", asset_sha256="x")))
        self.assertEqual(sum(result["response_mask"]), 2 * len(tokenizer.encode(text)))
        self.assertEqual(result["action_turns"], 2)
        for prompt in prompts:
            self.assertEqual(prompt.endswith("<think>\n\n</think>\n\n"), not thinking)
        return episodes[0].actions, result["unclosed_think"], result["reward"]

    def test_thinking_on(self):
        self.assertEqual(self.play("<think>\nHm.\n</think>\n\nlook<|im_end|>", thinking=True), (["look"] * 2, 0, 2.0))
        for unfinished in ("<think>\nHm.", "look<|im_end|>"):
            self.assertEqual(self.play(unfinished, thinking=True), ([], 2, 0.0))

    def test_thinking_off(self):
        """The prompt already closed the thought, so the whole answer is the action."""
        self.assertEqual(self.play("look<|im_end|>", thinking=False), (["look"] * 2, 0, 2.0))

    def test_model_thinks_although_thinking_is_off(self):
        self.assertEqual(self.play("<think>Hm.</think>look<|im_end|>", thinking=False), (["look"] * 2, 0, 2.0))
        self.assertEqual(self.play("<think>Hm.", thinking=False), ([], 2, 0.0))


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


if __name__ == "__main__":
    unittest.main()
