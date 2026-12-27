import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ktrl.configs.recipe import plan_reward
from ktrl.trainer import online_batch
from ktrl.trainer.reward.custom_reward import load_custom_reward

# The arguments are out of order because veRL passes them by keyword.
REWARD = '''
def number(solution_str, ground_truth, data_source, extra_info, *, bonus=0.0):
    return (1 if ground_truth in solution_str else 0) + bonus

def record(data_source, solution_str, ground_truth, extra_info=None):
    seen = extra_info.setdefault("seen", 0)
    extra_info["seen"] += 1
    return {"score": len(solution_str), "uid": data_source, "reward": extra_info.get("level"), "ground_truth": ground_truth, "seen": seen}

def constant(data_source, solution_str, ground_truth, extra_info, value):
    return value

def fails(**arguments):
    raise KeyError("lost")

async def waits(data_source, solution_str, ground_truth, extra_info):
    return 1.0

def two(solution_str, ground_truth):
    return 1.0

not_a_function = 3
'''


class CustomRewardCase(unittest.TestCase):
    def setUp(self):
        self.folder = self.new_folder()
        (self.folder / "rewards.py").write_text(REWARD)

    def new_folder(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def reward(self, function="number", **changes):
        return plan_reward(dict(name="custom", path="rewards.py", function=function, **changes), self.folder)


class RecipeTest(CustomRewardCase):
    def test_resolved_entry(self):
        reward = self.reward(kwargs=dict(bonus=0.5))
        self.assertEqual((reward["name"], reward["path"], reward["function"], reward["kwargs"], len(reward["sha256"])),
                         ("custom", str(self.folder / "rewards.py"), "number", dict(bonus=0.5), 64))
        self.assertEqual(self.reward()["kwargs"], {})

    def test_errors(self):
        for changes, message in ((dict(path="missing.py"), "reward.path: missing file"), (dict(path=None), "reward.path"),
                                 (dict(function="not a name"), "reward.function must be the name"), (dict(kwargs=[1]), "reward.kwargs"),
                                 (dict(typo=1), "unknown field"), (dict(database_root="."), "custom does not use database_root")):
            with self.subTest(changes), self.assertRaisesRegex(ValueError, message):
                plan_reward({**dict(name="custom", path="rewards.py", function="number"), **changes}, self.folder)
        for name in ("auto", "sql_execution"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"{name} does not use function, path"):
                plan_reward(dict(name=name, path="rewards.py", function="number"), self.folder)


class LoadTest(CustomRewardCase):
    def test_functions_that_can_never_work(self):
        for function, kwargs, message in (("missing", {}, "does not define missing"), ("waits", {}, "async"), ("two", {}, "must accept data_source"),
                                          ("number", dict(typo=1), "must accept .*typo"), ("not_a_function", {}, "not a callable")):
            with self.subTest(function), self.assertRaisesRegex(ValueError, message):
                load_custom_reward(self.reward(function, kwargs=kwargs))

    def test_file_changed_during_the_run(self):
        reward = self.reward()
        load_custom_reward(reward)
        (self.folder / "rewards.py").write_text(REWARD + "# edited\n")
        with self.assertRaisesRegex(RuntimeError, "changed after the recipe was read"):
            load_custom_reward(reward)


class ScoreTest(CustomRewardCase):
    def score(self, reward, responses=("no", "yes!"), source="my_data", **settings):
        """One prompt with two answers, through the same function as a training round."""
        out = self.new_folder()
        (out / "rollout").mkdir()
        question = dict(prompt=[1], ground_truth="yes", data_source=source, dataset_row=7, group="q", extra_info=dict(level=3))
        (out / "prompts.json").write_text(json.dumps([question]))
        (out / "round.json").write_text(json.dumps({**dict(
            max_response_tokens=9, overlong_buffer_tokens=0, responses_per_prompt=2, prompts_per_step=1,
            responses_per_update=2, policy_version="v0", reward=reward), **settings}))
        for wave, text in enumerate(responses):
            ids = [ord(letter) for letter in text]
            (out / f"rollout/m4-w{wave}-q00.json").write_text(json.dumps(dict(output_ids=ids, meta_info=dict(
                id=f"m4-w{wave}-q00", completion_tokens=len(ids), prompt_tokens=1, finish_reason=dict(type="stop"),
                output_token_logprobs=[[-0.1, token] for token in ids]))))
        tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids)))
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
            online_batch.score(out, "unused")
        return [json.loads((out / "batch" / f"{name}.json").read_text()) for name in ("rewards", "fixed-rows", "batch-audit")]

    def test_number_and_kwargs(self):
        details, rows, audit = self.score(self.reward(kwargs=dict(bonus=0.25)))
        self.assertEqual([(d["score"], d["reward"], d["info"]) for d in details], [(0.25, 0.25, {}), (1.25, 1.25, {})])
        self.assertEqual([r["reward"] for r in rows], [0.25, 1.25])
        self.assertTrue(rows[0]["advantage"] < 0 < rows[1]["advantage"])
        self.assertIn("number from " + str(self.folder / "rewards.py"), audit["reward_recipe"])
        self.assertEqual(audit["reward_config"], self.reward(kwargs=dict(bonus=0.25)))

    def test_dictionary(self):
        """The extra keys may repeat KTRL's own names, and changes to extra_info do not reach the next answer."""
        details, _, _ = self.score(self.reward("record"))
        self.assertEqual([(d["uid"], d["score"], d["reward"]) for d in details], [("m4-w0-q00", 2.0, 2.0), ("m4-w1-q00", 4.0, 4.0)])
        self.assertEqual([d["info"] for d in details], [dict(uid="my_data", reward=3, ground_truth="yes", seen=0)] * 2)

    def test_data_of_a_built_in_type(self):
        """The function replaces the SQL scorer, so it needs no database."""
        details, _, _ = self.score(self.reward(), source="synsql")
        self.assertEqual([d["score"] for d in details], [0.0, 1.0])
        self.assertEqual([p["data_source"] for p in DataTest.prepare(self, DataTest.rows(self, "synsql", "synsql"), self.reward())], ["synsql"] * 2)

    def test_overlong_penalty_is_added(self):
        details, _, _ = self.score(self.reward(), max_response_tokens=4, overlong_buffer_tokens=2)
        self.assertEqual([(d["score"], d["overlong_reward"], d["reward"]) for d in details], [(0.0, 0, 0.0), (1.0, -1.0, 0.0)])

    def test_unusable_results_name_the_data_row(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value), self.assertRaisesRegex(ValueError, f"returned {value} for data row 7"):
                self.score(self.reward("constant", kwargs=dict(value=value)))
        for value in (None, {"acc": 1}, "good"):
            with self.subTest(value), self.assertRaisesRegex(RuntimeError, "constant failed on data row 7"):
                self.score(self.reward("constant", kwargs=dict(value=value)))
        with self.assertRaisesRegex(RuntimeError, "fails failed on data row 7") as caught:
            self.score(self.reward("fails"))
        self.assertIsInstance(caught.exception.__cause__, KeyError)


class DataTest(CustomRewardCase):
    def rows(self, *sources, **changes):
        return [{**dict(prompt=[1], data_source=source, reward_model=dict(ground_truth="1")), **changes} for source in sources]

    def test_other_data_is_refused_instead_of_skipped(self):
        select = lambda rows, name="auto": online_batch.select_prompts(rows, list, 1, 1, 9, name)
        with self.assertRaisesRegex(ValueError, "Data row 0 has data_source 'gsm8k', but reward.name=auto only scores math_dapo, hotpotqa. Use reward.name=custom"):
            select(self.rows("gsm8k"))
        with self.assertRaisesRegex(ValueError, "'synsql'.*Use reward.name=sql_execution"):
            select(self.rows("synsql"))
        with self.assertRaisesRegex(ValueError, "data_source None"):
            select(self.rows("math_dapo", data_source=None))
        for name in ("auto", "custom"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "Data row 0 has no reward_model.ground_truth"):
                select(self.rows("math_dapo", reward_model=None), name)
        self.assertNotIn("extra_info", select(self.rows("math_dapo", extra_info=dict(level=3)))[0])

    def test_long_prompts_are_still_skipped(self):
        rows = self.rows("math_dapo", "math_dapo", prompt=[1] * 10) + self.rows("math_dapo")
        self.assertEqual([row["dataset_row"] for row in online_batch.select_prompts(rows, list, 3, 1, 9)], [2])

    def prepare(self, rows, reward):
        import pyarrow as pa
        import pyarrow.parquet as pq
        out = self.new_folder()
        pq.write_table(pa.Table.from_pylist(rows), out / "rows.parquet")
        tokenizer = SimpleNamespace(apply_chat_template=lambda prompt, **_: prompt)
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
            online_batch.prepare(out, "model", out / "rows.parquet", 2, 1, 9, reward=reward)
        return sorted(json.loads((out / "prompts.json").read_text()), key=lambda row: row["dataset_row"])

    def test_parquet(self):
        prompts = self.prepare(self.rows("a", "b", extra_info=dict(level=3)), self.reward())
        self.assertEqual([(p["data_source"], p["extra_info"]) for p in prompts], [("a", dict(level=3)), ("b", dict(level=3))])
        bare = [dict(prompt=[1], reward_model=dict(ground_truth="1"))] * 2
        self.assertEqual([(p["data_source"], p["extra_info"]) for p in self.prepare(bare, self.reward())], [(None, {})] * 2)

    def test_broken_function_fails_before_the_service_starts(self):
        with self.assertRaisesRegex(ValueError, "does not define missing"):
            self.prepare(self.rows("a", "b"), self.reward("missing"))


if __name__ == "__main__":
    unittest.main()
