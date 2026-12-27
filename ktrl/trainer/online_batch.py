"""Freeze prompt metadata, then score exact live response IDs without veRL runtime."""

import argparse
from collections import Counter, defaultdict, OrderedDict
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import random
import time

from ktrl.trainer.algorithm.grpo import outcome_advantages
from ktrl.trainer.reward.custom_reward import load_custom_reward
from ktrl.trainer.reward.math_reward import compute_score
from ktrl.trainer.reward.qa_reward import compute_qa_score
from ktrl.trainer.reward.sql_reward import SqlReward, parse_ground_truth

# The data_source values that each reward.name can score. A custom function gets every row.
REWARD_SOURCES = {"auto": ("math_dapo", "hotpotqa"), "sql_execution": ("math_dapo", "hotpotqa", "synsql"), "custom": None}


def write(path, data):
    with path.open('x') as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False)


def select_prompts(rows, tokenize, count, seed, max_prompt_tokens, reward_name="auto"):
    """Select a reproducible prefix of one shuffled dataset pass. Only prompts that are too long are skipped."""
    sources = REWARD_SOURCES[reward_name]
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    selected = []
    for index in indices:
        row = rows[index]
        source = row.get("data_source")
        if sources is not None and source not in sources:
            raise ValueError(f"Data row {index} has data_source {source!r}, but reward.name={reward_name} only scores "
                             f"{', '.join(sources)}. Use reward.name={'sql_execution' if source == 'synsql' else 'custom'}")
        ground_truth = (row.get("reward_model") or {}).get("ground_truth")
        if ground_truth is None:
            raise ValueError(f"Data row {index} has no reward_model.ground_truth")
        if sources is not None and source == "synsql":
            parse_ground_truth(ground_truth)
        ids = tokenize(row["prompt"])
        if not 0 < len(ids) <= max_prompt_tokens:
            continue
        selected.append(dict(prompt=ids, ground_truth=ground_truth, data_source=source,
                             dataset_row=index, group=f"dataset-row-{index}"))
        if reward_name == "custom":
            selected[-1]["extra_info"] = row.get("extra_info") or {}
        if len(selected) == count:
            break
    return selected


class ParquetRows:
    """Random row access with bounded row-group cache, without materializing all prompts."""
    def __init__(self, path, columns, cache_size=2):
        import pyarrow.parquet as pq
        self.file = pq.ParquetFile(path)
        self.columns, self.cache_size, self.cache = columns, cache_size, OrderedDict()
        self.starts = [0]
        for index in range(self.file.num_row_groups):
            self.starts.append(self.starts[-1] + self.file.metadata.row_group(index).num_rows)

    def __len__(self):
        return self.starts[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        group = bisect_right(self.starts, index) - 1
        if group not in self.cache:
            self.cache[group] = self.file.read_row_group(group, columns=self.columns)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(group)
        return self.cache[group].slice(index - self.starts[group], 1).to_pylist()[0]


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(out, model, parquet, count, seed, max_prompt_tokens, *, enable_thinking=True, reward=None):
    from transformers import AutoTokenizer
    reward = reward or {"name": "auto"}
    columns = ["prompt", "reward_model", "data_source"]
    if reward["name"] == "custom":
        load_custom_reward(reward)  # A broken file should fail before the service starts.
        columns.append("extra_info")
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows = ParquetRows(parquet, columns=columns)
    def tokenize(prompt):
        return tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_dict=False,
                                       enable_thinking=enable_thinking)
    selected = select_prompts(rows, tokenize, count, seed, max_prompt_tokens, reward["name"])
    if len(selected) != count:
        raise ValueError(f"Need {count} eligible dataset rows, found {len(selected)}")
    write(out/'prompts.json', selected)
    write(out/'prompt-provenance.json', dict(parquet=str(parquet), dataset_rows=len(rows), seed=seed,
          parquet_sha256=file_sha256(parquet), eligible_selected=len(selected),
          dataset_row_order=[row["dataset_row"] for row in selected], enable_thinking=enable_thinking,
          responses='must be generated live'))


def score(out, model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = json.loads((out/'prompts.json').read_bytes())
    recipe = json.loads((out/'round.json').read_text())
    correction = recipe.get("rollout_correction", {})
    old_logp_source = "rollout" if correction.get("bypass_mode") else "actor"
    maximum = recipe['max_response_tokens']
    buffer = recipe['overlong_buffer_tokens']
    answers = recipe["responses_per_prompt"]
    reward_config = recipe.get("reward", {"name": "auto"})
    custom_scorer = load_custom_reward(reward_config) if reward_config["name"] == "custom" else None
    sql_scorer = None
    if custom_scorer is None and any(q.get("data_source") == "synsql" for q in prompts):
        if reward_config["name"] != "sql_execution":
            raise ValueError("SynSQL requires reward.name=sql_execution and database_root")
        sql_scorer = SqlReward(reward_config)
    if len(prompts) != recipe["prompts_per_step"]:
        raise ValueError("Prompt count differs from the resolved recipe")
    rows, details = [], []
    started = time.time_ns()
    for wave in range(answers):
        for index, question in enumerate(prompts):
            uid = f'm4-w{wave}-q{index:02d}'
            result = json.loads((out/'rollout'/f'{uid}.json').read_bytes())
            response = result['output_ids']
            meta = result['meta_info']
            request_file = out/'rollout'/f'{uid}-request.json'
            expected_rid = json.loads(request_file.read_bytes())['rid'] if request_file.exists() else uid
            assert meta['id'] == expected_rid and len(response) == meta['completion_tokens']
            assert 0 < len(response) <= maximum and meta['prompt_tokens'] == len(question['prompt'])
            assert meta['finish_reason']['type'] in ('stop','length')
            text = tok.decode(response, skip_special_tokens=True)
            source = question.get('data_source', 'math_dapo')
            if custom_scorer is not None:
                base = custom_scorer(question, text)
            elif source == 'synsql':
                base = sql_scorer(text, question['ground_truth'])
            elif source == 'hotpotqa':
                base = compute_qa_score(text, question['ground_truth'])
            elif source == 'math_dapo':
                base = compute_score(text, question['ground_truth'])
            else:
                raise ValueError(f"Unsupported reward data_source: {source}")
            penalty = min(-(len(response)-(maximum-buffer))/buffer,0) if buffer else 0.
            logps = []
            if recipe.get("calculate_log_probs", True):
                logps = meta["output_token_logprobs"]
                if [x[1] for x in logps] != response or not all(math.isfinite(x[0]) for x in logps):
                    raise ValueError("Rollout log probabilities do not match generated tokens")
            reward = base['score'] + penalty
            rows.append(dict(uid=uid, group=question['group'], prompt=question['prompt'],
                             response=response, reward=reward,policy_version=recipe['policy_version'],
                             rollout_logprobs=[x[0] for x in logps]))
            details.append(dict(uid=uid, **base, overlong_reward=penalty, reward=reward,
                                response_tokens=len(response), ground_truth=question['ground_truth']))
    reward_end = time.time_ns()
    normalize = recipe.get("norm_adv_by_std_in_grpo", True)
    adv = outcome_advantages([r['group'] for r in rows], [r['reward'] for r in rows], answers,
                             normalize_by_std=normalize)
    groups = defaultdict(list)
    for row, value in zip(rows, adv):
        row['advantage'] = value
        groups[row['group']].append(row)
    max_error = 0.
    zero_groups=0
    zero_tokens=0
    identical_groups=0
    for group in groups.values():
        assert len(group) == answers
        mean = math.fsum(r['reward'] for r in group)/answers
        std = math.sqrt(math.fsum((r['reward']-mean)**2 for r in group)/(answers-1))
        for row in group:
            expected = (row['reward']-mean)/(std+1e-6 if normalize else 1.)
            max_error = max(max_error, abs(expected-row['advantage']))
        assert abs(math.fsum(r['advantage'] for r in group)) < 1e-5
        if all(r['advantage']==0 for r in group):
            zero_groups+=1
            zero_tokens+=sum(len(r['response']) for r in group)
        identical_groups+=int(len({tuple(r['response']) for r in group})==1)
    assert max_error < 1e-6, 'GRPO reference mismatch'
    advantage_end = time.time_ns()
    batch = out/'batch'
    batch.mkdir()
    write(batch/'fixed-rows.json', rows)
    write(batch/'rewards.json', details)
    assert len(rows)==recipe["responses_per_update"]
    write(batch/'batch-audit.json', dict(records=len(rows), questions=len(prompts),
          fixed_sha256=hashlib.sha256((batch/'fixed-rows.json').read_bytes()).hexdigest(),
          valid_response_tokens=sum(len(r['response']) for r in rows),
          max_sequence=max(len(r['prompt'])+len(r['response']) for r in rows),
          nonzero_advantage_responses=sum(a != 0 for a in adv),
          zero_advantage_groups=zero_groups,zero_advantage_tokens=zero_tokens,
          zero_advantage_token_fraction=zero_tokens/sum(len(r['response']) for r in rows),
          identical_answer_groups=identical_groups,filter_groups=False,
          rollout_importance_sampling=correction.get("rollout_is"), old_logp_source=old_logp_source,
          advantage_reference_max_error=max_error,
          reward_config=reward_config,
          score_histogram=dict(Counter(str(r['score']) for r in details)),
          reward_interval_ns=[started,reward_end], advantage_interval_ns=[reward_end,advantage_end],
          provenance='Live KT-SGLang output IDs including actual EOS; no text re-encoding.',
          policy_version=recipe['policy_version'],
          reward_recipe=(
              f'{reward_config["function"]} from {reward_config["path"]}; overlong buffer={buffer}; maximum={maximum}'
              if custom_scorer is not None else
              f'hotpotqa 0.9*F1+0.1*format; overlong buffer={buffer}; maximum={maximum}'
              if {q.get('data_source', 'math_dapo') for q in prompts} == {'hotpotqa'}
              else (f'synsql read-only execution match 0/1; overlong buffer={buffer}; maximum={maximum}'
                    if {q.get('data_source') for q in prompts} == {'synsql'}
                    else f'math_dapo score +/-1; overlong buffer={buffer}; maximum={maximum}')
          )))


def check_multiturn_rows(rows, name, task, start_index):
    """The data decides which environment runs, so refuse a recipe that describes other data."""
    if start_index is not None:
        first = int(rows[0]["extra_info"].get("index", 0))
        if first != start_index:
            raise ValueError(f"multiturn.start_index is {start_index}, but {name} starts at index {first}. "
                             "It only describes the file and does not skip rows")
    for index, row in enumerate(rows):
        actual = row["extra_info"].get("benchmark_task")
        if actual != task:
            raise ValueError(f"multiturn.task is {task!r}, but row {index} of {name} belongs to {actual!r}")


def prepare_multiturn(out, model, data_file, count, max_prompt_tokens, *, task, start_index=None, enable_thinking=True):
    """Freeze the first multi-turn prompts of the file without shuffling. task is None for a custom environment."""
    from transformers import AutoTokenizer
    from ktrl.trainer.multiturn.continuous_token import QwenContinuousTokenBuilder

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    builder = QwenContinuousTokenBuilder(tok, chat_template_kwargs={"enable_thinking": bool(enable_thinking)})
    data_path = Path(data_file)
    if data_path.suffix == ".parquet":
        import pyarrow.parquet as pq

        columns = ["data_source", "agent_name", "prompt", "extra_info"]
        if task is None:
            columns = [name for name in columns if name in pq.read_schema(data_path).names]
        raw_rows = pq.read_table(data_path, columns=columns).to_pylist()
    else:
        raw_rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw_rows) < count:
        raise ValueError(f"Need {count} sequential multiturn rows, found {len(raw_rows)}")
    if task is not None:
        check_multiturn_rows(raw_rows[:count], data_path.name, task, start_index)
    selected = []
    for index in range(count):
        row = raw_rows[index]
        if task is not None and row.get("agent_name") != "seventask_shared":
            raise ValueError(f"Row {index} has unexpected agent_name={row.get('agent_name')!r}")
        extra = row["extra_info"] if task is not None else row.get("extra_info") or {}
        # Only SevenTask guarantees that extra_info.index is a unique number.
        dataset_row = int(extra.get("index", index)) if task is not None else index
        ids = builder.build_initial_tokens(row["prompt"])
        if not 0 < len(ids) <= max_prompt_tokens:
            raise ValueError(f"Row {index} initial prompt tokens {len(ids)} exceeds max_prompt_tokens={max_prompt_tokens}")
        selected.append(
            dict(
                prompt=ids,
                raw_prompt=row["prompt"],
                extra_info=extra,
                data_source=row.get("data_source"),
                dataset_row=dataset_row,
                group=f"dataset-row-{dataset_row}",
            )
        )
    write(out / "prompts.json", selected)
    write(
        out / "prompt-provenance.json",
        dict(
            parquet=str(data_path),
            dataset_rows=len(raw_rows),
            parquet_sha256=file_sha256(data_path),
            eligible_selected=len(selected),
            dataset_row_order=[row["dataset_row"] for row in selected],
            mode="multiturn_sequential",
            task=task,
            splits=sorted({row["extra_info"]["split"] for row in selected}) if task is not None else None,
            responses="must be generated live",
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare','score','prepare_multiturn'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--parquet', type=Path)
    p.add_argument('--prompt-count', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--max-prompt-tokens', type=int)
    p.add_argument('--disable-thinking', action='store_true')
    p.add_argument('--reward', type=json.loads, help='The resolved reward entry as JSON')
    p.add_argument('--task')
    p.add_argument('--start-index', type=int)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare(args.out,args.model,args.parquet,args.prompt_count,args.seed,args.max_prompt_tokens,
                enable_thinking=not args.disable_thinking, reward=args.reward)
    elif args.stage == 'prepare_multiturn':
        prepare_multiturn(args.out,args.model,args.parquet,args.prompt_count,args.max_prompt_tokens,
                          task=args.task, start_index=args.start_index,
                          enable_thinking=not args.disable_thinking)
    else:
        score(args.out,args.model)
