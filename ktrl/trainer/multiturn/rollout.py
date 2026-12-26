"""KTRL multi-turn rollout binding directly importing SharedEpisode (verl_shared_loop mirror).

Directly imports SharedEpisode, TASKS, and verify from tools/benchmark_review/shared_tasks.py
without copying or modifying it. Mirrors tools/benchmark_review/verl_shared_loop.py, except that
this loop also accepts answers without a thought when enable_thinking is false.
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

from ktrl.trainer.algorithm.grpo import outcome_advantages
from ktrl.trainer.multiturn.continuous_token import (
    QwenContinuousTokenBuilder,
    ct_merge_assistant_token,
    ct_merge_context_msg,
)


def _import_shared_tasks(shared_tasks_dir: str | Path | None = None):
    if shared_tasks_dir:
        path_str = str(Path(shared_tasks_dir).resolve())
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    import shared_tasks  # noqa: PLC0415

    return shared_tasks


@lru_cache(maxsize=8)
def _check_bundle_lock(bundle_str: str, expected_sha256: str, shared_tasks_dir: str | None) -> str:
    st = _import_shared_tasks(shared_tasks_dir)
    actual = st.verify(Path(bundle_str))
    if actual != expected_sha256:
        raise ValueError(
            f"Worker asset digest differs from the benchmark contract: got {actual}, expected {expected_sha256}"
        )
    return actual


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False)
    tmp.replace(path)


def _extract_token_ids_and_logprobs(result: dict[str, Any]) -> tuple[list[int], list[float]]:
    token_ids = [int(t) for t in (result.get("output_ids") or [])]
    meta = result.get("meta_info") or {}
    raw_logprobs = meta.get("output_token_logprobs")
    if not token_ids or not isinstance(raw_logprobs, list) or len(raw_logprobs) != len(token_ids):
        raise ValueError("Incomplete generated token probabilities")
    logprobs: list[float] = []
    for idx, item in enumerate(raw_logprobs):
        lp = float(item[0])
        tid = int(item[1])
        if tid != token_ids[idx] or not math.isfinite(lp):
            raise ValueError(f"Malformed token logprob at position {idx}: {item!r} vs token {token_ids[idx]}")
        logprobs.append(lp)
    return token_ids, logprobs


def parse_policy_version_int(policy_version: str) -> int:
    if isinstance(policy_version, int):
        return policy_version
    if isinstance(policy_version, str) and policy_version.startswith("v") and policy_version[1:].isdigit():
        return int(policy_version[1:])
    raise ValueError(f"Unsupported policy_version spelling: {policy_version!r}")


def _single_token_id(tokenizer: Any, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected {text} to be one token, got {ids!r}")
    return int(ids[0])


class KtrlSharedAgent:
    """Engine-side mirror of veRL's SharedAgent using KTRL's SGLang-KT /generate endpoint."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        client: Any,
        semaphore: asyncio.Semaphore,
        prompt_length: int,
        response_length: int,
        sampling_params: dict[str, Any],
        enable_thinking: bool = True,
        calculate_log_probs: bool = True,
        bundle: str | Path | None = None,
        bridge_python: str | None = None,
        trace_dir: str | Path | None = None,
        shared_tasks_dir: str | Path | None = None,
    ):
        self.tokenizer = tokenizer
        self.client = client
        self.semaphore = semaphore
        self.prompt_length = int(prompt_length)
        self.response_length = int(response_length)
        self.sampling_params = dict(sampling_params)
        self.calculate_log_probs = calculate_log_probs
        self.bundle = str(Path(bundle or os.environ["SEVENTASK_BUNDLE"]).resolve())
        self.bridge_python = str(bridge_python or os.environ["SEVENTASK_BRIDGE_PYTHON"])
        self.trace_dir = str(trace_dir) if trace_dir is not None else os.environ.get("SEVENTASK_TRACE_DIR")
        self.shared_tasks_dir = str(Path(shared_tasks_dir).resolve()) if shared_tasks_dir else None
        self.ct_builder = QwenContinuousTokenBuilder(
            tokenizer,
            chat_template_kwargs={"enable_thinking": bool(enable_thinking)},
        )
        self.enable_thinking = bool(enable_thinking)
        self.open_think_id = _single_token_id(tokenizer, "<think>")
        self.close_think_id = _single_token_id(tokenizer, "</think>")
        self.shared_tasks = _import_shared_tasks(self.shared_tasks_dir)

    def _answer_tokens(self, generated: list[int]) -> list[int] | None:
        """Tokens after the thought, or None if the thought was never closed."""
        if self.close_think_id in generated:
            return generated[generated.index(self.close_think_id) + 1 :]
        if self.enable_thinking or self.open_think_id in generated:
            return None
        return generated  # With thinking off, the chat template puts an empty, closed thought in the prompt.

    async def _generate_turn(
        self,
        *,
        session: str,
        turn_index: int,
        prompt_ids: list[int],
        max_new_tokens: int,
        sampling_seed: int,
    ) -> tuple[list[int], list[float] | None, float]:
        payload = dict(
            rid=f"{session}-t{turn_index:03d}-{uuid4().hex[:8]}",
            input_ids=list(prompt_ids),
            stream=False,
            return_logprob=self.calculate_log_probs,
            sampling_params=dict(
                self.sampling_params,
                max_new_tokens=int(max_new_tokens),
                sampling_seed=int(sampling_seed),
                ignore_eos=False,
            ),
        )
        async with self.semaphore:
            t0 = time.monotonic()
            result = await asyncio.to_thread(self.client.call, "/generate", payload, timeout=18000)
            elapsed = time.monotonic() - t0
        if not self.calculate_log_probs:
            ids = result["output_ids"]
            if not ids or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError("Missing or invalid rollout token IDs")
            return ids, None, elapsed
        token_ids, logprobs = _extract_token_ids_and_logprobs(result)
        return token_ids, logprobs, elapsed

    async def run_episode(
        self,
        *,
        uid: str,
        group: str,
        raw_prompt: list[dict[str, Any]],
        extra_info: dict[str, Any],
        policy_version: str,
        base_seed: int,
    ) -> dict[str, Any]:
        task = extra_info["benchmark_task"]
        _check_bundle_lock(self.bundle, extra_info["asset_sha256"], self.shared_tasks_dir)
        policy_step = parse_policy_version_int(policy_version)

        t_env0 = time.monotonic()
        ep = await asyncio.to_thread(
            self.shared_tasks.SharedEpisode,
            task,
            extra_info["game"],
            extra_info["split"],
            self.bundle,
            self.bridge_python,
            dict(os.environ),
        )
        env_s = time.monotonic() - t_env0
        llm_s = 0.0
        session = uuid4().hex
        turns: list[dict[str, Any]] = []
        reason = "token_limit"
        exception_text: str | None = None

        try:
            if list(raw_prompt) != ep.messages:
                raise ValueError("Dataset and live reset prompts disagree")
            prompt = await asyncio.to_thread(
                self.ct_builder.build_initial_tokens,
                ep.messages,
                tools=ep.tools,
            )
            if len(prompt) > self.prompt_length:
                raise ValueError(f"Initial prompt exceeds {self.prompt_length} tokens including tools")

            ids: list[int] = list(prompt)
            mask: list[int] = []
            logp: list[float] | None = [] if self.calculate_log_probs else None
            cap = self.response_length
            limit = int(self.shared_tasks.TASKS[task]["max_action_tokens"])
            versions: dict[str, int] = {}

            try:
                turn_idx = 0
                while len(mask) < cap:
                    budget = min(limit, cap - len(mask))
                    turn_seed = int(base_seed) + turn_idx * 9973
                    gen_ids, gen_logp, dt_llm = await self._generate_turn(
                        session=session,
                        turn_index=turn_idx,
                        prompt_ids=ids,
                        max_new_tokens=budget,
                        sampling_seed=turn_seed,
                    )
                    llm_s += dt_llm
                    turn_idx += 1

                    merged, mask, logp = await asyncio.to_thread(
                        ct_merge_assistant_token,
                        self.ct_builder,
                        ids,
                        gen_ids,
                        mask,
                        logp,
                        assistant_logprobs=gen_logp,
                    )
                    if list(merged.token_ids) != list(ids) + list(gen_ids):
                        raise ValueError("Generated IDs changed during assistant append")
                    ids = merged.token_ids

                    versions["min_global_steps"] = min(versions.get("min_global_steps", policy_step), policy_step)
                    versions["max_global_steps"] = max(versions.get("max_global_steps", policy_step), policy_step)

                    generated = list(gen_ids)
                    answer = self._answer_tokens(generated)
                    unclosed = answer is None
                    t_step0 = time.monotonic()
                    if unclosed:
                        _, _, done = await asyncio.to_thread(ep.invalid_thought)
                    else:
                        suffix = [
                            tok
                            for tok in answer
                            if tok not in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
                        ]
                        action = self.tokenizer.decode(suffix, skip_special_tokens=False).strip()
                        _, _, done = await asyncio.to_thread(ep.step, action)
                    env_s += time.monotonic() - t_step0

                    turns.append(
                        dict(
                            unclosed_think=unclosed,
                            at_token_cap=len(generated) == budget,
                            generated_tokens=len(generated),
                            weight_version={
                                "min_global_steps": policy_step,
                                "max_global_steps": policy_step,
                            },
                        )
                    )
                    if done:
                        reason = "env_done" if ep.state.get("done") else "turn_limit"
                        break

                    merged, next_mask, next_logp = await asyncio.to_thread(
                        ct_merge_context_msg,
                        self.ct_builder,
                        ep.messages[:-1],
                        ep.messages,
                        ids,
                        mask,
                        logp,
                        tools=ep.tools,
                    )
                    if len(next_mask) >= cap:
                        break
                    if list(merged.token_ids[: len(ids)]) != list(ids):
                        raise ValueError("Environment append changed prior generated IDs")
                    ids, mask, logp = merged.token_ids, next_mask, next_logp
            except Exception as exc:
                reason = "exception"
                exception_text = f"{type(exc).__name__}: {exc}"
                if not turns:
                    raise

            t_fin0 = time.monotonic()
            score = float(await asyncio.to_thread(ep.final_reward))
            env_s += time.monotonic() - t_fin0

            response_ids = ids[len(prompt) :]
            if len(response_ids) != len(mask) or (logp is not None and len(response_ids) != len(logp)):
                raise ValueError(
                    f"Response alignment mismatch: ids={len(response_ids)}, mask={len(mask)}, logp={len(logp or [])}"
                )
            gen_total = sum(int(t["generated_tokens"]) for t in turns)
            if sum(mask) != gen_total:
                raise ValueError(f"Mask sum {sum(mask)} != generated token sum {gen_total}")

            if self.trace_dir:
                trace_path = Path(self.trace_dir)
                trace_path.mkdir(parents=True, exist_ok=True)
                trace = dict(
                    purpose=extra_info.get("purpose", "train"),
                    game=extra_info["game"],
                    turns=turns,
                    prompt_tokens=len(prompt),
                    response_mask=mask,
                    stop=reason,
                    reward=score,
                )
                if exception_text is not None:
                    trace["exception"] = exception_text
                (trace_path / f"{session}.json").write_text(json.dumps(trace), encoding="utf-8")

            return dict(
                uid=uid,
                group=group,
                game=extra_info["game"],
                benchmark_task=task,
                prompt=prompt,
                response=response_ids,
                response_mask=mask,
                rollout_logprobs=logp or [],
                reward=score,
                policy_version=policy_version,
                weight_version_min=versions.get("min_global_steps", policy_step),
                weight_version_max=versions.get("max_global_steps", policy_step),
                action_turns=ep.turn,
                stop_reason=reason,
                unclosed_think=sum(1 for t in turns if t["unclosed_think"]),
                at_token_cap_turns=sum(1 for t in turns if t["at_token_cap"]),
                generated_tokens=gen_total,
                llm_generate_s=llm_s,
                env_interaction_s=env_s,
                session=session,
                turns=turns,
            )
        finally:
            await asyncio.to_thread(ep.close)


def run_multiturn_rollout_and_score(
    *,
    client: Any,
    out: Path,
    questions: list[dict[str, Any]],
    plan: dict[str, Any],
    policy_version: str,
    tokenizer: Any,
) -> dict[str, Any]:
    """Execute concurrent multi-turn rollout, score with GRPO advantages, and write batch/."""
    rollout_dir = out / "rollout"
    rollout_dir.mkdir(exist_ok=True)
    mt = plan["multiturn"]
    inputs = plan["inputs"]
    rollout_cfg = plan["rollout"]
    answers = int(inputs["responses_per_prompt"])
    cap = int(mt["client_semaphore_cap"])
    concurrency = int(rollout_cfg["server_args"].get("max_running_requests", inputs["responses_per_update"]))
    if cap < concurrency:
        raise ValueError(f"client_semaphore_cap={cap} must be >= max_running_requests={concurrency}")

    sampling_params = dict(
        temperature=float(rollout_cfg.get("temperature", 1.0)),
        top_p=float(rollout_cfg.get("top_p", 1.0)),
        top_k=int(rollout_cfg.get("top_k", -1)),
    )

    async def _driver() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(cap)
        agent = KtrlSharedAgent(
            tokenizer=tokenizer,
            client=client,
            semaphore=sem,
            prompt_length=inputs["max_prompt_tokens"],
            response_length=inputs["max_response_tokens"],
            sampling_params=sampling_params,
            calculate_log_probs=plan["rollout"].get("calculate_log_probs", True),
            enable_thinking=bool(rollout_cfg.get("enable_thinking", True)),
            bundle=mt.get("bundle"),
            bridge_python=mt.get("bridge_python"),
            trace_dir=mt.get("trace_dir"),
            shared_tasks_dir=mt.get("shared_tasks_dir"),
        )
        coros = []
        for wave in range(answers):
            for index, q in enumerate(questions):
                uid = f"m4-w{wave}-q{index:02d}"
                base_seed = int(inputs["seed"]) + int(q["dataset_row"]) * answers * 1009 + wave * 101
                coros.append(
                    agent.run_episode(
                        uid=uid,
                        group=q["group"],
                        raw_prompt=q["raw_prompt"],
                        extra_info=q["extra_info"],
                        policy_version=policy_version,
                        base_seed=base_seed,
                    )
                )
        return await asyncio.gather(*coros)

    t_rollout0 = time.monotonic()
    episodes = asyncio.run(_driver())
    rollout_wall_s = time.monotonic() - t_rollout0

    # Save per-episode rollout summary artifacts.
    for ep in episodes:
        _write_json(
            rollout_dir / f"{ep['uid']}-summary.json",
            {k: v for k, v in ep.items() if k not in ("prompt", "response", "response_mask", "rollout_logprobs")},
        )

    t_adv0 = time.time_ns()
    normalize = plan["algorithm_params"]["norm_adv_by_std_in_grpo"]
    adv = outcome_advantages(
        [r["group"] for r in episodes], [r["reward"] for r in episodes], answers, normalize_by_std=normalize
    )
    rows: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    groups = defaultdict(list)
    for ep, value in zip(episodes, adv):
        row = dict(
            uid=ep["uid"],
            group=ep["group"],
            prompt=ep["prompt"],
            response=ep["response"],
            response_mask=ep["response_mask"],
            reward=ep["reward"],
            advantage=value,
            policy_version=policy_version,
            rollout_logprobs=ep["rollout_logprobs"],
        )
        rows.append(row)
        groups[row["group"]].append(row)
        details.append(
            dict(
                uid=ep["uid"],
                game=ep["game"],
                benchmark_task=ep["benchmark_task"],
                score=ep["reward"],
                overlong_reward=0.0,
                reward=ep["reward"],
                prompt_tokens=len(ep["prompt"]),
                response_tokens=len(ep["response"]),
                masked_assistant_tokens=sum(ep["response_mask"]),
                action_turns=ep["action_turns"],
                stop_reason=ep["stop_reason"],
                unclosed_think=ep["unclosed_think"],
                weight_version_min=ep["weight_version_min"],
                weight_version_max=ep["weight_version_max"],
                llm_generate_s=ep["llm_generate_s"],
                env_interaction_s=ep["env_interaction_s"],
            )
        )

    max_error = 0.0
    zero_groups = 0
    zero_tokens = 0
    identical_groups = 0
    for grp in groups.values():
        assert len(grp) == answers
        mean = math.fsum(r["reward"] for r in grp) / answers
        std = math.sqrt(math.fsum((r["reward"] - mean) ** 2 for r in grp) / (answers - 1))
        for r in grp:
            expected = (r["reward"] - mean) / (std + 1e-6 if normalize else 1.0)
            max_error = max(max_error, abs(expected - r["advantage"]))
        assert abs(math.fsum(r["advantage"] for r in grp)) < 1e-5
        if all(r["advantage"] == 0 for r in grp):
            zero_groups += 1
            zero_tokens += sum(sum(r["response_mask"]) for r in grp)
        identical_groups += int(len({tuple(r["response"]) for r in grp}) == 1)
    assert max_error < 1e-6, "GRPO reference mismatch"
    t_adv1 = time.time_ns()

    valid_masked_tokens = sum(sum(r["response_mask"]) for r in rows)
    total_response_tokens = sum(len(r["response"]) for r in rows)
    stop_hist = dict(Counter(d["stop_reason"] for d in details))
    total_turns = sum(d["action_turns"] for d in details)
    total_unclosed = sum(d["unclosed_think"] for d in details)
    llm_sum_s = sum(d["llm_generate_s"] for d in details)
    env_sum_s = sum(d["env_interaction_s"] for d in details)

    batch_dir = out / "batch"
    batch_dir.mkdir(exist_ok=True)
    _write_json(batch_dir / "fixed-rows.json", rows)
    _write_json(batch_dir / "rewards.json", details)
    audit = dict(
        records=len(rows),
        questions=len(questions),
        fixed_sha256=hashlib.sha256((batch_dir / "fixed-rows.json").read_bytes()).hexdigest(),
        valid_response_tokens=valid_masked_tokens,
        total_response_tokens=total_response_tokens,
        masked_token_fraction=(valid_masked_tokens / total_response_tokens) if total_response_tokens else 0.0,
        loss_mask="generated_assistant_tokens_only",
        max_sequence=max(len(r["prompt"]) + len(r["response"]) for r in rows),
        nonzero_advantage_responses=sum(a != 0 for a in adv),
        positive_advantage_responses=sum(a > 0 for a in adv),
        negative_advantage_responses=sum(a < 0 for a in adv),
        advantage_min=min(adv),
        advantage_max=max(adv),
        zero_advantage_groups=zero_groups,
        zero_advantage_tokens=zero_tokens,
        zero_advantage_token_fraction=(zero_tokens / valid_masked_tokens) if valid_masked_tokens else 0.0,
        identical_answer_groups=identical_groups,
        filter_groups=False,
        rollout_importance_sampling=plan["rollout_correction"].get("rollout_is"),
        old_logp_source="rollout" if plan["rollout_correction"].get("bypass_mode") else "actor",
        advantage_reference_max_error=max_error,
        score_histogram=dict(Counter(str(r["score"]) for r in details)),
        stop_reason_histogram=stop_hist,
        total_action_turns=total_turns,
        unclosed_thinking_turns=total_unclosed,
        unclosed_thinking_ratio=(total_unclosed / total_turns) if total_turns else 0.0,
        rollout_wall_s=rollout_wall_s,
        rollout_llm_sum_s=llm_sum_s,
        rollout_env_sum_s=env_sum_s,
        advantage_interval_ns=[t_adv0, t_adv1],
        policy_version=policy_version,
        benchmark_task=mt["task"],
    )
    _write_json(batch_dir / "batch-audit.json", audit)
    return audit
