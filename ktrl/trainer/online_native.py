"""Run synchronous online RL in an isolated, explicitly selected host process tree.

`Controller.run_batch` is one round: generate, score, update the Actor, publish the new policy.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from ktrl.configs.recipe import REPO, load_plan
from ktrl.trainer.controller.processes import guard_gpu, resident_worker, resources, run_worker, wait_actor_round
from ktrl.trainer.controller.publication import (
    archive_rollout,
    release_actor_compute,
    retire_model_export,
    verify_expert_publication,
    wait_publication_receipts,
)
from ktrl.trainer.controller.service import control_probe, drain_rollout, service
from ktrl.trainer.metrics import batch_metrics
from ktrl.trainer.online import gpu_snapshot, phase, save
from ktrl.trainer.precision_gate import digest, source_digest, verify
from ktrl.trainer.resume import check_resume_proof, contract, load_resume, retire_old_full_checkpoints
from ktrl.weights.identity import build_manifest, sha256
from ktrl.workers.rollout.sglang.smoke import validate_response


def generate(client,folder,questions,inputs,policy,tp_size,*,calculate_log_probs=True,temperature=1.,top_p=1.,top_k=-1):
    folder.mkdir()
    target=folder/'phase';target.mkdir()
    client.call('/start_profile',dict(activities=['KT_PHASE'],output_dir=str(target),record_shapes=False,with_stack=False))
    def one(pair):
        wave,index=pair
        uid=f'm4-w{wave}-q{index:02d}'
        payload=dict(rid=f"{uid}-{uuid.uuid4().hex}",input_ids=questions[index]['prompt'],stream=False,return_logprob=calculate_log_probs,
            sampling_params=dict(temperature=temperature,top_p=top_p,top_k=top_k,max_new_tokens=inputs['max_response_tokens'],
                sampling_seed=inputs['seed']+questions[index]['dataset_row']*inputs['responses_per_prompt']+wave,
                ignore_eos=False))
        with (folder/(uid+'-request.json')).open('x') as f:json.dump(payload,f)
        start=time.time_ns()
        result=client.call('/generate',payload,timeout=18000)
        validate_response(payload,result,minimum_tokens=1)
        save(folder/(uid+'.json'),result)
        save(folder/(uid+'-timing.json'),dict(start_unix_ns=start,end_unix_ns=time.time_ns(),policy_version=policy))
        print(f'{policy} {uid}: {len(result["output_ids"])} tokens',flush=True)
        return len(result['output_ids'])
    try:
        answers = inputs["responses_per_prompt"]
        with ThreadPoolExecutor(max_workers=inputs["responses_per_update"]) as pool:
            tokens=sum(pool.map(one,[(w,i) for w in range(answers) for i in range(len(questions))]))
    except BaseException:
        try:
            client.call('/stop_profile',{},timeout=120)
        except Exception as cleanup_error:
            save(folder/'stop-profile-failed.json',dict(error=str(cleanup_error)))
        raise
    else:
        client.call('/stop_profile',{},timeout=120)
    from ktrl.trainer.phase_completion import wait_phase_traces
    traces=wait_phase_traces(target, world_size=tp_size)
    save(folder/'phase-complete.json',dict(ranks=[t['rank'] for t in traces],
        decode_counts=[sum(row['phase']=='DECODE' for row in t['rows']) for t in traces],
        time_unix_ns=time.time_ns()))
    return tokens


def read_json(path):
    return json.loads(path.read_text())


def append_json(path, record, **options):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, **options) + "\n")


def is_multiturn(plan):
    return bool(plan.get("multiturn", {}).get("enabled", False))


def check_request(plan, config, *, steps, resident_actor, resume):
    """Refuse combinations that cannot finish, before any output exists or a GPU is touched."""
    gpu_experts = plan["rollout"]["expert_placement"]["gpu"]["count"]
    if gpu_experts and not resident_actor:
        raise ValueError("GPU expert rollout requires a resident Actor")
    if (gpu_experts and not plan["rollout"].get("native_gpu_moe")
            and (resume or (plan["save_freq"] and plan["save_freq"] <= steps))):
        raise ValueError("KT GPU expert rollout requires streamed updates without full checkpoints or resume")
    runtime = plan["runtime"]
    devices = runtime["cuda_visible_devices"]
    needed = max(plan["actor"]["world_size"], plan["rollout"]["server_args"]["tp_size"])
    if devices is not None and (len(devices.split(",")) if devices else 0) < needed:
        raise ValueError("Selected CUDA devices do not cover Actor world size and rollout TP")
    if not plan["inputs"]["train_file"]:
        raise ValueError("Online execution requires data.train_file")
    if plan["inputs"]["max_response_tokens"] < 2:
        raise ValueError("Online rollout verification requires max_response_tokens >= 2")
    if runtime["require_precision_gate"]:
        gate = verify(config)
        if resident_actor:
            validation = gate.get("resident_validation", {})
            if not validation or digest(validation["path"]) != validation["sha256"]:
                raise RuntimeError("Resident Actor requires verified native smoke evidence")
            proof = read_json(Path(validation["path"]))
            if proof.get("resident_updates", 0) < min(steps, 3) or proof.get("source_sha256") != gate["source_sha256"]:
                raise RuntimeError("Resident Actor smoke did not verify this source")


@dataclass
class Round:
    """One dataset batch. `start` and `end` are the optimizer steps before and after its Actor update."""
    batch_index: int
    step: int
    start: int
    end: int
    folder: Path
    questions: list
    started_ns: int = 0
    tokens: int = 0
    from_disk: bool = False
    model_only: bool = False
    manifest_sha: str = ""

    @property
    def policy(self):
        return f"v{self.start}"


class Controller:
    """Drives one online run. `checkpoint` is the policy the service holds, None for the base model."""

    def __init__(self, config, out, plan, *, steps, final_model_only, resident_actor, resume_from, resume, source_sha256):
        self.config = config
        self.out = out
        self.service_dir = out / "service"
        self.plan = plan
        self.inputs = plan["inputs"]
        self.runtime = plan["runtime"]
        self.devices = self.runtime["cuda_visible_devices"]
        self.export_min_free = self.runtime["export_min_free_gib"] * 1024**3
        self.omp_threads = plan["actor"].get("omp_num_threads")
        self.actor_world = plan["actor"]["world_size"]
        self.updates_per_round = plan["actor"]["optimizer_steps_per_rollout"]
        self.rollout_tp = plan["rollout"]["server_args"]["tp_size"]
        self.multiturn = is_multiturn(plan)
        self.use_control_probe = not plan["actor"].get("disable_control_probe", False)
        self.steps = steps
        self.final_model_only = final_model_only
        self.resident_actor = resident_actor
        self.resume = resume
        self.source_sha256 = source_sha256
        self.checkpoint = resume_from.resolve() if resume_from else None
        self.checkpoint_kind = None
        self.updates = resume["completed_rounds"] if resume else 0
        self.actor_proc = None

    def run(self):
        with resources(self.out):
            self.prepare_prompts()
            with service(self.config, self.service_dir, self.plan) as (self.client, self.service_pgid), \
                    ExitStack() as self.workers:
                if self.use_control_probe:
                    self.probe("v0")
                if self.resume:
                    self.publish_resumed_checkpoint()
                for batch_index in range(self.resume["batches_consumed"] if self.resume else 0, self.steps):
                    self.run_batch(batch_index)
                self.finish()
            guard_gpu(devices=self.devices)
            self.accept()

    def run_batch(self, batch_index):
        if source_digest() != self.source_sha256:
            raise RuntimeError("Source changed during training; refusing a mixed-code run")
        current = self.start_round(batch_index)
        if self.multiturn:
            audit = self.rollout_and_score_multiturn(current)
        else:
            self.rollout(current)
            audit = self.score(current)
        if audit["nonzero_advantage_responses"] == 0 and not self.plan["actor"].get("keep_zero_advantage_steps", False):
            self.skip_round(current)
            return
        if self.resident_actor and shutil.disk_usage(self.out).free < self.export_min_free:
            raise RuntimeError("Insufficient free space for the next model export")
        self.sleep_rollout(current)
        self.update_actor(current)
        self.verify_update(current)
        previous_checkpoint = self.checkpoint
        self.checkpoint = current.folder / f"actor/trainer/checkpoint-{current.end}"
        self.publish(current)
        self.finish_round(current)
        self.retire_export(previous_checkpoint, current)

    # Start of a run

    def prepare_prompts(self):
        plan = self.plan
        with phase(self.out, "prepare_prompts"):
            args = ["-m", "ktrl.trainer.online_batch", "prepare_multiturn" if self.multiturn else "prepare",
                    "--out", str(self.out), "--model", plan["model"]["path"], "--parquet", self.inputs["train_file"],
                    "--prompt-count", str(self.steps * self.inputs["prompts_per_step"]),
                    "--seed", str(self.inputs["seed"]),
                    "--max-prompt-tokens", str(self.inputs["max_prompt_tokens"])]
            if not plan["rollout"]["enable_thinking"]:
                args.append("--disable-thinking")
            if self.multiturn:
                from ktrl.trainer.multiturn.environment import environment_factory
                environment_factory(plan["multiturn"])  # A broken environment file should fail before the service starts.
                if plan["multiturn"]["environment"] is None:
                    args += ["--task", plan["multiturn"]["task"]]
                    if plan["multiturn"]["start_index"] is not None:
                        args += ["--start-index", str(plan["multiturn"]["start_index"])]
            else:
                args += ["--reward", json.dumps(plan["reward"])]
            run_worker(self.out, "prepare", args, runtime=self.runtime, omp_threads=self.omp_threads)
        self.prompts = read_json(self.out / "prompts.json")
        if self.multiturn:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(plan["model"]["path"], local_files_only=True)

    def publish_resumed_checkpoint(self):
        request = dict(model_path=str(self.checkpoint), load_format="safetensors",
                       flush_cache=True, recapture_cuda_graph=True)
        result = self.client.call("/update_weights_from_disk", request, timeout=1800)
        if not result.get("success"):
            raise RuntimeError(f"Resume publication failed: {result}")
        version = self.resume["optimizer_steps"]
        wait_publication_receipts(self.service_dir, version, self.rollout_tp, self.checkpoint,
                                  sha256(self.checkpoint / "publication-manifest.json"))
        self.probe(f"v{version}")
        save(self.out / "resumed.json", self.resume)

    def probe(self, version):
        control_probe(self.client, self.service_dir, self.prompts[0]["prompt"], version, self.inputs["seed"])

    # Generate and score

    def start_round(self, batch_index):
        size = self.inputs["prompts_per_step"]
        step = self.updates + 1
        current = Round(batch_index=batch_index, step=step, start=self.updates * self.updates_per_round,
                        end=step * self.updates_per_round, folder=self.out / f"round-{step:02d}",
                        questions=self.prompts[batch_index * size:(batch_index + 1) * size])
        current.folder.mkdir()
        save(current.folder / "prompts.json", current.questions)
        shutil.copyfile(self.config, current.folder / "recipe.yaml")
        save(current.folder / "round.json", dict(
            **self.inputs, policy_version=current.policy,
            rollout_correction=self.plan["rollout_correction"],
            calculate_log_probs=self.plan["rollout"]["calculate_log_probs"],
            norm_adv_by_std_in_grpo=self.plan["algorithm_params"]["norm_adv_by_std_in_grpo"],
            reward=self.plan.get("reward", {"name": "auto"}),
            dataset_batch=batch_index + 1, dataset_rows=[q["dataset_row"] for q in current.questions],
            actor_resume_checkpoint=str(self.checkpoint) if self.checkpoint and not self.resident_actor else None,
            resident_actor=self.resident_actor))
        if self.checkpoint:
            for rank in range(self.rollout_tp):
                proof = read_json(self.service_dir / f"published-{current.policy}-rank{rank}.json")
                assert proof["version"] == str(self.checkpoint) and proof["actor_step"] == current.start
        current.started_ns = time.time_ns()
        return current

    def rollout(self, current):
        settings = self.plan["rollout"]
        with phase(current.folder, f"live_rollout_{current.policy}"):
            current.tokens = generate(self.client, current.folder / "rollout", current.questions, self.inputs,
                                      current.policy, self.rollout_tp,
                                      calculate_log_probs=settings["calculate_log_probs"],
                                      **{key: settings[key] for key in ("temperature", "top_p", "top_k")})
        replays = self.graph_replays()
        assert all(r.get(current.policy, 0) > 0 for r in replays)
        self.save_policy_proof(current, replays)

    def score(self, current):
        folder = current.folder
        with phase(folder, "reward_advantage"):
            run_worker(folder, "score", ["-m", "ktrl.trainer.online_batch", "score", "--out", str(folder),
                                         "--model", self.plan["model"]["path"]], runtime=self.runtime)
        audit = read_json(folder / "batch" / "batch-audit.json")
        if self.steps > 2:
            archive_rollout(folder)
        return audit

    def rollout_and_score_multiturn(self, current):
        """The environment scores each episode, so generation and scoring are one call."""
        from ktrl.trainer.multiturn.rollout import run_multiturn_rollout_and_score
        with phase(current.folder, f"live_rollout_{current.policy}"):
            audit = run_multiturn_rollout_and_score(
                client=self.client, out=current.folder, questions=current.questions,
                plan=self.plan, policy_version=current.policy, tokenizer=self.tokenizer)
        current.tokens = int(audit["valid_response_tokens"])
        self.save_policy_proof(current, self.graph_replays())
        return audit

    def graph_replays(self):
        return [read_json(self.service_dir / f"replays-rank{rank}.json") for rank in range(self.rollout_tp)]

    def save_policy_proof(self, current, replays):
        save(current.folder / "rollout-policy-proof.json", dict(
            version=current.policy, rank_replays=replays,
            checkpoint=str(self.checkpoint) if self.checkpoint else "base"))

    def skip_round(self, current):
        save(current.folder / "skipped.json", dict(reason="all GRPO advantages are zero", policy=current.policy))
        self.log_metrics(current)
        current.folder.rename(self.out / f"skipped-batch-{current.batch_index + 1:04d}")
        self.save_cursor(current)

    # Update the Actor

    def sleep_rollout(self, current):
        """Take the GPUs from the service: wait until it is idle, then free its memory."""
        folder = current.folder
        with phase(folder, "sleep_rollout"):
            drain_rollout(self.client, folder, "before-sleep")
            save(folder / "release.json", self.client.call("/release_memory_occupation", {}, timeout=180))
            if self.plan["actor"]["exclusive_cpu_packed_weights"]:
                result = self.client.call("/update_weights_from_disk", dict(
                    model_path=f"ktrl-cpu-idle:{current.policy}", load_format="ktrl_cpu_idle",
                    flush_cache=True), timeout=300)
                if not result.get("success"):
                    raise RuntimeError(f"Rollout CPU packed retirement failed: {result}")
                save(folder / "cpu-packed-idle.json", result)
            gpu_snapshot(folder, "sleeping")
            guard_gpu((self.service_pgid,), actor_pid=self.actor_proc.pid if self.actor_proc else None,
                      devices=self.devices)

    def update_actor(self, current):
        folder = current.folder
        current.from_disk = self.checkpoint is not None and (not self.resident_actor or self.actor_proc is None)
        if self.resident_actor:
            save_freq = self.plan["save_freq"]
            current.model_only = not (save_freq and current.step % save_freq == 0)
        else:
            current.model_only = self.final_model_only and current.step == self.steps
        module = "ktrl.trainer.multiturn.actor_entry" if self.multiturn else "ktrl.workers.engine.fsdp.actor_update"
        args = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={self.actor_world}",
                "--module", module, "--config", str(self.config),
                "--batch-dir", str(folder / "batch"), "--out", str(folder / "actor")]
        if current.from_disk:
            args += ["--restore-from", str(self.checkpoint), "--resume-training"]
        with phase(folder, "actor_update"):
            if not self.resident_actor:
                if current.model_only:
                    args.append("--save-model-only")
                run_worker(folder, "actor", args, runtime=self.runtime, gpu=True, allowed=(self.service_pgid,),
                           omp_threads=self.omp_threads)
                return
            if self.actor_proc is None:
                args += ["--resident-rounds", str(self.steps)]
                self.actor_proc = self.workers.enter_context(resident_worker(
                    folder / "actor", args, (self.service_pgid,), runtime=self.runtime, omp_threads=self.omp_threads))
            else:
                (folder / "actor").mkdir()
                save(folder / "actor-ready.json", dict(step=current.step))
            wait_actor_round(self.actor_proc, folder / "actor/accepted.json")

    def verify_update(self, current):
        """The Actor must have made exactly this round's updates, from the state the last round left."""
        folder = current.folder
        proof = read_json(folder / "actor/accepted.json")
        assert (proof["updates"] == self.updates_per_round and proof["start_step"] == current.start
                and proof["end_step"] == current.end)
        assert proof["checkpoint_kind"] == ("model_only" if current.model_only else "full")
        self.checkpoint_kind = proof["checkpoint_kind"]
        if current.step == 1 or self.multiturn:
            return
        for rank in range(self.actor_world):
            resumed = read_json(folder / f"actor/resume-rank{rank}.json")
            check_resume_proof(resumed, step=current.start, epoch=current.step - 1,
                               from_disk=current.from_disk, audit=self.plan["resume_audit"])
            if self.resident_actor and not current.from_disk:
                previous = read_json(self.out / f"round-{current.step - 1:02d}/actor/resident-rank{rank}.json")
                latest = read_json(folder / f"actor/resident-rank{rank}.json")
                assert resumed["resident"] and resumed["pid"] == previous["pid"] == latest["pid"]
                assert previous["optimizer_id"] == latest["optimizer_id"]

    # Publish the new policy

    def publish(self, current):
        folder = current.folder
        mode = self.plan["actor"]["publication"].get("mode", "audit")
        with phase(folder, "publication_manifest"):
            current.manifest_sha = build_manifest(self.checkpoint, mode=mode)
        try:
            with phase(folder, "resume_publish"):
                self.load_weights(current)
                if self.use_control_probe:
                    self.probe(f"v{current.end}")
                    self.compare_control_logits(current)
        except BaseException as exc:
            failures = [read_json(path) for path in self.service_dir.glob("publication-failed-rank*.json")]
            save(folder / "publication-failed.json", dict(
                time_unix_ns=time.time_ns(), policy_step=current.step, checkpoint=str(self.checkpoint), error=str(exc),
                action="stop owned rollout; forbid next generation", rank_failures=failures))
            if self.actor_proc is not None and self.actor_proc.poll() is None:
                save(self.out / "actor-stop.json",
                     dict(step=current.step, reason="publication_failed", error=str(exc)))
            raise

    def load_weights(self, current):
        """Wake the service, make it load the checkpoint and check every rank's receipt."""
        folder = current.folder
        save(folder / "resume.json", self.client.call("/resume_memory_occupation", {}, timeout=180))
        drain_rollout(self.client, folder, "before-publication")
        reuse_graph = self.plan["rollout"].get("reuse_cuda_graph", False)
        request = dict(model_path=str(self.checkpoint), load_format="safetensors",
                       flush_cache=True, recapture_cuda_graph=not reuse_graph)
        save(folder / "publication-request.json", dict(
            **request, expected_version_id=current.end, expected_manifest_sha256=current.manifest_sha))
        result = self.client.call("/update_weights_from_disk", request, timeout=1800)
        save(folder / "publication.json", result)
        if not result.get("success"):
            raise RuntimeError(f"Rollout publication failed: {result}")
        receipts = wait_publication_receipts(self.service_dir, current.end, self.rollout_tp, self.checkpoint,
                                             current.manifest_sha)
        if reuse_graph and not all(r.get("graph_reused") is True and r.get("graph_recaptured") is False
                                   for r in receipts):
            raise RuntimeError("Missing CUDA graph reuse proof from rollout ranks")
        layers = read_json(self.checkpoint / "kt_full_experts.index.json")["layers"]
        verify_expert_publication(self.service_dir, current.end, receipts, layers, self.plan)

    def compare_control_logits(self, current):
        """The same prompt must give finite and different logits under the new weights."""
        import torch
        before, after = current.policy, f"v{current.end}"
        previous = torch.load(self.service_dir / f"{before}-control-logits.pt", weights_only=True)
        latest = torch.load(self.service_dir / f"{after}-control-logits.pt", weights_only=True)
        difference = (latest - previous).abs()
        assert torch.isfinite(latest).all() and difference.max().item() > 0
        save(current.folder / "same-input-publication-logits.json", dict(
            before=before, after=after, max_absolute_change=difference.max().item(),
            mean_absolute_change=difference.mean().item(), changed_elements=int((difference != 0).sum())))

    # End of a round and of the run

    def finish_round(self, current):
        folder, last = current.folder, current.step == self.steps
        if self.resident_actor:
            with phase(folder, "release_actor_compute"):
                release_actor_compute(
                    self.actor_proc, self.out, folder,
                    batch_index=current.batch_index, step=current.step, actor_end=current.end,
                    checkpoint=self.checkpoint, manifest_sha=current.manifest_sha,
                    plan=self.plan, model_only=current.model_only, final_round=last)
        ended_ns = time.time_ns()
        if self.resident_actor and last:
            if self.actor_proc.wait(timeout=900 if self.plan.get("export_final_hf") else 120) != 0:
                raise RuntimeError(
                    f"Resident Actor exited {self.actor_proc.returncode} after final post-publication handshake")
        append_json(self.out / "step-timings.jsonl", dict(
            step=current.step, policy_before=current.policy, policy_after=f"v{current.end}",
            step_wall_start_ns=current.started_ns, step_wall_end_ns=ended_ns,
            step_wall_s=(ended_ns - current.started_ns) / 1e9))
        save(folder / "accepted.json", dict(
            updates=self.updates_per_round, output_tokens=current.tokens,
            generated_policy=current.policy, published_policy=f"v{current.end}"))
        self.log_metrics(current)
        self.updates = current.step
        if not current.model_only:
            save(self.checkpoint / "ktrl-resume.json", dict(
                contract=contract(self.plan), completed_rounds=self.updates, optimizer_steps=current.end,
                batches_consumed=current.batch_index + 1, source_run=str(self.out)))
            retire_old_full_checkpoints(self.out, self.plan["keep_full_checkpoints"])
        self.save_cursor(current)

    def retire_export(self, checkpoint, current):
        """Free the weights the service no longer uses; full checkpoints and other runs' files stay."""
        if (self.resident_actor and checkpoint is not None and checkpoint.is_relative_to(self.out)
                and not (checkpoint / "ktrl-resume.json").exists()
                and not (checkpoint / "ktrl-resume-retired.json").exists()):
            retire_model_export(self.out, checkpoint, current.step - 1, current.start)

    def log_metrics(self, current):
        append_json(self.out / "metrics.jsonl", batch_metrics(self.out, current.folder), allow_nan=False)

    def save_cursor(self, current):
        save(self.out / "data-cursor.json", dict(
            batches_consumed=current.batch_index + 1, updates=self.updates,
            optimizer_steps=self.updates * self.updates_per_round))

    def finish(self):
        """Stop an Actor that still waits for skipped rounds, then generate once with the final policy."""
        if not self.updates:
            raise RuntimeError("No batch had nonzero GRPO advantages")
        if self.actor_proc is not None and self.updates < self.steps:
            save(self.out / "actor-stop.json", dict(step=self.updates))
            if self.actor_proc.wait(timeout=120) != 0:
                raise RuntimeError(f"Resident Actor exited {self.actor_proc.returncode}")
        policy = f"v{self.updates * self.updates_per_round}"
        tokens = min(self.runtime["final_probe_tokens"], self.inputs["max_response_tokens"])
        save(self.out / f"final-{policy}-generation.json", self.client.generate(dict(
            input_ids=self.prompts[0]["prompt"],
            sampling_params=dict(temperature=0, max_new_tokens=tokens, sampling_seed=self.inputs["seed"]))))
        assert all(r.get(policy, 0) > 0 for r in self.graph_replays())

    def accept(self):
        optimizer_steps = self.updates * self.updates_per_round
        save(self.out / "accepted.json", dict(
            real_online_updates=self.updates, dataset_batches=self.steps, skipped_batches=self.steps - self.updates,
            optimizer_steps=list(range(1, optimizer_steps + 1)),
            optimizer_state_verified_before_updates=[i * self.updates_per_round + 1 for i in range(1, self.updates)],
            final_generation_policy=f"v{optimizer_steps}", final_checkpoint_kind=self.checkpoint_kind,
            resident_actor=self.resident_actor,
            numerical_parity="deferred; no claim of actor-rollout numerical agreement"))


def save_source(out):
    """Record which code runs, and return its digest."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True)

    current = source_digest()
    save(out / "source.json", dict(repo=str(REPO.resolve()), source_sha256=current,
                                   head=git("rev-parse", "HEAD").strip(), dirty=bool(git("status", "--porcelain"))))
    if os.environ.get("KTRL_EXPECTED_SOURCE") and os.environ["KTRL_EXPECTED_SOURCE"] != current:
        raise RuntimeError("Source differs from the GPU-validated version")
    return current


def run(config, out, *, steps=2, final_model_only=False, resident_actor=False, resume_from=None):
    import fcntl
    out, config = out.resolve(), config.resolve()
    plan = load_plan(config, steps=steps, profiling="light")
    from ktrl.trainer.multiturn.observer import (
        emit_observer_config,
        observer_requested,
        require_formal_observer_level,
        resolve_profiles_dir,
    )
    observed = is_multiturn(plan) and observer_requested(plan["multiturn"])
    if observed:
        require_formal_observer_level()
    resume = load_resume(resume_from, plan) if resume_from else None
    check_request(plan, config, steps=steps, resident_actor=resident_actor, resume=resume)
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / ".rl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard_gpu(devices=plan["runtime"]["cuda_visible_devices"])
        out.mkdir()
        shutil.copyfile(config, out / "recipe.yaml")
        if resident_actor and shutil.disk_usage(out).free < plan["runtime"]["export_min_free_gib"] * 1024**3:
            raise RuntimeError("Insufficient free space for the first model export")
        save(out / "resolved-plan.json", plan)
        if observed:
            os.environ.setdefault("GPU_PROFILE_OUT", str(out))
            emit_observer_config(resolve_profiles_dir(out), role="driver",
                                 client_semaphore_cap=int(plan["multiturn"]["client_semaphore_cap"]))
        source_sha256 = save_source(out)
        status = "failed"
        try:
            Controller(config, out, plan, steps=steps, final_model_only=final_model_only,
                       resident_actor=resident_actor, resume_from=resume_from, resume=resume,
                       source_sha256=source_sha256).run()
            status = "complete"
        finally:
            save(out / "completion.json", dict(status=status, time_unix_ns=time.time_ns()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--resident-actor", action="store_true")
    parser.add_argument("--final-model-only", action="store_true")
    options = parser.parse_args()
    steps = options.steps if options.steps is not None else load_plan(options.config)["max_updates"]
    run(options.config, options.out, steps=steps, final_model_only=options.final_model_only,
        resident_actor=options.resident_actor)
