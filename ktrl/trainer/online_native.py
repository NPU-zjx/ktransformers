"""Run synchronous online RL in an isolated, explicitly selected host process tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import uuid

from ktrl.configs.recipe import REPO, load_plan, plan_runtime
from ktrl.workers.rollout.sglang.smoke import SGLangClient,validate_response,wait_ready
from .online import save,phase,gpu_snapshot
from ktrl.weights.identity import build_manifest, sha256
from ktrl.weights.publication_trace import profiled

def environment(out, actor, runtime, *, omp_threads=None):
    (out/'tmp').mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.pop('DOCKER_HOST',None)
    omp_val = str(omp_threads) if omp_threads is not None else ('2' if actor else '4')
    env.update(PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS=omp_val,
        MKL_NUM_THREADS=omp_val,TOKENIZERS_PARALLELISM='false',WANDB_DISABLED='true',
        XDG_CACHE_HOME=str(out/'cache'),TRITON_CACHE_DIR=str(out/'cache/triton'),
        TMPDIR=str(out/'tmp'),CUDA_CACHE_PATH=str(out/'cache/cuda'),TORCH_EXTENSIONS_DIR=str(out/'cache/extensions'),
        TORCHINDUCTOR_CACHE_DIR=str(out/'cache/inductor'),FLASHINFER_WORKSPACE_BASE=str(out/'cache/flashinfer'))
    if runtime["cuda_visible_devices"] is not None:
        env["CUDA_VISIBLE_DEVICES"] = runtime["cuda_visible_devices"]
    lib_paths = runtime["library_paths"] if actor else (runtime.get("rollout_library_paths") or runtime["library_paths"])
    if lib_paths:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_paths +
                                               ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    inherited = [env["PYTHONPATH"]] if env.get("PYTHONPATH") else []
    if actor:
        if runtime.get("actor_cuda_allocator_conf"):
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            env["PYTORCH_ALLOC_CONF"] = runtime["actor_cuda_allocator_conf"]
        env.update(PYTHONPATH=os.pathsep.join([str(REPO), *runtime["actor_pythonpath"], *inherited]),
                   KT_SFT_PROFILE='1')
    else:
        paths = [REPO / "ktrl/workers/rollout/sglang/publication_worker", REPO,
                 REPO / "third_party/sglang/python"]
        env.update(PYTHONPATH=os.pathsep.join([*(str(path) for path in paths),
                                              *runtime["rollout_pythonpath"], *inherited]),
            KTRL_PUBLICATION_OUTPUT=str(out),KTRL_ONLINE_PHASES='1',KTRL_SKIP_LOGITS_DUMP='1',
            KTRL_REQUEST_SEEDS='1',
            KT_PHASE_HOOKS='1',KT_TORCH_DIAGNOSTIC='0',SGLANG_PROFILE_V2='0')
    return env


def process_group(pid):
    return os.getpgid(pid)


def owned_descendant(pid, owner_pid):
    """Torch elastic can put each rank in a separate process group."""
    while pid > 1:
        if pid == owner_pid:
            return True
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except (FileNotFoundError, ProcessLookupError):
            return False
        pid = int(next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:")))
    return False


def guard_gpu(allowed=(), *, actor_pid=None, devices=None):
    selector = [f"--id={devices}"] if devices else []
    ids=subprocess.check_output(['nvidia-smi',*selector,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    for value in ids.splitlines():
        try:
            pgid=process_group(int(value))
        except ProcessLookupError:
            continue
        if pgid not in allowed and not (actor_pid and owned_descendant(int(value), actor_pid)):
            raise RuntimeError(f'Unrelated GPU process {value}; no new workload started')


def run_worker(out,stage,args,*,runtime,gpu=False,allowed=(),omp_threads=None):
    folder=out/stage
    folder.mkdir()
    env=environment(folder,True,runtime,omp_threads=omp_threads)
    if not gpu:
        env['CUDA_VISIBLE_DEVICES']=''
    else:
        guard_gpu(allowed, devices=runtime["cuda_visible_devices"])
    argv=[runtime["python"],'-B']+args
    from .precision_gate import source_digest
    save(folder/'launch.json',dict(argv=argv,environment=env_subset(env),source_sha256=source_digest()))
    with (folder/'run.log').open('x') as log:
        result=subprocess.run(argv,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
    save(folder/'exit.json',dict(exit_code=result.returncode))
    if result.returncode:
        raise RuntimeError(f'{stage} exited {result.returncode}; see {folder}/run.log')


def env_subset(env):
    return {k:v for k,v in env.items() if k in ('PYTHONPATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','KT_SFT_PROFILE')
            or k.startswith('KTRL_')}


@contextmanager
def resident_worker(out, args, allowed, *, runtime=None, omp_threads=None):
    runtime = runtime or plan_runtime({}, Path.cwd())
    guard_gpu(allowed, devices=runtime["cuda_visible_devices"])
    out.mkdir()
    env = environment(out, True, runtime, omp_threads=omp_threads)
    argv = [runtime["python"], '-B', *args]
    from .precision_gate import source_digest
    save(out/'launch.json', dict(argv=argv, environment=env_subset(env), source_sha256=source_digest()))
    with (out/'run.log').open('x') as log:
        proc = subprocess.Popen(argv, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        save(out/'exit.json', dict(exit_code=proc.returncode))


def wait_publication_receipts(service, version, world, checkpoint, manifest_sha, *, timeout=10.0):
    """Allow all TP ranks to finish their atomic receipt renames after RPC success."""
    deadline = time.monotonic() + timeout
    receipts = []
    for rank in range(world):
        path = service / f"published-v{version}-rank{rank}.json"
        while True:
            try:
                proof = json.loads(path.read_bytes())
                break
            except FileNotFoundError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Missing publication receipt {path}") from exc
                time.sleep(min(remaining, 0.01))
        expected = {"rank": rank, "version": str(checkpoint),
                    "actor_step": version, "manifest_sha256": manifest_sha}
        for key, value in expected.items():
            if proof.get(key) != value:
                raise RuntimeError(f"Invalid {key} in publication receipt {path}")
        receipts.append(proof)
    return receipts


def wait_actor_round(proc, proof, timeout=7200):
    deadline = time.monotonic() + timeout
    while not proof.is_file():
        if proc.poll() is not None:
            if proc.returncode == 0 and proof.is_file():
                break
            raise RuntimeError(f"Resident Actor exited {proc.returncode} before {proof}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Resident Actor did not produce {proof}")
        time.sleep(.2)


def release_actor_compute(actor_proc, out, current, *, batch_index, step, actor_end,
                          checkpoint, manifest_sha, plan, model_only, final_round, timeout=300):
    """Post-publication versioned handshake: authorize Actor BF16 retirement (or noop) and wait for all-rank ACKs."""
    started = time.monotonic()
    actor_world = plan["actor"]["world_size"]
    index = json.loads((checkpoint / "kt_full_experts.index.json").read_text())
    expected_layers = len(index.get("layers", {}))
    if plan["actor"]["stream_cpu_expert_publication"] and model_only:
        publication_nonce = index.get("nonce")
        if not isinstance(publication_nonce, str) or not publication_nonce:
            raise RuntimeError(f"Missing projection stream nonce in {checkpoint / 'kt_full_experts.index.json'}")
    else:
        publication_nonce = f"disk-{manifest_sha[:32]}"

    action = "retire" if plan["actor"]["retire_actor_bf16_compute_copy"] else "noop"
    request = dict(
        run_id=str(out),
        batch=batch_index + 1,
        round_step=step,
        policy_version=f"v{actor_end}",
        actor_step=actor_end,
        publication_nonce=publication_nonce,
        manifest_sha256=manifest_sha,
        action=action,
        final_round=bool(final_round),
        time_unix_ns=time.time_ns(),
    )
    request_path = current / f"actor-release-compute-v{actor_end}.json"
    save(request_path, request)

    ack_paths = [current / "actor" / f"release-compute-ack-v{actor_end}-rank{rank}.json"
                 for rank in range(actor_world)]
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in ack_paths):
        if actor_proc.poll() is not None:
            if actor_proc.returncode == 0 and all(path.is_file() for path in ack_paths):
                break
            raise RuntimeError(
                f"Resident Actor exited {actor_proc.returncode} before writing all release-compute ACKs for v{actor_end}"
            )
        if time.monotonic() >= deadline:
            missing = [p.name for p in ack_paths if not p.is_file()]
            raise TimeoutError(f"Timed out waiting for Actor release-compute ACKs for v{actor_end}: {missing}")
        time.sleep(0.05)

    acks = []
    for rank, path in enumerate(ack_paths):
        ack = json.loads(path.read_text())
        if (ack.get("status") != "ok"
                or ack.get("rank") != rank
                or ack.get("round_step") != step
                or ack.get("actor_step") != actor_end
                or ack.get("policy_version") != f"v{actor_end}"
                or ack.get("publication_nonce") != publication_nonce
                or ack.get("manifest_sha256") != manifest_sha
                or ack.get("action") != action):
            raise RuntimeError(f"Invalid Actor release-compute ACK on rank {rank} for v{actor_end}: {ack}")
        if rank == 0:
            if action == "retire":
                if (ack.get("retired_layers") != expected_layers
                        or ack.get("retired_storage_bytes", 0) <= 0
                        or ack.get("post_storage_bytes") != 0):
                    raise RuntimeError(f"Incomplete Actor BF16 retirement reported on rank 0 for v{actor_end}: {ack}")
            else:
                if ack.get("retired_layers") != 0 or ack.get("retired_storage_bytes") != 0:
                    raise RuntimeError(f"Unexpected BF16 retirement reported under action='noop' for v{actor_end}: {ack}")
        acks.append(ack)

    summary = dict(
        policy_version=f"v{actor_end}",
        round_step=step,
        actor_step=actor_end,
        action=action,
        publication_nonce=publication_nonce,
        manifest_sha256=manifest_sha,
        expected_layers=expected_layers,
        seconds=time.monotonic() - started,
        acks=acks,
    )
    save(current / f"release-compute-verified-v{actor_end}.json", summary)
    return summary


def drain_rollout(client,folder,label):
    deadline=time.monotonic()+120
    attempts=0
    while True:
        attempts+=1
        try:
            result=client.call('/flush_cache',{},timeout=30)
            save(folder/f'{label}-drained.json',dict(attempts=attempts,response=result,
                native_scheduler_confirmed_empty=True,time_unix_ns=time.time_ns()))
            return
        except urllib.error.HTTPError as exc:
            if exc.code!=400 or time.monotonic()>deadline:raise
            time.sleep(.1)


@profiled('control_probe')
def control_probe(client,folder,prompt,version,seed=42):
    save(folder/'capture-next-prefill.json',dict(filename=f'{version}-control-logits.pt'))
    result=client.generate(dict(input_ids=prompt,sampling_params=dict(temperature=0,max_new_tokens=2,ignore_eos=True,sampling_seed=seed)))
    assert not (folder/'capture-next-prefill.json').exists()
    assert (folder/f'{version}-control-logits.pt').is_file()
    save(folder/f'{version}-control-response.json',result)
    drain_rollout(client,folder,version+'-control')


@contextmanager
def resources(out):
    stop=threading.Event()
    def collect():
        with (out/'resources.jsonl').open('x') as log:
            while not stop.is_set():
                record=dict(time_unix_ns=time.time_ns(),meminfo=Path('/proc/meminfo').read_text())
                for key,query in [('gpu','index,memory.used,memory.free'),('processes','pid,gpu_uuid,used_memory')]:
                    option='--query-gpu=' if key=='gpu' else '--query-compute-apps='
                    p=subprocess.run(['nvidia-smi',option+query,'--format=csv,noheader,nounits'],capture_output=True,text=True)
                    record[key]=p.stdout;record[key+'_returncode']=p.returncode
                log.write(json.dumps(record)+'\n');log.flush()
                stop.wait(5)
    thread=threading.Thread(target=collect,daemon=True);thread.start()
    try:yield
    finally:stop.set();thread.join(timeout=30)


@contextmanager
def service(config,folder,plan):
    runtime = plan["runtime"]
    guard_gpu(devices=runtime["cuda_visible_devices"])
    folder.mkdir()
    rollout=plan["rollout"]
    args=rollout['server_args']
    from .service_ports import reserve_service_port
    with reserve_service_port(folder) as port:
        name='ktrl-'+uuid.uuid4().hex[:12]
        argv=[runtime.get("rollout_python") or runtime["python"],'-m',rollout['native_entrypoint']]
        for key,value in args.items():
            if value is None:
                continue
            if isinstance(value,bool):
                if value:argv+=['--'+key.replace('_','-')]
            elif isinstance(value,list):
                argv+=['--'+key.replace('_','-'), *(str(v) for v in value)]
            else:
                argv+=['--'+key.replace('_','-'),str(value)]
        batch = plan["inputs"]["responses_per_update"]
        argv+=['--host','127.0.0.1','--port',str(port),'--served-model-name',name,
            '--context-length',str(plan['inputs']['context_length'])]
        if 'max_running_requests' not in args:
            argv+=['--max-running-requests',str(batch)]
        if 'chunked_prefill_size' not in args:
            argv+=['--chunked-prefill-size',str(plan["inputs"]["max_prompt_tokens"])]
        if 'cuda_graph_bs' not in args and 'cuda_graph_max_bs' not in args:
            argv+=['--cuda-graph-max-bs',str(batch)]
        argv+=['--disable-shared-experts-fusion','--random-seed',str(plan['inputs']['seed']),
            '--skip-server-warmup','--enable-memory-saver','--enable-weights-cpu-backup']
        if 'sampling_backend' not in args:
            argv+=['--sampling-backend','pytorch']
        if 'json_model_override_args' not in args:
            cfg_json = Path(plan['model']['path']) / 'config.json'
            if cfg_json.is_file():
                mcfg = json.loads(cfg_json.read_text(encoding='utf-8'))
                if mcfg.get('rope_theta') is not None:
                    argv += ['--json-model-override-args', json.dumps({'rope_theta': mcfg['rope_theta']})]
        env=environment(folder,False,runtime,omp_threads=plan['actor'].get('omp_num_threads'))
        env['KTRL_REUSE_CUDA_GRAPH'] = '1' if rollout.get('reuse_cuda_graph') else '0'
        env.pop('KTRL_NATIVE_GPU_EXPERTS', None)
        if rollout.get('native_gpu_moe'):
            env['KTRL_NATIVE_GPU_EXPERTS'] = str(rollout['expert_placement']['gpu']['count'])
        env['KTRL_EXCLUSIVE_CPU_PACKED'] = '1' if plan['actor']['exclusive_cpu_packed_weights'] else '0'
        save(folder/'launch.json',dict(argv=argv,environment=env_subset(env),name=name,port=port))
        with (folder/'server.log').open('x') as log:
            proc=subprocess.Popen(argv,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'process.json',dict(pid=proc.pid,process_group=proc.pid))
        monitor_stop=threading.Event()
        monitor=threading.Thread(target=monitor_publication_failure,args=(folder,proc.pid,monitor_stop),daemon=True)
        monitor.start()
        client=SGLangClient(f'http://127.0.0.1:{port}')
        try:
            skip_exact = {'max_total_tokens', 'cuda_graph_bs', 'piecewise_cuda_graph_tokens'}
            expected={k: v for k, v in args.items() if v is not None and k not in skip_exact}
            expected.update(enable_memory_saver=True,context_length=plan['inputs']['context_length'],
                served_model_name=name,disable_cuda_graph=False)
            wait_ready(client, lambda: proc.poll() is None, expected, folder)
            yield client,proc.pid
        finally:
            monitor_stop.set();monitor.join(timeout=2)
            # The HTTP parent may already have exited after a worker fault. Its
            # remaining worker process group still belongs to this service.
            try:
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=30)
            deadline=time.monotonic()+30
            while True:
                try:os.killpg(proc.pid,0)
                except ProcessLookupError:break
                if time.monotonic()>=deadline:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    break
                time.sleep(.5)
            save(folder/'exit.json',dict(pid=proc.pid,exit_code=proc.returncode))


def _pid_is_dead_or_zombie(worker_pid: int) -> bool:
    stat_path = Path(f"/proc/{worker_pid}/stat")
    try:
        stat_text = stat_path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return True
    rparen = stat_text.rfind(")")
    if rparen != -1 and rparen + 2 < len(stat_text):
        state = stat_text[rparen + 2]
        if state in ("Z", "X"):
            return True
    try:
        os.kill(worker_pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def monitor_publication_failure(folder,pid,stop):
    """A failed or SIGKILLed TP worker may leave HTTP/peers blocked; stop its owned server."""
    while not stop.wait(.1):
        failures=list(folder.glob('publication-failed-rank*.json'))
        if failures:
            path=Path(f'/proc/{pid}/cmdline')
            if not path.exists():return
            raw_cmd=path.read_bytes()
            if not raw_cmd:return
            command=raw_cmd.split(b'\0')
            launch=json.loads((folder/'launch.json').read_text())
            assert launch['name'].encode() in command and os.getpgid(pid)==pid,'Service identity changed'
            save(folder/'failure-supervisor.json',dict(pid=pid,signal='SIGQUIT',
                reason='Publication worker failed; unblock HTTP and stop owned process tree',
                failures=[p.name for p in failures],time_unix_ns=time.time_ns()))
            os.kill(pid,signal.SIGQUIT)
            return
        dead_workers = []
        for pid_file in sorted(folder.glob('tp-worker-rank*.pid')):
            try:
                info = json.loads(pid_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            worker_pid = info.get("pid")
            if isinstance(worker_pid, int) and worker_pid > 1 and _pid_is_dead_or_zombie(worker_pid):
                dead_workers.append({"rank": info.get("rank"), "pid": worker_pid, "file": pid_file.name})
        if dead_workers:
            path=Path(f'/proc/{pid}/cmdline')
            if not path.exists():return
            raw_cmd=path.read_bytes()
            if not raw_cmd:return
            command=raw_cmd.split(b'\0')
            launch=json.loads((folder/'launch.json').read_text())
            assert launch['name'].encode() in command and os.getpgid(pid)==pid,'Service identity changed'
            save(folder/'failure-supervisor.json',dict(pid=pid,signal='SIGKILL',
                reason='TP worker process disappeared (SIGKILL/OOM); fail-stop entire rollout group',
                dead_workers=dead_workers,time_unix_ns=time.time_ns()))
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return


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
    from .phase_completion import wait_phase_traces
    traces=wait_phase_traces(target, world_size=tp_size)
    save(folder/'phase-complete.json',dict(ranks=[t['rank'] for t in traces],
        decode_counts=[sum(row['phase']=='DECODE' for row in t['rows']) for t in traces],
        time_unix_ns=time.time_ns()))
    return tokens


def retire_model_export(root, checkpoint, step, optimizer_step=None):
    """Remove only manifest-listed weight shards from a superseded run export."""
    optimizer_step = step if optimizer_step is None else optimizer_step
    expected = root / f"round-{step:02d}" / "actor" / "trainer" / f"checkpoint-{optimizer_step}"
    if checkpoint.resolve() != expected or not checkpoint.is_relative_to(root):
        raise ValueError(f"Unexpected checkpoint path: {checkpoint}")
    manifest = json.loads((checkpoint / "publication-manifest.json").read_text())
    if manifest["version_id"] != optimizer_step:
        raise ValueError(f"Unexpected checkpoint version at {checkpoint}")
    shards = [checkpoint / name for name in manifest["files"] if name.endswith(".safetensors")]
    if manifest.get("nonexpert_transport") == "shm" and not shards:
        save(checkpoint.parent.parent / "export-retired.json",
             dict(step=step, manifest=str(checkpoint / "publication-manifest.json"),
                  removed_files=[], nonexpert_transport="shm"))
        return
    if not shards or any(p.resolve().parent != checkpoint or p.is_symlink() for p in shards):
        raise ValueError(f"Unsafe publication shards at {checkpoint}")
    for shard in shards:
        shard.unlink()
    save(checkpoint.parent.parent / "export-retired.json",
         dict(step=step, manifest=str(checkpoint / "publication-manifest.json"),
              removed_files=[shard.name for shard in shards]))


def verify_frequency_publication(root, step, layers, plan):
    """Cross-check all rank proofs and CPU samples against the frozen rollout plan."""
    import torch
    placement = plan["rollout"]["expert_placement"]
    total = placement["routed_experts_per_moe_layer"]
    budget = placement["gpu"]["count"]
    layout = None
    for rank in range(plan["rollout"]["server_args"]["tp_size"]):
        proof = json.loads((root / f"published-v{step}-rank{rank}.json").read_text())
        if rank == 0:
            layout = proof["frequency_layout"]
            ids = layout["gpu_ids"]
            if (layout["activation_sha256"] != placement["activation_sha256"] or set(ids) != set(layers)
                    or sum(map(len, ids.values())) != budget * len(layers)
                    or any(row != sorted(set(row)) or not set(row) <= set(range(total)) for row in ids.values())):
                raise RuntimeError("Invalid frequency placement proof")
            gpu_layers = sum(bool(row) for row in ids.values())
            cpu_layers = sum(len(row) < total for row in ids.values())
        if (proof["frequency_layout"] != layout or proof["gpu_experts_per_layer"] != budget
                or proof["gpu_expert_layers"] != gpu_layers or proof["gpu_projections_verified"] != 3 * gpu_layers
                or proof["cpu_expert_layers"] != (cpu_layers if rank == 0 else 0)):
            raise RuntimeError(f"Incomplete frequency publication on rank {rank}")
    for layer, gpu in ids.items():
        cpu = sorted(set(range(total)) - set(gpu))
        if not cpu:
            continue
        check = json.loads((root / f"cpu-verified-v{step}-layer{layer}.json").read_text())
        size = min(len(cpu), plan["model"]["experts_per_token"])
        sample = torch.linspace(0, len(cpu) - 1, size, dtype=torch.float64).long().tolist()
        if (check["selected_experts"] != [cpu[i] for i in sample]
                or not check["packed_native_forward_relative_l2"] <= .06):
            raise RuntimeError(f"CPU expert verification failed on layer {layer}")


def archive_rollout(current):
    """Keep lossless raw rollout evidence in a bounded-size per-batch archive."""
    rollout = current / "rollout"
    archive = current / "rollout.tar.gz"
    if rollout.resolve() != current.resolve() / "rollout" or rollout.is_symlink():
        raise ValueError(f"Unexpected rollout path: {rollout}")
    with tarfile.open(archive, "x:gz", compresslevel=1) as writer:
        writer.add(rollout, arcname="rollout")
    with tarfile.open(archive, "r:gz") as reader:
        expected = {p.relative_to(current).as_posix(): p.stat().st_size for p in rollout.rglob("*") if p.is_file()}
        actual = {item.name: item.size for item in reader if item.isfile()}
        if actual != expected:
            raise RuntimeError(f"Incomplete rollout archive: {archive}")
    save(current / "rollout-archive.json", dict(file=archive.name, sha256=sha256(archive), files=len(expected)))
    shutil.rmtree(rollout)


def run(config,out,*,steps=2,final_model_only=False,resident_actor=False,resume_from=None):
    import fcntl
    out=out.resolve();config=config.resolve()
    plan=load_plan(config,steps=steps,profiling='light')
    mt_cfg = plan.get("multiturn", {})
    mt_enabled = bool(mt_cfg.get("enabled", False))
    if mt_enabled:
        from ktrl.trainer.multiturn.observer import emit_observer_config, require_formal_observer_level, resolve_profiles_dir
        require_formal_observer_level()
    from .resume import check_resume_proof, load_resume, contract, retire_old_full_checkpoints
    resume = load_resume(resume_from, plan) if resume_from else None
    gpu_experts = plan["rollout"]["expert_placement"]["gpu"]["count"]
    if gpu_experts and not resident_actor:
        raise ValueError("GPU expert rollout requires a resident Actor")
    if (gpu_experts and not plan["rollout"].get("native_gpu_moe")
            and (resume or (plan["save_freq"] and plan["save_freq"] <= steps))):
        raise ValueError("KT GPU expert rollout requires streamed updates without full checkpoints or resume")
    runtime = plan["runtime"]
    devices = runtime["cuda_visible_devices"]
    actor_world = plan["actor"]["world_size"]
    updates_per_round = plan["actor"]["optimizer_steps_per_rollout"]
    rollout_tp = plan["rollout"]["server_args"]["tp_size"]
    if devices is not None and (len(devices.split(",")) if devices else 0) < max(actor_world, rollout_tp):
        raise ValueError("Selected CUDA devices do not cover Actor world size and rollout TP")
    if not plan["inputs"]["train_file"]:
        raise ValueError("Online execution requires data.train_file")
    if plan["inputs"]["max_response_tokens"] < 2:
        raise ValueError("Online rollout verification requires max_response_tokens >= 2")
    if runtime["require_precision_gate"]:
        from .precision_gate import digest, verify
        gate = verify(config)
        if resident_actor:
            validation = gate.get('resident_validation', {})
            if not validation or digest(validation['path']) != validation['sha256']:
                raise RuntimeError("Resident Actor requires verified native smoke evidence")
            proof = json.loads(Path(validation['path']).read_text())
            if proof.get('resident_updates', 0) < min(steps, 3) or proof.get('source_sha256') != gate['source_sha256']:
                raise RuntimeError("Resident Actor smoke did not verify this source")
    export_free = runtime["export_min_free_gib"] * 1024**3
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent/'.rl.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard_gpu(devices=devices)
        out.mkdir()
        shutil.copyfile(config,out/'recipe.yaml')
        if resident_actor and shutil.disk_usage(out).free < export_free:
            raise RuntimeError("Insufficient free space for the first model export")
        save(out/'resolved-plan.json',plan)
        if mt_enabled:
            os.environ.setdefault("GPU_PROFILE_OUT", str(out))
            emit_observer_config(
                resolve_profiles_dir(out),
                role="driver",
                client_semaphore_cap=int(mt_cfg["client_semaphore_cap"]),
            )
        from .precision_gate import source_digest
        launch_digest = source_digest()
        save(out/"source.json",dict(repo=str(REPO.resolve()),source_sha256=launch_digest,
             head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
             dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=REPO,text=True))))
        if os.environ.get("KTRL_EXPECTED_SOURCE") and os.environ["KTRL_EXPECTED_SOURCE"] != launch_digest:
            raise RuntimeError("Source differs from the GPU-validated version")
        status='failed';checkpoint=resume_from.resolve() if resume_from else None
        try:
            with resources(out):
                with phase(out,'prepare_prompts'):
                    inputs = plan["inputs"]
                    batch_size = inputs["prompts_per_step"]
                    prep_stage = 'prepare_multiturn' if mt_enabled else 'prepare'
                    prep_args = ['-m','ktrl.trainer.online_batch',prep_stage,'--out',str(out),
                        '--model',plan['model']['path'],'--parquet',plan['inputs']['train_file'],
                        '--prompt-count',str(steps*batch_size),'--seed',str(inputs['seed']),
                        '--max-prompt-tokens',str(inputs['max_prompt_tokens'])]
                    if not plan['rollout']['enable_thinking']:
                        prep_args.append('--disable-thinking')
                    run_worker(out,'prepare',prep_args, runtime=runtime, omp_threads=plan['actor'].get('omp_num_threads'))
                prompt_schedule=json.loads((out/'prompts.json').read_text())
                mt_tokenizer = None
                if mt_enabled:
                    from transformers import AutoTokenizer
                    mt_tokenizer = AutoTokenizer.from_pretrained(plan['model']['path'], local_files_only=True)
                disable_cp = bool(plan['actor'].get('disable_control_probe', False))
                with service(config,out/'service',plan) as (client,pgid), ExitStack() as workers:
                    actor_proc = None
                    probe_prompt = prompt_schedule[0]["prompt"]
                    if not disable_cp:
                        control_probe(client,out/'service',probe_prompt,'v0',plan['inputs']['seed'])
                    updates = resume["completed_rounds"] if resume else 0
                    if resume:
                        request = dict(model_path=str(checkpoint), load_format="safetensors",
                                       flush_cache=True, recapture_cuda_graph=True)
                        result = client.call("/update_weights_from_disk", request, timeout=1800)
                        if not result.get("success"):
                            raise RuntimeError(f"Resume publication failed: {result}")
                        version = resume["optimizer_steps"]
                        wait_publication_receipts(
                            out / "service", version, rollout_tp, checkpoint,
                            sha256(checkpoint / "publication-manifest.json"),
                        )
                        control_probe(client,out/"service",probe_prompt,f"v{version}",inputs["seed"])
                        save(out/"resumed.json",resume)
                    for batch_index in range(resume["batches_consumed"] if resume else 0, steps):
                        if source_digest() != launch_digest:
                            raise RuntimeError("Source changed during training; refusing a mixed-code run")
                        step = updates + 1
                        actor_start = updates * updates_per_round
                        actor_end = step * updates_per_round
                        questions = prompt_schedule[batch_index*batch_size:(batch_index+1)*batch_size]
                        current=out/f'round-{step:02d}';current.mkdir()
                        save(current/'prompts.json', questions)
                        shutil.copyfile(config,current/'recipe.yaml')
                        policy=f'v{actor_start}'
                        save(current/'round.json',dict(**plan['inputs'],policy_version=policy,
                            rollout_correction=plan["rollout_correction"],
                            calculate_log_probs=plan["rollout"]["calculate_log_probs"],
                            norm_adv_by_std_in_grpo=plan["algorithm_params"]["norm_adv_by_std_in_grpo"],
                            reward=plan.get("reward", {"name": "auto"}),
                            dataset_batch=batch_index+1, dataset_rows=[q["dataset_row"] for q in questions],
                            actor_resume_checkpoint=str(checkpoint) if checkpoint and not resident_actor else None,
                            resident_actor=resident_actor))
                        if checkpoint:
                            for rank in range(rollout_tp):
                                proof=json.loads((out/f'service/published-{policy}-rank{rank}.json').read_text())
                                assert proof['version']==str(checkpoint) and proof['actor_step']==actor_start
                        step_wall_start_ns = time.time_ns()
                        if mt_enabled:
                            from ktrl.trainer.multiturn.rollout import run_multiturn_rollout_and_score
                            with phase(current,f'live_rollout_{policy}'):
                                batch_audit = run_multiturn_rollout_and_score(
                                    client=client, out=current, questions=questions,
                                    plan=plan, policy_version=policy, tokenizer=mt_tokenizer,
                                )
                            tokens = int(batch_audit["valid_response_tokens"])
                            replays=[json.loads((out/f'service/replays-rank{r}.json').read_text()) for r in range(rollout_tp)]
                            save(current/'rollout-policy-proof.json',dict(version=policy,rank_replays=replays,
                                checkpoint=str(checkpoint) if checkpoint else 'base'))
                        else:
                            with phase(current,f'live_rollout_{policy}'):
                                tokens=generate(client,current/'rollout',questions,plan['inputs'],policy,rollout_tp,
                                                calculate_log_probs=plan["rollout"]["calculate_log_probs"],
                                                **{key:plan["rollout"][key] for key in ("temperature","top_p","top_k")})
                            replays=[json.loads((out/f'service/replays-rank{r}.json').read_text()) for r in range(rollout_tp)]
                            assert all(r.get(policy,0)>0 for r in replays)
                            save(current/'rollout-policy-proof.json',dict(version=policy,rank_replays=replays,
                                checkpoint=str(checkpoint) if checkpoint else 'base'))
                            with phase(current,'reward_advantage'):
                                run_worker(current,'score',['-m','ktrl.trainer.online_batch','score','--out',str(current),'--model',plan['model']['path']],runtime=runtime)
                            batch_audit = json.loads((current/'batch'/'batch-audit.json').read_text())
                            if steps > 2:
                                archive_rollout(current)
                        if batch_audit["nonzero_advantage_responses"] == 0 and not plan["actor"].get("keep_zero_advantage_steps", False):
                            save(current/'skipped.json', dict(reason="all GRPO advantages are zero", policy=policy))
                            from .metrics import batch_metrics
                            with (out/"metrics.jsonl").open("a") as log:
                                log.write(json.dumps(batch_metrics(out, current), allow_nan=False)+"\n")
                            current.rename(out/f"skipped-batch-{batch_index+1:04d}")
                            save(out/'data-cursor.json', dict(batches_consumed=batch_index+1, updates=updates, optimizer_steps=updates*updates_per_round))
                            continue
                        if resident_actor and shutil.disk_usage(out).free < export_free:
                            raise RuntimeError("Insufficient free space for the next model export")
                        with phase(current,'sleep_rollout'):
                            drain_rollout(client,current,'before-sleep')
                            save(current/'release.json',client.call('/release_memory_occupation',{},timeout=180))
                            if plan['actor']['exclusive_cpu_packed_weights']:
                                result = client.call('/update_weights_from_disk', dict(
                                    model_path=f'ktrl-cpu-idle:v{actor_start}', load_format='ktrl_cpu_idle',
                                    flush_cache=True), timeout=300)
                                if not result.get('success'):
                                    raise RuntimeError(f'Rollout CPU packed retirement failed: {result}')
                                save(current/'cpu-packed-idle.json', result)
                            gpu_snapshot(current,'sleeping')
                            guard_gpu((pgid,), actor_pid=actor_proc.pid if actor_proc else None, devices=devices)
                        actor_module = 'ktrl.trainer.multiturn.actor_entry' if mt_enabled else 'ktrl.workers.engine.fsdp.actor_update'
                        args=['-m','torch.distributed.run','--standalone',f'--nproc_per_node={actor_world}',
                            '--module',actor_module,'--config',str(config),
                            '--batch-dir',str(current/'batch'),'--out',str(current/'actor')]
                        from_disk = checkpoint is not None and (not resident_actor or actor_proc is None)
                        if from_disk:
                            args+=['--restore-from',str(checkpoint),'--resume-training']
                        model_only = ((not (plan['save_freq'] and step % plan['save_freq'] == 0)) if resident_actor
                                      else (final_model_only and step == steps))
                        if model_only and not resident_actor:
                            args.append('--save-model-only')
                        with phase(current,'actor_update'):
                            if resident_actor:
                                if actor_proc is None:
                                    args += ['--resident-rounds', str(steps)]
                                    actor_proc = workers.enter_context(resident_worker(current/'actor',args,(pgid,),runtime=runtime,omp_threads=plan['actor'].get('omp_num_threads')))
                                else:
                                    (current/'actor').mkdir()
                                    save(current/'actor-ready.json',dict(step=step))
                                wait_actor_round(actor_proc,current/'actor/accepted.json')
                            else:
                                run_worker(current,'actor',args,runtime=runtime,gpu=True,allowed=(pgid,),omp_threads=plan['actor'].get('omp_num_threads'))
                        actor_proof=json.loads((current/'actor/accepted.json').read_text())
                        assert actor_proof['updates']==updates_per_round and actor_proof['start_step']==actor_start and actor_proof['end_step']==actor_end
                        assert actor_proof['checkpoint_kind']==('model_only' if model_only else 'full')
                        if step > 1 and not mt_enabled:
                            for rank in range(actor_world):
                                resumed=json.loads((current/f'actor/resume-rank{rank}.json').read_text())
                                check_resume_proof(resumed, step=actor_start, epoch=step-1,
                                                   from_disk=from_disk, audit=plan["resume_audit"])
                                if resident_actor and not from_disk:
                                    previous_path = out/f'round-{step-1:02d}/actor/resident-rank{rank}.json'
                                    previous=json.loads(previous_path.read_text())
                                    latest=json.loads((current/f'actor/resident-rank{rank}.json').read_text())
                                    assert resumed['resident'] and resumed['pid']==previous['pid']==latest['pid']
                                    assert previous['optimizer_id']==latest['optimizer_id']
                        previous_checkpoint = checkpoint
                        checkpoint=current/f'actor/trainer/checkpoint-{actor_end}'
                        pub_mode = plan["actor"]["publication"].get("mode", "audit")
                        with phase(current,'publication_manifest'):
                            manifest_sha=build_manifest(checkpoint, mode=pub_mode)
                        try:
                            with phase(current,'resume_publish'):
                                save(current/'resume.json',client.call('/resume_memory_occupation',{},timeout=180))
                                drain_rollout(client,current,'before-publication')
                                reuse_graph = plan["rollout"].get("reuse_cuda_graph", False)
                                request=dict(model_path=str(checkpoint),load_format='safetensors',
                                             flush_cache=True,recapture_cuda_graph=not reuse_graph)
                                save(current/'publication-request.json',dict(**request,expected_version_id=actor_end,expected_manifest_sha256=manifest_sha))
                                result=client.call('/update_weights_from_disk',request,timeout=1800)
                                save(current/'publication.json', result)
                                if not result.get("success"):
                                    raise RuntimeError(f"Rollout publication failed: {result}")
                                receipts = wait_publication_receipts(
                                    out / "service", actor_end, rollout_tp, checkpoint, manifest_sha,
                                )
                                if reuse_graph and not all(r.get("graph_reused") is True and
                                                           r.get("graph_recaptured") is False for r in receipts):
                                    raise RuntimeError("Missing CUDA graph reuse proof from rollout ranks")
                                layers = json.loads((checkpoint/'kt_full_experts.index.json').read_text())["layers"]
                                if plan["rollout"]["expert_placement"]["policy"] == "frequency":
                                    verify_frequency_publication(out / "service", actor_end, layers, plan)
                                elif gpu_experts:
                                    cpu_count = plan["rollout"]["expert_placement"]["cpu"]["count"]
                                    for rank, proof in enumerate(receipts):
                                        if (proof.get("native_gpu_moe", False) != plan["rollout"].get("native_gpu_moe", False)
                                                or proof["gpu_expert_layers"] != len(layers)
                                                or proof["gpu_experts_per_layer"] != gpu_experts
                                                or proof["gpu_projections_verified"] != 3 * len(layers)
                                                or proof["cpu_expert_layers"] != (len(layers) if cpu_count and rank == 0 else 0)):
                                            raise RuntimeError(f"Incomplete expert publication on rank {rank}")
                                    if cpu_count:
                                        for layer in layers:
                                            check = json.loads((out/f'service/cpu-verified-v{actor_end}-layer{layer}.json').read_text())
                                            if (not check["selected_experts"]
                                                    or min(check["selected_experts"]) != gpu_experts
                                                    or max(check["selected_experts"]) != gpu_experts + cpu_count - 1
                                                    or not check["packed_native_forward_relative_l2"] <= .06):
                                                raise RuntimeError(f"CPU expert verification failed on layer {layer}")
                                elif pub_mode == "audit":
                                    for layer in layers:
                                        verified=json.loads((out/f'service/cpu-verified-v{actor_end}-layer{layer}.json').read_text())
                                        assert verified['packed_native_forward_relative_l2']<=.06
                                else:
                                    r0_pub = receipts[0]
                                    assert r0_pub['cpu_expert_layers'] == len(layers)
                                    assert r0_pub['expert_gpu_staging_bytes'] == 0
                                if not disable_cp:
                                    control_probe(client,out/'service',probe_prompt,f'v{actor_end}',plan['inputs']['seed'])
                                    import torch
                                    previous=torch.load(out/f'service/v{actor_start}-control-logits.pt',weights_only=True)
                                    latest=torch.load(out/f'service/v{actor_end}-control-logits.pt',weights_only=True)
                                    difference=(latest-previous).abs()
                                    assert torch.isfinite(latest).all() and difference.max().item()>0
                                    save(current/'same-input-publication-logits.json',dict(before=f'v{actor_start}',after=f'v{actor_end}',
                                        max_absolute_change=difference.max().item(),mean_absolute_change=difference.mean().item(),
                                        changed_elements=int((difference!=0).sum())))
                        except BaseException as exc:
                            save(current/'publication-failed.json',dict(time_unix_ns=time.time_ns(),policy_step=step,
                                checkpoint=str(checkpoint),error=str(exc),action='stop owned rollout; forbid next generation',
                                rank_failures=[json.loads(p.read_text()) for p in (out/'service').glob('publication-failed-rank*.json')]))
                            if resident_actor and actor_proc is not None and actor_proc.poll() is None:
                                save(out/'actor-stop.json', dict(step=step, reason='publication_failed', error=str(exc)))
                            raise
                        if resident_actor:
                            with phase(current, 'release_actor_compute'):
                                release_actor_compute(
                                    actor_proc, out, current,
                                    batch_index=batch_index, step=step, actor_end=actor_end,
                                    checkpoint=checkpoint, manifest_sha=manifest_sha,
                                    plan=plan, model_only=model_only, final_round=(step == steps),
                                )
                        step_wall_end_ns = time.time_ns()
                        if resident_actor and step == steps:
                            wait_timeout = 900 if plan.get("export_final_hf") else 120
                            if actor_proc.wait(timeout=wait_timeout) != 0:
                                raise RuntimeError(
                                    f'Resident Actor exited {actor_proc.returncode} after final post-publication handshake'
                                )
                        with (out / "step-timings.jsonl").open("a", encoding="utf-8") as slog:
                            slog.write(json.dumps(dict(
                                step=step, policy_before=policy, policy_after=f"v{actor_end}",
                                step_wall_start_ns=step_wall_start_ns, step_wall_end_ns=step_wall_end_ns,
                                step_wall_s=(step_wall_end_ns - step_wall_start_ns) / 1e9,
                            )) + "\n")
                        save(current/'accepted.json',dict(updates=updates_per_round,output_tokens=tokens,generated_policy=policy,published_policy=f'v{actor_end}'))
                        from .metrics import batch_metrics
                        with (out/"metrics.jsonl").open("a") as log:
                            log.write(json.dumps(batch_metrics(out, current), allow_nan=False)+"\n")
                        updates = step
                        if not model_only:
                            save(checkpoint/"ktrl-resume.json", dict(contract=contract(plan),
                                 completed_rounds=updates, optimizer_steps=actor_end,
                                 batches_consumed=batch_index+1, source_run=str(out)))
                            retire_old_full_checkpoints(out, plan["keep_full_checkpoints"])
                        save(out/'data-cursor.json', dict(batches_consumed=batch_index+1, updates=updates, optimizer_steps=updates*updates_per_round))
                        if resident_actor and previous_checkpoint is not None and previous_checkpoint.is_relative_to(out) and not (previous_checkpoint/"ktrl-resume.json").exists() and not (previous_checkpoint/"ktrl-resume-retired.json").exists():
                            retire_model_export(out, previous_checkpoint, step-1, actor_start)
                    if not updates:
                        raise RuntimeError("No batch had nonzero GRPO advantages")
                    if actor_proc is not None and updates < steps:
                        save(out/'actor-stop.json', dict(step=updates))
                        if actor_proc.wait(timeout=120) != 0:
                            raise RuntimeError(f"Resident Actor exited {actor_proc.returncode}")
                    probe_tokens = min(runtime["final_probe_tokens"], inputs["max_response_tokens"])
                    probe=dict(input_ids=probe_prompt,sampling_params=dict(
                        temperature=0,max_new_tokens=probe_tokens,sampling_seed=inputs['seed']))
                    save(out/f'final-v{updates*updates_per_round}-generation.json',client.generate(probe))
                    assert all(json.loads((out/f'service/replays-rank{r}.json').read_text()).get(f'v{updates*updates_per_round}',0)>0 for r in range(rollout_tp))
                guard_gpu(devices=devices)
                save(out/'accepted.json',dict(real_online_updates=updates, dataset_batches=steps, skipped_batches=steps-updates,
                    optimizer_steps=list(range(1,updates*updates_per_round+1)), optimizer_state_verified_before_updates=[i*updates_per_round+1 for i in range(1,updates)],
                    final_generation_policy=f'v{updates*updates_per_round}',
                    final_checkpoint_kind=actor_proof['checkpoint_kind'],
                    resident_actor=resident_actor,
                    numerical_parity='deferred; no claim of actor-rollout numerical agreement'))
                status='complete'
        finally:
            save(out/'completion.json',dict(status=status,time_unix_ns=time.time_ns()))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=None)
    p.add_argument('--resident-actor',action='store_true')
    p.add_argument('--final-model-only',action='store_true')
    a=p.parse_args()
    steps = a.steps if a.steps is not None else load_plan(a.config)['max_updates']
    run(a.config,a.out,steps=steps,final_model_only=a.final_model_only,resident_actor=a.resident_actor)
