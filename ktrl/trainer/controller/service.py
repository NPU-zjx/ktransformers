"""The KT-SGLang service of an online run: start, watch, drain, probe and stop it."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.error
import uuid

from ktrl.configs.recipe import REPO
from ktrl.trainer.controller.processes import env_subset, environment, guard_gpu
from ktrl.trainer.online import save
from ktrl.weights.publication_trace import profiled
from ktrl.workers.rollout.sglang.smoke import SGLangClient, wait_ready


@contextmanager
def service(config,folder,plan):
    runtime = plan["runtime"]
    guard_gpu(devices=runtime["cuda_visible_devices"])
    folder.mkdir()
    rollout=plan["rollout"]
    args=rollout['server_args']
    from ktrl.trainer.service_ports import reserve_service_port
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
def control_probe(client,folder,prompt,version):
    """Answer one fixed prompt and keep the log probs, so that two policies can be compared. save() refuses NaN."""
    result=client.generate(dict(input_ids=prompt,return_logprob=True,top_logprobs_num=20,
        sampling_params=dict(temperature=0,max_new_tokens=2,ignore_eos=True)))
    save(folder/f'{version}-control-response.json',result)
    drain_rollout(client,folder,version+'-control')


def control_logprobs(folder,version):
    """Token ID to log prob, for the 20 likeliest first tokens of a control probe."""
    result=json.loads((folder/f'{version}-control-response.json').read_text())
    return {token:value for value,token,*_ in result['meta_info']['output_top_logprobs'][0]}
