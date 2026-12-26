"""Child processes of the online controller: environment, GPU ownership, one-shot and resident workers."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from ktrl.configs.recipe import REPO, plan_runtime
from ktrl.trainer.online import save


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


def env_subset(env):
    return {k:v for k,v in env.items() if k in ('PYTHONPATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES','KT_SFT_PROFILE')
            or k.startswith('KTRL_')}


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
    from ktrl.trainer.precision_gate import source_digest
    save(folder/'launch.json',dict(argv=argv,environment=env_subset(env),source_sha256=source_digest()))
    with (folder/'run.log').open('x') as log:
        result=subprocess.run(argv,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
    save(folder/'exit.json',dict(exit_code=result.returncode))
    if result.returncode:
        raise RuntimeError(f'{stage} exited {result.returncode}; see {folder}/run.log')


@contextmanager
def resident_worker(out, args, allowed, *, runtime=None, omp_threads=None):
    runtime = runtime or plan_runtime({}, Path.cwd())
    guard_gpu(allowed, devices=runtime["cuda_visible_devices"])
    out.mkdir()
    env = environment(out, True, runtime, omp_threads=omp_threads)
    argv = [runtime["python"], '-B', *args]
    from ktrl.trainer.precision_gate import source_digest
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
