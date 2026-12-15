"""Opt-in KTRL publication spans; never synchronizes compute or changes content."""
import contextlib
import contextvars
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

_parent = contextvars.ContextVar('ktrl_publication_parent', default=None)
_lock = threading.Lock()
_errors = 0


def trace_errors():
    return _errors


@contextlib.contextmanager
def publication_span(name, **fields):
    """Write one complete event per span to a per-PID file when enabled.

    Trace failures are printed and counted, never mask an original exception.
    The experiment gate must reject runs with any such failure.
    """
    root = os.environ.get('KTRL_PUBLICATION_TRACE_DIR')
    if not root:
        yield
        return
    event_id = uuid.uuid4().hex
    parent_id = _parent.get()
    token = _parent.set(event_id)
    start = time.monotonic_ns()
    wall_start = time.time_ns()
    status, error = 'complete', None
    try:
        yield
    except BaseException as exc:
        status, error = 'failed', repr(exc)
        raise
    finally:
        end = time.monotonic_ns()
        _parent.reset(token)
        rank_value = fields.get('rank', os.environ.get('RANK'))
        if rank_value is None:
            distributed = sys.modules.get('torch.distributed')
            try:
                if distributed is not None and distributed.is_initialized():
                    rank_value = distributed.get_rank()
            except Exception:
                pass
        record = dict(fields, name=name, event_id=event_id, parent_id=parent_id,
                      pid=os.getpid(), thread_id=threading.get_ident(),
                      rank=rank_value, run_id=os.environ.get('KTRL_PUBLICATION_RUN_ID'), start_ns=start, end_ns=end,
                      start_unix_ns=wall_start, duration_ns=end-start,
                      status=status, error=error)
        try:
            path = Path(root)
            with _lock:
                path.mkdir(parents=True, exist_ok=True)
                with (path / ('publication-%d.jsonl' % os.getpid())).open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, sort_keys=True) + '\n')
        except Exception as exc:
            global _errors
            _errors += 1
            print('KTRL_PUBLICATION_TRACE_ERROR: ' + repr(exc), file=sys.stderr, flush=True)


def profiled(name):
    """Profile a KTRL-owned function without importing or patching dependencies."""
    import functools

    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            with publication_span(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate
