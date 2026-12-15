"""Exception-safe local PyTorch CPU intra-op thread context manager."""
from contextlib import contextmanager
import time
import torch


@contextmanager
def cpu_intraop_threads(threads):
    """Temporarily set ``torch.set_num_threads`` and restore the previous value on exit.

    Never touches ``torch.set_num_interop_threads``. Passing ``None`` leaves the
    ambient thread count unchanged while still returning timing/thread metadata.
    """
    if threads is not None and (type(threads) is not int or not 1 <= threads <= 256):
        raise ValueError(f'clip/optimizer threads must be None or int in 1..256, got {threads!r}')
    t0 = time.perf_counter_ns()
    previous = torch.get_num_threads()
    changed = threads is not None and threads != previous
    if changed:
        torch.set_num_threads(threads)
    t1 = time.perf_counter_ns()
    info = {
        'previous_threads': previous,
        'active_threads': torch.get_num_threads(),
        'requested_threads': threads,
        'set_ns': t1 - t0,
        'restore_ns': 0,
    }
    try:
        yield info
    finally:
        r0 = time.perf_counter_ns()
        if changed:
            torch.set_num_threads(previous)
        info['restore_ns'] = time.perf_counter_ns() - r0
