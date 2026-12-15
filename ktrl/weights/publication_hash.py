"""Configurable, bounded whole-projection hashing; no runtime autotuning."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextvars
import os

HASH_WORKERS_ENV = 'KTRL_PUBLICATION_HASH_WORKERS'
MAX_HASH_WORKERS = 256  # Resource guard, independent of the measured optimum.


def validate_workers(value):
    if type(value) is not int or not 1 <= value <= MAX_HASH_WORKERS:
        raise ValueError(f'producer_hash_workers must be an integer in [1, {MAX_HASH_WORKERS}]')
    return value


def resolve_hash_workers(configured=1, *, environ=None):
    """Explicit environment override > YAML value > conservative default 1."""
    validate_workers(configured)
    env = os.environ if environ is None else environ
    if HASH_WORKERS_ENV not in env:
        return configured, 'yaml' if configured != 1 else 'yaml_or_default'
    raw = env[HASH_WORKERS_ENV]
    if not isinstance(raw, str) or not raw.strip().isascii() or not raw.strip().isdigit():
        raise ValueError(f'{HASH_WORKERS_ENV} must be a positive integer')
    return validate_workers(int(raw)), 'environment'


def projection_digests(items, digest, workers=1, *, with_key=False):
    """Hash unchanged storage; bound outstanding readers and join on failure."""
    validate_workers(workers)
    iterator = iter(items)
    result = {}
    if workers == 1:
        for key, value in iterator:
            if key in result:
                raise ValueError('Duplicate projection key')
            result[key] = digest(key, value) if with_key else digest(value)
        return result
    pending, seen = deque(), set()
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='ktrl-publication-hash')

    def submit_one():
        try:
            key, value = next(iterator)
        except StopIteration:
            return False
        if key in seen:
            raise ValueError('Duplicate projection key')
        seen.add(key)
        args = (key, value) if with_key else (value,)
        pending.append((key, executor.submit(contextvars.copy_context().run, digest, *args)))
        return True

    try:
        for _ in range(workers):
            if not submit_one():
                break
        while pending:
            key, future = pending.popleft()
            result[key] = future.result()
            submit_one()
    finally:
        for _, future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
    return result
