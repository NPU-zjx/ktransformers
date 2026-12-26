"""Read-only file-range SHA256 thread probe, independent of training and CUDA."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import platform
import statistics
import time

from ktrl.weights.publication_hash import MAX_HASH_WORKERS, projection_digests, validate_workers


def available_cpus():
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def candidate_workers(max_workers):
    validate_workers(max_workers)
    cap = min(max_workers, available_cpus())
    values, count = [], 1
    while count <= cap:
        values.append(count)
        count *= 2
    if values[-1] != cap:
        values.append(cap)
    return values


def recommend(rows, tolerance=.05):
    best = min(row['median_seconds'] for row in rows)
    return min(row['workers'] for row in rows if row['median_seconds'] <= best * (1 + tolerance))


def probe(files, *, sample_bytes, block_bytes, candidates, repeats=2,
          budget_seconds=30, tolerance=.05):
    """Warm sampled ranges, then balanced rounds; never substitute publication hashes.

    Time budget is soft: an in-flight hash is joined, never killed. Only equally
    repeated candidates qualify, so a partial sweep cannot silently win.
    """
    if sample_bytes <= 0 or block_bytes <= 0 or repeats < 1 or budget_seconds <= 0:
        raise ValueError('Sample, block, repeats and time budget must be positive')
    if not 0 <= tolerance <= .25:
        raise ValueError('Tolerance must be in [0, .25]')
    candidates = sorted(set(validate_workers(n) for n in candidates))
    if not candidates or candidates[0] != 1:
        raise ValueError('Candidates must include the serial reference (1)')
    files = [Path(p).resolve() for p in files]
    if len(files) != len(set(files)):
        raise ValueError('Duplicate input file')
    signatures, handles, mappings, ranges = {}, [], [], []
    start = time.monotonic()
    try:
        lengths = []
        for path in files:
            handle = path.open('rb')
            handles.append(handle)
            st = os.fstat(handle.fileno())
            if not st.st_size:
                continue
            signatures[str(path)] = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
            lengths.append((path, handle, st.st_size))
        if not lengths:
            raise ValueError('No nonempty weight files')
        remaining = sample_bytes
        for index, (path, handle, size) in enumerate(lengths):
            share = min(size, max(1, remaining // (len(lengths)-index)))
            mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            mappings.append(mapping)
            count = max(1, (share+block_bytes-1)//block_bytes)
            consumed = 0
            for j in range(count):
                length = min(block_bytes, share-consumed)
                offset = ((size-share)*j//max(1, count-1)) + consumed
                ranges.append((len(ranges), (mapping, offset, length)))
                consumed += length
            remaining -= share
            if remaining <= 0:
                break

        def digest(region):
            mapping, offset, length = region
            view = memoryview(mapping)[offset:offset+length]
            try:
                return hashlib.sha256(view).hexdigest()
            finally:
                view.release()

        reference = projection_digests(ranges, digest, 1)  # Warm disk pages outside timing.
        warm_seconds = time.monotonic()-start
        timings = {n: [] for n in candidates}
        completed_rounds = 0
        for repeat in range(repeats):
            order = candidates if repeat % 2 == 0 else list(reversed(candidates))
            batch = {}
            for workers in order:
                if time.monotonic()-start >= budget_seconds:
                    break
                began = time.monotonic()
                actual = projection_digests(ranges, digest, workers)
                batch[workers] = time.monotonic()-began
                if actual != reference:
                    raise RuntimeError('Sample SHA256 differs across thread counts')
            if len(batch) != len(candidates):
                break
            for workers, seconds in batch.items():
                timings[workers].append(seconds)
            completed_rounds += 1
        for path, handle in zip(files, handles):
            if str(path) not in signatures:
                continue
            st, current = os.fstat(handle.fileno()), path.stat()
            for value in (st, current):
                if (value.st_size, value.st_mtime_ns, value.st_ino, value.st_dev) != signatures[str(path)]:
                    raise RuntimeError('Weight file changed during benchmark: '+str(path))
        rows = [dict(workers=n, seconds=timings[n], median_seconds=statistics.median(timings[n]))
                for n in candidates] if completed_rounds else []
        sufficient = completed_rounds == repeats and len(ranges) >= max(candidates)
        choice = recommend(rows, tolerance) if sufficient else None
        return dict(status='complete' if sufficient else 'inconclusive',
                    recommended_workers=choice, trials=rows, completed_rounds=completed_rounds,
                    requested_rounds=repeats, candidate_workers=candidates,
                    sampled_bytes=sum(v[2] for _, v in ranges), sampled_ranges=len(ranges),
                    warmup_seconds=warm_seconds, elapsed_seconds=time.monotonic()-start,
                    soft_budget_seconds=budget_seconds, near_best_tolerance=tolerance,
                    all_sample_digests_match=True, file_signatures=signatures,
                    machine=dict(hostname=platform.node(), platform=platform.platform(),
                                 cpu_count=os.cpu_count(), available_cpus=available_cpus()),
                    suggested_yaml={'actor_rollout_ref': {'actor': {'publication': {
                        'producer_hash_workers': choice}}}} if choice else None,
                    scope='Read-only sampled file-range hash throughput, warmed pages; excludes '
                          'model loading, NUMA tensor placement, receiver and end-to-end publication. '
                          'Validate recommendation with a full fixed-source publication. '
                          'No training config is modified and no production checksum is reused.')
    finally:
        for mapping in mappings:
            mapping.close()
        for handle in handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-workers', type=int, default=16)
    parser.add_argument('--workers', type=int, nargs='+', help='Explicit candidates, must include 1')
    parser.add_argument('--sample-mib', type=int, default=512)
    parser.add_argument('--block-mib', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--budget-seconds', type=float, default=30)
    parser.add_argument('--near-best-pct', type=float, default=5)
    args = parser.parse_args()
    validate_workers(args.max_workers)
    if args.out.exists():
        parser.error('--out already exists; use a new report filename')
    files = sorted(args.model_dir.glob('*.safetensors'))
    if not files:
        parser.error('No *.safetensors files found directly under --model-dir')
    workers = args.workers or candidate_workers(args.max_workers)
    result = probe(files, sample_bytes=args.sample_mib*2**20, block_bytes=args.block_mib*2**20,
                   candidates=workers, repeats=args.repeats, budget_seconds=args.budget_seconds,
                   tolerance=args.near_best_pct/100)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(dict(status=result['status'], recommended_workers=result['recommended_workers'],
                          report=str(args.out)), ensure_ascii=False))


if __name__ == '__main__':
    main()
