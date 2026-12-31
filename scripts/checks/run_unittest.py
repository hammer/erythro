"""Run discovered unittest cases across a pool of persistent worker processes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import multiprocessing
import os
from pathlib import Path
import sys
import time
import unittest


def _flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _flatten(item)
        else:
            yield item


def _run_batch(start_dir, test_ids):
    if start_dir not in sys.path:
        sys.path.insert(0, start_dir)
    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromNames(test_ids)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    issues = [
        (case.id(), trace) for case, trace in (*result.failures, *result.errors)
    ]
    return dict(
        ran=result.testsRun,
        skipped=len(result.skipped),
        issues=issues,
        output=stream.getvalue(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start_dir", type=Path)
    parser.add_argument("-p", "--pattern", default="test*.py")
    parser.add_argument(
        "-j", "--workers", type=int, default=min(4, os.cpu_count() or 1)
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    start_dir = str(args.start_dir.resolve())
    start = time.perf_counter()
    discovered = unittest.defaultTestLoader.discover(
        start_dir, pattern=args.pattern
    )
    test_ids = [case.id() for case in _flatten(discovered)]
    if not test_ids:
        raise SystemExit(f"no tests discovered under {start_dir}")
    workers = min(args.workers, len(test_ids))
    # Deal tests round-robin so slow modules with many tests spread across workers.
    buckets = [test_ids[i::workers] for i in range(workers)]
    # Always spawn clean interpreters: discovery may have imported JAX/XLA threads.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(_run_batch, start_dir, batch) for batch in buckets]
        reports = [future.result() for future in futures]
    ran = sum(r["ran"] for r in reports)
    skipped = sum(r["skipped"] for r in reports)
    issues = [item for r in reports for item in r["issues"]]
    for case_id, trace in issues:
        print(f"FAIL: {case_id}\n{trace}", file=sys.stderr)
    elapsed = time.perf_counter() - start
    status = "OK" if not issues else f"FAILED ({len(issues)})"
    extra = f" (skipped={skipped})" if skipped else ""
    print(f"Ran {ran} tests across {workers} workers in {elapsed:.2f}s - {status}{extra}")
    raise SystemExit(int(bool(issues)))


if __name__ == "__main__":
    main()
