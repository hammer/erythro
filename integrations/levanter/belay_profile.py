"""Summarize two post-timing XPlane steps from a paired GPU run."""

import argparse
from collections import Counter
from pathlib import Path

import jax
from marin.profiling.trace_summary import BreakdownMode, TraceEventTrack
from marin.profiling.xplane import find_xplane_file, parse_xplane_timeline

PROFILE_STEPS = 2
STEP_MS_DIVISOR = PROFILE_STEPS * 1000


def profile_pair(root, native, arrays, batch, blood, args, slots):
    """Capture two extra synchronized steps per backend after timing and saving."""
    profile = jax.profiler.ProfileOptions()
    profile.host_tracer_level = 1
    profile.python_tracer_level = 0
    profile.enable_hlo_proto = True
    root.mkdir(parents=True, exist_ok=False)
    with jax.profiler.trace(root / "jax", profiler_options=profile):
        for i in range(PROFILE_STEPS):
            with jax.profiler.StepTraceAnnotation("train", step_num=i):
                arrays, metrics, _ = native(arrays, batch)
                jax.block_until_ready((arrays, metrics))
    with jax.profiler.trace(root / "erythro", profiler_options=profile):
        for i in range(PROFILE_STEPS):
            with jax.profiler.StepTraceAnnotation("train", step_num=i):
                results = blood.execute(args)
                for slot, src in slots:
                    args[slot] = results[src]
                jax.block_until_ready(results)


def describe(root: Path) -> None:
    """Show GPU 0 stream coverage and summed time per kernel for the paired trace."""
    timeline = parse_xplane_timeline(
        find_xplane_file(root), breakdown_mode=BreakdownMode.EXCLUSIVE_GLOBAL
    )
    print(root, timeline.num_events_total, timeline.quality_warnings)
    times = Counter()
    threads = Counter()
    intervals = []
    for track in timeline.tracks:
        if not isinstance(track, TraceEventTrack):
            continue
        if track.process_name != "/device:GPU:0" or not track.thread_name:
            continue
        for event in track.events:
            threads[track.thread_name] += event.dur
            if not track.thread_name.lower().startswith("stream"):
                continue
            times[event.name] += event.dur
            intervals.append((event.ts, event.ts + event.dur))
    print("Tracks", threads.most_common(9))
    if not intervals:
        raise ValueError(f"No GPU streams captured in {root}")
    intervals.sort()
    start = end = intervals[0][0]
    busy = 0
    for left, right in intervals:
        busy += max(0, right - max(end, left))
        end = max(end, right)
    print(
        "GPU 0 per step in ms. Span",
        (end - start) / STEP_MS_DIVISOR,
        "union",
        busy / STEP_MS_DIVISOR,
        "sum",
        sum(times.values()) / STEP_MS_DIVISOR,
    )
    for name, time in times.most_common(20):
        print(f"{time / STEP_MS_DIVISOR:7.3f}", name[:160])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        type=Path,
        help="directory given to integrations/levanter/belay.py --profile",
    )
    root = parser.parse_args().root
    for backend in ("jax", "erythro"):
        describe(root / backend)
