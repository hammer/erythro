"""Account for overlapping CUDA activity by device and pipeline stage in a node-level Nsight Systems SQLite export."""

import argparse
from collections import Counter
from contextlib import closing
import heapq
import json
from pathlib import Path
import sqlite3


KERNEL, NCCL, PEER, HTOD, DTOH, LOCAL = (1 << i for i in range(6))
WORK = KERNEL | LOCAL
COMMUNICATION = NCCL | PEER | HTOD | DTOH
NAMES = {
    KERNEL: "non_nccl_kernel",
    NCCL: "nccl",
    PEER: "peer",
    HTOD: "to_device",
    DTOH: "to_host",
    LOCAL: "local_memory",
}
# CUPTI_ActivityMemcpyKind. Include array and unified-memory variants.
COPIES = {
    1: HTOD,
    2: DTOH,
    3: HTOD,
    4: DTOH,
    5: LOCAL,
    6: LOCAL,
    7: LOCAL,
    8: LOCAL,
    10: PEER,
    11: HTOD,
    12: DTOH,
    13: LOCAL,
}


class Timeline:
    """Sweep overlapping intervals within a rank or group of ranks."""

    def __init__(self):
        self.last = 0
        self.mask = 0
        self.active = Counter()
        self.elapsed = Counter()
        self.bytes = Counter()
        self.count = Counter()

    def change(self, time, kind, delta, size):
        if self.mask:
            self.elapsed[self.mask] += time - self.last
        self.last = time
        self.active[kind] += delta
        if delta > 0:
            self.count[kind] += 1
            self.bytes[kind] += size
            self.mask |= kind
        elif not self.active[kind]:
            self.mask &= ~kind

    def report(self, span):
        work = comm = overlap = 0
        inclusive = Counter()
        for mask, duration in self.elapsed.items():
            if mask & WORK and mask & COMMUNICATION:
                overlap += duration
            elif mask & WORK:
                work += duration
            else:
                comm += duration
            for kind, name in NAMES.items():
                if kind & mask:
                    inclusive[name] += duration
        return {
            "work_only_ns": work,
            "communication_only_ns": comm,
            "overlap_ns": overlap,
            "unobserved_ns": span - work - comm - overlap,
            "inclusive_ns": dict(inclusive),
            "counts": {NAMES[k]: v for k, v in self.count.items()},
            "bytes": {NAMES[k]: v for k, v in self.bytes.items() if v},
        }


def activities(db, ranks):
    """Yield start-ordered events. Reject opaque CUDA graphs even if copies cover all ranks."""
    tables = {
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if not {"StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"} <= tables:
        raise ValueError(
            "no named CUDA kernels, capture with --trace=cuda --cuda-graph-trace=node"
        )
    devices = {
        row[0]
        for row in db.execute(
            "SELECT DISTINCT deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL"
        )
    }
    if devices != set(range(ranks)):
        raise ValueError(
            f"expected per-kernel devices 0..{ranks - 1}, found {sorted(devices)}. "
            "Check visible devices and use --cuda-graph-trace=node"
        )
    if (
        "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables
        and db.execute(
            "SELECT 1 FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE LIMIT 1"
        ).fetchone()
    ):
        raise ValueError(
            "opaque CUDA graph activity, recapture with --cuda-graph-trace=node"
        )
    kernels = {
        key: NCCL if "nccl" in name.lower() else KERNEL
        for key, name in db.execute(
            "SELECT id,value FROM StringIds WHERE id IN "
            "(SELECT DISTINCT demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL)"
        )
    }
    pieces = [
        "SELECT start,end,deviceId,demangledName,NULL,0 FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ]
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        pieces.append(
            "SELECT start,end,deviceId,NULL,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"
        )
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        pieces.append(
            "SELECT start,end,deviceId,NULL,8,bytes FROM CUPTI_ACTIVITY_KIND_MEMSET"
        )
    for start, end, device, label, copy, size in db.execute(
        " UNION ALL ".join(pieces) + " ORDER BY 1"
    ):
        if device not in devices or end < start or size < 0:
            raise ValueError(f"invalid activity {device=} {start=} {end=} {size=}")
        kind = kernels.get(label) if copy is None else COPIES.get(copy)
        if kind is None:
            raise ValueError(
                f"unresolved kernel or unsupported transfer {label=} {copy=}"
            )
        yield start, end, device, kind, size


def analyze(db, stages, owners):
    """Count an interval once per device, per stage, and across the whole trace."""
    if stages < 1 or owners not in (1, 2):
        raise ValueError("expected positive stage count and one or two owners")
    ranks = [Timeline() for _ in range(stages * owners)]
    groups = [Timeline() for _ in range(stages)]
    total = Timeline()
    ends = []
    first = None

    def change(t, device, kind, delta=-1, size=0):
        ranks[device].change(t, kind, delta, size)
        groups[device // owners].change(t, kind, delta, size)
        total.change(t, kind, delta, size)

    for start, end, device, kind, size in activities(db, len(ranks)):
        if first is None:
            first = start
        while ends and ends[0][0] <= start:
            change(*heapq.heappop(ends))
        change(start, device, kind, 1, size)
        heapq.heappush(ends, (end, device, kind))
    while ends:
        change(*heapq.heappop(ends))
    if first is None or total.last == first:
        raise ValueError("no timed activity")
    span = total.last - first
    return {
        "span_ns": span,
        "all": total.report(span),
        "stages": [t.report(span) for t in groups],
        "devices": [t.report(span) for t in ranks],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--stages", type=int, required=True)
    parser.add_argument("--owners", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    location = args.trace.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(location, uri=True)) as conn:
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute("PRAGMA cache_size=-65536")
        try:
            result = analyze(conn, args.stages, args.owners)
        except (sqlite3.Error, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2))
