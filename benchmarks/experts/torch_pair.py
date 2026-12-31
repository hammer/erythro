"""Eager two-rank grouped-mm comparison. Launch with torchrun --nproc-per-node=2."""

import argparse
import json
import os
import statistics
from time import perf_counter_ns

import numpy as np
import torch
import torch.distributed as dist

from compare import batch, check, reference
from torch_control import project


def dispatch(x):
    out = x.new_empty((2 * len(x), *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


def combine(x):
    out = x.new_empty((len(x) // 2, *x.shape[1:]))
    dist.reduce_scatter_tensor(out, x.contiguous())
    return out


class Dispatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return dispatch(x)

    @staticmethod
    def backward(ctx, dy):
        return combine(dy)


class Combine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return combine(x)

    @staticmethod
    def backward(ctx, dy):
        return dispatch(dy)


def step(feed, rank, dtype, exchange):
    """Gather tokens once, evaluate owned experts, then return slots to their tokens."""
    x = feed["x"]
    k = feed["ids"].shape[1]
    local = feed["gate"].shape[0]
    all_rows = Dispatch.apply(x)
    ids = dispatch(feed["ids"].flatten()) - rank * local
    # Dynamic indexing incurs synchronization on CUDA. Keep it in the timed
    # region. No per-expert capacities or host offsets are supplied.
    slots = torch.nonzero((ids >= 0) & (ids < local)).flatten()
    local_ids = ids.index_select(0, slots)
    counts = ids.new_zeros(local)
    counts.scatter_add_(0, local_ids.long(), torch.ones_like(local_ids))
    ends = torch.cumsum(counts, 0, dtype=torch.int32)
    order = slots.index_select(0, torch.argsort(local_ids, stable=True))
    rows = all_rows.index_select(0, order // k).to(dtype)
    banks = tuple(feed[name].to(dtype) for name in ("gate", "up", "down"))
    values = project(rows, *banks, ends) if len(order) else rows
    partial = rows.new_zeros((len(ids), x.shape[1]))
    partial.index_copy_(0, order, values)
    scales = feed["scales"]
    if exchange == "tokens":
        factors = Dispatch.apply(scales)
        arranged = partial.reshape(*factors.shape, -1).float()
        weighted = (arranged * factors.unsqueeze(-1)).sum(1)
        y = Combine.apply(weighted).to(dtype)
    else:
        local_slots = Combine.apply(partial).reshape(*scales.shape, -1)
        y = (local_slots.float() * scales.unsqueeze(-1)).sum(1).to(dtype)
    dx, ds, *dw = torch.autograd.grad(
        y, (x, scales, *banks), feed["cot"].to(dtype), allow_unused=not len(order)
    )
    result = dict(y=y.float(), dx=dx.to(dtype).float(), ds=ds)
    for name, bank, g in zip(("dg", "du", "dd"), banks, dw, strict=True):
        result[name] = (
            g.float() if len(order) else torch.zeros_like(bank, dtype=torch.float32)
        )
    return result


def split(arrays, rank):
    return {name: np.split(value, 2)[rank] for name, value in arrays.items()}


def inputs(args, q, rank, device):
    if not args.synthetic:
        feed = batch(q, args.load)
        expected = split(reference(**feed), rank)
        local = split(feed, rank)
        counts = np.bincount(feed["ids"].ravel(), minlength=args.experts)
        return (
            {k: torch.as_tensor(v, device=device) for k, v in local.items()},
            expected,
            np.split(counts, 2)[rank],
        )

    t, e = args.tokens // 2, args.experts // 2
    d, h, k = args.width, args.hidden, args.k
    hot = dict(balanced=0, skew=k // 2, starve=k)[args.load]
    slot = torch.arange(k, dtype=torch.int32, device=device).expand(t, k)
    token = torch.arange(rank * t, (rank + 1) * t, dtype=torch.int32, device=device)[
        :, None
    ]
    ids = slot
    if hot != k:
        rest = ((token * (k - hot) + slot) % (2 * e - hot)) + hot
        ids = torch.where(slot < hot, slot, rest)
    feed = dict(
        ids=ids.contiguous(),
        x=torch.ones(t, d, device=device),
        scales=torch.full((t, k), 1 / k, device=device),
        gate=torch.full((e, h, d), 1 / d, device=device),
        up=torch.full((e, h, d), 1 / d, device=device),
        down=torch.full((e, d, h), 1 / h, device=device),
        cot=torch.ones(t, d, device=device),
    )
    return feed, None, None


def benchmark(args, device):
    rank = dist.get_rank()
    dtype = torch.float32 if args.fp32 else torch.bfloat16
    q = {key: vars(args)[key] for key in ("tokens", "width", "hidden", "experts", "k")}
    q.update(bf16=not args.fp32, expert_parallel=2)
    feed, expected, counts = inputs(args, q, rank, device)
    for name, x in feed.items():
        x.requires_grad_(name not in ("ids", "cot"))
    if args.cuda:
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(1 + args.warmup + args.samples):
        result = None
        dist.barrier()
        if args.cuda:
            torch.cuda.synchronize()
        start = perf_counter_ns()
        result = step(feed, rank, dtype, args.exchange)
        if args.cuda:
            torch.cuda.synchronize()
        times.append(perf_counter_ns() - start)
    peak = torch.cuda.max_memory_allocated() if args.cuda else 0
    metrics = torch.tensor([*times, peak], dtype=torch.int64, device=device)
    values = [torch.empty_like(metrics) for _ in range(2)]
    dist.all_gather(values, metrics)
    records = [x.tolist() for x in values]
    elapsed = [max(a, b) for a, b in zip(records[0][:-1], records[1][:-1], strict=True)]
    samples = elapsed[-args.samples :]
    errors = {}
    if expected is None:
        for name, target in (("y", 0.7310586), ("dx", 1.6587291)):
            torch.testing.assert_close(
                result[name][0, 0].item(), target, rtol=0, atol=0.05
            )
    else:
        actual = {key: x.detach().cpu().numpy() for key, x in result.items()}
        errors = check(actual, expected, counts, not args.fp32)
    checks = [None, None]
    dist.all_gather_object(checks, errors)
    if rank == 0:
        print(
            json.dumps(
                dict(
                    method="torch_grouped_mm",
                    shape=q,
                    torch_version=torch.__version__,
                    load=args.load,
                    synthetic=args.synthetic,
                    exchange=args.exchange,
                    cuda=args.cuda,
                    samples_ns=samples,
                    median_ms=statistics.median(samples) / 1e6,
                    first_ns=elapsed[0],
                    peak_bytes=[r[-1] for r in records],
                    relative_l2=checks,
                ),
                allow_nan=False,
            )
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument(
        "--synthetic", action="store_true", help="match the full-width timing fixture"
    )
    cli.add_argument("--fp32", action="store_true", help="CPU only")
    cli.add_argument("--tokens", type=int, default=2048)
    cli.add_argument(
        "--exchange",
        choices=("slots", "tokens"),
        default="slots",
        help="combine expert outputs before (tokens) or after (slots) reduce-scatter",
    )
    cli.add_argument("--width", type=int)
    cli.add_argument("--hidden", type=int)
    cli.add_argument("--experts", type=int, default=64)
    cli.add_argument("--k", type=int, default=6)
    cli.add_argument("--samples", type=int, default=10)
    cli.add_argument("--warmup", type=int, default=3)
    cli.add_argument("--load", choices=("balanced", "normal", "skew", "starve"))
    args = cli.parse_args()
    args.width = (
        args.width if args.width is not None else (2048 if args.synthetic else 64)
    )
    args.hidden = (
        args.hidden if args.hidden is not None else (1408 if args.synthetic else 48)
    )
    args.load = args.load or ("balanced" if args.synthetic else "normal")
    if args.load == ("normal" if args.synthetic else "balanced"):
        cli.error("use normal with random inputs and balanced with --synthetic")
    if (
        args.tokens % 2
        or args.experts % 2
        or min(args.tokens, args.experts, args.width, args.hidden, args.samples, args.k)
        < 1
        or args.warmup < 0
        or args.k > args.experts
    ):
        cli.error("two ranks need even token and expert counts and valid dimensions")
    if args.fp32 and args.cuda:
        cli.error("CUDA torch._grouped_mm requires BF16")
    if int(os.environ.get("WORLD_SIZE", 0)) != 2:
        cli.error("launch with torchrun --standalone --nproc-per-node=2")
    device = torch.device("cpu")
    if args.cuda:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if args.cuda else "gloo")
    try:
        benchmark(args, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
