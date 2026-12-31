"""PyTorch eager control. Requires a CUDA build for the optimized grouped kernel."""

from time import perf_counter_ns

import torch
import torch.nn.functional as F


def project(rows, gate, up, down, ends):
    """Compute a bank on a contiguous list of rows per expert."""

    def dot(a, bank):
        return torch._grouped_mm(a, bank.transpose(1, 2), offs=ends)

    h = F.silu(dot(rows, gate)) * dot(rows, up)
    return dot(h, down)


def step(feed, dtype):
    ids = feed["ids"].flatten()
    k = feed["ids"].shape[1]
    order = torch.argsort(ids, stable=True)
    counts = ids.new_zeros(feed["gate"].shape[0])
    counts.scatter_add_(0, ids.long(), torch.ones_like(ids))
    ends = torch.cumsum(counts, 0, dtype=torch.int32)
    x = feed["x"]
    rows = x[order // k].to(dtype)
    gate, up, down = (feed[name].to(dtype) for name in ("gate", "up", "down"))

    values = project(rows, gate, up, down, ends)
    slots = torch.empty_like(values).index_copy_(0, order, values)
    scales = feed["scales"]
    y = (
        (slots.reshape(*scales.shape, -1).float() * scales.unsqueeze(-1))
        .sum(1)
        .to(dtype)
    )
    dx, ds, dg, du, dd = torch.autograd.grad(
        y, (x, scales, gate, up, down), feed["cot"].to(dtype)
    )
    return dict(
        y=y.float(),
        dx=dx.to(dtype).float(),
        ds=ds,
        dg=dg.float(),
        du=du.float(),
        dd=dd.float(),
    )


def run(args, feed):
    device = "cuda" if args.cuda else "cpu"
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    data = {
        name: torch.as_tensor(a, device=device).requires_grad_(
            name not in ("ids", "cot")
        )
        for name, a in feed.items()
    }
    if args.cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    samples = []
    result = None
    for i in range(1 + args.warmup + args.samples):
        result = None
        start = perf_counter_ns()
        result = step(data, dtype)
        if args.cuda:
            torch.cuda.synchronize()
        samples.append(perf_counter_ns() - start)
    stats = dict(
        torch_version=torch.__version__,
        first_ns=samples[0],
        samples_ns=samples[-args.samples :],
        peak_bytes=[torch.cuda.max_memory_allocated()] if args.cuda else [],
    )
    return {name: value.detach().cpu().numpy() for name, value in result.items()}, stats
