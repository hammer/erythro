"""Timed child process for the frozen PithTrain CPU/CUDA microbatch loss."""

import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter_ns as now

import numpy as np
import torch


def measure(request, module, device, mode, counting):
    """Exclude file I/O and host transfers from each completed call."""
    t, e, k = (request[name] for name in ("tokens", "experts", "k"))
    spec = importlib.util.spec_from_file_location("pinned_load_balance", module)
    source = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = source
    spec.loader.exec_module(source)
    loss_fn = source.MicroBatchLoadBalanceLoss(1.0)
    data = Path(request["input"]).read_bytes()
    values = np.frombuffer(data, dtype="<f4", count=t * e).reshape(t, e).copy()
    ids = np.frombuffer(data, dtype="<i4", offset=4 * t * e).reshape(t, k).copy()

    def objective(x, routes):
        return loss_fn(x.softmax(-1) if request["logits"] else x, routes, e, k)

    def wait():
        if device == "cuda":
            torch.cuda.synchronize()

    if device == "cuda":
        torch.cuda.init()
    if mode != "eager" and counting == "bincount":
        # Pinned PithTrain uses bincount, which has a data-dependent output size.
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
    start = now()
    joint = mode in ("joint", "replay")
    if joint:
        fn = torch.compile(torch.func.grad_and_value(objective), fullgraph=True)
    elif mode == "compile":
        fn = torch.compile(objective, fullgraph=True)
    else:
        fn = objective
    upload = now()
    x = torch.tensor(values, device=device, requires_grad=not joint)
    # torch.topk returns int64 indices in the pinned DeepSeek model.
    routes = torch.tensor(ids, device=device, dtype=torch.int64)
    wait()

    graph = None
    first = now()
    if mode == "replay":
        # Dedicated stream and fixed addresses for the entire timed loop.
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(x, routes)
        wait()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dx_buffer, value_buffer = fn(x, routes)

    def step():
        if graph is not None:
            graph.replay()
            gradient, loss = dx_buffer, value_buffer
        elif joint:
            gradient, loss = fn(x, routes)
        else:
            loss = fn(x, routes)
            gradient = torch.autograd.grad(loss, x)[0]
        wait()
        return loss, gradient

    loss, gradient = step()
    download = now()
    value = loss.detach().cpu().numpy().copy()
    dx = gradient.detach().cpu().numpy().copy()
    download_ns = now() - download
    del loss, gradient
    for _ in range(request["warmup"]):
        step()
    samples = []
    for _ in range(request["samples"]):
        begin = now()
        for _ in range(request["calls"]):
            step()
        samples.append(now() - begin)
    Path(request["output"]).write_bytes(value.tobytes() + dx.tobytes())
    return dict(
        torch=torch.__version__,
        wrapper_ns=upload - start,
        upload_ns=first - upload,
        first_ns=download - first,
        download_ns=download_ns,
        samples_ns=samples,
    )


if __name__ == "__main__":
    config, module, device, mode, counting = sys.argv[1:]
    print(
        json.dumps(
            measure(
                json.loads(Path(config).read_text()), module, device, mode, counting
            )
        )
    )
