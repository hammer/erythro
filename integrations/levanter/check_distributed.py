"""Check a donated scan, BF16 embeddings and a decoder across two processes."""

import os
import socket
import subprocess
import sys

import numpy as np
from ml_dtypes import bfloat16

from host import distributed_runtime, jit, to_host


def example():
    rng = np.random.default_rng(901)
    x = rng.integers(-4, 4, size=(5, 8, 8)).astype(np.float32)
    weight = np.arange(8, dtype=np.float32)
    enabled = np.array([True, False, True, True, False])
    x[~enabled] = np.nan
    expected = weight.copy()
    for batch in x[enabled]:
        expected += 0.25 * (batch.mean(axis=0) - expected)
    return dict(weight=weight, x=x, enabled=enabled), expected


def check_embedding(runtime):
    fn = jit(
        "mesh-embedding",
        str(len(runtime.device_ids) // 2),
        runtime=runtime,
        strict=True,
    )
    rng = np.random.default_rng(2026)
    tokens = rng.integers(0, 23, (4, 16), dtype=np.int32)
    table = rng.normal(size=(128, 32)).astype(np.float32)
    cot = rng.integers(-3, 4, size=(4, 16, 32)).astype(bfloat16)
    result = fn({"tokens": tokens, "table": table, "cot": cot})
    expected = np.zeros_like(table)
    np.add.at(expected, tokens, cot.astype(np.float32))
    for name, target in {
        "output": table.astype(bfloat16)[tokens],
        "grad": expected,
    }.items():
        for shard in result[name].addressable_shards:
            np.testing.assert_array_equal(shard.data, target[shard.index])
        np.testing.assert_array_equal(to_host(result[name]), target)


def check_decoder(runtime):
    local = jit("llama")
    global_fn = jit("mesh-llama", str(len(runtime.device_ids) // 2), runtime=runtime)
    rng = np.random.default_rng(64)
    data = {
        p.name: rng.normal(0.0, 0.25, size=p.shape).astype(np.float32)
        for p in local.inputs
    }
    data["tokens"] = rng.integers(0, 32, (2, 8), dtype=np.int32)
    data["segments"] = np.array([[0] * 3 + [1] * 5, [0] * 8], dtype=np.int32)
    data["weights"] = np.ones((2, 8), dtype=np.float32)
    expected = local(data)
    actual = global_fn(data)
    for name, target in expected.items():
        for shard in actual[name].addressable_shards:
            np.testing.assert_allclose(
                shard.data,
                np.asarray(target)[shard.index],
                atol=1e-5,
                rtol=1e-5,
                equal_nan=False,
                err_msg=name,
            )


def check(coordinator: str, rank: int, backend: str = "cpu") -> None:
    with distributed_runtime(
        coordinator, 2, rank, backend=backend, bind_address=coordinator, timeout=90
    ) as runtime:
        fn = jit("mesh-weight-scan", str(len(runtime.device_ids) // 2), runtime=runtime)
        data, expected = example()
        slices = []

        def read(index):
            slices.append(index)
            return data["x"][index]

        args = fn.place(data | {"x": read})
        # Each process owns one data partition and all model partitions.
        assert len(slices) == len(runtime.device_ids) // 2
        assert all(index[1] == slice(4 * rank, 4 * (rank + 1)) for index in slices)
        (out,) = fn.execute(args)
        assert len(out.addressable_shards) == len(runtime.device_ids) // 2
        np.testing.assert_array_equal(to_host(out), expected)
        assert args[0].is_deleted()
        check_embedding(runtime)
        check_decoder(runtime)
        print(
            f"rank {rank} read {len(slices)} local shard(s) and recovered the exact global update"
        )


def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{listener.getsockname()[1]}"
    env = os.environ | {"JAX_PLATFORMS": "cpu", "JAX_NUM_CPU_DEVICES": "2"}
    workers = []
    try:
        for rank in range(2):
            workers.append(
                subprocess.Popen(
                    [sys.executable, __file__, address, str(rank)], env=env
                )
            )
        for worker in workers:
            if worker.wait(timeout=60):
                raise subprocess.CalledProcessError(worker.returncode, worker.args)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif len(sys.argv) == 4 and sys.argv[3] == "gpu":
        check(sys.argv[1], int(sys.argv[2]), "gpu")
    else:
        check(sys.argv[1], int(sys.argv[2]))
