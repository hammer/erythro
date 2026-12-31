"""Execute trusted Erythro artifacts. Only buffers and client discovery use JAX."""

import io
import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jax
import ml_dtypes
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jaxlib import xla_client

BINARY = Path(__file__).resolve().with_name("erythro")
DTYPES = {
    "i1": np.bool_,
    "i32": np.int32,
    "i64": np.int64,
    "ui32": np.uint32,
    "f32": np.float32,
    "bf16": ml_dtypes.bfloat16,
}


@dataclass(frozen=True)
class Port:
    name: str
    shape: list[int]
    dtype: str
    axes: list[str]

    def check(self, value: jax.Array | np.ndarray) -> None:
        if tuple(self.shape) != value.shape or value.dtype != np.dtype(
            DTYPES[self.dtype]
        ):
            raise TypeError(
                f"{self.name} expects {self.shape} {self.dtype}, got {value.shape} {value.dtype}"
            )


@dataclass(frozen=True)
class Runtime:
    """Select local devices in mesh order. Set process-wide XLA_FLAGS before importing JAX."""

    backend: str = "cpu"
    device_ids: tuple[int, ...] = ()
    overrides: tuple[tuple[str, bool | int | float | str], ...] = ()

    def devices(self, count: int) -> list[jax.Device]:
        available = {d.id: d for d in jax.local_devices(backend=self.backend)}
        ids = self.device_ids or tuple(available)[:count]
        if (
            len(ids) != count
            or len(set(ids)) != count
            or not set(ids) <= available.keys()
        ):
            raise ValueError(
                f"need {count} distinct local {self.backend} devices, requested {ids}, available {list(available)}"
            )
        return [available[i] for i in ids]


@dataclass(frozen=True)
class Executable:
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    device: jax.Device
    compiled: xla_client.LoadedExecutable
    mesh: Mesh | None
    input_layouts: tuple
    output_layouts: tuple
    handlers: tuple

    def place(self, feed):
        """Check a named feed once and return buffers in executable order."""
        expected = {p.name for p in self.inputs}
        if expected != feed.keys():
            raise ValueError(
                f"missing {expected - feed.keys()}, extra {feed.keys() - expected}"
            )
        args = []
        for port, layout in zip(self.inputs, self.input_layouts, strict=True):
            value = feed[port.name]
            port.check(value)
            if port.dtype == "i64" and not jax.config.x64_enabled:
                raise ValueError("set JAX_ENABLE_X64=1 to avoid narrowing int64 inputs")
            if isinstance(value, jax.Array) and value.sharding == layout:
                args.append(value)
            else:
                args.append(jax.device_put(value, layout))
        return args

    def execute(self, args: list[jax.Array]) -> list[jax.Array]:
        """Dispatch resident arrays. Donated inputs must be replaced by the returned state."""
        if self.mesh is None:
            return self.compiled.execute(args)
        return self.compiled.execute_sharded(args).consume_with_handlers(self.handlers)

    def __call__(
        self, feed: Mapping[str, jax.Array | np.ndarray]
    ) -> dict[str, jax.Array]:
        results = self.execute(self.place(feed))
        out = {}
        for port, value in zip(self.outputs, results, strict=True):
            port.check(value)
            out[port.name] = value
        return out


def emit(name: str, *args: str) -> bytes:
    """Trace a Blood program in a fresh process."""
    return subprocess.check_output([BINARY, name, *args])


@lru_cache(maxsize=16)
def compile_artifact(
    artifact: bytes, strict: bool = False, runtime: Runtime = Runtime()
) -> Executable:
    """Cache by the typed module, physical placement, and compiler options."""
    return load_module(json.loads(artifact), runtime, strict)


def bytecode(module) -> bytes:
    """Encode a parsed MLIR module for the local XLA client."""
    out = io.BytesIO()
    module.operation.write_bytecode(out)
    return out.getvalue()


def load_module(spec, runtime: Runtime, strict: bool = False) -> Executable:
    """Compile uncached StableHLO text or MLIR bytecode with its named ports."""
    dims = tuple(axis["size"] for axis in spec["mesh"])
    names = tuple(axis["name"] for axis in spec["mesh"])
    devices = runtime.devices(int(np.prod(dims)))
    device = devices[0]
    options = xla_client.CompileOptions()
    flags = dict(runtime.overrides)
    if strict:
        flags["xla_allow_excess_precision"] = False
    options.env_option_overrides = list(flags.items())
    mesh = None
    if dims:
        mesh = Mesh(
            np.array(devices).reshape(dims),
            names,
            axis_types=(AxisType.Explicit,) * len(names),
        )
        options.num_partitions = len(devices)
        build = options.executable_build_options
        build.num_partitions = len(devices)
        build.use_spmd_partitioning = True
        build.use_shardy_partitioner = True
    ids = np.array([[d.id for d in devices]], dtype=np.int32)
    options.device_assignment = xla_client.DeviceAssignment.create(ids)
    compiled = device.client.compile_and_load(spec["mlir"], devices, options)
    inputs = tuple(Port(**p) for p in spec["inputs"])
    outputs = tuple(Port(**p) for p in spec["outputs"])

    def layout(port):
        if mesh is None:
            return jax.sharding.SingleDeviceSharding(device)
        return NamedSharding(mesh, PartitionSpec(*(a or None for a in port.axes)))

    output_layouts = tuple(map(layout, outputs))
    # Precompute global result handlers once. Reassembling every leaf from
    # individual device shards in Python stalls the next dispatch.
    handlers = (
        tuple(
            xla_client.array_result_handler(
                jax.core.ShapedArray(
                    tuple(port.shape),
                    np.dtype(DTYPES[port.dtype]),
                    sharding=NamedSharding(mesh.abstract_mesh, target.spec),
                ),
                target,
                committed=True,
            )
            for port, target in zip(outputs, output_layouts, strict=True)
        )
        if mesh is not None
        else ()
    )
    return Executable(
        inputs,
        outputs,
        device,
        compiled,
        mesh,
        tuple(map(layout, inputs)),
        output_layouts,
        handlers,
    )


def jit(
    name: str, *args: str, strict: bool = False, runtime: Runtime = Runtime()
) -> Executable:
    """Compile once and retain the returned callable for a hot loop."""
    return compile_artifact(emit(name, *args), strict, runtime)
