"""Execute trusted Erythro artifacts on local devices or a distributed mesh."""

import ctypes
import io
import json
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import jax
import ml_dtypes
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jaxlib import xla_client

ShardReader = Callable[[tuple[slice, ...]], np.ndarray]
Feed = Mapping[str, jax.Array | np.ndarray | ShardReader]

BINARY = Path(__file__).resolve().with_name("erythro")
DTYPES = {
    "i1": np.bool_,
    "i32": np.int32,
    "i64": np.int64,
    "ui32": np.uint32,
    "f32": np.float32,
    "bf16": ml_dtypes.bfloat16,
    "f8E4M3FN": ml_dtypes.float8_e4m3fn,
    "f8E8M0FNU": ml_dtypes.float8_e8m0fnu,
    "ui8": np.uint8,
}


# XLA stores function pointers for the lifetime of the process. Keep a strong
# reference to every library and never silently redirect a compiled program.
_FFI_TARGETS: dict[tuple[str, str], tuple[Path, ctypes.CDLL]] = {}
_FFI_LOCK = Lock()


def register_ffi_target(path: Path, name: str, *, platform: str = "cpu") -> None:
    """Register an exported typed XLA FFI handler from a trusted local library."""
    path = path.resolve(strict=True)
    key = platform, name
    with _FFI_LOCK:
        if key in _FFI_TARGETS:
            if _FFI_TARGETS[key][0] != path:
                raise ValueError(f"{name} already registered on {platform}")
            return
        library = ctypes.CDLL(str(path))
        handler = jax.ffi.pycapsule(library[name])
        jax.ffi.register_ffi_target(name, handler, platform=platform, api_version=1)
        _FFI_TARGETS[key] = (path, library)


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
    """Select devices in mesh order, defaulting to local execution."""

    backend: str = "cpu"
    device_ids: tuple[int, ...] = ()
    overrides: tuple[tuple[str, bool | int | float | str], ...] = ()

    @classmethod
    def global_mesh(cls, backend: str) -> "Runtime":
        """Use all devices after a trainer has initialized jax.distributed."""
        return cls(backend, tuple(d.id for d in jax.devices(backend)))

    def devices(self, count: int) -> list[jax.Device]:
        local = jax.local_devices(backend=self.backend)
        available = {d.id: d for d in jax.devices(self.backend)}
        ids = self.device_ids or tuple(d.id for d in local[:count])
        if (
            len(ids) != count
            or len(set(ids)) != count
            or not set(ids) <= available.keys()
        ):
            raise ValueError(
                f"need {count} distinct {self.backend} devices, requested {ids}, available {list(available)}"
            )
        devices = [available[i] for i in ids]
        if not set(devices).intersection(local):
            raise ValueError("this process owns no devices in the mesh")
        return devices


@contextmanager
def distributed_runtime(
    coordinator: str,
    processes: int,
    rank: int,
    *,
    backend: str,
    local_device_ids: tuple[int, ...] | None = None,
    bind_address: str | None = None,
    timeout: int = 300,
) -> Iterator[Runtime]:
    """Initialize before any device access. All ranks must enter together."""
    jax.distributed.initialize(
        coordinator_address=coordinator,
        coordinator_bind_address=bind_address,
        num_processes=processes,
        process_id=rank,
        local_device_ids=local_device_ids,
        initialization_timeout=timeout,
        shutdown_timeout_seconds=timeout,
    )
    try:
        yield Runtime.global_mesh(backend)
    finally:
        compile_artifact.cache_clear()
        jax.distributed.shutdown()


def to_host(value: jax.Array) -> np.ndarray:
    """Gather a small global result. All ranks must call this in the same order."""
    if value.is_fully_addressable:
        return np.asarray(value)
    return multihost_utils.process_allgather(value, tiled=True)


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

    def place(self, feed: Feed) -> list[jax.Array]:
        """Accept resident arrays, global NumPy data or per-shard index callbacks."""
        expected = {p.name for p in self.inputs}
        if expected != feed.keys():
            raise ValueError(
                f"missing {expected - feed.keys()}, extra {feed.keys() - expected}"
            )
        args = []
        for port, layout in zip(self.inputs, self.input_layouts, strict=True):
            value = feed[port.name]
            if port.dtype == "i64" and not jax.config.x64_enabled:
                raise ValueError("set JAX_ENABLE_X64=1 to avoid narrowing int64 inputs")
            if not callable(value):
                port.check(value)
            if isinstance(value, np.ndarray) and not layout.is_fully_addressable:
                value = value.__getitem__
            if callable(value):
                args.append(
                    jax.make_array_from_callback(
                        tuple(port.shape), layout, value, dtype=DTYPES[port.dtype]
                    )
                )
            elif isinstance(value, jax.Array) and value.sharding == layout:
                args.append(value)
            else:
                args.append(jax.device_put(value, layout))
        return args

    def execute(self, args: list[jax.Array]) -> list[jax.Array]:
        """Dispatch resident arrays. Donated inputs must be replaced by the returned state."""
        if self.mesh is None:
            return self.compiled.execute(args)
        return self.compiled.execute_sharded(args).consume_with_handlers(self.handlers)

    def __call__(self, feed: Feed) -> dict[str, jax.Array]:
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
    device = next(
        d for d in devices if d.process_index == jax.process_index(runtime.backend)
    )
    options = xla_client.CompileOptions()
    flags = dict(runtime.overrides)
    if strict:
        flags["xla_allow_excess_precision"] = False
    options.env_option_overrides = list(flags.items())
    # A linked Grug function can contain Shardy annotations even on one device.
    options.executable_build_options.use_shardy_partitioner = True
    options.executable_build_options.use_spmd_partitioning = True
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
