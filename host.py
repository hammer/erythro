"""Execute trusted Erythro artifacts. Only buffers and client discovery use JAX."""

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jax
import ml_dtypes
import numpy as np
from jaxlib import xla_client

BINARY = Path(__file__).resolve().with_name("erythro")
DTYPES = {
    "i1": np.bool_,
    "i32": np.int32,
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
class Executable:
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    device: jax.Device
    compiled: xla_client.LoadedExecutable

    def __call__(
        self, feed: Mapping[str, jax.Array | np.ndarray]
    ) -> dict[str, jax.Array]:
        expected = {p.name for p in self.inputs}
        if expected != feed.keys():
            raise ValueError(
                f"missing {expected - feed.keys()}, extra {feed.keys() - expected}"
            )
        args = []
        for port in self.inputs:
            value = feed[port.name]
            port.check(value)
            args.append(jax.device_put(value, self.device))
        results = self.compiled.execute(args)
        out = {}
        for port, value in zip(self.outputs, results, strict=True):
            port.check(value)
            out[port.name] = value
        return out


def emit(name: str, *args: str) -> bytes:
    """Trace a Blood program in a fresh process."""
    return subprocess.check_output([BINARY, name, *args])


@lru_cache(maxsize=32)
def compile_artifact(artifact: bytes, strict: bool = False) -> Executable:
    """Cache by the entire typed module and precision policy, including the named ABI."""
    spec = json.loads(artifact)
    if spec["mesh"]:
        raise ValueError("use the partitioned runner for a mesh artifact")
    device = jax.devices("cpu")[0]
    options = xla_client.CompileOptions()
    if strict:
        options.env_option_overrides = [("xla_allow_excess_precision", False)]
    compiled = device.client.compile_and_load(spec["mlir"], [device], options)
    return Executable(
        tuple(Port(**p) for p in spec["inputs"]),
        tuple(Port(**p) for p in spec["outputs"]),
        device,
        compiled,
    )


def jit(name: str, *args: str, strict: bool = False) -> Executable:
    """Compile once and retain the returned callable for a hot loop."""
    return compile_artifact(emit(name, *args), strict)
