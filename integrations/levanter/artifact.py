"""Typed Blood artifacts shared by the JAX and direct PJRT runtimes."""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from typing import Protocol

import ml_dtypes
import numpy as np

_PARENTS = Path(__file__).resolve().parents
ROOT = _PARENTS[2] if len(_PARENTS) > 2 else _PARENTS[-1]


def _default_binary() -> Path:
    env_bin = os.environ.get("HEMAX_BIN")
    if env_bin:
        return Path(env_bin)
    local = ROOT / "hemax"
    if local.is_file():
        return local
    found = shutil.which("hemax")
    if found:
        return Path(found)
    return local


BINARY = _default_binary()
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


class Array(Protocol):
    shape: tuple[int, ...]
    dtype: np.dtype


@dataclass(frozen=True)
class Port:
    name: str
    shape: list[int]
    dtype: str
    axes: list[str]

    def check(self, value: Array) -> None:
        if tuple(self.shape) != value.shape or value.dtype != np.dtype(
            DTYPES[self.dtype]
        ):
            raise TypeError(
                f"{self.name} expects {self.shape} {self.dtype}, got {value.shape} {value.dtype}"
            )


def emit(name: str, *args: str) -> bytes:
    """Trace a Blood program in a fresh process."""
    return subprocess.check_output([BINARY, "emit", name, *args])


def probe(name: str, *args: str) -> bytes:
    """Run a low-level Blood runtime or kernel probe in a fresh process."""
    return subprocess.check_output([BINARY, "probe", name, *args])
