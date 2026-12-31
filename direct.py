"""Execute the typed Blood program through the OpenXLA PJRT C API."""

from functools import lru_cache
from pathlib import Path

import numpy as np

import _erythro_pjrt as pjrt
from artifact import DTYPES, Port


def compile_options(strict):
    """Encode the single-device subset of the pinned CompileOptionsProto."""
    # Field 3 is ExecutableBuildOptionsProto. Set one replica (4), one
    # partition (5), and SPMD (6). Field 7 is map<string, OptionOverrideProto>.
    options = b"\x1a\x06\x20\x01\x28\x01\x30\x01"
    if strict:
        key = b"xla_allow_excess_precision"
        # Map entry with the key in field 1 and bool_field=false in field 2.
        entry = b"\x0a" + bytes([len(key)]) + key + b"\x12\x02\x10\x00"
        options += b"\x3a" + bytes([len(entry)]) + entry
    return options


@lru_cache
def client(plugin: Path):
    """Initialize one PJRT client per shared library."""
    return pjrt.Runtime(str(plugin))


class DeviceArray:
    """Keep state on the device between dispatches. Read back on demand."""

    def __init__(self, buffer, port):
        self.buffer = buffer
        self.shape = tuple(port.shape)
        self.dtype = np.dtype(DTYPES[port.dtype])
        buffer.validate(pjrt.types[port.dtype], self.shape)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("reading a PJRT buffer requires a host copy")
        result = np.empty(self.shape, dtype=self.dtype)
        self.buffer.read(result)
        return result.astype(dtype, copy=False) if dtype is not None else result

    def __iter__(self):
        return iter(np.asarray(self))

    def __float__(self):
        return float(np.asarray(self))


class Executable:
    """Compile one trusted, single-device Blood artifact and check every port."""

    def __init__(self, spec, plugin, *, backend="cpu", strict=True):
        if spec["mesh"]:
            raise ValueError("direct PJRT currently requires an unsharded graph")
        self.client = client(Path(plugin).resolve(strict=True))
        platform = self.client.platform.lower()
        if platform != backend and not (
            backend == "gpu" and platform in ("cuda", "rocm")
        ):
            raise ValueError(
                f"expected {backend} plugin, received {self.client.platform}"
            )
        self.inputs = tuple(Port(**port) for port in spec["inputs"])
        self.outputs = tuple(Port(**port) for port in spec["outputs"])
        self.program = self.client.compile(spec["mlir"], compile_options(strict))
        if self.program.outputs != len(self.outputs):
            raise ValueError("PJRT output count differs from the Blood artifact")

    def __call__(self, feed):
        expected = {p.name for p in self.inputs}
        if expected != feed.keys():
            raise ValueError(
                f"missing {expected - feed.keys()}, extra {feed.keys() - expected}"
            )
        inputs = []
        for port in self.inputs:
            value = feed[port.name]
            port.check(value)
            if isinstance(value, DeviceArray):
                inputs.append(value.buffer)
            else:
                array = np.asarray(value, order="C")
                inputs.append(self.client.put(array))

        results = self.program.run(inputs)
        return {
            port.name: DeviceArray(buf, port)
            for port, buf in zip(self.outputs, results, strict=True)
        }
