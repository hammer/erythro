"""Execute the typed Blood program through the OpenXLA PJRT C API."""

from functools import lru_cache
from pathlib import Path

import numpy as np

import _erythro_pjrt as pjrt
from artifact import DTYPES, Port


def split_axis(port, mesh):
    """Return the one dimension split over a local mesh, or -1 for replication."""
    axes = [i for i, name in enumerate(port.axes) if name]
    if not axes:
        return -1
    if (
        len(axes) != 1
        or not mesh
        or len(port.axes) != len(port.shape)
        or port.axes[axes[0]] != mesh[0]["name"]
        or port.shape[axes[0]] % mesh[0]["size"]
    ):
        raise ValueError(f"unsupported sharding for {port.name}")
    return axes[0]


@lru_cache
def client(plugin: Path, partitions: int, logical_cpu: bool):
    """Initialize one PJRT client per shared library and local topology."""
    return pjrt.Runtime(str(plugin), partitions, logical_cpu)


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
    """Compile one trusted, single-host Blood artifact and check every port."""

    def __init__(self, spec, plugin, *, backend="cpu", strict=True, partitions=None):
        mesh = spec["mesh"]
        if len(mesh) > 1 or (mesh and mesh[0]["size"] <= 0):
            raise ValueError("direct PJRT supports one local mesh axis")
        count = mesh[0]["size"] if mesh else 0
        self.client = client(
            Path(plugin).resolve(strict=True),
            partitions if partitions is not None else (count or 1),
            backend == "cpu",
        )
        platform = self.client.platform.lower()
        if platform != backend and not (
            backend == "gpu" and platform in ("cuda", "rocm")
        ):
            raise ValueError(
                f"expected {backend} plugin, received {self.client.platform}"
            )
        self.inputs = tuple(Port(**port) for port in spec["inputs"])
        self.outputs = tuple(Port(**port) for port in spec["outputs"])
        self.input_axes = [split_axis(port, mesh) for port in self.inputs]
        self.program = self.client.compile(
            spec["mlir"],
            count,
            self.input_axes,
            [split_axis(port, mesh) for port in self.outputs],
            strict,
        )

    def __call__(self, feed):
        expected = {p.name for p in self.inputs}
        if expected != feed.keys():
            raise ValueError(
                f"missing {expected - feed.keys()}, extra {feed.keys() - expected}"
            )
        inputs = []
        for port, axis in zip(self.inputs, self.input_axes, strict=True):
            value = feed[port.name]
            port.check(value)
            if isinstance(value, DeviceArray):
                inputs.append(value.buffer)
            else:
                array = np.asarray(value, order="C")
                inputs.append(self.client.put(array, axis))

        results = self.program.run(inputs)
        return {
            port.name: DeviceArray(buf, port)
            for port, buf in zip(self.outputs, results, strict=True)
        }
