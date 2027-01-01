"""Execute trusted Hemax graphs in a persistent native Blood subprocess."""

import json
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from artifact import BINARY, DTYPES, Port


def plugin_dir(plugin, backend):
    """Keep the user's exact plugin choice when resolving an installation."""
    path = Path(plugin)
    directory = path if path.is_dir() else path.parent
    name = {"cpu": "pjrt_cpu.so", "gpu": "pjrt_cuda.so"}[backend]
    selected = directory / name
    if not selected.is_file() or (not path.is_dir() and not path.samefile(selected)):
        raise ValueError(f"expected a {name} installation at {directory}")
    return directory.resolve()


class Executable:
    """Compile once, then stream C-order NumPy arrays in artifact port order.

    This is a numerical validation path. Each call returns the full results to
    the host. Run the Hemax trainer for device-resident optimizer state.
    """

    def __init__(self, spec, plugin, *, backend="cpu", partitions=None, autotune=False):
        self.inputs = tuple(Port(**port) for port in spec["inputs"])
        self.outputs = tuple(Port(**port) for port in spec["outputs"])
        mesh = spec["mesh"]
        count = mesh[0]["size"] if mesh else 1
        self.partitions = count if partitions is None else partitions
        if len(mesh) > 1 or self.partitions < 1 or (mesh and count != self.partitions):
            raise ValueError("expected at most one axis matching the PJRT client")
        for ports in (self.inputs, self.outputs):
            if len({port.name for port in ports}) != len(ports):
                raise ValueError("duplicate array names")
            for port in ports:
                if port.dtype not in DTYPES or any(dim <= 0 for dim in port.shape):
                    raise ValueError(f"invalid port {port.name}")

        header = json.dumps(
            dict(artifact=spec, backend=backend, partitions=self.partitions, autotune=bool(autotune)),
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
        directory = plugin_dir(plugin, backend)
        with ExitStack() as resources:
            # A file avoids backpressure from XLA diagnostics on stderr.
            self._errors = resources.enter_context(tempfile.TemporaryFile())
            self._process = resources.enter_context(
                subprocess.Popen(
                    [BINARY, "probe", "arrays", directory],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self._errors,
                )
            )
            self._send(len(header).to_bytes(8, "little") + header)
            self._ready()
            self._resources = resources.pop_all()

    def __enter__(self):
        return self

    def __exit__(self, kind, exc, traceback):
        self._resources.close()
        if kind is None and self._process.returncode:
            raise RuntimeError(f"Blood array worker exited {self._process.returncode}")

    def _failure(self):
        code = self._process.wait()
        self._errors.seek(0)
        detail = self._errors.read().decode(errors="replace").strip()
        return RuntimeError(f"Blood array worker exited {code}: {detail}")

    def _send(self, payload, arrays=()):
        try:
            self._process.stdin.write(payload)
            for array in arrays:
                self._process.stdin.write(np.ascontiguousarray(array).view(np.uint8))
            self._process.stdin.flush()
        except BrokenPipeError as exc:
            raise self._failure() from exc

    def _ready(self):
        marker = self._process.stdout.read(1)
        if not marker:
            raise self._failure()
        if marker != b"R":
            raise RuntimeError("unexpected data in Blood array stream")

    def __call__(self, feed):
        expected = {p.name for p in self.inputs}
        if expected != feed.keys():
            raise ValueError(
                f"missing {expected - feed.keys()}, extra {feed.keys() - expected}"
            )
        # Validate the entire feed before writing anything to the next frame.
        for port in self.inputs:
            port.check(feed[port.name])
        self._send(b"X", (feed[port.name] for port in self.inputs))
        result = {}
        for port in self.outputs:
            data = np.empty(port.shape, dtype=DTYPES[port.dtype])
            raw = data.reshape(-1).view(np.uint8)
            if self._process.stdout.readinto(raw) != data.nbytes:
                raise self._failure()
            result[port.name] = data
        self._ready()
        return result
