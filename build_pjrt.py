"""Build the optional Linux PJRT binding. Fetch CPU artifacts only on request."""

import argparse
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
XLA = "571b44e57674194ab441648fa3feb3f43e43ef2a"
HEADER = "pjrt_c_api.h"
HEADER_SHA = "7aa9201370e18f9316e5b6a3745ef5abe07bc467929899aefdddb7511a1f6d5c"
RELEASE = "v0.117.2"
CPU = "pjrt_cpu_linux_amd64.tar.gz"
CPU_SHA = "5adfe595a99e9f32e6395340b9616e5e7d477aea8dd5bd0155ea8d1ce0d01e4a"
LIBRARY = f"pjrt_c_api_cpu_{RELEASE}_plugin.so"


def verify(path, checksum):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError(f"unexpected SHA256 for {path}")


def fetch(path, url, checksum):
    if path.exists():
        verify(path, checksum)
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / path.name
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--proto", "=https", url, "-o", source],
            check=True,
        )
        verify(source, checksum)
        source.replace(path)


def install_cpu(directory):
    """Use the OpenXLA revision recorded by the plugin publisher."""
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise ValueError("--cpu requires Linux x86-64")
    directory.mkdir(parents=True, exist_ok=True)
    fetch(
        directory / HEADER,
        f"https://raw.githubusercontent.com/openxla/xla/{XLA}/xla/pjrt/c/{HEADER}",
        HEADER_SHA,
    )
    archive = directory / CPU
    fetch(
        archive,
        f"https://github.com/gomlx/pjrt-cpu-binaries/releases/download/{RELEASE}/{CPU}",
        CPU_SHA,
    )
    with tarfile.open(archive, "r:gz") as tar, TemporaryDirectory(dir=directory) as tmp:
        member = tar.getmember(LIBRARY)
        if not member.isfile():
            raise ValueError("expected a regular PJRT library file")
        target = Path(tmp) / LIBRARY
        with tar.extractfile(member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        target.replace(directory / LIBRARY)


def build(directory):
    """Compile against the checked header without linking the plugin itself."""
    verify(directory / HEADER, HEADER_SHA)
    include = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"], text=True
    )
    gcc = subprocess.check_output(["g++", "-print-libgcc-file-name"], text=True).strip()
    name = "_erythro_pjrt" + sysconfig.get_config_var("EXT_SUFFIX")
    with TemporaryDirectory(dir=ROOT) as tmp:
        output = Path(tmp) / name
        subprocess.run(
            [
                "clang++",
                f"--gcc-install-dir={Path(gcc).parent}",
                "-O2",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-fvisibility=hidden",
                *shlex.split(include),
                "-I",
                directory,
                ROOT / "pjrt.cc",
                "-ldl",
                "-o",
                output,
            ],
            check=True,
        )
        output.replace(ROOT / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="directory with the pinned PJRT header"
    )
    parser.add_argument(
        "--cpu", action="store_true", help="download and verify header and CPU plugin"
    )
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.cpu:
        install_cpu(directory)
    build(directory)
    if args.cpu:
        print(directory / LIBRARY)
