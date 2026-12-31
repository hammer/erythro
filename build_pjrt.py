"""Build the optional Linux PJRT binding. Fetch CPU artifacts only on request."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "pjrt_artifacts.sh"


def install_cpu(directory):
    """Install the verified CPU bundle shared with the native Blood runner."""
    return Path(
        subprocess.check_output([ARTIFACTS, "--cpu", directory], text=True).rstrip("\n")
    )


def build(directory):
    """Compile against the checked header without linking the plugin itself."""
    subprocess.run([ARTIFACTS, "--check-header", directory], check=True)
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
                "-lcrypto",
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
    plugin = install_cpu(directory) if args.cpu else None
    build(directory)
    if plugin is not None:
        print(plugin)
