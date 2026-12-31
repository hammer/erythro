"""Exercise cross-process executable reuse and Rill's one-batch lookahead."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def check(plugin):
    settings = json.loads((HERE / "examples/mesh.json").read_text())
    settings["training"]["axes"][0]["size"] = 2
    settings["trial"]["steps"] = 6
    settings["validate_every"] = 3
    with TemporaryDirectory() as root:
        work = Path(root)
        cache = work / "compiled"
        env = dict(os.environ, ERYTHRO_PJRT_CACHE_DIR=str(cache))
        env["PATH"] = "/nonexistent"

        def trial(**options):
            return subprocess.run(
                [HERE / "run", "train", plugin, json.dumps(settings | options)],
                env=env,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=90,
            )

        first = trial(checkpoint="sync")
        first.check_returncode()
        if first.stderr.count("PJRT cache stored") != 2:
            raise AssertionError(first.stderr)
        second = trial(checkpoint="lookahead", prefetch=True)
        second.check_returncode()
        if second.stderr.count("PJRT cache hit") != 2:
            raise AssertionError(second.stderr)
        if (work / "sync").read_bytes() != (work / "lookahead").read_bytes():
            raise AssertionError("prefetch and reload changed state")
        before, after = [json.loads(x.stdout)["runs"][0] for x in (first, second)]
        for run in (before, after):
            for item in run["steps"]:
                del item["update_ns"]
        if before != after:
            raise AssertionError("step or validation results changed")

        settings["training"]["axes"] = []
        single = trial()
        single.check_returncode()
        if single.stderr.count("PJRT cache stored") != 2:
            raise AssertionError("a different client topology reused the old entry")
        for file in cache.glob("*.pjrt"):
            file.write_bytes(file.read_bytes()[:-1])
        broken = trial()
        if broken.returncode != 1 or "damaged PJRT executable" not in broken.stderr:
            raise AssertionError(
                f"expected rejection of truncated executable: {broken.stderr}"
            )
        print("Rill cache, topology, prefetch and corruption checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    check(parser.parse_args().pjrt_dir.resolve(strict=True))
