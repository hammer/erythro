"""Exercise cross-process executable reuse and Hemax's one-batch lookahead."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
HEMAX = ROOT / "hemax"


def cache_keys(result, action):
    prefix = f"PJRT cache {action} "
    return [
        line.removeprefix(prefix)
        for line in result.stderr.splitlines()
        if line.startswith(prefix)
    ]


def check(plugin):
    settings = json.loads((ROOT / "examples/recipes/mesh.json").read_text())
    settings["training"]["axes"][0]["size"] = 2
    settings["trial"]["steps"] = 6
    settings["validate_every"] = 3
    with TemporaryDirectory() as root:
        work = Path(root)
        cache = work / "compiled"
        env = dict(os.environ, HEMAX_PJRT_CACHE_DIR=str(cache))
        env["PATH"] = "/nonexistent"

        def trial(**options):
            return subprocess.run(
                [HEMAX, "train", plugin, json.dumps(settings | options)],
                env=env,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=90,
            )

        first = trial(checkpoint="sync")
        first.check_returncode()
        stored = cache_keys(first, "stored")
        if len(stored) != 2 or stored[0] == stored[1]:
            raise AssertionError(first.stderr)
        second = trial(checkpoint="lookahead", prefetch=True)
        second.check_returncode()
        if cache_keys(second, "hit") != stored:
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
        # Hemax prepares the update first. Only its device group changes.
        # The unsharded scorer still executes on device zero.
        update = cache_keys(single, "stored")
        if (
            len(update) != 1
            or update[0] in stored
            or cache_keys(single, "hit") != [stored[1]]
        ):
            raise AssertionError(
                f"expected a new update and the same scorer: {single.stderr}"
            )
        for file in cache.glob("*.pjrt"):
            file.write_bytes(file.read_bytes()[:-1])
        broken = trial()
        if broken.returncode != 1 or "damaged PJRT executable" not in broken.stderr:
            raise AssertionError(
                f"expected rejection of truncated executable: {broken.stderr}"
            )
        print("Hemax cache, topology, prefetch and corruption checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    check(parser.parse_args().pjrt_dir.resolve(strict=True))
