"""Verify native `hemax doctor [--json]` across plugin, cache, and transfer states."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
HEMAX = ROOT / "hemax"


def run_doctor(args, env=None, cwd=None, check=True):
    clean_env = {"PATH": "/nonexistent"}
    if env:
        clean_env.update(env)
    proc = subprocess.run(
        [str(HEMAX), "doctor", *args],
        env=clean_env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"hemax doctor {args} failed: {proc.stderr}")
    return proc


def by_backend(report):
    return {p["backend"]: p for p in report["plugins"]}


def check(plugin_dir: Path):
    cpu_so = plugin_dir / "pjrt_cpu.so"
    if not cpu_so.is_file():
        raise AssertionError(f"missing {cpu_so}")

    with TemporaryDirectory() as root:
        work = Path(root)

        # 1. Healthy plugin directory (JSON + human text + default .pjrt + flag ordering).
        healthy = work / "healthy"
        healthy.mkdir()
        (healthy / "pjrt_cpu.so").symlink_to(cpu_so)

        report = json.loads(run_doctor([str(healthy), "--json"]).stdout)
        assert report["ok"] is True, report
        assert report["pjrt_dir_exists"] is True
        assert report["pjrt_dir_is_dir"] is True
        assert report["issues"] == []
        plugins = by_backend(report)
        assert set(plugins) == {"cpu", "cuda", "rocm", "tpu"}
        cpu = plugins["cpu"]
        assert cpu["installed"] is True and cpu["loadable"] is True and cpu["usable"] is True
        assert cpu["abi_major"] == 0 and cpu["abi_minor"] >= 117
        assert cpu["platform"] == "cpu"
        assert cpu["devices"] >= 1
        assert len(cpu["device_kinds"]) == cpu["devices"]
        assert all(kind == "cpu" for kind in cpu["device_kinds"])
        for other in ("cuda", "rocm", "tpu"):
            assert plugins[other]["installed"] is False
            assert plugins[other]["usable"] is False
        assert report["cache"]["configured"] is False and report["cache"]["ok"] is True
        assert report["transfer"] == {"env_value": "", "mode": "copy", "ok": True, "error": ""}

        # Flag before path and human-readable output.
        reordered = json.loads(run_doctor(["--json", str(healthy)]).stdout)
        assert reordered["ok"] is True
        text_out = run_doctor([str(healthy)]).stdout
        assert "hemax doctor: OK" in text_out and "cpu: usable" in text_out

        # Default `.pjrt` relative directory lookup.
        default_cwd = work / "default_cwd"
        default_cwd.mkdir()
        (default_cwd / ".pjrt").symlink_to(healthy)
        default_report = json.loads(run_doctor(["--json"], cwd=default_cwd).stdout)
        assert default_report["ok"] is True and default_report["pjrt_dir"] == ".pjrt"

        # 2. Missing directory, non-directory file, and empty directory.
        missing = json.loads(run_doctor([str(work / "does-not-exist"), "--json"]).stdout)
        assert missing["ok"] is False
        assert missing["pjrt_dir_exists"] is False and missing["pjrt_dir_is_dir"] is False
        assert missing["issues"]

        not_a_dir = work / "plain-file"
        not_a_dir.write_text("not a dir")
        file_report = json.loads(run_doctor([str(not_a_dir), "--json"]).stdout)
        assert file_report["ok"] is False
        assert file_report["pjrt_dir_exists"] is True and file_report["pjrt_dir_is_dir"] is False

        empty_dir = work / "empty"
        empty_dir.mkdir()
        empty_report = json.loads(run_doctor([str(empty_dir), "--json"]).stdout)
        assert empty_report["ok"] is False
        assert empty_report["pjrt_dir_is_dir"] is True
        assert any("no usable PJRT plugin" in issue for issue in empty_report["issues"])

        # 3. Corrupt plugin file and mislabeled backend plugin.
        corrupt_dir = work / "corrupt"
        corrupt_dir.mkdir()
        (corrupt_dir / "pjrt_cpu.so").write_bytes(b"not an elf binary")
        corrupt_report = json.loads(run_doctor([str(corrupt_dir), "--json"]).stdout)
        assert corrupt_report["ok"] is False
        bad_cpu = by_backend(corrupt_report)["cpu"]
        assert bad_cpu["installed"] is True and bad_cpu["loadable"] is False and bad_cpu["usable"] is False
        assert bad_cpu["error"] != ""

        mislabeled_dir = work / "mislabeled"
        mislabeled_dir.mkdir()
        (mislabeled_dir / "pjrt_cpu.so").symlink_to(cpu_so)
        (mislabeled_dir / "pjrt_cuda.so").symlink_to(cpu_so)
        mislabeled = json.loads(run_doctor([str(mislabeled_dir), "--json"]).stdout)
        assert mislabeled["ok"] is False
        bad_cuda = by_backend(mislabeled)["cuda"]
        assert bad_cuda["installed"] is True and bad_cuda["loadable"] is True and bad_cuda["usable"] is False
        assert bad_cuda["platform"] == "cpu"
        assert "expected cuda PJRT, got cpu" in bad_cuda["error"]

        # 4. HEMAX_PJRT_CACHE_DIR permissions, symlink rejection, and non-mutating parent check.
        cache_ok = work / "cache_ok"
        cache_ok.mkdir(mode=0o700)
        cache_ok.chmod(0o700)
        rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_CACHE_DIR": str(cache_ok)}).stdout)
        assert rep["ok"] is True
        assert rep["cache"]["ok"] is True
        assert rep["cache"]["exists"] is True and rep["cache"]["is_dir"] is True
        assert rep["cache"]["owner_ok"] is True and rep["cache"]["private_ok"] is True
        assert rep["cache"]["writable"] is True and rep["cache"]["mode_octal"] == "0700"
        assert list(cache_ok.iterdir()) == []

        cache_open = work / "cache_open"
        cache_open.mkdir()
        cache_open.chmod(0o755)
        rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_CACHE_DIR": str(cache_open)}).stdout)
        assert rep["ok"] is False
        assert rep["cache"]["ok"] is False and rep["cache"]["private_ok"] is False
        assert rep["cache"]["mode_octal"] == "0755"

        cache_ro = work / "cache_ro"
        cache_ro.mkdir()
        cache_ro.chmod(0o500)
        try:
            rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_CACHE_DIR": str(cache_ro)}).stdout)
            assert rep["ok"] is False
            assert rep["cache"]["ok"] is False and rep["cache"]["writable"] is False
            assert rep["cache"]["mode_octal"] == "0500"
        finally:
            cache_ro.chmod(0o700)

        cache_link = work / "cache_link"
        cache_link.symlink_to(cache_ok)
        rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_CACHE_DIR": str(cache_link)}).stdout)
        assert rep["ok"] is False
        assert rep["cache"]["ok"] is False and rep["cache"]["is_dir"] is False

        future_cache = work / "will-create-later"
        rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_CACHE_DIR": str(future_cache)}).stdout)
        assert rep["ok"] is True
        assert rep["cache"]["exists"] is False and rep["cache"]["writable"] is True
        assert not future_cache.exists()

        missing_parent_cache = work / "no-such-parent" / "cache"
        rep = json.loads(
            run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_CACHE_DIR": str(missing_parent_cache)}).stdout
        )
        assert rep["ok"] is False
        assert rep["cache"]["ok"] is False and rep["cache"]["writable"] is False

        # 5. HEMAX_PJRT_TRANSFER modes.
        for val, mode in [("copy", "copy"), ("pinned", "pinned")]:
            rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_TRANSFER": val}).stdout)
            assert rep["ok"] is True and rep["transfer"]["mode"] == mode and rep["transfer"]["ok"] is True
        rep = json.loads(run_doctor([str(healthy), "--json"], env={"HEMAX_PJRT_TRANSFER": "bogus"}).stdout)
        assert rep["ok"] is False and rep["transfer"]["ok"] is False

        # 6. Unknown flag fails cleanly.
        bad_flag = run_doctor(["--unknown"], check=False)
        assert bad_flag.returncode != 0

    print("Native hemax doctor checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    check(parser.parse_args().pjrt_dir.resolve(strict=True))
