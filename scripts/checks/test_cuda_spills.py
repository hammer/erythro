"""Unit tests for the CUDA ptxas register-spill and stack-frame gate."""

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_cuda_spills as spills

ROOT = Path(__file__).resolve().parents[2]
CLEAN_PTXAS = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z11gate_kernelPfPKfPKillfl' for 'sm_90'
ptxas info    : Function properties for _Z11gate_kernelPfPKfPKillfl
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 392 bytes cmem[0]
ptxas info    : Compiling entry function '_ZN12_GLOBAL__N_17groupedI13__nv_bfloat16LNS_7ProductE0EEEvPKT_S4_PKiPS2_iiii' for 'sm_90'
ptxas info    : Function properties for _ZN12_GLOBAL__N_17groupedI13__nv_bfloat16LNS_7ProductE0EEEvPKT_S4_PKiPS2_iiii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 32 barriers, 16384 bytes smem, 408 bytes cmem[0]
"""

SPILLING_PTXAS = """
ptxas info    : Compiling entry function '_Z9bad_entryPf' for 'sm_90'
ptxas info    : Function properties for _Z9bad_entryPf
    32 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 128 registers, 384 bytes cmem[0]
"""


class CudaSpillGateTests(unittest.TestCase):
    def test_clean_multi_kernel_log_passes(self):
        kernels, warnings = spills.parse_ptxas_log(CLEAN_PTXAS)
        self.assertEqual(len(kernels), 2)
        self.assertEqual(warnings, [])
        self.assertEqual(kernels[0].name, "_Z11gate_kernelPfPKfPKillfl")
        self.assertEqual(kernels[0].arch, "sm_90")
        self.assertEqual(kernels[0].registers, 24)
        self.assertEqual(kernels[1].registers, 64)
        self.assertEqual(kernels[1].smem_bytes, 16384)
        self.assertEqual(spills.find_spill_violations(kernels, warnings), [])

    def test_nonzero_stack_frame_fails(self):
        log = """
ptxas info    : Compiling entry function '_Z5stackPf' for 'sm_90'
ptxas info    : Function properties for _Z5stackPf
    16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers
"""
        kernels, warnings = spills.parse_ptxas_log(log)
        violations = spills.find_spill_violations(kernels, warnings)
        self.assertEqual(len(violations), 1)
        self.assertIn("16 bytes stack frame", violations[0])

    def test_nonzero_spill_stores_and_loads_fail(self):
        for stores, loads in [(8, 0), (0, 12), (16, 24)]:
            log = f"""
ptxas info    : Compiling entry function '_Z5spillPf' for 'sm_90'
ptxas info    : Function properties for _Z5spillPf
    0 bytes stack frame, {stores} bytes spill stores, {loads} bytes spill loads
ptxas info    : Used 96 registers
"""
            kernels, warnings = spills.parse_ptxas_log(log)
            violations = spills.find_spill_violations(kernels, warnings)
            self.assertEqual(len(violations), 1)
            self.assertIn(f"{stores} bytes spill stores", violations[0])
            self.assertIn(f"{loads} bytes spill loads", violations[0])

    def test_device_helper_spill_and_ptxas_warning_fail(self):
        log = """
ptxas info    : Function properties for _Z11device_funcf
    8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads
ptxas warning : Registers are spilled to local memory in function '_Z11device_funcf'
"""
        kernels, warnings = spills.parse_ptxas_log(log)
        violations = spills.find_spill_violations(kernels, warnings)
        self.assertEqual(len(violations), 2)
        self.assertTrue(any("_Z11device_funcf" in v for v in violations))
        self.assertTrue(any("ptxas warning" in v for v in violations))

    def test_empty_output_fails(self):
        kernels, warnings = spills.parse_ptxas_log("")
        violations = spills.find_spill_violations(kernels, warnings)
        self.assertEqual(len(violations), 1)
        self.assertIn("no ptxas function records", violations[0])

    def test_named_targets_exist_and_build_command_enables_ptxas_verbose(self):
        resolved = spills.resolve_targets(["all"], None)
        names = [name for name, _, _, _ in resolved]
        self.assertEqual(names, ["experts", "embedding", "ffi-gate"])
        for _, src, opt, extra in resolved:
            self.assertTrue(src.is_file(), f"missing target source {src}")
            cmd = spills.build_nvcc_command(
                source=src,
                include_dir=Path("/xla/include"),
                output=Path("/tmp/out.so"),
                arch="sm_90",
                opt_level=opt,
                nvcc="nvcc",
                extra_flags=extra,
            )
            self.assertIn("--ptxas-options=-v", cmd)
            self.assertIn("-arch=sm_90", cmd)

    def test_cli_parse_log_and_shell_wrapper(self):
        with TemporaryDirectory() as root:
            work = Path(root)
            clean_log = work / "clean.log"
            bad_log = work / "bad.log"
            clean_log.write_text(CLEAN_PTXAS)
            bad_log.write_text(SPILLING_PTXAS)

            ok = subprocess.run(
                [sys.executable, str(ROOT / "scripts/checks/check_cuda_spills.py"), "--check-spills", "--parse-log", str(clean_log), "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(json.loads(ok.stdout)["ok"])

            bad = subprocess.run(
                [sys.executable, str(ROOT / "scripts/checks/check_cuda_spills.py"), "--check-spills", "--parse-log", str(bad_log), "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(bad.returncode, 1)
            self.assertFalse(json.loads(bad.stdout)["ok"])

            # Exercise check_kernels.sh --check-spills with a mock nvcc compiler.
            inc = work / "include"
            inc.mkdir()
            fake_nvcc = work / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "cat <<'EOF' >&2\n"
                + CLEAN_PTXAS
                + "EOF\n"
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IXUSR)
            env = dict(os.environ, NVCC=str(fake_nvcc))
            sh_ok = subprocess.run(
                [str(ROOT / "scripts/checks/check_kernels.sh"), "--check-spills", str(inc), "all"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(sh_ok.returncode, 0, sh_ok.stderr)

            fake_nvcc.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "cat <<'EOF' >&2\n"
                + SPILLING_PTXAS
                + "EOF\n"
            )
            sh_bad = subprocess.run(
                [str(ROOT / "scripts/checks/check_kernels.sh"), "--check-spills", str(inc), "experts"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(sh_bad.returncode, 1)
            self.assertIn("SPILL GATE FAILED", sh_bad.stderr)

    def test_ptx_mode_and_shell_wrapper(self):
        with TemporaryDirectory() as root:
            work = Path(root)
            ptx_file = work / "sample.ptx"
            ptx_file.write_text(".version 8.0\n.target sm_90\n.address_size 64\n")
            fake_hemax = work / "fake_hemax.sh"
            fake_hemax.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "echo '.version 8.0'\n"
                "echo '.target sm_90'\n"
                "echo '.address_size 64'\n"
            )
            fake_hemax.chmod(fake_hemax.stat().st_mode | stat.S_IXUSR)
            fake_ptxas = work / "fake_ptxas.sh"
            fake_ptxas.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "cat <<'EOF' >&2\n"
                + CLEAN_PTXAS
                + "EOF\n"
            )
            fake_ptxas.chmod(fake_ptxas.stat().st_mode | stat.S_IXUSR)

            cmd = spills.build_ptxas_command(ptx_file, work / "out.cubin", "sm_90", "ptxas")
            self.assertEqual(cmd[0:3], ["ptxas", "-v", "-arch=sm_90"])

            ok = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/checks/check_cuda_spills.py"),
                    "--check-spills",
                    "--ptx-file",
                    str(ptx_file),
                    "--ptxas",
                    str(fake_ptxas),
                    "--json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(json.loads(ok.stdout)["ok"])

            env = dict(os.environ, PTXAS=str(fake_ptxas))
            sh_ok = subprocess.run(
                [
                    str(ROOT / "scripts/checks/check_kernels.sh"),
                    "--check-spills",
                    "--ptx",
                    "all",
                    "--arch",
                    "sm_90",
                    "--hemax",
                    str(fake_hemax),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(sh_ok.returncode, 0, sh_ok.stderr)

            fake_ptxas.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "cat <<'EOF' >&2\n"
                + SPILLING_PTXAS
                + "EOF\n"
            )
            sh_bad = subprocess.run(
                [
                    str(ROOT / "scripts/checks/check_kernels.sh"),
                    "--check-spills",
                    "--ptx",
                    "gate",
                    "--hemax",
                    str(fake_hemax),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(sh_bad.returncode, 1)
            self.assertIn("SPILL GATE FAILED", sh_bad.stderr)


if __name__ == "__main__":
    unittest.main()
