"""Compile Hemax CUDA FFI kernels (`nvcc`) or Blood PTX (`ptxas -v`) and gate register spills."""

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class KernelTarget:
    name: str
    source: str
    opt_level: str
    extra_flags: tuple[str, ...] = ()


TARGETS: dict[str, KernelTarget] = {
    "experts": KernelTarget(
        name="experts",
        source="examples/kernels/experts.cu",
        opt_level="-O3",
        extra_flags=("--expt-relaxed-constexpr",),
    ),
    "embedding": KernelTarget(
        name="embedding",
        source="examples/kernels/embedding_cuda.cu",
        opt_level="-O3",
    ),
    "ffi-gate": KernelTarget(
        name="ffi-gate",
        source="examples/ffi/ffi_gate_cuda.cu",
        opt_level="-O2",
        extra_flags=("--expt-relaxed-constexpr",),
    ),
}


@dataclass
class KernelPtxasStats:
    name: str
    arch: str = ""
    stack_frame_bytes: int = 0
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    registers: int | None = None
    smem_bytes: int = 0


_ENTRY_RE = re.compile(
    r"ptxas\s+info\s*:\s*Compiling entry function\s+'([^']+)'\s+for\s+'([^']+)'"
)
_PROPS_RE = re.compile(r"ptxas\s+info\s*:\s*Function properties for\s+(.+?)\s*$")
_SPILL_RE = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_USED_RE = re.compile(r"ptxas\s+info\s*:\s*Used\s+(\d+)\s+registers\b")
_SMEM_RE = re.compile(r"(\d+)\s+bytes smem\b")
_WARN_SPILL_RE = re.compile(r"ptxas\s+warning\s*:\s*.*spill.*", re.IGNORECASE)


def parse_ptxas_log(text: str) -> tuple[list[KernelPtxasStats], list[str]]:
    """Extract per-function stack frame, spill store/load, and register counts from ptxas output."""
    entries: list[KernelPtxasStats] = []
    warnings: list[str] = []
    current_entry: tuple[str, str] | None = None
    active: KernelPtxasStats | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _WARN_SPILL_RE.search(line):
            warnings.append(line)
            continue

        entry_match = _ENTRY_RE.search(line)
        if entry_match:
            current_entry = (entry_match.group(1), entry_match.group(2))
            active = None
            continue

        props_match = _PROPS_RE.search(line)
        if props_match:
            name = props_match.group(1).strip()
            arch = current_entry[1] if current_entry and current_entry[0] == name else ""
            active = KernelPtxasStats(name=name, arch=arch)
            entries.append(active)
            continue

        spill_match = _SPILL_RE.search(line)
        if spill_match:
            if active is None:
                name = current_entry[0] if current_entry else "<unknown>"
                arch = current_entry[1] if current_entry else ""
                active = KernelPtxasStats(name=name, arch=arch)
                entries.append(active)
            active.stack_frame_bytes = int(spill_match.group(1))
            active.spill_stores_bytes = int(spill_match.group(2))
            active.spill_loads_bytes = int(spill_match.group(3))
            continue

        used_match = _USED_RE.search(line)
        if used_match and active is not None:
            active.registers = int(used_match.group(1))
            smem_match = _SMEM_RE.search(line)
            if smem_match:
                active.smem_bytes = int(smem_match.group(1))

    return entries, warnings


def find_spill_violations(
    kernels: list[KernelPtxasStats], warnings: list[str]
) -> list[str]:
    """Return failure messages when ptxas output is empty or reports any stack frame or spills."""
    violations: list[str] = []
    if not kernels:
        violations.append(
            "no ptxas function records found; verify nvcc ran with --ptxas-options=-v"
        )
    for k in kernels:
        if (
            k.stack_frame_bytes > 0
            or k.spill_stores_bytes > 0
            or k.spill_loads_bytes > 0
        ):
            arch_suffix = f" ({k.arch})" if k.arch else ""
            violations.append(
                f"{k.name}{arch_suffix}: {k.stack_frame_bytes} bytes stack frame, "
                f"{k.spill_stores_bytes} bytes spill stores, "
                f"{k.spill_loads_bytes} bytes spill loads"
            )
    for warning in warnings:
        violations.append(f"ptxas warning: {warning}")
    return violations


PTX_SUITES: tuple[str, ...] = ("demo", "gate", "embedding", "embedding-bf16", "all")


def build_ptxas_command(
    ptx_path: Path,
    output: Path,
    arch: str,
    ptxas: str,
) -> list[str]:
    return [
        ptxas,
        "-v",
        f"-arch={arch}",
        str(ptx_path),
        "-o",
        str(output),
    ]


def assemble_ptx_and_inspect(
    name: str,
    source_label: str,
    ptx_source: str,
    arch: str,
    ptxas: str,
) -> dict:
    with TemporaryDirectory() as tmp:
        ptx_path = Path(tmp) / f"{name}.ptx"
        out_path = Path(tmp) / f"{name}.cubin"
        ptx_path.write_text(ptx_source)
        cmd = build_ptxas_command(
            ptx_path=ptx_path,
            output=out_path,
            arch=arch,
            ptxas=ptxas,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        combined = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode != 0:
            raise RuntimeError(
                f"ptxas failed for {name} ({source_label}, {arch}):\n{combined.strip()}"
            )
        kernels, warnings = parse_ptxas_log(combined)
        violations = find_spill_violations(kernels, warnings)
        return {
            "target": name,
            "source": source_label,
            "arch": arch,
            "command": cmd,
            "kernels": [asdict(k) for k in kernels],
            "warnings": warnings,
            "violations": violations,
            "ok": len(violations) == 0,
        }


def emit_ptx_suite(hemax: Path, arch: str, suite: str) -> str:
    if suite not in PTX_SUITES:
        known = ", ".join(PTX_SUITES)
        raise ValueError(f"unknown PTX suite {suite!r}; expected one of: {known}")
    proc = subprocess.run(
        [str(hemax), "emit", "ptx", arch, suite],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"hemax emit ptx {arch} {suite} failed:\n{proc.stderr.strip()}"
        )
    return proc.stdout


def build_nvcc_command(
    source: Path,
    include_dir: Path,
    output: Path,
    arch: str,
    opt_level: str,
    nvcc: str,
    extra_flags: tuple[str, ...] = (),
) -> list[str]:
    return [
        nvcc,
        opt_level,
        "-std=c++17",
        *extra_flags,
        f"-arch={arch}",
        "--ptxas-options=-v",
        "--shared",
        "-Xcompiler=-fPIC",
        f"-I{include_dir}",
        str(source),
        "-o",
        str(output),
    ]


def resolve_targets(
    target_names: list[str], source: Path | None
) -> list[tuple[str, Path, str, tuple[str, ...]]]:
    if source is not None:
        return [(source.stem, source.resolve(), "-O3", ("--expt-relaxed-constexpr",))]
    if not target_names or "all" in target_names:
        selected = list(TARGETS.values())
    else:
        selected = []
        for name in target_names:
            if name not in TARGETS:
                known = ", ".join([*TARGETS.keys(), "all"])
                raise ValueError(f"unknown target {name!r}; expected one of: {known}")
            selected.append(TARGETS[name])
    return [
        (t.name, ROOT / t.source, t.opt_level, t.extra_flags) for t in selected
    ]


def compile_and_inspect(
    name: str,
    source: Path,
    include_dir: Path,
    arch: str,
    opt_level: str,
    nvcc: str,
    extra_flags: tuple[str, ...],
    output: Path | None,
) -> dict:
    with TemporaryDirectory() as tmp:
        out_path = output if output is not None else Path(tmp) / f"{name}.so"
        cmd = build_nvcc_command(
            source=source,
            include_dir=include_dir,
            output=out_path,
            arch=arch,
            opt_level=opt_level,
            nvcc=nvcc,
            extra_flags=extra_flags,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        combined = f"{proc.stdout}\n{proc.stderr}"
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc failed for {name} ({source}):\n{combined.strip()}"
            )
        kernels, warnings = parse_ptxas_log(combined)
        violations = find_spill_violations(kernels, warnings)
        return {
            "target": name,
            "source": str(source),
            "arch": arch,
            "command": cmd,
            "kernels": [asdict(k) for k in kernels],
            "warnings": warnings,
            "violations": violations,
            "ok": len(violations) == 0,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-spills",
        action="store_true",
        help="fail if any kernel reports nonzero stack frame or spill stores/loads",
    )
    parser.add_argument(
        "--parse-log",
        type=Path,
        help="inspect a captured nvcc --ptxas-options=-v log instead of running nvcc",
    )
    parser.add_argument(
        "--include",
        type=Path,
        help="XLA FFI header directory containing xla/ffi/api/ffi.h",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        help="named kernel target (experts, embedding, ffi-gate, all); repeatable",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="explicit .cu source file to compile instead of named targets",
    )
    parser.add_argument(
        "--ptx-suite",
        action="append",
        default=[],
        help="Blood PTX suite to emit and inspect via ptxas -v (demo, gate, embedding, embedding-bf16, all); repeatable",
    )
    parser.add_argument(
        "--ptx-file",
        action="append",
        type=Path,
        default=[],
        help="PTX file to inspect directly via ptxas -v (no nvcc or XLA headers needed); repeatable",
    )
    parser.add_argument(
        "--ptxas",
        default=os.environ.get("PTXAS", "ptxas"),
        help="ptxas assembler path (default: $PTXAS or ptxas)",
    )
    parser.add_argument(
        "--hemax",
        type=Path,
        default=ROOT / "hemax",
        help="hemax binary path for --ptx-suite (default: ./hemax)",
    )
    parser.add_argument("--arch", default="sm_90", help="CUDA architecture (default: sm_90)")
    parser.add_argument(
        "--nvcc",
        default=os.environ.get("NVCC", "nvcc"),
        help="nvcc compiler path (default: $NVCC or nvcc)",
    )
    parser.add_argument(
        "--extra-flag",
        action="append",
        default=[],
        help="extra flag forwarded to nvcc (repeatable)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output shared library path (valid only for a single target)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    args = parser.parse_args(argv)

    if args.parse_log is not None:
        text = args.parse_log.read_text()
        kernels, warnings = parse_ptxas_log(text)
        violations = find_spill_violations(kernels, warnings)
        report = {
            "source": str(args.parse_log),
            "kernels": [asdict(k) for k in kernels],
            "warnings": warnings,
            "violations": violations,
            "ok": len(violations) == 0,
        }
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for k in kernels:
                regs = f" regs={k.registers}" if k.registers is not None else ""
                print(
                    f"{k.name}: stack={k.stack_frame_bytes}B "
                    f"spill_stores={k.spill_stores_bytes}B "
                    f"spill_loads={k.spill_loads_bytes}B{regs}"
                )
            for v in violations:
                print(f"SPILL GATE FAILED: {v}", file=sys.stderr)
        return 1 if (args.check_spills and violations) else 0

    if args.ptx_suite or args.ptx_file:
        results = []
        any_violations = False
        for suite in args.ptx_suite:
            ptx_source = emit_ptx_suite(args.hemax.resolve(strict=True), args.arch, suite)
            res = assemble_ptx_and_inspect(
                name=f"ptx:{suite}",
                source_label=f"hemax emit ptx {args.arch} {suite}",
                ptx_source=ptx_source,
                arch=args.arch,
                ptxas=args.ptxas,
            )
            results.append(res)
            if res["violations"]:
                any_violations = True
        for ptx_file in args.ptx_file:
            resolved = ptx_file.resolve(strict=True)
            res = assemble_ptx_and_inspect(
                name=resolved.stem,
                source_label=str(resolved),
                ptx_source=resolved.read_text(),
                arch=args.arch,
                ptxas=args.ptxas,
            )
            results.append(res)
            if res["violations"]:
                any_violations = True
        if args.json:
            print(json.dumps({"ok": not any_violations, "targets": results}, indent=2))
        else:
            for res in results:
                print(f"[{res['target']}] {res['source']} ({res['arch']}): {len(res['kernels'])} kernels")
                for k in res["kernels"]:
                    regs = f" regs={k['registers']}" if k["registers"] is not None else ""
                    print(
                        f"  {k['name']}: stack={k['stack_frame_bytes']}B "
                        f"spill_stores={k['spill_stores_bytes']}B "
                        f"spill_loads={k['spill_loads_bytes']}B{regs}"
                    )
                for v in res["violations"]:
                    print(f"SPILL GATE FAILED [{res['target']}]: {v}", file=sys.stderr)
        return 1 if (args.check_spills and any_violations) else 0

    if args.include is None:
        parser.error("--include XLA_INCLUDE_DIR is required unless --parse-log, --ptx-suite, or --ptx-file is set")
    include_dir = args.include.resolve(strict=True)
    targets = resolve_targets(args.target, args.source)
    if args.output is not None and len(targets) != 1:
        parser.error("--output can only be set when compiling a single target")

    results = []
    any_violations = False
    for name, src, opt_level, target_flags in targets:
        merged_flags = (*target_flags, *args.extra_flag)
        result = compile_and_inspect(
            name=name,
            source=src,
            include_dir=include_dir,
            arch=args.arch,
            opt_level=opt_level,
            nvcc=args.nvcc,
            extra_flags=merged_flags,
            output=args.output,
        )
        results.append(result)
        if result["violations"]:
            any_violations = True

    if args.json:
        print(json.dumps({"ok": not any_violations, "targets": results}, indent=2))
    else:
        for res in results:
            print(f"[{res['target']}] {res['source']} ({res['arch']}): {len(res['kernels'])} kernels")
            for k in res["kernels"]:
                regs = f" regs={k['registers']}" if k["registers"] is not None else ""
                print(
                    f"  {k['name']}: stack={k['stack_frame_bytes']}B "
                    f"spill_stores={k['spill_stores_bytes']}B "
                    f"spill_loads={k['spill_loads_bytes']}B{regs}"
                )
            for v in res["violations"]:
                print(f"SPILL GATE FAILED [{res['target']}]: {v}", file=sys.stderr)

    return 1 if (args.check_spills and any_violations) else 0


if __name__ == "__main__":
    raise SystemExit(main())
