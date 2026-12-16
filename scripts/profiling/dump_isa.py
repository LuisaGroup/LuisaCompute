#!/usr/bin/env python
"""Offline ISA / disassembly from shaders.jsonl artifacts.

Inputs: a shader manifest (shaders.jsonl), a kernel selector, and optionally
--gpu NAME or --arch sm_XX (or gfxXXXX for AMD).

* cuda: PTX -> ptxas -arch=<sm> -> nvdisasm -g -c (plus cuobjdump -sass)
* vk:   .spv -> spirv-dis
* dx:   manifest disassembly_path (.dump.ll) or dxc -dumpbin <dxil>
* AMD:  optional --tool rga (best-effort; RGA flags are host/SDK dependent)

Emits reports/isa_<kernel>.json with opcode histogram, register/spill info,
branch count and raw disassembly path.

Exit codes: 0 ok, 2 required tool missing, 3 input/compile/disassembly failed.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


# ---------------------------------------------------------------------------
# Pure disassembly parsers (unit-tested with fixture text)
# ---------------------------------------------------------------------------

def parse_sass_text(text: str) -> Dict[str, Any]:
    """Parse nvdisasm / cuobjdump SASS text into opcode and register facts."""
    histogram: Counter = Counter()
    registers_per_thread: Optional[int] = None
    instructions = 0
    branches = 0
    spills = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match_regs = re.search(r"SHI_REGISTERS\s*=\s*(\d+)", line)
        if match_regs:
            registers_per_thread = int(match_regs.group(1))
        # nvdisasm instruction lines: /*0000*/ [@pred] OPCODE operands ;
        match = re.match(r"/\*[0-9a-fA-F]+\*/\s*(.*?);?\s*$", line)
        if not match:
            continue
        body = match.group(1).strip()
        if not body:
            continue
        # Some cuobjdump lines carry a second address/encoding column; strip
        # the optional predicate and pick the first opcode token.
        tokens = body.split()
        if not tokens:
            continue
        if tokens[0].startswith("@"):
            tokens = tokens[1:]
            if not tokens:
                continue
        opcode = tokens[0].strip().upper()
        # Drop trailing punctuation from the opcode.
        opcode = re.sub(r"[^A-Z0-9_.]", "", opcode)
        if not opcode:
            continue
        instructions += 1
        histogram[opcode] += 1
        if opcode.startswith(("BRA", "BRX", "JMP", "JMX", "CALL", "RET")):
            branches += 1
        if opcode.startswith(("STL", "LDL")) or "SPILL" in opcode:
            spills += 1
    return {
        "instructions": instructions,
        "opcode_histogram": dict(histogram.most_common()),
        "branches": branches,
        "spills": spills,
        "registers_per_thread": registers_per_thread,
    }


def parse_spirv_disassembly(text: str) -> Dict[str, Any]:
    """Parse spirv-dis text into an opcode histogram."""
    histogram: Counter = Counter()
    instructions = 0
    branches = 0
    opcode_re = re.compile(r"\b(Op[A-Za-z0-9_]+)\b")
    branch_ops = {"OpBranch", "OpBranchConditional", "OpSwitch"}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        # Strip trailing comments.
        line = line.split(";", 1)[0].strip()
        if not line:
            continue
        match = opcode_re.search(line)
        if not match:
            continue
        opcode = match.group(1)
        instructions += 1
        histogram[opcode] += 1
        if opcode in branch_ops:
            branches += 1
    return {
        "instructions": instructions,
        "opcode_histogram": dict(histogram.most_common()),
        "branches": branches,
        "spills": 0,
        "registers_per_thread": None,
    }


def parse_dxil_disassembly(text: str) -> Dict[str, Any]:
    """Parse DXIL/LLVM disassembly text into an opcode histogram."""
    histogram: Counter = Counter()
    instructions = 0
    branches = 0
    ignored = {
        "target", "source_filename", "define", "declare", "attributes",
        "module", "global", "type", "metadata", "uselistorder",
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";") or line.startswith("!"):
            continue
        line = line.split(";", 1)[0].strip()
        if not line or line.endswith(":"):
            continue
        opcode = ""
        if "=" in line and line.lstrip().startswith("%"):
            rhs = line.split("=", 1)[1].strip()
            tokens = rhs.split()
            if not tokens:
                continue
            opcode = tokens[0]
            if opcode == "tail":
                opcode = tokens[1] if len(tokens) > 1 else opcode
        else:
            tokens = line.split()
            if not tokens:
                continue
            opcode = tokens[0]
        if opcode in ignored or opcode.startswith("define ") or opcode.startswith("@"):
            continue
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", opcode):
            continue
        instructions += 1
        histogram[opcode] += 1
        if opcode in ("br", "switch", "indirectbr", "callbr"):
            branches += 1
    return {
        "instructions": instructions,
        "opcode_histogram": dict(histogram.most_common()),
        "branches": branches,
        "spills": 0,
        "registers_per_thread": None,
    }


def parse_opcode_histogram(text: str, backend: str) -> Dict[str, Any]:
    if backend == "cuda":
        return parse_sass_text(text)
    if backend == "vk":
        return parse_spirv_disassembly(text)
    if backend == "dx":
        return parse_dxil_disassembly(text)
    return {
        "instructions": 0, "opcode_histogram": {}, "branches": 0,
        "spills": 0, "registers_per_thread": None,
    }


# ---------------------------------------------------------------------------
# Backend disassembly runners
# ---------------------------------------------------------------------------

def resolve_cuda_arch(gpu: str, arch: str) -> str:
    if arch:
        return common.normalize_arch(arch)
    if gpu:
        mapped = common.infer_nvidia_arch(gpu)
        if mapped:
            return mapped
    detected = common.detect_nvidia_compute_capability()
    if detected:
        return detected
    return ""


def _write_raw_text(
    raw_path: Path,
    text: str,
    run_dir: Optional[Path],
) -> str:
    common.ensure_dir(raw_path.parent)
    raw_path.write_text(text, encoding="utf-8", newline="\n")
    if run_dir is not None:
        try:
            return str(raw_path.resolve().relative_to(Path(run_dir).resolve())).replace("\\", "/")
        except ValueError:
            pass
    return str(raw_path)


def _run_tool_checked(
    tool: Path,
    args: Sequence[str],
    *,
    log_path: Optional[Path],
    timeout: float,
    missing_code: int = common.EXIT_CAPTURE_FAILED,
) -> Tuple[int, str]:
    result = common.run_logged([str(tool)] + [str(a) for a in args],
                               timeout=timeout, log_path=log_path)
    if not result.ok:
        return missing_code, result.output
    return common.EXIT_OK, result.output


def _build_report(
    *,
    kernel: str,
    backend: str,
    artifact_format: str,
    tool: str,
    artifact_path: Path,
    raw_text_path: str,
    parsed: Dict[str, Any],
    arch: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "schema": common.SCHEMA_VERSION,
        "kernel": kernel,
        "backend": backend,
        "format": artifact_format,
        "tool": tool,
        "arch": arch,
        "artifact_path": str(artifact_path),
        "raw_text_path": raw_text_path,
        "instructions": parsed.get("instructions", 0),
        "opcode_histogram": parsed.get("opcode_histogram", {}),
        "registers": {
            "vgpr": None,
            "sgpr": None,
            "registers_per_thread": parsed.get("registers_per_thread"),
            "spills": parsed.get("spills", 0),
        },
        "branches": parsed.get("branches", 0),
        "spills": parsed.get("spills", 0),
    }
    if extra:
        report.update(extra)
    return report


def dump_entry(
    *,
    manifest_path: Path,
    record: Dict[str, Any],
    kernel: str,
    gpu: str,
    arch: str,
    requested_tool: str,
    run_dir: Optional[Path],
    output_json: Optional[Path],
    raw_dir: Optional[Path],
    timeout: float = 120.0,
    log_path: Optional[Path] = None,
) -> Tuple[int, Dict[str, Any]]:
    backend = str(record.get("backend") or "").lower()
    artifact_format = str(record.get("artifact_format") or "").lower()
    artifact = common.manifest_artifact_path(record, manifest_path)
    if backend == "cuda" or artifact_format == "ptx":
        backend = "cuda"
    elif backend == "vk" or artifact_format == "spv":
        backend = "vk"
    elif backend == "dx" or artifact_format in ("dxil", "ll"):
        backend = "dx"
    if artifact is None:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "manifest artifact_path does not exist",
            "artifact_path": record.get("artifact_path", ""),
            "manifest": str(manifest_path),
        }

    if raw_dir is None:
        if run_dir is not None:
            raw_dir = Path(run_dir) / "artifacts"
        elif output_json is not None:
            raw_dir = output_json.expanduser().resolve().parent
        else:
            raw_dir = manifest_path.resolve().parent
    common.ensure_dir(raw_dir)
    base_stem = common.safe_slug(kernel)

    try:
        if requested_tool == "rga":
            return _dump_rga(
                kernel=kernel, backend=backend, artifact_format=artifact_format,
                artifact=artifact, raw_dir=raw_dir, run_dir=run_dir,
                output_json=output_json, timeout=timeout, log_path=log_path,
                arch=arch, gpu=gpu,
            )
        if backend == "cuda":
            return _dump_cuda(
                kernel=kernel, record=record, artifact=artifact, gpu=gpu,
                arch=arch, requested_tool=requested_tool, raw_dir=raw_dir,
                run_dir=run_dir, output_json=output_json, timeout=timeout,
                log_path=log_path, base_stem=base_stem,
            )
        if backend == "vk":
            return _dump_vk(
                kernel=kernel, record=record, artifact=artifact,
                requested_tool=requested_tool, raw_dir=raw_dir, run_dir=run_dir,
                output_json=output_json, timeout=timeout, log_path=log_path,
                base_stem=base_stem,
            )
        if backend == "dx":
            return _dump_dx(
                kernel=kernel, record=record, manifest_path=manifest_path,
                artifact=artifact, requested_tool=requested_tool,
                raw_dir=raw_dir, run_dir=run_dir, output_json=output_json,
                timeout=timeout, log_path=log_path, base_stem=base_stem,
            )
        return common.EXIT_CAPTURE_FAILED, {
            "error": f"unsupported backend/format: {backend}/{artifact_format}",
        }
    except OSError as exc:
        return common.EXIT_CAPTURE_FAILED, {"error": f"ISA analysis I/O failed: {exc}"}


def _emit_report(
    report: Dict[str, Any],
    output_json: Optional[Path],
    run_dir: Optional[Path],
    kernel: str,
) -> Tuple[int, Dict[str, Any]]:
    if output_json is not None:
        path = output_json.expanduser()
    elif run_dir is not None:
        path = Path(run_dir) / "reports" / f"isa_{common.safe_slug(kernel)}.json"
    else:
        path = Path.cwd() / f"isa_{common.safe_slug(kernel)}.json"
    common.write_json(path, report)
    report["json_path"] = str(path)
    return common.EXIT_OK, report


def _dump_cuda(
    *, kernel: str, record: Dict[str, Any], artifact: Path, gpu: str, arch: str,
    requested_tool: str, raw_dir: Path, run_dir: Optional[Path],
    output_json: Optional[Path], timeout: float, log_path: Optional[Path],
    base_stem: str,
) -> Tuple[int, Dict[str, Any]]:
    if requested_tool not in ("auto", "nvdisasm", "ptxas"):
        return common.EXIT_TOOL_MISSING, {
            "error": f"tool '{requested_tool}' is not applicable to a CUDA PTX artifact",
        }
    ptxas = common.find_tool("ptxas")
    nvdisasm = common.find_tool("nvdisasm")
    if ptxas is None or nvdisasm is None:
        missing = "ptxas" if ptxas is None else "nvdisasm"
        return common.EXIT_TOOL_MISSING, {
            "error": f"required CUDA tool '{missing}' was not found",
        }
    target_arch = resolve_cuda_arch(gpu, arch)
    if not target_arch:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "cannot infer CUDA architecture; pass --arch sm_89 or --gpu \"RTX 4060\"",
        }
    cubin = raw_dir / f"isa_{base_stem}.cubin"
    rc, output = _run_tool_checked(
        ptxas, ["-arch=" + target_arch, str(artifact), "-o", str(cubin)],
        log_path=log_path, timeout=timeout,
    )
    if rc != common.EXIT_OK:
        return common.EXIT_CAPTURE_FAILED, {
            "error": f"ptxas failed for {target_arch}",
            "output_tail": "\n".join(output.splitlines()[-25:]),
        }
    rc, sass_text = _run_tool_checked(
        nvdisasm, ["-g", "-c", str(cubin)],
        log_path=log_path, timeout=timeout,
    )
    if rc != common.EXIT_OK:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "nvdisasm failed",
            "output_tail": "\n".join(sass_text.splitlines()[-25:]),
        }
    raw_path = raw_dir / f"isa_{base_stem}.sass"
    raw_rel = _write_raw_text(raw_path, sass_text, run_dir)
    parsed = parse_sass_text(sass_text)
    extra: Dict[str, Any] = {
        "cubin_path": str(cubin),
        "target_arch": target_arch,
    }
    cuobjdump = common.find_tool("cuobjdump")
    if cuobjdump is not None:
        rc_cu, cu_text = _run_tool_checked(
            cuobjdump, ["-sass", str(cubin)], log_path=log_path, timeout=timeout)
        if rc_cu == common.EXIT_OK and cu_text.strip():
            cu_path = raw_dir / f"isa_{base_stem}.cuobjdump.sass"
            _write_raw_text(cu_path, cu_text, run_dir)
            extra["cuobjdump_text_path"] = str(cu_path)
    report = _build_report(
        kernel=kernel, backend="cuda", artifact_format="ptx", tool="nvdisasm",
        artifact_path=artifact, raw_text_path=raw_rel, parsed=parsed,
        arch=target_arch, extra=extra,
    )
    return _emit_report(report, output_json, run_dir, kernel)


def _dump_vk(
    *, kernel: str, record: Dict[str, Any], artifact: Path, requested_tool: str,
    raw_dir: Path, run_dir: Optional[Path], output_json: Optional[Path],
    timeout: float, log_path: Optional[Path], base_stem: str,
) -> Tuple[int, Dict[str, Any]]:
    if requested_tool not in ("auto", "spirv-dis"):
        return common.EXIT_TOOL_MISSING, {
            "error": f"tool '{requested_tool}' is not applicable to a SPIR-V artifact",
        }
    spirv_dis = common.find_tool("spirv-dis")
    if spirv_dis is None:
        return common.EXIT_TOOL_MISSING, {"error": "required tool 'spirv-dis' was not found"}
    rc, text = _run_tool_checked(
        spirv_dis, [str(artifact)], log_path=log_path, timeout=timeout)
    if rc != common.EXIT_OK:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "spirv-dis failed",
            "output_tail": "\n".join(text.splitlines()[-25:]),
        }
    raw_path = raw_dir / f"isa_{base_stem}.spvasm"
    raw_rel = _write_raw_text(raw_path, text, run_dir)
    parsed = parse_spirv_disassembly(text)
    report = _build_report(
        kernel=kernel, backend="vk", artifact_format="spv", tool="spirv-dis",
        artifact_path=artifact, raw_text_path=raw_rel, parsed=parsed,
    )
    return _emit_report(report, output_json, run_dir, kernel)


def _dump_dx(
    *, kernel: str, record: Dict[str, Any], manifest_path: Path, artifact: Path,
    requested_tool: str, raw_dir: Path, run_dir: Optional[Path],
    output_json: Optional[Path], timeout: float, log_path: Optional[Path],
    base_stem: str,
) -> Tuple[int, Dict[str, Any]]:
    if requested_tool not in ("auto", "dxc"):
        return common.EXIT_TOOL_MISSING, {
            "error": f"tool '{requested_tool}' is not applicable to a DXIL artifact",
        }
    text = ""
    tool_used = "manifest-disassembly"
    disasm_raw = str(record.get("disassembly_path") or "")
    disasm_path = Path(disasm_raw).expanduser() if disasm_raw else None
    if disasm_path is not None and not disasm_path.is_file() and not disasm_path.is_absolute():
        candidate = manifest_path.resolve().parent / disasm_path
        if candidate.is_file():
            disasm_path = candidate
    if disasm_path is not None and disasm_path.is_file():
        text = disasm_path.read_text(encoding="utf-8", errors="replace")
    else:
        dxc = common.find_tool("dxc")
        if dxc is None:
            return common.EXIT_TOOL_MISSING, {
                "error": "manifest has no .dump.ll disassembly_path and dxc was not found",
            }
        rc, text = _run_tool_checked(
            dxc, ["-dumpbin", str(artifact)], log_path=log_path, timeout=timeout)
        if rc != common.EXIT_OK:
            return common.EXIT_CAPTURE_FAILED, {
                "error": "dxc -dumpbin failed",
                "output_tail": "\n".join(text.splitlines()[-25:]),
            }
        tool_used = "dxc"
    raw_path = raw_dir / f"isa_{base_stem}.dxil.ll"
    raw_rel = _write_raw_text(raw_path, text, run_dir)
    parsed = parse_dxil_disassembly(text)
    report = _build_report(
        kernel=kernel, backend="dx", artifact_format="dxil", tool=tool_used,
        artifact_path=artifact, raw_text_path=raw_rel, parsed=parsed,
        extra={"dxil_disassembly_source": str(disasm_path) if disasm_path is not None else ""},
    )
    return _emit_report(report, output_json, run_dir, kernel)


def _dump_rga(
    *, kernel: str, backend: str, artifact_format: str, artifact: Path,
    raw_dir: Path, run_dir: Optional[Path], output_json: Optional[Path],
    timeout: float, log_path: Optional[Path], arch: str, gpu: str,
) -> Tuple[int, Dict[str, Any]]:
    """Best-effort AMD RGA offline compile hook.

    RGA's command-line flags vary between releases; when only the GUI/offline
    analyzer is installed we return an explicit "not scriptable" failure rather
    than pretending the ISA was produced.
    """
    rga = common.find_tool("rga") or common.find_tool("RadeonGPUAnalyzer")
    if rga is None:
        return common.EXIT_TOOL_MISSING, {
            "error": "AMD RGA (rga.exe / RadeonGPUAnalyzer.exe) was not found",
        }
    version = common.probe_tool_version(rga, "rga")
    target = arch or ("gfx1100" if "amd" in (gpu or "").lower() or "radeon" in (gpu or "").lower() else "")
    if not target:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "RGA offline compile needs an AMD target architecture (--arch gfx1100 or --gpu Radeon...)",
            "rga_path": str(rga),
        }
    # Try the commonly documented offline syntax; succeed only when it really
    # emits ISA text.
    out_dir = raw_dir / f"rga_{common.safe_slug(kernel)}"
    common.ensure_dir(out_dir)
    cmd = [str(rga), "--offline", "--api", "auto", "--profile", target,
           "--source", str(artifact), "--output", str(out_dir)]
    result = common.run_logged(cmd, timeout=timeout, log_path=log_path)
    if not result.ok:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "RGA offline compile failed or its CLI syntax differs on this install",
            "rga_path": str(rga),
            "rga_version": version,
            "output_tail": result.last_lines(25),
        }
    candidates = sorted(out_dir.rglob("*.sass")) + sorted(out_dir.rglob("*.txt")) + \
        sorted(out_dir.rglob("*.asm"))
    if not candidates:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "RGA produced no textual ISA output",
            "rga_path": str(rga),
            "output_tail": result.last_lines(25),
        }
    text = candidates[0].read_text(encoding="utf-8", errors="replace")
    raw_path = raw_dir / f"isa_{common.safe_slug(kernel)}.rga.txt"
    raw_rel = _write_raw_text(raw_path, text, run_dir)
    parsed = parse_sass_text(text)
    report = _build_report(
        kernel=kernel, backend=backend or "amd", artifact_format=artifact_format,
        tool="rga", artifact_path=artifact, raw_text_path=raw_rel, parsed=parsed,
        arch=target,
        extra={"rga_path": str(rga), "rga_version": version},
    )
    return _emit_report(report, output_json, run_dir, kernel)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="path to shaders.jsonl")
    parser.add_argument("--kernel", required=True, help="kernel name/symbol selector")
    parser.add_argument("--gpu", default="", help="GPU marketing name, e.g. \"RTX 4060\"")
    parser.add_argument("--arch", default="", help="target architecture, e.g. sm_89 or gfx1100")
    parser.add_argument("--tool", default="auto",
                        choices=["auto", "nvdisasm", "ptxas", "spirv-dis", "dxc", "rga"],
                        help="force a backend disassembler tool")
    parser.add_argument("--run-dir", default="", help="profiling run directory (reports/ and artifacts/)")
    parser.add_argument("--json", dest="json_path", default="", help="normalized ISA JSON output path")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest).expanduser().resolve()
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return common.EXIT_CAPTURE_FAILED
    records = common.load_manifest(manifest_path)
    record = common.select_manifest_entry(records, args.kernel)
    if record is None:
        print(f"error: no manifest entry matches kernel '{args.kernel}' in {manifest_path}",
              file=sys.stderr)
        return common.EXIT_CAPTURE_FAILED

    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else None
    log_path = (run_dir / "run.log") if run_dir is not None else (manifest_path.parent / "dump_isa.log")
    output_json = Path(args.json_path).expanduser() if args.json_path else None
    rc, payload = dump_entry(
        manifest_path=manifest_path, record=record, kernel=args.kernel,
        gpu=args.gpu, arch=args.arch, requested_tool=args.tool,
        run_dir=run_dir, output_json=output_json, raw_dir=None,
        timeout=args.timeout, log_path=log_path,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'ISA analysis failed')}", file=sys.stderr)
        if payload.get("output_tail"):
            print(payload["output_tail"], file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc
    print(f"Kernel: {payload.get('kernel')}  backend={payload.get('backend')}  "
          f"format={payload.get('format')}  tool={payload.get('tool')}")
    print(f"  instructions={payload.get('instructions')}  branches={payload.get('branches')}  "
          f"spills={payload.get('spills')}  arch={payload.get('arch', '')}")
    top = list((payload.get("opcode_histogram") or {}).items())[:8]
    if top:
        print("  top opcodes: " + ", ".join(f"{k}={v}" for k, v in top))
    print(f"ISA JSON: {payload.get('json_path')}")
    print(f"Raw text: {payload.get('raw_text_path')}")
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())