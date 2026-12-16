#!/usr/bin/env python
"""Nsight Compute capture and normalization.

Runs benchmark_kernel_profile under `ncu -k regex:<kernel> --set <set>`,
imports the report with `ncu --import <rep> --page raw --csv` and
`--page source --csv`, and writes reports/ncu_<kernel>.json.

Exit codes: 0 ok, 2 ncu missing, 3 capture or parse failed.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def _capture_stdout(cmd: Sequence[str], timeout: float) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def kernel_regex(backend: str, kernel: str, shape: str, name_prefix: str) -> str:
    """Return the ncu --kernel-name regex for a harness kernel."""
    base = f"{name_prefix}{kernel}"
    if shape:
        base += f"_{shape}"
    if backend == "cuda":
        # CUDA entries are luisa_kernel_<shader_name>_<16 hex hash>, while init
        # kernels append _init before the hash; anchoring the shader name avoids
        # selecting the init kernel.
        return rf"^luisa_kernel_{re.escape(base)}_[0-9a-f]+$"
    if backend in ("vk", "dx"):
        # Vulkan labels and DX PSO labels are the deterministic shader name.
        return rf"^{re.escape(base)}$"
    return re.escape(kernel)


def _parse_ncu_target(
    exe: Path,
    backend: str,
    kernel: str,
    shape: str,
    name_prefix: str,
) -> Tuple[str, str]:
    chosen_shape = shape
    if not chosen_shape:
        variants = common.find_benchmark_variants(exe)
        entry = variants.get(kernel)
        if entry is None:
            # First invocation can be slow on a cold binary/loader; retry once
            # before falling back to a shape-less regex that selects nothing.
            variants = common.find_benchmark_variants(exe, timeout=30.0)
            entry = variants.get(kernel)
        if entry:
            chosen_shape = str(entry.get("shape") or "")
    regex = kernel_regex(backend, kernel, chosen_shape, name_prefix)
    return chosen_shape, regex


def capture(
    *,
    ncu: Path,
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    shape: str = "",
    set_name: str = "detailed",
    launch_count: int = 1,
    iterations: int = 1,
    warmup: int = 0,
    batch: int = 1,
    profile_scope: bool = False,
    name_prefix: str = common.DEFAULT_NAME_PREFIX,
    timeout: float = 600.0,
    extra_ncu_args: Optional[Sequence[str]] = None,
) -> Tuple[int, Dict[str, Any]]:
    log_path = run_dir / "run.log"
    chosen_shape, regex = _parse_ncu_target(exe, backend, kernel, shape, name_prefix)

    # If the benchmark previously ran in this run directory, its manifest can
    # give us the exact symbol; otherwise the regex is derived from --list.
    manifest_records = common.load_manifest(run_dir / "shaders.jsonl")
    rec = common.select_manifest_entry(manifest_records, kernel) if manifest_records else None
    ncu_regex = regex
    pattern = regex.strip("^$")
    if rec and rec.get("symbol"):
        symbol = str(rec["symbol"])
        # Only use the exact symbol when it agrees with the requested kernel
        # shape; otherwise keep the deterministic regex.
        if kernel in symbol and (not chosen_shape or chosen_shape in symbol):
            ncu_regex = "^" + re.escape(symbol) + "$"

    report_stem = run_dir / "captures" / f"ncu_{common.safe_slug(kernel)}"
    command: List[str] = [
        str(ncu), "--target-processes", "all",
        "-k", f"regex:{ncu_regex}",
        "-c", str(launch_count),
        "--set", set_name,
        "-f", "-o", str(report_stem),
    ]
    if profile_scope:
        command += ["--profile-from-start", "off"]
    if extra_ncu_args:
        command += [str(a) for a in extra_ncu_args]
    command += [
        str(exe), backend, "--kernel", kernel,
    ]
    if chosen_shape:
        command += ["--shape", chosen_shape]
    command += [
        "--iterations", str(iterations),
        "--warmup", str(warmup),
        "--batch", str(batch),
        "--name-prefix", name_prefix,
        "--json", str(run_dir / "benchmark.json"),
        "--stats-dir", str(run_dir / "stats"),
        "--artifact-dir", str(run_dir / "artifacts"),
    ]
    if profile_scope:
        command.append("--profile-scope")

    env = common.benchmark_env(run_dir, backend=backend,
                               frame_boundary=False)
    result = common.run_logged(command, env=env, timeout=timeout, log_path=log_path)
    common.copy_manifest(run_dir)
    if not result.ok:
        return common.report_exit_code(result), {
            "error": "ncu capture failed",
            "ncu_command": command,
            "ncu_returncode": result.returncode,
            "output_tail": result.last_lines(25),
        }

    candidates: List[Path] = []
    for suffix in (".ncu-rep", ".ncu-repz"):
        candidate = Path(str(report_stem) + suffix)
        if candidate.is_file():
            candidates.append(candidate)
    if not candidates:
        candidates = sorted((run_dir / "captures").glob(f"ncu_{common.safe_slug(kernel)}*"))
    if not candidates:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "ncu produced no report file",
            "expected_stem": str(report_stem),
            "output_tail": result.last_lines(25),
        }
    ncu_report = candidates[0]

    raw_csv_path = run_dir / "reports" / f"ncu_{common.safe_slug(kernel)}_raw.csv"
    source_csv_path = run_dir / "reports" / f"ncu_{common.safe_slug(kernel)}_source.csv"
    rc_raw, raw_text, raw_err = _capture_stdout(
        [str(ncu), "--import", str(ncu_report), "--page", "raw", "--csv"], timeout)
    raw_csv_path.write_text(raw_text, encoding="utf-8", newline="\n")
    if raw_err.strip():
        common.append_log(log_path, "[ncu import raw stderr]", raw_err)
    rc_src, src_text, src_err = _capture_stdout(
        [str(ncu), "--import", str(ncu_report), "--page", "source", "--csv"], timeout)
    source_csv_path.write_text(src_text, encoding="utf-8", newline="\n")
    if src_err.strip():
        common.append_log(log_path, "[ncu import source stderr]", src_err)
    if rc_raw != 0 or not raw_text.strip():
        return common.EXIT_CAPTURE_FAILED, {
            "error": "ncu raw CSV import failed",
            "returncode": rc_raw,
            "stderr": raw_err[-2000:],
        }

    rows = common.parse_ncu_raw_csv(raw_text)
    if not rows:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "ncu raw CSV contained no metric rows",
            "raw_csv": str(raw_csv_path),
        }
    # Prefer the row whose kernel name corresponds to the requested symbol.
    target = (str(rec.get("symbol")) if rec and rec.get("symbol") else kernel).lower()
    matching = [r for r in rows if target and target in str(r.get("Kernel Name", "")).lower()]
    selected_rows = matching if matching else rows
    source_text = src_text if rc_src == 0 else ""
    report = common.normalize_ncu_report(
        selected_rows,
        kernel=target or kernel,
        source_text=source_text,
        raw_csv_path=str(raw_csv_path),
        source_csv_path=str(source_csv_path),
        ncu_report_path=str(ncu_report),
    )
    report["backend"] = backend
    report["requested_kernel"] = kernel
    report["ncu_set"] = set_name
    report["profile_scope"] = profile_scope
    report["kernel_regex"] = ncu_regex
    if len(rows) > 1:
        report["raw_row_count"] = len(rows)
    report_path = run_dir / "reports" / f"ncu_{common.safe_slug(kernel)}.json"
    common.write_json(report_path, report)
    return common.EXIT_OK, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--set", dest="set_name", default="detailed",
                        choices=["basic", "detailed", "full", "roofline"],
                        help="Nsight Compute section set (default: detailed)")
    parser.add_argument("--launch-count", type=int, default=1,
                        help="number of kernel launches to profile (default 1)")
    parser.add_argument("--profile-scope", action="store_true",
                        help="run benchmark with --profile-scope and ncu --profile-from-start off")
    parser.add_argument("--analyze", action="store_true",
                        help="run analyze_bottleneck.py over this run directory after capture")
    parser.add_argument("--ncu-arg", action="append", default=[],
                        help="extra argument passed verbatim to ncu (repeatable)")
    args = parser.parse_args(argv)

    ncu = common.require_tool("ncu")
    if ncu is None:
        return common.EXIT_TOOL_MISSING
    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print("error: benchmark_kernel_profile executable not found", file=sys.stderr)
        return common.EXIT_TOOL_MISSING

    run_dir = common.prepare_run_dir(args)
    invocation = ["capture_ncu.py"] + sys.argv[1:]
    common.write_run_metadata(run_dir, args.backend, args.kernel, invocation)

    rc, payload = capture(
        ncu=ncu, exe=exe, backend=args.backend, kernel=args.kernel,
        run_dir=run_dir, shape=args.shape, set_name=args.set_name,
        launch_count=args.launch_count, iterations=args.iterations,
        warmup=args.warmup, batch=args.batch,
        profile_scope=args.profile_scope, name_prefix=args.name_prefix,
        timeout=args.timeout, extra_ncu_args=args.ncu_arg,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'ncu capture failed')}", file=sys.stderr)
        print(payload.get("output_tail") or payload.get("stderr") or "", file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc

    print(f"Kernel: {payload.get('kernel_name')}")
    print(f"  SOL SM: {common.format_number(payload.get('sol_sm_pct'))}%  "
          f"SOL memory: {common.format_number(payload.get('sol_memory_pct'))}%  "
          f"occupancy: {common.format_number(payload.get('occupancy_pct'))}%")
    print(f"  registers/thread: {payload.get('registers_per_thread')}  "
          f"shared/block: {payload.get('shared_mem_per_block_bytes')} B")
    top_stalls = list((payload.get("stalls") or {}).items())[:5]
    if top_stalls:
        print("  top stalls: " + ", ".join(f"{k}={v:.1f}%" for k, v in top_stalls))
    report_path = run_dir / "reports" / f"ncu_{common.safe_slug(args.kernel)}.json"
    print(f"Normalized report: {report_path}")
    if args.json_path:
        common.write_json(Path(args.json_path).expanduser(), payload)

    if args.analyze:
        import analyze_bottleneck
        analysis = analyze_bottleneck.analyze_run_dir(run_dir, kernel=args.kernel)
        print(f"Bottleneck report: {analysis.get('markdown_path')}")
        for hypothesis in analysis.get("hypotheses", [])[:3]:
            print(f"  #{hypothesis.get('rank')} {hypothesis.get('label')} "
                  f"(confidence {hypothesis.get('confidence')})")
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
