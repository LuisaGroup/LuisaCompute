#!/usr/bin/env python
"""Nsight Systems timeline capture and minimal SQLite normalizer.

Runs benchmark_kernel_profile under `nsys profile --trace=<trace>`, exports the
report to SQLite with `nsys export --type sqlite`, and writes
reports/nsys_<kernel>.json (kernel sums, launch gaps, API overhead).

Deep .nsys-rep SQL is deferred to NVIDIA's own Nsight Systems skill.
Exit codes: 0 ok, 2 nsys missing, 3 capture or parse failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def capture(
    *,
    nsys: Path,
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    trace: str = "cuda,vulkan",
    shape: str = "",
    iterations: int = 1,
    warmup: int = 0,
    batch: int = 1,
    profile_scope: bool = False,
    name_prefix: str = common.DEFAULT_NAME_PREFIX,
    timeout: float = 600.0,
) -> tuple:
    log_path = run_dir / "run.log"
    stem = run_dir / "captures" / f"nsys_{common.safe_slug(kernel)}"
    report_stem = run_dir / "captures" / f"nsys_{common.safe_slug(kernel)}"

    command: List[str] = [
        str(nsys), "profile",
        f"--trace={trace}",
        "--output", str(report_stem),
        "--force-overwrite", "true",
    ]
    if profile_scope and backend == "cuda":
        command += ["--capture-range=cudaProfilerApi", "--capture-range-end=stop"]
    command += [str(exe), backend, "--kernel", kernel]
    if shape:
        command += ["--shape", shape]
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
    env = common.benchmark_env(run_dir, backend=backend)
    result = common.run_logged(command, env=env, timeout=timeout, log_path=log_path)
    common.copy_manifest(run_dir)
    if not result.ok:
        return common.report_exit_code(result), {
            "error": "nsys profile failed",
            "nsys_command": command,
            "nsys_returncode": result.returncode,
            "output_tail": result.last_lines(25),
        }

    rep_path = Path(str(report_stem) + ".nsys-rep")
    if not rep_path.is_file():
        matches = sorted((run_dir / "captures").glob(f"nsys_{common.safe_slug(kernel)}*.nsys-rep"))
        if matches:
            rep_path = matches[0]
    if not rep_path.is_file():
        return common.EXIT_CAPTURE_FAILED, {
            "error": "nsys produced no .nsys-rep file",
            "expected": str(rep_path),
            "output_tail": result.last_lines(25),
        }

    sqlite_path = run_dir / "reports" / f"nsys_{common.safe_slug(kernel)}.sqlite"
    export_result = common.run_logged(
        [
            str(nsys), "export", "--type", "sqlite",
            "--output", str(sqlite_path),
            "--force-overwrite", "true",
            str(rep_path),
        ],
        timeout=timeout,
        log_path=log_path,
    )
    if not export_result.ok or not sqlite_path.is_file():
        return common.EXIT_CAPTURE_FAILED, {
            "error": "nsys sqlite export failed",
            "returncode": export_result.returncode,
            "output_tail": export_result.last_lines(25),
        }

    try:
        report = common.parse_nsys_sqlite(sqlite_path, kernel=kernel)
    except Exception as exc:  # sqlite3 / schema mismatch must become exit 3
        return common.EXIT_CAPTURE_FAILED, {
            "error": f"nsys sqlite parse failed: {exc}",
            "sqlite": str(sqlite_path),
        }
    report["backend"] = backend
    report["requested_kernel"] = kernel
    report["nsys_report_path"] = str(rep_path)
    report["trace"] = trace
    report["profile_scope"] = profile_scope
    report_path = run_dir / "reports" / f"nsys_{common.safe_slug(kernel)}.json"
    common.write_json(report_path, report)
    return common.EXIT_OK, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--trace", default="cuda,vulkan",
                        help="nsys --trace value (default: cuda,vulkan)")
    parser.add_argument("--profile-scope", action="store_true",
                        help="use CUDA profiler API capture range with benchmark --profile-scope")
    parser.add_argument("--analyze", action="store_true",
                        help="run analyze_bottleneck.py after parsing")
    args = parser.parse_args(argv)

    nsys = common.require_tool("nsys")
    if nsys is None:
        return common.EXIT_TOOL_MISSING
    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print("error: benchmark_kernel_profile executable not found", file=sys.stderr)
        return common.EXIT_TOOL_MISSING

    run_dir = common.prepare_run_dir(args)
    common.write_run_metadata(run_dir, args.backend, args.kernel,
                              ["capture_nsys.py"] + sys.argv[1:])
    rc, payload = capture(
        nsys=nsys, exe=exe, backend=args.backend, kernel=args.kernel,
        run_dir=run_dir, trace=args.trace, shape=args.shape,
        iterations=args.iterations, warmup=args.warmup, batch=args.batch,
        profile_scope=args.profile_scope, name_prefix=args.name_prefix,
        timeout=args.timeout,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'nsys capture failed')}", file=sys.stderr)
        print(payload.get("output_tail") or "", file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc

    print(f"Kernels: {payload.get('kernel_count')} launches, "
          f"GPU total {common.format_number(payload.get('total_gpu_ms'), 3)} ms")
    for item in payload.get("kernels", []):
        print(f"  {item.get('name')}: {item.get('count')}x, "
              f"{common.format_number(item.get('total_ms'), 3)} ms total, "
              f"{common.format_number(item.get('mean_ms'), 4)} ms mean")
    gaps = payload.get("launch_gaps_ms", {})
    print(f"  launch gaps: max {common.format_number(gaps.get('max'), 3)} ms, "
          f"median {common.format_number(gaps.get('median'), 4)} ms")
    report_path = run_dir / "reports" / f"nsys_{common.safe_slug(args.kernel)}.json"
    print(f"Normalized report: {report_path}")
    if args.json_path:
        common.write_json(Path(args.json_path).expanduser(), payload)

    if args.analyze:
        import analyze_bottleneck
        analysis = analyze_bottleneck.analyze_run_dir(run_dir, kernel=args.kernel)
        print(f"Bottleneck report: {analysis.get('markdown_path')}")
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())