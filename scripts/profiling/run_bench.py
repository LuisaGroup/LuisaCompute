#!/usr/bin/env python
"""Run benchmark_kernel_profile in a self-describing profiling run directory.

Usage:
  python scripts/profiling/run_bench.py --backend cuda --kernel elementwise \
      [--shape 256] [--iterations N] [--warmup N] [--batch N] \
      [--profile-scope] [--frame-boundary] [--compare baseline.json] \
      [--json PATH] [--exe PATH] [--run-dir DIR]

Exit codes: 0 ok, 2 requested executable missing, 3 benchmark or parse failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def _kernel_map(bench: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for item in bench.get("kernels", []) or []:
        if isinstance(item, dict):
            key = str(item.get("kernel") or item.get("shader_name") or "unknown")
            result[key] = item
    return result


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def compare_benchmarks(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    *,
    regression_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Compare two benchmark JSON payloads with variance-aware verdicts."""
    base_map = _kernel_map(baseline)
    cur_map = _kernel_map(current)
    rows: List[Dict[str, Any]] = []
    for kernel, cur in cur_map.items():
        base = base_map.get(kernel)
        if base is None:
            rows.append({
                "kernel": kernel,
                "status": "new",
                "baseline_ms": None,
                "current_ms": _finite(cur.get("ms_per_dispatch")),
                "ratio": None,
                "baseline_spread_pct": None,
                "current_spread_pct": None,
                "regression": False,
            })
            continue
        base_ms = _finite(base.get("ms_per_dispatch"))
        cur_ms = _finite(cur.get("ms_per_dispatch"))
        base_timing = base.get("timings") if isinstance(base.get("timings"), dict) else {}
        cur_timing = cur.get("timings") if isinstance(cur.get("timings"), dict) else {}

        def spread(timing: Dict[str, Any]) -> Optional[float]:
            p10 = _finite(timing.get("p10_ms"))
            p90 = _finite(timing.get("p90_ms"))
            median = _finite(timing.get("median_ms"))
            if p10 is None or p90 is None or not median:
                return None
            return 100.0 * max(0.0, p90 - p10) / median

        ratio = (cur_ms / base_ms) if (base_ms and cur_ms is not None) else None
        base_spread = spread(base_timing)
        cur_spread = spread(cur_timing)
        regression = False
        if ratio is not None:
            # Significant if the median got worse by more than the threshold and
            # the outside of each distribution is beyond the baseline median.
            if ratio > 1.0 + regression_threshold:
                base_p90 = _finite(base_timing.get("p90_ms"))
                cur_p10 = _finite(cur_timing.get("p10_ms"))
                if base_p90 is None or cur_p10 is None or cur_p10 > base_p90:
                    regression = True
        rows.append({
            "kernel": kernel,
            "status": "regression" if regression else "ok",
            "baseline_ms": base_ms,
            "current_ms": cur_ms,
            "ratio": ratio,
            "baseline_spread_pct": base_spread,
            "current_spread_pct": cur_spread,
            "regression": regression,
        })
    for kernel in base_map:
        if kernel not in cur_map:
            rows.append({
                "kernel": kernel,
                "status": "missing",
                "baseline_ms": _finite(base_map[kernel].get("ms_per_dispatch")),
                "current_ms": None,
                "ratio": None,
                "baseline_spread_pct": None,
                "current_spread_pct": None,
                "regression": False,
            })
    rows.sort(key=lambda r: str(r["kernel"]))
    regressions = [r["kernel"] for r in rows if r.get("regression")]
    summary = {
        "backend": current.get("backend") or baseline.get("backend") or "",
        "regression_threshold_pct": regression_threshold * 100.0,
        "rows": rows,
        "regressions": regressions,
    }
    return summary


def compare_markdown(summary: Dict[str, Any]) -> str:
    lines = [
        "# Benchmark A/B comparison",
        "",
        f"Backend: `{summary.get('backend', '')}`  ",
        f"Regression threshold: {summary.get('regression_threshold_pct', 0.0):.1f}%  ",
        f"Regressions: {len(summary.get('regressions', []))}",
        "",
    ]
    table_rows = []
    for row in summary.get("rows", []):
        base = common.format_number(row.get("baseline_ms"), 4)
        cur = common.format_number(row.get("current_ms"), 4)
        ratio = row.get("ratio")
        ratio_text = f"{ratio:.3f}x" if ratio is not None else "n/a"
        base_spread = row.get("baseline_spread_pct")
        cur_spread = row.get("current_spread_pct")
        bspread = f"{base_spread:.1f}%" if base_spread is not None else "n/a"
        cspread = f"{cur_spread:.1f}%" if cur_spread is not None else "n/a"
        table_rows.append([
            row.get("kernel", ""), row.get("status", ""), base, cur,
            ratio_text, bspread, cspread,
        ])
    lines.append(common.markdown_table(
        ["kernel", "status", "baseline ms", "current ms", "ratio (cur/base)",
         "baseline p10-p90", "current p10-p90"],
        table_rows,
    ))
    if summary.get("regressions"):
        lines.append("Regressions: " + ", ".join(f"`{k}`" for k in summary["regressions"]))
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--debug-info", action="store_true")
    parser.add_argument("--profile-scope", action="store_true")
    parser.add_argument("--frame-boundary", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--compare", default="", help="baseline benchmark.json to compare against")
    parser.add_argument("--regression-threshold", type=float, default=0.05,
                        help="relative slowdown threshold for regressions (default 0.05)")
    parser.add_argument("--echo", action="store_true", help="tee benchmark output to stdout")
    args = parser.parse_args(argv)

    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print(f"error: benchmark_kernel_profile executable not found "
              f"(looked at '{args.exe or 'build/bin/benchmark_kernel_profile.exe'}')",
              file=sys.stderr)
        return common.EXIT_TOOL_MISSING

    run_dir = common.prepare_run_dir(args)
    invocation = ["run_bench.py"] + sys.argv[1:]
    common.write_run_metadata(run_dir, args.backend, args.kernel, invocation)

    result, command, _env = common.run_benchmark_harness(
        exe, args.backend, args.kernel, run_dir,
        shape=args.shape or None,
        iterations=args.iterations,
        warmup=args.warmup,
        batch=args.batch,
        debug_info=args.debug_info,
        profile_scope=args.profile_scope,
        frame_boundary=args.frame_boundary,
        verify_only=args.verify_only,
        name_prefix=args.name_prefix,
        timeout=args.timeout,
        echo=args.echo,
    )
    if not result.ok:
        print(result.last_lines(20), file=sys.stderr)
        print(f"error: benchmark failed (exit {result.returncode}); log: {run_dir / 'run.log'}",
              file=sys.stderr)
        return common.report_exit_code(result)

    bench_path = run_dir / "benchmark.json"
    bench = common.load_json(bench_path)
    if not isinstance(bench, dict):
        print(f"error: benchmark JSON missing or invalid: {bench_path}", file=sys.stderr)
        return common.EXIT_CAPTURE_FAILED

    summary: Dict[str, Any] = {
        "schema": common.SCHEMA_VERSION,
        "backend": args.backend,
        "kernel": args.kernel,
        "run_dir": str(run_dir),
        "benchmark_json": str(bench_path),
        "manifest": str(run_dir / "shaders.jsonl") if (run_dir / "shaders.jsonl").is_file() else "",
        "kernels": bench.get("kernels", []),
    }
    if args.compare:
        baseline_path = Path(args.compare).expanduser()
        baseline = common.load_json(baseline_path)
        if not isinstance(baseline, dict):
            print(f"error: baseline benchmark JSON missing or invalid: {baseline_path}",
                  file=sys.stderr)
            return common.EXIT_CAPTURE_FAILED
        comparison = compare_benchmarks(
            baseline, bench, regression_threshold=args.regression_threshold)
        summary["comparison"] = comparison
        markdown = compare_markdown(comparison)
        md_path = run_dir / "reports" / f"compare_{common.safe_slug(args.kernel)}.md"
        common.ensure_dir(md_path.parent)
        md_path.write_text(markdown, encoding="utf-8", newline="\n")
        summary["comparison_markdown"] = str(md_path)
        print(markdown)
    else:
        for item in bench.get("kernels", []) or []:
            print(f"{item.get('kernel')}: {common.format_number(item.get('ms_per_dispatch'), 4)} ms "
                  f"({item.get('verification', '?')})")
        print(f"Benchmark JSON: {bench_path}")

    report_path = Path(args.json_path).expanduser() if args.json_path else (
        run_dir / "reports" / f"bench_{common.safe_slug(args.kernel)}.json")
    common.write_json(report_path, summary)
    print(f"Run directory: {run_dir}")
    print(f"Report: {report_path}")
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())