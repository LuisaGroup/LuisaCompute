#!/usr/bin/env python3
"""Calibrate the multi-tier shader cost model against GPU measurements.

Reads the JSON emitted by
``benchmark_spirv_opt_passes <backend> --json <file> --stats-dir <dir>``
together with the per-case ``ShaderOption::stats_file_path`` reports in
``<dir>/<backend>_<case>.json``.

Computes Pearson and Spearman rank correlations between:

* Tier-1 ``dynamic_alu_cycles`` and ``peak_live_regs_32b``
* Tier-1.5 ``physical_vgprs`` and SASS instruction counts
* Tier-2 measured ``median_ms``

and prints suggested target-profile weight adjustments.  Pure Python 3
standard library only.

Usage:
    python scripts/calibrate_cost_model.py --stats-dir .kimix_cache/bm_stats \
        [--bench-json .kimix_cache/bm_stats/vk_bench.json ...] [--json-out out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def _load_json(path: str) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _last_stage(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    stages = report.get("stages")
    if not isinstance(stages, list) or not stages:
        return None
    stage = stages[-1]
    return stage if isinstance(stage, dict) else None


def _extract_metrics_from_report(report: Dict[str, Any]) -> Dict[str, Optional[float]]:
    metrics: Dict[str, Optional[float]] = {}
    stage = _last_stage(report)
    if stage is not None:
        alu = stage.get("alu") if isinstance(stage.get("alu"), dict) else {}
        pressure = stage.get("pressure") if isinstance(stage.get("pressure"), dict) else {}
        defects = stage.get("defects") if isinstance(stage.get("defects"), dict) else {}
        metrics["static_alu_cycles"] = _finite_number(alu.get("static_alu_cycles"))
        metrics["dynamic_alu_cycles"] = _finite_number(alu.get("dynamic_alu_cycles"))
        metrics["peak_live_regs_32b"] = _finite_number(pressure.get("peak_live_regs_32b"))
        metrics["peak_loop_live_regs_32b"] = _finite_number(
            pressure.get("peak_loop_live_regs_32b")
        )
        metrics["local_alloca_bytes"] = _finite_number(pressure.get("local_alloca_bytes"))
        metrics["constant_foldable_ops"] = _finite_number(defects.get("constant_foldable_ops"))
        metrics["dead_pure_instructions"] = _finite_number(defects.get("dead_pure_instructions"))
        metrics["unintended_libdevice_calls"] = _finite_number(
            defects.get("unintended_libdevice_calls")
        )
    hw = report.get("hw_isa") if isinstance(report.get("hw_isa"), dict) else {}
    metrics["physical_vgprs"] = _finite_number(hw.get("physical_vgprs"))
    metrics["physical_sgprs"] = _finite_number(hw.get("physical_sgprs"))
    metrics["isa_total_insts"] = _finite_number(hw.get("isa_total_insts"))
    metrics["isa_fp32_fma_insts"] = _finite_number(hw.get("isa_fp32_fma_insts"))
    metrics["isa_fp16_insts"] = _finite_number(hw.get("isa_fp16_insts"))
    metrics["isa_sfu_insts"] = _finite_number(hw.get("isa_sfu_insts"))
    spill_load = _finite_number(hw.get("spill_load_bytes")) or 0.0
    spill_store = _finite_number(hw.get("spill_store_bytes")) or 0.0
    metrics["spill_bytes"] = spill_load + spill_store
    metrics["theoretical_occupancy"] = _finite_number(hw.get("theoretical_occupancy"))
    return metrics


def _discover_benchmark_json(stats_dir: str) -> List[str]:
    paths: List[str] = []
    for path in sorted(glob.glob(os.path.join(stats_dir, "*.json"))):
        data = _load_json(path)
        if isinstance(data, dict) and isinstance(data.get("cases"), list) and "backend" in data:
            paths.append(path)
    return paths


def _collect_rows(
    stats_dir: str, bench_paths: Sequence[str]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    notes: List[str] = []
    if not bench_paths:
        if stats_dir:
            bench_paths = _discover_benchmark_json(stats_dir)
        if not bench_paths:
            notes.append("no benchmark JSON files found (pass --bench-json or --stats-dir)")
            return rows, notes
    for bench_path in bench_paths:
        data = _load_json(bench_path)
        if not isinstance(data, dict):
            notes.append(f"skipping unreadable benchmark JSON: {bench_path}")
            continue
        backend = str(data.get("backend", ""))
        cases = data.get("cases")
        if not isinstance(cases, list):
            continue
        for case in cases:
            if not isinstance(case, dict):
                continue
            case_name = str(case.get("name", ""))
            if not case_name:
                continue
            median_ms = _finite_number(case.get("median_ms"))
            report_metrics: Dict[str, Optional[float]] = {}
            if stats_dir:
                report_path = os.path.join(stats_dir, f"{backend}_{case_name}.json")
                report = _load_json(report_path)
                if isinstance(report, dict):
                    report_metrics = _extract_metrics_from_report(report)
            metrics: Dict[str, Optional[float]] = dict(report_metrics)
            # Embedded benchmark summary fields are a fallback (and may carry
            # Tier-1.5 values when a report file was not kept).
            for key in (
                "static_alu_cycles",
                "dynamic_alu_cycles",
                "peak_live_regs_32b",
                "physical_vgprs",
                "spill_bytes",
            ):
                value = _finite_number(case.get(key))
                if value is not None and (metrics.get(key) is None or value != 0.0):
                    metrics[key] = value
            metrics.setdefault("peak_loop_live_regs_32b", None)
            metrics.setdefault("isa_total_insts", None)
            metrics.setdefault("isa_fp32_fma_insts", None)
            row: Dict[str, Any] = {
                "backend": backend,
                "case": case_name,
                "bench_json": bench_path,
                "median_ms": median_ms,
                "cost_stats_loaded": bool(case.get("cost_stats_loaded", False)),
            }
            row.update(metrics)
            rows.append(row)
            if median_ms is None:
                notes.append(
                    f"{backend}/{case_name}: no timing sample (verify-only or failed);"
                    " row kept for inspection but excluded from correlations"
                )
    return rows, notes


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return cov / math.sqrt(var_x * var_y)


def _average_ranks(values: Sequence[float]) -> List[float]:
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and values[ordered[j + 1]] == values[ordered[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[ordered[k]] = average
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson(_average_ranks(xs), _average_ranks(ys))


def _correlation_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    timed = [row for row in rows if row.get("median_ms") is not None and row["median_ms"] > 0.0]
    predictors = [
        ("dynamic_alu_cycles", "Tier-1 dynamic ALU cycles"),
        ("peak_live_regs_32b", "Tier-1 peak live registers (32b)"),
        ("peak_loop_live_regs_32b", "Tier-1 peak loop live registers (32b)"),
        ("physical_vgprs", "Tier-1.5 physical VGPRs"),
        ("isa_total_insts", "Tier-1.5 SASS total instructions"),
        ("isa_fp32_fma_insts", "Tier-1.5 SASS FP32 FMA instructions"),
        ("spill_bytes", "Tier-1.5 spill bytes"),
    ]
    results: List[Dict[str, Any]] = []
    for key, label in predictors:
        xs: List[float] = []
        ys: List[float] = []
        for row in timed:
            value = row.get(key)
            if value is not None and math.isfinite(value):
                xs.append(float(value))
                ys.append(float(row["median_ms"]))
        pearson = _pearson(xs, ys)
        spearman = _spearman(xs, ys)
        results.append(
            {
                "metric": key,
                "label": label,
                "n": len(xs),
                "pearson": pearson,
                "spearman": spearman,
            }
        )
    return results


def _format_corr(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def _through_origin_fit(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    denom = sum(x * x for x in xs)
    if denom <= 0.0 or len(xs) != len(ys):
        return None
    return sum(x * y for x, y in zip(xs, ys)) / denom


def _suggest_adjustments(
    rows: Sequence[Dict[str, Any]], correlations: Sequence[Dict[str, Any]]
) -> List[str]:
    suggestions: List[str] = []
    timed = [row for row in rows if row.get("median_ms") is not None and row["median_ms"] > 0.0]
    by_metric = {entry["metric"]: entry for entry in correlations}

    def strength(metric: str, positive_only: bool = False) -> float:
        entry = by_metric.get(metric, {})
        values = [
            entry.get("spearman") or 0.0,
            entry.get("pearson") or 0.0,
        ]
        if positive_only:
            values = [max(0.0, value) for value in values]
        else:
            values = [abs(value) for value in values]
        return max(values)

    dynamic_strength = strength("dynamic_alu_cycles")
    reg_strength = strength("peak_live_regs_32b", positive_only=True)
    vgpr_strength = strength("physical_vgprs", positive_only=True)
    sass_strength = strength("isa_total_insts", positive_only=True)

    if len(timed) < 3:
        suggestions.append(
            "Not enough timed rows for reliable profile calibration "
            f"(found {len(timed)}); collect samples across multiple cases/backends."
        )
    if dynamic_strength >= 0.6:
        suggestions.append(
            "Tier-1 dynamic ALU cycles track runtime strongly: keep the base "
            "opcode weights and refine only the dominant op classes."
        )
    elif dynamic_strength <= 0.3:
        suggestions.append(
            "Tier-1 dynamic ALU cycles correlate weakly with runtime: increase "
            "weight on memory/control/occupancy terms or recheck loop trip "
            "weights (unknown_loop_trip_count / branch arm factors)."
        )
    else:
        suggestions.append(
            "Tier-1 dynamic ALU cycles show moderate correlation: adjust the "
            "dominant op-class weights (fp32_fma/sfu/div) and memory overhead "
            "in the active TargetArchProfile."
        )
    if reg_strength > dynamic_strength + 0.1:
        suggestions.append(
            "peak_live_regs_32b ranks runtime better than dynamic ALU cycles: "
            "raise occupancy/register-pressure weighting in suggestions and "
            "investigate register-limited kernels."
        )
    if vgpr_strength >= 0.5 or sass_strength >= 0.5:
        suggestions.append(
            "Tier-1.5 hardware-ISA metrics (physical VGPRs/SASS counts) are "
            "predictive; use them as the calibration target when adjusting "
            "profile opcode weights."
        )
    if timed:
        ratios: List[Tuple[str, str, float, float]] = []
        for row in timed:
            cycles = row.get("dynamic_alu_cycles")
            if cycles is not None and cycles > 0.0:
                ratios.append(
                    (
                        str(row.get("backend", "?")),
                        str(row.get("case", "?")),
                        float(row["median_ms"]),
                        float(cycles),
                    )
                )
        if ratios:
            fit = _through_origin_fit([r[3] for r in ratios], [r[2] for r in ratios])
            if fit is not None and fit > 0.0:
                suggestions.append(
                    f"Global cycles-to-ms scale (through-origin): {fit:.6g} ms/cycle; "
                    "per-row deviation:"
                )
                for backend, case, ms, cycles in ratios:
                    expected = fit * cycles
                    deviation = (ms - expected) / max(expected, 1e-12)
                    suggestions.append(
                        f"  {backend}/{case}: measured={ms:.6g} ms, "
                        f"expected={expected:.6g} ms ({deviation:+.1%})"
                    )
    if not suggestions:
        suggestions.append("No adjustment suggested (insufficient or uninformative data).")
    return suggestions


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stats-dir",
        default="",
        help="directory containing <backend>_<case>.json stats reports",
    )
    parser.add_argument(
        "--bench-json",
        action="append",
        default=[],
        help="benchmark_spirv_opt_passes --json output (repeatable)",
    )
    parser.add_argument("--json-out", default="", help="optional machine-readable output path")
    args = parser.parse_args(argv)

    if not args.stats_dir and not args.bench_json:
        parser.error("pass --stats-dir and/or --bench-json")

    rows, notes = _collect_rows(args.stats_dir, args.bench_json)
    correlations = _correlation_rows(rows)
    suggestions = _suggest_adjustments(rows, correlations)

    print("=== Multi-tier Cost Model Calibration ===")
    print(f"benchmark rows: {len(rows)} (timed: {sum(1 for r in rows if r.get('median_ms') is not None)})")
    for note in notes:
        print(f"note: {note}")
    print()
    print("Per-row metrics:")
    header = (
        f"{'backend':8s} {'case':10s} {'median_ms':>10s} {'static_cyc':>11s} "
        f"{'dyn_cyc':>11s} {'peak_live':>9s} {'vgprs':>6s} {'sass':>7s} {'spill':>6s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        def fmt(key: str, width: int = 0) -> str:
            value = row.get(key)
            if value is None:
                text = "-"
            elif isinstance(value, float):
                text = f"{value:.4g}"
            else:
                text = str(value)
            return f"{text:>{width}}" if width else text
        print(
            f"{str(row.get('backend', ''))[:8]:8s} "
            f"{str(row.get('case', ''))[:10]:10s} "
            f"{fmt('median_ms', 10)} {fmt('static_alu_cycles', 11)} "
            f"{fmt('dynamic_alu_cycles', 11)} {fmt('peak_live_regs_32b', 9)} "
            f"{fmt('physical_vgprs', 6)} {fmt('isa_total_insts', 7)} "
            f"{fmt('spill_bytes', 6)}"
        )
    print()
    print("Rank correlations with measured median_ms:")
    corr_header = f"{'metric':40s} {'n':>4s} {'pearson':>9s} {'spearman':>9s}"
    print(corr_header)
    print("-" * len(corr_header))
    for entry in correlations:
        print(
            f"{entry['label'][:40]:40s} {entry['n']:4d} "
            f"{_format_corr(entry['pearson']):>9s} "
            f"{_format_corr(entry['spearman']):>9s}"
        )
    print()
    print("Suggested profile weight adjustments:")
    for suggestion in suggestions:
        print(f"  - {suggestion}")

    if args.json_out:
        payload = {
            "schema_version": 1,
            "tool": "calibrate_cost_model",
            "stats_dir": args.stats_dir,
            "rows": rows,
            "correlations": correlations,
            "suggestions": suggestions,
        }
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(f"\nWrote calibration JSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
