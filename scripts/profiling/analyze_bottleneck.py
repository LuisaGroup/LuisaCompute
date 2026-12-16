#!/usr/bin/env python
"""Fuse ISA, Nsight Compute, Nsight Systems and cost-model evidence.

Reads a profiling run directory produced by the other scripts in this folder,
ranks rule-based bottleneck hypotheses with evidence and a suggested next
experiment, and writes reports/bottleneck.json + reports/bottleneck.md.

The analyzer works offline too: when no ncu report is present it falls back to
the ISA report and shader-cost stats and records the missing evidence.

Exit codes: 0 ok, 3 run directory or inputs unreadable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def _find_report(reports_dir: Path, prefix: str, kernel: str) -> Optional[Path]:
    exact = reports_dir / f"{prefix}_{common.safe_slug(kernel)}.json"
    if exact.is_file():
        return exact
    candidates = []
    for path in sorted(reports_dir.glob(f"{prefix}_*.json")):
        name = path.name
        if "_raw" in name or "_source" in name or "_events" in name:
            continue
        if kernel and kernel.lower() in name.lower():
            candidates.insert(0, path)
        else:
            candidates.append(path)
    return candidates[0] if candidates else None


def _find_cost_stats(run_dir: Path, kernel: str) -> Optional[Path]:
    for directory in (run_dir / "stats", run_dir / "artifacts"):
        if not directory.is_dir():
            continue
        exact = directory / f"{common.safe_slug(kernel)}.json"
        if exact.is_file():
            return exact
        candidates = [p for p in sorted(directory.glob("*.json")) if p.is_file()]
        if not candidates:
            continue
        matching = [p for p in candidates if kernel.lower() in p.stem.lower()]
        return (matching or candidates)[0]
    return None


def _ensure_isa_report(run_dir: Path, kernel: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    reports_dir = run_dir / "reports"
    isa_path = _find_report(reports_dir, "isa", kernel)
    notes: List[str] = []
    if isa_path is None:
        manifest = run_dir / "shaders.jsonl"
        if not manifest.is_file():
            manifest = run_dir / "artifacts" / "shaders.jsonl"
        if manifest.is_file():
            records = common.load_manifest(manifest)
            record = common.select_manifest_entry(records, kernel)
            if record is not None:
                try:
                    import dump_isa
                    output_json = reports_dir / f"isa_{common.safe_slug(kernel)}.json"
                    rc, payload = dump_isa.dump_entry(
                        manifest_path=manifest,
                        record=record,
                        kernel=kernel,
                        gpu="",
                        arch="",
                        requested_tool="auto",
                        run_dir=run_dir,
                        output_json=output_json,
                        raw_dir=run_dir / "artifacts",
                        timeout=120.0,
                        log_path=run_dir / "run.log",
                    )
                    if rc == common.EXIT_OK:
                        isa_path = output_json
                    else:
                        notes.append(f"ISA auto-generation skipped: {payload.get('error', 'unknown error')}")
                except Exception as exc:  # analysis must stay best-effort
                    notes.append(f"ISA auto-generation failed: {exc}")
    if isa_path is not None and isa_path.is_file():
        data = common.load_json(isa_path)
        if isinstance(data, dict):
            data["_path"] = str(isa_path)
            return data, notes
    return None, notes


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _pct(stalls: Dict[str, Any], *names: str) -> float:
    total = 0.0
    for name in names:
        try:
            total += float(stalls.get(name, 0.0) or 0.0)
        except (TypeError, ValueError):
            pass
    return total


def _offline_opcode_share(histogram: Dict[str, Any], candidates: Sequence[str]) -> float:
    if not histogram:
        return 0.0
    total = 0.0
    selected = 0.0
    lowered = {str(k).lower(): float(v or 0.0) for k, v in histogram.items()}
    for key, value in lowered.items():
        total += value
    if total <= 0.0:
        return 0.0
    for candidate in candidates:
        selected += lowered.get(candidate.lower(), 0.0)
    return selected / total


def _hypothesis(
    label: str,
    confidence: float,
    evidence: List[str],
    next_experiment: str,
) -> Dict[str, Any]:
    return {
        "label": label,
        "confidence": round(max(0.05, min(0.98, confidence)), 2),
        "evidence": evidence,
        "next_experiment": next_experiment,
    }


def build_bottleneck_analysis(
    *,
    kernel: str,
    ncu: Optional[Dict[str, Any]],
    isa: Optional[Dict[str, Any]],
    cost: Optional[Dict[str, Any]],
    nsys: Optional[Dict[str, Any]],
    benchmark: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Rule-based classifier over the available normalized reports."""
    ncu = ncu or {}
    isa = isa or {}
    cost = cost or {}
    nsys = nsys or {}
    benchmark = benchmark or {}

    stalls = _safe_dict(ncu.get("stalls"))
    sol_sm = ncu.get("sol_sm_pct")
    sol_mem = ncu.get("sol_memory_pct")
    occupancy = ncu.get("occupancy_pct")
    registers = ncu.get("registers_per_thread")
    shared_bytes = ncu.get("shared_mem_per_block_bytes")
    dram_bytes = ncu.get("dram_bytes")
    duration_ms = ncu.get("duration_ms")
    instructions = isa.get("instructions")
    branches = isa.get("branches")
    spills = isa.get("spills", 0) or 0
    registers_info = _safe_dict(isa.get("registers"))
    histogram = _safe_dict(isa.get("opcode_histogram"))

    hypotheses: List[Dict[str, Any]] = []

    # --- register spills ---------------------------------------------------
    cost_spill = 0.0
    try:
        cost_spill = float(cost.get("spill_bytes", 0.0) or 0.0)
    except (TypeError, ValueError):
        cost_spill = 0.0
    if spills or cost_spill > 0.0:
        evidence = []
        if spills:
            evidence.append(f"isa_spills={int(spills)}")
        if cost_spill:
            evidence.append(f"cost_spill_bytes={int(cost_spill)}")
        if registers is not None:
            evidence.append(f"registers_per_thread={registers}")
        hypotheses.append(_hypothesis(
            "register-spills",
            0.82 if (spills and cost_spill) else 0.68,
            evidence,
            "Reduce per-thread register pressure (shrink live ranges / lower unroll), "
            "try --block 128 or --block 256, and check lc_optimize §5.2 register pressure.",
        ))

    # --- compute-bound -----------------------------------------------------
    sm = float(sol_sm) if isinstance(sol_sm, (int, float)) else None
    mem = float(sol_mem) if isinstance(sol_mem, (int, float)) else None
    math_stall = _pct(stalls, "math_pipe_throttle", "dispatch_stall")
    if sm is not None and sm >= 55.0 and (mem is None or sm >= mem * 1.15):
        evidence = [f"sol_sm_pct={sm:.2f}", f"sol_memory_pct={mem:.2f}" if mem is not None else "sol_memory_pct=n/a"]
        if math_stall:
            evidence.append(f"math_pipe_throttle stall={math_stall:.1f}%")
        conf = 0.84 + min(0.08, (sm - 55.0) / 500.0)
        hypotheses.append(_hypothesis(
            "compute-bound",
            conf,
            evidence,
            "Inspect the dominant SASS/SPIR-V opcodes for redundant arithmetic, "
            "try --debug-info and --block 128/256, and review lc_optimize §5 compute throughput.",
        ))
    elif sm is not None and math_stall >= 20.0:
        hypotheses.append(_hypothesis(
            "compute-bound",
            0.66,
            [f"sol_sm_pct={sm:.2f}", f"math_pipe_throttle stall={math_stall:.1f}%"],
            "Reduce arithmetic/issue pressure or improve ILP; compare --block 128 vs 256.",
        ))

    # --- memory-bound ------------------------------------------------------
    memory_stalls = _pct(stalls, "long_scoreboard", "short_scoreboard", "lg_throttle", "mio_throttle", "tex_throttle")
    if mem is not None and mem >= 55.0 and (sm is None or mem >= sm * 1.15):
        evidence = [f"sol_memory_pct={mem:.2f}"]
        if sm is not None:
            evidence.append(f"sol_sm_pct={sm:.2f}")
        if memory_stalls:
            evidence.append(f"memory-related stalls={memory_stalls:.1f}%")
        if dram_bytes is not None:
            evidence.append(f"dram_bytes={int(dram_bytes)}")
        conf = 0.84 + min(0.08, (mem - 55.0) / 500.0)
        hypotheses.append(_hypothesis(
            "memory-bound",
            conf,
            evidence,
            "Improve coalescing/cache locality or reduce memory traffic; "
            "try --block 128/256 and review lc_optimize §5.1 memory-bound kernels.",
        ))
    elif mem is not None and sm is not None and mem > sm and mem >= 35.0:
        hypotheses.append(_hypothesis(
            "memory-bound",
            0.58,
            [f"sol_memory_pct={mem:.2f}", f"sol_sm_pct={sm:.2f}"],
            "Profile memory workload/coalescing with --set full and compare block sizes.",
        ))
    elif mem is None:
        mem_share = _offline_opcode_share(
            histogram,
            ["OpLoad", "OpStore", "OpCopyMemory", "OpImageRead", "OpImageWrite",
             "ld", "ld.global", "st", "st.global", "load", "store"],
        )
        if mem_share >= 0.25:
            hypotheses.append(_hypothesis(
                "memory-bound",
                0.45,
                [f"offline memory-op share={mem_share * 100.0:.1f}%",
                 f"isa_instructions={instructions or 0}"],
                "Collect hardware counters with capture_ncu.py --set detailed and test memory-traffic reductions.",
            ))

    # --- latency / occupancy ----------------------------------------------
    occ = float(occupancy) if isinstance(occupancy, (int, float)) else None
    latency_stalls = _pct(stalls, "long_scoreboard", "short_scoreboard", "wait", "no_instructions")
    if occ is not None and occ < 40.0:
        evidence = [f"occupancy_pct={occ:.2f}"]
        if registers is not None:
            evidence.append(f"registers_per_thread={registers}")
        if shared_bytes is not None:
            evidence.append(f"shared_mem_bytes={shared_bytes}")
        if latency_stalls:
            evidence.append(f"latency-related stalls={latency_stalls:.1f}%")
        hypotheses.append(_hypothesis(
            "latency-occupancy-bound",
            0.72 if latency_stalls >= 25.0 else 0.6,
            evidence,
            "Increase active warps by lowering register/shared-memory pressure or "
            "tuning --block (64/128/256); verify with lc_optimize occupancy formula.",
        ))
    elif occ is None:
        theoretical = cost.get("theoretical_occupancy")
        try:
            theoretical_value = float(theoretical) if theoretical is not None else None
        except (TypeError, ValueError):
            theoretical_value = None
        if theoretical_value is not None and 0.0 < theoretical_value < 0.5:
            hypotheses.append(_hypothesis(
                "latency-occupancy-bound",
                0.5,
                [f"cost_model_theoretical_occupancy={theoretical_value:.3f}"],
                "Collect ncu occupancy counters and test --block 128/256.",
            ))

    # --- divergence --------------------------------------------------------
    branch_stalls = _pct(stalls, "branch_resolving", "no_instructions")
    branch_ratio = 0.0
    if isinstance(instructions, (int, float)) and instructions > 0 and isinstance(branches, (int, float)):
        branch_ratio = float(branches) / float(instructions)
    if branch_stalls >= 10.0 or branch_ratio >= 0.10:
        evidence = []
        if branch_stalls:
            evidence.append(f"branch_resolving/no_instructions stall={branch_stalls:.1f}%")
        if branch_ratio:
            evidence.append(f"isa_branch_ratio={branch_ratio:.3f} ({int(branches)}/{int(instructions)})")
        hypotheses.append(_hypothesis(
            "divergence",
            0.72 if branch_stalls >= 10.0 else 0.55,
            evidence,
            "Reduce warp divergence/branching; compare the divergent archetype at --block 64/128.",
        ))

    # --- barrier / sync ----------------------------------------------------
    barrier_stalls = _pct(stalls, "barrier", "membar")
    if barrier_stalls >= 10.0:
        hypotheses.append(_hypothesis(
            "barrier-sync",
            0.7,
            [f"barrier/membar stall={barrier_stalls:.1f}%"],
            "Reduce __syncthreads/control-barrier frequency or tune block occupancy; "
            "see lc_optimize §5.3 synchronization.",
        ))

    # --- launch overhead ---------------------------------------------------
    gaps = _safe_dict(nsys.get("launch_gaps_ms"))
    selected_nsys = _safe_dict(nsys.get("selected_kernel"))
    gap_median = gaps.get("median")
    mean_kernel = selected_nsys.get("mean_ms")
    try:
        gap_median_value = float(gap_median) if gap_median is not None else None
        mean_kernel_value = float(mean_kernel) if mean_kernel is not None else None
    except (TypeError, ValueError):
        gap_median_value = mean_kernel_value = None
    if gap_median_value is not None and mean_kernel_value is not None and \
            mean_kernel_value > 0.0 and gap_median_value > 0.5 * mean_kernel_value:
        hypotheses.append(_hypothesis(
            "launch-overhead",
            0.62,
            [f"nsys_launch_gap_median_ms={gap_median_value:.4f}",
             f"nsys_kernel_mean_ms={mean_kernel_value:.4f}"],
            "Amortize launch overhead by increasing --batch/--iterations or batching dispatches.",
        ))

    # --- fallback ----------------------------------------------------------
    if not hypotheses:
        evidence = []
        if instructions:
            top_op = next(iter(histogram.items()), ("n/a", 0))
            evidence.append(f"isa_instructions={instructions}")
            evidence.append(f"top_opcode={top_op[0]}={top_op[1]}")
        if cost.get("isa_total_insts") is not None:
            evidence.append(f"cost_isa_total_insts={cost.get('isa_total_insts')}")
        if benchmark:
            for item in benchmark.get("kernels", []) or []:
                if isinstance(item, dict) and (not kernel or kernel.lower() in str(item.get("kernel", "")).lower()):
                    evidence.append(f"benchmark_ms_per_dispatch={item.get('ms_per_dispatch')}")
                    break
        if not evidence:
            evidence.append("no profile metrics available")
        hypotheses.append(_hypothesis(
            "unclassified",
            0.25,
            evidence,
            "Collect hardware counters with capture_ncu.py --backend cuda --kernel <kernel> "
            "--set detailed --analyze, then re-run analyze_bottleneck.py.",
        ))

    hypotheses.sort(key=lambda item: item["confidence"], reverse=True)
    for index, item in enumerate(hypotheses, start=1):
        item["rank"] = index

    missing: List[str] = []
    if not ncu:
        missing.append("ncu report absent (offline-only analysis)")
    if not isa:
        missing.append("ISA report absent")
    if not cost:
        missing.append("cost-model stats absent")
    if not nsys:
        missing.append("nsys timeline absent")
    if not benchmark:
        missing.append("benchmark.json absent")

    metrics: Dict[str, Any] = {
        "sol_sm_pct": sol_sm,
        "sol_memory_pct": sol_mem,
        "occupancy_pct": occupancy,
        "registers_per_thread": registers,
        "shared_mem_per_block_bytes": shared_bytes,
        "dram_bytes": dram_bytes,
        "duration_ms": duration_ms,
        "stalls": stalls,
        "isa_instructions": instructions,
        "isa_branches": branches,
        "isa_spills": spills,
        "isa_top_opcodes": list(histogram.items())[:12],
        "cost": cost if cost else None,
        "nsys_kernel_mean_ms": mean_kernel_value,
        "nsys_launch_gap_median_ms": gap_median_value,
    }
    return {
        "schema": common.SCHEMA_VERSION,
        "kernel": kernel,
        "verdict": hypotheses[0]["label"],
        "hypotheses": hypotheses,
        "missing_evidence": missing,
        "metrics": metrics,
    }


def analysis_markdown(analysis: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# Bottleneck analysis: `{analysis.get('kernel', '')}`")
    lines.append("")
    lines.append(f"**Verdict:** `{analysis.get('verdict', 'unknown')}`")
    lines.append("")
    lines.append("## Ranked hypotheses")
    lines.append("")
    rows = []
    for item in analysis.get("hypotheses", []):
        rows.append([
            item.get("rank", ""),
            item.get("label", ""),
            f"{item.get('confidence', 0.0):.2f}",
            "; ".join(str(e) for e in item.get("evidence", [])),
            item.get("next_experiment", ""),
        ])
    lines.append(common.markdown_table(
        ["#", "hypothesis", "confidence", "evidence", "next experiment"], rows))
    metrics = analysis.get("metrics") or {}
    lines.append("## Key metrics")
    lines.append("")
    metric_rows = [
        ["SOL SM", f"{common.format_number(metrics.get('sol_sm_pct'))}%"],
        ["SOL memory", f"{common.format_number(metrics.get('sol_memory_pct'))}%"],
        ["occupancy", f"{common.format_number(metrics.get('occupancy_pct'))}%"],
        ["registers/thread", metrics.get("registers_per_thread")],
        ["shared/block (bytes)", metrics.get("shared_mem_per_block_bytes")],
        ["dram bytes", common.format_number(metrics.get("dram_bytes"), 0)],
        ["ISA instructions", metrics.get("isa_instructions")],
        ["ISA branches", metrics.get("isa_branches")],
        ["ISA spills", metrics.get("isa_spills")],
    ]
    lines.append(common.markdown_table(["metric", "value"], metric_rows))
    stalls = _safe_dict(metrics.get("stalls"))
    if stalls:
        lines.append("## Stall breakdown")
        lines.append("")
        stall_rows = [[name, f"{value:.2f}%"] for name, value in list(stalls.items())[:12]]
        lines.append(common.markdown_table(["stall reason", "share"], stall_rows))
    top_opcodes = metrics.get("isa_top_opcodes") or []
    if top_opcodes:
        lines.append("## ISA extract (top opcodes)")
        lines.append("")
        op_rows = [[op, count] for op, count in top_opcodes]
        lines.append(common.markdown_table(["opcode", "count"], op_rows))
    cost = metrics.get("cost")
    if isinstance(cost, dict) and any(v is not None for v in cost.values()):
        lines.append("## Cost-model stats")
        lines.append("")
        cost_rows = [[k, common.format_number(v, 3) if isinstance(v, (int, float)) else v]
                     for k, v in cost.items() if v is not None]
        lines.append(common.markdown_table(["metric", "value"], cost_rows))
    missing = analysis.get("missing_evidence") or []
    if missing:
        lines.append("## Missing evidence")
        lines.append("")
        for item in missing:
            lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def analyze_run_dir(
    run_dir: Path,
    *,
    kernel: Optional[str] = None,
    json_path: Optional[Path] = None,
    markdown_path: Optional[Path] = None,
) -> Dict[str, Any]:
    run_dir = Path(run_dir).expanduser().resolve()
    reports_dir = run_dir / "reports"
    common.ensure_dir(reports_dir)
    run_meta = common.load_json(run_dir / "run.json") or {}
    if not isinstance(run_meta, dict):
        run_meta = {}
    selected_kernel = kernel or str(run_meta.get("kernel") or "kernel")

    ncu_path = _find_report(reports_dir, "ncu", selected_kernel)
    isa_path = _find_report(reports_dir, "isa", selected_kernel)
    nsys_path = _find_report(reports_dir, "nsys", selected_kernel)
    ncu = common.load_json(ncu_path) if ncu_path else None
    isa = common.load_json(isa_path) if isa_path else None
    nsys = common.load_json(nsys_path) if nsys_path else None
    notes: List[str] = []
    if isa is None:
        isa, notes = _ensure_isa_report(run_dir, selected_kernel)
    if ncu is not None and not isinstance(ncu, dict):
        ncu = None
    if isa is not None and not isinstance(isa, dict):
        isa = None
    if nsys is not None and not isinstance(nsys, dict):
        nsys = None
    cost_path = _find_cost_stats(run_dir, selected_kernel)
    cost_report = common.load_json(cost_path) if cost_path else None
    cost = common.extract_cost_metrics(cost_report) if isinstance(cost_report, dict) else {}
    benchmark = common.load_json(run_dir / "benchmark.json")
    if not isinstance(benchmark, dict):
        benchmark = None

    analysis = build_bottleneck_analysis(
        kernel=selected_kernel,
        ncu=ncu,
        isa=isa,
        cost=cost,
        nsys=nsys,
        benchmark=benchmark,
    )
    if notes:
        analysis["notes"] = notes
    analysis["sources"] = {
        "ncu": str(ncu_path) if ncu_path else "",
        "isa": str(isa_path) if isa_path else (isa.get("_path", "") if isa else ""),
        "nsys": str(nsys_path) if nsys_path else "",
        "cost": str(cost_path) if cost_path else "",
        "benchmark": str(run_dir / "benchmark.json") if benchmark else "",
        "run": str(run_dir / "run.json") if (run_dir / "run.json").is_file() else "",
    }
    default_json = reports_dir / "bottleneck.json"
    default_md = reports_dir / "bottleneck.md"
    common.write_json(default_json, analysis)
    default_md.write_text(analysis_markdown(analysis), encoding="utf-8", newline="\n")
    result = dict(analysis)
    result["json_path"] = str(default_json)
    result["markdown_path"] = str(default_md)
    if json_path is not None and Path(json_path).resolve() != default_json.resolve():
        common.write_json(Path(json_path).expanduser(), analysis)
        result["json_path"] = str(Path(json_path).expanduser())
    if markdown_path is not None and Path(markdown_path).resolve() != default_md.resolve():
        md = Path(markdown_path).expanduser()
        common.ensure_dir(md.parent)
        md.write_text(analysis_markdown(analysis), encoding="utf-8", newline="\n")
        result["markdown_path"] = str(md)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="profiling run directory")
    parser.add_argument("--kernel", default="", help="kernel selector (default: run.json kernel)")
    parser.add_argument("--json", dest="json_path", default="", help="override bottleneck JSON path")
    parser.add_argument("--markdown", dest="markdown_path", default="", help="override bottleneck Markdown path")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        print(f"error: run directory not found: {run_dir}", file=sys.stderr)
        return common.EXIT_CAPTURE_FAILED
    analysis = analyze_run_dir(
        run_dir,
        kernel=args.kernel or None,
        json_path=Path(args.json_path).expanduser() if args.json_path else None,
        markdown_path=Path(args.markdown_path).expanduser() if args.markdown_path else None,
    )
    print(f"Verdict: {analysis.get('verdict')} ({analysis.get('kernel')})")
    for item in analysis.get("hypotheses", []):
        print(f"  #{item.get('rank')} {item.get('label')} "
              f"[{item.get('confidence'):.2f}]  {'; '.join(item.get('evidence', []))}")
    if analysis.get("missing_evidence"):
        print("Missing evidence: " + "; ".join(analysis["missing_evidence"]))
    print(f"JSON: {analysis.get('json_path')}")
    print(f"Markdown: {analysis.get('markdown_path')}")
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())