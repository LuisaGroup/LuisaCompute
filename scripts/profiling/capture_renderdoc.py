#!/usr/bin/env python
"""RenderDoc compute-only capture via renderdoccmd + in-app DebugCaptureExt.

Drives benchmark_kernel_profile --profile-scope under `renderdoccmd capture`,
then runs the existing scripts/rdc_report.py --json and scripts/rdc_analyze.py
and stores normalized results under the profiling run directory.

Exit codes: 0 ok, 2 RenderDoc missing, 3 capture or report failed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def _run_python(
    script: Path,
    args: Sequence[str],
    *,
    timeout: float,
    log_path: Optional[Path],
) -> common.CommandResult:
    return common.run_logged(
        [sys.executable, str(script)] + [str(a) for a in args],
        timeout=timeout, log_path=log_path,
    )


def capture(
    *,
    renderdoccmd: Path,
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    scope: bool = True,
    shape: str = "",
    iterations: int = 1,
    warmup: int = 0,
    batch: int = 1,
    name_prefix: str = common.DEFAULT_NAME_PREFIX,
    timeout: float = 600.0,
    template: str = "",
) -> tuple:
    log_path = run_dir / "run.log"
    captures_dir = run_dir / "captures"
    common.ensure_dir(captures_dir)
    renderdoc_dir = renderdoccmd.parent
    rdc_cmd = renderdoc_dir / "renderdoccmd.exe"
    if not rdc_cmd.is_file():
        rdc_cmd = renderdoccmd
    rdc_script = common.repo_root() / "scripts" / "rdc_report.py"
    analyze_script = common.repo_root() / "scripts" / "rdc_analyze.py"

    template_path = Path(template).expanduser() if template else (
        captures_dir / f"rdc_{common.safe_slug(kernel)}")
    before = {p.name for p in captures_dir.glob("*.rdc")}
    benchmark_args = common.build_benchmark_args(
        exe, backend, kernel, run_dir,
        shape=shape or None,
        iterations=iterations, warmup=warmup, batch=batch,
        profile_scope=scope, name_prefix=name_prefix,
    )
    command: List[str] = [
        str(rdc_cmd), "capture",
        "-c", str(template_path),
        "-w",
    ] + benchmark_args
    result = common.run_logged(
        command,
        env=common.benchmark_env(run_dir, backend=backend),
        timeout=timeout, log_path=log_path,
    )
    common.copy_manifest(run_dir)
    if not result.ok:
        return common.report_exit_code(result), {
            "error": "renderdoccmd capture failed",
            "renderdoc_command": command,
            "returncode": result.returncode,
            "output_tail": result.last_lines(30),
        }
    candidates = sorted(
        [p for p in captures_dir.glob("*.rdc") if p.name not in before],
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        candidates = sorted(captures_dir.glob("*.rdc"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "renderdoccmd produced no .rdc capture",
            "template": str(template_path),
            "output_tail": result.last_lines(30),
        }
    rdc_path = candidates[-1]

    # Existing repo parser: rdc_report.py <rdc> --json (--json is a flag).
    report_path = run_dir / "reports" / f"rdc_{common.safe_slug(kernel)}_report.json"
    report_result = _run_python(
        rdc_script,
        [str(rdc_path), "--json", "--renderdoc-cmd", str(rdc_cmd)],
        timeout=timeout, log_path=log_path,
    )
    if not report_result.ok:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "scripts/rdc_report.py failed on the capture",
            "rdc_path": str(rdc_path),
            "returncode": report_result.returncode,
            "output_tail": report_result.last_lines(30),
        }
    # rdc_report prints JSON to stdout, with --json selecting the JSON format.
    stdout = report_result.output
    json_start = stdout.find("{")
    parsed_report: Optional[Dict[str, Any]] = None
    if json_start >= 0:
        try:
            parsed_report = json.loads(stdout[json_start:])
        except ValueError:
            parsed_report = None
    if not isinstance(parsed_report, dict):
        return common.EXIT_CAPTURE_FAILED, {
            "error": "rdc_report.py did not emit valid JSON",
            "rdc_path": str(rdc_path),
            "output_tail": report_result.last_lines(30),
        }
    common.write_json(report_path, parsed_report)

    analyze_dir = run_dir / "reports" / f"rdc_analyze_{common.safe_slug(kernel)}"
    analyze_result = _run_python(
        analyze_script,
        [str(rdc_path), "-o", str(analyze_dir),
         "--renderdoc-cmd", str(rdc_cmd), "--force"],
        timeout=timeout, log_path=log_path,
    )

    labels: List[str] = []
    for key in ("kernel_labels", "debug_labels", "labels", "named_resources"):
        value = parsed_report.get(key)
        if isinstance(value, list):
            for item in value:
                text = str(item)
                if text and text not in labels:
                    labels.append(text)
    report: Dict[str, Any] = {
        "schema": common.SCHEMA_VERSION,
        "backend": backend,
        "kernel": kernel,
        "capture_path": str(rdc_path),
        "capture_bytes": rdc_path.stat().st_size,
        "profile_scope": scope,
        "kernel_labels": labels,
        "debug_labels": parsed_report.get("debug_labels", []),
        "vulkan_object_names": parsed_report.get("vulkan_object_names", []),
        "named_resources": parsed_report.get("named_resources", []),
        "rdc_report_path": str(report_path),
        "rdc_report": parsed_report,
        "rdc_analyze_dir": str(analyze_dir) if analyze_result.ok else "",
        "rdc_analyze_error": "" if analyze_result.ok else analyze_result.last_lines(10),
        "renderdoc_command": command,
    }
    out_path = run_dir / "reports" / f"renderdoc_{common.safe_slug(kernel)}.json"
    common.write_json(out_path, report)
    return common.EXIT_OK, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--scope", dest="scope", action="store_true", default=True,
                        help="use benchmark --profile-scope (default for compute-only capture)")
    parser.add_argument("--no-scope", dest="scope", action="store_false",
                        help="do not pass --profile-scope")
    parser.add_argument("--renderdoc-cmd", default="",
                        help="path to renderdoccmd(.exe); default uses RENDERDOC_DIR/PATH")
    parser.add_argument("--capture-template", default="",
                        help="capture filename template (default run_dir/captures/rdc_<kernel>)")
    args = parser.parse_args(argv)

    renderdoccmd = common.find_tool("renderdoccmd")
    if args.renderdoc_cmd:
        candidate = Path(args.renderdoc_cmd).expanduser()
        if candidate.is_file():
            renderdoccmd = candidate.resolve()
        elif (candidate / "renderdoccmd.exe").is_file():
            renderdoccmd = (candidate / "renderdoccmd.exe").resolve()
    if renderdoccmd is None:
        print("error: RenderDoc (renderdoccmd.exe) was not found; install RenderDoc "
              "or set RENDERDOC_DIR", file=sys.stderr)
        return common.EXIT_TOOL_MISSING
    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print("error: benchmark_kernel_profile executable not found", file=sys.stderr)
        return common.EXIT_TOOL_MISSING
    if args.backend not in ("dx", "vk"):
        print("error: capture_renderdoc.py supports --backend dx or vk", file=sys.stderr)
        return common.EXIT_TOOL_MISSING

    run_dir = common.prepare_run_dir(args)
    common.write_run_metadata(run_dir, args.backend, args.kernel,
                              ["capture_renderdoc.py"] + sys.argv[1:])
    rc, payload = capture(
        renderdoccmd=renderdoccmd, exe=exe, backend=args.backend,
        kernel=args.kernel, run_dir=run_dir, scope=args.scope,
        shape=args.shape, iterations=args.iterations, warmup=args.warmup,
        batch=args.batch, name_prefix=args.name_prefix, timeout=args.timeout,
        template=args.capture_template,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'RenderDoc capture failed')}", file=sys.stderr)
        print(payload.get("output_tail") or "", file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc
    print(f"Capture: {payload.get('capture_path')} ({payload.get('capture_bytes')} bytes)")
    print(f"Kernel labels: {payload.get('kernel_labels')}")
    print(f"Report: {payload.get('rdc_report_path')}")
    if args.json_path:
        common.write_json(Path(args.json_path).expanduser(), payload)
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())