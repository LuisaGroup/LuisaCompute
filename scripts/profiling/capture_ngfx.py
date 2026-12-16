#!/usr/bin/env python
"""NVIDIA Nsight Graphics CLI capture (Vulkan/DX).

Verified on this host:
* `ngfx --activity "GPU Trace Profiler" --start-after-submits 0 --max-duration-ms N
   --exe <exe> --args "<benchmark args>" --output-dir <existing dir>` produces a
   `.ngfx-gputrace` report for a headless compute run.
* `ngfx --activity "Graphics Capture" --frame-count 1 ...` injects the capture
   layer that exposes `VK_EXT_frame_boundary`; a headless compute app that
   submits a frame boundary can therefore be captured when the CLI attaches.

Metrics export is not enabled by the CLI by default; the script records a
"manual export" entry unless an export file is produced (or --auto-export is
passed).  Exit codes: 0 ok, 2 ngfx missing, 3 capture failed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


ACTIVITY_GPU_TRACE = "GPU Trace Profiler"
ACTIVITY_GRAPHICS_CAPTURE = "Graphics Capture"


def _quote_args(args: Sequence[str]) -> str:
    if len(sys.platform) > 0 and sys.platform.startswith("win"):
        return subprocess.list2cmdline([str(a) for a in args])
    import shlex
    return " ".join(shlex.quote(str(a)) for a in args)


def build_ngfx_command(
    ngfx: Path,
    exe: Path,
    benchmark_args: Sequence[str],
    output_dir: Path,
    *,
    activity: str,
    backend: str,
    frame_boundary: bool,
    profile_scope: bool,
    duration_ms: int,
    auto_export: bool,
) -> List[str]:
    is_trace = activity == "gpu-trace"
    activity_name = ACTIVITY_GPU_TRACE if is_trace else ACTIVITY_GRAPHICS_CAPTURE
    command: List[str] = [
        str(ngfx),
        "--activity", activity_name,
        "--exe", str(exe),
        "--args", _quote_args(benchmark_args),
        "--output-dir", str(output_dir),
    ]
    if is_trace:
        command += ["--start-after-submits", "0",
                    "--max-duration-ms", str(max(100, int(duration_ms)))]
        if auto_export:
            command.append("--auto-export")
    else:
        command += ["--frame-count", "1"]
    env_items: List[str] = []
    if frame_boundary and backend == "vk":
        env_items.append("LUISA_VK_FRAME_BOUNDARY=1")
    if profile_scope:
        env_items.append("LUISA_PROFILE_MARKERS=1")
    if env_items:
        command += ["--env", "; ".join(env_items) + ";"]
    return command


def capture(
    *,
    ngfx: Path,
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    activity: str = "gpu-trace",
    shape: str = "",
    iterations: int = 2,
    warmup: int = 1,
    batch: int = 1,
    frame_boundary: bool = False,
    profile_scope: bool = False,
    duration_ms: int = 3000,
    auto_export: bool = False,
    name_prefix: str = common.DEFAULT_NAME_PREFIX,
    timeout: float = 600.0,
    output_dir: Optional[Path] = None,
) -> tuple:
    log_path = run_dir / "run.log"
    ngfx_out = (Path(output_dir).expanduser() if output_dir is not None else
                run_dir / "captures" / f"ngfx_{common.safe_slug(kernel)}")
    common.ensure_dir(ngfx_out)
    # The harness itself needs artifact/stats/json paths; output paths inside
    # run_dir keep the manifest usable for ISA/analysis after capture.
    benchmark_args = [
        backend, "--kernel", kernel,
        "--iterations", str(iterations),
        "--warmup", str(warmup),
        "--batch", str(batch),
        "--name-prefix", name_prefix,
        "--json", str(run_dir / "benchmark.json"),
        "--stats-dir", str(run_dir / "stats"),
        "--artifact-dir", str(run_dir / "artifacts"),
    ]
    if shape:
        benchmark_args += ["--shape", shape]
    if profile_scope:
        benchmark_args.append("--profile-scope")
    if frame_boundary:
        benchmark_args.append("--frame-boundary")
    command = build_ngfx_command(
        ngfx, exe, benchmark_args, ngfx_out,
        activity=activity, backend=backend, frame_boundary=frame_boundary,
        profile_scope=profile_scope, duration_ms=duration_ms,
        auto_export=auto_export,
    )
    env = common.benchmark_env(run_dir, backend=backend,
                               frame_boundary=frame_boundary)
    result = common.run_logged(command, env=env, timeout=timeout, log_path=log_path)
    common.copy_manifest(run_dir)
    captures = []
    for pattern in ("*.ngfx-gputrace", "*.ngfx", "*.ngfx-capture", "*.ngfxcapture"):
        captures.extend(sorted(ngfx_out.glob(pattern)))
    captures = sorted(set(captures))
    if not result.ok or not captures:
        return common.EXIT_CAPTURE_FAILED, {
            "error": "Nsight Graphics capture failed or produced no capture file",
            "ngfx_command": command,
            "ngfx_returncode": result.returncode,
            "output_tail": result.last_lines(30),
            "output_dir": str(ngfx_out),
        }
    capture_path = captures[0]
    report: Dict[str, Any] = {
        "schema": common.SCHEMA_VERSION,
        "backend": backend,
        "kernel": kernel,
        "activity": ACTIVITY_GPU_TRACE if activity == "gpu-trace" else ACTIVITY_GRAPHICS_CAPTURE,
        "capture_path": str(capture_path),
        "capture_bytes": capture_path.stat().st_size,
        "frame_boundary": frame_boundary,
        "profile_scope": profile_scope,
        "export_status": "manual" if not auto_export else "auto-export-requested",
        "export_note": (
            "GPU Trace metrics report export is driven from the Nsight Graphics UI; "
            "the CLI capture (.ngfx-gputrace) is complete and can be opened there."
            if not auto_export else
            "Passed --auto-export; check the output directory for exported metrics files."
        ),
        "ngfx_command": command,
    }
    exported = []
    for pattern in ("*.csv", "*.json", "*.ngfx-gputrace-export", "*.ngfx-export"):
        exported.extend(sorted(ngfx_out.glob(pattern)))
    if exported:
        report["exported_files"] = [str(p) for p in exported]
        report["export_status"] = "exported"
    report_path = run_dir / "reports" / f"ngfx_{common.safe_slug(kernel)}.json"
    common.write_json(report_path, report)
    return common.EXIT_OK, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--activity", default="gpu-trace",
                        choices=["gpu-trace", "graphics-capture"],
                        help="Nsight Graphics activity (default: gpu-trace)")
    parser.add_argument("--frame-boundary", action="store_true",
                        help="pass --frame-boundary and LUISA_VK_FRAME_BOUNDARY=1")
    parser.add_argument("--profile-scope", action="store_true",
                        help="pass --profile-scope to the benchmark harness")
    parser.add_argument("--max-duration-ms", type=int, default=3000,
                        help="GPU Trace maximum duration (default: 3000)")
    parser.add_argument("--auto-export", action="store_true",
                        help="pass --auto-export to the GPU Trace Profiler activity")
    parser.add_argument("--output-dir", default="",
                        help="override capture output directory (default: run_dir/captures/ngfx_<kernel>)")
    args = parser.parse_args(argv)

    ngfx = common.require_tool("ngfx")
    if ngfx is None:
        return common.EXIT_TOOL_MISSING
    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print("error: benchmark_kernel_profile executable not found", file=sys.stderr)
        return common.EXIT_TOOL_MISSING
    run_dir = common.prepare_run_dir(args)
    common.write_run_metadata(run_dir, args.backend, args.kernel,
                              ["capture_ngfx.py"] + sys.argv[1:])
    rc, payload = capture(
        ngfx=ngfx, exe=exe, backend=args.backend, kernel=args.kernel,
        run_dir=run_dir, activity=args.activity, shape=args.shape,
        iterations=args.iterations if args.iterations > 1 else 2,
        warmup=args.warmup, batch=args.batch,
        frame_boundary=args.frame_boundary, profile_scope=args.profile_scope,
        duration_ms=args.max_duration_ms, auto_export=args.auto_export,
        name_prefix=args.name_prefix, timeout=args.timeout,
        output_dir=Path(args.output_dir).expanduser() if args.output_dir else None,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'ngfx capture failed')}", file=sys.stderr)
        print(payload.get("output_tail") or "", file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc
    print(f"Capture: {payload.get('capture_path')} ({payload.get('capture_bytes')} bytes)")
    print(f"Export status: {payload.get('export_status')} -- {payload.get('export_note')}")
    print(f"Report: {run_dir / 'reports' / ('ngfx_' + common.safe_slug(args.kernel) + '.json')}")
    if args.json_path:
        common.write_json(Path(args.json_path).expanduser(), payload)
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())