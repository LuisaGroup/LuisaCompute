#!/usr/bin/env python
"""Microsoft PIX CLI capture/export for DX12 compute.

Verified syntax on this host:
  pixtool launch "<exe>" --command-line="<args>" --working-directory="<wd>"
           programmatic-capture --until-exit save-all-captures "<caps dir>"

When PIX playback/export is unavailable on the host (for example
D3D12EnableExperimentalFeatures fails in pixtool analysis), the .wpix capture is
still kept and the report records the export error; the profiling skill and
docs record the RenderDoc DX12 fallback for that host.

Exit codes: 0 ok, 2 pixtool missing, 3 capture/export failed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def _quote(text: str) -> str:
    value = str(text)
    if not value:
        return '""'
    if any(ch.isspace() for ch in value) or '"' in value:
        return '"' + value.replace('"', '\\"') + '"'
    return value


def _run_raw(raw_command: str, *, timeout: float, log_path: Optional[Path]) -> subprocess.CompletedProcess:
    common.append_log(log_path, "$ " + raw_command, "")
    try:
        env = dict(os.environ)
        # Capture runs opt into profiling markers (and therefore the PIX hook
        # preload) without changing the regular zero-overhead runtime default.
        env.setdefault("LUISA_PROFILE_MARKERS", "1")
        proc = subprocess.run(
            raw_command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        combined = (proc.stdout or "") + (proc.stderr or "")
        common.append_log(log_path, f"[exit {proc.returncode}]", combined)
        return proc
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        common.append_log(log_path, "[timeout]", out)
        return subprocess.CompletedProcess(raw_command, 124, out, f"timeout after {timeout}s")
    except OSError as exc:
        common.append_log(log_path, "[error]", str(exc))
        return subprocess.CompletedProcess(raw_command, 127, "", str(exc))


def _benchmark_args_for_pix(
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    *,
    shape: str,
    iterations: int,
    warmup: int,
    batch: int,
    profile_scope: bool,
    name_prefix: str,
) -> List[str]:
    args = common.build_benchmark_args(
        exe, backend, kernel, run_dir,
        shape=shape or None,
        iterations=iterations, warmup=warmup, batch=batch,
        profile_scope=profile_scope, name_prefix=name_prefix,
    )
    return args[1:]  # drop exe; --command-line carries only the arguments


def parse_pix_events_csv_text(text: str) -> Dict[str, Any]:
    return common.parse_pix_event_csv(text)


def capture(
    *,
    pixtool: Path,
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    scope: bool = True,
    frames: int = 0,
    shape: str = "",
    iterations: int = 1,
    warmup: int = 0,
    batch: int = 1,
    name_prefix: str = common.DEFAULT_NAME_PREFIX,
    timeout: float = 120.0,
) -> tuple:
    log_path = run_dir / "run.log"
    caps_dir = run_dir / "captures" / "pix"
    common.ensure_dir(caps_dir)
    working_dir = common.repo_root()
    use_scope = scope or frames <= 0
    benchmark_args = _benchmark_args_for_pix(
        exe, backend, kernel, run_dir, shape=shape, iterations=iterations,
        warmup=warmup, batch=batch, profile_scope=use_scope,
        name_prefix=name_prefix,
    )
    command_line = subprocess.list2cmdline(benchmark_args) if os.name == "nt" else " ".join(
        _quote(a) for a in benchmark_args)

    before = {p.name for p in caps_dir.glob("*.wpix")}
    target_wpix: Optional[Path] = None
    if frames > 0:
        target_wpix = caps_dir / f"pix_{common.safe_slug(kernel)}.wpix"
        raw = (
            f'{_quote(str(pixtool))} launch {_quote(str(exe))} '
            f'--command-line={_quote(command_line)} '
            f'--working-directory={_quote(str(working_dir))} '
            f'--captureFromStart take-capture --frames={int(frames)} '
            f'save-capture {_quote(str(target_wpix))}'
        )
        proc = _run_raw(raw, timeout=timeout, log_path=log_path)
        output = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode != 0 and not target_wpix.is_file():
            return common.report_exit_code(
                common.CommandResult([str(pixtool)], proc.returncode, output)), {
                "error": "pixtool frame capture failed",
                "pixtool_command": raw,
                "output_tail": output[-4000:],
            }
    else:
        raw = (
            f'{_quote(str(pixtool))} launch {_quote(str(exe))} '
            f'--command-line={_quote(command_line)} '
            f'--working-directory={_quote(str(working_dir))} '
            f'programmatic-capture --until-exit save-all-captures {_quote(str(caps_dir))}'
        )
        proc = _run_raw(raw, timeout=timeout, log_path=log_path)
        output = (proc.stdout or "") + (proc.stderr or "")
        new_files = sorted(
            [p for p in caps_dir.glob("*.wpix") if p.name not in before],
            key=lambda p: p.stat().st_mtime,
        )
        if not new_files:
            new_files = sorted(caps_dir.glob("*.wpix"), key=lambda p: p.stat().st_mtime)
        if proc.returncode != 0 or not new_files:
            return common.report_exit_code(
                common.CommandResult([str(pixtool)], proc.returncode, output)), {
                "error": "pixtool programmatic capture failed or produced no .wpix",
                "pixtool_command": raw,
                "output_tail": output[-4000:],
            }
        target_wpix = new_files[-1]

    if target_wpix is None or not target_wpix.is_file():
        return common.EXIT_CAPTURE_FAILED, {
            "error": "pixtool capture file not found",
            "captures_dir": str(caps_dir),
        }
    common.copy_manifest(run_dir)

    # Try to export the event list; some hosts fail playback with
    # E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED.  Keep the capture either way.
    event_csv = run_dir / "reports" / f"pix_{common.safe_slug(kernel)}_events.csv"
    export_cmd = (
        f'{_quote(str(pixtool))} open-capture {_quote(str(target_wpix))} '
        f'save-event-list {_quote(str(event_csv))} --counters=*'
    )
    export_proc = _run_raw(export_cmd, timeout=timeout, log_path=log_path)
    export_output = (export_proc.stdout or "") + (export_proc.stderr or "")
    export_error = ""
    parsed_events: Optional[Dict[str, Any]] = None
    if export_proc.returncode == 0 and event_csv.is_file():
        parsed_events = parse_pix_events_csv_text(
            event_csv.read_text(encoding="utf-8", errors="replace"))
    else:
        lines = [line.strip() for line in export_output.splitlines() if line.strip()]
        export_error = lines[-1] if lines else f"pixtool export exited {export_proc.returncode}"

    report: Dict[str, Any] = {
        "schema": common.SCHEMA_VERSION,
        "backend": backend,
        "kernel": kernel,
        "capture_path": str(target_wpix),
        "capture_bytes": target_wpix.stat().st_size,
        "mode": "frames" if frames > 0 else "programmatic",
        "profile_scope": use_scope,
        "event_csv": str(event_csv) if event_csv.is_file() else "",
        "export_status": "ok" if parsed_events is not None else "failed",
        "export_error": export_error,
        "export_fallback": (
            "" if parsed_events is not None else
            "PIX capture succeeded; pixtool playback/export failed on this host. "
            "Use capture_renderdoc.py --backend dx as the documented fallback, "
            "or open the .wpix on a PIX-enabled host."
        ),
        "pixtool_command": raw,
    }
    if parsed_events is not None:
        report.update({
            "event_count": parsed_events.get("event_count", 0),
            "dispatches": parsed_events.get("dispatches", []),
            "events": parsed_events.get("events", [])[:500],
            "psos": parsed_events.get("psos", []),
            "columns": parsed_events.get("columns", []),
        })
    report_path = run_dir / "reports" / f"pix_{common.safe_slug(kernel)}.json"
    common.write_json(report_path, report)
    return common.EXIT_OK, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--scope", "--profile-scope", dest="scope", action="store_true",
                        help="use benchmark --profile-scope programmatic capture (default)")
    parser.add_argument("--frames", type=int, default=0,
                        help="capture N frames with take-capture instead of programmatic capture")
    parser.add_argument("--strict-export", action="store_true",
                        help="return exit 3 when capture succeeded but export failed")
    args = parser.parse_args(argv)

    pixtool = common.require_tool("pixtool")
    if pixtool is None:
        return common.EXIT_TOOL_MISSING
    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print("error: benchmark_kernel_profile executable not found", file=sys.stderr)
        return common.EXIT_TOOL_MISSING
    run_dir = common.prepare_run_dir(args)
    common.write_run_metadata(run_dir, args.backend, args.kernel,
                              ["capture_pixtool.py"] + sys.argv[1:])
    rc, payload = capture(
        pixtool=pixtool, exe=exe, backend=args.backend, kernel=args.kernel,
        run_dir=run_dir, scope=args.scope or args.frames <= 0,
        frames=args.frames, shape=args.shape, iterations=args.iterations,
        warmup=args.warmup, batch=args.batch,
        name_prefix=args.name_prefix, timeout=args.timeout,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'pixtool capture failed')}", file=sys.stderr)
        print(payload.get("output_tail") or "", file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc
    print(f"Capture: {payload.get('capture_path')} ({payload.get('capture_bytes')} bytes)")
    if payload.get("export_status") == "ok":
        print(f"Events: {payload.get('event_count', 0)}, PSOs: {payload.get('psos', [])}")
    else:
        print(f"warning: PIX export failed: {payload.get('export_error')}")
        print(payload.get("export_fallback", ""))
    if args.json_path:
        common.write_json(Path(args.json_path).expanduser(), payload)
    if args.strict_export and payload.get("export_status") != "ok":
        return common.EXIT_CAPTURE_FAILED
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
