#!/usr/bin/env python
"""AMD Radeon GPU Profiler / Radeon Developer Panel CLI capture.

On an AMD host this drives RadeonDeveloperPanelCLI in dispatch auto-capture
mode while benchmark_kernel_profile runs.  RGP's CLI capture syntax and report
export are host/driver dependent (the AMD gate is marked unverified on NVIDIA
hardware); when capture is not possible the script falls back to the offline
ISA path and records that gap explicitly.

Exit codes: 0 ok (or documented fallback), 2 RGP/RDP CLI missing, 3 failed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def _amd_gpu_present() -> bool:
    for gpu in common.detect_gpus():
        text = (str(gpu.get("name", "")) + " " + str(gpu.get("vendor", ""))).lower()
        if "amd" in text or "radeon" in text:
            return True
    return False


def _run_fallback_isa(
    run_dir: Path,
    kernel: str,
    arch: str,
    gpu: str,
    timeout: float,
) -> Dict[str, Any]:
    """Try the offline ISA path without a GPU capture."""
    manifest = run_dir / "shaders.jsonl"
    if not manifest.is_file():
        alt = run_dir / "artifacts" / "shaders.jsonl"
        if alt.is_file():
            manifest = alt
    if not manifest.is_file():
        return {"status": "missing_manifest", "error": "no shaders.jsonl in run directory"}
    import dump_isa
    records = common.load_manifest(manifest)
    record = common.select_manifest_entry(records, kernel)
    if record is None:
        return {"status": "kernel_not_in_manifest", "error": f"no entry for '{kernel}'"}
    try:
        rc, payload = dump_isa.dump_entry(
            manifest_path=manifest, record=record, kernel=kernel,
            gpu=gpu, arch=arch, requested_tool="auto",
            run_dir=run_dir,
            output_json=run_dir / "reports" / f"isa_{common.safe_slug(kernel)}.json",
            raw_dir=run_dir / "artifacts", timeout=timeout,
            log_path=run_dir / "run.log",
        )
    except Exception as exc:
        return {"status": "failed", "error": str(exc)}
    if rc == common.EXIT_OK:
        return {"status": "ok", "isa_report": payload.get("json_path", "")}
    return {"status": "failed", "error": payload.get("error", "dump_isa failed")}


def capture(
    *,
    rdp_cli: Path,
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    scope: bool = True,
    shape: str = "",
    iterations: int = 2,
    warmup: int = 1,
    batch: int = 1,
    name_prefix: str = common.DEFAULT_NAME_PREFIX,
    auto_capture: str = "dispatch:1:1",
    arch: str = "",
    gpu: str = "",
    timeout: float = 120.0,
) -> tuple:
    log_path = run_dir / "run.log"
    captures_dir = run_dir / "captures"
    common.ensure_dir(captures_dir)
    def ensure_manifest() -> None:
        manifest = run_dir / "shaders.jsonl"
        alt = run_dir / "artifacts" / "shaders.jsonl"
        if manifest.is_file() or alt.is_file():
            return
        common.run_benchmark_harness(
            exe, backend, kernel, run_dir, shape=shape or None,
            iterations=iterations, warmup=warmup, batch=batch,
            profile_scope=scope, name_prefix=name_prefix,
            timeout=min(timeout * 2.0, 600.0),
        )

    if not _amd_gpu_present():
        ensure_manifest()
        fallback = _run_fallback_isa(run_dir, kernel, arch, gpu, timeout)
        report: Dict[str, Any] = {
            "schema": common.SCHEMA_VERSION,
            "backend": backend,
            "kernel": kernel,
            "capture_status": "unsupported_gpu",
            "status": "fallback",
            "message": "No AMD/Radeon GPU detected on this host; RGP capture skipped.",
            "rdp_cli": str(rdp_cli),
            "fallback": fallback,
            "note": "AMD RGP/RGA capture is explicitly unverified on NVIDIA hardware.",
        }
        common.write_json(run_dir / "reports" / f"rgp_{common.safe_slug(kernel)}.json", report)
        return common.EXIT_OK, report

    benchmark_args = common.build_benchmark_args(
        exe, backend, kernel, run_dir,
        shape=shape or None, iterations=iterations, warmup=warmup,
        batch=batch, profile_scope=scope, name_prefix=name_prefix,
    )
    env = os.environ.copy()
    env.update(common.benchmark_env(run_dir, backend=backend))
    rdp_output = captures_dir / f"rgp_{common.safe_slug(kernel)}.rgp"
    rdp_command = [
        str(rdp_cli),
        "--mode", "profiling",
        "--rgp-auto-capture", auto_capture,
        "--output", str(rdp_output),
        "--process", exe.name,
    ]
    app: Optional[subprocess.Popen] = None
    try:
        common.append_log(log_path, "$ " + " ".join(benchmark_args), "")
        app = subprocess.Popen(
            [str(a) for a in benchmark_args],
            cwd=str(common.repo_root()),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # Give the benchmark a moment to create its device/queue, then attach.
        time.sleep(0.5)
        result = common.run_logged(rdp_command, timeout=timeout, log_path=log_path)
        try:
            app_out, _ = app.communicate(timeout=max(5.0, timeout))
        except subprocess.TimeoutExpired:
            app.kill()
            app_out, _ = app.communicate()
        common.append_log(log_path, "[benchmark output]", app_out or "")
    except OSError as exc:
        if app is not None:
            try:
                app.kill()
            except OSError:
                pass
        return common.EXIT_CAPTURE_FAILED, {
            "error": f"failed to launch RGP flow: {exc}",
            "rdp_command": rdp_command,
        }
    if result.ok and rdp_output.is_file():
        report = {
            "schema": common.SCHEMA_VERSION,
            "backend": backend,
            "kernel": kernel,
            "capture_status": "captured",
            "capture_path": str(rdp_output),
            "capture_bytes": rdp_output.stat().st_size,
            "rdp_command": rdp_command,
            "auto_capture": auto_capture,
            "note": "RGP report export is UI-driven; the .rgp capture is the deliverable.",
        }
        common.write_json(run_dir / "reports" / f"rgp_{common.safe_slug(kernel)}.json", report)
        return common.EXIT_OK, report
    ensure_manifest()
    fallback = _run_fallback_isa(run_dir, kernel, arch, gpu, timeout)
    report = {
        "schema": common.SCHEMA_VERSION,
        "backend": backend,
        "kernel": kernel,
        "capture_status": "failed",
        "rdp_command": rdp_command,
        "rdp_returncode": result.returncode,
        "output_tail": result.last_lines(25),
        "fallback": fallback,
    }
    common.write_json(run_dir / "reports" / f"rgp_{common.safe_slug(kernel)}.json", report)
    return common.EXIT_CAPTURE_FAILED, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_run_args(parser)
    parser.add_argument("--scope", action="store_true", default=True,
                        help="use benchmark --profile-scope (default)")
    parser.add_argument("--no-scope", dest="scope", action="store_false")
    parser.add_argument("--rgp-auto-capture", default="dispatch:1:1",
                        help="RDP CLI --rgp-auto-capture value (default dispatch:1:1)")
    parser.add_argument("--arch", default="", help="optional AMD target arch for ISA fallback")
    parser.add_argument("--gpu", default="", help="optional GPU name for ISA fallback")
    args = parser.parse_args(argv)

    rdp = common.find_tool("RadeonDeveloperPanelCLI")
    if rdp is None:
        print("error: RadeonDeveloperPanelCLI was not found; install the AMD Radeon "
              "Developer Tool Suite or set RGP_DIR", file=sys.stderr)
        return common.EXIT_TOOL_MISSING
    exe = common.default_benchmark_exe(args.exe or None)
    if exe is None:
        print("error: benchmark_kernel_profile executable not found", file=sys.stderr)
        return common.EXIT_TOOL_MISSING
    run_dir = common.prepare_run_dir(args)
    common.write_run_metadata(run_dir, args.backend, args.kernel,
                              ["capture_rgp.py"] + sys.argv[1:])
    rc, payload = capture(
        rdp_cli=rdp, exe=exe, backend=args.backend, kernel=args.kernel,
        run_dir=run_dir, scope=args.scope, shape=args.shape,
        iterations=args.iterations, warmup=args.warmup, batch=args.batch,
        name_prefix=args.name_prefix, auto_capture=args.rgp_auto_capture,
        arch=args.arch, gpu=args.gpu, timeout=args.timeout,
    )
    if rc != common.EXIT_OK:
        print(f"error: {payload.get('error', 'RGP capture failed')}", file=sys.stderr)
        print(payload.get("output_tail") or "", file=sys.stderr)
        if args.json_path:
            common.write_json(Path(args.json_path).expanduser(), payload)
        return rc
    print(f"RGP status: {payload.get('capture_status')} ({payload.get('kernel')})")
    if payload.get("capture_path"):
        print(f"Capture: {payload['capture_path']}")
    if payload.get("message"):
        print(payload["message"])
    if payload.get("fallback"):
        print(f"Fallback ISA: {payload['fallback']}")
    if args.json_path:
        common.write_json(Path(args.json_path).expanduser(), payload)
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())