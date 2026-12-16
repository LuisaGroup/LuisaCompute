#!/usr/bin/env python
"""Discover GPUs and profiling tools on this machine.

Search order for every tool: explicit environment override (NCU_PATH, NSYS_PATH,
NGFX_PATH, PIXTOOL_PATH, RENDERDOC_DIR, RGP_DIR, RGA_PATH, CUDA_PATH,
VULKAN_SDK), then platform-standard install directories derived from environment
variables (for example ProgramFiles on Windows, newest version first), then
PATH, then a saved profiling_env.json. Known installs are preferred over PATH
so a stale SDK entry cannot shadow the newer toolkit that is installed.

Never fails because a tool is missing: it records found=false and exits 0.
Writes profiling_env.json (or the path passed via --json).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lc_prof_common as common


def build_environment_report(probe_versions: bool = True) -> Dict[str, Any]:
    gpus = common.detect_gpus()
    tools = common.probe_tools(probe_versions=probe_versions)
    report: Dict[str, Any] = {
        "schema": common.SCHEMA_VERSION,
        "generated_utc": common.utc_now_iso(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "gpus": gpus,
        "primary_gpu": common.pick_primary_gpu(gpus),
        "tools": tools,
        "env_overrides": {
            key: value
            for key, value in (
                (env_name, os.environ.get(env_name))
                for env_name in (
                    "NCU_PATH", "NSYS_PATH", "NGFX_PATH", "PIXTOOL_PATH",
                    "RENDERDOC_DIR", "RGP_DIR", "RGA_PATH", "CUDA_PATH",
                    "CUDA_HOME", "CUDA_ROOT", "VULKAN_SDK", "VK_SDK_PATH",
                    "VULKAN_SDK_PATH",
                )
            )
            if value
        },
    }
    return report


def print_summary(report: Dict[str, Any]) -> None:
    print("GPUs:")
    for index, gpu in enumerate(report.get("gpus", [])):
        print(f"  [{index}] {gpu.get('name', 'unknown')} "
              f"(vendor={gpu.get('vendor', '?')}, driver={gpu.get('driver', '?')})")
    print("Tools:")
    rows = []
    for name, info in report.get("tools", {}).items():
        status = "found" if info.get("found") else "missing"
        rows.append((name, status, info.get("version", "") or "-", info.get("path", "")))
    width = max([len(r[0]) for r in rows] + [5])
    for name, status, version, path in rows:
        print(f"  {name:<{width}}  {status:<7}  {version}")
        if path:
            print(f"  {'':<{width}}  {path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", dest="json_path", default="profiling_env.json",
                        help="output JSON path (default: profiling_env.json; use '-' for stdout)")
    parser.add_argument("--no-versions", action="store_true",
                        help="skip running each tool with --version (faster)")
    args = parser.parse_args(argv)

    report = build_environment_report(probe_versions=not args.no_versions)
    if args.json_path == "-":
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return common.EXIT_OK
    output_path = Path(args.json_path).expanduser()
    common.write_json(output_path, report)
    print_summary(report)
    print(f"\nWrote {output_path}")
    return common.EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())