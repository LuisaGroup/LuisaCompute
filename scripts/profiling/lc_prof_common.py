#!/usr/bin/env python
"""Shared helpers for the LuisaCompute headless profiling scripts.

Stdlib only (Python 3.8+).  Every helper is importable and keeps the exit-code
contract of the profiling scripts:

* 0 -- success
* 2 -- a requested tool is missing
* 3 -- capture or parse failed (including invalid input files)

The helpers never raise across the subprocess boundary: run_logged() returns a
small result object with the return code and combined output instead of
throwing on non-zero exits or timeouts.
"""

from __future__ import annotations

import csv
import datetime
import glob
import io
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_TOOL_MISSING = 2
EXIT_CAPTURE_FAILED = 3

PROFILING_RUNS_DIR = "profiling_runs"
DEFAULT_NAME_PREFIX = "luisa_prof_"

# Environment overrides accepted by probe_env.py and find_tool().
TOOL_ENV_OVERRIDES: Dict[str, str] = {
    "ncu": "NCU_PATH",
    "nsys": "NSYS_PATH",
    "ngfx": "NGFX_PATH",
    "pixtool": "PIXTOOL_PATH",
    "renderdoccmd": "RENDERDOC_DIR",
    "ptxas": "CUDA_PATH",
    "nvdisasm": "CUDA_PATH",
    "cuobjdump": "CUDA_PATH",
    "nvcc": "CUDA_PATH",
    "dxc": "VULKAN_SDK",
    "spirv-dis": "VULKAN_SDK",
    "spirv-val": "VULKAN_SDK",
    "glslc": "VULKAN_SDK",
    "vulkaninfoSDK": "VULKAN_SDK",
    "rga": "RGA_PATH",
    "RadeonGPUAnalyzer": "RGA_PATH",
    "RadeonDeveloperPanelCLI": "RGP_DIR",
    "RadeonDeveloperServiceCLI": "RGP_DIR",
}

_TOOL_EXE_NAMES: Dict[str, str] = {
    "ncu": "ncu.exe",
    "nsys": "nsys.exe",
    "ngfx": "ngfx.exe",
    "pixtool": "pixtool.exe",
    "renderdoccmd": "renderdoccmd.exe",
    "ptxas": "ptxas.exe",
    "nvdisasm": "nvdisasm.exe",
    "cuobjdump": "cuobjdump.exe",
    "nvcc": "nvcc.exe",
    "dxc": "dxc.exe",
    "spirv-dis": "spirv-dis.exe",
    "spirv-val": "spirv-val.exe",
    "glslc": "glslc.exe",
    "vulkaninfoSDK": "vulkaninfoSDK.exe",
    "vulkaninfo": "vulkaninfo.exe",
    "rga": "rga.exe",
    "RadeonGPUAnalyzer": "RadeonGPUAnalyzer.exe",
    "RadeonDeveloperPanelCLI": "RadeonDeveloperPanelCLI.exe",
    "RadeonDeveloperServiceCLI": "RadeonDeveloperServiceCLI.exe",
    "capture_suite": "RadeonDeveloperToolSuite",
}

_TOOL_VERSION_ARGS: Dict[str, List[str]] = {
    "ncu": ["--version"],
    "nsys": ["--version"],
    "ngfx": ["--version"],
    "pixtool": ["--version"],
    "renderdoccmd": ["version"],
    "ptxas": ["--version"],
    "nvdisasm": ["--version"],
    "cuobjdump": ["--version"],
    "nvcc": ["--version"],
    "dxc": ["--version"],
    "spirv-dis": ["--version"],
    "spirv-val": ["--version"],
    "glslc": ["--version"],
    "rga": ["--version"],
    "RadeonDeveloperPanelCLI": ["--version"],
    "RadeonDeveloperServiceCLI": ["--version"],
}

_RENDERDOC_LIBRARY_NAMES = ("renderdoc.dll", "librenderdoc.so", "librenderdoc.dylib")
_TOOL_ALIASES: Dict[str, Sequence[str]] = {
    "vulkaninfoSDK": ("vulkaninfo",),
}


def _is_windows() -> bool:
    return os.name == "nt"


def _tool_executable_names(name: str) -> List[str]:
    """Return executable filenames for a tool key in platform preference order."""
    aliases = [name] + list(_TOOL_ALIASES.get(name, ()))
    names: List[str] = []
    for tool_name in aliases:
        mapped = _TOOL_EXE_NAMES.get(tool_name, tool_name)
        base = mapped[:-4] if mapped.lower().endswith(".exe") else mapped
        names += [base + ".exe", base] if _is_windows() else [base, base + ".exe"]
    return list(dict.fromkeys(names))


# ---------------------------------------------------------------------------
# Paths and small utilities
# ---------------------------------------------------------------------------

def repo_root() -> Path:
    """Return the repository root (the directory containing scripts/)."""
    return Path(__file__).resolve().parents[2]


def default_benchmark_exe(override: Optional[str] = None) -> Optional[Path]:
    """Locate benchmark_kernel_profile unless an override is provided."""
    names = _tool_executable_names("benchmark_kernel_profile")
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        # Allow passing a directory that contains the executable.
        if candidate.is_dir():
            for name in names:
                exe = candidate / name
                if exe.is_file():
                    return exe.resolve()
        return None
    root = repo_root()
    bin_dir = root / "build" / "bin"
    for name in names:
        candidate = bin_dir / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_timestamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def safe_slug(text: str) -> str:
    """Make a filesystem-safe identifier fragment."""
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "unknown")).strip("_")
    return value or "unknown"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> Path:
    ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(str(tmp), str(path))
    return path


def load_json(path: Path) -> Optional[Any]:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def read_text(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def git_rev(start: Optional[Path] = None) -> str:
    """Return the short git revision of the repository, or 'unknown'."""
    cwd = Path(start) if start is not None else repo_root()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            value = (proc.stdout or "").strip()
            if value:
                return value
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
        return result if math.isfinite(result) else None
    text = str(value).strip().replace(",", "").replace("%", "")
    if not text or text.lower() in ("n/a", "nan", "-", "unknown"):
        return None
    scale = 1.0
    suffixes = {
        "k": 1e3, "m": 1e6, "g": 1e9,
        "kb": 1024.0, "mb": 1024.0 ** 2, "gb": 1024.0 ** 3,
        "kbyte": 1024.0, "mbyte": 1024.0 ** 2, "gbyte": 1024.0 ** 3,
        "byte": 1.0, "bytes": 1.0,
        "us": 1e-3, "ms": 1.0, "ns": 1e-6, "s": 1e3,
    }
    low = text.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        if low.endswith(suffix) and len(low) > len(suffix):
            # Do not treat a trailing 's' of e.g. 'bytes' twice; the
            # longest-suffix search handles that ordering.
            number_part = text[: -len(suffix)].strip()
            try:
                return float(number_part) * suffixes[suffix]
            except ValueError:
                pass
    try:
        return float(text) * scale
    except ValueError:
        return None


def parse_unit_value(value: Any, unit: str) -> Optional[float]:
    """Scale a raw NCU CSV metric value by its companion units row.

    Returns the value in the natural base unit for the unit type:
    percentages stay percent, byte values become bytes, time values become ms.
    """
    number = _to_float(value)
    if number is None:
        return None
    u = (unit or "").strip().lower()
    if not u or u == "%":
        return number
    if u in ("kbyte", "kb"):
        return number * 1024.0
    if u in ("mbyte", "mb"):
        return number * (1024.0 ** 2)
    if u in ("gbyte", "gb"):
        return number * (1024.0 ** 3)
    if u in ("byte", "bytes"):
        return number
    if u in ("us", "microsecond", "microseconds"):
        return number / 1000.0  # ms
    if u in ("ns", "nanosecond", "nanoseconds"):
        return number / 1_000_000.0  # ms
    if u in ("ms", "millisecond", "milliseconds"):
        return number
    if u in ("s", "second", "seconds"):
        return number * 1000.0
    if u in ("cycle", "cycles", "inst", "inst/cycle", "warp", "thread", "block"):
        return number
    return number


def format_number(value: Any, digits: int = 2) -> str:
    number = _finite_number(value)
    if number is None:
        return "n/a"
    if abs(number) >= 1000.0:
        return f"{number:,.{digits}f}"
    return f"{number:.{digits}f}"


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Subprocess runner
# ---------------------------------------------------------------------------

class CommandResult:
    def __init__(self, cmd: Sequence[str], returncode: int, output: str,
                 timed_out: bool = False, error: str = "") -> None:
        self.cmd = [str(c) for c in cmd]
        self.returncode = returncode
        self.output = output
        self.timed_out = timed_out
        self.error = error

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def last_lines(self, count: int = 12) -> str:
        lines = [line for line in self.output.splitlines() if line.strip()]
        return "\n".join(lines[-count:])


def append_log(log_path: Optional[Path], header: str, text: str) -> None:
    if log_path is None:
        return
    try:
        ensure_dir(Path(log_path).parent)
        with Path(log_path).open("a", encoding="utf-8", errors="replace", newline="\n") as handle:
            handle.write(header.rstrip() + "\n")
            if text:
                handle.write(text)
                if not text.endswith("\n"):
                    handle.write("\n")
            handle.write("\n")
    except OSError:
        pass


def run_logged(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: Optional[float] = None,
    log_path: Optional[Path] = None,
    echo: bool = False,
    input_text: Optional[str] = None,
) -> CommandResult:
    """Run a command, tee its combined output into log_path, never raise."""
    cmd_list = [str(c) for c in cmd]
    append_log(log_path, f"$ {' '.join(cmd_list)}", "")
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    try:
        proc = subprocess.run(
            cmd_list,
            cwd=str(cwd) if cwd is not None else None,
            env=run_env,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        combined = (proc.stdout or "") + (proc.stderr or "")
        if proc.stdout and proc.stderr and not proc.stdout.endswith("\n"):
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        append_log(log_path, f"[exit {proc.returncode}]", combined)
        if echo and combined:
            sys.stdout.write(combined)
            if not combined.endswith("\n"):
                sys.stdout.write("\n")
        return CommandResult(cmd_list, proc.returncode, combined)
    except FileNotFoundError as exc:
        message = f"command not found: {cmd_list[0]} ({exc})"
        append_log(log_path, "[not found]", message)
        return CommandResult(cmd_list, 127, message, error=message)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        combined = out + err
        message = f"command timed out after {timeout}s"
        append_log(log_path, "[timeout]", combined + "\n" + message)
        return CommandResult(cmd_list, 124, combined + ("\n" if combined else "") + message,
                             timed_out=True, error=message)
    except OSError as exc:
        message = f"failed to run {cmd_list[0]}: {exc}"
        append_log(log_path, "[error]", message)
        return CommandResult(cmd_list, 127, message, error=message)


# ---------------------------------------------------------------------------
# Tool discovery and environment probing
# ---------------------------------------------------------------------------

def _glob_existing(patterns: Iterable[str]) -> List[Path]:
    found: List[Path] = []
    for pattern in patterns:
        for item in glob.glob(pattern, recursive=True):
            path = Path(item)
            if path.is_file():
                found.append(path)
    return found


def _windows_program_roots() -> List[Path]:
    """Return Windows program roots derived from the environment, never literals."""
    if not _is_windows():
        return []
    roots: List[Path] = []
    seen = set()
    for env_name in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        value = os.environ.get(env_name)
        if not value:
            continue
        path = Path(value).expanduser()
        key = str(path).lower()
        if key not in seen and path.is_dir():
            seen.add(key)
            roots.append(path)
    return roots


def _tool_candidate_in_dir(directory: Path, name: str) -> Optional[Path]:
    """Find a tool inside an install directory, including common app subdirs."""
    directory = Path(directory).expanduser()
    names = _tool_executable_names(name)
    for filename in names:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    for sub in ("bin", "Bin", "Contents/MacOS", "target-windows-x64",
                "target/windows-desktop-win7-x64",
                "target/windows-desktop-win10-x64"):
        for filename in names:
            candidate = directory / sub / filename
            if candidate.is_file():
                return candidate
    return None


def _known_tool_candidates(name: str) -> List[Path]:
    candidates: List[Path] = []
    exe_names = _tool_executable_names(name)
    exe = exe_names[0]
    program_roots = _windows_program_roots()
    patterns: List[str] = []

    if name == "ncu":
        for root in program_roots:
            patterns += [
                str(root / "NVIDIA Corporation" / "Nsight Compute*" / "target" /
                    "windows-desktop-win*-x64" / exe),
                str(root / "NVIDIA Corporation" / "Nsight Compute*" / "**" / exe),
                str(root / "NVIDIA Nsight Compute*" / "**" / exe),
            ]
        candidates += _glob_existing(patterns)
    elif name == "nsys":
        for root in program_roots:
            patterns += [
                str(root / "NVIDIA Corporation" / "Nsight Systems*" /
                    "target-windows-x64" / exe),
                str(root / "NVIDIA Corporation" / "Nsight Systems*" / "**" / exe),
                str(root / "NVIDIA Nsight Systems*" / "**" / exe),
            ]
        candidates += _glob_existing(patterns)
    elif name == "ngfx":
        for root in program_roots:
            patterns += [
                str(root / "NVIDIA Corporation" / "Nsight Graphics*" / "host" /
                    "windows-desktop-nomad-x64" / exe),
                str(root / "NVIDIA Corporation" / "Nsight Graphics*" / "host" /
                    "windows-desktop-win*-x64" / exe),
                str(root / "NVIDIA Corporation" / "Nsight Graphics*" / "**" / exe),
                str(root / "NVIDIA Nsight Graphics*" / "**" / exe),
            ]
        candidates += _glob_existing(patterns)
    elif name == "pixtool":
        for root in program_roots:
            patterns += [
                str(root / "Microsoft PIX" / "*" / exe),
                str(root / "Microsoft PIX" / "**" / exe),
            ]
        candidates += _glob_existing(patterns)
    elif name == "renderdoccmd":
        for root in program_roots:
            for exe_name in exe_names:
                candidates.append(root / "RenderDoc" / exe_name)
                patterns.append(str(root / "RenderDoc*" / exe_name))
        candidates += _glob_existing(patterns)
    elif name in ("ptxas", "nvdisasm", "cuobjdump", "nvcc"):
        cuda_roots: List[Path] = []
        for env_name in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
            value = os.environ.get(env_name)
            if value:
                cuda_roots.append(Path(value).expanduser())
        for root in program_roots:
            patterns.append(str(root / "NVIDIA GPU Computing Toolkit" / "CUDA" /
                                "*" / "bin" / exe))
        candidates += _glob_existing(patterns)
        for root in cuda_roots:
            for exe_name in exe_names:
                candidates.append(root / "bin" / exe_name)
                candidates.append(root / exe_name)
    elif name in ("dxc", "spirv-dis", "spirv-val", "glslc", "vulkaninfoSDK", "vulkaninfo"):
        sdk_roots: List[Path] = []
        for env_name in ("VULKAN_SDK", "VK_SDK_PATH", "VULKAN_SDK_PATH"):
            value = os.environ.get(env_name)
            if value:
                sdk_roots.append(Path(value).expanduser())
        for root in program_roots:
            for pattern in (root / "VulkanSDK" / "*" / "Bin",
                            root / "Vulkan SDK" / "*" / "Bin"):
                for item in sorted(glob.glob(str(pattern)), reverse=True):
                    sdk_roots.append(Path(item))
        for root in sdk_roots:
            for exe_name in exe_names:
                candidates.append(root / "Bin" / exe_name)
                candidates.append(root / "bin" / exe_name)
                candidates.append(root / exe_name)
    elif name in ("rga", "RadeonGPUAnalyzer", "RadeonDeveloperPanelCLI",
                  "RadeonDeveloperServiceCLI", "capture_suite"):
        suite_dirs: List[Path] = []
        for env_name in ("RGP_DIR", "RGA_PATH", "RDP_DIR"):
            value = os.environ.get(env_name)
            if value:
                p = Path(value).expanduser()
                if p.is_dir():
                    suite_dirs.append(p)
                elif p.parent.is_dir():
                    suite_dirs.append(p.parent)
        for base in program_roots:
            for pattern in (base / "AMD" / "Radeon Developer Tool Suite*",
                            base / "AMD" / "Radeon GPU Analyzer*",
                            base / "AMD" / "Radeon Developer Tool Suite"):
                for item in sorted(glob.glob(str(pattern)), reverse=True):
                    suite_dirs.append(Path(item))
        for suite in suite_dirs:
            if name == "capture_suite":
                candidates.append(suite)
                candidates.append(suite / "RadeonDeveloperToolSuite")
                candidates.append(suite / "RadeonDeveloperPanelCLI.exe")
            else:
                for exe_name in exe_names:
                    candidates.append(suite / exe_name)
                candidates.append(suite / name)
    elif name == "presentmon":
        for root in program_roots:
            patterns += [
                str(root / "NVIDIA Corporation" / "FrameViewSDK" / "bin" /
                    "PresentMon_x64.exe"),
                str(root / "PresentMon*" / "PresentMon*.exe"),
            ]
        candidates += _glob_existing(patterns)
    # Prefer the newest versioned install directory when several are present.
    unique: List[Path] = []
    seen = set()
    for candidate in sorted(candidates, key=lambda item: str(item), reverse=True):
        key = str(candidate).lower()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _resolve_tool_path(name: str, value: str) -> Optional[Path]:
    """Resolve an explicit tool path, directory, or bare command name."""
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    if path.is_dir():
        candidate = _tool_candidate_in_dir(path, name)
        return candidate.resolve() if candidate is not None else None
    looks_like_path = (os.path.isabs(value) or os.sep in value or
                       (os.altsep is not None and os.altsep in value))
    if not looks_like_path:
        which = shutil.which(value)
        if which:
            return Path(which).resolve()
        for filename in _tool_executable_names(name):
            which = shutil.which(filename)
            if which:
                return Path(which).resolve()
    return None


def _resolve_env_override(name: str) -> Optional[Path]:
    env_name = TOOL_ENV_OVERRIDES.get(name)
    if not env_name:
        return None
    value = os.environ.get(env_name)
    if not value:
        return None
    return _resolve_tool_path(name, value)


def resolve_tool(name: str, explicit: str = "") -> Optional[Path]:
    """Resolve a tool from an explicit path/name or env/install/PATH discovery."""
    if explicit:
        return _resolve_tool_path(name, explicit)
    return find_tool(name)


def find_tool(name: str, *, include_cache: bool = True) -> Optional[Path]:
    """Find a profiling tool: env override -> known install dirs -> PATH -> cache."""
    override = _resolve_env_override(name)
    if override is not None:
        return override
    candidates = _known_tool_candidates(name)
    if name == "capture_suite":
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
    # Known install directories are checked before PATH so a stale nsys/ncu on
    # PATH (e.g. an older SDK left from a previous install) cannot shadow the
    # newer toolkit that is actually installed on this machine. Only existing
    # candidates count: a missing env/CUDA/Vulkan root must not hide a tool that
    # PATH or the cache can still resolve.
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    for filename in _tool_executable_names(name):
        which = shutil.which(filename)
        if which:
            return Path(which).resolve()
    if include_cache:
        for cache_path in profiling_env_cache_paths():
            cached = load_json(cache_path)
            if isinstance(cached, dict):
                tools = cached.get("tools")
                if isinstance(tools, dict):
                    entry = tools.get(name)
                    if isinstance(entry, dict) and entry.get("path"):
                        p = Path(str(entry["path"])).expanduser()
                        if p.is_file():
                            return p.resolve()
    return None


def resolve_tool_dir(name: str) -> Optional[Path]:
    """Return the directory containing a tool or the RENDERDOC_DIR style root."""
    if name in ("renderdoc", "renderdoc_dir"):
        env = os.environ.get("RENDERDOC_DIR")
        if env:
            path = Path(env).expanduser()
            if path.is_dir():
                return path.resolve()
            if path.is_file():
                return path.resolve().parent
        tool = find_tool("renderdoccmd")
        return tool.parent if tool is not None else None
    tool = find_tool(name)
    return tool.parent if tool is not None else None


def probe_tool_version(path: Optional[Path], name: str, timeout: float = 5.0) -> str:
    if path is None:
        return ""
    args = _TOOL_VERSION_ARGS.get(name)
    if not args:
        return ""
    try:
        proc = subprocess.run(
            [str(path)] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    output = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    lines = [line for line in lines
             if not re.search(r"invalid command line|unknown option|error parsing|invalid parameter|--help", line, re.I)]
    if not lines:
        return ""
    # Prefer a line with a dotted version number; otherwise the first line.
    for line in lines:
        if re.search(r"\d+\.\d+", line):
            return line
    return lines[0]


_TOOL_NAMES = [
    "ncu", "nsys", "ngfx", "pixtool", "renderdoccmd",
    "ptxas", "nvdisasm", "cuobjdump", "nvcc",
    "dxc", "spirv-dis", "spirv-val", "glslc", "vulkaninfoSDK",
    "rga", "RadeonGPUAnalyzer", "RadeonDeveloperPanelCLI",
    "RadeonDeveloperServiceCLI",
]


def probe_tools(probe_versions: bool = True) -> "OrderedDict[str, Dict[str, Any]]":
    tools: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    for name in _TOOL_NAMES:
        path = find_tool(name)
        version = probe_tool_version(path, name) if (path and probe_versions) else ""
        tools[name] = {
            "found": path is not None,
            "path": str(path) if path is not None else "",
            "version": version,
        }
    renderdoc = resolve_tool_dir("renderdoc")
    renderdoc_lib: Optional[Path] = None
    if renderdoc is not None:
        for base in (renderdoc, renderdoc / "lib",
                     renderdoc / "Contents" / "MacOS",
                     renderdoc / "Contents" / "Frameworks"):
            for lib_name in _RENDERDOC_LIBRARY_NAMES:
                candidate = base / lib_name
                if candidate.is_file():
                    renderdoc_lib = candidate
                    break
            if renderdoc_lib is not None:
                break
    tools["renderdoc"] = {
        "found": renderdoc_lib is not None,
        "path": str(renderdoc_lib.resolve()) if renderdoc_lib is not None else "",
        "version": "",
    }
    if renderdoc is not None:
        for exe_name in _tool_executable_names("renderdoccmd"):
            candidate = renderdoc / exe_name
            if not candidate.is_file():
                continue
            if not tools["renderdoccmd"]["found"]:
                tools["renderdoccmd"]["found"] = True
                tools["renderdoccmd"]["path"] = str(candidate.resolve())
            if probe_versions and not tools["renderdoccmd"]["version"]:
                tools["renderdoccmd"]["version"] = probe_tool_version(candidate, "renderdoccmd")
            break
    presentmon = find_tool("presentmon")
    tools["presentmon"] = {
        "found": presentmon is not None,
        "path": str(presentmon) if presentmon is not None else "",
        "version": probe_tool_version(presentmon, "presentmon") if (presentmon and probe_versions) else "",
    }
    return tools


def _run_capture(cmd: Sequence[str], timeout: float = 6.0) -> str:
    try:
        proc = subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if proc.returncode == 0:
            return (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def detect_gpus() -> List[Dict[str, Any]]:
    """Best-effort GPU list from nvidia-smi and PowerShell CIM.

    Never raises; returns entries with name/driver/vendor/memory fields.
    """
    gpus: List[Dict[str, Any]] = []
    nvidia_smi = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    if nvidia_smi:
        out = _run_capture([
            nvidia_smi,
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ])
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if not parts or not parts[0]:
                continue
            entry: Dict[str, Any] = {
                "name": parts[0],
                "driver": parts[1] if len(parts) > 1 else "",
                "memory": parts[2] if len(parts) > 2 else "",
                "vendor": "NVIDIA",
                "compute_capability": parts[3] if len(parts) > 3 else "",
                "source": "nvidia-smi",
            }
            gpus.append(entry)
    # PowerShell CIM is slower but fills in non-NVIDIA adapters as well.
    if platform.system() == "Windows":
        if shutil.which("powershell") or shutil.which("pwsh"):
            ps = "powershell" if shutil.which("powershell") else "pwsh"
            script = (
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json -Compress"
            )
            out = _run_capture([ps, "-NoProfile", "-Command", script], timeout=12.0)
            try:
                parsed = json.loads(out.strip()) if out.strip() else []
            except ValueError:
                parsed = []
            if isinstance(parsed, dict):
                parsed = [parsed]
            for item in parsed if isinstance(parsed, list) else []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("Name") or "").strip()
                if not name:
                    continue
                # Avoid duplicating an nvidia-smi entry for the same adapter.
                if any(g.get("name", "").lower() == name.lower() for g in gpus):
                    continue
                lower = name.lower()
                vendor = "NVIDIA" if "nvidia" in lower else (
                    "AMD" if ("amd" in lower or "radeon" in lower) else (
                        "Intel" if "intel" in lower else "unknown"))
                gpus.append({
                    "name": name,
                    "driver": str(item.get("DriverVersion") or ""),
                    "memory": str(item.get("AdapterRAM") or ""),
                    "vendor": vendor,
                    "compute_capability": "",
                    "source": "cim",
                })
    if not gpus:
        gpus.append({
            "name": "unknown",
            "driver": "",
            "memory": "",
            "vendor": "unknown",
            "compute_capability": "",
            "source": "none",
        })
    return gpus


def pick_primary_gpu(gpus: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not gpus:
        return {"name": "unknown", "driver": "", "vendor": "unknown"}
    # Prefer a discrete NVIDIA/AMD adapter over integrated or virtual ones.
    for gpu in gpus:
        vendor = str(gpu.get("vendor", "")).upper()
        name = str(gpu.get("name", "")).lower()
        if vendor in ("NVIDIA", "AMD") and "microsoft basic" not in name:
            return dict(gpu)
    return dict(gpus[0])


def profiling_env_cache_paths() -> List[Path]:
    """Return portable locations for a saved probe_env.py JSON snapshot."""
    candidates: List[Path] = []
    seen = set()
    for path in (Path.cwd() / "profiling_env.json", repo_root() / "profiling_env.json"):
        key = str(path.absolute())
        if key not in seen:
            seen.add(key)
            candidates.append(path)
    return candidates


def load_tool_cache(path: Optional[Path] = None) -> Dict[str, Any]:
    candidates = [Path(path).expanduser()] if path else profiling_env_cache_paths()
    for candidate in candidates:
        if candidate is not None and Path(candidate).is_file():
            data = load_json(candidate)
            if isinstance(data, dict):
                return data
    return {}


# ---------------------------------------------------------------------------
# Run directories and metadata
# ---------------------------------------------------------------------------

def create_run_dir(
    backend: str,
    kernel: str,
    *,
    root: Optional[Path] = None,
    timestamp: Optional[str] = None,
    create_subdirs: bool = True,
) -> Path:
    base = Path(root) if root is not None else Path.cwd() / PROFILING_RUNS_DIR
    ensure_dir(base)
    stamp = timestamp or utc_timestamp()
    stem = f"{stamp}_{safe_slug(backend)}_{safe_slug(kernel)}"
    candidate = base / stem
    counter = 2
    while candidate.exists():
        candidate = base / f"{stem}_{counter}"
        counter += 1
    ensure_dir(candidate)
    if create_subdirs:
        for sub in ("artifacts", "captures", "reports", "stats"):
            ensure_dir(candidate / sub)
    return candidate


def collect_tool_versions(names: Optional[Sequence[str]] = None) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    targets = list(names) if names is not None else [
        "ncu", "nsys", "ngfx", "pixtool", "renderdoccmd",
        "dxc", "ptxas", "nvdisasm", "cuobjdump", "spirv-dis",
    ]
    for name in targets:
        path = find_tool(name)
        if path is not None:
            version = probe_tool_version(path, name)
            if version:
                versions[name] = version
    return versions


def write_run_metadata(
    run_dir: Path,
    backend: str,
    kernel: str,
    invocation: Sequence[str],
    *,
    extra: Optional[Dict[str, Any]] = None,
    tools: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    gpus = detect_gpus()
    primary = pick_primary_gpu(gpus)
    metadata: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "created_utc": utc_now_iso(),
        "backend": backend,
        "kernel": kernel,
        "git_rev": git_rev(),
        "gpu": {
            "name": primary.get("name", "unknown"),
            "driver": primary.get("driver", ""),
            "vendor": primary.get("vendor", ""),
            "memory": primary.get("memory", ""),
        },
        "gpus": gpus,
        "tools": tools if tools is not None else collect_tool_versions(),
        "invocation": [str(x) for x in invocation],
        "env": {
            key: os.environ.get(key)
            for key in (
                "LUISA_SHADER_MANIFEST", "LUISA_PROFILE_MARKERS",
                "LUISA_VK_FRAME_BOUNDARY", "LUISA_DUMP_SOURCE",
                "LUISA_DUMP_DXIL", "LUISA_DUMP_PTX",
            )
            if os.environ.get(key) is not None
        },
    }
    if extra:
        metadata.update(extra)
    write_json(run_dir / "run.json", metadata)
    return metadata


# ---------------------------------------------------------------------------
# Manifest handling
# ---------------------------------------------------------------------------

def load_manifest(path: Path) -> List[Dict[str, Any]]:
    """Read a shaders.jsonl manifest; invalid lines are skipped."""
    records: List[Dict[str, Any]] = []
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return records
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            records.append(item)
    return records


def select_manifest_entry(
    manifest: Sequence[Dict[str, Any]],
    kernel: str,
) -> Optional[Dict[str, Any]]:
    """Select the manifest record that best matches a user kernel selector.

    Exact matches on symbol / shader_name / ast_kernel_name win; otherwise a
    substring/prefix match is used, preferring non-init main kernels and later
    compiled records.
    """
    if not manifest or not kernel:
        return None
    target = str(kernel)
    # Exact match first (newest record wins if duplicates exist).
    for record in reversed(manifest):
        for field in ("symbol", "shader_name", "ast_kernel_name"):
            if str(record.get(field) or "") == target:
                return record
    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for index, record in enumerate(manifest):
        names = [str(record.get(f) or "") for f in ("symbol", "shader_name", "ast_kernel_name")]
        best = 0.0
        for name in names:
            if not name:
                continue
            low = name.lower()
            tlow = target.lower()
            if tlow == low:
                best = max(best, 100.0)
            elif low.startswith(tlow) or tlow in low:
                best = max(best, 60.0 - 0.01 * abs(len(low) - len(tlow)))
            elif low.endswith("_" + tlow):
                best = max(best, 55.0)
            else:
                # Token overlap after splitting on separators: every selector
                # token must appear in the record name (e.g. elementwise_init).
                tokens = [t for t in re.split(r"[^A-Za-z0-9]+", low) if t]
                if tlow in tokens:
                    best = max(best, 50.0)
                else:
                    wanted = [t for t in re.split(r"[^A-Za-z0-9]+", tlow) if t]
                    if wanted and all(t in tokens for t in wanted):
                        best = max(best, 45.0)
        if best <= 0.0:
            continue
        target_is_init = "init" in target.lower()
        record_is_init = ("_init" in str(record.get("shader_name", "")).lower() or
                          "_init_" in str(record.get("symbol", "")).lower())
        if target_is_init == record_is_init:
            best += 5.0
        elif record_is_init:
            best -= 15.0
        if str(record.get("artifact_format", "")).lower() in ("ptx", "spv", "dxil"):
            best += 1.0
        scored.append((best, index, record))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]))
    return scored[-1][2]


def manifest_artifact_path(record: Dict[str, Any], manifest_path: Optional[Path] = None) -> Optional[Path]:
    raw = str(record.get("artifact_path") or "")
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.is_file():
        return path.resolve()
    if not path.is_absolute():
        bases = []
        if manifest_path is not None:
            bases.append(Path(manifest_path).resolve().parent)
            bases.append(Path(manifest_path).resolve().parent.parent)
        bases.append(Path.cwd())
        for base in bases:
            candidate = base / path
            if candidate.is_file():
                return candidate.resolve()
    return None


def copy_manifest(run_dir: Path, source_dir: Optional[Path] = None) -> Optional[Path]:
    source = Path(source_dir) if source_dir is not None else Path(run_dir) / "artifacts"
    manifest_src = source / "shaders.jsonl"
    if not manifest_src.is_file():
        return None
    target = Path(run_dir) / "shaders.jsonl"
    if manifest_src.resolve() != target.resolve():
        shutil.copy2(str(manifest_src), str(target))
    return target


# ---------------------------------------------------------------------------
# Benchmark harness invocation
# ---------------------------------------------------------------------------

def find_benchmark_variants(exe: Path, timeout: float = 15.0) -> Dict[str, Dict[str, Any]]:
    """Parse `benchmark_kernel_profile <backend> --list`?  --list is global."""
    # The harness accepts `--list` after a backend argument; pass a harmless
    # backend (the list itself does not create a device).
    result = run_logged([str(exe), "cuda", "--list"], timeout=timeout, echo=False)
    variants: Dict[str, Dict[str, Any]] = {}
    for line in result.output.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2].isdigit():
            try:
                variants[parts[0]] = {
                    "kernel": parts[0],
                    "shape": parts[1],
                    "block_size": int(parts[2]),
                }
            except ValueError:
                continue
    return variants


def build_benchmark_args(
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Optional[Path] = None,
    *,
    shape: Optional[str] = None,
    block: Optional[int] = None,
    iterations: Optional[int] = None,
    warmup: Optional[int] = None,
    batch: Optional[int] = None,
    debug_info: bool = False,
    profile_scope: bool = False,
    frame_boundary: bool = False,
    verify_only: bool = False,
    name_prefix: str = DEFAULT_NAME_PREFIX,
    json_path: Optional[Path] = None,
    stats_dir: Optional[Path] = None,
    artifact_dir: Optional[Path] = None,
) -> List[str]:
    args: List[str] = [str(exe), backend, "--kernel", str(kernel)]
    if shape:
        args += ["--shape", str(shape)]
    if block is not None:
        args += ["--block", str(block)]
    if iterations is not None:
        args += ["--iterations", str(iterations)]
    if warmup is not None:
        args += ["--warmup", str(warmup)]
    if batch is not None:
        args += ["--batch", str(batch)]
    if debug_info:
        args.append("--debug-info")
    if profile_scope:
        args.append("--profile-scope")
    if frame_boundary:
        args.append("--frame-boundary")
    if verify_only:
        args.append("--verify-only")
    args += ["--name-prefix", str(name_prefix)]
    if run_dir is not None:
        run_dir = Path(run_dir)
        json_path = json_path or (run_dir / "benchmark.json")
        stats_dir = stats_dir or (run_dir / "stats")
        artifact_dir = artifact_dir or (run_dir / "artifacts")
    if json_path is not None:
        args += ["--json", str(json_path)]
    if stats_dir is not None:
        args += ["--stats-dir", str(stats_dir)]
    if artifact_dir is not None:
        args += ["--artifact-dir", str(artifact_dir)]
    return args


def benchmark_env(
    run_dir: Optional[Path] = None,
    *,
    backend: str = "",
    frame_boundary: bool = False,
    extra: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if run_dir is not None:
        artifacts = Path(run_dir) / "artifacts"
        ensure_dir(artifacts)
        env["LUISA_SHADER_MANIFEST"] = str(artifacts)
    if frame_boundary and backend == "vk":
        env["LUISA_VK_FRAME_BOUNDARY"] = "1"
    if extra:
        env.update(extra)
    return env


def run_benchmark_harness(
    exe: Path,
    backend: str,
    kernel: str,
    run_dir: Path,
    *,
    log_path: Optional[Path] = None,
    timeout: Optional[float] = 600.0,
    echo: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> Tuple[CommandResult, List[str], Dict[str, str]]:
    """Run benchmark_kernel_profile into run_dir and copy the manifest."""
    ensure_dir(run_dir)
    if log_path is None:
        log_path = Path(run_dir) / "run.log"
    command = build_benchmark_args(exe, backend, kernel, run_dir, **kwargs)
    env = benchmark_env(run_dir, backend=backend,
                        frame_boundary=bool(kwargs.get("frame_boundary")),
                        extra=extra_env)
    result = run_logged(command, env=env, timeout=timeout, log_path=log_path, echo=echo)
    copy_manifest(run_dir)
    return result, command, env


# ---------------------------------------------------------------------------
# NCU CSV parsing / normalization
# ---------------------------------------------------------------------------

def _parse_tuple_ints(value: Any) -> List[int]:
    text = str(value or "").strip().strip('"')
    if not text:
        return []
    nums = re.findall(r"-?\d+", text)
    return [int(n) for n in nums]


def parse_ncu_raw_csv(text: str) -> List[Dict[str, Any]]:
    """Parse `ncu --import ... --page raw --csv` into per-launch dicts.

    The raw CSV has a header row, a units row, and one value row per profiled
    launch.  Returns dicts with keys `__units__` and column-name -> raw string.
    """
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if len(rows) < 3:
        return []
    header = rows[0]
    units = rows[1] if len(rows) > 2 else [""] * len(header)
    parsed: List[Dict[str, Any]] = []
    for values in rows[2:]:
        record: Dict[str, Any] = {"__units__": {}}
        for index, name in enumerate(header):
            if not name:
                continue
            value = values[index] if index < len(values) else ""
            record[name] = value
            record["__units__"][name] = units[index] if index < len(units) else ""
        parsed.append(record)
    return parsed


def _first_metric(record: Dict[str, Any], names: Sequence[str]) -> Tuple[Optional[float], str]:
    for name in names:
        if name in record:
            units = record.get("__units__", {}).get(name, "")
            value = parse_unit_value(record.get(name), units)
            if value is not None:
                return value, units
    return None, ""


def _select_ncu_row(rows: Sequence[Dict[str, Any]], kernel: str) -> Dict[str, Any]:
    if not rows:
        return {}
    if kernel:
        target = kernel.lower()
        for row in rows:
            name = str(row.get("Kernel Name") or "").lower()
            if name == target or target in name:
                return row
    return rows[0]


def normalize_ncu_report(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    kernel: str = "",
    source_text: str = "",
    raw_csv_path: str = "",
    source_csv_path: str = "",
    ncu_report_path: str = "",
) -> Dict[str, Any]:
    """Turn parsed NCU raw rows + source page into the normalized schema."""
    row = _select_ncu_row(raw_rows, kernel)
    actual_kernel = str(row.get("Kernel Name") or kernel or "")
    units = row.get("__units__", {}) if row else {}

    def metric(names: Sequence[str], *, unit_override: Optional[str] = None) -> Optional[float]:
        for name in names:
            if name in row:
                unit = unit_override if unit_override is not None else units.get(name, "")
                value = parse_unit_value(row.get(name), unit)
                if value is not None:
                    return value
        return None

    block = _parse_tuple_ints(row.get("Block Size"))
    grid = _parse_tuple_ints(row.get("Grid Size"))
    if not block:
        launch_block = metric(["launch__block_size"])
        if launch_block is not None:
            block = [int(launch_block)]
    if not grid:
        launch_grid = metric(["launch__grid_size"])
        if launch_grid is not None:
            grid = [int(launch_grid)]

    registers = metric(["launch__registers_per_thread"])
    shared_static = metric(["launch__shared_mem_per_block_static"])
    shared_dynamic = metric(["launch__shared_mem_per_block_dynamic"])
    if shared_static is not None or shared_dynamic is not None:
        shared_bytes: Optional[float] = (shared_static or 0.0) + (shared_dynamic or 0.0)
    else:
        shared_alloc = metric(["launch__shared_mem_per_block_allocated", "launch__shared_mem_per_block"])
        shared_bytes = shared_alloc

    occupancy = metric([
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "sm__warps_active.avg.pct_of_peak_sustained_elapsed",
        "sm__maximum_warps_per_active_cycle_pct",
    ])
    sol_sm = metric([
        "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "sm__instruction_throughput.avg.pct_of_peak_sustained_elapsed",
    ])
    sol_memory = metric([
        "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "gpu__compute_memory_access_throughput.avg.pct_of_peak_sustained_elapsed",
    ])
    dram_read = metric(["dram__bytes_read.sum"])
    dram_write = metric(["dram__bytes_write.sum"])
    dram_bytes: Optional[float] = None
    if dram_read is not None or dram_write is not None:
        dram_bytes = (dram_read or 0.0) + (dram_write or 0.0)
    duration_ms = metric([
        "gpu__time_duration.avg",
        "gpu__time_duration.sum",
        "sm__cycles_elapsed.avg",
    ])

    # Stall reasons are sampled warp stall counts; normalize to percentages.
    raw_stalls: Dict[str, float] = {}
    prefix = "smsp__pcsamp_warps_issue_stalled_"
    for column, value in row.items():
        if not column.startswith(prefix) or column.endswith("_not_issued"):
            continue
        reason = column[len(prefix):]
        if not reason:
            continue
        number = _to_float(value)
        if number is not None:
            raw_stalls[reason] = number
    stall_total = sum(raw_stalls.values())
    stalls_pct: Dict[str, float] = OrderedDict()
    if stall_total > 0.0:
        for reason, count in sorted(raw_stalls.items(), key=lambda kv: kv[1], reverse=True):
            stalls_pct[reason] = round(100.0 * count / stall_total, 3)

    hotspots: List[Dict[str, Any]] = []
    source_info = parse_ncu_source_csv(source_text)
    source_rows = source_info.get("rows", [])
    if source_rows:
        # Look for a numeric sampling/stall column.
        metric_keys = [k for k in source_info.get("metric_columns", [])]
        if metric_keys:
            key = metric_keys[0]
            ranked = sorted(
                [r for r in source_rows if _to_float(r.get(key)) is not None],
                key=lambda r: _to_float(r.get(key)) or 0.0,
                reverse=True,
            )
            for r in ranked[:10]:
                hotspots.append({
                    "pc": r.get("Address", ""),
                    "sass": r.get("Source", ""),
                    "metric": _to_float(r.get(key)),
                    "metric_name": key,
                })

    selected_metrics: Dict[str, Optional[float]] = {
        "sm_throughput_pct": sol_sm,
        "memory_throughput_pct": sol_memory,
        "occupancy_pct": occupancy,
        "registers_per_thread": registers,
        "shared_mem_bytes": shared_bytes,
        "dram_bytes": dram_bytes,
        "duration_ms": duration_ms,
    }
    report: Dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "kernel": actual_kernel or kernel,
        "kernel_name": actual_kernel,
        "grid": grid,
        "block": block,
        "registers_per_thread": int(registers) if registers is not None else None,
        "shared_mem_per_block_bytes": int(shared_bytes) if shared_bytes is not None else None,
        "occupancy_pct": occupancy,
        "sol_sm_pct": sol_sm,
        "sol_memory_pct": sol_memory,
        "dram_bytes": dram_bytes,
        "dram_read_bytes": dram_read,
        "dram_write_bytes": dram_write,
        "duration_ms": duration_ms,
        "stalls": stalls_pct,
        "stall_samples": int(stall_total) if stall_total else 0,
        "hotspots": hotspots,
        "selected_metrics": selected_metrics,
        "raw_csv_path": raw_csv_path,
        "source_csv_path": source_csv_path,
        "ncu_report_path": ncu_report_path,
    }
    return report


def parse_ncu_source_csv(text: str) -> Dict[str, Any]:
    """Parse `ncu --import ... --page source --csv`.

    Returns the kernel name, header columns, rows (list of dicts), and metric
    columns (non Address/Source columns with numeric values).
    """
    reader = csv.reader(io.StringIO(text))
    raw_rows = [row for row in reader if row]
    kernel = ""
    header: List[str] = []
    data_start = 0
    for index, row in enumerate(raw_rows):
        if not row:
            continue
        if len(row) >= 2 and row[0].strip().lower() == "kernel name":
            kernel = row[1].strip()
            continue
        if row[0].strip().lower() == "address" or "source" in [
            c.strip().lower() for c in row
        ]:
            header = [c.strip() for c in row]
            data_start = index + 1
            break
    if not header:
        return {"kernel": kernel, "columns": [], "rows": [], "metric_columns": []}
    rows: List[Dict[str, Any]] = []
    for row in raw_rows[data_start:]:
        if not row or len(row) < len(header):
            continue
        item = {header[i]: (row[i] if i < len(row) else "") for i in range(len(header))}
        rows.append(item)
    metric_columns: List[str] = []
    for col in header[2:]:
        if any(_to_float(r.get(col)) is not None for r in rows):
            metric_columns.append(col)
    return {
        "kernel": kernel,
        "columns": header,
        "rows": rows,
        "metric_columns": metric_columns,
    }


# ---------------------------------------------------------------------------
# Nsight Systems SQLite parsing
# ---------------------------------------------------------------------------

def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    cur = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,))
    return cur.fetchone() is not None


def _table_columns(con: sqlite3.Connection, name: str) -> List[str]:
    return [row[1] for row in con.execute(f"PRAGMA table_info({name})")]


def parse_nsys_sqlite(
    db_path: Path,
    *,
    kernel: str = "",
) -> Dict[str, Any]:
    """Normalize a Nsight Systems SQLite export into the nsys report schema."""
    con = sqlite3.connect(str(db_path))
    try:
        strings: Dict[int, str] = {}
        if _table_exists(con, "StringIds"):
            for sid, value in con.execute("SELECT id, value FROM StringIds"):
                strings[int(sid)] = str(value)

        kernels: List[Dict[str, Any]] = []
        if _table_exists(con, "CUPTI_ACTIVITY_KIND_KERNEL"):
            cols = _table_columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_cols = [c for c in ("demangledName", "shortName", "mangledName") if c in cols]
            select_cols = ["start", "end"]
            for c in name_cols:
                select_cols.append(c)
            for c in ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ",
                      "registersPerThread", "staticSharedMemory", "dynamicSharedMemory",
                      "streamId", "correlationId"):
                if c in cols:
                    select_cols.append(c)
            query = f"SELECT {', '.join(select_cols)} FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
            for row in con.execute(query):
                record = dict(zip(select_cols, row))
                name = ""
                for c in name_cols:
                    sid = record.get(c)
                    if sid is not None and int(sid) in strings:
                        name = strings[int(sid)]
                        break
                if not name:
                    name = str(record.get("mangledName") or record.get("shortName") or "unknown")
                start = int(record.get("start") or 0)
                end = int(record.get("end") or start)
                duration_ms = max(0.0, (end - start) / 1.0e6)
                kernels.append({
                    "name": name,
                    "start_ns": start,
                    "end_ns": end,
                    "duration_ms": duration_ms,
                    "grid": [int(record.get("gridX") or 0), int(record.get("gridY") or 0),
                             int(record.get("gridZ") or 0)],
                    "block": [int(record.get("blockX") or 0), int(record.get("blockY") or 0),
                              int(record.get("blockZ") or 0)],
                    "registers_per_thread": record.get("registersPerThread"),
                    "static_shared_bytes": record.get("staticSharedMemory"),
                    "dynamic_shared_bytes": record.get("dynamicSharedMemory"),
                    "stream_id": record.get("streamId"),
                })

        aggregated: Dict[str, Dict[str, Any]] = OrderedDict()
        for item in kernels:
            name = item["name"]
            agg = aggregated.setdefault(name, {
                "name": name, "count": 0, "total_ms": 0.0,
                "min_ms": None, "max_ms": None, "mean_ms": 0.0,
                "grid": item["grid"], "block": item["block"],
                "registers_per_thread": item["registers_per_thread"],
            })
            agg["count"] += 1
            agg["total_ms"] += item["duration_ms"]
            agg["min_ms"] = item["duration_ms"] if agg["min_ms"] is None else min(
                agg["min_ms"], item["duration_ms"])
            agg["max_ms"] = item["duration_ms"] if agg["max_ms"] is None else max(
                agg["max_ms"], item["duration_ms"])
        for agg in aggregated.values():
            agg["mean_ms"] = agg["total_ms"] / agg["count"] if agg["count"] else 0.0

        selected = ""
        selected_stats: Optional[Dict[str, Any]] = None
        if kernel:
            target = kernel.lower()
            for name, agg in aggregated.items():
                low = name.lower()
                if low == target or target in low:
                    # Prefer a non-init kernel if multiple match.
                    if selected_stats is None or "_init" not in low:
                        selected = name
                        selected_stats = agg
            if selected_stats is None and aggregated:
                selected, selected_stats = next(iter(aggregated.items()))

        # Launch gaps (kernel end -> next kernel start), sorted globally.
        gaps_ms: List[float] = []
        if kernels:
            ordered = sorted(kernels, key=lambda k: k["start_ns"])
            prev_end = ordered[0]["end_ns"]
            for item in ordered[1:]:
                gap = max(0.0, (item["start_ns"] - prev_end) / 1.0e6)
                gaps_ms.append(gap)
                prev_end = max(prev_end, item["end_ns"])
        gaps_ms.sort()

        def _median(values: Sequence[float]) -> float:
            if not values:
                return 0.0
            mid = len(values) // 2
            if len(values) % 2:
                return values[mid]
            return 0.5 * (values[mid - 1] + values[mid])

        api_stats: Dict[str, Dict[str, Any]] = OrderedDict()
        if _table_exists(con, "CUPTI_ACTIVITY_KIND_RUNTIME"):
            cols = _table_columns(con, "CUPTI_ACTIVITY_KIND_RUNTIME")
            if "start" in cols and "end" in cols and "nameId" in cols:
                for start, end, name_id in con.execute(
                    "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
                ):
                    name = strings.get(int(name_id or 0), "unknown")
                    dur_ms = max(0.0, (int(end or 0) - int(start or 0)) / 1.0e6)
                    agg = api_stats.setdefault(name, {"name": name, "count": 0, "total_ms": 0.0})
                    agg["count"] += 1
                    agg["total_ms"] += dur_ms
        api_list = sorted(api_stats.values(), key=lambda a: a["total_ms"], reverse=True)

        span_ms = 0.0
        if kernels:
            span_ms = (max(k["end_ns"] for k in kernels) -
                       min(k["start_ns"] for k in kernels)) / 1.0e6
        report: Dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "kernel": selected or kernel,
            "sqlite_path": str(Path(db_path).resolve()),
            "kernel_count": len(kernels),
            "total_gpu_ms": sum(k["duration_ms"] for k in kernels),
            "gpu_span_ms": span_ms,
            "selected_kernel": selected_stats,
            "kernels": list(aggregated.values()),
            "launches": kernels[:500],
            "launch_gaps_ms": {
                "count": len(gaps_ms),
                "max": gaps_ms[-1] if gaps_ms else 0.0,
                "median": _median(gaps_ms),
                "total": sum(gaps_ms),
            },
            "api_overhead": {
                "total_ms": sum(a["total_ms"] for a in api_list),
                "top": api_list[:20],
            },
        }
        return report
    finally:
        con.close()


# ---------------------------------------------------------------------------
# PIX event-list CSV parsing
# ---------------------------------------------------------------------------

def _parse_duration_to_ms(value: Any, header: str = "") -> Optional[float]:
    number = _to_float(value)
    if number is None:
        return None
    low = header.lower()
    if "ns" in low or "(ns)" in low:
        return number / 1.0e6
    if "us" in low or "µs" in low:
        return number / 1000.0
    if "cycle" in low:
        return None
    # PIX GPU durations are often in nanoseconds or unspecified ticks.
    return number


def parse_pix_event_csv(text: str) -> Dict[str, Any]:
    """Parse `pixtool save-event-list` CSV into a normalized report."""
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = reader.fieldnames or []
    rows = [row for row in reader]
    # Find likely columns case-insensitively.
    def find_col(*needles: str) -> str:
        for needle in needles:
            for col in fieldnames:
                if col and needle in col.strip().lower():
                    return col
        return ""

    name_col = find_col("name", "event")
    duration_cols = [c for c in fieldnames if c and "duration" in c.lower()]
    duration_col = ""
    for candidate in duration_cols:
        low = candidate.lower()
        if "gpu" in low or "time" in low or "ns" in low or "us" in low:
            duration_col = candidate
            break
    if not duration_col and duration_cols:
        duration_col = duration_cols[0]
    pso_col = find_col("pso", "shader", "pipeline")
    queue_col = find_col("queue")
    global_col = find_col("global id", "globalid")

    events: List[Dict[str, Any]] = []
    dispatches: List[Dict[str, Any]] = []
    psos: List[str] = []
    for row in rows:
        if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue
        name = (row.get(name_col) or "").strip() if name_col else ""
        duration = _parse_duration_to_ms(row.get(duration_col), duration_col) if duration_col else None
        event: Dict[str, Any] = {
            "name": name,
            "duration_ms": duration,
            "queue": (row.get(queue_col) or "").strip() if queue_col else "",
            "global_id": (row.get(global_col) or "").strip() if global_col else "",
        }
        if pso_col:
            pso = (row.get(pso_col) or "").strip()
            if pso:
                event["pso"] = pso
                if pso not in psos:
                    psos.append(pso)
        events.append(event)
        low = name.lower()
        if "dispatch" in low or "compute" in low or "shader" in low or event.get("pso"):
            dispatches.append(event)
        if "luisa" in low and name not in psos and "dispatch" not in low:
            psos.append(name)

    # Scan all cells for PIX PSO/shader names as a fallback.
    for row in rows:
        for value in row.values():
            if isinstance(value, str) and "luisa" in value.lower():
                stripped = value.strip()
                if stripped and stripped not in psos:
                    psos.append(stripped)
    return {
        "schema": SCHEMA_VERSION,
        "columns": fieldnames,
        "event_count": len(events),
        "dispatches": dispatches,
        "events": events,
        "psos": psos,
    }


# ---------------------------------------------------------------------------
# Cost-model stats extraction (shared with scripts/calibrate_cost_model.py)
# ---------------------------------------------------------------------------

def extract_cost_metrics(report: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Extract the Tier-1 cost-model metric subset from a stats JSON report."""
    metrics: Dict[str, Optional[float]] = {}
    stages = report.get("stages")
    stage = stages[-1] if isinstance(stages, list) and stages and isinstance(stages[-1], dict) else None
    if stage is not None:
        alu = stage.get("alu") if isinstance(stage.get("alu"), dict) else {}
        pressure = stage.get("pressure") if isinstance(stage.get("pressure"), dict) else {}
        defects = stage.get("defects") if isinstance(stage.get("defects"), dict) else {}
        metrics["static_alu_cycles"] = _finite_number(alu.get("static_alu_cycles"))
        metrics["dynamic_alu_cycles"] = _finite_number(alu.get("dynamic_alu_cycles"))
        metrics["peak_live_regs_32b"] = _finite_number(pressure.get("peak_live_regs_32b"))
        metrics["peak_loop_live_regs_32b"] = _finite_number(
            pressure.get("peak_loop_live_regs_32b"))
        metrics["local_alloca_bytes"] = _finite_number(pressure.get("local_alloca_bytes"))
        metrics["constant_foldable_ops"] = _finite_number(defects.get("constant_foldable_ops"))
        metrics["dead_pure_instructions"] = _finite_number(defects.get("dead_pure_instructions"))
        metrics["unintended_libdevice_calls"] = _finite_number(
            defects.get("unintended_libdevice_calls"))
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


# ---------------------------------------------------------------------------
# Architecture / GPU-name helpers
# ---------------------------------------------------------------------------

def infer_nvidia_arch(gpu_name: str) -> str:
    """Map a common NVIDIA GPU marketing name to a ptxas sm_XX target."""
    name = (gpu_name or "").lower()
    if not name:
        return ""
    # Ada Lovelace (RTX 40xx, L4, L40, RTX 6000 Ada)
    if "rtx 40" in name or "l40" in name or "l4 " in name or "l4)" in name or "ada" in name:
        return "sm_89"
    # Hopper
    if "h100" in name or "h200" in name or "gh200" in name or "hopper" in name:
        return "sm_90"
    # Blackwell
    if "rtx 50" in name or "b200" in name or "gb200" in name or "blackwell" in name:
        return "sm_100"
    # Ampere / GA10x
    if "rtx 30" in name or "a100" in name or "a40" in name or "a10" in name or "a30" in name:
        if "a100" in name or "a40" in name or "a30" in name:
            return "sm_80"
        return "sm_86"
    # Turing
    if "rtx 20" in name or "t4" in name or "turing" in name:
        return "sm_75"
    # Volta
    if "v100" in name or "volta" in name:
        return "sm_70"
    # Pascal
    if "gtx 10" in name or "p100" in name or "pascal" in name:
        return "sm_61"
    return ""


def normalize_arch(arch: str) -> str:
    text = (arch or "").strip().lower()
    if not text:
        return ""
    match = re.search(r"sm_?(\d+)([a-z]?)", text)
    if match:
        return f"sm_{match.group(1)}{match.group(2)}"
    return text


def detect_nvidia_compute_capability() -> str:
    smi = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    if smi:
        out = _run_capture([smi, "--query-gpu=compute_cap", "--format=csv,noheader"])
        for line in out.splitlines():
            value = line.strip()
            if re.match(r"^\d+\.\d+$", value):
                return "sm_" + value.replace(".", "")
    return ""


# ---------------------------------------------------------------------------
# Small CLI helpers
# ---------------------------------------------------------------------------

def add_common_run_args(parser: Any) -> None:
    parser.add_argument("--run-dir", default="", help="existing profiling run directory to use")
    parser.add_argument("--out-root", default="", help="parent directory for new profiling run directories")
    parser.add_argument("--exe", default="", help="path to benchmark_kernel_profile(.exe)")
    parser.add_argument("--backend", default="cuda", help="backend: cuda, vk, or dx")
    parser.add_argument("--kernel", default="elementwise", help="kernel archetype name")
    parser.add_argument("--shape", default="", help="kernel shape variant (default: discovered)")
    parser.add_argument("--iterations", type=int, default=1, help="benchmark iterations/samples")
    parser.add_argument("--warmup", type=int, default=0, help="warmup dispatches")
    parser.add_argument("--batch", type=int, default=1, help="dispatches per sample")
    parser.add_argument("--name-prefix", default=DEFAULT_NAME_PREFIX, help="ShaderOption name prefix")
    parser.add_argument("--json", dest="json_path", default="", help="optional extra JSON output path")
    parser.add_argument("--timeout", type=float, default=600.0, help="subprocess timeout in seconds")


def prepare_run_dir(args: Any, *, timestamp: Optional[str] = None) -> Path:
    if getattr(args, "run_dir", ""):
        run_dir = ensure_dir(Path(args.run_dir).resolve())
        for sub in ("artifacts", "captures", "reports", "stats"):
            ensure_dir(run_dir / sub)
        return run_dir
    root = Path(args.out_root).resolve() if getattr(args, "out_root", "") else None
    return create_run_dir(args.backend, args.kernel, root=root, timestamp=timestamp)


def require_tool(name: str) -> Optional[Path]:
    tool = find_tool(name)
    if tool is None:
        print(f"error: required tool '{name}' was not found. "
              f"Run scripts/profiling/probe_env.py or set its environment override.",
              file=sys.stderr)
        return None
    return tool


def report_exit_code(result: CommandResult, failure_code: int = EXIT_CAPTURE_FAILED) -> int:
    if result.ok:
        return EXIT_OK
    if result.returncode == 127 and "not found" in result.output.lower():
        return EXIT_TOOL_MISSING
    return failure_code