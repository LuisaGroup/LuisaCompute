#!/usr/bin/env python3
"""Audit an XIR-enabled LuisaCompute build for HLSL codegen and external DXC.

This implements the configure / selected-source / link-import / artifact closure
checks of the native XIR profile:

* ``.kimix_cache/dxil_codegen_plans/06_testing_and_e2e.md`` section 4.1
  ("Configure, selected-source, and link closure");
* ``.kimix_cache/dxil_codegen_plans/08_xir_no_hlsl_no_dxc.md`` section 9
  ("Proof obligations", items 1-4).

A valid XIR build must not contain, select, link, load or ship:

* DXC SDK directory/download/compatibility configuration
  (``LUISA_COMPUTE_DX_SDK_DIR``, ``LUISA_COMPUTE_VULKAN_DXC_SDK_DIR``,
  ``LUISA_COMPUTE_ENABLE_VK_DXC_COMPATIBILITY=ON``, ``luisa_compute_dx_sdk``);
* an HLSL codegen target or source set (``common/hlsl/*``, HLSL-only DX/Vulkan
  runtime partitions, HLSL builtin generation, HLSL test/benchmark tools);
* ``dxcompiler.dll``/``libdxcompiler.so``/``dxil.dll``/``dxc`` binaries or
  generated ``*.hlsl`` files in a runtime/install tree;
* binaries importing/loading ``dxcompiler``, ``dxil.dll`` or
  ``DxcCreateInstance``.

The only permitted private DXC-derived source closure is the required
``src/ext/dxil_builder`` low-level implementation (see plan 08 section 1), so
``src/ext/dxil_builder/vendor/`` matches are explicitly allowed.

Usage examples::

    python scripts/verify_xir_no_hlsl_no_dxc.py \\
        --build-dir build-strict --bin-dir build-strict/bin

    python scripts/verify_xir_no_hlsl_no_dxc.py \\
        --build-dir build-strict --xmake-conf .xmake/xmake.conf \\
        --json strict-audit.json

Exit status is 0 for a clean audit and 1 when a violation is found. ``--no-strict``
downgrades findings to a report-only run (it still prints every FAIL) and exits 0.
"""

import argparse
import dataclasses
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

MAX_DETAILS = 25

# CMake cache variables that may only exist in the legacy (non-XIR) profile.
FORBIDDEN_CACHE_VARIABLES = (
    "LUISA_COMPUTE_DX_SDK_DIR",
    "LUISA_COMPUTE_VULKAN_DXC_SDK_DIR",
    # The DirectStorage runtime directory is deleted together with the native
    # upload path.
    "LUISA_COMPUTE_DSTORAGE_DIR",
)

# FetchContent names / stamps / target names of the historical DXC archive.
FORBIDDEN_CACHE_TOKENS = (
    "luisa_compute_dx_sdk",
    "luisa_compute_vk_sdk",
    "linux_dxc",
    # FetchContent target of the removed DirectStorage runtime archive.
    "luisa_compute_dstorage_runtime",
)

# ON-like values that turn a compatibility switch into an active dependency.
_TRUTHY = {"ON", "TRUE", "1", "YES", "Y"}

# Path-shaped substrings that must never appear in a selected compilation unit or
# build rule. Anchored patterns describe a file suffix; unanchored ones describe a
# directory that may appear anywhere in a path.
FORBIDDEN_SOURCE_PATTERNS = (
    re.compile(r"/backends/common/hlsl(?:/|$)"),
    re.compile(r"/backends/dx/[^/\s]*hlsl[^/\s]*$"),
    re.compile(r"/backends/dx/[^/\s]*shader_compiler[^/\s]*$"),
    re.compile(r"/backends/dx/[^/\s]*dxc[^/\s]*$"),
    re.compile(r"/backends/vk/[^/\s]*hlsl[^/\s]*$"),
    re.compile(r"/backends/vk/[^/\s]*dxc[^/\s]*$"),
    re.compile(r"/hlsl_codegen\.(?:cpp|cc|cxx|h|hpp)$"),
    re.compile(r"/hlsl_builtin[^/\s]*$"),
)

ALLOWED_SOURCE_SUBSTRINGS = (
    "/ext/dxil_builder/vendor/",
)

# Path-like tokens inside a build-graph line.
_PATH_TOKEN = re.compile(r"[A-Za-z0-9_.+/\\:~-]+")

# Build-graph references that prove an HLSL frontend/codegen target is still
# configured or built.
FORBIDDEN_TARGET_PATTERNS = (
    re.compile(r"(?i)hlsl[-_]codegen"),
    re.compile(r"(?i)lc_compile_builtin"),
    re.compile(r"(?i)luisa[_-]compile[_-]builtin"),
)

# External tool invocations that would compile HLSL source, plus generated HLSL
# source files referenced by the build graph.
FORBIDDEN_BUILD_TOKENS = (
    re.compile(r"(?i)(?:^|[\s\"'])(?:dxc|dxc\.exe|fxc|fxc\.exe)(?:[\s\"']|$)"),
    re.compile(r"(?i)dxil\.dll"),
    re.compile(r"(?i)dxcompiler"),
    re.compile(r"(?i)\.hlsl\b"),
    # DirectStorage runtime deployment/copy forms: the native profile never
    # fetches, extracts, copies or installs either support DLL.
    re.compile(r"(?i)dstorage\.dll"),
    re.compile(r"(?i)dstoragecore\.dll"),
    re.compile(r"(?i)dstorage\\dstorage\.h"),
    re.compile(r"(?i)DSTORAGE_(?:REQUEST|COMPRESSION|PRIORITY|MAX_QUEUE|MIN_QUEUE)"),
    re.compile(r"(?i)(?:IDStorageQueue|IDStorageFactory|IDStorageFile|IDStorageCompressionCodec)"),
)

# Artifact names that must not exist in a runtime/install/output tree.
FORBIDDEN_ARTIFACT_PATTERNS = (
    "dxcompiler.dll",
    "libdxcompiler.so",
    "libdxcompiler.dylib",
    "dxcompiler.lib",
    "dxil.dll",
    "libdxil.so",
    "libdxil.dylib",
    "dxc",
    "dxc.exe",
    "fxc.exe",
    "luisa-hlsl-codegen.*",
    "luisa_hlsl_codegen.*",
    "lc_compile_builtin.*",
    "luisa_compile_builtin.*",
    "compile_builtin.*",
    "hlsl_builtin.*",
    "dstorage.dll",
    "dstoragecore.dll",
    "*.hlsl",
)

# Names that are a violation even without a wildcard.
_FORBIDDEN_ARTIFACT_EXACT = {
    name.lower() for name in FORBIDDEN_ARTIFACT_PATTERNS if "*" not in name
}

# Imported-module / imported-symbol fragments that prove an external DXC
# compiler or validator is linked or loaded at runtime.
FORBIDDEN_IMPORTS = (
    "dxcompiler",
    "dxil.dll",
    "libdxil",
    "dxccreateinstance",
    # A DirectStorage runtime import proves the support DLL is still loaded.
    "dstorage.dll",
    "dstoragecore.dll",
    "dstoragegetfactory",
    "dstoragecreatecompressioncodec",
    "dstoragesetconfiguration",
)

BINARY_MAGIC = {
    b"MZ": "PE",
    b"\x7fELF": "ELF",
}


@dataclasses.dataclass
class Check:
    """Result of one audit check."""

    name: str
    status: str = PASS
    details: list[str] = dataclasses.field(default_factory=list)

    def add(self, message: str) -> None:
        """Record a finding and mark the check failed."""
        self.status = FAIL
        if len(self.details) < MAX_DETAILS:
            self.details.append(message)
        elif len(self.details) == MAX_DETAILS:
            self.details.append("... further findings omitted")

    def note(self, message: str) -> None:
        """Record an informational line without failing the check."""
        self.details.append(message)

    def skip(self, message: str) -> None:
        """Mark the check as not applicable, keeping already found findings."""
        if self.status != FAIL:
            self.status = SKIP
        self.details.append(message)

    @property
    def failed(self) -> bool:
        return self.status == FAIL


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _relative(path: Path) -> str:
    """Best-effort project-relative (else absolute) rendering of a path."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def _iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            yield Path(dirpath) / name


def _is_forbidden_source(path_text: str) -> bool:
    normalized = path_text.replace("\\", "/").lower()
    if any(allowed in normalized for allowed in ALLOWED_SOURCE_SUBSTRINGS):
        return False
    return any(pattern.search(normalized) for pattern in FORBIDDEN_SOURCE_PATTERNS)


# ---------------------------------------------------------------------------
# Configure closure
# ---------------------------------------------------------------------------
def check_cmake_cache(build_dir: Path | None) -> Check:
    """Reject DXC SDK directories/downloads and DXC compatibility switches."""
    check = Check("configure-closure (CMakeCache.txt)")
    if build_dir is None:
        check.skip("no --build-dir given")
        return check
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        check.skip(f"{_relative(cache)} not found")
        return check
    for lineno, line in enumerate(_read_text(cache).splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue
        if "=" not in stripped:
            continue
        variable, _, value = stripped.partition("=")
        name = variable.split(":", 1)[0].strip()
        value = value.strip()
        if name in FORBIDDEN_CACHE_VARIABLES:
            # The option must not even be declared: an XIR configuration neither
            # reads nor defaults a DXC SDK directory (plan 08 section 3).
            check.add(
                f"{cache.name}:{lineno}: forbidden DXC SDK option {name}={value}"
            )
        if (
            name == "LUISA_COMPUTE_ENABLE_VK_DXC_COMPATIBILITY"
            and value.upper() in _TRUTHY
        ):
            check.add(
                f"{cache.name}:{lineno}: forbidden Vulkan DXC compatibility switch "
                f"{name}={value}"
            )
        lowered = stripped.lower()
        token = next((t for t in FORBIDDEN_CACHE_TOKENS if t in lowered), None)
        if token is not None:
            check.add(
                f"{cache.name}:{lineno}: forbidden DXC SDK token '{token}' in the "
                f"configure configuration"
            )
    return check


def check_xmake_conf(conf_path: Path | None) -> Check:
    """Reject DXC/HLSL settings in an xmake configuration file."""
    check = Check("configure-closure (xmake.conf)")
    if conf_path is None:
        check.skip("no --xmake-conf given")
        return check
    if not conf_path.is_file():
        check.skip(f"{_relative(conf_path)} not found")
        return check
    pattern = re.compile(
        r"(?i)(\bdxc\b|dxcompiler|dxil\.dll|dx_sdk|linux_dxc|"
        r"\bhlsl\b|hlsl_codegen|compile_builtin)"
    )
    for lineno, line in enumerate(_read_text(conf_path).splitlines(), 1):
        if pattern.search(line):
            check.add(f"{conf_path.name}:{lineno}: {line.strip()}")
    return check


# ---------------------------------------------------------------------------
# Selected-source closure
# ---------------------------------------------------------------------------
def _compiled_units(build_dir: Path) -> list[str] | None:
    """Return every source file of the compilation database, or None."""
    database = build_dir / "compile_commands.json"
    if not database.is_file():
        return None
    try:
        entries = json.loads(_read_text(database))
    except json.JSONDecodeError:
        return None
    units = []
    for entry in entries:
        source = entry.get("file") if isinstance(entry, dict) else None
        if isinstance(source, str):
            units.append(source)
    return units


def check_selected_sources(build_dir: Path | None) -> Check:
    """Reject selected HLSL codegen sources and HLSL/DXC build steps."""
    check = Check("selected-source-closure (compile_commands.json/build.ninja)")
    if build_dir is None:
        check.skip("no --build-dir given")
        return check
    scanned_any = False
    units = _compiled_units(build_dir)
    if units is None:
        check.note(f"{_relative(build_dir / 'compile_commands.json')} not found")
    else:
        scanned_any = True
        for source in units:
            if _is_forbidden_source(source):
                check.add(f"compiled HLSL-only translation unit: {source}")
    ninja = build_dir / "build.ninja"
    if ninja.is_file():
        scanned_any = True
        seen_sources: set[str] = set()
        seen_tokens: set[str] = set()
        for lineno, line in enumerate(_read_text(ninja).splitlines(), 1):
            if "dxil_builder/vendor/" in line.lower().replace("\\", "/"):
                continue  # required private builder closure (plan 08 section 1)
            offending_source = next(
                (token.rstrip(":,") for token in _PATH_TOKEN.findall(line)
                 if _is_forbidden_source(token.rstrip(":,"))),
                None,
            )
            if offending_source is not None:
                key = offending_source.lower()
                if key not in seen_sources:
                    seen_sources.add(key)
                    check.add(
                        f"{ninja.name}:{lineno}: selected HLSL source "
                        f"'{offending_source}'"
                    )
                continue
            offending_token = None
            for pattern in FORBIDDEN_BUILD_TOKENS:
                match = pattern.search(line)
                if match is not None:
                    offending_token = match.group(0).strip().lower() or pattern.pattern
                    break
            if offending_token is not None and offending_token not in seen_tokens:
                seen_tokens.add(offending_token)
                check.add(
                    f"{ninja.name}:{lineno}: HLSL/DXC build step or generated "
                    f"source ({offending_token}): {line.strip()[:200]}"
                )
    else:
        check.note(f"{_relative(ninja)} not found")
    if not scanned_any:
        check.skip("no build database to scan")
    return check


def check_hlsl_targets(build_dir: Path | None) -> Check:
    """Reject configured/built HLSL codegen and compile-builtin targets."""
    check = Check("hlsl-target-closure (build graph)")
    if build_dir is None:
        check.skip("no --build-dir given")
        return check
    scanned = False
    for name in ("build.ninja", "CMakeCache.txt"):
        path = build_dir / name
        if not path.is_file():
            continue
        scanned = True
        seen_targets: set[str] = set()
        for lineno, line in enumerate(_read_text(path).splitlines(), 1):
            for pattern in FORBIDDEN_TARGET_PATTERNS:
                match = pattern.search(line)
                if match is None:
                    continue
                key = match.group(0).lower()
                if key not in seen_targets:
                    seen_targets.add(key)
                    check.add(f"{name}:{lineno}: forbidden HLSL target '{key}'")
                break
    if not scanned:
        check.skip("no build graph (build.ninja/CMakeCache.txt) found")
    return check


# ---------------------------------------------------------------------------
# Artifact closure
# ---------------------------------------------------------------------------
def _artifact_is_forbidden(path: Path) -> bool:
    name = path.name.lower()
    if name in _FORBIDDEN_ARTIFACT_EXACT:
        return True
    return any(
        fnmatch.fnmatch(name, pattern.lower())
        for pattern in FORBIDDEN_ARTIFACT_PATTERNS
    )


def check_artifacts(bin_dirs: list[Path]) -> Check:
    """Reject DXC binaries, HLSL codegen libraries and generated HLSL files."""
    check = Check("artifact-closure (runtime/output trees)")
    existing = []
    for directory in bin_dirs:
        if directory.is_dir():
            existing.append(directory)
        else:
            check.note(f"{_relative(directory)} not found")
    scanned = 0
    for directory in existing:
        for path in _iter_files(directory):
            scanned += 1
            if _artifact_is_forbidden(path):
                check.add(f"forbidden artifact: {_relative(path)}")
    if not existing:
        check.skip("no runtime/output directory to scan")
    elif scanned == 0:
        check.note("no files found in the scanned directories")
    else:
        check.note(f"scanned {scanned} files")
    return check


# ---------------------------------------------------------------------------
# Link/import closure
# ---------------------------------------------------------------------------
def _find_import_tool() -> tuple[str, str] | None:
    for candidate in ("llvm-objdump", "llvm-objdump.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved, "llvm-objdump"
    for candidate in ("dumpbin", "dumpbin.exe"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved, "dumpbin"
    return None


def _binary_flavour(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            head = handle.read(4)
    except OSError:
        return None
    for magic, flavour in BINARY_MAGIC.items():
        if head.startswith(magic):
            return flavour
    return None


def _imports_text(tool: str, path: Path) -> str | None:
    """Return the import/dependency dump of one PE/ELF binary, or None."""
    if Path(tool).name.lower().startswith("llvm-objdump"):
        command = [tool, "-p", str(path)]
    else:
        command = [tool, "/dependents", "/nologo", str(path)]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 and not completed.stdout:
        return None
    return f"{completed.stdout}\n{completed.stderr}"


def check_link_imports(bin_dirs: list[Path], limit: int = 1024) -> Check:
    """Reject binaries importing/loading dxcompiler, dxil.dll or DxcCreateInstance."""
    check = Check("link-import-closure (PE/ELF imports)")
    tool = _find_import_tool()
    if tool is None:
        check.skip("neither llvm-objdump nor dumpbin is on PATH")
        return check
    tool_path, tool_name = tool
    scanned = 0
    for directory in bin_dirs:
        if not directory.is_dir():
            continue
        for path in _iter_files(directory):
            if path.suffix.lower() not in {".exe", ".dll", ".so", ".pyd", ".lib", ".dylib"}:
                continue
            if _binary_flavour(path) is None:
                continue
            if scanned >= limit:
                check.note(f"import scan stopped after {limit} binaries")
                return check
            text = _imports_text(tool_path, path)
            scanned += 1
            if text is None:
                continue
            lowered = text.lower()
            needle = next((n for n in FORBIDDEN_IMPORTS if n in lowered), None)
            if needle is not None:
                check.add(f"{tool_name}: {_relative(path)} imports/loads '{needle}'")
    if scanned == 0:
        check.note(f"no PE/ELF binary found ({tool_name})")
    else:
        check.note(f"scanned {scanned} binaries with {tool_name}")
    return check


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _collect_bin_dirs(args: argparse.Namespace, build_dir: Path | None) -> list[Path]:
    directories: list[Path] = []
    for raw in args.bin_dir or []:
        directories.append(Path(raw).expanduser())
    if build_dir is not None:
        directories.append(build_dir / "bin")
    if not directories:
        directories.append(PROJECT_ROOT / "build" / "bin")
    unique: list[Path] = []
    seen = set()
    for directory in directories:
        key = str(directory.resolve()) if directory.exists() else str(directory)
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


def _print_report(checks: list[Check], build_dir: Path | None,
                  bin_dirs: list[Path], strict: bool) -> None:
    print("XIR no-HLSL / no-external-DXC audit")
    print(f"  project root : {PROJECT_ROOT}")
    print(f"  build dir    : {build_dir if build_dir is not None else '(none)'}")
    print(f"  bin dirs     : {', '.join(str(d) for d in bin_dirs) or '(none)'}")
    print(f"  strict       : {'yes' if strict else 'no'}")
    print()
    for index, check in enumerate(checks, 1):
        print(f"[{index}/{len(checks)}] {check.name} ... {check.status}")
        for detail in check.details:
            print(f"    {detail}")
    failed = [check.name for check in checks if check.failed]
    skipped = sum(1 for check in checks if check.status == SKIP)
    print()
    print(f"Summary: {len(checks)} checks, {len(failed)} failed, {skipped} skipped")
    if failed:
        print("FAILED checks: " + ", ".join(failed))
        print(
            "A valid XIR configuration must be native-shader-only; see "
            "08_xir_no_hlsl_no_dxc.md section 9."
        )
    else:
        print("All checks passed: no HLSL codegen and no external DXC closure.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit an XIR-enabled LuisaCompute build for HLSL codegen and "
            "external DXC (configure/source/link/artifact closure)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--build-dir",
        default=None,
        help="CMake build directory containing "
             "CMakeCache.txt/build.ninja/compile_commands.json",
    )
    parser.add_argument(
        "--xmake-conf",
        default=None,
        help="optional xmake configuration file to audit",
    )
    parser.add_argument(
        "--bin-dir",
        action="append",
        default=None,
        help="runtime/output/install directory to scan (repeatable); "
             "defaults to <build-dir>/bin",
    )
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exit non-zero when a violation is found",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="write a machine-readable report to this path",
    )
    args = parser.parse_args(argv)

    build_dir = Path(args.build_dir).expanduser() if args.build_dir else None
    if build_dir is None:
        default_build = PROJECT_ROOT / "build"
        build_dir = default_build if default_build.is_dir() else None
    if build_dir is not None and not build_dir.is_dir():
        print(f"warning: build directory {build_dir} does not exist", file=sys.stderr)
        build_dir = None
    xmake_conf = Path(args.xmake_conf).expanduser() if args.xmake_conf else None

    bin_dirs = _collect_bin_dirs(args, build_dir)

    checks = [
        check_cmake_cache(build_dir),
        check_xmake_conf(xmake_conf),
        check_selected_sources(build_dir),
        check_hlsl_targets(build_dir),
        check_artifacts(bin_dirs),
        check_link_imports(bin_dirs),
    ]

    _print_report(checks, build_dir, bin_dirs, args.strict)

    if args.json:
        report = {
            "project_root": str(PROJECT_ROOT),
            "build_dir": str(build_dir) if build_dir is not None else None,
            "bin_dirs": [str(directory) for directory in bin_dirs],
            "strict": bool(args.strict),
            "checks": [
                {
                    "name": check.name,
                    "status": check.status,
                    "details": list(check.details),
                }
                for check in checks
            ],
            "failed": [check.name for check in checks if check.failed],
            "clean": not any(check.failed for check in checks),
        }
        json_path = Path(args.json).expanduser()
        json_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nJSON report written to {json_path}")

    if any(check.failed for check in checks) and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())