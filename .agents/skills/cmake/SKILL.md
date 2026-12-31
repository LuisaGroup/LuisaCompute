---
name: cmake
description: CMake build options, custom functions, and backend patterns for LuisaCompute.
---

# CMake Build Guide

**Requirements**: CMake 3.26+, Ninja (recommended), C++20 compiler (MSVC/Clang/GCC).

## Quick Start

```bash
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix dist
```

**Platform specifics**:

Linux:
```bash
export CC=clang-20 CXX=clang++-20
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release
```

macOS:
```bash
export PATH="$PATH:/opt/homebrew/opt/llvm/bin"
export CC=/opt/homebrew/opt/llvm/bin/clang
export CXX=/opt/homebrew/opt/llvm/bin/clang++
export SDKROOT=$(xcrun --show-sdk-path)
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release
```

Windows: Requires VS Developer Command Prompt. Or use Python bootstrap:
```python
import bootstrap
bootstrap.prepare_msvc_environment()
```

### `scripts/agent_windows_cmake.py`

One-shot configure + build + verify on Windows using the repository defaults.

```bash
# Full pipeline: configure → build → verify
python scripts/agent_windows_cmake.py

# Individual steps
python scripts/agent_windows_cmake.py --config          # configure only
python scripts/agent_windows_cmake.py --build           # build only
python scripts/agent_windows_cmake.py --verify          # check key .lib/.dll outputs
python scripts/agent_windows_cmake.py --clean           # clear CMake cache

# Options
python scripts/agent_windows_cmake.py --type Debug      # Debug build
python scripts/agent_windows_cmake.py -j 8              # limit parallel jobs
python scripts/agent_windows_cmake.py --clean --config  # clean re-configure
```

Auto-finds `cmake` and `ninja` (PATH → `.deps/` → pip). Auto-prepares MSVC environment via `vswhere`. Verifies: `SPIRV-Tools-opt.lib`, `SPIRV-Tools.lib`, `luisa-ast.dll`, `luisa-core.dll`.

## Build Options

| Option | Default | Description |
|---|---|---|
| `CMAKE_BUILD_TYPE` | - | `Release` / `Debug` / `RelWithDebInfo` / `MinSizeRel` (single-config generators default to `Release`, `scripts/setup_output_dirs.cmake:16-18`) |
| `LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION` | OFF | Relocatable CPack distribution build; also turns developer-feature defaults OFF (`CMakeLists.txt:45-58`) |
| `LUISA_COMPUTE_ENABLE_DSL` | ON | C++ DSL |
| `LUISA_COMPUTE_ENABLE_CUDA` | ON | CUDA backend |
| `LUISA_COMPUTE_ENABLE_METAL` | ON | Metal backend (macOS only) |
| `LUISA_COMPUTE_ENABLE_METAL4` | OFF | Independent Metal4 XIR→LLVM→AIR backend (Apple + Clang; requires LLVM 22 or 23; offline `metal`/`metallib` CLI tools optional, only gating precompiled tex-compress metallibs; iOS cross-script requires LLVM 22) |
| `LUISA_COMPUTE_ENABLE_DX` | ON | DirectX backend (Windows only) |
| `LUISA_COMPUTE_ENABLE_VULKAN` | ON | Vulkan backend |
| `LUISA_COMPUTE_ENABLE_HIP` | OFF | HIP backend (work in progress) |
| `LUISA_COMPUTE_ENABLE_FALLBACK` | ON (OFF in package-distribution builds) | Native C++ fallback backend (requires LLVM + Embree, `src/backends/fallback/CMakeLists.txt:11-30`) |
| `LUISA_COMPUTE_ENABLE_GUI` | ON | GUI support (GLFW/ImGui) |
| `LUISA_COMPUTE_ENABLE_CUDA_EXT_LCUB` | OFF | CUDA extension: LCUB |
| `LUISA_COMPUTE_ENABLE_CLANG_CXX` | OFF | ClangTooling-based C++ shading language |
| `LUISA_COMPUTE_ENABLE_SIMD` | OFF | Experimental SIMD CPU backend (`src/backends/simd/`) |
| `LUISA_COMPUTE_ENABLE_REMOTE` | OFF | Experimental C++ remote backend (`src/backends/remote/`) |
| `LUISA_COMPUTE_ENABLE_TILE_TIRX_BRIDGE` | OFF | Native C++ TileIR to TVM TIRx bridge |
| `LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV` | ON | Native XIR-to-SPIR-V codegen path for Vulkan |
| `LUISA_COMPUTE_ENABLE_SPIRV_CODEGEN` | ON when Vulkan is ON, OFF otherwise | Offline XIR-to-SPIR-V codegen (`luisa-compute-spirv`, glslang, SPIRV-Tools) independent of the Vulkan backend; `FATAL_ERROR` if OFF while Vulkan is enabled |
| `LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV` | OFF | Experimental AST→LLVM SPIR-V path; requires LLVM's native `SPIRV` target |
| `LUISA_COMPUTE_VULKAN_ENABLE_DXC_COMPATIBILITY` | OFF | Legacy switch; setting `ON` raises a configure-time `FATAL_ERROR` under strict XIR (at least one of `VK_XIR_SPIRV` / `VK_AST_LLVM_SPIRV` must be ON when Vulkan is enabled) |
| `LUISA_COMPUTE_BUILD_TESTS` | ON in master project (OFF in package-distribution) | Build tests and tutorials (examples moved to `LuisaComputeGallery`) |
| `LUISA_COMPUTE_BUILD_IOS_LINK_TESTS` | OFF | Build unsigned iOS backend static-link smoke bundles (`test_ios_metal_link`, `test_ios_metal4_link`, aggregate `luisa-ios-link-tests`); requires iOS toolchain |
| `LUISA_COMPUTE_ENABLE_SAFE_MODE` | OFF | Runtime safe mode |
| `LUISA_COMPUTE_ENABLE_UNITY_BUILD` | OFF | Unity build |
| `LUISA_COMPUTE_ENABLE_SANITIZERS` | OFF | Address/UB sanitizers |
| `LUISA_COMPUTE_ENABLE_LTO` | OFF | Link-time optimization (release builds only) |
| `LUISA_COMPUTE_ENABLE_SCCACHE` | ON (checked pre-`project()`, so effectively ON on MSVC too in standalone builds if `sccache` is found) | Use `sccache` compiler launcher |
| `LUISA_COMPUTE_ENABLE_DX_CUDA_INTEROP` / `LUISA_COMPUTE_ENABLE_VK_CUDA_INTEROP` | ON (developer builds) | CUDA interop in the DX / Vulkan backends when `CUDAToolkit` is available |
| `LUISA_COMPUTE_CHECK_BACKEND_DEPENDENCIES` | ON | Auto-disable backends with missing dependencies |
| `LUISA_COMPUTE_ENABLE_WAYLAND` | OFF (Linux) | Wayland support in GUI/Vulkan swapchains |
| `LUISA_COMPUTE_USE_SYSTEM_LIBS` | OFF (ON in package-distribution builds) | Prefer system libraries; also enables per-lib `USE_SYSTEM_*` overrides |
| `LUISA_COMPUTE_DOWNLOAD_OIDN` | OFF | Download OpenImageDenoise |
| `LUISA_COMPUTE_DOWNLOAD_NVCOMP` | OFF (if CUDA) | Download nvCOMP for CUDA decompression |

`LUISA_COMPUTE_USE_SYSTEM_*` options exist for `STL`, `GLFW`, `LMDB`, `REPROC`, `SPDLOG`, `XXHASH`, `YYJSON`, `MAGIC_ENUM`, and `MARL` (`CMakeLists.txt:173-181`; `STL` defaults to ON, the rest follow `LUISA_COMPUTE_USE_SYSTEM_LIBS`). Defaults above are root `option()` defaults when `scripts/options.cmake` is absent (running `bootstrap.py` generates `scripts/options.cmake`, which overrides defaults for 9 options and leaves `FALLBACK`, `METAL4`, `CUDA_EXT_LCUB`, and `SAFE_MODE` unset).

`LUISA_COMPUTE_ENABLE_SCCACHE` and `LUISA_COMPUTE_ENABLE_LTO` are declared in `scripts/setup_compilation.cmake:60,76` (not the root file); LTO is gated by `check_ipo_supported` and only sets `CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE` / `_RELWITHDEBINFO` / `_MINSIZEREL`.

The two Vulkan SPIR-V codegen options are mutually exclusive: `CMakeLists.txt:153-157`,
`src/backends/CMakeLists.txt:3-8`, and `src/backends/vk/CMakeLists.txt:167-171` raise a
`FATAL_ERROR` if both are ON (and `vk/CMakeLists.txt:71-76` raises if both are OFF). The
LLVM path links `luisa-compute-spirv-llvm` (`src/backends/common/spirv_llvm/CMakeLists.txt:152`)
plus the common `luisa-compute-spirv` support library (`STATIC`,
`src/backends/common/spirv/CMakeLists.txt:10`) for disassembler/validation utilities
(`src/backends/vk/CMakeLists.txt:177-184`; `reconcile_spirv_target_features` at
`optimizer.cpp:1289,1371` is XIR-only).

**Minimal build** (no GPU/fallback backends):
```bash
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release \
  -D LUISA_COMPUTE_ENABLE_DX=OFF \
  -D LUISA_COMPUTE_ENABLE_METAL=OFF \
  -D LUISA_COMPUTE_ENABLE_CUDA=OFF \
  -D LUISA_COMPUTE_ENABLE_VULKAN=OFF \
  -D LUISA_COMPUTE_ENABLE_FALLBACK=OFF
cmake --build build
```

CI jobs are defined in `.github/workflows/build-cmake.yml`: all three platforms configure with `-G Ninja -D LUISA_COMPUTE_ENABLE_PACKAGE_DISTRIBUTION=<ON|OFF> -D CMAKE_BUILD_TYPE=<Release|Debug>`, and the macOS job additionally passes `-D LUISA_COMPUTE_ENABLE_VULKAN=OFF -D LUISA_COMPUTE_ENABLE_UNITY_BUILD=OFF`. Release jobs then run `cmake --build build --target luisa-compute-package-e2e` (`cmake/LuisaComputeCPack.cmake:78`).

## Target Naming

| Prefix | Example | Purpose |
|---|---|---|
| `luisa-compute-<module>` | `luisa-compute-core` | Internal library |
| `luisa-compute-backend-<name>` | `luisa-compute-backend-cuda` | Backend plugin (output: `luisa-backend-<name>`) |
| `luisa-compute-ext-<name>` | `luisa-compute-ext-btree` | Third-party ext |
| `luisa::compute` | Alias | Interface target for all core modules |

## Module Hierarchy

```
luisa-compute-include (INTERFACE, header-only)
  → luisa-compute-ext (INTERFACE, third-party deps)
    → luisa-compute-core
      → luisa-compute-ast
        → luisa-compute-xir
      → luisa-compute-runtime (links ast; PRIVATE luisa-compute-vstl)
        → luisa-compute-dsl, luisa-compute-gui (gui links runtime + dsl)
luisa-compute-backends (INTERFACE aggregator: each luisa_compute_add_backend target links ast/runtime/gui/dsl and registers itself via add_dependencies)
```

These libraries follow `BUILD_SHARED_LIBS`: ordinary desktop builds force it
ON, while iOS forces it OFF so the signed app contains static core/runtime/XIR
and backend slices.

The umbrella target is `compute`, aliased as `luisa::compute` (`src/CMakeLists.txt:55-75`); it links `luisa-compute-core`, `-tile`, `-ast`, `-xir`, `-dsl`, `-osl`, `-runtime`, `-gui`, `-backends`, `-coro`, `-clangcxx`, plus `luisa-compute-cuda-ext-lcub` when `LUISA_COMPUTE_ENABLE_CUDA_EXT_LCUB` is ON. `luisa-compute-vstl` is an `OBJECT` helper (`src/vstl/CMakeLists.txt:11`) linked PRIVATE by `luisa-compute-runtime` (`src/runtime/CMakeLists.txt:50-52`), not by `compute`.

## Custom CMake Functions

### `luisa_compute_add_backend(name [MODEL <GPU|VECTOR_CPU|SCALAR_CPU>] [SOURCES <srcs...>] [SUPPORT_DIR dir] [BUILTIN_DIR dir])`
**File**: `src/backends/CMakeLists.txt:11`.
Creates a backend `MODULE` target named `luisa-compute-backend-<name>` on desktop
platforms and a `STATIC` target on iOS (`CMAKE_SYSTEM_NAME STREQUAL "iOS"`). It
links `luisa-compute-ast`, `luisa-compute-runtime`, `luisa-compute-gui`, and (when
`LUISA_COMPUTE_ENABLE_DSL` is ON) `luisa-compute-dsl`. Desktop output is named
`luisa-backend-<name>` (`OUTPUT_NAME`, `EXPORT_NAME backend_<name>`) and runtime
artifacts are installed to `bin/`. If `SUPPORT_DIR` is given, its contents are
copied next to the runtime outputs (`$<TARGET_FILE_DIR:luisa-compute-core>`) and
installed to `bin/`. A `BUILTIN_DIR` keyword is parsed but currently unused by the
function body.
```cmake
luisa_compute_add_backend(cuda MODEL GPU SOURCES ${LUISA_COMPUTE_CUDA_SOURCES}) # src/backends/cuda/CMakeLists.txt:79
luisa_compute_add_backend(dx MODEL GPU SOURCES ${LC_BACKEND_DX_SOURCES})
```

### `luisa_compute_install(target [SOURCES <srcs...>])`
**File**: `src/CMakeLists.txt:14`. Installs `luisa-compute-<target>` into the
`LuisaComputeTargets` export with `LIBRARY`/`ARCHIVE` → `${CMAKE_INSTALL_LIBDIR}`
and `RUNTIME` → `${CMAKE_INSTALL_BINDIR}`. The `SOURCES` keyword is accepted by the
call sites but ignored by the function.
```cmake
luisa_compute_install(core SOURCES ${LUISA_COMPUTE_CORE_SOURCES})
```

### `luisa_compute_add_executable(name [sources...])`
**File**: `src/CMakeLists.txt:77`. Wraps `add_executable(${name} ${ARGN})` (extra
arguments are the sources) and links `luisa::compute` PRIVATE.
```cmake
luisa_compute_add_executable(test_basic_traits unit/core/test_basic_traits.cpp)
```

### `luisa_compute_add_test(name source [LABELS ...] [ARGS ...])`
**File**: `src/tests/CMakeLists.txt:19`. Builds one standalone executable per
source (via `luisa_compute_add_executable`) and adds `./` and `./common` to its
include paths. With `LABELS`, registers a CTest entry; `ARGS` becomes the test's
argv, used to pin a backend for a GPU integration test (e.g. `ARGS metal4`,
`ARGS simd`). Without `LABELS`, it just builds the binary and any
device test is invoked manually with a backend argument.
```cmake
luisa_compute_add_test(test_basic_traits unit/core/test_basic_traits.cpp LABELS "unit;unit_core")
luisa_compute_add_test(test_vk_cuda_kernel_launch integration/runtime/test_vk_cuda_kernel_launch.cpp)  # no CTest
luisa_compute_add_test(test_tile_xir_runtime_gpu_dx unit/tile/bridge/test_xir_runtime_gpu.cpp LABELS "integration;integration_tile_xir;integration_dx" ARGS dx)
```

> Examples (and their CMake helpers) moved to `LuisaComputeGallery`; `luisa_compute_add_example` and `luisa_example_pair_link` do not exist in this repository.

## Backend Plugin Build

Desktop backends are built as `MODULE` runtime-loadable libraries:
```cmake
luisa_compute_add_backend(cuda SOURCES ${LUISA_COMPUTE_CUDA_SOURCES})
```

Key: output renamed to `luisa-backend-<name>`, installed to `bin/`. Device-lib embedding is done by each backend's own `CMakeLists.txt` through the `luisa_embed_device_lib` host tool (`utils/CMakeLists.txt:2`; e.g. `src/backends/cuda/CMakeLists.txt:6-11`) — `luisa_compute_add_backend` itself does not embed anything.

On iOS, the same helper emits a static backend. CI validates both Metal and
Metal4 static-link closures with `scripts/build_ios_library.sh` (application
examples and device-conformance bundles moved to `LuisaComputeGallery`; the old
`scripts/build_ios_metal4.sh` / `scripts/audit_ios_bundles.sh` scripts require
Gallery sources and target options/targets that no longer exist in this repo):

```bash
scripts/build_ios_llvm.sh \
  --host-llvm-prefix "$(brew --prefix llvm@22)"
scripts/build_ios_library.sh --backend metal4 \
  --llvm-dir cmake-build-llvm22-ios/lib/cmake/llvm
scripts/build_ios_library.sh --backend metal
```

`build_ios_llvm.sh` downloads the official LLVM 22.1.8 source when needed and
uses CMake/Ninja with `arm64-apple-ios<deployment>` host/default triples.
`build_ios_library.sh` configures with `-G Xcode`,
`-DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO`, and
`-DLUISA_COMPUTE_BUILD_IOS_LINK_TESTS=ON`, builds `luisa-ios-link-tests`, and
verifies the output with `scripts/audit_ios_link_test.sh`.

Metal4 user shaders and fixed runtime builtins are LLVM/AIR. BC6H/BC7 fixed
support sources are compiled to target-specific metallibs by `xcrun metal`
and `metallib` at build time; the runtime embeds and loads only their binary
bytes.

## Third-Party Extension Pattern

Each `src/ext/<lib>/` (pattern from `src/ext/CMakeLists.txt:283-310`):
```cmake
if (LUISA_COMPUTE_USE_SYSTEM_<LIB>)
    find_package(<LIB> REQUIRED)
    target_link_libraries(luisa-compute-ext INTERFACE <target>)
    target_compile_definitions(luisa-compute-ext INTERFACE LUISA_USE_SYSTEM_<LIB>=1)
else()
    add_subdirectory(<lib>)
    target_link_libraries(luisa-compute-ext INTERFACE <target>)
    luisa_compute_install_extension(<target> INCLUDE <lib>/include/<LIB>)
endif()
```
`luisa_compute_install_extension(target [INCLUDE dir] [INCLUDES dirs...] [HEADER_FILES files...] [HEADER_DESTINATION dir])` is defined in `src/ext/CMakeLists.txt:243` and installs the target plus its headers to `${CMAKE_INSTALL_INCLUDEDIR}/luisa/ext`.

## Output & RPATH

```
${CMAKE_BINARY_DIR}/bin  → Runtime + library outputs (DLLs/.so/.dylib, executables)
${CMAKE_BINARY_DIR}/lib  → Archive outputs (static libs, import libs, PDBs)
```

Per `scripts/setup_output_dirs.cmake:1-14`; multi-config generators (e.g. Xcode, VS) write `bin/<config>` and `lib/<config>` instead.

Install layout: headers → `${CMAKE_INSTALL_INCLUDEDIR}/luisa` (`CMakeLists.txt:323-326`), libraries → `${CMAKE_INSTALL_LIBDIR}` and runtime binaries → `${CMAKE_INSTALL_BINDIR}` (`luisa_compute_install`, `src/CMakeLists.txt:14-20`), CMake package files (`LuisaComputeConfig.cmake`, `LuisaComputeTargets.cmake`) → `LUISA_COMPUTE_INSTALL_CMAKEDIR`, which defaults to `${CMAKE_INSTALL_LIBDIR}/cmake/LuisaCompute` (`CMakeLists.txt:267-270`, `367-381`). RPATH is set from `CMakeLists.txt:244-249`.

- **macOS**: `@loader_path`, `@loader_path/../bin`, `@loader_path/../lib`
- **Linux**: `$ORIGIN`, `$ORIGIN/../bin`, `$ORIGIN/../lib`
