---
name: project_structure
description: Project layout, module architecture, compiler pipeline, and design patterns.
---

# LuisaCompute Project Structure

Layered architecture: **Core** → **AST/XIR** → **DSL/Runtime** → **Backends**. `src/` + public headers `include/luisa/`. Dual build: CMake + XMake. Frontends: C++ and Python.

## Top-Level Directory Map

```
src/
├── ast/          AST (expressions, statements, types, function builder)
├── backends/ Plugins: CUDA, DX, Metal, Metal4, Vulkan, HIP, fallback, SIMD, remote, common, validation, tools
├── clangcxx/ Clang-based C++→GPU shader compiler (experimental)
├── core/ Foundation: types, math, logging, platform, STL wrappers
├── coro/ Coroutine (split-function) kernel schedulers
├── dsl/ Embedded C++ DSL (kernel/callable lambda tracing)
├── ext/ Third-party deps (git submodules + vendored libs)
├── gui/ Windowing, ImGui, framerate
├── osl/ Open Shading Language parser
├── py/ Python bindings (pybind11 + pure Python)
├── runtime/ Unified runtime: device, buffer, image, stream, RTX, raster
├── tests/ Unit/integration/benchmark/repro tests
├── tile/ Tile-level IR (TIRx/XIR bridges, layouts, verifier)
├── vstl/ Virtual STL: custom containers, allocators, hashes
└── xir/ Extended IR: SSA, basic blocks, passes, translators

include/luisa/ Public headers mirroring src/ layout (no py/, tests/, ext/; backends only as include/luisa/backends/{common,ext}/)

Root also has: examples/ (README pointer to LuisaComputeGallery), tutorials/, utils/, docs/, cmake/, config/, scripts/
```

## Modules

### `src/core/` — Foundation
Platform abstractions, math, logging, binary I/O, dynamic modules.
- `basic_types.cpp` — vector/matrix instantiations
- `logging.cpp` — spdlog-based logging
- `platform.cpp` — OS abstraction (paths, threads, DLL)
- `dynamic_module.cpp` — cross-platform shared library loader
- `binary_io.cpp`, `binary_file_stream.cpp` — binary serialization
- `first_fit.cpp`, `pool.cpp`, `string_scratch.cpp` — allocators/scratch buffers
- `stl/` — custom STL: `vector`, `string`, `unordered_map`, `optional`, `variant`, etc.
- `generate_swizzles.py` — swizzle codegen

### `src/vstl/` — Virtual STL
High-perf containers beyond `core/stl`: `stack_allocator`, `string_builder`, `lmdb`, `md5`, `v_guid`. Headers: `include/luisa/vstl/*` (hash maps, arenas, lockfree queues, ranges).

### `src/ast/` — Abstract Syntax Tree
DSL traces C++ lambdas → AST nodes.
- `expression.cpp` — literal, binary, unary, call, swizzle, member
- `statement.cpp` — if, loop, switch, break, return, ray_query
- `type.cpp` — scalars, vectors, matrices, buffers, textures, structs
- `function.cpp` — kernel/callable metadata
- `function_builder.cpp` — manual AST construction API
- `variable.cpp` — local variables
- `op.cpp` — `BinaryOp`, `UnaryOp`, `CallOp`
- `ast2json.cpp`, `json2ast.cpp` — AST↔JSON serialization
- `coro_suspend.cpp` — coroutine suspend node
- `constant_data.cpp`, `callable_library.cpp`, `external_function.cpp`, `function_duplicator.cpp`, `atomic_ref_node.cpp`

### `src/xir/` — Native C++ IR
SSA IR with basic blocks, instructions, optimization passes. Receives AST via `ast2xir`.
- `instructions/` — 30 files: arithmetic, memory, control flow, resource, autodiff, atomic, coro, ray_query, raster_discard, thread_group
- `passes/` — 130 pass `.cpp` sources: DCE, mem2reg, SROA, autodiff, outline, dom-tree, GEP tracing, local load/store elimination, ray-query lowering, unused callable removal, LICM, GVN, SCCP, inlining, CFG simplification (plus coro_*, loop_*, vectorization, alias/uniformity analysis)
- `translators/` — `ast2xir`, `xir2json`, `json2xir`, `xir2text`, `xir2ast`, `xir_interchange`
- `metadata/` — source locations, names, comments, curve basis
- `tests/` — XIR unit tests: `luisa_compute_xir_add_test(<name>)` builds `xir_test_<name>` from `src/xir/tests/test_<name>.cpp` (aggregate_field_bitmasks, mem2reg, debug_printer, dce, ray_query) when `LUISA_COMPUTE_ENABLE_XIR_TESTS` is set. The variable is read at `src/xir/CMakeLists.txt:220` but never declared via `option()`, so it must be set from outside (e.g. `-DLUISA_COMPUTE_ENABLE_XIR_TESTS=ON` or `scripts/options.cmake`); the targets are plain `add_executable` — no CTest registration.
- Key classes: `Module`, `Function`, `BasicBlock`, `Instruction`, `Value`, `Use`, `Builder`

### `src/dsl/` — Embedded DSL
GPU kernels via lambda tracing.
- `func.cpp` — `Kernel1D/2D/3D`, `Callable`
- `builtin.cpp` — `dispatch_id`, `thread_id`, math
- `resource.cpp` — buffer/image/volume/bindless DSL wrappers
- `local.cpp` — local/thread storage helpers
- `sugar.cpp` — `$if`, `$for`, `$while`
- `rtx/` — ray tracing: `Accel`, `Ray`, `RayQuery`, `Curve`, `TriangleHit`
- `raster/` — `RasterKernel`
- `ext/` — DSL extensions
- `soa.cpp`, `polymorphic.cpp`, `dispatch_indirect.cpp`

### `src/runtime/` — Unified Runtime
Resource management, command scheduling, RHI abstraction.
- `device.cpp`, `context.cpp` — device creation, backend loading
- `stream.cpp`, `command_list.cpp` — command batching/submission
- `buffer.cpp`, `image.cpp`, `volume.cpp` — GPU memory
- `byte_buffer.cpp`, `dispatch_buffer.cpp`, `mipmap.cpp` — auxiliary buffers
- `sparse_buffer.cpp`, `sparse_texture.cpp`, `sparse_heap.cpp`, `sparse_command_list.cpp` — sparse resources
- `bindless_array.cpp`, `swapchain.cpp`, `event.cpp`, `builtin_kernel.cpp`
- `rhi/` — `command.cpp`, `command_encoder.cpp`, `device_interface.cpp`, `resource.cpp`, `pixel.cpp` (headers: `include/luisa/runtime/rhi/`)
- `rtx/` — `accel.cpp`, `mesh.cpp`, `curve.cpp`, `motion_instance.cpp`, `procedural_primitive.cpp`
- `raster/` — `raster.cpp`, `depth_buffer.cpp`

### `src/backends/` — Backend Plugins
Dynamically loaded (`luisa-backend-<name>.dll/.so`). Each: codegen (AST/XIR→native) + compiler (NVRTC/DXC/etc.) + resources + command encoder.

| Backend | Technology |
|---|---|
| **CUDA** (`cuda/`) | AST → NVRTC, or experimental opt-in XIR → LLVM → PTX (`cuda_codegen_ast.h`, `llvm_codegen/`), plus OptiX and CUDA driver |
| **DirectX** (`dx/`) | DX12 + DXR; native XIR → DXIL via vendored DXIL builder (`src/ext/dxil_builder`, `src/backends/common/dxil/dxil_codegen/`) in CMake and default XMake; legacy HLSL DXC only in non-XIR XMake (`lc_enable_xir=false`) |
| **Metal** (`metal/`) | Metal 3 + MSL (`metal_codegen_ast.h`) |
| **Metal4** (`metal4/`) | Metal 4 AIR via LLVM codegen (`llvm_codegen/`, `metal_xir_pipeline.cpp`) |
| **Vulkan** (`vk/`) | Vulkan + SPIR-V (native XIR→SPIR-V, or experimental AST→LLVM→SPIR-V) |
| **HIP** (`hip/`) | AMD HIP + HIPRT ray tracing |
| **Fallback** (`fallback/`) | LLVM ORC JIT (`llvm::orc::LLJIT`) for XIR→LLVM shaders + Embree |
| **SIMD** (`simd/`) | Experimental CPU backend: XIR → schedule → LLVM (Embree packets) |
| **Remote** (`remote/`) | Experimental client/server backend (`remote_protocol.cpp`, `remote_server.cpp`) |
| **Common** (`common/`) | `hlsl/`, `spirv/`, `spirv_llvm/`, `native_shader/`, `rtx/`, `llvm_native_math.*`, Vulkan swapchain/instance, OIDN denoiser |
| **Validation** (`validation/`) | Debug layer |
| **Tools** (`tools/`) | Host AOT tool `lc_compile_builtin` (`main.cpp`), not a plugin backend; XMake-only target (binary `lc-compile-builtin`), created only in non-XIR XMake builds with DX or VK DXC compatibility (no CMake target) |

**Native shader injection** (`NativeShaderExt`): `include/luisa/backends/ext/native_shader_ext.h` (public API),
`src/backends/common/native_shader/native_shader_reflection.h` (shared SPIR-V reflection parser),
`src/backends/dx/DXApi/native_shader_ext.{h,cpp}` (HLSL→DXIL + DXC reflection; legacy non-XIR XMake only — excluded from CMake and `lc_enable_xir=true` XMake builds, and `NativeShaderExt` unregistered on DX when `LUISA_ENABLE_XIR`),
`src/backends/vk/native_shader_ext.{h,cpp}`, `native_shader.{h,cpp}`, `glslang_compiler.{h,cpp}`
(GLSL→SPIR-V via glslang always; HLSL→SPIR-V via DXC only when built with DXC compatibility `!LC_NO_HLSL_BUILTIN`, which is off in CMake and default XMake; Tier-B pipeline built from reflection), `src/backends/validation/native_shader_ext_impl.*`,
`src/backends/cuda/native_shader_ext.{h,cpp}`, `native_shader.{h,cpp}`, `native_shader_reflection.h`
(CUDA C++ -> PTX via NVRTC + driver-API module load; reflection from the `__global__` signature crossed
with the compiled PTX parameter layout),
and the `test_native_shader*` tests (examples moved to `LuisaComputeGallery`). Dispatch goes through
`CustomCommandUUID::NATIVE_SHADER_DISPATCH` (`NativeShaderDispatchCommand`), so the reorder pass and the per-backend
barriers use the declared per-argument `Usage`.

### `src/py/` — Python
- `lcapi.cpp` — pybind11 entry (`pybind11_add_module(lcapi ...)`); `export_*.cpp` — per-component bindings
- `luisa/` — pure Python package: `buffer.py`, `accel.py`, `autodiff.py`, `gui.py`, `types.py`
- `interop.cpp/h` — DX/VK↔CUDA device interop; `export_dlpack.cpp` + `dlpack.h` — DLPack (PyTorch) import/export

### `src/tile/` — Tile-level IR
Tile program IR, layouts, targets and verification (CMake target `luisa-compute-tile`, headers `include/luisa/tile/*`).
- `ir.cpp`, `layout.cpp`, `dimension.cpp`, `target.cpp`, `dsl.cpp`, `verifier.cpp`
- `bridge/xir/` — TileIR↔XIR bridge; `bridge/tirx/` — optional TVM TIRx bridge (`LUISA_COMPUTE_ENABLE_TILE_TIRX_BRIDGE`)

### `src/coro/` — Coroutine kernels
Split-function / coroutine kernel scheduling on top of DSL + XIR (CMake target `luisa-compute-coro`, headers `include/luisa/coro/*`).
- `coro_compile.cpp`, `coro_graph.cpp`, `coro_stub.cpp`
- `schedulers/` — `wavefront.cpp`, `graph_wavefront_policy.cpp`, `state_machine.cpp`, `persistent.cpp`

### `src/clangcxx/`, `src/osl/`, `src/gui/`, `src/ext/`
- **clangcxx**: Clang/libTooling C++→GPU compiler (experimental)
- **osl**: OSO bytecode parser for shader interop
- **gui**: Cross-platform windowing + ImGui
- **ext**: git submodules (`.gitmodules`): EASTL, glfw, glslang, imgui, pybind11, spdlog, reproc, SPIRV-Tools, spirv-headers, stb (`src/ext/stb/stb`), yyjson, xxhash, marl, HIPRT, magic_enum, llvm-downgrade, tvm, optix, tracy; vendored in-tree (not submodules): `volk/`, `half/`, `liblmdb/`, `BTree/`, `tvm_ext/`, `dxil_builder/`

### `src/tests/`
- `unit/{core,ast,dsl,runtime,xir,coro,tile,ext,fallback,simd,osl}/` — unit tests by layer
- `integration/runtime/` — cross-cutting tests (`test_rtx.cpp`, `test_raster.cpp`, `test_aot.cpp`, `test_metal_xir_air*.cpp`, …); `integration/xir/` — `test_xir2ast_roundtrip.cpp`
- `benchmark/`, `cuda/`, `repro/` — benchmarks, CUDA-specific tests, and repro tests (`ios` link tests live under `integration/runtime/ios/`)
- `common/` — shared headers (`test_device.h`, `tiny_obj_loader.h`, `tinyexr.h`, `*_test_utils.h`)
- `cxx_shaders/` — C++ shader tests
- `python/` — Python frontend tests (`test-*.py`)
- `ut/` — vendored Boost.UT single header (`ut.hpp`)
- No test sources at the `src/tests/` root; tests live under `unit/`, `integration/` (`runtime`, `xir`, `compute`, `coro`, `ml`, `rendering`, `simulation`, …), `benchmark/`, `cuda/`, `cxx_shaders/`, `repro/` (`luisa_compute_add_test` defined at `src/tests/CMakeLists.txt:19`)

## Build System

- **CMake (primary)**: root + `src/CMakeLists.txt`, targets: `luisa-compute-<name>` (`core`, `vstl`, `tile`, `ast`, `xir`, `runtime`, `dsl`, `coro`, `osl`, `gui`, `backends`, `clangcxx`), aggregate interface `compute` with alias: `luisa::compute`. Backends built by `luisa_compute_add_backend(<name>)` as `MODULE` plugins (`STATIC` on iOS) with `OUTPUT_NAME luisa-backend-<name>`. Options: `LUISA_COMPUTE_ENABLE_CUDA|DX|METAL|METAL4|VULKAN|HIP|FALLBACK|SIMD|REMOTE|DSL|GUI|CLANG_CXX|SAFE_MODE|...` (there is no `..._ENABLE_TENSOR`; the tensor module was removed). Outputs: runtime executables and shared libraries to `${CMAKE_BINARY_DIR}/bin` (`/bin/<config>` for multi-config), static/import archives to `${CMAKE_BINARY_DIR}/lib` (`/lib/<config>` for multi-config) (`scripts/setup_output_dirs.cmake`).
- **XMake (secondary)**: `xmake.lua` in root + `src/` and subdirs; module targets `lc-*` (e.g. `lc-runtime`), plugin targets `lc-backend-{dx,cuda,metal,vk,fallback}` — hip/metal4/simd/remote have no xmake targets, CMake only. Options declared as `option("lc_*")` in the root `xmake.lua` (e.g. `lc_dx_backend`, `lc_vk_backend`, `lc_cuda_backend`, `lc_metal_backend`, `lc_fallback_backend`, `lc_enable_dsl`, `lc_enable_simd`); `lc_enable_tensor` does not exist.
- **Bootstrap**: `bootstrap.py` at repo root
- **IntelliSense**: `update_intellisense.lua`

## Compiler Pipeline

```
DSL Tracing (src/dsl/, detail::FunctionBuilder)
        │
        ▼
AST (src/ast/)
        │
        ▼
ast2xir (src/xir/translators/ast2xir.cpp)
        │
        ▼
XIR Module / CFG (src/xir/) + PassPipeline (src/xir/passes/)
        │
        ▼  Backend codegen
          ├── DX: XIR → DXIL (src/backends/common/dxil/dxil_codegen/, lc-dxil-codegen / luisa-compute-dxil-codegen) via vendored DXIL builder (src/ext/dxil_builder); no HLSL/DXC in CMake or default XMake. Legacy AST → HLSL (src/backends/common/hlsl/hlsl_codegen.cpp) → DXC only in XMake with lc_enable_xir=false
          ├── Metal: AST → MSL (src/backends/metal/metal_codegen_ast.cpp)
          ├── Vulkan: XIR → SPIR-V (src/backends/common/spirv/spirv_codegen/);
                 experimental AST → LLVM → SPIR-V (src/backends/common/spirv_llvm/)
          ├── CUDA: AST → device C++ → PTX via NVRTC (cuda_codegen_ast.cpp),
                 or experimental opt-in AST → XIR → LLVM → PTX (src/backends/cuda/llvm_codegen/;
                 CMake LUISA_COMPUTE_ENABLE_EXPERIMENTAL_CUDA_LLVM_CODEGEN=ON + runtime LUISA_EXPERIMENTAL_LLVM_CODEGEN=1,
                 or non-empty XMake lc_llvm_path); autodiff does NOT require LLVM
                 (default NVRTC route lowers autodiff via XIR pass + xir2ast: src/backends/common/xir_autodiff.h, cuda_device.cpp:1668-1674)
          ├── HIP: AST → XIR → LLVM AMDGPU code object via hip_codegen_llvm (src/backends/hip/llvm_codegen/);
                 requires LLVM (LUISA_COMPUTE_ENABLE_LLVM), no AST → device C++ route
          ├── Metal4: XIR → AIR via LLVM (src/backends/metal4/llvm_codegen/)
          ├── Fallback / SIMD: XIR → LLVM (JIT / CPU packet schedule)
          └── xir2ast (src/xir/translators/xir2ast.cpp): XIR → AST, used by the DX/VK tile paths
        │
        ▼
Runtime execution (src/runtime/)
```

## Key Headers

| Header | Scope |
|---|---|
| `<luisa/luisa-compute.h>` | Universal header: Core + vstl + AST + tile + Runtime + osl, plus XIR and osl-translator headers behind `LUISA_ENABLE_XIR` and DSL/GUI/clangcxx behind `LUISA_ENABLE_DSL` / `LUISA_ENABLE_GUI` / `LUISA_ENABLE_CLANGCXX` |
| `<luisa/dsl/syntax.h>` | DSL core |
| `<luisa/dsl/sugar.h>` | Sugar macros |
| `<luisa/runtime/context.h>` | Runtime entry |
| `<luisa/runtime/device.h>` | Device & resources |

## Design Patterns

1. **RHI**: `include/luisa/runtime/rhi/` (`device_interface.h`, `command.h`, `command_encoder.h`, `resource.h`; impl in `src/runtime/rhi/`) abstracts GPU APIs into common interfaces
2. **Plugin Architecture**: Backends as runtime-loaded dynamic modules — `Context::load_backend()` / `DynamicModule::load(..., "luisa-backend-<name>")` in `src/runtime/context.cpp`
3. **RAII Resources**: Copyable reference-counted handles (`Buffer`, `Image`, `Stream`, `Accel` — copies share the underlying resource via `Resource` refcounting)
4. **Command-Based**: Work encoded as `Command` → `CommandList` → `Stream`
5. **DSL Tracing**: Operator overloading + lambda capture builds AST at definition time
6. **AST + XIR**: AST frontend tree plus native C++ SSA IR and optimization passes

## Naming

| Convention | Example |
|---|---|
| CMake target | `luisa-compute-core` |
| Backend binary | `luisa-backend-cuda` |
| PCH | `lc_dsl_pch.h` (also `lc_runtime_pch.h`, `lc_vk_pch.h`, …; there is no `lc_core_pch.h`) |
| Integration test | `test_rtx.cpp` (`src/tests/integration/runtime/`) |
| Python export | `export_runtime.cpp` |

## Maintenance

- **New backend**: `src/backends/<name>/`, implement `DeviceInterface`; add `add_subdirectory(<name>)` behind an `if (LUISA_COMPUTE_ENABLE_<NAME>)` guard in `src/backends/CMakeLists.txt`, and in `src/backends/<name>/CMakeLists.txt` call `luisa_compute_add_backend(<name> MODEL <GPU|VECTOR_CPU|SCALAR_CPU> SOURCES ...)`
- **New XIR pass**: `src/xir/passes/`, register in `src/xir/CMakeLists.txt`
- **New runtime resource**: define in `include/luisa/runtime/rhi/resource.h`, implement per-backend, expose in `runtime/` + `include/luisa/runtime/`
- `hip/`, `metal4/`, `simd/`, `remote/` backends and `clangcxx/` are OFF by default (CMake) and experimental. There is no `tensor/` module any more (`# add_subdirectory(tensor)` in `src/CMakeLists.txt`, `-- includes("tensor")` in `src/xmake.lua`); examples moved to `LuisaComputeGallery`.
