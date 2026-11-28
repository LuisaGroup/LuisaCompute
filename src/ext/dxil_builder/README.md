# `dxil_builder` — Lightweight Cross-Platform DXIL Builder

`src/ext/dxil_builder` provides a self-contained C++20 `luisa::dxil::Builder` API for constructing, optimizing (`O0`–`O3`), legalizing, serializing, validating, retail-hashing, and disassembling DirectX Intermediate Language (DXIL) shader containers on both **Windows** and **Linux**, without Clang, HLSL parsing, or an external `dxcompiler`/`dxil` runtime dependency.

## Architecture

The extension is split into two targets for strict ABI and symbol isolation (allowing coexistence with LuisaCompute's LLVM 22 in the same process):

| Layer | XMake Target | CMake Target | Output | Properties |
|---|---|---|---|---|
| **Core** | `lc-dxil-builder-core` | `luisa-compute-ext-dxil-builder-core` | `luisa-ext-dxil-builder-core` (static) | C++17 / C11, hidden visibility, `-fno-rtti`, exceptions ON, no unity build, `DXC_DISABLE_ALLOCATOR_OVERRIDES=1`, zero `lc-core` dependency |
| **Facade** | `lc-dxil-builder` | `luisa-compute-ext-dxil-builder` (`luisa::dxil-builder`) | `luisa-ext-dxil-builder` (shared) | C++20, links `lc-core` `PUBLIC` and core `PRIVATE`, `noexcept` boundary (zero project `throw`), Linux `exports.map` + `--exclude-libs,ALL` + `-Bsymbolic` |

## Directory Layout

- `include/dxil_builder/` — Pure C++20 public headers (`dxil_config.h`, `dxil_types.h`, `dxil_opcodes.h`, `dxil_resources.h`, `dxil_options.h`, `dxil_builder.h`). Exposes zero LLVM, DXC, or Win32 headers and compiles with `-fno-exceptions -fno-rtti` / `/EHs-c- /GR- /D_HAS_EXCEPTIONS=0`.
- `src/` — Facade (`dxil_builder.cpp`), low-level DXIL pass pipeline (`dxil_pipeline.cpp`), container assembly / validation / retail hashing (`dxil_container_bridge.cpp`), and annotated disassembler (`dxil_disassembler_bridge.cpp`).
- `config/` — Portable Windows + Linux LLVM/DXC config headers (`DXC_DISABLE_ALLOCATOR_OVERRIDES=1`) and pre-generated `llvm/IR/Intrinsics.gen`.
- `generated/` — Pre-generated `hctgen.py` tables (`DxilValidation.inc`, `DxilValidationImpl.inc`, `DxcDisassembler.inc`).
- `vendor/` — Pruned DXC / LLVM 3.7 subset (pinned to DXC commit `77269088d416f92c0cd51d180020a9e2f62159c6`), decoupled from Clang/HLModule/DIA/zlib/ATL.
- `scripts/` — Reproducible DXC extractor (`sync_from_dxc.py`) and disassembler bridge generator (`gen_disassembler_bridge.py`).
- `sources.cmake`, `sources.lua` — Canonical translation-unit and include-path lists shared by CMake and XMake.
- `exports.map` — GNU/LLD version script restricting Linux `.so` exports strictly to `luisa::dxil::*`.

## Building & Testing

Opt-in and disabled by default (`lc_enable_dxil_builder=false` / `LUISA_COMPUTE_ENABLE_DXIL_BUILDER=OFF`).

### XMake

```bash
xmake f -m release --lc_enable_dxil_builder=y
xmake build lc-dxil-builder test_dxil_builder
xmake run test_dxil_builder
# Optional D3D12 GPU smoke test via NativeShaderExt (Windows with lc_dx_backend):
xmake run test_dxil_builder --gpu
```

### CMake

```bash
cmake -S . -B build -G Ninja -DLUISA_COMPUTE_ENABLE_DXIL_BUILDER=ON -DLUISA_COMPUTE_BUILD_TESTS=ON
cmake --build build --target luisa-compute-ext-dxil-builder test_dxil_builder
ctest --test-dir build -R test_dxil_builder --output-on-failure
```

## Public API Overview

`luisa::dxil::Builder` emits Low-Level DXIR directly into an `llvm::Module` + `hlsl::DxilModule` and runs the DXC low-level optimization, handle legalization, finalization, ViewID, metadata, bitcode, container assembly, validation, and retail-hashing stages:

- **Shader stages**: Compute (`cs_6_x`), Vertex/Pixel/Geometry/Hull/Domain (`vs/ps/gs/hs/ds_6_x`), Mesh/Amplification (`ms/as_6_5+`), and Ray Tracing libraries (`lib_6_3+` with `RDAT` subobjects).
- **Resources & signatures**: `add_cbuffer`, `add_srv`, `add_uav`, `add_sampler`, `create_resource_handle`, SM 6.6+ dynamic heaps (`create_handle_from_heap` + `annotate_handle`), I/O signatures (`pack_signatures`), and embedded root signatures (`set_root_signature` / `RTS0`).
- **Control flow & IR**: SSA instructions, RAII `Builder::If` / `Builder::Loop` with loop-unroll metadata, `mark_precise`, barriers, wave ops, and typed `dx.op.*` helpers.
- **Static utilities**: `Builder::validate`, `Builder::sign_retail_hash`, and `Builder::disassemble`.
