# Document-Corpus Optimization A/B Reference (Code, Mechanisms & Measured Boundaries)

Companion to `SKILL.md` §28. Contains the reusable A/B benchmark harness guide, full
measured results, Nsight Compute (NCU) counter evidence, copy-pasteable LuisaCompute DSL
code references, and applicability boundaries for 11 optimization techniques distilled from
the downloaded vendor/community documentation corpus (`optimize_content/OPTIMIZATION_CANDIDATES.md`).

## 1. Measurement Platform & Protocol

- **GPU**: NVIDIA GeForce RTX 4080 SUPER (Ada Lovelace, AD103, sm_89, 80 SMs, warp 32, 64 MB L2, 736 GB/s nominal DRAM).
- **Toolchain**: Windows 11, xmake `release` build (`bin/release/`), CUDA 13.5 (NVRTC + ptxas, `enable_fast_math = true` default), Vulkan native XIR→SPIR-V, DX12 DXIL.
- **Harness**: `src/tests/common/ab_bench.h` (header-only, namespace `luisa::test::ab`).
  - Interleaved paired A/B samples: even sample `baseline → optimized`, odd sample `optimized → baseline`, cancelling thermal/clock drift.
  - One shared auto-calibrated batch size for both arms (~30 ms/sample, clamped `[1, 512]`); defaults `--warmup 5 --iterations 21 --threshold 5.0`.
  - Statistics: median, p10/p90, dispersion, speedup `median(base)/median(opt)`, deterministic paired bootstrap 95% CI (2000 resamples) over per-pair log-ratio, win fraction, worst-pair delta.
  - Verdicts: `IMPROVED` (improvement ≥ 5%, CI low > 0, win ≥ 0.65), `REGRESSED` (≤ −5%, CI high < 0), `NEUTRAL` (95% CI inside ±5%), `INCONCLUSIVE`, `INVALID` (correctness failed).
  - Correctness gates run **before and after timing** against independent host oracles (FP64 for FP32 GEMM/dot/transcendentals; bit-exact for integer/layout/transforms), on aligned and ragged/tail shapes, with `Canary<T>` NaN guard regions (`0x7fc00000`) around outputs.
- **Reproduce**:
  ```bash
  xmake build benchmark_ab_harness benchmark_doc_optimizations
  xmake run -w . benchmark_ab_harness cuda                 # 4 harness self-tests
  xmake run -w . benchmark_doc_optimizations cuda          # 11 A/B cases (~23 s)
  xmake run -w . benchmark_doc_optimizations vk
  xmake run -w . benchmark_doc_optimizations dx
  ```
  (`xmake run` defaults cwd to `bin/release/`; pass `-w .` or absolute paths for `--json`/`--csv`/`--stats-dir`/`--artifact-dir`.)

### DSL / Harness Gotchas Discovered While Verifying

1. **`.dispatch(n)` takes total threads, not block count.** CUDA AST inserts `if (lc_any(did >= ls)) return;` on partial blocks. Any kernel using `Shared<T>` or `sync_block()` must launch whole-block multiples (`make_grid_split(n, block)` rounds dim-x up to whole blocks; use a 2D grid to stay under DX's 65,535 blocks/dim limit) and guard `$if (i < n)` inside.
2. **`warp_active_sum` on CUDA is not a free 5-shuffle butterfly.** It lowers to a general active-mask reduction (`__activemask()` + `fns.b32` + `shfl.sync` + selects, ~24–28 registers). Wrapping it around a 1-element/thread DRAM-bound block reduction **regressed 36%** (10-reg, 9-barrier shared tree was faster). It wins big when it eliminates block barriers/shared staging entirely (warp-per-row reduction: **3.13× CUDA / 2.66× VK / 3.13× DX** on 16,391×256 rows).
3. **Runtime uniforms vs host `constexpr`:** to test runtime div/mod or bounds, pass dimensions as kernel parameters (`UInt w, UInt h`). Capturing a host `constexpr` bakes an immediate literal into generated CUDA/HLSL and lets the compiler strength-reduce it away.
4. **Identical-arm null control:** on CUDA the noise floor is ~±1%; on VK/DX identical binaries can show ±3% per-arm bias on sub-100 µs kernels. Keep the default 5% threshold + interleaved pairing.

---

## 2. Full Measured Results (Release Build, RTX 4080 SUPER)

Full 21-iteration paired runs (`benchmark_results/doc_opt_{cuda,vk,dx}.json`; independently reproduced in review). `—` = skipped (CUDA-only).

| Case | cuda speedup | vk speedup | dx speedup | cuda verdict | Cross-backend notes |
|---|---|---|---|---|---|
| `reg_tile_gemm` (4×4 register tile) | **3.52×** (+71.6%) | **3.66×** | **3.99×** | IMPROVED | 2.69 → 9.46 TFLOPS on CUDA |
| `warp_aggregated_atomics` | **29.36×** (+96.6%) | 1.00× (NEUTRAL) | **25.79×** (+96.1%) | IMPROVED | VK driver auto-aggregates same-address warp atomics |
| `fused_elementwise_chain` (3→1 kernels) | **2.13×** (+53.1%) | **2.10×** | **2.11×** | IMPROVED | 32→16 B/element (8→4 accesses); also removes 2 launches |
| `branchless_select` (SFU-heavy symmetry) | **1.74×** (+42.4%) | **1.39×** | **1.54×** | IMPROVED | Only when SFU-bound; plain `ite` with costly arms still runs both |
| `soa_vs_float3_aos` | **1.33×** (+24.6%) | **1.31×** | **1.33×** | IMPROVED | `luisa::float3` is 16 B (`alignas(16)`), not 12 B: 48→36 B/particle |
| `runtime_div_mod_elimination` (`Kernel3D`) | **1.22×** (+18.0%) | **1.09×** | **1.10×** | IMPROVED | DXC already magic-multiplies; larger on L2-resident/index-bound work |
| `smem_bank_padding` (stride 32→33) | **1.11×** (+9.9%) | **1.13×** | **1.14×** | IMPROVED | 164× fewer load bank conflicts; DRAM roof caps end-to-end gain |
| `ilp_multi_accumulator_dot` (4 accumulators) | 0.92× (−9.0%) | 1.00× (NEUTRAL) | 0.95× (−5.1%) | **REGRESSED** | NVVM already unrolls 4×; manual 4-acc got unrolled again (26→40 regs) |
| `packed_dp4a_int8_dot` (`dot4x8`) | 1.00× (NEUTRAL) | 1.00× (NEUTRAL) | 1.01× (NEUTRAL) | NEUTRAL | NVVM auto-folds manual int8 unpack into `dp4a`; dot is bandwidth-bound |
| `constant_lut_vs_global` (`Constant<T>`) | 1.00× (NEUTRAL) | 1.03× (NEUTRAL) | 1.03× (NEUTRAL) | NEUTRAL | **Regresses 2–3×** on L2-resident divergent per-lane indices on all backends |
| `l2_prefetch_stream` (`prefetch_l2`) | 0.98× (−2.2%) | — | — | NEUTRAL | HW prefetch + TLP suffice; 32-stride lookahead regresses −16.9% |

---

## 3. Proven Positive Optimizations — Code Reference & Boundaries

### 3.1 Register Tiling / Thread Coarsening in Tiled GEMM (`reg_tile_gemm`)

- **Sources**: `optimize_content/docs/community_tutorials/siboehm-cuda-mmm.md` (Kernel 4/5), `optimize_content/docs/community_tutorials/cloudrift-gpu-matmul-optimization.md` ("Register Tiling").
- **Tested code**: `src/tests/benchmark/doc_opt_memory.cpp:90` (`case_reg_tile_gemm`).
- **Mechanism**: Give each thread an `FM × FN` output tile in registers. Each shared-memory load feeds `FM` (or `FN`) FMAs instead of 1, cutting shared-memory instructions per FMA by ~4× and doubling block-tile arithmetic intensity. Occupancy drops (66.8% → 40.8%), yet FMA-pipe activity rises 3.1× (5.74% → 17.77% NCU `sm__pipe_fma_cycles_active`).
- **NCU (1024³ SGEMM)**: 37 → 40 regs, 4,288 → 8,704 B smem, 0 load bank conflicts in both arms, duration 915.8 → 247.0 µs.
- **Boundary**: Pad shared strides in *both* arms so bank conflicts don't confound the comparison. Tile must be large enough to amortize cooperative staging; guard all edges for ragged M/N/K. Keep host unrolls small (4×4) to avoid AST blowup and register spills (CUDA fails hard with `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` if over-subscribed).

```cpp
// Baseline: 32x32 block tile, 32x32 threads, 1 output/thread.
Shared<float> As{32 * 17}, Bs{16 * 33};
// ... cooperative load A[32][16], B[16][32] + sync_block() ...
$for (kk, 0u, 16u) {
    acc = fma(As.read(ty * 17u + kk), Bs.read(kk * 33u + tx), acc);
}
sync_block();

// Optimized: 64x64 block tile, 16x16 threads, 4x4 register tile/thread.
Shared<float> As{64 * 17}, Bs{64 * 17}; // A[row][k], B transposed [n][k], odd stride 17
Float c[4][4]; // zero-initialized by DSL; host loops of 4 unroll at build time
$for (k0, 0u, k, 16u) {
    for (uint32_t it = 0u; it < 4u; ++it) { /* stage 4 A rows & 4 B cols */ }
    sync_block();
    for (uint32_t kk = 0u; kk < 16u; ++kk) {
        Float a[4], b[4];
        for (uint32_t i = 0u; i < 4u; ++i) { a[i] = As.read((ty + i * 16u) * 17u + kk); }
        for (uint32_t j = 0u; j < 4u; ++j) { b[j] = Bs.read((tx + j * 16u) * 17u + kk); }
        for (uint32_t i = 0u; i < 4u; ++i) {
            for (uint32_t j = 0u; j < 4u; ++j) { c[i][j] = fma(a[i], b[j], c[i][j]); }
        }
    }
    sync_block();
}
```

### 3.2 Warp-Aggregated Atomics Under Contention (`warp_aggregated_atomics`)

- **Sources**: `optimize_content/docs/nvidia_docs/parallel-thread-execution.md` (§9.7.15.5), `SKILL.md` §21 rung 1.
- **Tested code**: `src/tests/benchmark/doc_opt_control.cpp:272` (`case_warp_aggregated_atomics`).
- **Mechanism**: When all active lanes in a warp add to the same bin/address, reduce values with `warp_active_sum` and have one elected lane issue a single global atomic instead of 32 serialized atomics.
- **NCU (8M elements, 256 hot bins)**: identical 262,192 warp atomic requests, but L2 atomic sectors drop **8,390,144 → 262,192 (32×)**; duration 2,241.7 → 77.4 µs.
- **Boundary**: Bit-exact for integer atomics (FP32 addition order changes — check tolerance). Always keep a divergent-bin fallback (`$else` per-lane atomic, or ballot-match `warp_active_bit_mask` for multi-bin). **Backend gate**: NVIDIA's Vulkan driver already auto-aggregates same-address warp atomics (VK 1.00× NEUTRAL); CUDA AST and DX12 `InterlockedAdd` do not (29.4× / 25.8× wins).

```cpp
// Baseline: 32 serialized L2 atomic sectors per warp on a hot bin.
out.atomic(bin).fetch_add(v);

// Optimized: 1 atomic per warp when the warp agrees on the address.
$if (warp_active_all_equal(bin)) {
    auto warp_total = warp_active_sum(v);
    $if (warp_is_first_active_lane()) {
        out.atomic(bin).fetch_add(warp_total);
    };
} $else {
    out.atomic(bin).fetch_add(v); // divergent-bin fallback
};
```

### 3.3 Elementwise Chain Fusion (`fused_elementwise_chain`)

- **Sources**: `optimize_content/docs/nvidia_blog/cutlass-3-x-abstractions-gemm.md` (Epilogue), `optimize_content/docs/community_tutorials/digitalocean-cuda-performance-tuning-workflow.md`.
- **Tested code**: `src/tests/benchmark/doc_opt_memory.cpp:910` (`case_fused_elementwise_chain`).
- **Mechanism**: Fuse `bias → tanh → scale+residual` into one kernel, keeping intermediates in registers. Cuts global traffic from 32 B/element (5 reads + 3 writes = 8 FP32 accesses across 3 kernels) to 16 B/element (3 reads + 1 write = 4 FP32 accesses; ~512→256 MiB over 16M+1337 elements) and removes 2 launches.
- **Boundary**: Pure register intermediates only (no cross-thread halo). Keep identical operation order for near-bitwise parity (measured max abs diff ~1.4e-5 vs FP64 `tanh` oracle). Profile end-to-end, not just the isolated op (§25.4).

```cpp
// Baseline: 3 dispatches materializing t1 and t2 in global memory.
//   k1: t1[i] = x[i] + bias[i];
//   k2: t2[i] = tanh(t1[i]);
//   k3: y[i]  = t2[i] * scale + residual[i];

// Optimized: 1 dispatch, intermediates stay in registers (Kernel2D + grid split for >65,535 blocks).
constexpr float scale = 1.75f;
Kernel2D fused = [&](BufferFloat x, BufferFloat bias, BufferFloat residual,
                     BufferFloat y, UInt n) noexcept {
    set_block_size(256u, 1u, 1u);
    auto i = linear_dispatch_id();
    $if (i < n) {
        auto t = tanh(x.read(i) + bias.read(i));
        y.write(i, t * scale + residual.read(i));
    };
};
```

### 3.4 Algebraic Symmetry to Eliminate Divergence & SFU Work (`branchless_select`)

- **Sources**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§12.1.2, §13.1–13.2).
- **Tested code**: `src/tests/benchmark/doc_opt_compute.cpp:275` (`case_branchless_select`).
- **Mechanism**: When two divergent arms are algebraic mirrors (`x > 0` vs `-x`), hoisting `abs(x)` and applying trig identities (`sin(a)cos(a) = 0.5*sin(2a)`) collapses both arms into one straight-line path — removing warp divergence AND halving SFU (`MUFU`) instructions (20 → 9 MUFU ops/element).
- **Boundary**: A plain `ite(cond, expensive_a, expensive_b)` does **not** skip either side — both are still evaluated. With Luisa's default `enable_fast_math = true`, single-term `sin`/`cos`/`rsqrt` diamonds are already if-converted/CSE'd by NVRTC and bounded by L2 bandwidth (NEUTRAL). The win appears only when per-element SFU/ALU work exceeds the memory roof (4-term sum here: 1.74× CUDA, 1.39× VK, 1.54× DX). Verify numerics against an FP64 oracle (`sin(a)cos(a)` vs `0.5*sin(2a)` differs by ~1e-6 in fast-math).

```cpp
// Baseline: alternating per-lane sign -> warp executes BOTH 4-term SFU arms.
Float y = 0.0f;
$if (x > 0.0f) {
    for (uint32_t k = 0u; k < 4u; ++k) {
        auto v = x + float(k);
        y = y + (sin(v) * cos(v) + rsqrt(v + 1.0f));
    }
} $else {
    for (uint32_t k = 0u; k < 4u; ++k) {
        auto v = -x + float(k);
        y = y + (0.5f * sin(2.0f * v) + rsqrt(v + 1.0f));
    }
};

// Optimized: single straight-line SFU path (no divergence, half the MUFU ops).
auto ax = abs(x);
Float y_opt = 0.0f;
for (uint32_t k = 0u; k < 4u; ++k) {
    auto v = ax + float(k);
    y_opt = y_opt + (0.5f * sin(2.0f * v) + rsqrt(v + 1.0f));
}
```

### 3.5 SoA Layout vs `float3` AoS (`soa_vs_float3_aos`)

- **Sources**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§10.2.1.2–4).
- **Tested code**: `src/tests/benchmark/doc_opt_memory.cpp:598` (`case_soa_vs_float3_aos`).
- **Key repo fact**: `luisa::float3` is `alignas(16)` (`include/luisa/core/basic_types.h:38-47`, `sizeof(float3) == 16`), **not** a packed 12-byte type! An AoS `p` + `v` update moves 48 B/particle (25% padding waste), while 3-plane SoA moves 36 B/particle in fully coalesced 128 B warp transactions.
- **Measured**: 1.33–1.34× on CUDA/VK/DX — matching the 48/36 traffic ratio at the same ~598 GB/s DRAM roof.
- **Boundary**: Padding `float3` to `float4` AoS does *not* reduce bytes; only SoA (or packing a 4th useful channel into `.w`) removes the 25% padding overhead. Keep identical per-component FP32 op order for bit-exactness.

```cpp
// Baseline: Buffer<float3> AoS (48 B/particle for p + v, 25% padding).
p.write(i, p.read(i) + v.read(i) * dt);

// Optimized: SoA 3 planes (36 B/particle, bit-exact same FP32 order).
px.write(i, px.read(i) + vx.read(i) * dt);
py.write(i, py.read(i) + vy.read(i) * dt);
pz.write(i, pz.read(i) + vz.read(i) * dt);
```

### 3.6 Eliminating Runtime Integer Div/Mod in Index Math (`runtime_div_mod_elimination`)

- **Sources**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§12.1.4).
- **Tested code**: `src/tests/benchmark/doc_opt_control.cpp:65` (`case_runtime_div_mod_elimination`).
- **Mechanism**: Decomposing a flat 1D index by runtime kernel-argument extents (`i % w`, `(i / w) % h`) emits ~20-instruction `div.u32` sequences per element on CUDA. Using `Kernel3D` `dispatch_id().xyz()` (or precomputed magic-multiply reciprocals) replaces division with hardware ID reads + multiply-adds.
- **Measured**: 1.22× CUDA, 1.10× DX, 1.09× VK on an L2-resident 1920×1080×3 volume transform (bit-exact).
- **Boundary**: Gains shrink when DRAM-bound or when the compiler already strength-reduces (DXC emits magic multiplies). Never capture host `constexpr` extents in the baseline if you want to measure the runtime-div cost.

```cpp
// Baseline: Kernel2D with linear_dispatch_id() and runtime UInt w, h -> hardware integer division.
auto x = i % w;
auto t = i / w;
auto y = t % h;
auto z = t / h;

// Optimized: Kernel3D -> IDs come from hardware registers; linear address is IMAD only.
auto p = dispatch_id();
$if (p.x < w & p.y < h & p.z < d) {
    auto i = (p.z * h + p.y) * w + p.x;
    // ... use p.x, p.y, p.z directly ...
};
```

### 3.7 Shared-Memory Bank-Conflict Padding (`smem_bank_padding`)

- **Sources**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§10.2.3.1), `optimize_content/docs/community_tutorials/cloudrift-gpu-matmul-optimization.md` ("Shared-Memory Padding", "Swizzle Modes").
- **Tested code**: `src/tests/benchmark/doc_opt_memory.cpp:416` (`case_smem_bank_padding`).
- **Mechanism**: 32×32 FP32 tile with stride 32 maps column accesses `tile[tx * 32 + ty]` to a single 4-byte bank (32-way conflict). Stride **33** (`+1` float) spreads lanes across all 32 banks; XOR swizzle (`col ^ row`) achieves the same without extra storage.
- **NCU (4096² transpose)**: shared-load bank conflicts **16,291,499 → 99,489 (164× fewer)**, load wavefronts 16.82M → 0.62M, memory SOL 60.4% → 76.6%, duration 240.1 → 188.8 µs (+9.9% to +14% end-to-end across CUDA/VK/DX; DRAM roof caps the win at 128 MiB (134.2 MB) of read+write traffic: `2 * 4096² * 4 B`).
- **Boundary**: Costs `32 * 4 = 128 B` extra shared memory per 32×32 tile (4,096 → 4,224 B) — re-check occupancy if near a shared-memory limit. Use XOR swizzle when staging via `cp.async`/TMA-like fixed strides.

```cpp
// Baseline: 32-way bank conflict on transposed shared read.
Shared<float> tile{32 * 32};
tile.write(ty * 32u + tx, v);
sync_block();
dst.write(out_r * h + out_c, tile.read(tx * 32u + ty)); // all lanes -> same bank

// Optimized: +1 float stride -> conflict-free.
Shared<float> tile{32 * 33};
tile.write(ty * 33u + tx, v);
sync_block();
dst.write(out_r * h + out_c, tile.read(tx * 33u + ty)); // lanes span all 32 banks
```

---

## 4. Conditioned / Rejected Priors (Do Not Retry Blindly)

### 4.1 Manual 4-Accumulator ILP Unrolling (`ilp_multi_accumulator_dot`) — REGRESSED on CUDA/DX

- **Source**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§11.2). Tested at `doc_opt_compute.cpp:58`.
- **Result**: CUDA 0.92× (−9.0% REGRESSED, 26 → 40 regs), DX 0.95× (−5.1% REGRESSED), VK 1.00× (NEUTRAL).
- **Why**: NVVM already unrolls a simple serial `$for` reduction 4× (8 outstanding global loads). Hand-writing 4 accumulators caused NVVM to unroll *that* 4× again (loop body 33 → 117 PTX instructions, total PTX 207 → 385), inflating register pressure without adding memory-level parallelism on a request-limited grid.
- **Rule**: Inspect the generated loop first (`--artifact-dir`). Only hand-unroll for accumulators when the compiler cannot unroll or the loop is dependency-latency-bound at full occupancy.

### 4.2 Packed INT8 `dot4x8` vs Manual Unpack (`packed_dp4a_int8_dot`) — NEUTRAL on Streaming Dot

- **Source**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§12.1.9). Tested at `doc_opt_compute.cpp:482`.
- **Result**: NEUTRAL on all three backends (CUDA ±0.2%, DX +1.2%, VK +0.2%), bit-exact on −128/127 extremes and ragged `K_words=257`.
- **Why**: NVVM recognizes the manual `(as<int>(w << 24) >> 24)` byte-unpack dot idiom and emits `dp4a.s32.s32` automatically. Also, a streaming INT8 dot (8 B of inputs per 4 MACs = 8 FLOPs, AI ≈ 1.0 FLOP/B; ~0.998 with output write amortized) is bandwidth/request-bound.
- **Rule**: Prefer `dot4x8(a, b, acc)` for clarity, lowering to `__dp4a` on CUDA sm_61+ (MAC fallback below), `dx.op.dot4AddI8Packed` on native DXIL with SM 6.4+/`Dot4AddPacked`, `OpSDot` on Vulkan with `VK_KHR_shader_integer_dot_product` (MAC fallback otherwise), and explicit shift/unpack MACs in HLSL source; expect wins only in compute-bound register-blocked INT8 GEMM/GEMV inner loops.

### 4.3 `Constant<T>` Lookup Tables (`constant_lut_vs_global`) — NEUTRAL on DRAM-Bound; 2–3× REGRESSION on L2-Resident Divergent Indices

- **Source**: `optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md` (§10.2.6). Tested at `doc_opt_memory.cpp:1154`.
- **Lowering**: CUDA emits `__constant__` + `ld.const.f32`; DX embeds an internal `[256 x i32]` constant array via GEP; VK uses a module constant array.
- **Result**: 16M-element LUT transform is DRAM-bound (~598 GB/s) → NEUTRAL on all backends (uniform index also NEUTRAL). On an L2-resident 4M+1337 shape with per-lane divergent indices, `Constant<T>` **regressed 2–3×** (CUDA 0.0149 → 0.0422 ms; VK 0.0264 → 0.0480 ms; DX 0.0215 → 0.0508 ms).
- **Rule**: Constant banks serialize distinct per-lane addresses within a warp; a small `Buffer<T>` stays L1-resident and serves divergent lookups in a few sectors. Use `Constant<T>` only for warp-uniform scalars/tables in compute-bound kernels — never for data-dependent divergent LUT indices.

### 4.4 Explicit `prefetch_l2` (`l2_prefetch_stream`, CUDA-only) — NEUTRAL / Small Overhead

- **Source**: `optimize_content/docs/nvidia_docs/parallel-thread-execution.md` (§9.7.10.16). Tested at `doc_opt_control.cpp:466`.
- **Result**: `N = 64M + 1337` floats (~256 MiB input + ~256 MiB output, `bytes_moved ≈ 512 MiB`) 3-point stencil at ~527 GB/s combined traffic: −1.5% to −2.2% (NEUTRAL, consistent small issue-slot overhead). Lookahead sweep: +0.6% at 2 strides, −2.0% at 8, **−16.9% REGRESSED** at 32 strides (~21 MB ahead evicts useful L2 lines).
- **Rule**: On Ada (sm_89) hardware prefetchers + high warp occupancy already hide DRAM latency. Try `prefetch_l2` only for low-occupancy or exposed-latency loops, with short lookahead (≤ a few strides). CUDA-only AST op; rejected on VK/DX.

---

## 5. Adding a New A/B Case with `ab_bench.h`

```cpp
#include "ut/ut.hpp"
#include "test_device.h"
#include "ab_bench.h"
using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;

void my_case(CaseContext &ctx, ArmResult &base, ArmResult &opt) {
    auto base_shader = ctx.compile("baseline", base_kernel); // sets ShaderOption.name = lc_ab_<case>_<arm> (+ stats_file_path when --stats-dir is given)
    auto opt_shader  = ctx.compile("optimized", opt_kernel);
    // 1. Allocate separate outputs (Canary<T>), upload identical deterministic inputs.
    // 2. Verify BOTH arms vs independent oracle + guards (pre-timing). Set base/opt.verified.
    // 3. Set base.bytes_moved = opt.bytes_moved = ...; flops if applicable.
    // 4. Timed region:
    run_ab(ctx, [&] { ctx.stream << base_shader(in, base_out.view()).dispatch(...); },
                  [&] { ctx.stream << opt_shader(in, opt_out.view()).dispatch(...); }, base, opt);
    // 5. Post-timing verification (fresh upload + dispatch + guards).
}

// In main: register_case(BenchCase{"my_case", "what it tests", "doc citation",
//                                 Expectation::Any, my_case});
```

Multi-kernel host-side arms (e.g., 3-kernel unfused chain vs 1 fused kernel) simply enqueue all kernels of the arm inside its `enqueue` lambda; `run_ab` times the whole batch with one synchronization per sample.

## 6. Deferred / Hardware-Gated Techniques

- **Warp Tensor Core `mma.sync.aligned.m16n8k16` (`native_mma_fp16_gemm`)**: No SIMT DSL MMA builtin exists. Route via `NativeShaderExt` (`NativeShaderLanguage::CUDA_NVRTC`, `include/luisa/backends/ext/native_shader_ext.h`) with inline PTX `mma.sync` + `ldmatrix` + swizzled shared tiles (note: CUDA Tile `tile::mma` is reference multiply/add, not hardware `mma.sync`; opt-in CUDA LLVM `cooperative_mat_mul` can emit `mma.sync` on sm_80+ FP16). Deferred rather than landed half-verified (see §26.5 of `SKILL.md`).
- **Hopper/Blackwell-only**: TMA (`cp.async.bulk.tensor`), WGMMA, `tcgen05`, `setmaxnreg`, thread-block clusters/DSMEM, PDL (`grid_dependency_synchronize`, sm_90+), and Blackwell CLC are hardware-gated beyond sm_89 (see `SKILL.md` §16–§17, §27.6–§27.8).
- **`async_copy` and `dot2add` caveats**: See `SKILL.md` §27.5 and §27.4 respectively. `Constant<T>` is cross-backend (not CUDA-only); see §4.3 above for its per-backend lowering and divergent-index behavior.
