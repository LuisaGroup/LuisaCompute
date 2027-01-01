# Subgroup Tier 1/2 & EXPECT A/B Reference (Code, Lowering, NCU Evidence & Measured Boundaries)

Companion to `SKILL.md` §29. Covers every CallOp appended after `include/luisa/ast/op.h:733`
(33 subgroup/warp ops from commits `d23ef86c7`/`0b26a6f72` plus `CallOp::EXPECT` at `op.h:771`) and the
DSL wrappers `dsl::expect` and `$if_assume` (with `dsl::likely`, `dsl::unlikely`, and `$elif_assume`
as thin forwarding wrappers in `builtin.h:138-145,3264-3274` / `sugar.h:573-580`).

The suite is `src/tests/benchmark/benchmark_subgroup_expect.cpp` + `subgroup_expect_cases.h` +
`subgroup_expect_{tier1,tier2,hint}.cpp` (43 paired A/B cases on top of `src/tests/common/ab_bench.h`,
registered in `src/tests/xmake.lua` and `src/tests/CMakeLists.txt`, not CTest-registered).

## 1. Measurement Platform & Protocol

- **GPU**: NVIDIA GeForce RTX 4080 SUPER (Ada, sm_89, 80 SMs, warp/subgroup 32, 64 MB L2), Windows 11,
  driver 621.47 (CUDA driver 13050), CUDA 13.5 toolkit, Vulkan SDK 1.4.321.1, DXC 1.8.0.4973.
- **Build**: XMake `release` (`bin/release/`, `lc_llvm_path` set: CUDA uses the default CUDA LLVM-to-PTX route,
  `cuda_llvm_ptx`; Vulkan uses native XIR-to-SPIR-V `xir_spirv`; DX uses native DXIL).
  CMake Debug target build was also verified (`cmake --build build --target benchmark_subgroup_expect`).
- **Harness**: `src/tests/common/ab_bench.h` — interleaved A/B pair order (even base→opt, odd opt→base), one
  shared auto-calibrated batch (~30 ms/sample, 1–512), `--warmup 5 --iterations 21 --threshold 5.0%`,
  deterministic paired bootstrap 95% CI (2000 resamples), verdicts IMPROVED/NEUTRAL/REGRESSED/INCONCLUSIVE/INVALID.
  Every case runs pre- and post-timing correctness gates against an independent host oracle on aligned + ragged
  shapes, plus `Canary<T>` guard sentinels; timed-shape outputs are also oracle-checked after timing.
  (Micro cases use a lane-only timed pattern with `warp_stride=0` so the host oracle is O(warp_size×iters),
  while verification shapes pass `warp_stride=1` to catch cross-warp errors.)
- **SubgroupCapabilities reported** (`device.query_subgroup_capabilities()`, all three backends default/min/max=32):
  - **cuda**: `0x4165631` = Basic|Vote|Arithmetic|Ballot|Shuffle|ShuffleRelative|Clustered|Quad|QuadVote|Partitioned|MultiPrefix|Rotate|SubgroupBarrier|ExtendedTypes{Int8,Int16,Int64,Float16,Float64,BFloat16}
  - **vk**: `0x11524863` = Basic|Vote|Arithmetic|Ballot|Shuffle|ShuffleRelative|Clustered|Quad|Partitioned|Rotate|SizeControl|UniformControlFlow|SubgroupBarrier|ExtendedTypes{Int8,Int16,Int64,Float16,BFloat16}|RasterStages (no MultiPrefix / QuadVote flag)
  - **dx**: `0x10360767` = Basic|Vote|Arithmetic|Ballot|Shuffle|ShuffleRelative|Quad|QuadVote|Partitioned|MultiPrefix|SizeControl|ExtendedTypes{Int16,Int64,Float16,Float64}|RasterStages (no Clustered, Rotate, SubgroupBarrier)
- **Capability policy**: cases call `mark_skipped(...)` with the missing flag name instead of failing.
  VK MultiPrefix/QuadVote cases still run through the SPIR-V fallback (`supports_multi_prefix` accepts VK's
  Partitioned+official extension); VK missing QuadVote flag did not block `quad_all/any` (they lower to ballots).
  DX skips 8 clustered cases + 2 rotate cases (see DX table).
- **Vulkan two-process EXPECT protocol**: Volk allows at most one Vulkan Device per process
  (`include/luisa/backends/ext/vk_config_ext.h:12-16`), so `--vk-expect-assume=0|1` is a CLI flag that
  subclasses `VulkanDeviceConfigExt::enable_shader_expect_assume()` and is run in separate processes.
  `vk.json` = default/on, `vk_expect_off.json` = explicit `--vk-expect-assume=0` (sidecar `.meta` records
  `shader_expect_assume=false`). Vulkan extension log confirms `VK_KHR_shader_expect_assume [enabled]` on,
  `[supported, off]` off.
- **Artifacts** under `benchmark_results/subgroup_expect/`: `{cuda,vk,dx,vk_expect_off}.{json,csv,log}`,
  `stats_*`, `artifacts_*` (manifest + `.ptx/.spv/.dxil/.dump.ll`), `ncu_*.ncu-repz`, `ncu_summary.{json,csv}`,
  `isa/*.sass`, `spirv_validate.log`, and profiling tool logs.
- **CUDA SASS/PTX inspection**: `ptxas -arch=sm_89` + `nvdisasm -c` over `artifacts_cuda/*.ptx`
  (saved under `isa/`). **SPIR-V**: AMD Radeon tool suite `spirv-dis` v2026.3 understands capability 6030
  (ExpectAssumeKHR); SDK `spirv-dis/val` v2025.3 and RenderDoc plugin v2025.4 stop with
  “Invalid capability operand: 6030”, so modules were validated with repo `luisa-validate-spirv` (all 172
  ON/OFF `.spv` exit 0; a truncation negative control exits 1).
- **VK small-kernel noise**: sub-30 µs VK kernels showed 20–70% p90–p10 dispersion on WDDM. Borderline/noisy
  cases were rerun isolated with higher iterations (`vk_rerun_expect.json` 101 iter, `vk_rerun_borderline.json`
  51 iter, `cuda_rerun_borderline.json` 31 iter); rerun medians/verdicts are noted below.

## 2. Backend Lowering & Support Matrix (source + disassembled artifacts)

CUDA column is the actual **CUDA LLVM-to-PTX** route (AST/NVRTC sources are compiled out when `lc_llvm_path`
is set since commit `258ef3fb2`).

| Operator family | CUDA LLVM-to-PTX/SASS | Vulkan XIR-to-SPIR-V | DX12 DXIL |
|---|---|---|---|
| `WARP_BROADCAST` | `shfl.sync.idx.b32` (single SHFL) | `OpGroupNonUniformBroadcast` (+ GroupNonUniformBallot cap) | `dx.op.waveReadLaneAt` |
| `WARP_SHUFFLE_XOR` | `shfl.sync.bfly.b32` | `OpGroupNonUniformShuffleXor` | `dx.op.waveReadLaneAt` (lane^mask) |
| `WARP_SHUFFLE_UP` | `shfl.sync.up.b32` | `OpGroupNonUniformShuffleUp` | `dx.op.waveReadLaneAt` (bounds select) |
| `WARP_SHUFFLE_DOWN` | `shfl.sync.down.b32` | `OpGroupNonUniformShuffleDown` | `dx.op.waveReadLaneAt` + `waveGetLaneCount`/bounds select |
| `WARP_PREFIX_COUNT_BITS_INCLUSIVE` | `vote.sync.ballot` + `popc` (same as exclusive+add) | `OpGroupNonUniformBallot` + `BallotBitCount InclusiveScan` | `dx.op.wavePrefixBitCount` (`wavePrefixOp`) |
| `WARP_PREFIX_SUM/PRODUCT_INCLUSIVE` | emulated 5-stage `fns.b32` + `shfl.sync.idx` (same as exclusive+op) | `OpGroupNonUniformIAdd/IMul` `InclusiveScan` | `dx.op.wavePrefixOp` |
| `WARP_LAST_ACTIVE_LANE` | `activemask` + `clz.b32` (same as manual) | `OpGroupNonUniformBallot` + `BallotFindMSB` | `dx.op.waveActiveBallot` + integer math |
| `WARP_BALLOT_FIND_MSB` | `vote.sync.ballot` + `clz.b32` (same as manual) | software 4-word `GLSLstd450FindUMsb` select chain (128-bit contract, not native BallotFindMSB) | `waveActiveBallot` + math |
| `WARP_BALLOT_BIT_EXTRACT` | ballot + word/bit select + extra `lane<128` range predicate | software 4-word select/shift + `lane<128` check | `waveActiveBallot` + math |
| `WARP_INVERSE_BALLOT` | ballot bit-test (same as manual) | `OpGroupNonUniformInverseBallot` | `waveActiveBallot` + bit test |
| `SYNCHRONIZE_SUBGROUP` | `bar.warp.sync` (vs `bar.sync 0` for sync_block) | `OpControlBarrier %uint_3 %uint_3 %uint_456` (Subgroup scope; baseline workgroup uses `%uint_2 ... %uint_328`) | **no-op** marker: 0 barriers (baseline has 2 `dx.op.barrier`) |
| `WARP_MATCH_ANY` | `match.any.sync.b32` | `OpGroupNonUniformPartitionEXT` | `dx.op.waveMatch.i32` |
| `WARP_MULTI_PREFIX_{SUM,PRODUCT,BIT_*}` | emulated: `match.any` + 5x `fns.b32` + 6x `shfl.sync.idx` (PTX); ptxas expands each `fns.b32` into a large SASS sequence | `OpGroupNonUniformPartitionEXT` + `BallotBitExtract` + `PartitionedExclusiveScanEXT` / `OpGroupNonUniformBitwise{And,Or,Xor}` | `dx.op.waveMultiPrefixOp.i32` (native SM6.5+) |
| `WARP_MULTI_PREFIX_COUNT_BITS` | identical PTX to `popcount(ballot & mask & lane_mask_lt)` (neutral) | `PartitionEXT` + `BallotBitCount` (vs ballot+mask+popcount baseline) | `dx.op.waveMultiPrefixBitCount` (native SM6.5+, measured slower than ballot+popcount) |
| `WARP_CLUSTERED_*` | emulated: PTX has 5x `fns.b32` + 6x `shfl.sync.idx`; SASS static 256 instr (baseline 3-shuffle butterfly 80 instr), 30 vs 16 regs | native `OpGroupNonUniform{IAdd,IMul,UMin,UMax,Bitwise*}` `ClusteredReduce` with runtime subgroup-size guard + `Reduce` fallback branch | **unsupported** (no Clustered flag → SKIP) |
| `QUAD_READ_LANE_AT` | `shfl.sync.idx` (same as read_lane) | `OpGroupNonUniformQuadBroadcast` | `dx.op.quadReadLaneAt.i32` |
| `QUAD_SWAP_{X,Y,DIAGONAL}` | `shfl.sync.bfly` (1/2/3) | `OpGroupNonUniformQuadSwap` | `dx.op.quadOp.i32` (AcrossX/Y/Diagonal) |
| `QUAD_ALL` / `QUAD_ANY` | two `vote.sync.ballot` shifts (same as manual) | two `OpGroupNonUniformBallot` + nibble test (not QuadAll/Any) | two `dx.op.waveActiveBallot` + nibble test |
| `WARP_ROTATE` (full/clustered) | `shfl.sync.idx` with computed source (same as baseline; PTX differs only -1 vs +31 mask) | **fallback** `OpGroupNonUniformShuffle` (serializer clears `subgroup_rotate` bits for compute targets; no `OpGroupNonUniformRotateKHR`/`SPV_KHR_subgroup_rotate`) | **unsupported** (no Rotate flag → SKIP) |
| `EXPECT` | pure pass-through: PTX identical to baseline for all 5 cases (normalized entry name) | `OpExpectKHR` when enabled; SPIR-V also contains backend-owned dispatch-bounds `OpExpectKHR %bool ... %false` on baseline arms; vector `%v4uint`, integer `%uint` confirmed | pure pass-through: normalized DXIL `.dump.ll` identical for all 5 cases |
| `warp_lane_mask_{eq,ge,gt,le,lt}` | native bit math (CUDA helper) | expanded to arithmetic selects/shifts (no GroupNonUniform op) | expanded arithmetic selects (no wave op) |

Artifact evidence snippets:
- CUDA `t2_match_any_high_card optimized`: `match.any.sync.b32 %r20, %r18, %r19;`; baseline only
  `shfl.sync.idx` + `vote.sync.ballot` in a loop.
- CUDA `t2_clustered_sum optimized`: PTX has `fns.b32 ...` x5 and `shfl.sync.idx` x6 (baseline 3x `shfl.sync.idx`);
  SASS static 256 vs 80 instructions, including 13 `POPC`, 23 `SHF`, 43 `ISETP`, 26 `SEL`.
- CUDA `t1_sync_subgroup_vs_block`: baseline `bar.sync 0;` x2; optimized `bar.warp.sync %r22;`.
- CUDA `t1_shuffle_xor_reduction`: baseline `shfl.sync.idx.b32`, optimized `shfl.sync.bfly.b32`; SASS baseline
  80 static instr (`SHFL.IDX`), optimized 80 (`SHFL.BFLY`, one fewer LOP3, one extra SHF/MOV).
- CUDA `t1_ballot_bit_extract optimized`: adds `setp.ne`, `setp.lt 128`, `and.pred`, `selp` vs baseline.
- Vulkan ON artifacts (`artifacts_vk/lc_ab_expect_*.spv`): `OpCapability ExpectAssumeKHR`,
  `OpExtension "SPV_KHR_expect_assume"`, and `OpExpectKHR` present; optimized adds a second user-level
  `%62 = OpExpectKHR %bool %61 %false` / `%71 = OpExpectKHR %bool %70 %true`; switch case has
  `OpExpectKHR %uint %84 %uint_0`; vector case has `OpExpectKHR %v4uint %87 %90`. OFF artifacts
  (`artifacts_vk_expect_off/`) contain none of the capability/extension/op.
- Vulkan `t2_multi_prefix_sum optimized`: `OpGroupNonUniformPartitionEXT`, `OpGroupNonUniformBallotBitExtract`,
  `OpGroupNonUniformIAdd ... PartitionedExclusiveScanEXT`; `t2_clustered_sum optimized`:
  branch on subgroup size then `ClusteredReduce %84 %uint_8` else `Reduce %84`;
  `t2_quad_swap_x optimized`: `OpGroupNonUniformQuadSwap %uint %uint_3 %82 %uint_0`;
  `t1_warp_broadcast_shared optimized`: `OpGroupNonUniformBroadcast %uint %uint_3 %85 %uint_0`;
  `t2_warp_rotate_full optimized`: `OpGroupNonUniformShuffle` (fallback, not RotateKHR).
- DX `t1_sync_subgroup_vs_block`: baseline 2x `dx.op.barrier`, optimized 0; other ops identical.
- DX `t2_multi_prefix_sum optimized`: `dx.op.waveMultiPrefixOp.i32`; count_bits: `dx.op.waveMultiPrefixBitCount`;
  `t2_match_any_high_card optimized`: `dx.op.waveMatch.i32`; `t2_quad_swap_x optimized`: `dx.op.quadOp.i32`;
  `t2_quad_all/any`: two `dx.op.waveActiveBallot` calls in both arms.

## 3. Full Measured Results (21 paired samples, warmup 5, threshold 5%, release build)

### CUDA (RTX 4080 SUPER, CUDA LLVM-to-PTX)

| Case | base ms | opt ms | speedup | improvement | 95% CI | win | verdict |
|---|---:|---:|---:|---:|---|---:|---|
| `t1_warp_broadcast_shared` | 0.0531 | 0.0414 | 1.28x | +22.0% | [+21.9, +22.2]% | 1.00 | IMPROVED |
| `t1_warp_broadcast_vs_readlane` | 0.0245 | 0.0245 | 1.00x | -0.0% | [-0.0, +0.1]% | 0.62 | NEUTRAL |
| `t1_shuffle_xor_reduction` | 0.1139 | 0.1284 | 0.89x | -12.7% | [-12.7, -12.6]% | 0.00 | REGRESSED |
| `t1_shuffle_up_scan` | 0.1785 | 0.1523 | 1.17x | +14.7% | [+14.7, +15.1]% | 1.00 | IMPROVED |
| `t1_shuffle_down_reduction` | 0.1893 | 0.1595 | 1.19x | +15.8% | [+15.8, +16.3]% | 1.00 | IMPROVED |
| `t1_prefix_count_bits_incl` | 0.0565 | 0.0520 | 1.09x | +7.9% | [+7.9, +8.0]% | 1.00 | IMPROVED |
| `t1_prefix_sum_incl` | 0.7444 | 0.7445 | 1.00x | -0.0% | [-0.0, +0.1]% | 0.62 | NEUTRAL |
| `t1_prefix_product_incl` | 0.7467 | 0.7468 | 1.00x | -0.0% | [-0.0, +0.0]% | 0.43 | NEUTRAL |
| `t1_last_active_lane` | 0.0711 | 0.0710 | 1.00x | +0.0% | [+0.0, +0.1]% | 0.62 | NEUTRAL |
| `t1_ballot_find_msb` | 0.0481 | 0.0481 | 1.00x | -0.0% | [-0.1, +0.0]% | 0.48 | NEUTRAL |
| `t1_ballot_bit_extract` | 0.0881 | 0.1006 | 0.88x | -14.2% | [-14.2, -14.2]% | 0.00 | REGRESSED |
| `t1_inverse_ballot` | 0.0396 | 0.0396 | 1.00x | -0.0% | [-0.1, +0.0]% | 0.38 | NEUTRAL |
| `t1_lane_masks` | 0.0556 | 0.0485 | 1.15x | +12.9% | [+12.9, +12.9]% | 1.00 | IMPROVED |
| `t1_sync_subgroup_vs_block` | 0.0312 | 0.0271 | 1.15x | +13.0% | [+13.1, +13.2]% | 1.00 | IMPROVED |
| `t2_match_any_low_card` | 0.0134 | 0.0085 | 1.59x | +37.1% | [+37.1, +38.6]% | 1.00 | IMPROVED |
| `t2_match_any_high_card` | 0.0447 | 0.0137 | 3.25x | +69.3% | [+69.1, +69.3]% | 1.00 | IMPROVED |
| `t2_multi_prefix_sum` | 0.2134 | 0.0978 | 2.18x | +54.2% | [+54.2, +54.2]% | 1.00 | IMPROVED |
| `t2_multi_prefix_product` | 0.2125 | 0.0983 | 2.16x | +53.8% | [+53.7, +53.8]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_and` | 0.2311 | 0.1003 | 2.30x | +56.6% | [+56.6, +56.6]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_or` | 0.2317 | 0.1000 | 2.32x | +56.8% | [+56.8, +56.9]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_xor` | 0.2317 | 0.1000 | 2.32x | +56.8% | [+56.8, +56.8]% | 1.00 | IMPROVED |
| `t2_multi_prefix_count_bits` | 0.0125 | 0.0125 | 1.00x | -0.2% | [-0.4, +0.6]% | 0.67 | NEUTRAL |
| `t2_clustered_sum` | 0.0608 | 0.6981 | 0.09x | -1047.9% | [-1048.3, -1047.1]% | 0.00 | REGRESSED |
| `t2_clustered_product` | 0.0609 | 0.6981 | 0.09x | -1046.7% | [-1047.2, -1043.9]% | 0.00 | REGRESSED |
| `t2_clustered_min` | 0.0608 | 0.7180 | 0.08x | -1080.9% | [-1081.1, -1079.4]% | 0.00 | REGRESSED |
| `t2_clustered_max` | 0.0608 | 0.7180 | 0.08x | -1080.6% | [-1080.4, -1078.7]% | 0.00 | REGRESSED |
| `t2_clustered_bit_and` | 0.0608 | 0.7180 | 0.08x | -1080.0% | [-1083.1, -1076.0]% | 0.00 | REGRESSED |
| `t2_clustered_bit_or` | 0.0609 | 0.7180 | 0.08x | -1079.8% | [-1079.8, -1078.9]% | 0.00 | REGRESSED |
| `t2_clustered_bit_xor` | 0.0608 | 0.7179 | 0.08x | -1080.5% | [-1080.3, -1077.6]% | 0.00 | REGRESSED |
| `t2_clustered_vs_shared_tile` | 0.0147 | 0.0499 | 0.30x | -238.6% | [-238.5, -237.2]% | 0.00 | REGRESSED |
| `t2_quad_read_lane_at` | 0.0338 | 0.0339 | 1.00x | -0.1% | [-0.1, -0.1]% | 0.05 | NEUTRAL |
| `t2_quad_swap_x` | 0.0246 | 0.0244 | 1.01x | +0.6% | [+0.5, +0.7]% | 0.95 | NEUTRAL |
| `t2_quad_swap_y` | 0.0246 | 0.0244 | 1.01x | +0.8% | [+0.7, +0.8]% | 1.00 | NEUTRAL |
| `t2_quad_swap_diagonal` | 0.0246 | 0.0244 | 1.01x | +0.7% | [+0.7, +0.8]% | 1.00 | NEUTRAL |
| `t2_quad_all` | 0.0537 | 0.0537 | 1.00x | +0.0% | [-0.0, +0.0]% | 0.52 | NEUTRAL |
| `t2_quad_any` | 0.0537 | 0.0537 | 1.00x | +0.0% | [-0.0, +0.0]% | 0.67 | NEUTRAL |
| `t2_warp_rotate_full` | 0.0341 | 0.0341 | 1.00x | +0.2% | [+0.1, +0.2]% | 0.90 | NEUTRAL |
| `t2_warp_rotate_clustered` | 0.0393 | 0.0394 | 1.00x | -0.2% | [-0.2, -0.1]% | 0.05 | NEUTRAL |
| `expect_if_assume_hot_cold` | 0.0098 | 0.0098 | 1.00x | -0.0% | [-0.2, +0.2]% | 0.43 | NEUTRAL |
| `expect_if_assume_skewed_false` | 0.0097 | 0.0097 | 1.00x | -0.0% | [-0.1, +0.4]% | 0.38 | NEUTRAL |
| `expect_switch_int_hint` | 0.0115 | 0.0115 | 1.00x | +0.1% | [-3.3, +0.7]% | 0.52 | NEUTRAL |
| `expect_mishint_control` | 0.0139 | 0.0139 | 1.00x | -0.0% | [-0.5, +0.0]% | 0.43 | NEUTRAL |
| `expect_vector_passthrough` | 0.0153 | 0.0153 | 1.00x | +0.1% | [+0.0, +0.3]% | 0.67 | NEUTRAL |

### Vulkan (default `enable_shader_expect_assume=true`)

| Case | base ms | opt ms | speedup | improvement | 95% CI | win | verdict |
|---|---:|---:|---:|---:|---|---:|---|
| `t1_warp_broadcast_shared` | 0.1503 | 0.0398 | 3.77x | +73.5% | [+70.5, +73.3]% | 1.00 | IMPROVED |
| `t1_warp_broadcast_vs_readlane` | 0.0299 | 0.0298 | 1.00x | +0.4% | [-4.2, +7.2]% | 0.48 | INCONCLUSIVE |
| `t1_shuffle_xor_reduction` | 0.1145 | 0.1067 | 1.07x | +6.8% | [+4.5, +8.6]% | 0.81 | IMPROVED |
| `t1_shuffle_up_scan` | 0.1795 | 0.1224 | 1.47x | +31.8% | [+31.2, +33.1]% | 1.00 | IMPROVED |
| `t1_shuffle_down_reduction` | 0.1756 | 0.1586 | 1.11x | +9.7% | [+10.2, +12.3]% | 1.00 | IMPROVED |
| `t1_prefix_count_bits_incl` | 0.0649 | 0.0610 | 1.07x | +6.1% | [-1.2, +3.7]% | 0.52 | NEUTRAL |
| `t1_prefix_sum_incl` | 0.1448 | 0.1059 | 1.37x | +26.9% | [+24.0, +27.0]% | 1.00 | IMPROVED |
| `t1_prefix_product_incl` | 0.1455 | 0.1097 | 1.33x | +24.6% | [+22.1, +25.0]% | 1.00 | IMPROVED |
| `t1_last_active_lane` | 0.1057 | 0.1068 | 0.99x | -1.0% | [-3.4, +1.3]% | 0.19 | NEUTRAL |
| `t1_ballot_find_msb` | 0.0734 | 0.0734 | 1.00x | -0.0% | [-2.9, +2.7]% | 0.48 | NEUTRAL |
| `t1_ballot_bit_extract` | 0.1286 | 0.1134 | 1.13x | +11.8% | [+10.3, +13.6]% | 1.00 | IMPROVED |
| `t1_inverse_ballot` | 0.0815 | 0.0716 | 1.14x | +12.2% | [+8.7, +13.8]% | 1.00 | IMPROVED |
| `t1_lane_masks` | 0.2196 | 0.0670 | 3.28x | +69.5% | [+66.8, +69.3]% | 1.00 | IMPROVED |
| `t1_sync_subgroup_vs_block` | 0.0790 | 0.0313 | 2.52x | +60.4% | [+56.1, +60.4]% | 1.00 | IMPROVED |
| `t2_match_any_low_card` | 0.0263 | 0.0218 | 1.21x | +17.2% | [+4.6, +22.9]% | 0.71 | IMPROVED |
| `t2_match_any_high_card` | 0.0572 | 0.0212 | 2.69x | +62.9% | [+56.1, +62.9]% | 1.00 | IMPROVED |
| `t2_multi_prefix_sum` | 0.2602 | 0.0423 | 6.15x | +83.7% | [+82.0, +83.8]% | 1.00 | IMPROVED |
| `t2_multi_prefix_product` | 0.2607 | 0.0427 | 6.11x | +83.6% | [+80.7, +83.2]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_and` | 0.2783 | 0.0423 | 6.59x | +84.8% | [+82.0, +84.5]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_or` | 0.2784 | 0.0425 | 6.55x | +84.7% | [+81.9, +84.5]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_xor` | 0.2782 | 0.0425 | 6.54x | +84.7% | [+84.1, +84.9]% | 1.00 | IMPROVED |
| `t2_multi_prefix_count_bits` | 0.0222 | 0.0212 | 1.05x | +4.4% | [-13.3, +8.4]% | 0.57 | INCONCLUSIVE |
| `t2_clustered_sum` | 0.0662 | 0.0665 | 1.00x | -0.5% | [-3.8, +2.9]% | 0.29 | NEUTRAL |
| `t2_clustered_product` | 0.0667 | 0.0667 | 1.00x | +0.0% | [-4.0, +1.9]% | 0.38 | NEUTRAL |
| `t2_clustered_min` | 0.0663 | 0.0666 | 0.99x | -0.6% | [-2.9, +3.2]% | 0.38 | NEUTRAL |
| `t2_clustered_max` | 0.0662 | 0.0666 | 0.99x | -0.5% | [-2.6, +3.4]% | 0.29 | NEUTRAL |
| `t2_clustered_bit_and` | 0.0663 | 0.0666 | 0.99x | -0.6% | [-3.8, +3.2]% | 0.29 | NEUTRAL |
| `t2_clustered_bit_or` | 0.0668 | 0.0666 | 1.00x | +0.3% | [-2.4, +4.0]% | 0.43 | NEUTRAL |
| `t2_clustered_bit_xor` | 0.0662 | 0.0666 | 0.99x | -0.5% | [-3.4, +2.8]% | 0.29 | NEUTRAL |
| `t2_clustered_vs_shared_tile` | 0.0243 | 0.0226 | 1.08x | +7.0% | [+8.5, +26.3]% | 0.67 | IMPROVED |
| `t2_quad_read_lane_at` | 0.0347 | 0.0350 | 0.99x | -1.0% | [-5.6, +5.4]% | 0.52 | INCONCLUSIVE |
| `t2_quad_swap_x` | 0.0303 | 0.0290 | 1.04x | +4.3% | [-5.2, +6.6]% | 0.62 | INCONCLUSIVE |
| `t2_quad_swap_y` | 0.0300 | 0.0285 | 1.06x | +5.3% | [-3.2, +9.9]% | 0.62 | INCONCLUSIVE |
| `t2_quad_swap_diagonal` | 0.0290 | 0.0302 | 0.96x | -4.4% | [-10.0, +3.1]% | 0.57 | INCONCLUSIVE |
| `t2_quad_all` | 0.1634 | 0.1297 | 1.26x | +20.6% | [+18.6, +21.3]% | 1.00 | IMPROVED |
| `t2_quad_any` | 0.1398 | 0.1246 | 1.12x | +10.9% | [+8.2, +11.3]% | 1.00 | IMPROVED |
| `t2_warp_rotate_full` | 0.0395 | 0.0393 | 1.01x | +0.6% | [-5.1, +3.9]% | 0.62 | INCONCLUSIVE |
| `t2_warp_rotate_clustered` | 0.0405 | 0.0395 | 1.02x | +2.3% | [-2.7, +6.3]% | 0.67 | INCONCLUSIVE |
| `expect_if_assume_hot_cold` | 0.0251 | 0.0221 | 1.14x | +12.0% | [-6.8, +12.3]% | 0.52 | INCONCLUSIVE |
| `expect_if_assume_skewed_false` | 0.0213 | 0.0252 | 0.84x | -18.7% | [-16.4, +2.8]% | 0.43 | INCONCLUSIVE |
| `expect_switch_int_hint` | 0.0238 | 0.0209 | 1.14x | +12.2% | [-3.6, +15.5]% | 0.67 | INCONCLUSIVE |
| `expect_mishint_control` | 0.0229 | 0.0219 | 1.04x | +4.2% | [-8.8, +8.5]% | 0.52 | INCONCLUSIVE |
| `expect_vector_passthrough` | 0.0251 | 0.0234 | 1.07x | +6.7% | [-5.4, +7.7]% | 0.52 | INCONCLUSIVE |

VK rerun notes (sequential isolated runs): `vk_rerun_borderline.json` (51 iter) gave
`t1_warp_broadcast_vs_readlane` NEUTRAL (+0.2%), `t1_prefix_count_bits_incl` NEUTRAL (+6.1%, CI [-0.5,+2.6]),
`t2_match_any_low_card` INCONCLUSIVE (+2.7%, CI [-3.0,+6.0]), `t2_multi_prefix_count_bits` INCONCLUSIVE (-2.1%),
`t2_quad_read_lane_at` NEUTRAL (+0.9%), `t2_quad_swap_x` INCONCLUSIVE (+1.1%),
`t2_quad_swap_y` NEUTRAL (+1.2%), `t2_quad_swap_diagonal` INCONCLUSIVE (+1.1%),
`t2_warp_rotate_full` NEUTRAL (+0.8%), `t2_warp_rotate_clustered` NEUTRAL (+2.2%).
So the VK small-kernel signal is at most ±5% noise: quad/rotate are neutral/no-op; low-card match-any
win at 4 keys is not reliable on VK (high-card 2.7× remains large and clear).

### DX12 (DXIL)

| Case | base ms | opt ms | speedup | improvement | 95% CI | win | verdict |
|---|---:|---:|---:|---:|---|---:|---|
| `t1_warp_broadcast_shared` | 0.1611 | 0.0360 | 4.48x | +77.7% | [+77.3, +77.9]% | 1.00 | IMPROVED |
| `t1_warp_broadcast_vs_readlane` | 0.0312 | 0.0307 | 1.02x | +1.8% | [-0.5, +1.6]% | 0.71 | NEUTRAL |
| `t1_shuffle_xor_reduction` | 0.1150 | 0.1157 | 0.99x | -0.6% | [-0.7, -0.6]% | 0.00 | NEUTRAL |
| `t1_shuffle_up_scan` | 0.1799 | 0.1799 | 1.00x | +0.0% | [-0.0, +0.1]% | 0.67 | NEUTRAL |
| `t1_shuffle_down_reduction` | 0.1700 | 0.2364 | 0.72x | -39.1% | [-39.4, -38.9]% | 0.00 | REGRESSED |
| `t1_prefix_count_bits_incl` | 0.0583 | 0.0583 | 1.00x | +0.0% | [-0.1, +0.0]% | 0.48 | NEUTRAL |
| `t1_prefix_sum_incl` | 0.1277 | 0.1277 | 1.00x | +0.0% | [-0.0, +0.0]% | 0.52 | NEUTRAL |
| `t1_prefix_product_incl` | 0.1277 | 0.1277 | 1.00x | +0.0% | [-0.3, +0.5]% | 0.52 | NEUTRAL |
| `t1_last_active_lane` | 0.0941 | 0.0940 | 1.00x | +0.1% | [-0.3, +0.5]% | 0.57 | NEUTRAL |
| `t1_ballot_find_msb` | 0.0657 | 0.0653 | 1.01x | +0.6% | [+0.4, +0.6]% | 0.95 | NEUTRAL |
| `t1_ballot_bit_extract` | 0.1172 | 0.1063 | 1.10x | +9.3% | [+9.2, +9.3]% | 1.00 | IMPROVED |
| `t1_inverse_ballot` | 0.0645 | 0.0521 | 1.24x | +19.3% | [+19.1, +19.3]% | 1.00 | IMPROVED |
| `t1_lane_masks` | 0.1842 | 0.0654 | 2.82x | +64.5% | [+64.5, +64.5]% | 1.00 | IMPROVED |
| `t1_sync_subgroup_vs_block` | 0.0889 | 0.0388 | 2.29x | +56.3% | [+58.0, +62.5]% | 1.00 | IMPROVED |
| `t2_match_any_low_card` | 0.0215 | 0.0201 | 1.07x | +6.6% | [+4.7, +7.6]% | 0.95 | IMPROVED |
| `t2_match_any_high_card` | 0.0572 | 0.0213 | 2.68x | +62.7% | [+61.5, +62.7]% | 1.00 | IMPROVED |
| `t2_multi_prefix_sum` | 0.2622 | 0.0380 | 6.90x | +85.5% | [+84.6, +85.4]% | 1.00 | IMPROVED |
| `t2_multi_prefix_product` | 0.2634 | 0.0379 | 6.95x | +85.6% | [+85.3, +85.7]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_and` | 0.2794 | 0.0381 | 7.33x | +86.4% | [+85.8, +86.4]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_or` | 0.2792 | 0.0381 | 7.33x | +86.4% | [+85.6, +86.3]% | 1.00 | IMPROVED |
| `t2_multi_prefix_bit_xor` | 0.2794 | 0.0384 | 7.27x | +86.2% | [+85.5, +86.2]% | 1.00 | IMPROVED |
| `t2_multi_prefix_count_bits` | 0.0222 | 0.0376 | 0.59x | -69.3% | [-73.0, -63.9]% | 0.00 | REGRESSED |
| `t2_clustered_sum` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_product` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_min` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_max` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_bit_and` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_bit_or` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_bit_xor` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_clustered_vs_shared_tile` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_quad_read_lane_at` | 0.0394 | 0.0382 | 1.03x | +2.8% | [+2.5, +3.1]% | 1.00 | NEUTRAL |
| `t2_quad_swap_x` | 0.0302 | 0.0376 | 0.80x | -24.7% | [-25.8, -23.9]% | 0.00 | REGRESSED |
| `t2_quad_swap_y` | 0.0294 | 0.0327 | 0.90x | -11.3% | [-11.0, -9.5]% | 0.00 | REGRESSED |
| `t2_quad_swap_diagonal` | 0.0294 | 0.0322 | 0.91x | -9.4% | [-10.6, -8.9]% | 0.00 | REGRESSED |
| `t2_quad_all` | 0.1167 | 0.0935 | 1.25x | +19.9% | [+19.8, +19.9]% | 1.00 | IMPROVED |
| `t2_quad_any` | 0.0976 | 0.0749 | 1.30x | +23.2% | [+23.1, +23.2]% | 1.00 | IMPROVED |
| `t2_warp_rotate_full` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `t2_warp_rotate_clustered` | — | — | — | — | — | — | SKIP (unsupported flag) |
| `expect_if_assume_hot_cold` | 0.0218 | 0.0216 | 1.01x | +0.8% | [-2.0, +1.2]% | 0.62 | NEUTRAL |
| `expect_if_assume_skewed_false` | 0.0217 | 0.0216 | 1.01x | +0.6% | [-0.7, +2.0]% | 0.48 | NEUTRAL |
| `expect_switch_int_hint` | 0.0214 | 0.0214 | 1.00x | -0.2% | [-1.1, +1.3]% | 0.48 | NEUTRAL |
| `expect_mishint_control` | 0.0214 | 0.0212 | 1.01x | +0.9% | [+0.8, +3.3]% | 0.76 | NEUTRAL |
| `expect_vector_passthrough` | 0.0250 | 0.0247 | 1.01x | +1.3% | [-1.8, +1.9]% | 0.52 | NEUTRAL |

### Two-process Vulkan EXPECT ON vs OFF

`vk.json` (on) vs `vk_expect_off.json` (off), both 21 paired samples:

| Case | ON base → opt (imp%, verdict) | OFF base → opt (imp%, verdict) | base ON/OFF ratio / opt ON/OFF ratio | win ON / OFF |
|---|---|---|---|---|
| `expect_if_assume_hot_cold` | 0.0251 -> 0.0221 (+12.0%, INCONCLUSIVE) | 0.0275 -> 0.0244 (+11.1%, INCONCLUSIVE) | 0.915 / 0.905 | 0.52 / 0.57 |
| `expect_if_assume_skewed_false` | 0.0213 -> 0.0252 (-18.7%, INCONCLUSIVE) | 0.0222 -> 0.0214 (+3.7%, INCONCLUSIVE) | 0.956 / 1.178 | 0.43 / 0.52 |
| `expect_switch_int_hint` | 0.0238 -> 0.0209 (+12.2%, INCONCLUSIVE) | 0.0260 -> 0.0216 (+17.3%, INCONCLUSIVE) | 0.912 / 0.968 | 0.67 / 0.57 |
| `expect_mishint_control` | 0.0229 -> 0.0219 (+4.2%, INCONCLUSIVE) | 0.0226 -> 0.0216 (+4.8%, INCONCLUSIVE) | 1.011 / 1.016 | 0.52 / 0.57 |
| `expect_vector_passthrough` | 0.0251 -> 0.0234 (+6.7%, INCONCLUSIVE) | 0.0223 -> 0.0219 (+1.7%, INCONCLUSIVE) | 1.124 / 1.067 | 0.52 / 0.52 |

Cross-process baseline median ratio across all 43 cases has median 0.998 (no systematic dispatch-bounds
`OpExpectKHR` cost or gain measurable). Expect cases are noisy at 22–25 µs VK; `vk_rerun_expect.json` (101 iter)
gave: hot_cold INCONCLUSIVE (-3.9%), skewed_false INCONCLUSIVE (-0.2%), switch INCONCLUSIVE (-3.1%),
mishint INCONCLUSIVE (+6.8%), vector NEUTRAL (+2.4%). Conclusion: OpExpectKHR is emitted and validated on
Vulkan, but no consistent measurable speedup or misprediction penalty was observed on this driver/GPU.

## 4. NCU Counters & Disassembly Evidence (CUDA, `--set detailed`, NCU 2026.4.0)

Per-kernel steady-state capture via `--profile-scope` (one dispatch per arm, `--quick`). Stalls are normalized
to PC-sampling samples; `inst` is `smsp__inst_executed.sum` (warp instructions); `shared_ops` = shared ld+st.
Durations are NCU-replayed kernel durations, slightly different from benchmark medians.

| Case | Arm | dur µs | regs | occupancy | inst | shared ops | ALU pipe | LSU pipe | top stall shares |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `t1_warp_broadcast_shared` | baseline | 55.9 | 16 | 95.1% | 26.1M | 4194304 | 56.7% | 75.5% | barrier 46%; short_scoreboard 15%; wait 12%; not_selected 7% |
| `t1_warp_broadcast_shared` | optimized | 43.5 | 16 | 94.0% | 21.9M | 0 | 84.9% | 49.9% | not_selected 32%; math_pipe_throttle 29%; short_scoreboard 16%; wait 9% |
| `t1_shuffle_xor_reduction` | baseline | 120.0 | 16 | 94.4% | 93.9M | 0 | 81.8% | 85.9% | short_scoreboard 28%; not_selected 25%; wait 22%; selected 9% |
| `t1_shuffle_xor_reduction` | optimized | 135.3 | 16 | 94.2% | 83.4M | 0 | 91.4% | 76.1% | not_selected 27%; math_pipe_throttle 24%; wait 22%; short_scoreboard 14% |
| `t1_prefix_sum_incl` | baseline | 785.4 | 27 | 94.9% | 416.8M | 0 | 95.4% | 15.6% | not_selected 42%; math_pipe_throttle 40%; wait 8%; selected 6% |
| `t1_prefix_sum_incl` | optimized | 785.3 | 27 | 94.9% | 416.8M | 0 | 95.4% | 15.6% | not_selected 43%; math_pipe_throttle 40%; wait 8%; selected 6% |
| `t1_ballot_bit_extract` | baseline | 92.9 | 16 | 94.1% | 49.4M | 0 | 83.4% | 1.0% | not_selected 34%; math_pipe_throttle 34%; wait 15%; dispatch_stall 7% |
| `t1_ballot_bit_extract` | optimized | 106.3 | 16 | 94.3% | 53.6M | 0 | 82.4% | 0.9% | not_selected 36%; math_pipe_throttle 33%; wait 16%; selected 7% |
| `t2_match_any_high_card` | baseline | 46.8 | 16 | 46.4% | 17.7M | 0 | 77.5% | 27.7% | wait 40%; short_scoreboard 27%; selected 10%; math_pipe_throttle 8% |
| `t2_match_any_high_card` | optimized | 14.0 | 16 | 52.2% | 0.7M | 0 | 6.5% | 1.1% | short_scoreboard 89%; imc_miss 3%; drain 3%; wait 2% |
| `t2_multi_prefix_sum` | baseline | 225.5 | 17 | 81.5% | 112.6M | 0 | 91.8% | 36.1% | not_selected 37%; math_pipe_throttle 32%; wait 17%; selected 8% |
| `t2_multi_prefix_sum` | optimized | 103.0 | 28 | 81.3% | 53.4M | 0 | 94.2% | 15.2% | not_selected 36%; math_pipe_throttle 35%; wait 12%; selected 10% |
| `t2_multi_prefix_count_bits` | baseline | 12.4 | 16 | 86.8% | 5.4M | 0 | 59.8% | 2.8% | short_scoreboard 64%; wait 14%; selected 6%; mio_throttle 4% |
| `t2_multi_prefix_count_bits` | optimized | 12.4 | 16 | 86.8% | 5.4M | 0 | 59.8% | 2.8% | short_scoreboard 55%; mio_throttle 11%; wait 11%; selected 6% |
| `t2_clustered_sum` | baseline | 63.9 | 16 | 94.3% | 28.9M | 0 | 34.7% | 98.3% | short_scoreboard 58%; mio_throttle 16%; wait 9%; not_selected 8% |
| `t2_clustered_sum` | optimized | 739.5 | 30 | 95.0% | 398.0M | 0 | 95.8% | 16.5% | not_selected 42%; math_pipe_throttle 40%; wait 7%; selected 6% |
| `t2_clustered_vs_shared_tile` | baseline | 15.1 | 18 | 70.6% | 3.0M | 1179648 | 13.3% | 87.4% | mio_throttle 30%; barrier 24%; wait 16%; short_scoreboard 11% |
| `t2_clustered_vs_shared_tile` | optimized | 52.4 | 30 | 63.2% | 25.0M | 0 | 93.1% | 16.1% | not_selected 32%; math_pipe_throttle 29%; selected 16%; wait 15% |
| `t2_quad_swap_x` | baseline | 25.9 | 16 | 91.1% | 18.4M | 0 | 67.4% | 86.8% | short_scoreboard 34%; not_selected 21%; wait 20%; selected 10% |
| `t2_quad_swap_x` | optimized | 25.6 | 16 | 91.0% | 18.4M | 0 | 68.2% | 87.4% | short_scoreboard 29%; not_selected 26%; wait 20%; selected 9% |
| `t2_warp_rotate_full` | baseline | 35.9 | 16 | 91.9% | 26.8M | 0 | 76.8% | 61.4% | not_selected 39%; short_scoreboard 21%; wait 12%; selected 10% |
| `t2_warp_rotate_full` | optimized | 35.7 | 16 | 91.9% | 26.8M | 0 | 77.0% | 61.6% | not_selected 41%; short_scoreboard 21%; wait 11%; math_pipe_throttle 9% |
| `expect_if_assume_hot_cold` | baseline | 10.1 | 16 | 44.8% | 3.8M | 0 | 55.1% | 29.4% | wait 28%; drain 17%; branch_resolving 13%; selected 12% |
| `expect_if_assume_hot_cold` | optimized | 10.0 | 16 | 45.0% | 3.8M | 0 | 55.3% | 29.5% | wait 28%; drain 19%; selected 11%; branch_resolving 10% |

Key counter takeaways:
- **`t1_warp_broadcast_shared`**: removing shared staging + 2 `bar.sync` eliminates 4.19M shared ops and drops
  barrier stall 45.5% → 0; duration 55.9 → 43.5 µs (+22% in paired timing). ALU pipe rises 56.7→84.9% (less stall).
- **`t2_match_any_high_card`**: warp instructions 17.7M → 0.69M (25.7× fewer) with `match.any.sync`;
  duration 46.8 → 14.0 µs (3.25× paired), occupancy 46→52%.
- **`t2_multi_prefix_sum`**: instructions 112.6M → 53.4M, branch instructions 8.68M → 0.295M, duration
  225.5 → 103.0 µs (2.18×), regs 17→28; SASS still expands 5 `fns.b32` but unrolled 5-step emulation beats the
  32-iteration peel loop.
- **`t2_clustered_sum`**: 28.9M → 398.0M instructions (13.8×), regs 16→30, duration 63.9 → 739.5 µs
  (11.6× slower), math-pipe throttle 0.5% → 40.5%; the 3-shuffle butterfly uses only 3 `SHFL.IDX`/iter while
  the builtin emits 5 `fns.b32` + 6 `SHFL.IDX` and ptxas expands each `fns` into a long bit-scan sequence
  (SASS static 256 vs 80).
- **`t2_clustered_vs_shared_tile`**: shared baseline uses 1.18M shared ops + 24% barrier stall; builtin arm
  executes 8.4× more instructions and is 3.4× slower on CUDA.
- **`t1_prefix_sum_incl`**: both arms identical 416.8M inst, 27 regs, 95.4% ALU pipe, 785 µs -> neutral
  (CUDA LLVM lowers both to the same 5-stage `fns+shfl` sequence).
- **`t1_shuffle_xor_reduction`**: optimized executes 83.4M vs 93.9M inst (11% fewer) but duration rises
  120.0 → 135.3 µs; short_scoreboard falls 28→14% while math_pipe_throttle rises 6→24% (SHFL.BFLY vs SHFL.IDX
  scheduling/throughput effect on sm_89), matching the paired regression.
- **`t1_ballot_bit_extract`**: extra 128-bit range-check predicates raise inst 49.4M → 53.6M and duration
  92.9 → 106.3 µs (-14% paired on CUDA); VK/DX improved because their codegen/baseline differ.
- **`t2_quad_swap_x` / `t2_warp_rotate_full`**: identical instruction counts (18.4M / 26.8M) -> neutral.
- **`expect_if_assume_hot_cold`**: identical inst (3.82M), duration 10.08 vs 10.02 µs, identical PTX/SASS ->
  pure pass-through on CUDA.

## 5. Actionable DSL Recipes & Applicability Boundaries

### 5.1 Tier 1 rules

1. **Use `warp_broadcast(v, lane)` instead of shared-memory staging + barriers**: biggest Tier 1 win on
   VK (+73.5%) and DX (+77.7%; 4.47×) and CUDA (+22%); eliminates shared ld/st and barrier stalls
   (CUDA NCU 45.5% barrier stall → 0, 4.19M shared ops → 0). For a uniform-lane read with no staging, measured
   neutral vs `warp_read_lane` on CUDA/DX/VK (op-level IR is SHFL.IDX vs broadcast/read_lane; use either).
2. **Use `warp_shuffle_up` / `warp_shuffle_down` for warp scans/reductions when the backend has native
   relative shuffle**: CUDA +14.7% / +15.8%, VK +31.8% / +9.7%. **DX caveat**: `shuffle_up` neutral, and
   `shuffle_down` **regressed −39.1%** because DXIL codegen recomputes `waveGetLaneIndex`/`waveGetLaneCount`
   + bounds select every stage while the manual baseline used the runtime lane-count argument; prefer
   `warp_read_lane(v, src)` with precomputed source on DX for shuffle-down loops.
3. **`warp_shuffle_xor` is not automatically faster than `warp_read_lane(v, lane ^ d)`**: on CUDA
   (`SHFL.BFLY` vs `SHFL.IDX`) it executed 11% fewer instructions yet measured **−12.7% slower**
   (confirmed −12.8% at 31 iterations); NCU showed math-pipe throttle 6.3→24.4%. Use `shuffle_xor` for
   clarity when the lane expression is expensive (e.g., multi-term), but benchmark if the loop is hot;
   on VK it was +6.8% (OpGroupNonUniformShuffleXor), DX neutral (same waveReadLaneAt).
4. **`warp_prefix_sum_inclusive` / `warp_prefix_product_inclusive`**: on VK native
   `OpGroupNonUniformIAdd/IMul InclusiveScan` beats exclusive+op by **+26.9% / +24.6%**; on CUDA the
   LLVM lowering produces identical `fns+shfl` code (neutral 0%) and DX identical `wavePrefixOp` (neutral 0%).
   Prefer inclusive for clarity; expect VK gains only.
5. **`warp_prefix_count_bits_inclusive`**: VK/DX/CUDA codegen matches the pre-existing
   `warp_prefix_count_bits(pred) + pred` lowering (CUDA/DX neutral; VK +6.1% median but CI includes 0).
   Use for clarity; no reliable cross-backend speedup.
6. **`warp_last_active_lane`, `warp_ballot_find_msb`, `warp_inverse_ballot`**: last_active_lane and
   ballot_find_msb neutral on all backends (CUDA/DX same clz/ballot code; VK software FindUMsb select chain).
   `warp_inverse_ballot` wins on VK +12.2% and DX +19.3% (native InverseBallot vs manual bit test), neutral
   on CUDA. `warp_ballot_bit_extract` is backend-sensitive: **CUDA −14.2% regression** (extra 128-bit range
   check) while VK +11.8% and DX +9.3%; on CUDA use `((word >> lane) & 1) != 0` inline for lane<32.
7. **Use `warp_lane_mask_{eq,ge,gt,le,lt}()` instead of manual bit math**: CUDA +12.9%, VK +69.5%,
   DX +64.5%; VK/DX codegen folds them to compact arithmetic selects (no subgroup op), and on CUDA the
   helper avoids branchy mask construction.
8. **`sync_subgroup()` vs `sync_block()`**: CUDA +13.0% (`bar.warp.sync` vs `bar.sync`), VK +60.4%
   (Subgroup-scope `OpControlBarrier` vs Workgroup-scope), DX +56.3% (DXIL no-op vs `dx.op.barrier`).
   **Never rely on it for memory visibility on DX** (no wave-only barrier/fence in DXIL; compiler emits 0
   instructions) and on VK it still carries Vulkan memory semantics; use only for register/control-flow
   synchronization unless the backend contract guarantees memory visibility.

### 5.2 Tier 2 rules

1. **`warp_match_any` scales with key cardinality**: high-cardinality (~16/32 distinct keys/warp)
   **CUDA 3.25× (+69.3%) / VK 2.69× (+62.9%) / DX 2.68× (+62.7%)**; CUDA NCU warp instructions 17.7M→0.69M.
   Low-cardinality (4 buckets/warp) CUDA +37.1%, DX +6.6%, VK +17.2% initial but 51-iter rerun INCONCLUSIVE
   (+2.7%, CI [-3.0,+6.0]) → treat VK 4-key as neutral; use `warp_match_any` when keys are sparse/unknown
   or when replacing a multi-lane peel loop; hardware `match.any.sync`/`PartitionEXT`/`waveMatch` dominates.
2. **`warp_multi_prefix_{sum,product,bit_and,bit_or,bit_xor}`**: native on VK
   (`PartitionEXT + PartitionedExclusiveScanEXT`) **6.1–6.6× (+83.6–84.8%)** and DX (`WaveMultiPrefixOp`)
   **6.9–7.3× (+85.5–86.4%)**; CUDA emulated (`match.any + 5×fns + 6×shfl`) still **2.16–2.32×
   (+53.8–56.8%)** vs a naive 32-iteration peel loop, with regs 17→28 and 2.1× fewer warp instructions.
   Use them for partitioned scans; on CUDA prefer direct 5-step shuffle emulation only if replacing a
   smarter baseline.
3. **`warp_multi_prefix_count_bits`**: **do not assume it wins**. CUDA PTX is identical to
   `popcount(warp_active_bit_mask(pred) & partition_mask & warp_lane_mask_lt())` (NEUTRAL −0.2%), VK
   inconclusive (±5% noise), and **DX REGRESSED −69.3%** (`WaveMultiPrefixBitCount` 0.0376 ms vs manual
   ballot+popcount 0.0222 ms; baseline 0.0222 vs opt 0.0376, win=0). Prefer manual ballot & mask & popcount
   on DX/CUDA; test on VK.
4. **`warp_clustered_*`: avoid on CUDA LLVM-to-PTX for small clusters** — **REGRESSED 11–12×**
   (speedup 0.08–0.09×; −1047% to −1081%; `t2_clustered_vs_shared_tile` shared baseline 0.0147 ms vs
   clustered 0.0499 ms, −238.6%). Cause: PTX `fns.b32` emulation expands on sm_89 to 256 static SASS instr
   and 398M executed warp instr vs 28.9M, regs 30 vs 16, math pipe throttle 40.5%. Use the explicit
   `log2(cluster_size)` butterfly (`warp_read_lane(v, lane ^ d)`) or shared staging on CUDA.
   On VK native `ClusteredReduce` is neutral vs 3-shuffle butterfly at cluster 8 (±0.6%); `clustered_vs_shared_tile`
   was +7.0% (21-iter) / +20.6% (off-run 21-iter) but noisy (~24–48% dispersion) — only a modest/noisy win
   over shared reduction; DX skips (Clustered flag unsupported).
5. **Quad operations**: `quad_read_lane_at` is neutral vs `warp_read_lane(v, base|q)` on all three
   (CUDA −0.1%, DX +2.8% NEUTRAL by threshold CI, VK +0.9% rerun NEUTRAL); native `QuadBroadcast`/`quadReadLaneAt`
   matches read-lane. `quad_swap_{x,y,diagonal}`: CUDA neutral (+0.6–0.8%, SHFL.BFLY vs IDX), VK
   neutral/inconclusive (+1% rerun), **DX REGRESSED −24.7%/−11.3%/−9.4%** (`dx.op.quadOp` slower than
   `WaveReadLaneAt`); prefer `warp_read_lane(v, lane ^ 1/2/3)` on DX.
6. **`quad_all` / `quad_any`**: **VK +20.6% / +10.9%, DX +19.9% / +23.2%**, CUDA neutral (two ballots both
   arms). VK/DX lower them to two `GroupNonUniformBallot`/`waveActiveBallot` calls (not a native quad-vote
   instruction) plus nibble math, yet still beat the hand-written ballot/mask baseline because codegen emits
   fewer ops; use them over manual quad ballots.
7. **`warp_rotate`**: no measured benefit today. CUDA neutral (emulated `shfl.sync.idx` same as baseline),
   VK neutral/inconclusive because compute-target feature serialization clears `subgroup_rotate` so it emits
   `OpGroupNonUniformShuffle` fallback (not `OpGroupNonUniformRotateKHR`/`SPV_KHR_subgroup_rotate`), DX skips
   (Rotate flag not reported). Use explicit `warp_read_lane(v, (lane+delta) & (n-1))` for now; revisit if
   native rotate lowering is enabled.
8. **`EXPECT` / `likely` / `unlikely` / `$if_assume` / `$elif_assume`**:
   - Only Vulkan emits `OpExpectKHR` (with `SPV_KHR_expect_assume`; default on, toggle via
     `VulkanDeviceConfigExt::enable_shader_expect_assume()`). Verified artifacts: capability 6030,
     `OpExtension "SPV_KHR_expect_assume"`, boolean `%bool`/integer `%uint`/vector `%v4uint`
     `OpExpectKHR`, plus backend dispatch-bounds `OpExpectKHR %bool ... %false` in both arms; OFF removes
     all of them.
   - CUDA PTX and DXIL are byte/IR-identical to baseline arms for all five EXPECT cases; measured NEUTRAL
     on CUDA (|imp| ≤0.1%, SASS/NCU identical 3.82M inst) and DX (≤1.3%, CI excludes 5%). Semantics are
     safe: never substitutes `expected` for `value` (validated by exact oracle; vector recurrence catches any
     substitution).
   - Vulkan: measured INCONCLUSIVE for hot/cold, skewed-false, switch, mis-hint and vector cases (CI ±5–7%
     before rerun; 101-iter rerun still INCONCLUSIVE for 4, vector NEUTRAL +2.4%). No consistent speedup or
     wrong-hint penalty on this driver/GPU; cross-process ON/OFF baseline medians differ by <1% median.
   - Contract: `expect(value, expected)` returns `value` verbatim, accepts bool/integer scalar or vector
     only, safe (unlike `assume()` which has UB if false). Use it as documentation/metadata; never depend
     on a measurable win, and never replace `assume()` with it where UB-based simplification is required.
     `$if_assume(cond, false)` / `dsl::unlikely` emits expected=false; wrong hint stays semantically safe.

### 5.3 Practical checklist when choosing a subgroup intrinsic

1. Check the actual built route first (CUDA LLVM-to-PTX vs AST/NVRTC; VK compute serializer feature mask;
   DX shader model/feature flags), then query `device.query_subgroup_capabilities()` at runtime.
2. Inspect emitted PTX/SASS/SPIR-V/DXIL in `--artifact-dir` before trusting an "intrinsic should be faster"
   assumption: `fns.b32` expansion (CUDA clustered/multi-prefix), `waveGetLaneCount`/bounds recomputation
   (DX shuffle-down), serializer-cleared rotate, range-check predicates (CUDA ballot-bit-extract), and
   pass-through EXPECT.
3. Compare against the strongest pre-existing DSL baseline (e.g., power-of-two mask `& (n-1)`, not `%`;
   `warp_read_lane(v, lane ^ d)` vs butterfly; manual bit math vs lane-mask helper). Use runtime parameters
   for deltas/lanes/thresholds so the compiler cannot constant-fold; use whole-block dispatches for any
   kernel with barriers/collectives.
4. Keep the paired interleaved harness (`--warmup 5 --iterations 21 --threshold 5%`) with pre/post oracles
   and canaries; for sub-50 µs VK/DX kernels increase iterations (51–101) or enlarge the timed workload.
   Never run two GPU benchmarks concurrently (this contaminated one rerun with 40–120% dispersion).
5. Skip unsupported feature flags with `mark_skipped` and the exact flag name instead of failing or lowering
   into a silent emulation you did not intend to benchmark.

## 6. Reproduce Commands

```bash
# Build (XMake release; CMake target also builds)
xmake build benchmark_subgroup_expect
cmake --build build --target benchmark_subgroup_expect -- -j 8

# Correctness gates (no timing)
./bin/release/benchmark_subgroup_expect.exe cuda --verify-only
./bin/release/benchmark_subgroup_expect.exe vk --verify-only
./bin/release/benchmark_subgroup_expect.exe vk --vk-expect-assume=0 --verify-only
./bin/release/benchmark_subgroup_expect.exe dx --verify-only

# Full paired A/B (warmup 5, 21 iterations, 5% threshold; artifacts/stats saved)
./bin/release/benchmark_subgroup_expect.exe cuda --warmup 5 --iterations 21 --threshold 5.0 \
  --json benchmark_results/subgroup_expect/cuda.json --csv benchmark_results/subgroup_expect/cuda.csv \
  --stats-dir benchmark_results/subgroup_expect/stats_cuda \
  --artifact-dir benchmark_results/subgroup_expect/artifacts_cuda
./bin/release/benchmark_subgroup_expect.exe vk --warmup 5 --iterations 21 --threshold 5.0 \
  --json benchmark_results/subgroup_expect/vk.json --csv benchmark_results/subgroup_expect/vk.csv \
  --stats-dir benchmark_results/subgroup_expect/stats_vk \
  --artifact-dir benchmark_results/subgroup_expect/artifacts_vk
./bin/release/benchmark_subgroup_expect.exe vk --vk-expect-assume=0 --warmup 5 --iterations 21 --threshold 5.0 \
  --json benchmark_results/subgroup_expect/vk_expect_off.json --csv benchmark_results/subgroup_expect/vk_expect_off.csv \
  --stats-dir benchmark_results/subgroup_expect/stats_vk_expect_off \
  --artifact-dir benchmark_results/subgroup_expect/artifacts_vk_expect_off
./bin/release/benchmark_subgroup_expect.exe dx --warmup 5 --iterations 21 --threshold 5.0 \
  --json benchmark_results/subgroup_expect/dx.json --csv benchmark_results/subgroup_expect/dx.csv \
  --stats-dir benchmark_results/subgroup_expect/stats_dx \
  --artifact-dir benchmark_results/subgroup_expect/artifacts_dx

# Isolated/noise reruns
./bin/release/benchmark_subgroup_expect.exe vk --case expect_if_assume_hot_cold,expect_if_assume_skewed_false,expect_switch_int_hint,expect_mishint_control,expect_vector_passthrough --iterations 101 --warmup 10 --json benchmark_results/subgroup_expect/vk_rerun_expect.json
./bin/release/benchmark_subgroup_expect.exe vk --case t1_warp_broadcast_vs_readlane,t1_prefix_count_bits_incl,t2_match_any_low_card,t2_multi_prefix_count_bits,t2_quad_read_lane_at,t2_quad_swap_x,t2_quad_swap_y,t2_quad_swap_diagonal,t2_warp_rotate_full,t2_warp_rotate_clustered --iterations 51 --warmup 10 --json benchmark_results/subgroup_expect/vk_rerun_borderline.json
./bin/release/benchmark_subgroup_expect.exe cuda --case t1_shuffle_xor_reduction,t1_ballot_bit_extract --iterations 31 --warmup 5 --json benchmark_results/subgroup_expect/cuda_rerun_borderline.json

# NCU (example; --profile-scope brackets one steady-state dispatch per arm)
ncu --target-processes all --profile-from-start off -k regex:lc_ab_t2_clustered_sum \
  --launch-count 2 --set detailed -f -o benchmark_results/subgroup_expect/ncu_t2_clustered_sum \
  ./bin/release/benchmark_subgroup_expect.exe cuda --case t2_clustered_sum --quick --profile-scope
# Parse: ncu --import <rep>.ncu-repz --page raw --csv

# SPIR-V / DXIL / SASS inspection
AMD="/c/Program Files/AMD/Radeon Developer Tool Suite/utils/vulkan/spirv-dis.exe"
"$AMD" benchmark_results/subgroup_expect/artifacts_vk/lc_ab_expect_if_assume_hot_cold_optimized.spv | grep -E "OpExpectKHR|ExpectAssumeKHR|SPV_KHR_expect_assume"
./bin/release/luisa-validate-spirv.exe benchmark_results/subgroup_expect/artifacts_vk/lc_ab_expect_if_assume_hot_cold_optimized.spv
grep -E "barrier|waveMultiPrefix|waveMatch|quadOp" benchmark_results/subgroup_expect/artifacts_dx/lc_ab_*_optimized.dump.ll
ptxas -arch=sm_89 benchmark_results/subgroup_expect/artifacts_cuda/<kernel>.ptx -o /tmp/k.cubin && nvdisasm -c /tmp/k.cubin
```
