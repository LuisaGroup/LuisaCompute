---
name: gpu-profiling
description: Headless GPU profiling, benchmarking, shader cost-model analysis, and RenderDoc frame analysis for LuisaCompute — Nsight Compute (ncu), Nsight Systems (nsys), Nsight Graphics (ngfx), PIX/pixtool, AMD RGP/RDP, RGA, RenderDoc headless/UI capture and Event Browser/Pipeline State/shader-debug workflow, ISA/SASS/SPIR-V/DXIL disassembly, occupancy/stall/bottleneck analysis, shader cost model (`ShaderOption::stats_file_path`, `xir::analyze_xir_module_cost`, `calibrate_cost_model.py`, `codegen_cost_harness`), and swapchain-less Vulkan/DX12/CUDA capture. Use when asked why a kernel is slow, to profile or benchmark a kernel, inspect or calibrate the shader cost model, inspect SASS/ISA, capture a headless compute run on NVIDIA or AMD, or debug a wrong/black/NaN/flickering image or verify rendering pipeline state and resource contents.
---

# GPU Profiling (LuisaCompute)

Use the runtime hooks and `scripts/profiling/` scripts instead of hand-writing
capture wrappers. All scripts are Python 3.8+ **stdlib only**, print a summary,
write normalized JSON into a profiling run directory, and report missing tools
with exit code `2` (`3` = capture/parse failed, `0` = success).

## 1. Decision tree: backend × vendor → tool + script

| Backend / vendor | Primary capture | Timeline | ISA source | Script |
|---|---|---|---|---|
| CUDA / NVIDIA | `ncu` per-kernel counters + SASS | `nsys` | PTX → `ptxas` → `nvdisasm`/`cuobjdump` | `capture_ncu.py`, `capture_nsys.py`, `dump_isa.py` |
| Vulkan / NVIDIA | `ngfx` GPU Trace / Graphics Capture, RenderDoc | `nsys --trace=vulkan` | SPIR-V → `spirv-dis`; Nsight SASS | `capture_ngfx.py`, `capture_renderdoc.py`, `dump_isa.py` |
| DX12 / any | PIX `pixtool` (markers/PSO names), RenderDoc DX12 fallback | RenderDoc chrome trace | DXIL `.dump.ll` or `dxc -dumpbin`; AMD RGA | `capture_pixtool.py`, `capture_renderdoc.py`, `dump_isa.py` |
| Vulkan or DX12 / AMD | Radeon Developer Panel CLI / RGP | RGP | RGA offline (`--tool rga`) | `capture_rgp.py`, `dump_isa.py` |
| Benchmarking (all) | `benchmark_kernel_profile` (unique names, JSON, stats, manifest) | — | — | `run_bench.py` |
| Tool/GPU discovery | `probe_env.py` | — | — | `probe_env.py` |
| Shader cost model (all) | `ShaderOption::stats_file_path` JSON or `xir::analyze_xir_module_cost` | — | XIR/PTX/SASS/SPIR-V/DXIL cost stats + `hw_isa` | `run_bench.py`, `analyze_bottleneck.py`, `calibrate_cost_model.py`, `codegen_cost_harness` |
| Fuse evidence | — | — | — | `analyze_bottleneck.py` |

Verified host (2026-12, RTX 4060, driver 610.60, Windows 11): ncu 2026.4.0,
nsys 2026.5.2, ngfx 2026.3.1, PIX 2507.11, RenderDoc 1.47, CUDA 13.5,
Vulkan SDK 1.4.363.0, AMD Radeon Developer Tool Suite 2026-10-02 (RGP/RDP/RGA
installed but **AMD capture unverified on NVIDIA hardware**). Exact
flags/known gaps are recorded in `docs/source/performance/profiling.md`.

## 2. Quickstart

```bash
# 1. Record tool/GPU discovery (never fails on missing tools)
python scripts/profiling/probe_env.py --json profiling_env.json

# 2. Benchmark a named corpus kernel into profiling_runs/<UTC>_<backend>_<kernel>/
#    (writes benchmark.json, shaders.jsonl, stats/<kernel>.json, artifacts/)
python scripts/profiling/run_bench.py --backend cuda --kernel elementwise \
    --iterations 15 --warmup 3 --batch 1 \
    [--compare baseline.json] [--profile-scope] [--frame-boundary]

# 3. Hardware counters + normalized report + bottleneck.md
python scripts/profiling/capture_ncu.py --backend cuda --kernel divergent \
    --set detailed --iterations 1 --warmup 1 --batch 1 --profile-scope --analyze
python scripts/profiling/capture_ncu.py --backend cuda --kernel elementwise \
    --set full --analyze

# 4. Timeline / API overhead
python scripts/profiling/capture_nsys.py --backend cuda --kernel elementwise --trace cuda --analyze

# 5. Offline ISA from a manifest, no GPU capture required
python scripts/profiling/dump_isa.py --manifest <run>/shaders.jsonl \
    --kernel divergent --arch sm_89 --run-dir <run>
python scripts/profiling/dump_isa.py --manifest <run>/shaders.jsonl \
    --kernel divergent --run-dir <run>          # vk/dx; cuda auto-detects sm_XX

# 6. Headless captures
python scripts/profiling/capture_renderdoc.py --backend vk --kernel divergent --scope
python scripts/profiling/capture_renderdoc.py --backend dx --kernel divergent --scope
python scripts/profiling/capture_ngfx.py --backend vk --kernel divergent --frame-boundary
python scripts/profiling/capture_pixtool.py --backend dx --kernel divergent --scope
python scripts/profiling/capture_rgp.py --backend dx --kernel divergent   # AMD host or fallback

# 7. Fuse everything currently in a run directory (incl. stats/<kernel>.json cost model)
python scripts/profiling/analyze_bottleneck.py --run-dir <run>
python scripts/profiling/analyze_bottleneck.py --run-dir <run> --json out.json --markdown out.md

# 8. Cost-model calibration (offline; standalone benchmark emits stats JSON; see §7)
build/bin/benchmark_spirv_opt_passes.exe vk --case BM-1 \
  --stats-dir .kimix_cache/bm_stats --json .kimix_cache/bm_stats/vk.json
python scripts/calibrate_cost_model.py --stats-dir .kimix_cache/bm_stats \
  --bench-json .kimix_cache/bm_stats/vk.json --json-out .kimix_cache/bm_stats/calibration.json
```

Run directory layout (`profiling_runs/<UTC timestamp>_<backend>_<kernel>/`):

```
run.json          # schema 1: invocation, env, git rev, GPU(s), tool versions
benchmark.json    # benchmark_kernel_profile schema 1 output
shaders.jsonl     # copy of artifacts/shaders.jsonl (kernel ↔ symbol ↔ artifact ↔ stats)
artifacts/        # .ptx / .spv / .dxil / .dump.ll / .cu and ISA raw text
captures/         # .ncu-repz / .nsys-rep / .rdc / .ngfx-gputrace / .wpix / .rgp
reports/          # ncu_<k>.json, nsys_<k>.json, isa_<k>.json, bottleneck.{json,md}, ...
stats/            # ShaderOption::stats_file_path cost-model JSON reports
run.log           # full command lines and combined stdout/stderr
```

## 3. Complete profiler & script usage

All operational scripts live in `scripts/profiling/` and are Python 3.8+ **stdlib only**. Exit codes: `0` success, `2` requested tool/executable missing, `3` capture/parse/analysis failed; `probe_env.py` always exits `0`.

### 3.1 Common run-directory options and layout

`run_bench.py`, `capture_ncu.py`, `capture_nsys.py`, `capture_ngfx.py`, `capture_pixtool.py`, `capture_renderdoc.py`, and `capture_rgp.py` share:

| Option | Default | Meaning |
|---|---|---|
| `--run-dir DIR` | new timestamped dir | Reuse a run directory (creates `artifacts/ captures/ reports/ stats/`) |
| `--out-root DIR` | `profiling_runs/` | Parent for new `<UTC>_<backend>_<kernel>/` dirs |
| `--exe PATH` | `build/bin/benchmark_kernel_profile(.exe)` | Benchmark harness executable |
| `--backend NAME` | `cuda` | `cuda`, `vk`, or `dx` |
| `--kernel NAME` | `elementwise` | Corpus archetype selector |
| `--shape NAME` | discovered | Shape variant filter/selector |
| `--iterations N` / `--warmup N` / `--batch N` | `1` / `0` / `1` | Samples / warmup dispatches / dispatches per sample |
| `--name-prefix P` | `luisa_prof_` | ShaderOption name prefix: `<P><kernel>_<shape>` |
| `--json PATH` | per script | Optional extra/report JSON path |
| `--timeout SEC` | `600` | Subprocess timeout (seconds) |

Tool lookup order is environment override -> known Windows install dirs (newest first) -> `PATH` -> saved cache. Overrides: `NCU_PATH`, `NSYS_PATH`, `NGFX_PATH`, `PIXTOOL_PATH`, `RENDERDOC_DIR`, `RGP_DIR`, `RGA_PATH`, `CUDA_PATH`, `VULKAN_SDK`/`VK_SDK_PATH`.

Shared implementation lives in `lc_prof_common.py` (run-directory metadata, tool discovery, manifest selection, subprocess tee/logging, NCU/NSYS/PIX parsers, cost-model metric extraction).

Each run directory contains `run.json` (schema, command, git rev, GPU(s), tool versions, profiling env), `benchmark.json`, `shaders.jsonl` (copy of `artifacts/shaders.jsonl`), `artifacts/` (`.ptx/.spv/.dxil/.dump.ll/.spvasm/.cu` + ISA raw text), `captures/` (`.ncu-repz/.nsys-rep/.rdc/.ngfx-gputrace/.wpix/.rgp`), `reports/` (normalized JSON/Markdown/CSV), `stats/` (`ShaderOption::stats_file_path` JSON), and `run.log` (full commands + combined output). Capture/benchmark wrappers automatically pass `--json <run>/benchmark.json --stats-dir <run>/stats --artifact-dir <run>/artifacts` to the harness and set `LUISA_SHADER_MANIFEST=<run>/artifacts`; `--frame-boundary` with `vk` also sets `LUISA_VK_FRAME_BOUNDARY=1`.

### 3.2 `benchmark_kernel_profile` (direct harness CLI)

`benchmark_kernel_profile <backend> [--list] [--kernel NAME[,NAME...]] [--shape NAME] [--block N] [--iterations N] [--warmup N] [--batch N] [--debug-info] [--json PATH|-] [--stats-dir DIR] [--artifact-dir DIR] [--name-prefix P] [--profile-scope] [--frame-boundary] [--verify-only] [--device-index N]`.

- Defaults: `--iterations 15 --warmup 3 --batch 0` (auto), `--name-prefix luisa_prof_`; `--list` prints `<kernel> <shape> <block>` without creating a device; `--kernel histogram` selects both histogram variants; `--verify-only` disables `detailed_timing` (still runs 3 warmup + auto-batch timing loop, and suppresses capture scopes); `--debug-info` sets `ShaderOption::enable_debug_info`.
- Corpus (`kernel shape block`): `elementwise 256 256`, `block_reduction 256 256`, `gemm_tile 16x16 256`, `warp_reduce 256 256`, `divergent 256 256`, `register_heavy 256 256`, `histogram_global 256 256`, `histogram_shared 256 256`, `image_2d 16x16 256`.
- `--stats-dir DIR` writes `<DIR>/<kernel>.json` cost reports (init kernels excluded); `--artifact-dir DIR` sets `LUISA_SHADER_MANIFEST=<DIR>` and records `symbol`/`artifact_path`/`stats_path` in `--json`; `--profile-scope` brackets one steady-state dispatch with `DebugCaptureExt` (CUDA `cuProfilerStart/Stop`; DX PIX/RenderDoc scope; VK RenderDoc in-app frame or marker/frame-boundary scope); `--frame-boundary` arms a VK `VK_EXT_frame_boundary` submission. `--profile-scope`/`--frame-boundary` also set `LUISA_PROFILE_MARKERS=1` when unset so shader/PSO names exist for capture; plain runs leave markers off.

### 3.3 `probe_env.py`

`python scripts/profiling/probe_env.py [--json PATH|-] [--no-versions]` (default `profiling_env.json`; `-` prints JSON stdout).
Records `schema`, `generated_utc`, `platform`, `gpus` (`nvidia-smi` name/driver/memory/compute_cap + Windows CIM fallback), `primary_gpu`, `tools` (`ncu`, `nsys`, `ngfx`, `pixtool`, `renderdoccmd`, `ptxas`, `nvdisasm`, `cuobjdump`, `nvcc`, `dxc`, `spirv-dis`, `spirv-val`, `glslc`, `vulkaninfoSDK`, `rga`, `RadeonGPUAnalyzer`, `RadeonDeveloperPanelCLI`, `RadeonDeveloperServiceCLI`, plus `renderdoc` DLL and `presentmon`), and `env_overrides`. Known install directories are preferred over `PATH` so a stale SDK entry does not shadow the current toolkit; missing tools are `found=false` and never fail the script.

### 3.4 `run_bench.py`

`python scripts/profiling/run_bench.py [common options] [--debug-info] [--profile-scope] [--frame-boundary] [--verify-only] [--compare BASELINE.json] [--regression-threshold F] [--echo]`.
Runs the harness into a new/reused run directory, persists `benchmark.json`, copies `shaders.jsonl`, writes `stats/<kernel>.json` and `artifacts/`, and writes `reports/bench_<kernel>.json` (or `--json PATH`). `--compare` performs variance-aware A/B comparison (median ratio, p10–p90 spread, new/missing kernels; regression threshold default `0.05` = 5%) and writes `reports/compare_<kernel>.md`. `--echo` tees harness output to stdout. Script defaults for common `--iterations/--warmup/--batch` are `1/0/1` (pass explicit values, e.g. `--iterations 15 --warmup 3`, for timing).

### 3.5 `capture_ncu.py` (Nsight Compute)

`python scripts/profiling/capture_ncu.py [common options] [--set basic|detailed|full|roofline] [--launch-count N] [--profile-scope] [--analyze] [--ncu-arg ARG]...`
Defaults: `--set detailed`, `--launch-count 1`. Capture command:
`ncu --target-processes all -k regex:<regex> -c <N> --set <set> -f -o <run>/captures/ncu_<slug> [--profile-from-start off] [--ncu-arg ...] <exe> <backend> --kernel <k> [--shape S] --iterations I --warmup W --batch B --name-prefix P --json <run>/benchmark.json --stats-dir <run>/stats --artifact-dir <run>/artifacts [--profile-scope]`.
The kernel regex comes from the manifest exact symbol when compatible with the requested kernel/shape, otherwise it is derived from `benchmark_kernel_profile --list` (`^luisa_kernel_luisa_prof_<kernel>_<shape>_[0-9a-f]+$` on CUDA, excluding `_init_`). `--profile-scope` runs the harness with `--profile-scope` and adds `--profile-from-start off`; `--launch-count` controls profile launches without scope. It imports `ncu --import <rep> --page raw --csv` and `--page source --csv` (`.ncu-rep` and `.ncu-repz` both handled), writes `reports/ncu_<k>_raw.csv`, `reports/ncu_<k>_source.csv`, normalized `reports/ncu_<k>.json` (SOL SM/memory %, occupancy %, registers/thread, shared/block, DRAM bytes, normalized stall shares, hotspots), and `benchmark.json`/manifest/stats. `--analyze` runs `analyze_bottleneck.py`. `--set basic` does not collect PC-sampling stalls; use `detailed`/`full` for the stall breakdown. Example extra: `--ncu-arg=--clock-control=base`.

### 3.6 `capture_nsys.py` (Nsight Systems)

`python scripts/profiling/capture_nsys.py [common options] [--trace VALUE] [--profile-scope] [--analyze]`.
Default `--trace cuda,vulkan`. Commands:
`nsys profile --trace=<trace> --output <run>/captures/nsys_<slug> --force-overwrite true [--capture-range=cudaProfilerApi --capture-range-end=stop] <exe> ... [--profile-scope]`
then `nsys export --type sqlite --output <run>/reports/nsys_<slug>.sqlite --force-overwrite true <captures/nsys_<slug>.nsys-rep>`.
The CUDA capture-range flags are added only when `--profile-scope` and backend is `cuda`. Writes `reports/nsys_<k>.json` aggregating `CUPTI_ACTIVITY_KIND_KERNEL` counts/total/mean/min/max, launch gaps, and `CUPTI_ACTIVITY_KIND_RUNTIME` API overhead; `--analyze` runs bottleneck analysis. Deep `.nsys-rep` SQL is intentionally deferred to NVIDIA's shipped skill at `...\Nsight Systems 2026.5.2\skills\nsight-systems\SKILL.md`.

### 3.7 `capture_ngfx.py` (Nsight Graphics)

`python scripts/profiling/capture_ngfx.py [common options] [--activity gpu-trace|graphics-capture] [--frame-boundary] [--profile-scope] [--max-duration-ms N] [--auto-export] [--output-dir DIR]`.
Default `--activity gpu-trace`, `--max-duration-ms 3000`, output `<run>/captures/ngfx_<slug>/` (must exist). Builds:
`ngfx --activity "GPU Trace Profiler" --exe <exe> --args "<quoted benchmark args>" --output-dir <dir> --start-after-submits 0 --max-duration-ms N [--auto-export] [--env "LUISA_VK_FRAME_BOUNDARY=1; LUISA_PROFILE_MARKERS=1;"]`
or with `--activity graphics-capture`: `ngfx --activity "Graphics Capture" ... --frame-count 1` (no duration/export flags). `--frame-boundary` (VK) adds `LUISA_VK_FRAME_BOUNDARY=1`; `--profile-scope` adds `LUISA_PROFILE_MARKERS=1`; both are passed via `--env`. Writes `reports/ngfx_<k>.json` with command, stdout status, discovered capture files (`*.ngfx-gputrace`, `*.ngfx`, `*.ngfx-capture`, `*.ngfxcapture`), and export status: GPU Trace metrics export is `manual` unless `--auto-export` is passed or exported files (`*.csv`, `*.json`, `*.ngfx-gputrace-export`, `*.ngfx-export`) appear (`exported`). Host facts: GPU Trace (nomad) layer does not expose `VK_EXT_frame_boundary`; `graphics-capture` injects the layer that does, but pure compute CLI attachment may time out (use GPU Trace + RenderDoc as verified path). In-process NGFX SDK (`--start-with-ngfx-sdk`) is not wired; Nsight Graphics is driven as an external CLI capture.

### 3.8 `capture_pixtool.py` (PIX)

`python scripts/profiling/capture_pixtool.py [common options] [--scope|--profile-scope] [--frames N] [--strict-export]`.
Default programmatic capture (`--scope`/`--profile-scope`, `--frames 0`). It launches:
`pixtool launch "<exe>" --command-line="<quoted benchmark args>" --working-directory=<repo> programmatic-capture --until-exit save-all-captures "<run>/captures/pix"`
or with `--frames N`: `... --captureFromStart take-capture --frames=N save-capture "<run>/captures/pix/pix_<slug>.wpix"`.
The child environment defaults `LUISA_PROFILE_MARKERS=1` (unless already set) so the DX backend preloads `WinPixGpuCapturer.dll` before device creation (`DXGIGetDebugInterface1(0, ...)` hook on PIX 2507); Developer Mode must be enabled. Capture yields `.wpix`; export is attempted with `pixtool open-capture <wpix> save-event-list <csv> --counters=*`. On a PIX-enabled host the CSV is parsed into `reports/pix_<k>.json` (`columns`, `event_count`, `events`, `dispatches`, `psos`). If playback fails (observed on this host: `D3D12EnableExperimentalFeatures failed during analysis` / `E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED`), `.wpix` is kept and the report records `export_status=failed`, `export_error`, `export_fallback`; exit is `0` unless `--strict-export` (then exit `3`). Documented fallback: `capture_renderdoc.py --backend dx --scope`.

### 3.9 `capture_renderdoc.py` (RenderDoc compute-only)

`python scripts/profiling/capture_renderdoc.py [common options] [--scope|--no-scope] [--renderdoc-cmd PATH] [--capture-template PATH]`.
Default `--scope`; it runs:
`renderdoccmd capture -c <template-or-run/captures/rdc_<slug>> -w <exe> <backend> --kernel <k> ... --profile-scope`
then calls `python scripts/rdc_report.py <rdc> --json --renderdoc-cmd <cmd>` and `python scripts/rdc_analyze.py <rdc> -o <run>/reports/rdc_analyze_<slug> --renderdoc-cmd <cmd> --force`.
Outputs: `captures/rdc_<k>.rdc`, `reports/rdc_<k>_report.json`, `reports/rdc_analyze_<k>/` analysis dir, and `reports/renderdoc_<k>.json` containing capture path/size, `profile_scope`, `kernel_labels` (from `kernel_labels`/`debug_labels`/`labels`/`named_resources`), `debug_labels`, `vulkan_object_names`, `named_resources`, full `rdc_report`, and analyze status. Requires `renderdoccmd` (`--renderdoc-cmd`, `RENDERDOC_DIR`, `PATH`, or `C:\Program Files\RenderDoc`); Vulkan layer capture registration: `renderdoccmd vulkanlayer --register --system` (admin). Compute-only capture depends on the in-app `DebugCaptureExt` scope (`--profile-scope`).

### 3.10 `capture_rgp.py` (AMD RGP/RDP)

`python scripts/profiling/capture_rgp.py [common options] [--scope|--no-scope] [--rgp-auto-capture VALUE] [--arch ARCH] [--gpu NAME]`.
Default `--scope`, `--rgp-auto-capture dispatch:1:1`. On an AMD GPU host it starts the benchmark harness and attaches:
`RadeonDeveloperPanelCLI --mode profiling --rgp-auto-capture <value> --output <run>/captures/rgp_<slug>.rgp --process <exe-name>`
Writes `reports/rgp_<k>.json` (`capture_status: captured`, `.rgp` path/bytes, command; `.rgp` export is UI-driven). With no AMD GPU it runs a benchmark + `dump_isa.py` fallback and writes `capture_status: unsupported_gpu`, `status: fallback`; if capture fails it records `capture_status: failed` + fallback and exits `3`. Flags are unverified on NVIDIA hardware (AMD gate / Phase 7); tool discovery also probes `RadeonDeveloperServiceCLI`.

### 3.11 `dump_isa.py` (offline ISA/disassembly)

`python scripts/profiling/dump_isa.py --manifest shaders.jsonl --kernel SELECTOR [--gpu NAME] [--arch ARCH] [--tool auto|nvdisasm|ptxas|spirv-dis|dxc|rga] [--run-dir DIR] [--json PATH] [--timeout SEC]`.
Selects a manifest record by kernel/shader/symbol, then per backend:
- **CUDA**: `.ptx` -> `ptxas -arch=<sm> -o <cubin>` -> `nvdisasm -g -c <cubin>` (plus `cuobjdump -sass` when available). Architecture resolution: `--arch` -> `--gpu` name map -> `nvidia-smi --query-gpu=compute_cap`; unresolved is exit `3`.
- **Vulkan**: `.spv` -> `spirv-dis`; SPIR-V opcode histogram and branch count (`OpBranch`, `OpBranchConditional`, `OpSwitch`).
- **DX12**: manifest `disassembly_path` (`.dump.ll`) when present, else `dxc -dumpbin <dxil>`; DXIL/LLVM opcode histogram and branches.
- **AMD**: only when `--tool rga` is passed (plus `--arch gfxXXXX` or AMD `--gpu`): runs RGA 2.15 commands (`-s vk-spv-offline`/`vk-offline` for `.spv`, `-s dx12` for `.dxil`, `-c <target> --isa <stem>`; legacy `--offline --api auto --profile ... --source ... --output <stem>-legacy` only as last resort), parsed by `parse_amd_isa_text` (not the NVIDIA SASS parser).
Writes raw disassembly under `<run>/artifacts/` (or alongside the manifest) and `reports/isa_<k>.json` (`--json` override) with `opcode_histogram`, `branches`, register/spill info, `raw_text_path`, tool, and artifact path; exit `2` missing tool, `3` input/compile/disassembly failure. Auto-invoked by `analyze_bottleneck.py` when a manifest exists but no ISA report does.

### 3.12 `analyze_bottleneck.py` (fusion)

`python scripts/profiling/analyze_bottleneck.py --run-dir DIR [--kernel SELECTOR] [--json PATH] [--markdown PATH]`.
Reads `reports/ncu_<k>.json`, `reports/isa_<k>.json`, `reports/nsys_<k>.json`, cost stats `stats/<k>.json` (fallback `artifacts/<k>.json`), and `benchmark.json`; auto-generates ISA via `dump_isa` when a manifest exists. Writes `reports/bottleneck.json` (schema 1) and `reports/bottleneck.md` (`--json` / `--markdown` overrides): verdict, ranked hypotheses with confidence/evidence/next experiment, key metrics, stall breakdown, top ISA opcodes, cost-model stats, and `missing_evidence`. Works offline: without ncu it uses ISA/cost proxies and records `ncu report absent (offline-only analysis)`; missing cost stats adds `cost-model stats absent`. Exit `3` on unreadable run dir/inputs.

### 3.13 RenderDoc report/analyze scripts

`python scripts/rdc_report.py <rdc> [--workdir DIR] [--keep-exports] [--renderdoc-cmd PATH] [--json]` — one capture to compact text/JSON frame report.
`python scripts/rdc_analyze.py <rdc...> [-o DIR] [--search PATTERN] [--force] [--renderdoc-cmd PATH]` — batch deserialize into `analyzed/<stem>/` or substring search across captures.
Both require `renderdoccmd`; full artifact fields, manual UI workflow, and gotchas are in §10.

### 3.14 Runtime capture API (`DebugCaptureExt`)

Get the extension with `auto *ext = device.extension<DebugCaptureExt>();` (null-check; all CUDA/DX/VK compute devices register it, Metal also implements it).

```cpp
#include <luisa/backends/ext/debug_capture_ext.hpp>
using namespace luisa::compute;
DebugCaptureOption option{};
option.tool = DebugCaptureOption::Tool::AUTO; // AUTO, PIX, RENDERDOC, NSIGHT_GFX, RGP, NVTX, CUPTI
option.output = DebugCaptureOption::Output::DEVELOPER_TOOLS; // or GPU_TRACE_DOCUMENT
option.file_name = "captures/my_capture"; // optional capture file/template name
auto *ext = device.extension<DebugCaptureExt>();
if (ext != nullptr) {
    auto scope = ext->create_scope("my_pass", stream, option); // device overload: create_scope("my_pass", option)
    ext->start_capture(scope);   // CUDA cuProfilerStart/Stop; DX PIX/RenderDoc; VK RenderDoc/marker+boundary
    scope.mark_begin();          // per-region NVTX/debug-utils/capture label marker
    enqueue_work();
    scope.mark_end();
    // Or RAII-style: scope.with([&] { enqueue_work(); });
    stream.synchronize();
    ext->stop_capture();
}
```

- `create_scope` returns a move-only RAII `DebugCaptureScope` (destroying it releases the backend scope). `start_capture`/`stop_capture` bracket a capture session; `mark_begin`/`mark_end`/`with` emit NVTX/debug-utils/capture-range markers and set the active capture label used by dispatch labels.
- Backend behavior (`DebugCaptureOption::Tool`): CUDA uses `cuProfilerStart`/`cuProfilerStop` plus NVTX marks; DX `AUTO` prefers an already-injected RenderDoc runtime, otherwise PIX `IDXGraphicsAnalysis` (explicit `Tool::PIX`/`Tool::RENDERDOC` forces one; marker-only modes degrade to labels if no capture backend); VK uses RenderDoc in-app `StartFrameCapture`/`EndFrameCapture` for `AUTO`/`RENDERDOC`, and marker-only debug-utils labels + `VK_EXT_frame_boundary` for `NVTX`/`CUPTI`/`RGP`/`PIX` (external Nsight Graphics capture uses this marker-only mode). In-process Nsight Graphics SDK capture is not wired.
- An active scope holds `ProfileMarkerForce`, so `LUISA_PROFILE_MARKERS` is effectively on for its lifetime even when the process env var is unset; the regular non-scoped path stays marker-free/zero-overhead. On DX PIX, `PIX_GPU_CAPTURER_DLL` or `LUISA_PROFILE_MARKERS=1` must be set before device creation so the capturer DLL is preloaded (the capture scripts and `benchmark_kernel_profile --profile-scope` do this automatically). `--frame-boundary` on VK uses `Tool::NVTX` as marker-only boundary mode.

## 4. Runtime knobs (opt-in; no manifest/labels when unchanged)

| Env var | Default | Effect |
|---|---|---|
| `LUISA_SHADER_MANIFEST=<dir>` | unset | Emit `<dir>/shaders.jsonl` + per-shader artifacts (`.ptx`/`.spv`/`.dxil` + `.dump.ll` for DX) |
| `LUISA_DUMP_SOURCE=<dir>` | unset | Implies manifest dir; also dumps generated source |
| `LUISA_PROFILE_MARKERS=0/1` | unset (off; zero-overhead regular path) | Gate PIX events, VK debug-utils labels/names, NVTX dispatch ranges. `1` enables for the process; an active capture scope forces them on. `benchmark_kernel_profile` sets `1` when `--profile-scope` or `--frame-boundary` is passed. |
| `LUISA_VK_FRAME_BOUNDARY=1` | off | Request `VK_EXT_frame_boundary` + allow boundary-only submissions (only usable when a layer such as Nsight Graphics capture exposes the extension) |
| `ShaderOption::name` | auto | Used for kernel label/symbol and manifest `shader_name`; pass `--name-prefix` to `benchmark_kernel_profile` |
| `ShaderOption::stats_file_path` | unset | Cost-model report JSON (`static/dynamic cycles`, `peak_live_regs_32b`, `hw_isa` with `spill_load_bytes`/`spill_store_bytes`, `theoretical_occupancy`) |
| `LUISA_CUDA_EVENT_TRACE=<csv>` | unset | CUDA diagnostic per-launch CSV (`host_ns,gpu_ms,shader_name`) recorded with CUDA events and flushed on stream synchronize/destruction; keep unset for the zero-overhead launch fast path |
| `LUISA_CORO_SHADER_MAP=1` | off | Names generated coroutine scheduler shaders for profiler/debug labels |
| `LUISA_DUMP_DXIL=1`, `LUISA_DUMP_PTX=1` | off | Backend-specific extra raw DXIL/PTX dumps (compilation debugging); `LUISA_DUMP_SOURCE` remains the main manifest/source switch |

Naming contract: CUDA compute entries are
`luisa_kernel_<sanitized ShaderOption::name>_<16-hex kernel hash>` (legacy
`kernel_main` only for old cached/loaded shaders); init kernels append `_init`
before the hash. Vulkan uses debug-utils object names and dispatch labels
(`<capture label>:<shader name>`), DX names the PSO and emits PIX events with
the shader label. `ast_kernel_name` is empty for unnamed DSL lambdas; match on
`shader_name` / `symbol` in `shaders.jsonl`.

## 5. Headless compute capture recipes

- **CUDA scoped ncu**: `benchmark_kernel_profile cuda ... --profile-scope` calls
  `cuProfilerStart`/`cuProfilerStop` via `DebugCaptureExt`; run `ncu
  --profile-from-start off --set detailed` to profile only the scoped dispatch.
  `capture_ncu.py --profile-scope` does this end-to-end.
- **CUDA NVTX ranges**: dispatch ranges are pushed around `cuLaunchKernel`
  (`CUDAShader::launch`), so `nsys --trace=cuda,nvtx --capture-range=nvtx`
  or `nsys --capture-range=cudaProfilerApi` works with `--profile-scope`.
- **Vulkan + Nsight Graphics**: `capture_ngfx.py --backend vk --frame-boundary`
  runs `ngfx --activity "GPU Trace Profiler" --start-after-submits 0
  --max-duration-ms N --exe ... --args ... --output-dir <existing dir>` and
  env `LUISA_VK_FRAME_BOUNDARY=1`. GPU Trace produces `.ngfx-gputrace`; CLI
  metrics export is a manual UI step unless `--auto-export` is passed.
  `--activity graphics-capture` injects the capture layer that actually exposes
  `VK_EXT_frame_boundary` (the GPU Trace `nomad` layer does not); the benchmark
  arms the boundary for the profiled submission (and falls back to a
  boundary-only submission if no submission consumed it).
- **Nsight Graphics SDK**: `DebugCaptureExt` on Vulkan does not load the NGFX
  SDK (`--start-with-ngfx-sdk`); run `ngfx` as an external CLI capture or use
  RenderDoc in-app capture.
- **Vulkan/DX + RenderDoc**: `renderdoccmd vulkanlayer --register --system` once;
  `capture_renderdoc.py --backend vk|dx --scope` launches
  `renderdoccmd capture -c <template> -w <exe> ... --profile-scope`, then runs
  `scripts/rdc_report.py --json` and `scripts/rdc_analyze.py`. Compute-only
  capture relies on the in-app `DebugCaptureExt` scope; headless capture is
  impossible without it. VK debug labels/object names and DX `SetName` PSO names
  appear in `rdc_report.json` as `debug_labels` / `vulkan_object_names` /
  `named_resources` / `kernel_labels`.
- **DX12 + PIX**: `capture_pixtool.py --backend dx --scope` runs
  `pixtool launch <exe> --command-line="..." --working-directory=... programmatic-capture --until-exit save-all-captures <dir>`,
  which captures via `IDXGraphicsAnalysis` (`WinPixGpuCapturer.dll` loaded before
  D3D12 device creation; hook is `DXGIGetDebugInterface1(0, ...)` on PIX 2507).
  The `.wpix` capture is saved even if pixtool playback/export fails on the host
  (E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED is observed on this Windows 11 /
  driver build — use RenderDoc DX12 capture as the documented fallback and open
  the `.wpix` in PIX UI). On a PIX-enabled host, `save-event-list --counters=*`
  gives per-dispatch durations/PSO names; the script parses the CSV.
- **AMD RGP/RDP**: `capture_rgp.py --backend dx|vk --scope` uses
  `RadeonDeveloperPanelCLI --mode profiling --rgp-auto-capture dispatch:1:1
  --output ... --process ...`; RGP report export is UI-driven. Without an AMD
  GPU the script runs a benchmark + `dump_isa.py` fallback and marks the capture
  `unsupported_gpu`. Flags are unverified on AMD hardware (Phase 7 gate).

## 6. Reading assembly and hardware counters

- **NVIDIA**: `ncu --import <report>.ncu-repz --page raw --csv` yields one
  table with a header row, a units row, and one value row per profiled launch (note `.ncu-repz` on 2026.4); the
  normalized report keeps `sol_sm_pct` (`sm__throughput.avg...`),
  `sol_memory_pct` (`gpu__compute_memory_throughput.avg...`), `occupancy_pct`
  (`sm__warps_active.avg.pct_of_peak_sustained_active`),
  `registers_per_thread`, `shared_mem_per_block_bytes`, `dram_bytes`, and
  `stalls` (sampled `smsp__pcsamp_warps_issue_stalled_*` normalized to %).
  `--page source --csv` provides SASS + per-PC stall sampling (hotspots).
  Offline SASS: `ptxas -arch=sm_89 file.ptx -o file.cubin` then
  `nvdisasm -g -c file.cubin` (or `cuobjdump -sass`). Register occupancy: on
  Ada/Ampere/Hopper, per-SM budget 65,536 32-bit registers (4 SMSPs × 16,384);
  check `--arch`/`--gpu` against the actual device.
- **Vulkan**: SPIR-V disassembly via `spirv-dis file.spv`; opcode histogram and
  `OpBranch*` counts feed the offline analyzer. For NVIDIA SASS use Nsight
  Graphics/Nsight Compute capture; debug labels show the kernel name.
- **DX12**: use `.dump.ll` from the manifest (DXIL annotated disassembly) or
  `dxc -dumpbin file.dxil`. PIX exposes DXIL + GPU timing; NVIDIA SASS via
  Nsight Graphics/RenderDoc DX12 replay.
- **AMD** (unverified on this host): RGP ISA view shows wave64/wave32, VGPR/SGPR
  and LDS budgets; RGA offline (`--tool rga`, flags host-SDK dependent) produces
  ISA text. Treat all AMD numbers as provisional until the AMD gate is run.
- Repo-measured priors live in `.agents/skills/lc_optimize/SKILL.md` §5.7; the
  cost model (`ShaderOption::stats_file_path`) reports `static_alu_cycles`,
  `dynamic_alu_cycles`, `peak_live_regs_32b`, `hw_isa.spill_load_bytes` /
  `hw_isa.spill_store_bytes` (Python `extract_cost_metrics` synthesizes their sum as `spill_bytes`),
  `theoretical_occupancy` and fuses into `analyze_bottleneck.py`.

## 7. Cost model analyzer usage

The shader cost model is a read-only/offline analyzer (no GPU capture required for XIR/PTX/SPIR-V/DXIL stages). Keep it observational: never feed cost metrics into optimization decisions, pass schedules, loop-unroll cutoffs, or lowering heuristics; leave `ShaderOption::stats_file_path` empty and `PassPipeline::Observer` null by default so normal builds stay zero-overhead and emitted binaries stay byte-for-byte identical. Keep the acyclic layer boundary (`include/luisa/xir/passes/cost_model.h` / `src/xir/passes/cost_model.cpp` independent of `lc-shader-cost`). Full XIR pass details: `.agents/skills/xir_passes/SKILL.md` §"Measure pass impact with the read-only cost model".

### 7.1 End-to-end stats from runtime/benchmarks

- **Runtime C++ API**: pass `ShaderOption{.name = "my_kernel", .stats_file_path = "out/my_kernel_stats.json"}` to `device.compile(kernel, option)`. `stats_file_path` is excluded from `luisa::hash<ShaderOption>` and forces `dx`/`vk`/`cuda` to bypass shader-cache reads so warm caches still emit fresh reports without changing emitted binaries. When using `compile_only = true` on `dx`/`vk`, set a non-empty `option.name`.
- **Benchmark harness**: `benchmark_kernel_profile <backend> ... --stats-dir <run>/stats --artifact-dir <run>/artifacts` sets `stats_file_path = <stats-dir>/<kernel>.json` for each non-init shader (init kernels excluded). `run_bench.py` and every capture wrapper wire `<run>/stats`, `<run>/artifacts`, and `benchmark.json` automatically. The harness embeds `stats_path`, `symbol`, `artifact_path` in `benchmark.json`.
- **Report schema** (`KernelStatsReport`, `schema_version` 2): `kernel_name`, `kernel_hash`, `kernel_hash_hex`, `route`, `block_size`, `backend`, `target_desc`, `enable_fast_math`, `enable_debug_info`, `profile`, `stages[]` (`stage`, `total_instructions`, `total_basic_blocks`, `binary_bytes`, `alu` static/dynamic/uniform/divergent/critical-path cycles + op breakdown, `mem_ctrl`, `pressure`, `defects`, `hot_loops`, `bound_regime`), `pass_trace[]` (`pass_name`, `elapsed_ms`, delta static/dynamic ALU cycles, delta peak live regs, delta local alloca ops), and `hw_isa` (`available`, `source`, physical VGPR/SGPR, stack/spill bytes, occupancy, ISA instruction counts). `hw_isa.available=false` or zero fields mean "not measured" — never report them as measured zeros.

### 7.2 Direct XIR analyzer (`analyze_xir_module_cost`)

```cpp
#include <luisa/xir/passes/cost_model.h>
#include <luisa/xir/passes/pass_pipeline.h>
// Works on structured and plain CFG.
auto metrics = xir::analyze_xir_module_cost(
    module, xir::XirCostOptions{.enable_fast_math = true});
```

- `XirCostOptions` defaults: `enable_fast_math=true`, `unknown_loop_trip_count=8.0`, `max_loop_trip_count=1024.0`, `uniform_branch_arm_factor=0.5`, `divergent_branch_arm_factor=0.75`.
- `XirModuleCostMetrics`: per-`XirOpClass` lane-normalized `op_static`/`op_dynamic`/`op_uniform`/`op_divergent`; instruction/basic-block counts; global/shared/local/texture/atomic/ray-query/barrier/wave/branch/call counts; static/dynamic memory bytes and op counts; `peak_live_regs_32b`, `peak_loop_live_regs_32b`, `max_loop_carried_phis_32b`, `local_alloca_bytes`, `dynamic_local_array_accesses`; defect signals (`uncontracted_fma_candidates`, `redundant_cast_roundtrips`, `unfolded_bitfield_decodes`, `constant_foldable_ops`, `dead_pure_instructions`, `same_block_cse_duplicates`, `fp_div_by_constant`, `int_div_mod_by_constant`, `loop_invariant_pure_ops`, `unpromoted_scalar_allocas`, `unintended_libdevice_calls`); `critical_path_static_ops`; `hot_loops`.
- **Per-pass observation**: when linking `lc-shader-cost`, attach the observer and run the pipeline:
  ```cpp
  luisa::vector<lc::cost::PassDeltaEntry> pass_trace;
  auto observer = lc::cost::make_xir_pass_observer(
      pass_trace, lc::cost::TargetArchProfile::GenericGPU, true);
  auto stats = pipeline.run(module, &observer);
  ```
  `PassPipeline::Observer` fires around each leaf pass (including fixed-point iterations), skips re-analysis when `changed == false`, and records `PassDeltaEntry` deltas (`delta_static_alu_cycles`, `delta_dynamic_alu_cycles`, `delta_peak_live_regs_32b`, `delta_local_alloca_ops`). Serialize standalone/stage reports with `lc::cost::make_xir_stage_report` and `lc::cost::write_kernel_stats_report_to_file`.
- **Profiles** (`lc::cost::TargetArchProfile`): `GenericGPU`, `NvidiaAda`, `NvidiaBlackwell`, `AmdRdna3`, `IntelXe`; choose the target matching the measured GPU, otherwise use `GenericGPU` and mark numbers as estimates.

### 7.3 Bottleneck analyzer integration

`analyze_bottleneck.py` loads `stats/<kernel>.json` (fallback `artifacts/<kernel>.json`; exact `<kernel>.json` preferred, else first JSON whose stem matches the kernel) and extracts the last stage + `hw_isa` via `lc_prof_common.extract_cost_metrics`:
- Tier-1: `static_alu_cycles`, `dynamic_alu_cycles`, `peak_live_regs_32b`, `peak_loop_live_regs_32b`, `local_alloca_bytes`, `constant_foldable_ops`, `dead_pure_instructions`, `unintended_libdevice_calls`.
- Tier-1.5: `physical_vgprs`, `physical_sgprs`, `isa_total_insts`, `isa_fp32_fma_insts`, `isa_fp16_insts`, `isa_sfu_insts`, `spill_bytes` (`spill_load_bytes + spill_store_bytes`), `theoretical_occupancy`.
It appears as `metrics.cost` in `reports/bottleneck.json` and as the "Cost-model stats" section in `reports/bottleneck.md`; absent stats add `cost-model stats absent` to `missing_evidence`. Cost spill bytes and theoretical occupancy feed the register-spill/occupancy hypotheses, and the analyzer works offline with ISA/benchmark evidence when ncu is absent.

### 7.4 Cross-backend harness, calibration, and tests

- **Standalone multi-tier benchmark + calibration**: `benchmark_spirv_opt_passes <vk|dx|cuda> [--case ALL|BM-1|BM-2a|...|BM-7b] [--samples N] [--batch N] [--warmup N] --stats-dir <dir> --json <bench.json>` (defaults samples 30, batch 20, warmup 10; `--skip-static`, `--verify-only` also available). It writes `<stats-dir>/<backend>_<case>.json` from `stats_file_path` and embeds `static_alu_cycles`, `dynamic_alu_cycles`, `peak_live_regs_32b`, `physical_vgprs`, `spill_bytes`, `cost_stats_loaded`, and `median_ms` in the benchmark JSON. Then run:
  `python scripts/calibrate_cost_model.py --stats-dir <dir> [--bench-json <bench.json> ...] [--json-out out.json]`.
  `calibrate_cost_model.py` accepts `--stats-dir` and/or repeatable `--bench-json` (at least one required); `--stats-dir` also auto-discovers benchmark JSON files containing `backend` + `cases`. It prints per-row metrics, Pearson/Spearman rank correlations of Tier-1 `dynamic_alu_cycles`/`peak_live_regs_32b` and Tier-1.5 `physical_vgprs`/SASS counts/spill bytes vs timed `median_ms`, a through-origin cycles-to-ms scale, and suggested profile weight adjustments (fewer than 3 timed rows warns; rows without timing are kept for inspection but excluded). Pure stdlib/offline.
- **Cross-backend codegen/defect harness**: `codegen_cost_harness --backends dx,vk,cuda --out-dir <dir> [--json summary.json] [--case ALL|<name>] [--offline-only] [--ref-dxil FILE] [--ref-spirv FILE] [--ref-ptx FILE]`. Corpuses: `fma_vec4`, `sfu_fast`, `sfu_strict`, `loop_known`, `loop_unknown`, `uniform_branch`, `divergent_branch`, `warp_packed_decode`, `local_array_pressure`, `meta_base`, `meta_pert`. Runs five oracles (tri-backend XIR parity, reference compiler parity, metamorphic equivalence, stage waterfall/pass ablation, offline pressure/spill) and writes `<out-dir>/<backend>_<case>.json` reports plus the JSON summary; `--offline-only` skips device creation and analyzes existing reports.
- **Tests**: `build/bin/test_codegen_cost_model.exe` (host-only: serializer/schema, lane normalization, XIR analyzer + pass observer, PTX/SPIR-V/DXIL analyzers, binary/hash invariance); `build/bin/test_shader_cost_model.exe <backend>` (runtime `stats_file_path` contract across `dx`/`vk`/`cuda`); xmake equivalents: `xmake run test_codegen_cost_model`, `xmake run test_shader_cost_model vk|dx|cuda`, `xmake run codegen_cost_harness --backends dx,vk,cuda --out-dir <dir> --json <summary.json>`, `xmake run benchmark_spirv_opt_passes vk --case BM-1 --stats-dir <dir> --json <file>`.
- **Gotchas**: `stats_file_path` is written on successful compile; multiple shaders sharing one path overwrite it (the kernel harness uses one `<kernel>.json` per kernel and excludes init kernels; use a unique run directory per shape/kernel variant). Reports are model/static estimates (with modeled dynamic loop/branch weighting), not measured hardware counters — pair with ncu/ISA via `analyze_bottleneck.py` and treat `calibrate_cost_model.py` as correlation/suggestion, not a replacement calibrated model.

## 8. Bottleneck triage → next experiment

| Hypothesis | Confirming evidence | Next experiment |
|---|---|---|
| memory-bound | `sol_memory_pct` ≥ 55 and > SOL SM; long-scoreboard high; high DRAM bytes | reduce traffic / coalescing; sweep blocks with `test_block_size_bench`; `lc_optimize` §5.1 |
| compute-bound | `sol_sm_pct` ≥ 55 and > SOL memory; `math_pipe_throttle` | inspect dominant SASS/SPIR-V opcodes; `--debug-info`; `lc_optimize` §5 compute |
| latency-occupancy-bound | occupancy < 40%, latency stalls, high regs/shared | lower registers/shared or sweep blocks with `test_block_size_bench` (`--block` on `benchmark_kernel_profile` only filters corpus variants, all 256 today); occupancy formula |
| divergence | `branch_resolving`/`no_instructions` stalls, high ISA branch ratio | compare divergent archetype; sweep blocks with `test_block_size_bench` |
| barrier/sync | `barrier`/`membar` stalls ≥ 10% | reduce barriers, tune occupancy; `lc_optimize` §5.3 |
| register spills | ISA `STL`/`LDL` or `spill_bytes` > 0 | shrink live ranges/unroll; sweep blocks with `test_block_size_bench` |
| launch overhead | nsys launch gap median comparable to kernel mean | increase `--batch` (not `--iterations`) or batch dispatches |

`analyze_bottleneck.py` always emits at least one ranked hypothesis with
evidence; when ncu is absent it lists `ncu report absent (offline-only
analysis)` in `missing_evidence` and uses ISA/cost-model proxies.

## 9. Troubleshooting

- **Tool missing** → `capture_*` exits `2`; run `probe_env.py` and check
  `NCU_PATH`, `NSYS_PATH`, `NGFX_PATH`, `PIXTOOL_PATH`, `RENDERDOC_DIR`,
  `RGP_DIR`, `RGA_PATH`, `CUDA_PATH`, `VULKAN_SDK`. `probe_env.py` always exits
  `0`; known install dirs are preferred over a stale tool on `PATH`.
- **`ncu` sees no kernel** → check `shaders.jsonl` (`symbol` must match the
  regex; init kernels have `_init` before the hash); select exact symbol
  `-k regex:^<symbol>$`; for AOT/cached modules confirm `entry_name` metadata.
- **`ncu --profile-from-start off` profiles nothing** → the app must call
  `cuProfilerStart`; use `benchmark_kernel_profile ... --profile-scope` (or
  `capture_ncu.py --profile-scope`). CUDA 13 resolves the symbol dynamically
  via `cuGetProcAddress("cuProfilerStart", ..., 12000, ...)`.
- **PIX programmatic capture says "not supported until PIX UI attached"** →
  launch through `pixtool launch ... programmatic-capture ...`; plain
  `--profile-scope` outside PIX is a no-op. Requires Developer Mode enabled.
- **PIX capture succeeds but `save-event-list` fails** → observed
  `E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED` on this host; keep the `.wpix`
  and validate DX12 via `capture_renderdoc.py --backend dx` instead.
- **VK frame boundary reports unsupported/off** → `VK_EXT_frame_boundary` is a
  layer-provided extension; the base NVIDIA driver does not expose it. Use the
  Nsight Graphics capture layer or RenderDoc in-app capture; the backend fails
  closed and never sends an unnegotiated structure.
- **Empty/black VK RenderDoc dispatch** → enable `ENABLE_VULKAN_RENDERDOC_CAPTURE`
  and register the layer (`renderdoccmd vulkanlayer --register --system`), or
  launch through `renderdoccmd capture`; verify `vkCmdBeginDebugUtilsLabelEXT`
  chunks via `rdc_analyze.py <rdc> --search luisa`.
- **`nvdisasm`/`ptxas` absent** → install CUDA toolkit or set `CUDA_PATH`;
  `dump_isa.py` returns exit `2`. PTX version warnings on driver 13.3 are
  pre-existing and patched by the backend.
- **Deep nsys SQL** → defer to NVIDIA's shipped skill at
  `C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\skills\nsight-systems\SKILL.md`;
  `capture_nsys.py` keeps only the minimal kernel/gap/API normalizer.

## 10. RenderDoc frame analysis (headless + manual)

RenderDoc = single-frame **API capture + GPU replay + inspection** (Vulkan 1.4, D3D11/D3D12, OpenGL 3.2+, GLES 2.0–3.2). It answers "which event produced this pixel/vertex, what did the shader actually read, is this state correct, what does this buffer contain, why is this pass expensive".

It is **not** an API validator (run validation layers at runtime for ground truth on invalid use) and replay is not a perfect reproduction: timing-sensitive bugs can vanish, extra memory is allocated, and Vulkan/D3D12 captures often do not replay across different vendors (D3D11/GL captures are portable).

### 10.1 Repo toolchain

| File | Role |
|---|---|
| `scripts/profiling/capture_renderdoc.py` | Headless compute-only capture: runs `renderdoccmd capture` on `benchmark_kernel_profile ... --profile-scope` (in-app `DebugCaptureExt` scope), then invokes `rdc_report.py --json` and `rdc_analyze.py` and writes `reports/renderdoc_<kernel>.json`. |
| `scripts/rdc_report.py` | One capture -> compact frame report (text or `--json`). Fast triage in CI/agent runs; for Vulkan/DX compute it reports `debug_labels`, `vulkan_object_names` and `kernel_labels`. |
| `scripts/rdc_analyze.py` | Many captures -> full deserialization into greppable artifacts, plus substring `--search`. |
| §10.4–§10.7 below | Manual (UI) methodology: capture hygiene, Event Browser bisection, Texture Viewer/overlays/pixel history, Pipeline State checklist, Mesh Viewer, shader debugging, defect patterns, performance signatures, root-cause table. |

The scripts need RenderDoc installed (`renderdoccmd.exe`), Python 3.8+ stdlib only, and honor `RENDERDOC_DIR` / `--renderdoc-cmd`.

### 10.2 Capture a frame
```bash
# Headless compute-only capture (recommended): benchmark harness + in-app scope
python scripts/profiling/capture_renderdoc.py --backend vk --kernel divergent --scope
python scripts/profiling/capture_renderdoc.py --backend dx --kernel divergent --scope

# Manual/windowed capture through renderdoccmd (example path for default xmake; CMake uses <build>/bin[/Release])
"C:/Program Files/RenderDoc/renderdoccmd.exe" capture -c captures/cap -w \
    bin/release/test_path_tracing.exe dx
```

- Register the Vulkan layer once per machine (admin): `renderdoccmd vulkanlayer --register --system`.
- Compute-only binaries have no `vkQueuePresentKHR`/swapchain frame. `capture_renderdoc.py`/`benchmark_kernel_profile --profile-scope` use `DebugCaptureExt` (RenderDoc in-app `StartFrameCapture`/`EndFrameCapture`) so headless captures work for both `vk` and `dx`; `--frame-boundary` is the alternative Vulkan headless delimiter when a capture layer exposes `VK_EXT_frame_boundary`.
- `--scope` (default in `capture_renderdoc.py`) passes `--profile-scope` to the harness; `--capture-template`/RENDERDOC_DIR control the output path. Menu-driven/UI capture of a windowed target still requires a present frame; `--offline`/`--compare` headsless examples produce no window.
- Prefer the **`dx` backend for D3D12 resource names**: `Resource::set_name(...)` forwards to `ID3D12Resource::SetName` and shader labels name the PSO (`ComputeShader::set_label`), so names appear in the UI and `named_resources`. The Vulkan backend now also names shader modules/pipelines and emits `VK_EXT_debug_utils` dispatch labels (`<capture label>:<shader name>`), exposed in `rdc_report.py --json` as `debug_labels` / `vulkan_object_names` / `kernel_labels`.
- Name your own resources before capturing (`resource.set_name("SceneColor")`); kernel names come free from `ShaderOption::name` (`luisa_prof_<kernel>_<shape>` or `luisa_kernel_...` on CUDA), and `LUISA_CORO_SHADER_MAP=1` names coro scheduler shaders. `LUISA_DUMP_SOURCE=<dir>` / `LUISA_SHADER_MANIFEST=<dir>` dumps generated artifacts + `shaders.jsonl` so disassembly can be mapped back to it (`LUISA_DUMP_SOURCE=1` alone does **not** create `shaders.jsonl`).
- Enable API validation in capture options when you suspect invalid use (D3D12 SDK layers ship in `build/bin`), then read RenderDoc's Debug Messages.

### 10.3 Headless triage with the scripts

```bash
# single capture, human summary (or --json for machine-readable)
python scripts/rdc_report.py build/renderdoc_captures/pt_frame1071.rdc [--json] [--workdir DIR]

# batch: full deserialize into ./analyzed/<stem>/
python scripts/rdc_analyze.py 1.rdc 2.rdc 3.rdc -o analyzed
# re-export even if artifacts exist:
python scripts/rdc_analyze.py 1.rdc -o analyzed --force

# substring search over every chunk name / resource name / field value
python scripts/rdc_analyze.py captures/frame.rdc --search "R32G32B10A2" # formats
python scripts/rdc_analyze.py captures/frame.rdc --search "SceneColor" # resource names
python scripts/rdc_analyze.py captures/*.rdc --search "vkCmdDispatch" # across captures
```

Use `rdc_report.py` for "what is in this frame / is it even the frame I think" and `rdc_analyze.py` for anything you must grep (formats, resource ids, descriptors, dispatch grids, shader names). Both parse the `zip.xml` chunk stream produced by `renderdoccmd convert`.

Report contents: API/driver, backbuffer size, capture size, chunk count, CPU-side API span, present flags, per-API-call histogram, compute dispatch grids (+duration), pipeline bytecode sizes, BLAS/TLAS build counts, named resources, debug labels / Vulkan object names / kernel labels, texture inventory with approximate VRAM, buffer alloc count/total, chrome.json event categories.

`analyzed/<stem>/` artifacts:

| File | Contents |
|---|---|
| `thumbnail.png` | embedded frame thumbnail (look at it first) |
| `capture.zip.xml` | complete XML chunk stream (~10× capture size: 41 MiB `.rdc` → 305 MiB) |
| `capture.chrome.json` | chrome://tracing API trace — use for timeline/GPU-gap reading |
| `chunks.jsonl` | one JSON per chunk: `name`, `id`, `timestamp`, `duration`, `fields`, `string` |
| `report.json` / `report.txt` | structured summary and its text rendering |

Query `chunks.jsonl` instead of re-parsing the 300 MB XML:

```python
import json
rows = [json.loads(l) for l in open("analyzed/pt_frame1071/chunks.jsonl")]
for r in rows:
    if "Dispatch" in r["name"]:
        f = r["fields"]
        print(r["id"], r["name"], (f.get("ThreadGroupCountX") or f.get("x"),
                f.get("ThreadGroupCountY") or f.get("y"),
                f.get("ThreadGroupCountZ") or f.get("z")),
                f"{(r['duration'] or 0) / 10:.1f}us")
```

Search hits print `[chunk id] name ts=… dur=…us` plus up to 8 matching/leading fields; cap the printed hits with `SEARCH_MAX` (default 200). Chunk `id`/`timestamp` are capture-stream ordering keys — map them to UI EIDs by name/position, they are not the same numbers.

### 10.4 Manual investigation workflow

Use this section map as the manual reference: capture setup (validation, debuggable shaders, naming, minimal repro) → windows as one system → Event Browser + bisection → Texture Viewer/overlays/pixel history → Pipeline State checklist → Mesh Viewer → pixel/vertex/compute debugging → buffer/texture inspection → defect patterns → performance → Python API automation → root-cause table.

Order that works (never start with shader debugging):

1. **Health check** — API, GPU, driver, does the bug reproduce in the capture? Debug Messages first.
2. **Frame structure** — group events into passes (shadow → gbuffer → lighting → transparent → post → UI); count draws; hunt unexpected repeats/fullscreen passes.
3. **Bisect to the first bad event** — open the final output, jump to mid-frame, walk earlier/later until the introducing EID is found; bookmark first-bad and last-good.
4. **Follow the resource chain** — is the bad value already in an *input* of that event? Trace the producer with Resource Inspector / usage (ascending EID order) until the first writer of bad data.
5. **Validate the pipeline contract** — targets & formats & mip/slice, vertex input (index buffer, strides, layout), shader + entry point + permutation, constants (transpose, stale frame CB, wrong index), textures/samplers (sRGB vs linear, wrong mip), rasterizer (cull/winding/scissor/viewport), depth-stencil, blend/write mask, synchronization. Note Pipeline State shows the state **after** the selected action — compare adjacent EIDs for before/after.
6. **Route by data type** — geometry → Mesh Viewer (VS Input right/wrong splits the bug before/after the vertex shader) · pixel/color → Texture Viewer + Pixel History (green=passed, red=failed test, gray=unknown write) · state/resource → Pipeline State + Resource Inspector · validity → Debug Messages · compute output → UAV/buffer raw inspection (custom HLSL/GLSL-lite formats) · performance → per-action timings + Performance Counter Viewer.
7. **Hypothesis → test** — compare against a good sibling draw, toggle postprocess, hot-replace a shader with a constant color, or use NaN/negative/INF + depth/stencil pass-fail + wireframe/quad-overdraw/triangle-size overlays.

Overlays worth turning on immediately for a LuisaCompute renderer: **NaN/negative/INF** (bloom/volumetrics/light-accum poisoning → black screen), **depth pass/fail** and **stencil pass/fail** (missing object), **wireframe** (did the triangles exist at all), **quad overdraw / triangle size** (performance).

### 10.5 Symptom → first place to look

| Symptom | Look at | Typical root cause |
|---|---|---|
| Object missing | Event Browser, Mesh Viewer, Pixel History | culled / zero count / bad index offset / wrong RT slice / scissor zero / depth always fails / winding-cull mismatch |
| Wrong position or scale | VS constants | matrix transpose or row/column-major, wrong per-object CB slot, stale frame constants, instance stride |
| Exploded / distorted mesh | Mesh Viewer VS input↔output | stride-format mismatch, bad skinning weights/bones, NaNs, meshlet payload packing |
| Wrong color/lighting | G-buffer + PS constants + Texture Viewer | wrong texture/mip, sRGB-linear mismatch, tangent basis, light index, GGX denominator |
| Black after postprocess | NaN/INF overlay on intermediates | divide by zero, unnormalized zero vector, log/pow of negative, unclamped HDR, temporal history |
| Flicker / intermittent | Resource usage + validation messages | missing barrier, uninitialized data, stale descriptor/dynamic index, previous-frame hazard |
| Indirect draw wrong | argument buffer inspection | count not reset, alignment/stride, ExecuteIndirect layout, state between compute and draw |
| Low FPS / expensive pass | per-action timings + counters | thousands of tiny draws, overdraw, tiny triangles, bandwidth, barrier storms, dispatch far larger than data |

Counter units differ (seconds, %, ratio, bytes, cycles, …) — never compare raw values across units; treat counters as hypotheses ranked by per-action GPU duration.

### 10.6 Script gotchas (verified)

- Exports dominate disk: `zip.xml` ≈ 10× the `.rdc`; delete `analyzed/` and `*.zip.xml` after the session. Export+parse of a 41 MiB, 165-chunk D3D12 capture took ~7 s.
- `rdc_report.py --keep-exports` is accepted but ignored — the exports always stay in `--workdir` (default: next to the `.rdc`).
- `rdc_report.py` texture/buffer inventory is **D3D12-specific** (`CreatePlacedResource`/`CreateCommittedResource` + `DXGI_FORMAT_*`); Vulkan/GL captures still report histogram, dispatches, pipelines, present, but an empty texture/buffer table.
- The reported `cpu_api_span_ms` spans the whole capture including initialization (a path-tracing capture reported 35 s) — it is not frame time. Read `capture.chrome.json` or per-chunk durations instead.
- `rdc_analyze.py -o` is relative to the **current** directory, but `--search` only reuses a cache at `<dir-of-.rdc>/analyzed/<stem>/capture.zip.xml`; otherwise it re-exports into `<dir-of-.rdc>/.analyze_tmp`. Deserialize with `-o <rdc dir>/analyzed` to make searches instant.
- Field extraction flattens nested structs and **first occurrence wins**, so a value printed for e.g. `Format` may come from an outer field, not the one you expected — confirm against `capture.zip.xml` or the UI before drawing a conclusion.
- Both scripts raise `SystemExit` on the first failing `renderdoccmd` call; if `renderdoccmd` is missing set `RENDERDOC_DIR` (e.g. `D:/RenderDoc`) instead of editing paths.

### 10.7 When stuck, answer in order

exact symptom → first RT showing it → first EID introducing it → is bad data already in an input → right shader bound → constants correct at that EID → expected resources bound → formats/strides/offsets/mips/slices/sRGB → viewport/scissor/cull/depth/stencil/blend/RT → pixel history pass-fail → VS input vs output → validation messages → does it vanish with postprocess disabled → draw/resource/state/synchronization/performance defect?

## 11. Related skills/docs

- `.agents/skills/lc_optimize/SKILL.md` §5 — optimization priors and block-size
  sweeps; §5.5 profiling workflow; §5.7 measured numbers.
- `docs/source/performance/profiling.md` — support matrix, env knobs, run-dir
  schema, verified tool flags and known gaps.
- `.agents/skills/xir_passes/SKILL.md` §"Measure pass impact with the read-only cost
  model" — `analyze_xir_module_cost`, `PassPipeline::Observer`, report serialization.
- `scripts/calibrate_cost_model.py`, `src/backends/common/shader_cost/`,
  `src/tests/benchmark/codegen_cost_harness.cpp`,
  `src/tests/benchmark/benchmark_spirv_opt_passes.cpp` — cost-model calibration,
  serialization, cross-backend harness, and tests.
- `src/tests/benchmark/benchmark_kernel_profile.cpp` — workload harness;
  `src/tests/unit/runtime/test_block_size_bench.cpp` — 8 archetype sweep.
