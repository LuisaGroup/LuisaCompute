# Headless GPU Profiling

LuisaCompute exposes opt-in runtime hooks and a stdlib-only Python toolchain for
profiling, benchmarking and offline ISA analysis of compute kernels on CUDA,
Vulkan and DX12. Nothing is enabled unless requested: without the environment
variables below the runtime behaves exactly as before and writes no manifest,
labels or artifacts.

The agent skill `.agents/skills/gpu-profiling/SKILL.md` is the short,
on-demand operational guide; this page records the support matrix, script
contracts, verified tool flags and known host gaps.

## Support matrix

| Backend / vendor | Primary tool | Timeline | Assembly / ISA | Scripts |
| --- | --- | --- | --- | --- |
| CUDA / NVIDIA | Nsight Compute (`ncu`) per-kernel counters + SASS | Nsight Systems (`nsys`) | PTX → `ptxas` → `nvdisasm -g -c` / `cuobjdump -sass` | `capture_ncu.py`, `capture_nsys.py`, `dump_isa.py` |
| Vulkan / NVIDIA | Nsight Graphics (`ngfx` GPU Trace / Graphics Capture), RenderDoc | `nsys --trace=vulkan` | SPIR-V → `spirv-dis`; Nsight SASS | `capture_ngfx.py`, `capture_renderdoc.py`, `dump_isa.py` |
| DX12 / any vendor | PIX (`pixtool`) markers + PSO names, RenderDoc DX12 | RenderDoc chrome trace | DXIL `.dump.ll` or `dxc -dumpbin` | `capture_pixtool.py`, `capture_renderdoc.py`, `dump_isa.py` |
| Vulkan or DX12 / AMD | Radeon Developer Panel CLI / RGP | RGP | RGA offline (`--tool rga`) | `capture_rgp.py`, `dump_isa.py` |
| Benchmarking (all) | `benchmark_kernel_profile` + shared kernel corpus | — | — | `run_bench.py`, `test_block_size_bench` |
| Discovery / fusion | — | — | — | `probe_env.py`, `analyze_bottleneck.py` |

## Runtime knobs

| Environment variable | Default | Effect |
| --- | --- | --- |
| `LUISA_SHADER_MANIFEST=<dir>` | unset | Write `<dir>/shaders.jsonl` and per-shader artifacts: CUDA `.ptx`/`.optixir`, Vulkan `.spv`, DX `.dxil` + `.dump.ll`. |
| `LUISA_DUMP_SOURCE=<dir>` | unset | Implies the manifest directory; also dumps generated source/IR. |
| `LUISA_PROFILE_MARKERS=0/1` | unset (off; zero-overhead regular path) | Gate CUDA NVTX dispatch ranges, DX PIX dispatch events/PSO names, and VK debug-utils object names/labels. `1` enables them for the whole process; an active capture scope forces them on for its lifetime. `benchmark_kernel_profile` sets `1` for `--profile-scope` / `--frame-boundary` runs so shader creation also records names. |
| `LUISA_VK_FRAME_BOUNDARY=1` | off | Request `VK_EXT_frame_boundary` and allow boundary-only submissions. The extension is layer-provided; unsupported devices stay fail-closed. |
| `ShaderOption::name` | unset | Deterministic kernel label/symbol: CUDA `luisa_kernel_<sanitized name>_<hash16>`, Vulkan/DX shader name/label. Init kernels append `_init`. |
| `ShaderOption::stats_file_path` | unset | Cost-model JSON report (`static/dynamic_alu_cycles`, pressure, defects, `hw_isa`), consumed by `analyze_bottleneck.py`. |

The manifest schema (JSONL, one record per compiled shader) is:

```json
{"schema":1,"backend":"cuda","ast_kernel_name":"","kernel_hash":"f6c4ea2056240d7b",
 "shader_name":"luisa_prof_elementwise_256",
 "symbol":"luisa_kernel_luisa_prof_elementwise_256_f6c4ea2056240d7b",
 "block_size":[256,1,1],"codegen_route":"cuda_nvrtc_ptx",
 "artifact_path":".../artifacts/luisa_kernel_luisa_prof_elementwise_256_f6c4ea2056240d7b.ptx",
 "artifact_format":"ptx","stats_path":".../stats/elementwise.json","compile_ms":1074.273}
```

`ast_kernel_name` is empty for unnamed DSL lambdas; match `shader_name` or
`symbol`. Optional `disassembly_path` is present when a DX `.dump.ll` or VK
`.spvasm` (`LUISA_DUMP_SOURCE`) disassembly was written;
optional `source_path` is present for CUDA when a `.cu` source dump was written.

## Profiling scripts

All scripts live in `scripts/profiling/`, are Python 3.8+ stdlib only, accept
`--json PATH` where noted, and use the exit-code contract **0** success, **2**
requested tool missing, **3** capture or parse failed. `probe_env.py` never
fails on missing tools (always exits 0).

| Script | Purpose | Key CLI |
| --- | --- | --- |
| `lc_prof_common.py` | Shared helpers | run directories, subprocess tee §, manifest selection, NCU CSV / NSYS SQLite / PIX CSV parsers, cost-model extraction |
| `probe_env.py` | GPU + tool discovery (env override → known installs → PATH) | `probe_env.py [--json PATH] [--no-versions]` (default writes `profiling_env.json`) |
| `run_bench.py` | Benchmark wrapper + variance-aware A/B compare | `run_bench.py --backend cuda --kernel elementwise [--iterations N] [--compare baseline.json]` |
| `capture_ncu.py` | NCU capture + normalized report (+ optional bottleneck) | `capture_ncu.py --backend cuda --kernel divergent --set detailed --profile-scope --analyze` |
| `capture_nsys.py` | NSYS timeline → SQLite normalizer | `capture_nsys.py --backend cuda --kernel elementwise --trace cuda [--analyze]` |
| `capture_ngfx.py` | Nsight Graphics CLI capture | `capture_ngfx.py --backend vk --kernel divergent --frame-boundary [--activity gpu-trace|graphics-capture]` |
| `capture_pixtool.py` | PIX CLI capture + event CSV export/parse | `capture_pixtool.py --backend dx --kernel divergent --scope` |
| `capture_renderdoc.py` | RenderDoc compute-only capture + existing reports | `capture_renderdoc.py --backend vk|dx --kernel divergent --scope` |
| `capture_rgp.py` | AMD RDP/RGP capture (or ISA fallback) | `capture_rgp.py --backend dx|vk --kernel divergent --scope` |
| `dump_isa.py` | Offline ISA from `shaders.jsonl` | `dump_isa.py --manifest shaders.jsonl --kernel divergent [--arch sm_89] [--run-dir DIR]` |
| `analyze_bottleneck.py` | Fuse NCU/ISA/NSYS/cost evidence → ranked hypotheses | `analyze_bottleneck.py --run-dir DIR [--json out.json] [--markdown out.md]` |

Every invocation creates a self-describing run directory:

```
profiling_runs/<UTC timestamp>_<backend>_<kernel>/
  run.json          # schema 1: invocation, env, git rev, GPU(s), tool versions
  benchmark.json    # benchmark_kernel_profile schema 1
  shaders.jsonl     # copy of artifacts/shaders.jsonl
  artifacts/        # .ptx / .spv / .dxil / .dump.ll / ISA raw text
  captures/         # .ncu-repz / .nsys-rep / .rdc / .ngfx-gputrace / .wpix / .rgp
  reports/          # normalized ncu/nsys/isa/renderdoc/ngfx/pix/bottleneck JSON + Markdown
  stats/            # ShaderOption::stats_file_path reports
  run.log           # commands + combined stdout/stderr
```

The `benchmark_kernel_profile` CLI itself is:

```text
benchmark_kernel_profile <cuda|dx|vk> [--list]
    [--kernel NAME[,NAME...]] [--shape NAME] [--block N]
    [--iterations N] [--warmup N] [--batch N] [--debug-info]
    [--json PATH] [--stats-dir DIR] [--artifact-dir DIR]
    [--name-prefix P] [--profile-scope] [--frame-boundary] [--verify-only]
```

## Headless capture recipes and verified flags

Verified on 2026-12-16 on NVIDIA GeForce RTX 4060 (driver 610.60), Windows 11,
CUDA 13.5, Vulkan SDK 1.4.363.0, Nsight Compute 2026.4.0, Nsight Systems
2026.5.2, Nsight Graphics 2026.3.1, PIX 2507.11 and RenderDoc 1.47.

### CUDA / Nsight Compute

- `ncu --target-processes all -k regex:<regex> -c 1 --set detailed -f -o <stem> <exe> cuda --kernel <k> ...`
  produces `<stem>.ncu-repz` on Nsight Compute 2026.4 (both `.ncu-rep` and
  `.ncu-repz` are handled).
- Regex selection: `^luisa_kernel_luisa_prof_<kernel>_<shape>_[0-9a-f]+$` selects
  the main kernel and excludes `..._init_<hash>`. `--profile-scope` adds
  `--profile-from-start off` and brackets one dispatch with
  `cuProfilerStart`/`cuProfilerStop` (`DebugCaptureExt`; CUDA 13 resolves the
  symbols via `cuGetProcAddress(..., 12000, ...)`).
- Import and normalize:
  `ncu --import <rep> --page raw --csv` (header, units, value rows) and
  `ncu --import <rep> --page source --csv` (SASS + per-PC
  `Warp Stall Sampling (All Samples)`). `reports/ncu_<kernel>.json` carries
  `grid`, `block`, `registers_per_thread`, `shared_mem_per_block_bytes`,
  `occupancy_pct`, `sol_sm_pct`, `sol_memory_pct`, `dram_bytes`, `stalls`
  (percent of sampled stalls), and top `hotspots`.
- `--set basic` does not collect PC-sampling stalls; use `detailed`/`full` for
  the stall breakdown.

### CUDA / Nsight Systems

- `nsys profile --trace=cuda,vulkan --output <stem> --force-overwrite true <exe> ...`
  then `nsys export --type sqlite --output <file>.sqlite --force-overwrite true <stem>.nsys-rep`.
- `reports/nsys_<kernel>.json` aggregates `CUPTI_ACTIVITY_KIND_KERNEL` per
  kernel name (counts, total/mean/min/max ms), launch gaps between consecutive
  kernels, and `CUPTI_ACTIVITY_KIND_RUNTIME` API overhead. `--profile-scope`
  adds `--capture-range=cudaProfilerApi --capture-range-end=stop`.
- On this host `probe_env.py` prefers the installed 2026.5.2 path over an older
  2022.4.2 `nsys` left on `PATH`.
- Deep SQL recipes live in NVIDIA's shipped skill:
  `...\Nsight Systems 2026.5.2\skills\nsight-systems\SKILL.md`.

### Vulkan / Nsight Graphics and frame boundary

- `VK_EXT_frame_boundary` is negotiated by the optional-extension registry
  (`FRAME_BOUNDARY`) and chained on `vkQueueSubmit`/`vkQueueSubmit2` pNext
  through the single submit funnel; the backend fails closed when the
  extension is absent. On the RTX 4060 driver the extension is **layer
  provided**: absent in the base driver, exposed by the Nsight Graphics capture
  layer (`VK_LAYER_NV_ngfx_capture_*`), not by the GPU Trace interception layer.
- Verified GPU Trace invocation (headless compute, produces `.ngfx-gputrace`):
  ```text
  ngfx --activity "GPU Trace Profiler" --start-after-submits 0 --max-duration-ms 3000
       --exe <benchmark_kernel_profile.exe>
       --args "vk --kernel divergent --iterations 2 --warmup 1 --batch 1 --frame-boundary"
       --env "LUISA_VK_FRAME_BOUNDARY=1;"
       --output-dir <existing directory>
  ```
  The output directory must exist. GPU Trace metrics export is a UI step; the
  CLI supports `--auto-export` (recorded by `capture_ngfx.py --auto-export`),
  otherwise the script records a `manual` export entry.
- Graphics Capture (`--activity "Graphics Capture" --frame-count 1`) injects the
  capture layer that exposes `VK_EXT_frame_boundary` (the device log reports
  `VK_EXT_frame_boundary [enabled]`); for pure compute-only processes the CLI
  attachment can time out, so GPU Trace + RenderDoc are the verified paths.
- In-process `DebugCaptureExt` capture on Vulkan uses the RenderDoc API; the
  Nsight Graphics NGFX SDK start/stop API is not wired (`--start-with-ngfx-sdk`
  is therefore not used by `capture_ngfx.py`). Nsight Graphics is driven as an
  external CLI capture via GPU Trace/Graphics Capture and `VK_EXT_frame_boundary`.
- Debug names: `VK_EXT_debug_utils` is enabled whenever the instance supports
  it; shader modules, pipelines, buffers, textures and depth targets are named,
  and each dispatch is wrapped in a `VK_EXT_debug_utils` label
  (`<capture label>:<shader name>` or `<shader name>`). RenderDoc reports these
  as `debug_labels` / `vulkan_object_names` / `kernel_labels`.

### DX12 / PIX and RenderDoc fallback

- PIX programmatic capture loads `WinPixGpuCapturer.dll` before D3D12 device
  creation and uses `DXGIGetDebugInterface1(0, IID_IDXGraphicsAnalysis)` on PIX
  2507 (`D3D12GetDebugInterface` returns `E_NOINTERFACE`; both are tried).
- Verified CLI capture (raw command-line quoting matters for `--command-line`):
  ```text
  pixtool launch <benchmark_kernel_profile.exe>
      --command-line="dx --kernel divergent --iterations 1 --warmup 0 --batch 1 --profile-scope --json ..."
      --working-directory=<repo>
      programmatic-capture --until-exit save-all-captures <captures dir>
  ```
  The `.wpix` file is written (verified ~158 KB) with named dispatch events and
  PSO names from `ComputeShader::set_label` (`pso()->SetName`).
- On this host PIX playback/export fails with
  `D3D12EnableExperimentalFeatures failed during analysis`
  (`E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED`), so `capture_pixtool.py` keeps
  the `.wpix` and records the export error; open the capture in PIX UI on a
  PIX-enabled host for counters/event export. `save-event-list <csv> --counters=*`
  parsing is covered by fixture tests and used automatically when playback
  succeeds.
- Documented fallback on this host: RenderDoc DX12 capture
  (`capture_renderdoc.py --backend dx --scope`) succeeds via the in-app
  `DebugCaptureExt` (RenderDoc API preferred when `renderdoc.dll` is already
  injected) and reports the kernel label (`luisa_prof_<kernel>_<shape>`) in
  `rdc_report.py --json` under `named_resources` / `kernel_labels`.

### RenderDoc (compute-only)

- Register the Vulkan layer once with administrator rights:
  `renderdoccmd vulkanlayer --register --system`.
- `capture_renderdoc.py --backend vk|dx --kernel <k> --scope` runs
  `renderdoccmd capture -c <template> -w <benchmark_kernel_profile.exe> ... --profile-scope`,
  then `scripts/rdc_report.py --json` and `scripts/rdc_analyze.py`. Verified VK
  capture is ~20 MiB with `vkCmdBeginDebugUtilsLabelEXT` label
  `luisa_profile:luisa_prof_divergent_256`; DX capture is ~8 MiB with
  `named_resources: ["luisa_prof_divergent_256"]`.
- `rdc_report.py --json` reports `debug_labels`, `vulkan_object_names`,
  `kernel_labels` and the existing dispatch/histogram/pipeline fields.
- `renderdoccmd` resolves from `RENDERDOC_DIR`, `PATH`, or
  `C:\Program Files\RenderDoc`.

### AMD RGP / RDP / RGA

- Radeon Developer Tool Suite 2026-10-02 is installed on the development host
  (`RadeonDeveloperPanelCLI.exe`, `RadeonDeveloperServiceCLI.exe`, `rga.exe`).
- No AMD GPU is present on the NVIDIA validation host; RGP capture is
  explicitly **unverified on AMD hardware**. `capture_rgp.py` detects the absent
  AMD GPU, runs a benchmark + `dump_isa.py` fallback and reports
  `capture_status: unsupported_gpu` instead of failing.
- On an AMD host the script drives
  `RadeonDeveloperPanelCLI --mode profiling --rgp-auto-capture dispatch:1:1 --output <rgp> --process <exe>`
  while the benchmark runs; `.rgp` report export is UI-driven. RGA offline flags
  vary by release and are exercised only when `--tool rga` is requested.

## Offline ISA analysis

`dump_isa.py` consumes `shaders.jsonl` and emits `reports/isa_<kernel>.json`:

| Backend | Artifact | Tool path | Report |
| --- | --- | --- | --- |
| CUDA | `.ptx` | `ptxas -arch=<sm> -o <cubin>` → `nvdisasm -g -c <cubin>` (+ `cuobjdump -sass`) | SASS opcode histogram, branches, `STL`/`LDL` spill count, `SHI_REGISTERS` |
| Vulkan | `.spv` | `spirv-dis <spv>` | SPIR-V opcode histogram, `OpBranch*` count |
| DX12 | `.dxil` | manifest `.dump.ll` if present, else `dxc -dumpbin <dxil>` | DXIL/LLVM opcode histogram and branches |
| AMD | `.spv`/`.dxil`/HLSL | `--tool rga` (best-effort; host/SDK dependent) | RGA ISA text parsed by the SASS parser |

Architecture resolution for CUDA is `--arch` → `--gpu` name mapping
(e.g. `"RTX 4060"` → `sm_89`) → `nvidia-smi --query-gpu=compute_cap`; if none
resolve, the script fails with exit 3. Raw disassembly is written under the run
directory's `artifacts/` and referenced by `raw_text_path`.

## Bottleneck analysis

`analyze_bottleneck.py` fuses any present
`reports/ncu_<kernel>.json`, `reports/isa_<kernel>.json`,
`reports/nsys_<kernel>.json`, `stats/<kernel>.json` (cost model) and
`benchmark.json`. It auto-runs `dump_isa` when a manifest exists but no ISA
report does. Rule-based hypotheses (ranked by confidence, each with evidence and
a next experiment) cover memory-bound, compute-bound, latency/occupancy-bound,
divergence, barrier/sync, register spills, launch overhead, plus an offline-only
proxy when `ncu` is absent. Output is `reports/bottleneck.json` (schema 1) and
`reports/bottleneck.md` with key metrics, stall breakdown, ISA opcode extract,
cost-model stats and `missing_evidence` (for example
`ncu report absent (offline-only analysis)`).

## Tests

- `python -m unittest scripts/test/test_profiling_parsers.py -v` — fixture-only
  tests for NCU raw/source CSV, NSYS SQLite, manifest selection, SASS/SPIR-V/
  DXIL parsers, mocked `ptxas`/`nvdisasm` ISA flow, PIX CSV, and bottleneck
  rule tables (no GPU or vendor tools needed).
- Host C++ tests: `test_cuda_kernel_entry_name`, `test_shader_artifact_manifest`,
  `test_debug_capture_contract`, `test_vk_debug_labels`, `test_vk_queue_submit_plan`,
  `test_vk_extension_registry`.
- Device smoke tests: `benchmark_kernel_profile <backend> --kernel elementwise
  --verify-only`, `test_block_size_bench <backend>` (CSV shape/order unchanged;
  per-row iteration counts depend on timing calibration), and the capture
  recipes above.
