# Benchmark and Pipeline Optimization Plan

## 0. Execution status

The benchmark/counter infrastructure, frozen references, counted backend diagnostics,
paired analysis tooling and the first CUDA/Vulkan/DX pipeline corrections are implemented.
The executed evidence is in [07_performance_evidence.md](07_performance_evidence.md) and
`baselines/phase07/`.  It is deliberately not an unconditional sign-off: DX misses the
5% tuned-reference gate, real GPU overlap is unproven, DX upload MDD is inconclusive,
VK/CUDA same-stream delayed-I/O independence and the native gate remain unmet.  Read the
gate table before treating any timing as an optimization result.

## 1. Objective and measurement rules

The performance goal is sustained final-destination throughput without hidden stalls, not a high GPU-copy number or a native API call count. Upload and download streams are optimized independently. A staged download is successful only when GPU readback, CPU consumption, file metadata, and OS I/O overlap through bounded queues; a native path is successful only when it removes a real copy/submission/registration cost.

Rules:

1. Extend `src/tests/benchmark/benchmark_dstorage.cpp` before optimizing. Preserve its existing 20 upload cases and case names for historical comparisons.
2. Measure command submission through **final host/file/growth completion**. Also report encode-only and GPU-only timings as secondary diagnostics, never as the headline result.
3. Generate device source data before timing and join the producer with an event. Reusing one initialized source is valid; regenerating it inside every timed case is a separate explicitly named workload.
4. Verify by replaying onto sentinel-filled output after timing, but strengthen the inherited verifier: compare requested bytes **and assert every non-requested guard byte and the tail beyond the request remains sentinel**. File comparisons include expected zero gaps, texture padding, resource-layout-defined sparse edges/strides, committed size, and extra-written-byte count. `--no-verify` is diagnostic only and cannot sign off a result.
5. Use equivalent cache state, filesystem, direct-I/O flags, request sizes, destinations, and flush policy for A/B. The current harness writes its backing file immediately before timing, so existing disk rows are page-cache-warm and must be labeled warm. Add explicit cache controls and never compare warm mmap upload with cold/native file download.
6. Keep file creation, initial pattern generation, output reset/truncation, and final verification outside the timed region unless the case explicitly measures creation/growth metadata. Pre-sized and growing cases are separate. For every append/growth round, close/recreate or otherwise reset the output to the same initial committed size **before rebuilding commands and starting the clock**; never reuse one prerecorded append against an ever-growing EOF.
7. Use the pre-recorded-command model for fixed operations. Append offsets are reserved during submission and remain inside measured work; command construction/reset is outside it. Record `committed_before`/`committed_after` per round, and verification uses the replay submission's own receipt/committed size rather than offsets from an earlier round.
8. Run one explicitly labeled pre-warmup **cold-first** submission per case, then warmup plus multiple rounds. Keep cold-first out of median/min/mean; do not reuse the existing `first_ms` behavior, which currently records the first warmup. Report median/mean/max plus p95/p99 latency. Use interleaved A/B or ABBA only when process-global settings permit it.
9. Record backend, GPU/driver, OS, filesystem, cuFile version/route, direct-I/O state, requested/effective cache mode, ring/chunk/depth/workers and memory budgets, batch flags, build mode, committed sizes, and verification/guard-byte status in CSV.
10. Debug, validation, sanitizers, device debug checks, and verbose per-fragment logging are never performance configurations. Use release for final numbers and `releasedbg` for profiles.

## 2. Benchmark harness expansion

### Preserve and generalize the current structure

The current file builds ten patterns, replays each from disk and pinned host memory, optionally uses `DStorageReadBatchBuilder`, synchronizes once per case (or per strict request), verifies through a compute stream, and emits CSV. Retain that flow for upload and introduce a direction-neutral operation/case description rather than duplicating the 944-line harness.

A case needs:

- direction (`Upload`/`Download`), source kind (file/pinned/device buffer/texture/sparse), and destination kind (device buffer/host owned/mutable pin/raw/file);
- operations with source/destination file indices and offsets, sizes, texture/tile metadata, and fixed/grow/append mode;
- ordered/unordered/batch/strict submission policy and selected upload/download I/O mode;
- total meaningful bytes, external output bytes (including padding/tile stride), request count, and expected committed size;
- route/configuration labels and an independent verifier that does not reuse the implementation's layout planner as its only oracle.

Keep old CSV columns in their existing order and append new columns (`direction`, `destination`, `layout`, `growth_mode`, `selected_route`, stage times/counters) so existing parsers can be migrated without renaming old fields.

### Proposed options

Existing options remain valid. Add grouped options rather than environment-only benchmark controls:

```text
--direction upload|download|both       (default upload for old automation)
--destination file|owned|pin|raw|all   (download matrix selection)
--upload-mode legacy|auto|native|staged
--download-mode auto|native|staged
--download-staging-mb N
--download-queue-capacity N
--chunk-kb N --ring-slots N         (new per-stream download geometry fields)
--io-threads N                        (configure once before any stream)
--cache-mode warm|bypass|cold
--schedule pipelined|serial            (serial is a measured diagnostic baseline)
--case NAME --only NAME              (exact case filters for the large matrix)
--producer-stream                    (optional chunked producer + download case)
--growth-quantum-mb N
--append-count N
--sparse-tiles N
--textures --mips --sparse --growth
--trace-stages --trace-csv PATH
--flush                                (explicit durable-completion cases)
--delay-io-us N                        (fault-injection runs, not normal timing)
```

`--batch` and `--batch-unordered` select `DStorageWriteBatchBuilder` for downloads. `--destination` implies `--direction download` unless explicitly overridden; `--direction both` always means separate Upload/Download streams and explicit events, never a mixed stream. Native modes fail visibly when unsupported; the benchmark must not silently replace a requested native row with staged output. An `Auto` row records the actual per-file route.

`--cache-mode warm` documents the existing warm-cache procedure. `bypass` sets `bypass_os_cache`/direct-I/O options and records effective alignment/route. `cold` requires pre-existing files that have not just been written/read plus a proven eviction or privileged drop-cache procedure; a unique filename alone is insufficient. If the platform cannot establish coldness, the row is labeled `unknown`, not cold. Download writeback/cache behavior is recorded too.

`--schedule serial` enables a backend diagnostic schedule that completes GPU readback and host/file consumption in sequence without changing output. Use it for the measured serial baseline, then restore `pipelined`; it is not a production fallback or an `Auto` policy.

`--chunk-kb` and `--ring-slots` map to the new download-stream fields. `--io-threads` calls `configure()` before the first stream and is fixed for that process. DX DirectStorage staging is process-global/latched, and existing upload chunk/environment knobs are not necessarily per-stream: use one process per incompatible configuration and interleave processes for A/B instead of pretending ABBA within one process is valid. Every row records requested and effective values.

`--delay-io-us` is only a frontend to a **backend fault-injection hook** at the actual metadata/OS/native-I/O wait point, with an injection counter proving it fired. A sleep in the benchmark harness does not satisfy the pipeline test and is forbidden for this gate.

Useful commands after a full optimized XMake build:

```powershell
xmake run benchmark_dstorage dx --direction both --destination all --rounds 10 --trace-stages --csv dx_both.csv
xmake run benchmark_dstorage vk --direction download --textures --mips --sparse --growth --rounds 10 --csv vk_download.csv
xmake run benchmark_dstorage cuda --direction both --upload-mode legacy --download-mode staged --rounds 10 --csv cuda_legacy_staged.csv
xmake run benchmark_dstorage cuda --direction both --upload-mode native --download-mode native --rounds 10 --csv cuda_native.csv
```

A native row on DX/Vulkan is an expected capability error, not a performance result. CUDA native upload and download are benchmarked independently and then together on separate streams to detect shared driver/session contention.

## 3. Required workload matrix

### Symmetric buffer upload/download cases

Mirror all current upload patterns with device-source offsets reversed into file/host destinations:

| Pattern | Purpose |
|---|---|
| large single ordered | Peak contiguous throughput and monolithic-request behavior |
| large chunked ordered | Sustained ring occupancy and adjacent coalescing |
| large chunked unordered | Native/copy batching and scheduling freedom |
| frag 4k ordered | Small-copy, descriptor, event, and OS-I/O overhead |
| frag 4k unordered | Scattered-source batching and vectored-output efficiency |
| frag 64k ordered/unordered | Crossover between per-copy and gathered/batched routes |
| multifile/multibuffer 64k ordered/unordered | Handle lookup, per-file queues, metadata and worker contention |
| frag 64k strict ordered | Full final-destination latency without batching |

Use 4 KiB, 64 KiB, 1 MiB, 16 MiB, 256 MiB, and a request several times the staging budget. Add 1–4 KiB unaligned head/tail cases for buffered/strict alignment behavior and a sustained multi-round stream with no per-chunk synchronize.

Download destinations:

- actual file: pre-sized fixed view, growing positioned write, and append;
- backend-owned Download memory: direct fast path;
- mutable `pin_memory`: direct where supported, staged where not;
- raw pageable memory: bounded ring + deferred memcpy.

Compare each against two fixed, archived references with the same final wait: (1) simple ordinary `BufferDownloadCommand` + `memcpy`/positional write for functional comparison, and (2) a documented tuned N-slot pinned readback ring + asynchronous positional-write ring for the competitive gate. Freeze reference implementation/settings during an experiment so the baseline cannot be accidentally weakened. Also compare GPU-readback-only time to expose file/I/O costs without presenting it as end-to-end throughput. Measure `async_write_only` by pre-filling the same pinned slots outside timing, skipping GPU work, replaying identical file ranges/flags through the same asynchronous writer, refilling/resetting slots outside each round, and waiting final OS completion (plus flush only when the paired case requests it).

### Growth and append cases

- Fixed pre-sized output versus the same bytes through positioned growth.
- Empty-file append, append at aligned/unaligned sizes, positioned write beyond EOF with a zero gap, and forward/reverse positioned growth proving zero fill never overwrites another reservation; unordered data/fill overlap is a separate expected-rejection case.
- 1, 16, 256, and 1,024 appends in one stream; ordered and unordered batches; multiple independent files; same-file cross-stream appends with explicit event ordering where determinism is required.
- Growth quantum disabled/smaller-than-request/well-sized/oversized. Separate physical preallocation cost from logical-size commit cost.
- Native CUDA fixed versus native growth scheduler; staged metadata worker versus native growth.
- Injected metadata and file-write delay/failure as non-performance correctness traces. Measure whether unrelated files and later independent D2H continue.

Track logical `ftruncate`/`SetEndOfFile` calls, physical allocation calls, reservation/head-of-line wait, metadata latency, and number of appends per metadata operation. A well-sized quantum should make metadata calls proportional to growth quanta, not append count.

### Texture and mip cases

- 2D and 3D sources; small/large extents; `Tight`, `RowPitchAligned256`, legal/illegal `Custom` pitches.
- Host versus file destinations and one/many mip levels.
- CUDA native texture linearization versus staged D2H; Vulkan direct pitched copies versus re-pitch and optional host image copy; DX placed 256-byte footprints versus host re-pitch.
- Separate meaningful-byte throughput from external-byte throughput and record re-pitch/zero-padding bytes and CPU time.

### Sparse-tile cases

On supported DX/Vulkan formats/shapes:

- 1, 16, 256, and 1,024 tiles; full boxes, partial/edge boxes, nonzero mip/tile offsets, and 2D/3D resources.
- One contiguous `SparseTileSource` versus many disjoint boxes in a write batch.
- Host versus pre-sized/growing file output and requests larger than one slot.
- Compare resource-layout-defined byte verification (shape, stride, metadata and edge zeroes) with ordinary sparse-resource `copy_to` followed by file output where an equivalent baseline exists. Include Vulkan strides above 64 KiB and do not label the result cross-backend canonical.

Record tile copies, per-tile CPU planning time, command-buffer packing ratio, command buffers, queue submissions, fences, readback slots, zeroed bytes, and final throughput. Queue submissions must scale with slot/command-buffer batches, not tile count; a single command buffer containing inefficient per-tile work is not alone sufficient for sign-off.

### Upload regression and conversion cases

Run every old case in these CUDA routes where eligible:

- `Legacy` mmap/pinned and its existing streaming fallback;
- improved bounded positional-read/H2D staging;
- native unregistered `cuFileReadAsync`;
- native explicitly registered repeated reads;
- native unordered batch reads;
- compressed input through unchanged nvCOMP, plus texture/mip destinations.

Run DX/Vulkan existing uploads to detect collateral regressions from direction branching, shared file state, capability queries, and new event code. Upload-only streams must show no download-ring allocation or download-hazard overhead.

## 4. Stage timing, bubble detection, and counters

### Timeline model

Timestamp these stages with capability-appropriate mechanisms: CUDA events; Vulkan timestamps only when the selected family has nonzero `timestampValidBits`, otherwise its existing host marker/timeline/fence path; D3D12 timestamps only on queues that support them, otherwise fences/host stage markers; and host steady clocks. Reuse the existing `LUISA_VK_GPU_TIMELINE_PATH` tracer and extend its records for DStorage instead of inventing a second Vulkan timeline. DirectStorage-native upload work that is not D3D12-timestampable remains explicitly fence-only:

```text
record/submit -> source-ready wait -> metadata ready -> GPU D2H/native read/write
-> invalidate -> memcpy/re-pitch/zero -> OS/native host-submitted I/O
-> flush -> growth commit -> receipt/event/callback publication
```

Native stream I/O uses native-stream events around the operation. Host-submitted cuFile batches use worker timestamps plus individual completion counts. GPU and host clocks need not share an absolute epoch; report per-stage durations and an ordered operation trace rather than subtracting unrelated clock domains. When GPU timestamps are unavailable, label GPU busy time `fence-only/estimated` and do not claim precise active-union coverage from host observations alone; corroborate with PIX/Nsight Systems where available.

For each sustained case report:

- wall time and final GB/s/requests/s;
- GPU busy time, host-copy busy time, OS/native-I/O busy time, metadata busy time, and their active-union coverage;
- submitter wait time split into slot credits, locks, native registration, event waits, and backpressure;
- p50/p95/p99 strict-request latency and the explicit pre-warmup cold-first startup cost;
- CPU utilization by submitting/completion/reader/writer threads and peak host/device staging memory.

Define bubbles explicitly:

- **GPU-readback bubble:** GPU-workable operations are pending, a slot is or could be made available, but no D2H/copy is active.
- **Host-I/O bubble:** at least one data+metadata-ready slot and an available worker exist, but no file write is active.
- **Metadata bubble:** a growing write is data-ready but cannot enter file I/O solely because capacity preparation is incomplete.
- **Publication bubble:** every data prerequisite is complete but receipt/event/status publication has not occurred.

Do not hide these behind one “efficiency” scalar. Emit interval/state traces that show whether an optimization removes a bubble or merely moves it to another stage.

### Required counters

- commands, descriptors, coalesced copies, copy/native/OS submissions, command buffers, fences/events/callbacks;
- slot acquire/wait/reuse counts and GPU-ready versus host-retired watermarks;
- heap/pinned/device allocations after warmup, registration/deregistration counts, parameter/result-slot reuse;
- staged/native/compatibility fallbacks, direct-I/O failures, bytes read/written/short writes;
- memcpy/re-pitch/zero-padding bytes, texture device-linearization allocations, sparse tile-copy counts;
- metadata operations, growth-quantum allocations, append reservations, commit stalls, flush count/time;
- queue lock hold/wait time, worker queue depth, poll/spin/block transitions, outstanding operations/bytes.

Counters must be preallocated/atomic or debug-sampled so measurement does not create the bottleneck. Provide a build/runtime switch for detailed traces and verify disabled tracing has negligible overhead.

## 5. Performance defects and planned solutions

### Direction-independent scheduling and lifetime

| Defect | How to detect it | Planned solution |
|---|---|---|
| One ring-sized request serializes GPU and host stages | Long alternating GPU-only and I/O-only intervals | Split into measured 1–16 MiB starting candidates; keep at least two, normally three or more, independent slots and tune by sustained matrix |
| Global host-progress wait after every staged write | Later D2H idle while unrelated file write is pending | Remove it. Track operation tokens and actual dependencies; wait only for slot reuse, overlapping destinations, explicit events, and final synchronization |
| Slot released at GPU fence | Corruption under delayed `WriteFile`/memcpy | Two-phase GPU/host retirement and credit return only after final consumer; validate with delay injection |
| Submitter polls GPU/OS readiness per chunk | Submit thread appears in fence/sync profiles | Worker/completion-driven readiness, event callbacks/polling off the submitter, and bounded credit waits without device synchronization |
| Per-request queue submit/fence/event | Thousands of submissions for small fragments | Descriptor flattening, copy-list/run coalescing, one readiness token per submission, and batched publication while retaining per-request errors |
| Over-serialized “ordered” batches | Disjoint ranges show no parallelism | Build interval/dependency runs; only overlapping ranges need sequence. Reserve unordered/native freedom only when its batching setup pays off |
| Unbounded backlog or per-request allocations | Memory grows with queue depth; allocator hot spots | Fixed ring/arena/result-slot capacities, small-object pools, bounded credits, and no steady-state large allocation |
| Lock convoy between submitter and workers | Submit and completion wait on the same mutex | Snapshot queues under short locks, MPSC/batched handoff, release locks before waits/callbacks/native calls, shard per-file state |
| Spinning wastes CPU or blocking adds latency | High CPU with low throughput or 20–50 µs wakeups | Short measured spin-then-block at completion waits, never unbounded spinning; tune separately for WDDM and native Linux queues |
| Event/callback storm and lock recursion | Publication dominates small transfers | Coalesce per-submission records, ordered publication batches, invoke callbacks outside locks, preserve event monotonicity |
| Re-waiting the producer for every chunk | Repeated event waits before each D2H | Attach the producer dependency once to the first GPU/native operation and carry an internal readiness token through chunks |
| Monolithic producer tail | No D2H begins until the whole producer kernel ends | Keep backend-only benchmarks pre-produced, but add a `--producer-stream` case with chunked producer work and per-chunk event/timeline values so D2H of chunk i can overlap production of i+1; do not infer dependencies inside DStorage |
| Cross-queue-family ownership handoff | Vulkan validation errors or unexpected transfer stalls despite a producer event | Batch release/acquire ownership barriers for exclusive resources between producer and download families, plus the semaphore wait; use concurrent sharing/barriers where already configured and avoid per-tile transitions |
| Too many workers/operations | CPU/cache/NUMA contention and lower throughput | Cap by `io_threads`, queue depth and measured speedup; use inline completion for tiny jobs and parallelize only large independent work |

### Host memory, copies, and layouts

| Defect | How to detect it | Planned solution |
|---|---|---|
| Synchronous pageable D2H/pread fallback | `cuStreamSynchronize`/driver stalls in fallback cases | Explicit pinned ring + deferred memcpy/reader workers; fail or backpressure instead of hidden synchronous fallback |
| Write-combined memory used for CPU-read downloads | Very slow host verification/consumption | Cached pinned/readback allocations for Download; reserve WC for CPU-write upload and report conflicting options |
| Excessive cache invalidation | Many small Vulkan invalidate calls | Accumulate exact non-coherent ranges per slot, align once to `nonCoherentAtomSize`, use coherent memory when measured faster |
| Import/pin/register per raw request | Creation cost dominates small copies | Raw pointers always use bounded staging; explicit long-lived `pin_memory`/registration exposes amortized zero-copy |
| Whole-slot zeroing for small texture padding | Memset bandwidth approaches payload bandwidth | Zero only padding/edge regions, use zero pages in vectored output, or pre-zero reusable device staging only where cheaper |
| Repeated single-thread texture re-pitch | CPU stage limits throughput | Native pitched copies where legal; otherwise one parallel re-pitch, or vectored meaningful-row output without forming a second full buffer |
| Device texture scratch allocated per request | CUDA allocator/free events dominate | Persistent registered linear staging pool with stream-ordered retirement and packed mip runs |
| Sparse tile submitted one by one | Submissions/fences scale with tile count | Expand tile boxes into command-buffer batches, pack many tiles per slot, split only at capacity, and coalesce `CopyTiles`/image-copy barriers |
| Unaligned strict direct I/O silently becomes slow | Route differs from requested mode or writes stall | Validate alignment early; buffered/aligned-scratch only in `Auto`, fail strict modes, benchmark head/tail scratch separately |

### File growth, metadata, and I/O

| Defect | How to detect it | Planned solution |
|---|---|---|
| One positional OS write per tiny fragment | IOPS-bound throughput and high syscall CPU | Coalesce contiguous ranges, `pwritev`/IOCP/io_uring batches, native cuFile batches where beneficial, and per-file ordered runs |
| `ftruncate`/`SetEndOfFile` per append | Metadata time grows linearly with append count | Reserve ranges atomically, use growth-quantum physical lookahead, prepare metadata asynchronously, commit logical EOF contiguously |
| Metadata prepared on submitting thread | Submit latency spikes and GPU starvation | Metadata worker/scheduler; only the affected growing file consumer waits, while unrelated readback/I/O continues |
| One global append/file lock | Independent files scale poorly | Shared per-file reservation state, short atomic/mutex transactions, per-file/range chains, no device-wide range lock |
| Later append exposes unfinished earlier EOF | Size/receipt/event overtakes data | Contiguous growth commit watermark; execution may reorder but size/receipt/event publication cannot cross a failed/incomplete predecessor |
| Growth head-of-line blocks every file | One failed/delayed file stalls the backend | Keep commit queues per file and operation tokens per stream; other files/ranges continue and only subsequent growth on the failed handle closes |
| Flush accidentally included in every case | Throughput collapses intermittently | Flush only with explicit flag, batch before publication, report separate flush-inclusive rows and size-metadata behavior |
| Page cache masks storage limits | Warm results vastly exceed device/media capability | Record requested/effective cache state; use direct-I/O or proven unique-file/cold procedures where permitted, label unprovable coldness unknown, and compare equivalent warm-cache baselines separately |
| OS dirty-writeback/indexing/journal stalls | Isolated metadata or write p99/max spikes unrelated to ring depth | Record per-`ftruncate`/`SetEndOfFile` and per-write p50/p95/p99/max, test outside antivirus-indexed paths where controlled, separate metadata-journal/flush workloads, and mark environment-limited results instead of accepting an operation-count gate alone |
| File open/close/registration in steady loop | First/each request includes handle cost | Reuse file handles and native registration across rounds; report startup separately and close only after outstanding I/O drains |

### CUDA-specific defects

| Defect | How to detect it | Planned solution |
|---|---|---|
| `cuFileBufRegister` per request | Registration count equals request count | Internal bounce buffers for one-shot work; explicit RAII registration for repeated source buffers and linear staging |
| Lazy `cuFileStreamRegister` synchronizes active work | First native request stalls the stream | Register native upload/download streams at creation only when selected; leave Legacy streams unregistered |
| Native size/result pointers expire or allocate per call | Intermittent corruption/allocator overhead | Exact SDK-header signatures plus pinned offset/size/result pools retained through native completion; fixed hints are not a lifetime shortcut |
| `cuStreamWaitValue64` waits on a host-only address | Native dependency wait fails or never completes | Allocate the progress word with `CU_MEMHOSTALLOC_DEVICEMAP` + `cuMemHostGetDevicePointer` or device/managed memory, probe API/device support with a smoke wait, and fail/fall back explicitly before native batches |
| Native batch used for every size | Small-request latency worsens | Measure stream-versus-batch crossover by fragment size/count; use stream I/O for latency and batch for enough eligible disjoint work |
| Worker polls native batch too aggressively | One core burns while GPU/I/O is idle | Bounded spin-then-sleep/poll interval, batch status polling, and no polling thread per operation |
| CUDA context bounce on native workers | Worker CUDA calls fail or serialize | Explicitly retain/push the correct context around worker submission/event calls; cache context-associated native state |
| D2H inserted before valid native write | Two data paths appear in trace | Submit direct `cuFileWriteAsync`; stage only unavailable/ineligible routes and report the actual reason |
| Legacy whole-file mmap/pinning exhausts budget | Open/register cost and WSL hangs | Preserve existing size thresholds/streaming fallback and WSL guard; native upload is optional and per-file, never a forced registration change |
| Current streaming pool exhaustion calls `cuStreamSynchronize` | Large positional reads repeatedly drain | New bounded reader/H2D ring for HostStaged/Auto; retrofit Legacy only after A/B, with Legacy retained for rollback |
| Native download changes upload file/mapping state or mixes mmap with direct writes | Legacy upload performance/lifetime regresses or stale bytes appear after ordered I/O | Separate direction-specific native handles/registrations; use the OS-file-identity mapping/direct-writer registry, coherent buffered `Auto` or strict rejection, close/reopen cross-handle growth readers, and run safe-route A/B plus conflict tests |

### Vulkan- and DX-specific defects

| Defect | How to detect it | Planned solution |
|---|---|---|
| Vulkan timeline query/KMD cost per fragment | `vkGetSemaphoreCounterValue` dominates small reads | Reuse host-coherent GPU marker where valid, batch submissions/readiness polls, and use spin-then-block only at final waits |
| Vulkan optional indirect copy used below payoff | Setup/array upload costs exceed saved calls | Reuse `copy_command_plan.h` eligibility and measured minimum batch/capacity; direct-copy fallback for small/aliased runs |
| Vulkan upload and download rings contend | New downloads reduce old upload throughput | Direction-specific allocations/timelines/options; upload stream performs no download checks or ring allocation |
| DX command allocator/list/fence per copy | CPU submission and fence overhead dominates | Persistent allocator/list ring, merged copies/barriers, one fence per batch, and two-phase slot retirement |
| DX download initializes DirectStorage | DLL/config startup cost and global staging side effects | Branch before factory setup; download-only file/stream works without DirectStorage DLLs |
| D3D12 readback mapped before GPU completion | Map/fence profiles show GPU idle or CPU observes stale bytes | Map the exact read range only after the slot copy fence, unmap with written-range discipline after consumption, and A/B any persistent mapping protocol instead of assuming it is free |
| DX tight/custom texture treated as native zero-copy | Hidden row copies appear late | Use placed 256-byte footprints natively and account one host re-pitch for tight/custom; vectored row output where cheaper |
| Unordered/native batch setup exceeds benefit | Small batches slower despite fewer API calls | Measured thresholds by backend/size/count; ordered single copies remain the low-latency route |

## 6. Direction-specific optimization design

### Upload-only streams

Without download work, upload streams need no readback credits, file-growth state on the submission path, raw-destination tracking, or host-publication bridge for downloads. Preserve and tune the existing producer pipeline:

- DX: keep native file/memory queues, adjacent-request fusion, and staging-sized chunking. The current quarter-ring heuristic (clamped 1–16 MiB) is a starting hypothesis, not a universal constant.
- Vulkan: retain direct submission, preallocated command buffers, parallel host fill, cached/WC/upload memory selection, compact cache-resident rings, and host-coherent markers. Re-run slot-size/depth sweeps because downloads must not inherit upload-tuned constants blindly.
- CUDA: retain adjacent fusion, small-fragment gather into pinned slices, `cuMemcpyBatchAsync` for eligible device-addressable copies, and nvCOMP managers. Native cuFile reads add a direct file-to-device path, not another mandatory host staging stage.
- Improved positional reads use a reader/H2D ring so CPU fill of N+1 overlaps DMA of N. Native upload uses stream/batch thresholds and explicit registration only for repeated workloads.

### Download-only streams

Download streams need no upload-source hazard scans, mmap-read mapping, H2D ring, or direction-switch ordering. Optimize the consumer pipeline:

- GPU D2H of later independent slots proceeds while earlier slots perform memcpy/re-pitch/file I/O.
- Owned/pinned destinations bypass staging; raw pointers use cached readback slots; files use positional asynchronous writers.
- Coalesce small device-to-host copies and file ranges independently: one may batch GPU copies even when OS output requires separate positional ranges.
- Native CUDA writes avoid D2H entirely; native batches are host-submitted only with final completion/dependency tracking.
- Growth metadata and sparse tile expansion run ahead/off the critical submission path, but frontier commit and resource-layout-defined ordering remain correct.

## 7. Optimization implementation order and experiment log

For every optimization, create one row in an experiment log containing baseline commit/config, hypothesis, benchmark cases, expected counter effect, correctness runs, result, and keep/revert decision.

1. **Baseline:** existing upload CSV plus correct staged download, fixed pre-sized output, detailed stage trace.
2. **Correct backpressure:** two-phase retirement and bounded queues; prove delayed-I/O safety before tuning depth.
3. **Remove structural drains:** replace global host waits, per-chunk sync and submitter file metadata with operation/dependency tokens and workers.
4. **Coalesce:** descriptor/copy runs, command buffers/fences/events, vectored file output, and sparse tile batches.
5. **Tune memory:** cached readback, coherent invalidation, slot size/depth/count, device linear staging, and worker count.
6. **Add native fast paths:** CUDA stream reads/writes, registration, native batches and growth; Vulkan imports/host image copy/indirect copies; DX direct owned readback and overlapped I/O.
7. **Tune growth/append:** quantum lookahead, native scheduler, per-file scaling, and metadata batching.
8. **Final A/B:** interleaved old/new runs on every backend, including Legacy upload, strict latency, large sustained streams, fragments, textures/mips, sparse and growth.

Prefer simple measured thresholds in backend configuration over runtime per-request autotuning. Any environment tuning knobs follow existing `LUISA_<BACKEND>_DSTORAGE_*` conventions, parse once, validate/clamp loudly, and appear in stream info/CSV. They are diagnostic controls, not substitutes for sensible defaults.

## 8. Performance acceptance gates

- **Correctness first:** full verification passes, validation is clean, delayed-I/O/event/growth/sparse tests pass, and no requested native row silently falls back.
- **No old-upload regression:** use the fixed original 20 cases, at least 10 paired/interleaved rounds, and report the paired median/geomean difference plus a 95% bootstrap confidence interval and minimum detectable difference. Investigate changes above 3%; block unexplained regressions above 5% even if the geomean hides them. Geomean weights/case set are fixed and never substitute for individual-case gates.
- **Competitive staged path:** large fixed staged download is within 5% of the frozen tuned N-slot readback + asynchronous positional-write reference, or has a measured reason and follow-up; the simple reference is functional-only and cannot be used to make the result look fast.
- **Real overlap:** measure an actual forced-serial baseline on the same route, not only the harmonic estimate. A balanced large staged workload targets both `>= 1.25 × measured_serial_throughput` and `>= 0.70 × min(D2H_only, async_write_only)`, with timestamp-valid stage traces showing simultaneous activity. If a third stage dominates, report it and set a route-specific gate rather than claiming overlap from throughput alone; fence-only estimates cannot pass this gate by themselves.
- **No global bubble:** during a backend-injected unrelated file-write delay (with injection counter confirming the actual worker blocked), later independent D2H progress counters continue to advance; only true overlaps/slot exhaustion/explicit waits block. A harness sleep is not evidence.
- **Bounded resources:** every run declares and enforces maximum pinned/readback/device-staging MiB, slot count, operation depth and worker count; actual usage is emitted and may not exceed those budgets. After warmup, allocation/registration counts are flat, memory plateaus, and no unintended thread/fence/event per tiny request appears.
- **Growth scaling:** with sufficient quantum, metadata operations scale with allocated growth quanta rather than append count, and per-call p50/p95/p99/max latency is recorded. Independent files continue during one file's backend-injected metadata delay; OS writeback/indexing/journal outliers are labeled. Committed size/events never run ahead.
- **Sparse scaling:** GPU submissions/fences scale with slot/command batches, not tile count; per-tile CPU planning and command-buffer packing ratio also improve/stay within budget. Resource-layout-defined output, actual stride, metadata and edge zeroing pass before accepting a throughput win.
- **Native effect:** assert counters, not prose: native buffer file I/O has `d2h_bytes == 0` and `host_memcpy_bytes == 0`; repeated explicit registration keeps `registration_count` constant after warmup; useful batches reduce submissions by the recorded factor and improve final latency/throughput. A cuFile symbol call alone is insufficient.
- **Truthful `Auto`:** if native, host image copy, indirect copies, large rings, or extra workers lose for a workload, `Auto` uses measured thresholds/fallback and records why, including mmap/direct-writer coherence restrictions. Forced modes remain deterministic.
- **Evidence:** archive CSV, cold-first/paired CI statistics, cache and resource budgets, stage traces/counters (including timestamp validity), build/backend/driver/filesystem configuration, correctness commands/results, PIX/Nsight corroboration where needed, and keep/revert experiment records. No performance claim is based on encode time, GPU fence time, an unverified run, or a single favorable round.
