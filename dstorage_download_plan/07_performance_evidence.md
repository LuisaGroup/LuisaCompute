# Phase-07 performance implementation and evidence

## 0. Status: measurement and pipeline changes landed; not every acceptance gate passed

This is the executed record for `07_performance_optimization.md`, not a claim that the
whole performance roadmap is finished.  The final source builds in the existing release
XMake configuration and the normal/validated correctness suites pass.  The archive under
`baselines/phase07/` contains raw CSVs, paired reports and test logs; it contains no
binaries.

The important negative results are deliberate:

- DX's staged fixed-file route is **6.97% slower** than the frozen tuned reference at
  the paired median, so the 5% competitive gate fails.
- No backend reports valid DStorage GPU timestamps.  Host-observed serial/component
  ratios are recorded, but the real-overlap gate is **not established**.
- DX's fixed-upload comparison has no per-case regression above 5%, but its MDD is
  **6.63%**, above the 5% threshold: the result is inconclusive, not a pass.
- Vulkan and CUDA still have a single ordered download publication worker.  A delayed
  file stage can head-of-line block later work on the same stream.  Their no-global-
  bubble gate is unmet; DX has the explicit same-stream progress test.
- Native cuFile remains unavailable (`cufile.h` is absent), so the native-effect gate is
  unmeasured.  Forced native upload/download requests fail with exit code 1; no staged
  row is relabeled native.
- Derived budgets are self-consistency envelopes.  Explicit route budgets are enforced,
  but upload geometry and backend-internal pinned/device scratch are not a complete
  cross-backend resource proof.  The comparison tool marks that limitation.

## 1. Implemented changes

### Measurement and reporting

`benchmark_dstorage.cpp` keeps the original 20 upload case names and the legacy 15-column
schema.  Extended rows are now 140 columns, with a quote-aware writer that rejects any
header/row field-count mismatch.  Added or corrected:

- separate pre-warmup cold-first measurements, excluded from warmup/timed statistics;
  the historical `first_ms` remains the first warmup (or first timed round with zero
  warmups).  `--no-cold-first` exists for like-for-like historical A/B recordings;
- p50/p95/p99 using nearest rank `ceil(q*N)-1`, explicit sample counts and unsupported
  markers; strict per-request latency is collected by the explicitly diagnostic
  `--trace-stages` mode;
- encode-only, host submit/wait traces and optional queue sampling.  Sampling is off in
  the clean timing path; trace rows are marked diagnostic and cannot feed a clean gate;
- fresh post-timing sentinel replay, replay-owned append receipts, full upload gap/tail
  checks, download file guards/zero gaps/host tails and per-round committed sizes;
- exact `--case`/`--only` filters, native-mode rejection, process-early `--io-threads`,
  download geometry, warm/bypass/unproven-cold cache labels, real serial/delay backend
  controls, growth quantum, append count, flush and trace CSV options;
- per-case counter deltas (cold-first + warmup + timed work; the verification replay is
  excluded), stream-lifetime peak labels, per-counter validity masks, and explicit
  requested/effective resource-budget cells;
- `ref-simple-v1`, `ref-ring-v2`, `ref-d2h-only-v2` and `ref-write-only-v1`.  The tuned
  reference uses ordinary `BufferDownloadCommand`s on one COPY stream per slot, one
  pinned allocation per slot, GPU-completion callbacks and a tagged asynchronous
  positional writer.  There is no per-chunk stream synchronize.  A shared owner keeps
  each slot alive through both its callback and its writer job, including timeout paths.

`scripts/benchmark/dstorage_compare.py` implements repeated process-level A/B pairing,
per-case medians of paired ratios, fixed-set geomeans, a run-index bootstrap 95% CI and
MDD.  It refuses missing case sets, cross-backend/config mismatches, weak/unknown frozen
references, missing serial baselines, ineligible rows, and MDD above the regression
threshold.  Pre-07 15/51-column archives need an explicit JSON manifest and an operator
eligibility assertion.  `--allow-unverified-budgets` permits the upload A/B only when all
non-budget correctness checks pass; it reports the resource gate as unestablished and
never waives a violation.  The tool's **43 synthetic self-tests pass**.

### CUDA

- The staged download engine no longer performs `cuEventSynchronize` and synchronous
  `WriteFile` on the encoder.  A bounded per-stream worker waits for slot events, runs
  the final host consumer, then returns credits.  Submission backpressure never runs a
  host stage inline; synchronize/destruction drain and join the worker.
- The worker binds the device context, preserves FIFO growth/publication and keeps file
  lifetimes through retirement.  User error callbacks are invoked outside `_error_mtx`.
- Slot-less registered/pinned copies carry their real byte/copy counts; failed host
  consumers do not count as successfully retired.  Defensive rejection returns both the
  leased slot and queue accounting.
- `LUISA_CUDA_DSTORAGE_SCHEDULE=serial` really retires each stage before the next
  submission.  `LUISA_CUDA_DSTORAGE_DELAY_US` and `_DELAY_STAGE` sleep only at the
  worker's selected host I/O/metadata point and count only after firing.
- Fixed registered-pinned multi-window texture addressing: window-relative piece offsets
  are combined with the window base exactly once.  A four-window BYTE4 regression verifies
  all 16 MiB and the guard tail on the device, not only in the planner simulation.
- The default Legacy mmap/nvCOMP/native-unavailable behavior is unchanged.

### Vulkan

- Download submission uses a claimed `Submitting` state and an owner token; command
  recording, `vkQueueSubmit` and COPY-stream dispatch no longer hold `_dl_mtx`.
  Publication cannot pass a claimed stage, and piece trimming is frozen while absolute
  indices are in use.
- Command-buffer reuse waits occur outside `_dl_mtx` and outside producer-event locks.
  Download command capacity grows independently up to the readback depth, with a
  reported clamp on allocation failure.  The original upload modulo remains the
  constant 16-slot operation and upload submissions do not execute download counters.
- Serial mode waits for GPU and final host publication and notifies the worker when a
  claimed stage becomes runnable.  Reentrant publisher/owner synchronization cannot wait
  for its own submission token; only actually submitted timeline values are waited.
- Error records and the callback are swapped/snapshotted under `_error_mtx`, then invoked
  after unlocking.  Direct-only validity bits are removed for a COPY-engine stream.
- DStorage markers use the existing Vulkan timeline tracer as host markers.  The 64
  hardware timestamp capability bits are **not** reported as measured timestamps.
- `LUISA_VK_DSTORAGE_SCHEDULE` and `_DELAY_US` follow the same counted diagnostic rules.

### DirectX

- Slot/credit retirement is split from ordered head publication.  A later record whose
  GPU work is ready, whose stages are dispatched and whose jobs have retired can return
  credits while an earlier file write remains blocked.  Event values, callbacks, growth
  publication and queue retirement remain ordered; exactly-once flags prevent duplicate
  credits.
- `GetDeviceRemovedReason` is rate-limited; the `UINT64_MAX` removal sentinel remains
  immediate.  Frame history is pruned, and its defensive merge keeps minimum frame /
  maximum sequence.  Dropped/device-lost credits close the pool and wake submitters
  instead of hanging.
- The serial diagnostic forces one ring credit and one queue credit before recording, so
  the order is D2H(N) -> final host consumer(N) -> D2H(N+1).
- The new delay hook runs on the I/O worker: before actual metadata operations, or at the
  write/zero-fill completion dequeue.  It never sleeps on the publication coordinator;
  counters advance only after the worker actually slept.  The write injection is a
  completion-side delay, not a claim that `WriteFile` itself started late.
- Auxiliary bounce/zero-source and live assembled scratch are reported separately from
  the readback ring.  Coordinator inline memcpy/re-pitch and the 1 ms poll quantum remain
  visible follow-up costs.

## 2. Build and correctness evidence

A full incremental `xmake build` in the existing release configuration passed after the
last C++ change and before these final tests.  The existing Debug CMake tree also built
`benchmark_dstorage`, `test_dstorage_download` and `test_dstorage` successfully as a
compile/link check; no Debug timing is used.  Logs are in `baselines/phase07/logs/`.

| Test | DX | Vulkan | CUDA |
|---|---:|---:|---:|
| `test_dstorage_download` normal | 670 asserts | 419 | 302 |
| same, `--validation` | 670 | 419 | 301 |
| `test_dstorage` normal | 305 | 310 | 259 |
| same, `--validation` | 305 | 310 | 250 |
| `tutorial_12_dstorage` | pass, sparse executed | pass, capability skip | pass, capability skip |
| `test_resource_ref_count` | 363 | 363 | 348 |
| `test_copy` | 5 | 5 | pre-existing BC failure not rerun |
| `test_vk_sparse_runtime` | n/a | 2 | n/a |

The download fail-closed matrix remains DX 19 verified/0 N/A and Vulkan/CUDA 18/1.
The DX download-only/no-DLL mode passes 7 asserts.  Host-only suites pass:
`test_dstorage_public_api` 2099/21 tests, `test_dstorage_stream_option` 39/5 and
`test_dstorage_write_plan` 381/28.  The comparison tool self-test is 43/43.

The new tests cover counter progress and validity, flat allocations, serial multi-chunk
completion, worker-side counted delays, DX same-stream independence without a raw-memory
polling race, Vulkan same-stream callback synchronization, and CUDA four-window pinned
texture output.  The writable-file report is expected to be `HostStaged`; a read-only
handle remains non-native.

## 3. Fixed upload A/B and A/A null control

Protocol: 10 process-level pairs per backend, alternating order; 100 timed rounds and
5 warmups; 16 MiB payload, 16 fragments, 4 small files, 128 strict requests; warm NTFS;
Legacy upload; full verification; no cold-first on either historical path and no tracing
or queue sampling.  `upload/<backend>/legacy.json` declares every field absent from the
pre-07 51-column recordings.  Candidate rows have the phase-07 140-column schema.

`median_ms` is the historical upper median for even sample counts.  Ratios below are
candidate/baseline, so lower is better.  CI/MDD use 20,000 paired run-index bootstraps.

| Backend | Geomean ratio | 95% CI | MDD | Per-case result | Gate |
|---|---:|---:|---:|---|---|
| DX | 0.997452 (+0.25% faster) | [0.936561, 1.068861] | 6.63% | none >5%; one 3.52% investigate row | **INCONCLUSIVE** (MDD > 5%) |
| Vulkan | 0.994638 (+0.54% faster) | [0.964818, 1.031450] | 3.35% | none >5%; one 3.65% investigate row | pass |
| CUDA | 1.002567 (0.26% slower) | [0.993309, 1.021395] | 1.40% | none >3% | pass |

The explicit same-current-binary A/A null experiment (`aa_null/`) demonstrates why the
DX/Vulkan small cases need the MDD gate: DX null geomean 1.043702, MDD 5.20%, with eight
>5% flags; Vulkan null geomean 1.001017, MDD 3.11%, with one 5.65% flag; CUDA null
0.999068, MDD 0.31%, with none.  The null data were recorded with the same clean timing
path before the final report-only/tooling edits.  They are evidence of the environment's
noise floor, not a hidden waiver for a demonstrated backend regression.

DX/CUDA upload staging geometry is not fully reportable.  Their reports were generated
with `--allow-unverified-budgets`, and the resource gate remains unestablished.  Vulkan's
upload rows did not need that waiver.  No claim is based on encode-only time.

## 4. Same-route staged/reference experiment

Protocol for every backend: 10 pipelined + 10 serial runs, alternating order; 20 timed
rounds and 3 warmups; cold-first enabled; 16 MiB fixed output; 4 MiB chunks; requested
4 slots/4 operations/2 I/O workers; forced and reported `HostStaged`; frozen
`ref-ring-v2` with 4 slots and 4 MiB chunks; full replay verification.  Explicit maxima:
16 MiB readback, 72 MiB caller-visible pinned, 16 MiB device staging, 4 operations and
2 workers.  DX serial resolves to one slot/one operation by design.  No budget violation
occurred.  All staged and tuned-reference rows are gate-eligible; D2H/write-only rows are
component diagnostics.

`ratio` below is staged milliseconds/reference milliseconds.  Component ratio is staged
milliseconds / max(D2H-only, write-only milliseconds), i.e. against the slower component
(the minimum component throughput).

| Backend | 8.3 staged/reference | Pipelined/serial speed-up | Component ratio | Verdict |
|---|---:|---:|---:|---|
| DX | 1.0697 | 2.9415x | 1.2183 | **8.3 FAIL** (>1.05); 8.4 timestamp gate unestablished |
| Vulkan | 0.3059 | 1.3634x | 0.4093 | 8.3 pass; 8.4 timestamp gate unestablished |
| CUDA | 0.4741 | 1.2978x | 0.5128 | 8.3 pass; 8.4 timestamp gate unestablished |

The host-observed serial and component thresholds pass numerically on all three, but
none has valid GPU timestamps, so none is advertised as passing the complete real-overlap
gate.  DX's measured follow-up is the coordinator's 1 ms fence-poll quantum and inline
host work; its small absolute staged/reference differences vary with host scheduling.
No keep decision is based on the single best DX row.

## 5. Full matrix, delay and latency records

- `full_download/{dx,vk,cuda}.csv`: 13 verified rows each (9 backend destinations plus
  4 references), 140 columns, 20 rounds/3 warmups, 4 MiB growth quantum and 16 append
  reservations.  This exercises fresh replay of fixed/chunked/strict/grow/gap/append,
  owned/mutable-pin/raw hosts and all four references.  Every backend row is
  gate-eligible and within its declared budgets.
- `delay_final/{dx,vk,cuda}.csv`: per-row delay gate passes with 128 actual injections,
  33,554,432 D2H bytes and 33,554,432 file bytes, full verification and valid budgets.
  This proves the hook fired; it does not pretend that VK/CUDA same-stream HOL is solved.
- `latency_trace/{dx,vk,cuda}.csv` plus `*_stages.csv`: 1,600 strict request samples and
  511 trace records per backend.  DX p50/p95/p99 = 2.9946/3.0104/3.0224 ms; Vulkan =
  0.0379/0.0411/0.0491 ms; CUDA = 0.0274/0.0319/0.0398 ms.  These are tracing diagnostic
  rows, not clean performance-gate inputs.
- Expected failures in `delay_final/*native*.log` and `budget_violation.log`: forced
  native upload, forced native download and an intentionally too-small readback budget
  all exit nonzero.

Machine context (also used by the phase-06 archive): AMD Ryzen 9 7950X3D, NVIDIA GeForce
RTX 4080 SUPER, Windows 11 10.0.26320, NVIDIA driver 32.0.16.2147, CUDA driver/runtime
13050, NTFS temporary directory.  The final raw CSV label cells were left empty for
legacy-compatible pairing; this paragraph and the archived command/config manifests are
the sidecar provenance.  All cache comparisons are warm; `cold` is never inferred from a
new filename, and unproven coldness is reported as `unknown`.

## 6. Experiment log and follow-up

| Experiment | Result | Decision |
|---|---|---|
| Submitter-driven CUDA host stages -> bounded worker | Correct normal/validation suite; real serial diagnostic; verified pipeline | keep |
| VK submission under `_dl_mtx` -> claimed/unlocked submission | Correct normal/validation plus reentrant callback; no download counter work on uploads | keep |
| DX ordered-only credits -> early per-record host retirement | Same-stream delayed-file/raw credit progress and final bytes pass | keep |
| DX frame-level serial wait | Multiple copies could precede the wait | reject; use one-credit serial schedule |
| Initial reference with per-chunk synchronize | Not a tuned N-slot pipeline | reject; replace with ref-ring-v2 |
| Queue query in every default timed round | Measurable small-case distortion | reject; trace-only sampling |
| Extra cold-first in the historical upload gate | Changed the historical schedule | use explicit no-cold-first compatibility for A/B; retain cold-first elsewhere |
| DX 1 ms coordinator polling | Serial baseline shows millisecond quantization; competitive gate misses | retain correctness, follow up with event-driven readiness |
| VK/CUDA single publication worker | Same-stream delayed file can block later host progress | limitation retained, not an accepted no-bubble result |
| Native/cuFile tuning | SDK/header unavailable | no implementation or performance claim |

Remaining work is therefore specific: event-driven DX readiness and less coordinator
inline work; per-file/bounded writer parallelism with ordered publication on VK/CUDA;
capability-valid GPU timestamps and PIX/Nsight corroboration; complete upload/backend-
internal resource reporting; the full texture/mip/sparse performance matrix; and an
optional SDK-backed native implementation.  No ASan/TSan, compute-sanitizer, DRED/device-
removal, cross-vendor sparse or long-soak result is claimed in this phase.
