# Phase 06 — testing, benchmark harness and rollout evidence

Status: **committed phase-06 record** (commit `9a6d4e24e`). This document preserves the
implementation, tests, benchmark harness, tutorial and working-tree evidence at that
cutoff: what was added, how the pre-06 upload numbers stay comparable, which guarantees
the coverage proves, and what was *not* verified. Phase 07 subsequently extended the
counters and benchmark schema; see 07_performance_evidence.md for the current results
and explicitly unmet performance gates.

Scope note: phase 06 covers the test / benchmark / tutorial / documentation slice of the
download feature, the CUDA upload changes the same phase needed (`cuda_command_encoder.*`,
`extensions/cuda_dstorage.*`, the new `extensions/cuda_dstorage_upload_engine.h`) and the
validation fixes listed in section 9. There is **no** native cuFile route: this SDK ships no
`cufile.h`, so the cuFile wrapper reports itself unavailable and every forced-native request
stays fail-closed. No sanitizer or GPU-validation-tool run is claimed anywhere in this
document.

Every claim below is marked with its evidence class:

* **[executed]** — observed in this working tree with the command that is quoted.
* **[pending]** — not verified yet. Section 11 lists every one of them.

1. Files touched

| file | change |
|---|---|
| include/luisa/backends/ext/dstorage_ext_interface.h | documentation of the actual capability contract: `supports_upload_host_staged_io` is about the *route*, so CUDA (bounded positional-reader/H2D ring) advertises it although a `Legacy` stream still allocates the ring lazily; `effective_staging_buffer_size` is `0` until a lazy ring exists. |
| src/backends/cuda/cuda_command_encoder.{h,cpp} | routes every streaming (unmapped) file read and every uncompressed forced-`HostStaged` request through the bounded positional-reader/H2D ring instead of pageable staging + a stream-wide synchronization. |
| src/backends/cuda/extensions/cuda_dstorage.{h,cpp} | the ring and its host-side queue: bounded reader slots, pinned-H2D credits, lazy `Legacy` / eager forced-`HostStaged` allocation, bounded download-stage queue compaction, capability and stream-info reporting. |
| src/backends/cuda/extensions/cuda_dstorage_upload_engine.h | new: the upload engine behind the ring (reader slots, H2D credits, bounded queue). |
| src/backends/validation/device.cpp, stream.{h,cpp}, rw_resource.{h,cpp} | validation fixes: stream retirement in the resource histories, and per-frame strict/deferred usage so a legal DX sparse wrapper destruction is not diagnosed (section 9). |
| src/tests/benchmark/benchmark_dstorage.cpp | additive: opt-in download workloads, extended CSV metadata (requested route, per-file backend route report, stream geometry, final queue status), CLI. The 20 upload cases and their default path (15-column CSV) are unchanged. |
| src/tests/integration/runtime/test_dstorage_download.cpp | additive: `--validation` propagation, `--negative <case>` child mode, the fail-closed matrix driver with quoted executable paths and per-case/PID child logs, six new fatal cases, repeatable fixtures. |
| src/tests/integration/runtime/test_dstorage.cpp | additive: the CUDA lazy-ring / eager-`HostStaged` / one-page single-slot / sub-page rejection assertions. |
| tutorials/12_dstorage/main.cpp | new runnable tutorial (both directions, sparse with exact-size and padding checks). |
| tutorials/xmake.lua, tutorials/CMakeLists.txt | register the tutorial; tutorial count comment updated to 12. |
| src/tests/xmake.lua, src/tests/CMakeLists.txt | benchmark target comments/usage updated for the download direction, the new options and the CSV schemas. |
| dstorage_download_plan/baselines/README.md | **new**: archived commands, schema, metadata status and the multi-round protocol of the pre/post-06 baselines. |
| .agents/skills/lc_api/SKILL.md | DStorage section rewritten for the upload+download contract (fixed snippet, callback-vs-fatal direction rejection, CUDA forced-HostStaged restrictions, lazy ring reporting). |
| .agents/skills/test/SKILL.md | `--validation` is the explicit `create_device_from_ut` overload; `--negative` and the DX download-only switch are test knobs. |
| .agents/skills/xmake/SKILL.md | tutorial-target/CTest rule + DStorage run commands. |
| .agents/skills/debug/SKILL.md | `LUISA_*_DSTORAGE_*` backend controls (test-only switches removed), direction/route triage. |

Not touched: `07_performance_optimization.md`, the archived baseline CSV values.

2. Benchmark: CLI and diagnostics

[executed] The option list is unchanged in shape; three behaviours were fixed after review:

* `--download-file-io native` is **rejected outright**: the benchmark prints why and
  returns exit code 1 instead of silently measuring the `Auto` route under a `native`
  label (no backend of this SDK reports `supports_native_file_download`, so the forced
  `Native` stream could only be rejected by `create_stream()`).
* `--upload-mode host-staged` is prechecked only when the run actually creates an upload
  stream: `--direction download --upload-mode host-staged` no longer fails on a capability
  the run would never use.
* A malformed option value now reports the value that is *actually* kept
  (`"keeping \"<current value>\""`), instead of assuming the default is still in effect.

3. Benchmark: upload comparability protocol

1. The archived `baselines/pre06_{dx,vk,cuda}_upload.csv` files are **one-round smoke
   baselines** (`--rounds 1 --warmup 0 --large-mb 16 --frag-count 16 --small-files 4
   --strict-count 4`; see `baselines/README.md`). They prove the 20 upload cases still ran
   and verified, nothing more, and they carry no machine/driver/filesystem/route labels.
2. The real pre-change recordings are `baselines/pre06_{be}_upload_5rounds.csv`
   [executed]: they were captured by temporarily compiling the **pre-phase-06 harness**
   (`git show HEAD:src/tests/benchmark/benchmark_dstorage.cpp`) and restoring the current
   harness in a `finally` block, so the working tree ended with the current sources and the
   restoration was verified. Arguments: `--rounds 5 --warmup 1 --large-mb 16
   --frag-count 16 --small-files 4 --strict-count 4`.
3. `baselines/post06_{be}_upload_5rounds.csv` [executed] were captured with the identical
   commands, on the same machine, through the current harness.
4. [executed] All 20 case names, sources, request counts and request sizes are identical
   between the pre and post file of each backend (checked programmatically for dx, vk and
   cuda), and every row verified. The protocol therefore compares **identical workloads and
   identical bytes**, not a re-tuned case set.
5. A default run (`--direction upload`, `--upload-mode legacy`, no labels) still executes
   the same 20 cases and writes exactly the historical 15-column CSV:

       backend,case,source,pattern,requests,req_bytes,total_bytes,
       first_ms,min_ms,median_ms,mean_ms,max_ms,median_gbps,req_per_s,verified

   The only behavioural additions on that path are a `Clock` around the verification pass
   (reported in the extended CSV only) and the `if (want_upload)` guard, which is true by
   default.
6. **Equivalence statement.** What the recordings support is: *the upload path executes the
   same workloads and produces the same verified bytes, with timing changes inside the
   observed run-order and microbenchmark noise.* They do **not** support "all ranges
   overlap" and they are not a universal performance guarantee. The per-case post/pre
   median ratios in the archived 5-round files span about 0.66-1.00 on dx, 0.82-1.54 on vk
   and 0.91-1.13 on cuda; the large transfers stay at 0.98-1.02 on all three. The one
   apparent regression, vk `disk_frag_64k_unordered` at a post/pre median ratio of 1.54, is
   the smallest case in the table (tens of microseconds) and is **run-order noise**: the
   same pair measured again with the execution order reversed gave a ratio of 0.64, so the
   sign of the difference follows the order rather than the harness. Two extra interleaved
   repeats of the pair gave 1.12 and 1.23, and the pre-change harness alone varied by ~25%
   between two of its own repeats (0.755) - a ratio on that case is not attributable to the
   harness change in either direction.
7. Two additional vk interleaved repeats and one reversed-order A/B were run for exactly
   that reason. Their six raw CSVs and execution-order notes are archived unedited in
   `baselines/interleaved/`; the canonical 5-round pair per backend is in `baselines/`.
8. Runs that include downloads, a non-legacy upload route **or an explicit metadata label**
   append the metadata columns (below), so they are deliberately not byte-comparable with
   the pre-06 files.

4. Benchmark: download workloads

All workloads reuse the same deterministic device payload (`Buffer<uint8_t>`, the upload
pattern, `--large-mb`) and one Download stream.

| case | destination | verification |
|---|---|---|
| dl_file_fixed_whole | fixed view of a pre-sentineled file | payload exact; the 4 KiB guard after the view is still 0xA5; the file size is unchanged |
| dl_file_chunked_ordered | 16 MiB chunks at fixed file offsets | same |
| dl_file_fixed_strict | one 64 KiB request per submit + synchronize() | same |
| dl_file_grow_whole | create_file(path, 0) + copy_from(0, ...) | file size == payload; bytes exact |
| dl_file_grow_gap | 64 KiB prefix, then a positioned grow past EOF with a 64 KiB hole | prefix preserved; hole all zero; payload exact; final size prefix + gap + payload |
| dl_file_append | 4 append_from reservations | receipts complete(), offsets i*quarter, committed (i+1)*quarter; bytes exact |
| dl_host_owned | allocate_host_memory(..., Download) | payload exact; sentinel tail preserved |
| dl_host_raw | caller-owned void * (+ guard) | payload exact; sentinel tail preserved |

Skipped (logged, never faked): `dl_host_owned` when
`DStorageCapabilities::supports_host_allocation` is false (the zero-copy flag only
describes the fast path, so it no longer gates a destination the staged route can serve),
`dl_host_raw` when `supports_external_host_download` is false.

[executed] The deterministic checks are the point of the matrix, and all of them passed on
every backend: guard bytes after fixed views, zero-filled growth gaps and preserved
prefixes, append receipt offsets/states/committed size, and the final file size of every
growing case.

Measurement semantics (and limits)

* `first/min/median/mean/max` = end-to-end `submit + execute + wait` of one submitted
  batch (or of one request + `synchronize()` for the strict workload). Command recording is
  outside the measured interval, like the upload cases.
* `setup_ms` (destination creation/truncation, sentinel fill, command recording) and
  `verify_ms` (the byte-exact verification) are separate columns. `setup_ms = -1` marks the
  rows whose setup is **not measured**: the legacy upload rows keep the historical
  pre-recorded setup rather than paying a timed re-recording.
* No per-stage GPU-copy / file-I/O timing is reported: the public contract exposes no such
  counter. The public reports that do exist are exported as **values**:
  * `query_stream_info()` - direction, native registration and the effective
    ring/chunk/budget/queue geometry (`ul_staging_bytes`, `dl_ring_slots`,
    `dl_chunk_bytes`, `dl_staging_bytes`, `dl_queue_capacity`, `io_threads`);
  * `query_queue_status()` - one *final* backlog snapshot per case, sampled after the last
    timed round (`final_pending_requests`, `final_available_slots`,
    `final_pending_bytes`);
  * `query_file_info()` - only for a real disk-file source/destination, as a **per-file
    backend report**. It is *not* a per-stream report and it is never called on a pinned or
    owned host handle: those rows carry `n/a` plus an explicit note. The mode the run
    *requested* is recorded in its own columns
    (`requested_upload_file_io_mode` / `requested_download_file_io_mode`), because a stream
    that was asked for a forced route can still serve one file through another one.

5. Extended CSV columns (appended after `verified`)

51 columns in total: the 15 historical ones plus the following 36.

```
direction, destination, file_mode, host_mode, stream_type,
requested_upload_file_io_mode, requested_download_file_io_mode,
file_report_selected_upload_mode, file_report_selected_download_mode,
hardware_direct_upload, hardware_direct_download,
native_upload_stream_registered, native_download_stream_registered,
ul_staging_bytes, dl_ring_slots, dl_chunk_bytes, dl_staging_bytes, dl_queue_capacity, io_threads,
committed_bytes, reserved_bytes, growth_failed, route_limited_by_mapping_coherence,
upload_file_offset_alignment, download_file_offset_alignment,
download_file_size_alignment,
final_pending_requests, final_available_slots, final_pending_bytes,
machine, driver, filesystem, route_label, setup_ms, verify_ms, notes
```

[executed] `verified` reads `skip` in an extended run when `--no-verify` was given (`true`
would claim a check that never ran); the legacy 15-column layout keeps its historical
`true`, so an old recording still diffs cleanly.

`ul_staging_bytes` is the *actually allocated* upload staging ring, so it is `0` on a
download stream, and on a `Legacy` CUDA stream whose lazy ring does not exist yet. The
HostStaged recordings report what each staged upload route really pinned: `16777216`
(16 MiB) on every vk row, and `67108864` (64 MiB) on cuda for the disk rows. The cuda host
rows report `0` because only a positional file read initializes the lazy ring and those rows
never do one. The column reports the resolved value instead of the request, which is the
point of keeping it next to `effective_staging_buffer_size`.

Machine / driver / filesystem / route labels are caller supplied (`--machine` etc.);
nothing is auto-detected, so no machine-specific string is hardcoded. Commas in a label are
replaced by `;` so a label can never split a CSV row. The archived post-06 files carry
`Ryzen 9 7950X3D / RTX 4080 SUPER`, `32.0.16.2147 / CUDA 13050`, `NTFS` and a
direction/route label such as `both/legacy/auto` or `upload/host-staged/auto`.

6. Integration test: fail-closed child-process matrix

`test_dstorage_download <backend> [--validation]` spawns itself as
`"<exe>" <backend> [--validation] --negative <case>`, redirects the child log to a **unique**
temp file (`lc_dsd_dl_neg_<backend>_<case>_<val|raw>_<pid>.log`, removed by a scope guard on
every exit path) and requires a non-zero exit plus the documented diagnostic substring. The
child locates the current executable by absolute path (`GetModuleFileNameA` /
`/proc/self/exe`, falling back to `std::filesystem::absolute(argv[0])`); the executable is
**quoted on both platforms** and the whole line is additionally quoted on Windows (MSVC
`std::system` + `cmd /c` strip one outer pair, which would swallow the redirect).

| case | runs | expected diagnostic (substring) |
|---|---|---|
| read-on-download | both modes | on: `do not support function` · off: `a Download stream` |
| write-on-upload | both modes | on: `do not support function` · off: `DStorage write commands` / `Only DStorageReadCommand` / `submitted to an Upload stream` |
| unknown-direction | both modes | `cannot be created` |
| download-native-io | parent mode | `download Native file I/O requires` |
| download-hardware-direct | parent mode | `download_hardware_direct_io` |
| upload-native-io | parent mode | `upload Native file I/O requires` |
| upload-hardware-direct | parent mode | `require_hardware_direct_io on an upload stream requires` |
| upload-host-staged | parent mode (skipped where advertised) | `supports_upload_host_staged_io` |
| write-readonly-file | parent mode | `WriteOnly` |
| write-const-pinned | parent mode | `upload-only` |
| upload-download-only-memory | parent mode | `cannot be a MemorySource` |
| raw-destination-too-small | parent mode | `raw destination` |
| write-fixed-view-too-large | parent mode | `Size out of range` (frontend assert of a view past the committed size) |
| grow-pinned-range | parent mode | `Positioned growth applies only to OS files` (frontend assert) |
| append-receipt-offset-early | parent mode | `needs a reservation` (frontend assert) |
| append-receipt-committed-early | parent mode | `only valid after the append completed` (frontend assert) |

Notes:

* The three direction cases are the ones whose rejection the validation layer owns, so they
  run twice (flag forwarded / not forwarded). The forced-route and frontend-assert cases are
  decided before any layer is involved, so they run once in the parent's own mode.
* Only genuinely fatal and portable checks are asserted: `LUISA_ASSERT` is **not** compiled
  out in release builds, so the frontend-assert cases do not depend on the build mode, while
  recoverable/release-dependent behaviour (I/O failures, growth-failure poisoning) is
  deliberately *not* turned into an expected abort.
* Every child installs **no** error callback, and that is the point: `DStorageErrorCallback`
  is the opt-in that turns a recoverable request failure into a report. On DX a read
  submitted to a Download stream is reported through that path, i.e. recoverable *with* a
  callback and fail-loud *without* one - the child observes the latter.
* Fixture gates: a case is skipped (and logged) when this process cannot build its fixture -
  no Download/Upload stream, or a capability that makes the case inapplicable by definition.
  [executed] `dx`: 19 verified / 0 not applicable; `vk` and `cuda`: 18 verified / 1 not
  applicable (`upload-host-staged`, which both advertise). The matrix is gated on
  capabilities, not on the layer, so the same 19/0, 18/1, 18/1 is reported in the normal and
  in the `--validation` run.
* Cost: up to 19 child processes per backend, each creating a device. The matrix adds one
  expect per verified case.

7. Tutorial 12

`tutorials/12_dstorage/main.cpp` (registered in `tutorials/xmake.lua` and
`tutorials/CMakeLists.txt`, deliberately **not** CTest-registered because the offline
tutorial test backend defaults to `fallback`, which has no `DStorageExt`):

1. capability report, then a separate Upload and Download stream;
2. host pattern -> file -> device buffer (upload direction);
3. device buffer -> backend-owned Download host memory, and -> raw host memory with a guard
   region (**every** guard byte checked, not just the first);
4. fixed file view, growing file (`create_file(path, 0)` + `copy_from`), and two appends
   whose receipts are checked before/after the final `synchronize()`. Every writable
   `DStorageFile` is closed **before** the `std::ifstream` read of the same path (Windows
   refuses a second open of a file that is still open for writing);
5. the downloaded file is uploaded back into a second buffer (upload after the ordered
   download) and compared, plus the `query_file_info()` route report;
6. a capability-guarded sparse-tile download (**requires `supports_sparse_download` and
   `supports_sparse_texture`**): the exact packed size is checked against both public
   spellings of it (`sparse_layout().output_size_bytes()` and
   `required_destination_size_bytes()` == `tiles * tile_size_bytes`), the output file size is
   checked, and *all* padding (row tails, unused tile rows, the tail of the stride) is
   verified to be zero **before** any texel is decoded.

Deterministic 256 KiB payload, temporary directory removed by an RAII guard (every
`DStorageFile`/stream lives in an inner scope), no GUI, no exceptions, no test-framework
dependency.

8. Executed evidence

All numbers below come from the release working tree, after the final source change.

Build:

```bash
xmake build   # [executed] full incremental release build: ok, all targets
```

The tree was configured earlier in the phase; the final gate was a **full incremental**
`xmake build` in that configuration (not a fresh `-c` reconfigure). It passed after the last
source edit, so no later change is unbuilt.

`test_dstorage_download`:

| command | result |
|---|---|
| `xmake run test_dstorage_download dx` | [executed] **588** asserts, all passed; matrix 19 verified / 0 not applicable; the same command was repeated and gave 588 again |
| `xmake run test_dstorage_download vk` | [executed] **365** asserts, all passed; matrix 18 / 1 |
| `xmake run test_dstorage_download cuda` | [executed] **241** asserts, all passed; matrix 18 / 1 |
| `xmake run test_dstorage_download dx --validation` | [executed] **588** asserts, all passed |
| `xmake run test_dstorage_download vk --validation` | [executed] **365** asserts, all passed |
| `xmake run test_dstorage_download cuda --validation` | [executed] **240** asserts, all passed |
| `$env:LUISA_DX_DSTORAGE_DOWNLOAD_ONLY_NO_DLL='1'; xmake run test_dstorage_download dx` | [executed] **7** asserts, all passed; neither `dstorage.dll` nor `dstoragecore.dll` was loaded |

The validated CUDA count is one lower because a raw-backend compatibility probe (an upload
queued behind a download destination on the *same raw* CUDA stream) runs only without the
layer: the validation layer correctly applies the DStorage-only command allow-list there.
The opposite-direction custom commands still run in both modes through the child matrix.

`test_dstorage` (existing suite, re-run with the new assertions):

| command | result |
|---|---|
| `xmake run test_dstorage dx` | [executed] 305 asserts, all passed |
| `xmake run test_dstorage vk` | [executed] 310 asserts, all passed |
| `xmake run test_dstorage cuda` | [executed] 259 asserts, all passed |
| `xmake run test_dstorage dx --validation` | [executed] 305 asserts, all passed |
| `xmake run test_dstorage vk --validation` | [executed] 310 asserts, all passed |
| `xmake run test_dstorage cuda --validation` | [executed] 250 asserts, all passed |

The validated CUDA run is lower because it takes the validation layer's own raw-command
paths for a few checks (pre-existing), not because a phase-06 check is skipped. The new CUDA
assertions are the lazy zero-ring report before the first `Legacy` positional use, the eager
one-page `HostStaged` budget, the one-page single-slot stream that sustains a multi-MiB
transfer, and the sub-page explicit budget being rejected instead of rounded up.

Tutorial 12:

| command | result |
|---|---|
| `xmake run tutorial_12_dstorage dx` | [executed] every check passed; the sparse tile ran (128x128 texel, 64 KiB, grid 1x1) and every padding byte was zero |
| `xmake run tutorial_12_dstorage vk` | [executed] every check passed; sparse **capability-skipped** (`supports_sparse_download=true`, `supports_sparse_texture=false`) |
| `xmake run tutorial_12_dstorage cuda` | [executed] every check passed; sparse **capability-skipped** (`supports_sparse_download=false`) |

Benchmarks (release, `--rounds`/`--warmup` as noted):

| command | result |
|---|---|
| `--direction both` on **dx** | [executed] 28 cases (20 upload + 8 download), all verified, 51-column CSV (`baselines/post06_dx_both.csv`) |
| `--direction both` on **vk** | [executed] 28 cases, all verified (`post06_vk_both.csv`) |
| `--direction both` on **cuda** | [executed] 28 cases, all verified (`post06_cuda_both.csv`) |
| `--upload-mode host-staged` on **vk** | [executed] 20 cases, all verified (`post06_vk_upload_host_staged_5rounds.csv`), `ul_staging_bytes=16777216` |
| `--upload-mode host-staged` on **cuda** | [executed] 20 cases, all verified (`post06_cuda_upload_host_staged_5rounds.csv`), `ul_staging_bytes=67108864` on the disk rows |
| forced `--download-file-io host-staged` on dx/vk/cuda | [executed] 8 download cases each, all verified (`post06_{dx,vk,cuda}_download_host_staged.csv`) |
| `--direction download --download-file-io native` | [executed] warning + **exit code 1**, no CSV |
| `--direction download --upload-mode host-staged --no-verify` | [executed] 8 rows, `verified=skip`, the host-staged precheck did not fire |
| default `--direction upload --upload-mode legacy` | [executed] 20 rows, historical **15-column** CSV, all verified |

The upload and download totals, the guard/gap/receipt checks and the route labels of these
files are the evidence behind section 4; the same 20 upload case names, sources, requests and
sizes appear in every upload recording.

Host-only planner tests:

| command | result |
|---|---|
| `xmake run test_dstorage_public_api` | [executed] 2099 asserts / 21 cases, all passed |
| `xmake run test_dstorage_stream_option` | [executed] 39 asserts / 5 cases, all passed |
| `xmake run test_dstorage_write_plan` | [executed] 381 asserts / 28 cases, all passed |

Adjacent device suites run in the same tree (regression guard, not phase-06 coverage):

| command | result |
|---|---|
| `test_timeline_event` | [executed] dx 9, vk 7, cuda 9 asserts, all passed |
| `test_resource_ref_count` | [executed] all 10 cases: dx 363, vk 363, cuda 348 asserts, all passed |
| `test_copy` | [executed] dx and vk pass (5 each); **cuda fails** - see below |
| `test_vk_sparse_runtime` | [executed] 2 asserts / 1 case, all passed |

`test_copy cuda` fails in `cuArray3DCreate`, i.e. **before** any DStorage call, in the
pre-existing BC copy coverage. That configuration was not part of the earlier verified
matrix and no CUDA texture/download code changed in this phase. It is recorded as a residual
(not a phase-06 pass) rather than attributed to this work.

Fixture repeatability: the earlier one-off failure of the DX delayed-I/O row (a stale
`%TEMP%\lc_dx_async_io_delay*.bin` left by a previous run, because `create_file()` does not
zero an existing file) is fixed at the fixture: the row now writes poison bytes over the
reused file before it dispatches, so the "still pending" check no longer depends on
temp-file hygiene. No later `dx` run reproduced it.

9. Implementation and validation fixes in this phase

* **CUDA upload ring.** The staged positional-read path no longer falls back to a
  pageable-read + stream-synchronize loop: `cuda_dstorage_upload_engine.h` implements a
  bounded reader set with a pinned-H2D ring, and the per-stream stage queue compacts
  consumed entries so its backpressure path never grows without bound. A `Legacy`/`Auto`
  stream allocates the ring lazily on its first positional read
  (`effective_staging_buffer_size` stays `0` until then, which the new assertions pin),
  while a forced `HostStaged` stream creates it eagerly and fails closed if the requested
  budget cannot be honoured. A sub-page explicit budget is rejected, never rounded up; a
  one-page single-slot ring must still sustain a multi-MiB transfer.
* **Validation layer.** Three defects were fixed instead of being worked around:
  stale stream-history locking, stream-handle retirement on `destroy_stream()` (a recycled
  backend handle can no longer inherit the previous stream's unfinished frames), and
  **per-frame** strict/deferred usage (`RWInfo::strict_use` / `deferred_use` plus
  `mark_deferred_handle`) so that a legal DX sparse download whose frontend wrapper is
  destroyed early is not diagnosed, while a deferred use still cannot hide another pending
  strict use of the same resource in the same frame. These removed the three `--validation`
  aborts that an earlier draft of this document recorded.
* **Test fixtures and coverage.** Repeatable temp fixtures (above), the six new fatal
  child cases, and the tutorial/benchmark/negative-test additions in section 1.

10. Not possible through the current public contract

* Per-stage GPU copy / I/O / host-stage timings: there is no public counter, so the
  benchmark reports end-to-end plus separate setup/verification timings and the *value*
  reports above.
* Forcing a native or hardware-direct file route: no backend of this SDK reports
  `supports_native_file_upload` / `supports_native_file_download` /
  `*_hardware_direct_io`, so those requests can only be tested as rejections.
* A native cuFile route at all: `cufile.h` is not in this SDK, so the wrapper is
  unavailable by construction and no native route is advertised.
* A sparse download on CUDA: sparse resources are unavailable, so the request cannot even be
  constructed there.
* An "unknown command enum" case: the public command types are concrete classes and
  `custom_cmd_uuid()` is not overridable from a test.
* A read-access violation (read from a WriteOnly handle): the frontend and the validation
  layer implement no such check, so it is not asserted anywhere.

11. Residual unverified / not claimed

* **Sanitizers and GPU validation tools:** no ASan or TSan configuration, no
  `compute-sanitizer` (memcheck/racecheck/synccheck) run, no D3D12 debug layer / DRED /
  device-removal run, no PIX/Nsight capture. Correctness here rests on the functional
  suites above, not on those gates.
* **Cross-vendor / long-running:** sparse downloads were executed on one GPU family only
  (DX); there is no cross-vendor sparse coverage and no long-duration or soak stress.
  An explicit multithreaded destroy + concurrent dispatch stress was not written.
* **NVCOMP / compressed upload routing:** a forced-`HostStaged` upload with compression is
  reported as `Unsupported`, and nvCOMP is compiled out of this build, so the runtime
  decompression route remains unverified even though the rejection path is tested.
* **Pre-existing validation bookkeeping:** the concern about `Event` / raw `Stream *`
  bookkeeping in the validation layer was not fully redesigned. The current suites pass,
  but the design issue is inherited, not resolved.
* **`test_copy cuda`** (section 8): pre-existing `cuArray3DCreate` failure in BC copy
  coverage, outside this phase's changes.
