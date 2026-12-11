// Benchmark for the direct-storage extension
// (include/luisa/runtime/dstorage.h).
//
// What is measured
// ----------------
// Ten transfer patterns are replayed twice: once from a backing *file* on disk
// (`DStorageStreamOption{DStorageStreamSource::FileSource, ...}`) and once from
// *pinned host memory* (`MemorySource`), both ending in the very same GPU
// destination buffer. Every case moves byte-identical payloads, so the two
// columns differ only in the source path the backend takes (native
// DirectStorage file queue vs. memory queue / host staging).
//
// Patterns
//   large single ordered     one whole-file request (large_bytes, default 256 MiB)
//   large chunked ordered    16 MiB chunks, chunk i -> destination slot i
//   large chunked unordered  the same chunks, source order shuffled
//   frag 4k ordered          1024 back-to-back 4 KiB fragments
//   frag 4k unordered        1024 distinct 4 KiB pages spread over the whole file
//   frag 64k ordered         1024 back-to-back 64 KiB fragments
//   frag 64k unordered       1024 distinct 64 KiB blocks spread over the whole file
//   multifile 64k ordered    one 64 KiB request per file, files in order
//   multifile 64k unordered  one 64 KiB request per file, file order shuffled
//   frag 64k strict ordered  one 64 KiB request per *submission*, synchronizing
//                            after each one (per-request latency, no batching)
// The `unordered` variants scramble the *source* order only; the destination
// slots stay in submission order, so a correct implementation always reproduces
// the source data regardless of the permutation.
//
// Timing
// ------
// The command list is built *before* `Clock::tic()`, so the measured interval is
// "submit + execute + wait" and never command recording. For the strict case the
// pre-built vector of single-command lists is committed one at a time with a
// `synchronize()` in between, which is what a latency-bound caller does.
//
// Verification
// ------------
// Unless `--no-verify` is given, every case is replayed once after timing onto a
// destination buffer pre-filled with a 0xA5 sentinel, read back through a
// separate compute stream and compared byte for byte with the host-side source
// data. A mismatch is reported with the case, request index, byte offset and the
// expected/actual byte, and turns the process exit code into 1.
//
// Backend notes
// -------------
// * DirectStorage applies `DStorageStreamOption::staging_buffer_size`
//   process-globally, latched by the *first* `create_stream()` call, so both
//   streams are created with the very same `staging_bytes`.
// * `DSTORAGE_MAX_QUEUE_CAPACITY` is 8192, so `--frag-count` is clamped to
//   4096 to stay safely below the native queue capacity.
// * A `DStorageFile` (opened file or pinned memory range) must outlive every
//   read submitted from it: the whole benchmark lives in one explicit inner
//   scope whose exit destroys the files and streams *before* the temporary
//   directory is removed (Windows cannot delete open files).
//
// Measurement rules (phase 07)
// ----------------------------
// * Every case runs one explicit **cold-first** submission before its warmup.  It
//   is reported in its own `cold_first_ms` column and is excluded from
//   warmup/timed statistics, so it cannot skew min/median/mean.  `first_ms` keeps
//   its historical meaning: the first *warmup* submission (or the first timed one
//   when `--warmup 0`), i.e. exactly the value the pre-07 records carried.
// * `p50/p95/p99` use per-request samples on the strict cases (each
// `submit + synchronize()`) and per-round samples everywhere else.  A median is
// reported for every nonempty sample set, p95 needs >= 20 samples and p99 needs
// >= 100; an unsupported percentile is written as `-1`, and `latency_basis`
// names the sample source plus the percentiles the sample count really supports
// (`per-round:p50`, `per-request:p50+p95+p99`, `...:none`), never a guessed
// value.  A default `--rounds 5` run can therefore only report a p50 on the
// non-strict rows; p95/p99 need `--rounds 20` / `--rounds 100` (or the strict
// cases, which collect one sample per request).
//   Percentiles are **nearest rank**: `index = ceil(q * N) - 1` (zero based, clamped
// into range), the same definition the compare tool uses.  `median_ms` is the
// *upper* median of an even sample count (`samples[N/2]`), a deliberate historical
// choice: the compare tool's `statistics.median` averages the two middle values, so
// an even-N recording is a few percent different between the two tools.  The
// difference is a documented basis mismatch, never a hidden correction.
// * `encode_ms` times command recording only (it stays outside the timed
//   `submit + execute + wait` interval), so a recording cost can never be
//   mistaken for a transfer cost.
// * The queue backlog is sampled **around the commit**, i.e. right after
//   `list.commit()` and before the wait, and the maximum over all rounds
//   (including the cold-first one) is reported (`peak_pending_requests` /
//   `peak_pending_bytes` / `min_available_slots`).  `final_*` keeps the historical
//   post-sync snapshot.  Both are values, never durations; the extra sampler is a
// single status read and never a wait.  It is enabled only by `--trace-stages`:
// a driver/query call is not free, so the default performance path does no queue
// sampling at all, and such a row writes `queue_sampled = false` plus `n/a` in the
// three backlog cells - an unsampled queue is never presented as a measured empty
// one.  A `--trace-stages` row is flagged `diagnostic = true` and is never
// gate-eligible: an instrumented run is not a performance configuration.
//   request's own latency sample closed (between two requests), so the reported
//   per-request p50/p95/p99 never contains a harness status query; it can only
//   appear in that case's round total.  Because a strict request is followed by an
//   explicit `synchronize()`, that snapshot observes an empty queue: `peak_*` is
//   *not* a meaningful backlog for a strict row (its per-request samples are), while
//   `final_*` keeps its historical post-sync meaning.
// * Verification always runs on a **fresh replay after the timed rounds**: the
//   destination is reset to the sentinel (upload: the destination buffer window;
//   download: the whole destination file/allocation), the case is submitted once
//   more off the clock, and the bytes are compared.  A download append/grow case
//   is verified through the *replay's* receipts and per-round
//   `committed_before/committed_after` sizes, never through an earlier round's
//   receipts.
// * Upload verification also checks every byte the case must *not* write: the
//   gaps between requested ranges inside the payload window and the whole
//   destination tail past it must still be sentinel (`guard_bytes` / `guard_ok`).
//   The tail is checked in full (never a bounded window), because an overrun
//   anywhere later in the destination is exactly what the guard is for.
//
// Cache state, schedule and fault injection (phase 07)
// ---------------------------------------------------
// `--cache-mode warm` is the historical procedure and is labelled truthfully: the
// backing files are written immediately before timing, so the rows are
// page-cache-warm.  `--cache-mode bypass` requests uncached/direct I/O on the
// DStorage file handles and records the *effective* state from
// `query_file_info()` (`hardware-direct` only when the backend proves it, else
// `unproven`).  `--cache-mode cold` never claims coldness: without a proven
// eviction (privileged drop-cache) the effective state stays `unknown`, and the
// harness only reuses files that a *previous* process wrote.  A row with **no
// file handle at all** (a pinned host source, an owned/raw/pinned host
// destination) reports `cache_mode_effective = n/a` in every mode: it cannot have
// a page-cache state, so claiming `warm-page-cache` there would be fabricated.
//
// `--schedule serial` arms the backend diagnostic
// `LUISA_<BACKEND>_DSTORAGE_SCHEDULE=serial` exactly around `create_stream()` and
// restores the previous value afterwards; the effective schedule is read back
// from `query_stream_info()`.  A requested serial schedule is verified per
// *route*: every route that really produced a measured row has to report
// `serial`, and a `NotReported` report counts as *not honoured* there.  An
// upload-only run rejects `--schedule serial` outright, because no backend reports
// a schedule for an upload stream, so the serial baseline could never be proven.
// `--ring-slots 1` is never presented as a substitute for a serial schedule.
//
// `--delay-io-us N` arms `LUISA_<BACKEND>_DSTORAGE_DELAY_US=N` at stream creation
// only (there is no harness sleep).  The gate is **per row**: every selected
// *backend file-download* row has to show a positive `delay_injections` delta
// (read through the counter validity mask), so one direction's hook can never
// mask another's absence, and a run whose selection contains no backend
// file-download row rejects the option instead of gating nothing.
//
// Native effect (plan section 8): **not established, and this benchmark does not
// pretend otherwise.**  No backend reports `supports_native_file_upload` /
// `supports_native_file_download` today, so there is no native row; the upload
// counter snapshots are also unreported on all backends (`counters_reported =
// false`), so the harness cannot even run its contradiction check (a nonzero
// `d2h_bytes` on an upload row).  A zero counter column is therefore never a
// native-zero proof - `counter_d2h_bytes = 0` with an invalid mask means "not
// reported", not "proven zero".  `--upload-mode native` is refused up front.
//
// Frozen references (phase 07, download only)
// -------------------------------------------
// Two archived reference implementations of the same large contiguous
// device->file workload - plus two component diagnostics - run next to the
// backend's own download rows:
//
// `ref_simple_whole` (`ref-simple-v1`) is the ordinary `Buffer::copy_to(span)`
// device->host download - i.e. a `BufferDownloadCommand` on an ordinary compute
// stream, *not* the backend's `dl_stream` - followed by one `pwrite`-style
// positional write on a **harness-owned** file handle.  `ref_pinned_ring_whole`
// (`ref-ring-v2`) is a real N-slot pinned readback ring: N pinned slots, one
// ordinary compute stream per slot, so up to N device->host copies are genuinely
// in flight at once; a `CommandList` GPU-completion callback of each copy hands the
// chunk to the positional writer, and a slot is rewritten only after **both** its
// copy completed (its per-slot stream is the GPU credit) and its write retired (a
// per-slot completed-write target, `PositionalFileWriter::wait_tag_completed()`).
// There is no per-chunk `synchronize()`; the round ends with one GPU-completion
// wait plus the writer's queue drain.  `ref_d2h_only_whole` (`ref-d2h-only-v2`) is the same readback ring
// on its own slots without any file write and `ref_async_write_whole`
// (`ref-write-only-v1`) is the write ring without any GPU work; both are
// diagnostics with their slabs pre-filled outside the clock.
//
// Every write path uses the harness's own OS handle and never a backend-owned one
// (a writable DX `DStorageFile` handle is already associated with the download
// engine's completion port).  The final wait of a reference is the actual one:
// the GPU-completion wait plus the writer's queue drain (plus an OS flush only
// when `--flush` was requested), and only then does the sentinel verification
// run.  The reference version/settings are frozen in the CSV columns `reference`,
// `reference_slots` and `reference_chunk_bytes` (per *row*: a backend row carries
// `n/a`/`0`/`0`).
//
// Lifetime of a slot is owned, never borrowed: the ring callback captures a
// `shared_ptr` to its slot and hands the same owner to the writer job, so a
// bounded wait that gives up (`wait_tag_completed`, `RefRingCredits::wait_done`,
// each 120 s) fails the row *without* leaving a late callback or a running write
// on freed memory.  A failing row is a reported failure, never a use-after-free.
//
// A reference row is only emitted for `--cache-mode warm`: the reference writes
// through a plain OS handle (`CreateFileW`/`open`, no bypass flags), so under
// `bypass`/`cold` it would silently compare a page-cache-warm competitor against
// backend rows that requested direct I/O - exactly the mixed-cache comparison the
// plan forbids.  A non-warm run therefore *refuses* the rows (and fails when
// `--reference on` was requested explicitly).  Their rows carry
// `reference != n/a`, `counter_scope = n/a-reference` and `counters_reported =
// false` (the backend stream counters are not attributable to harness-owned work),
  // `encode_ms = -1` and a measured `setup_ms` (the sentinel reset), a committed size
  // read back from their own file and a reference-specific `budget_source` (only the
  // pinned semantic is evaluated; the backend semantics are `n/a-reference`), and the
  // two component diagnostics are additionally flagged `diagnostic = true` so they are
  // never mistaken for an end-to-end result.  A `--trace-stages` run flags *every* row
  // (references included) `diagnostic = true`: an instrumented run is not a performance
  // configuration.
//
// Download workloads (opt-in, phase 06)
// --------------------------------------
// `--direction download|both` adds device -> host workloads that reuse the very
// same deterministic device data as the upload cases (a `Buffer<uint8_t>` filled
// from the host pattern).  The upload cases (their names, operations and
// verification) are unchanged, and the default run is upload-only, so the
// archived pre-06 upload CSVs stay directly comparable.
//
//   dl_file_fixed_whole       one whole device range -> a fixed file view
//   dl_file_chunked_ordered   16 MiB chunks -> fixed file offsets
//   dl_file_fixed_strict      one 64 KiB request per submit + synchronize()
//   dl_file_grow_whole        whole device range grows a zero-length file
//   dl_file_grow_gap          positioned grow past EOF: prefix preserved,
//                             reserved gap zero, data exact, tail untouched
//   dl_file_append            4 append reservations + receipts, then the file
//   dl_host_owned             whole device range -> backend-owned Download memory
//   dl_host_raw               whole device range -> caller-owned raw host bytes
//
// Every workload is checked byte for byte after the run, including the bytes it
// must *not* touch: the fixed-file workloads pre-fill the file with a 0xA5
// sentinel and require the prefix/suffix guard to survive, the growing workloads
// require the untouched prefix and the zero-filled reservation gap, and the host
// workloads keep a sentinel tail past the destination range.  The append case
// additionally checks the receipt offsets/states and the committed size.
//
// Timing truthfulness
// -------------------
//   * `first/min/median/mean/max` are end-to-end (`submit + execute + wait`) of
//     one submitted batch, or of one request plus `synchronize()` for the strict
//     workload, exactly like the upload cases.  Command recording is outside the
//     measured interval.
// * `setup_ms` (destination creation, sentinel fill, command recording) and
// `verify_ms` (the byte-exact verification pass) are *separate* columns.
//   `setup_ms == -1` marks the legacy upload rows, whose setup is not timed.
//   * The public extension contract exposes no per-stage GPU-copy / file-I/O
//     timing, so this benchmark never reports one.  The reports that do exist are
//     exported as values, never as fabricated timings:
//       - `query_stream_info()`: direction, native registration and the effective
//         ring/chunk/budget/queue geometry of the stream;
//       - `query_queue_status()`: one *final* backlog snapshot per case, sampled
//         after the last timed round (pending requests / available slots / pending
//         bytes), i.e. the state a caller observes when it stops submitting;
//       - `query_file_info()`: the per-file route the backend selected.  It is read
//         only for a real disk-file source/destination, and it is a *per-file
//         backend report*, not a per-stream report: a stream that was asked for a
//         forced mode can still serve one file through another route, and this
//         contract has no "per-stream forced route" getter at all.  The requested
//         mode therefore has its own columns, and a pinned/owned host row is
//         explicitly `n/a` - a host range is not a file and is never passed to
//         `query_file_info()`.
//
// CSV
// ---
// CSV
// ---
// A default run keeps the historical 15-column *layout* so an archive can still be
// diffed column by column against `pre06_{dx,vk,cuda}_upload.csv`.  It is a schema
// statement only, **not** a measurement-schedule one: the default 15-column path also
// runs the new cold-first submission, so a default recording is not schedule-identical
// to a pre-06 one (`cold_first_ms` is simply not representable in 15 columns).  A
// *byte- and schedule*-compatible historical recording therefore needs the extended
// layout with `--no-cold-first` (which records `cold_first_enabled = false`); only the
// column set of a default recording is diffable against the pre-06 archives.  A run
// that includes download workloads, a non-default upload route, an explicit
// `--machine/--driver/--filesystem/--route-label` label, a phase-07 control,
// `--batch`, `--no-verify` or a case filter appends the metadata columns described
// in the header of the CSV itself: the *requested* workload/geometry knobs, the
// *requested* stream route, the per-file backend report, the stream geometry, the
// final queue status and the free-form labels.  In such a run `verified` reads
// `skip` when `--no-verify` was given, while the legacy layout keeps its
// historical `true` - which is why `--no-verify` alone now forces the extended
// layout instead of archiving a 15-column row that claims a verification.
// Every free-form cell (`notes` and the four labels) is CSV-quoted when it
// contains a comma, a quote or a line break, and every row is checked against the
// header's field count before it is written: an unquoted comma can never silently
// shift the columns of the rows that follow it.
// `guard_ok` reads `ok`/`fail`, `n/a` when the row has no guard byte to check (the
// D2H-only reference) and `skip` when verification was disabled - `true` is never
// written for a guard that was not actually checked.  A *failed* reference guard
// reads `fail`, never `n/a`: the frozen references always have a guard.
// Counter columns are **per-case deltas** on both directions: `query_stream_info()`
// is sampled before the cold-first submission of the case and again after its last
// timed round (never after the off-clock verification replay), and the difference is
// what the row exports.  The delta therefore includes the cold-first round and every
// warmup round - it is case-scoped, not timed-only - and `counter_scope` says so.
// The `peak_*` counters are the exception and are named `counter_stream_peak_*`: they
// are the stream's high-water marks since creation and subtracting them would be
// meaningless, so a row reports the stream-lifetime peak and `counter_peak_scope`
// says `stream-lifetime` (that peak may come from an earlier case).  A zero counter is
// only a measurement when its `DStorageCounterField` bit is set in
// `counter_validity_mask` and `counters_reported` is true; every counter-based gate in
// this file checks that bit first.
// The queue-backlog cells (`peak_pending_requests`, `peak_pending_bytes`,
// `min_available_slots`) are only sampled on the `--trace-stages` path.  A row that did
// not sample writes `queue_sampled = false` and `n/a` in all three cells instead of a
// fabricated empty queue.
// The resource budgets append their own block of columns to the extended layout:
// the five requested controls (`budget_*_req_*`, `0` = derive), the six effective
// maxima (`budget_readback_effective_bytes`, `budget_device_staging_effective_bytes`,
// `budget_pinned_effective_bytes`, `budget_slots_effective`,
// `budget_operation_depth_effective`, `budget_workers_effective`), the harness's own
// pinned accounting (`budget_harness_pinned_peak_bytes`), and the per-row verdict
// (`budget_source`, `budget_enforced_by`, `budget_status`, `budget_ok`).  See the
// "Resource budgets" section above for the derivation order and for exactly which
// evidence enforces which maximum.  `budget_harness_pinned_peak_bytes` is the sum of
// the *actual* `size_bytes()` of every live harness/reference allocation at the time
// the row was evaluated: a run-lifetime high-water mark (so never row-local) and a
// lower bound of the host memory this run pinned - a backend-internal fallback copy is
// invisible to the harness.  It is not an exact full-process pinned bound.
// "Resource budgets" section above for the derivation order and for exactly which
// evidence enforces which maximum.
//
// Resource budgets (phase 07 acceptance)
// -------------------------------------
// A "bounded" claim is only worth something when the run declares the bound *before*
// it measures and then proves it held.  Every run therefore declares six effective
// maxima - backend readback, backend device staging, harness/reference pinned memory,
// ring slot count, operation depth and worker count - and enforces each of them per
// case, from the requested controls plus the effective stream geometry, **before any
// workload runs** (a peak observed after the fact is never used to derive a budget:
// that would be circular).
//
//   --budget-readback-mb N        readback ring budget, MiB      (0 = derive)
//   --budget-device-staging-mb N  device staging budget, MiB    (0 = derive)
//   --budget-pinned-mb N          harness/reference pinned, MiB (0 = derive)
//   --budget-operation-depth N    outstanding operations        (0 = derive)
//   --budget-workers N            worker threads                (0 = derive)
//
// Derivation order per semantic (recorded in `budget_source`):
//   readback       --budget-readback-mb  >  --download-staging-mb / reported
//                  `effective_download_staging_buffer_size`
//   device staging --budget-device-staging-mb  >  --download-staging-mb (download
//                  route) / --staging-mb (upload route) / reported effective size
//   pinned         --budget-pinned-mb  >  the harness's own requested geometry
//                  (pinned upload fixtures + download destinations + reference slots)
//   slots          --ring-slots  /  reported `effective_download_ring_slots`
//   depth          --budget-operation-depth  >  --download-queue-capacity / reported
//                  `effective_download_queue_capacity`  >  slots
//   workers        --budget-workers  >  --io-threads / reported `effective_io_threads`
//
// An **explicit** `--budget-*` value is the caller asserting a maximum, so it is
// enforced strictly.  A **derived** default is `max(requested control, reported
// effective geometry)`, because the contract says a staging/capacity/thread request
// "resolves to" what the backend reports (VK always fits at least two ring slots into
// a staging budget, CUDA sizes its arena from it): declaring less than the backend
// itself reported before the workloads would flag a legitimate resolution as a
// violation.  `budget_source` names which of the two a row used
// (`requested` vs `derived:max(request,geometry)`), so the distinction is never lost.
//
// Important limitation of a *derived* maximum, stated here so no reader mistakes the
// `budget_ok = true` of a default run for an independently chosen bound: a derived
// maximum is a **self-consistency envelope**.  It is the larger of the request and the
// geometry the backend reported before the workloads, and it is then enforced against
// exactly that geometry, so it cannot fail unless the backend changes its geometry
// mid-run - which is precisely the (useful, but weak) property it does prove.  Only an
// explicit `--budget-*` value is a bound the harness chose independently of what it
// later observes.
//
// Enforcement, per case, and what each semantic is really compared against:
//   * readback, operation depth: the validity-masked stream peak of the row
//     (`counter_stream_peak_readback_bytes` / `counter_stream_peak_operation_depth`).
//     A peak is a high-water mark since stream creation, so "peak <= budget" is the
//     lifetime bound the row can honestly claim.  An unreported peak is *not* a zero
//     and cannot be enforced: the row says `unverified` and is not gate-eligible.
//   * device staging, slot count, worker count: the **actual effective geometry** the
//     stream reports for the measured route (`dl_staging_bytes` / `ul_staging_bytes`,
//     `dl_ring_slots`, `io_threads`).  A reported `0` in these fields means "the
//     backend does not report its geometry" (the public contract documents
//     `effective_io_threads = 0` as "not reported / worker-free path" and
//     `effective_staging_buffer_size = 0` as "does not report it / not created yet"),
//     so it is *not* a measured zero: the row reports `unverified` and is not
//     gate-eligible.  Only a genuinely known zero (a harness-owned row that allocates
//     nothing) passes as `ok-zero`.
//   * pinned: the harness's own accounting only (`budget_harness_pinned_peak_bytes`).
//     It is the sum of the **actual** `size_bytes()` of every live harness/reference
//     allocation (a backend may round an `allocate_host_memory()` request up, and the
//     account follows the reported size, not the request), and it is a *run-lifetime
//     high-water mark*: the row that reports it may be naming an earlier fixture, so
//     it is never row-local.  It is also a *lower* bound of the host memory this run
//     really pinned - a backend-internal fallback (for example a staging copy taken
//     because a pinned range is not aligned well enough for the zero-copy import
//     path) is invisible to it.  It is not an exact full-process pinned bound.
//     The backend's `counter_stream_peak_pinned_bytes` stays a *descriptive* column
//     and is never compared against a budget, because that counter means different
//     things in different backends (auxiliary bounce/zero-source staging on DX,
//     pinned staging on CUDA, publication buffers on VK).  A budget that compares it
//     to ring geometry would be a fictional bound, which this benchmark refuses.
//
// A case that exceeds a declared maximum sets `counter_anomaly = true` (the row stays
// visible, is never `gate_eligible`) and fails the run.  A declared maximum that
// cannot be enforced honestly on the measured route is not quietly assumed to hold:
// the row reports `budget_status = <semantic>=unverified` and is not gate-eligible
// either - the harness fails the *eligibility*, never the physics.  `budget_status`,
// `budget_source` and `budget_enforced_by` record exactly which semantic was verified
// against what, so a reader can never mistake a descriptive number for a bound.
//
// Reading the columns:
//   * `<semantic>=requested`     - an explicit `--budget-*` value, enforced strictly;
//   * `<semantic>=derived:...`   - the derived default (`max(request, geometry)`);
//   * `<semantic>=unavailable`   - a maximum the run wanted to declare but could not
//                                  derive; such a row is never gate-eligible;
//   * `<semantic>=n/a-<route>`   - this route makes no bounded claim about that
//                                  resource (the upload route has no readback ring and
//                                  no counter instrumentation); its `*_effective` cell
//                                  is `0` **by construction** and must not be read as a
//                                  zero-sized budget.
// `budget_status = ok` means every applicable semantic was enforced and held;
// anything else names the semantic that failed and why.
//
// Usage
// -----
// benchmark_dstorage <backend:cuda|dx|vk> [options]
//   --rounds N        timed iterations per case      (default: 5)
//   --warmup N        warmup iterations per case     (default: 1)
//   --large-mb N      backing file/buffer size, MiB  (default: 256, >= 16, % 16 == 0)
//   --staging-mb N    staging buffer size, MiB       (default: 64)
//   --frag-count N    fragments for the sub-view tests (default: 1024, max: 4096)
//   --small-files N   separate 64 KiB files/buffers  (default: 256, max: 2048)
//   --strict-count N  64 KiB requests for the strict tests (default: 128, max: 1024)
//   --dir PATH        temp directory (default: temp_directory_path()/luisa_dstorage_bench)
//   --keep-files      keep the temporary files on exit
//   --no-verify       skip the GPU readback verification
//   --csv PATH        write the results as CSV
//   --batch           record one DStorageReadBatchCommand per upload case, and one
//                     DStorageWriteBatchBuilder command per (non-strict) download
//                     workload; the strict workload always stays one request per
//                     submission
//   --batch-unordered same, flagged UnorderedDestinations
//   --direction D     upload | download | both                (default: upload)
//   --download        alias of --direction both
//   --upload-mode M   auto | host-staged | native  upload file route (default: auto);
//                         `auto` requests `DStorageUploadFileIOMode::Auto`, i.e. the backend's
//                         own upload policy; `native` is refused when the backend does not
//                         report `supports_native_file_upload`
//   --download-file-io M  auto | host-staged  download file route (default: auto);
//                         `native` is refused with exit code 1 because no backend reports
//                         `DStorageCapabilities::supports_native_file_download`
//   --download-guard-mb N trailing guard bytes of the host workloads (default: 4)
//   --machine LABEL   free-form machine label recorded in the CSV (default: "")
//   --driver LABEL    free-form driver/OS label recorded in the CSV (default: "")
//   --filesystem LABEL free-form filesystem label (default: "")
//   --route-label L   free-form route label, e.g. "local-nvme" (default: "")
//
// Phase 07 options
// ----------------
//   --download-staging-mb N    download readback budget in MiB (0 = backend default)
//   --download-queue-capacity N bound on outstanding download operations
//   --chunk-kb N               target download chunk size in KiB (0 = backend default)
//   --ring-slots N             bounded download readback/I/O ring slots
//   --io-threads N             DStorageConfig::io_threads, configured before the
//                              first stream (fixed for the process)
//   --cache-mode warm|bypass|cold  cache state of the DStorage file handles
//   --schedule pipelined|serial    backend diagnostic schedule, armed around
//                              create_stream() through
//                              LUISA_<BACKEND>_DSTORAGE_SCHEDULE; verified per
//                              measured route (`not-reported` there = failed gate,
//                              and an upload-only run rejects `serial`)
//   --case NAME                exact case-name filter (repeatable)
//   --only NAME[,NAME...]      exact case-name allowlist (comma separated)
//   --growth-quantum-mb N      growth_quantum_bytes of created/opened files
//   --append-count N           append reservations of the append workload
//   --flush                    flush-on-completion for download writes
//   --delay-io-us N            backend delay injection armed at stream creation
//                              (LUISA_<BACKEND>_DSTORAGE_DELAY_US); gated per
//                              selected backend file-download row, and rejected
//                              when the selection has no such row
//   --trace-stages             collect the host/fence stage trace
//   --trace-csv PATH           write the stage trace as CSV
//   --reference on|off         frozen reference rows for the download direction
//                              (default: on when a download stream is created;
//                              only emitted for --cache-mode warm)
//   --reference-slots N        pinned ring slots of the reference (default: 4)
//   --reference-chunk-kb N     chunk size of the reference (default: 16384)
//   --budget-readback-mb N     declared readback budget, MiB (0 = derive)
//   --budget-device-staging-mb N declared device staging budget, MiB (0 = derive)
//   --budget-pinned-mb N       declared harness/reference pinned budget, MiB
//                              (0 = derive from the run's own geometry)
//   --budget-operation-depth N declared outstanding-operation maximum (0 = derive)
//   --budget-workers N         declared worker-thread maximum (0 = derive)
//
// Examples:
//   xmake run benchmark_dstorage dx
//   xmake run benchmark_dstorage vk --rounds 10 --frag-count 2048 --csv dst.csv
//   xmake run benchmark_dstorage cuda --large-mb 512 --staging-mb 32
//   xmake run benchmark_dstorage dx --direction both --csv dst_dl.csv
//   xmake run benchmark_dstorage vk --direction download --download-file-io host-staged
//   xmake run benchmark_dstorage dx --upload-mode auto --machine ryzen9 --driver "536.99"

#include "ut/ut.hpp"// boost.ut cfg used by test_device.h
#include "test_device.h"
#include "dstorage_bench_support.h"

#include <luisa/runtime/dstorage.h>
#include <luisa/core/clock.h>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace luisa;
using namespace luisa::compute;

namespace {

constexpr size_t kMiB = 1024ull * 1024ull;
constexpr size_t kFragment4K = 4ull * 1024ull;
constexpr size_t kFragment64K = 64ull * 1024ull;
constexpr size_t kLargeChunk = 16ull * kMiB;
/// Hard clamps applied to the request counts below: `DSTORAGE_MAX_QUEUE_CAPACITY`
/// is 0x2000 (8192), the native DirectStorage queue capacity, so a single
/// submitted batch of requests must stay well below it.
constexpr size_t kMaxFragmentCount = 4096ull;
constexpr size_t kMaxSmallFiles = 2048ull;
constexpr size_t kMaxStrictCount = 1024ull;
constexpr size_t kMinLargeMb = 16ull;
/// Sentinel byte a destination range is pre-filled with before verification.
constexpr uint8_t kSentinel = 0xA5u;
/// Default trailing guard of the raw/owned host download destinations.
constexpr size_t kDefaultDownloadGuardMb = 4u;
/// Trailing guard of the fixed-file download workloads: bytes *after* the view a
/// fixed write must never touch.  (The prefix side of a fixed write is guarded by
/// the sentinel the whole file is pre-filled with, not by a separate constant.)
constexpr size_t kFileGuard = 4096u;
/// Size of the hole the positioned grow reserves past EOF; it has to read as zeros.
constexpr size_t kGapBytes = 64ull * 1024ull;
/// Existing prefix of the positioned-grow file, which the grow must preserve.
constexpr size_t kGapPrefixBytes = 64ull * 1024ull;
/// Default number of append reservations of the append workload.
constexpr size_t kDefaultAppendCount = 4u;
/// Default slot count / chunk size of the frozen pinned-ring reference.
constexpr size_t kDefaultReferenceSlots = 4u;
constexpr size_t kDefaultReferenceChunkKb = 16384u;

/// Transfer direction selected on the command line.
enum class Direction : uint8_t {
    Upload,
    Download,
    Both
};

/// Upload file route (`DStorageUploadFileIOMode`).  `Auto` is the default: it asks
/// the backend for its own upload policy instead of forcing a route.
enum class UploadMode : uint8_t {
    Auto,
    HostStaged,
    Native
};

/// Download file route (`DStorageFileIOMode`).
enum class DownloadFileIOModeSelect : uint8_t {
    Auto,
    HostStaged
};

/// Requested OS-cache state of the DStorage file handles (`--cache-mode`).
enum class CacheMode : uint8_t {
    /// The historical procedure: the backing files are written immediately before
    /// timing, so the rows are page-cache-warm and say so.
    Warm,
    /// Request uncached/direct I/O on the file handles; the *effective* state is
    /// read back from `query_file_info()` and stays `unproven` when the backend
    /// cannot prove hardware-direct I/O.
    Bypass,
    /// Requires files that a previous process wrote (no rewrite in this run) plus a
    /// proven eviction.  The harness cannot evict the OS cache, so the effective
    /// state is always labelled `unknown` - never `cold`.
    Cold
};

/// Requested backend diagnostic schedule (`--schedule`).
enum class ScheduleMode : uint8_t {
    /// Leave the backend default (and any inherited environment variable) alone.
    Default,
    Pipelined,
    Serial
};

/// Peak backlog of one stream, sampled around the commit of every submission.
struct QueuePeak {
    uint32_t pending_requests{0u};
    uint64_t pending_bytes{0u};
    uint32_t min_available_slots{0xffffffffu};
    bool sampled{false};

    void sample(DStorageQueueStatus const &status) noexcept {
        sampled = true;
        pending_requests = std::max(pending_requests, status.pending_requests);
        pending_bytes = std::max(pending_bytes, status.pending_bytes);
        min_available_slots = std::min(min_available_slots, status.available_slots);
    }
};

/// What one verification pass checked.
struct VerifyOutcome {
    bool ok{true};
    /// Number of non-requested bytes that were confirmed to be untouched.
    size_t guard_bytes{0u};
    bool guard_ok{true};
};

/// Timings of one submission of one case.
struct RunSample {
    double total_ms{0.0};
    double encode_ms{0.0};
    /// Host-observed split of the timed interval: the `commit()` call and the
    /// blocking `synchronize()` that follows it.  Both are host markers, never GPU
    /// timestamps.
    double submit_ms{0.0};
    double wait_ms{0.0};
    /// Start of the submission on the trace's steady-clock epoch (microseconds).
    double start_us{0.0};
    /// Per-request latencies of a strict case (empty otherwise).
    std::vector<double> request_ms;
};

struct Options {
    size_t rounds{5u};
    size_t warmup{1u};
    size_t large_mb{256u};
    size_t staging_mb{64u};
    size_t frag_count{1024u};
    size_t small_files{256u};
    size_t strict_count{128u};
    std::filesystem::path dir{};
    bool keep_files{false};
    bool verify{true};
    /// `--batch`: record one `DStorageReadBatchCommand` per case instead of one
    /// `DStorageReadCommand` per request (the phase-1 batched read path).
    bool batch{false};
    /// `--batch-unordered`: also flag the batch with
    /// `DStorageBatchFlags::UnorderedDestinations`.  Every benchmark case writes
    /// pairwise disjoint destination ranges, which is exactly what the flag allows.
    bool batch_unordered{false};
    std::string csv_path{};
    /// ---- phase 06: download / route selection --------------------------
    Direction direction{Direction::Upload};
    UploadMode upload_mode{UploadMode::Auto};
    DownloadFileIOModeSelect download_file_io{DownloadFileIOModeSelect::Auto};
    size_t download_guard_mb{kDefaultDownloadGuardMb};
    /// Free-form environment labels recorded in the extended CSV.  They are
    /// deliberately *caller supplied*: the benchmark never guesses a machine,
    /// driver or filesystem name, so a recording is only as specific as the
    /// command line that produced it.
    std::string machine{};
    std::string driver{};
    std::string filesystem{};
    std::string route_label{};
    /// ---- phase 07: measurement and pipeline controls ---------------------
    /// Download stream geometry; 0 keeps the backend default in every case, so a
    /// default run keeps measuring the very same configuration as before.
    size_t download_staging_mb{0u};
    size_t download_queue_capacity{0u};
    size_t chunk_kb{0u};
    size_t ring_slots{0u};
    /// `--io-threads`: applied through `configure()` *before* the first stream is
    /// created; 0 = backend default (`io_threads_set == false`).
    bool io_threads_set{false};
    size_t io_threads{0u};
    CacheMode cache_mode{CacheMode::Warm};
    ScheduleMode schedule{ScheduleMode::Default};
    size_t growth_quantum_mb{0u};
    size_t append_count{kDefaultAppendCount};
    bool flush{false};
    bool delay_io_us_set{false};
    size_t delay_io_us{0u};
    bool trace_stages{false};
    /// `--no-cold-first` disables the separate pre-warmup submission.  The default
    /// 15-column layout is only a *schema* compatibility with the pre-06 archives: the
    /// default path still runs the cold-first submission, so a byte- and
    /// schedule-compatible historical recording needs the extended layout **and**
    /// `--no-cold-first` (which records `cold_first_enabled = false`).
    bool cold_first{true};
    std::string trace_csv_path{};
    /// Tri-state: -1 = auto (on when a download stream is created), 0 = off, 1 = on.
    int reference{-1};
    size_t reference_slots{kDefaultReferenceSlots};
    size_t reference_chunk_kb{kDefaultReferenceChunkKb};
    /// Exact case-name filters (`--case` / `--only`).  Empty = no filter.  A name
    /// that matches no case of the run is a visible error, never a silent no-op.
    std::vector<std::string> case_filters{};
    /// ---- phase 07 acceptance: declared resource budgets -------------------
    /// `0` means "derive the effective default from the requested configuration and
    /// the effective stream geometry *before* the workloads run" (see the
    /// "Resource budgets" section at the top of this file).  The derived value is
    /// recorded in the CSV and printed in the banner, so a run never relies on an
    /// undeclared maximum.
    size_t budget_readback_mb{0u};
    size_t budget_device_staging_mb{0u};
    size_t budget_pinned_mb{0u};
    size_t budget_operation_depth{0u};
    size_t budget_workers{0u};
};

/// One read request: `size` bytes from `src_offset` of source `file_index` into
/// `dst_offset` of the GPU destination buffer. `file_index` is 0 for the
/// single-source cases (the big file / pinned big buffer) and the small
/// file/buffer index for the multi-file cases.
struct ReadOp {
    size_t file_index;
    size_t src_offset;
    size_t dst_offset;
    size_t size;
};

enum class CaseSource : uint8_t {
    Disk,
    Host
};

struct Case {
    luisa::string name;
    luisa::string pattern;
    CaseSource source{CaseSource::Disk};
    luisa::vector<ReadOp> ops;
    size_t total_bytes{0u};
    size_t request_bytes{0u};
    bool multi{false};
    bool strict{false};
};

/// Declared resource maxima of one route, plus the per-row outcome of enforcing them.
///
/// The `*_req_*` fields are the `--budget-*` controls exactly as requested (`0` means
/// "derive"), the remaining numbers are the **effective** maxima this run really
/// declares.  They are derived once per route, from the requested configuration and
/// the effective stream geometry, *before* the workloads run - never from a peak that
/// was observed afterwards.
struct BudgetCells {
    // ---- requested (0 = derive) -----------------------------------------
    size_t readback_req_mb{0u};
    size_t device_staging_req_mb{0u};
    size_t pinned_req_mb{0u};
    size_t operation_depth_req{0u};
    size_t workers_req{0u};
    // ---- effective maxima (bytes / counts) ------------------------------
    size_t readback_bytes{0u};
    size_t device_staging_bytes{0u};
    /// Maximum harness/reference-owned pinned bytes (never a backend counter).
    size_t pinned_bytes{0u};
    size_t slots{0u};
    size_t operation_depth{0u};
    size_t workers{0u};
    /// Pinned bytes this run really asked for at the time the row was evaluated
    /// (`dstorage_bench::PinnedAccount`): the sum of the **actual** `size_bytes()` of
    /// every live harness/reference allocation, a run-lifetime high-water mark.  It is
    /// an upper bound of any single row's live sum (never row-local) and a *lower*
    /// bound of the host memory the process really pinned (a backend-internal fallback
    /// copy is invisible to the harness) - not an exact full-process pinned bound.
    size_t harness_pinned_peak_bytes{0u};
    // ---- provenance and per-row enforcement outcome ----------------------
    /// `semantic=source;...` - where each effective maximum came from
    /// (`requested` / `derived:request` / `derived:geometry` / `n/a-<route>`).
    luisa::string source{};
    /// `semantic=evidence;...` - what each semantic is enforced against, and which
    /// counters stay descriptive on purpose.
    luisa::string enforced_by{};
    /// `ok` or the failing semantics (`readback=violated(1>2)`, `workers=unverified`).
    luisa::string status{"ok"};
    /// False when a declared maximum was violated or could not be verified; such a
    /// row is never gate-eligible.
    bool ok{true};
};

struct CaseResult {
    luisa::string name;
    luisa::string source;
    luisa::string pattern;
    size_t requests{0u};
    size_t request_bytes{0u};
    size_t total_bytes{0u};
    double first_ms{0.0};
    double min_ms{0.0};
    double median_ms{0.0};
    double mean_ms{0.0};
    double max_ms{0.0};
    double gbps{0.0};
    double requests_per_s{0.0};
    bool verified{true};
    // ---- extended (phase 06) CSV metadata -------------------------------
    // Every value below is a *report*, never an estimate: the route fields come
    // from `Device::query_dstorage_file_info()` / `DStorageStream::query_info()`, the geometry
    // fields from the capability/stream report, and the two timings are measured
    // around the phases they name.
    luisa::string direction{"upload"};   // upload | download
    luisa::string destination{"device-buffer"};// device-buffer | file-fixed | file-grow | file-append | host-owned | host-raw
    luisa::string file_mode{"read"};     // read | fixed | grow | append | host
    luisa::string host_mode{"none"};     // none | pinned | owned | raw
    luisa::string stream_type{"Upload"}; // Upload | Download (or "not reported")
    /// Route the *stream was asked for* on the command line.  Kept next to the
    /// per-file report below so the two are never confused: a backend may select a
    /// different route per file, and the public contract exposes no per-stream
    /// "forced route" getter at all.
    luisa::string requested_upload_mode{"Auto"};
    luisa::string requested_download_mode{"Auto"};
    /// **Per-file/backend report** from `query_file_info()`, i.e. the route the
    /// backend selected for that `DStorageFile`.  `n/a` when the case has no file
    /// handle at all (a pinned/owned host source or destination): there is no file
    /// route to report, and probing a pinned handle would invent one.
    luisa::string selected_upload_mode{"n/a"};
    luisa::string selected_download_mode{"n/a"};
    bool hardware_direct_upload{false};
    bool hardware_direct_download{false};
    bool native_download_stream{false};
    bool native_upload_stream{false};
    size_t ul_staging_bytes{0u};
    uint32_t dl_ring_slots{0u};
    uint32_t dl_queue_capacity{0u};
    size_t dl_chunk_bytes{0u};
    size_t dl_staging_bytes{0u};
    uint32_t io_threads{0u};
    size_t committed_bytes{0u};
    size_t reserved_bytes{0u};
    bool growth_failed{false};
    bool route_limited{false};
    size_t upload_offset_alignment{1u};
    size_t download_offset_alignment{1u};
    size_t download_size_alignment{1u};
    /// Snapshot of `DStorageStream::query_queue_status()` taken right after the last
    /// timed round of the case, i.e. the backlog a caller observes when it stops
    /// submitting.  `available_slots == 0xffffffffu` is the public "unbounded"
    /// sentinel of a backend without a native queue.  These are values, not
    /// durations: the contract exposes no per-stage timing.
    uint32_t final_pending_requests{0u};
    uint32_t final_available_slots{0xffffffffu};
    uint64_t final_pending_bytes{0u};
    /// Destination creation + sentinel fill + command recording (outside the
    /// measured transfer interval).  -1 means "not measured" (legacy upload
    /// cases predate the separate setup timer).
    double setup_ms{-1.0};
    /// The byte-exact verification pass that follows the timed rounds.
    double verify_ms{0.0};
    luisa::string note{};
    // ---- phase 07 measurement report ------------------------------------
    /// Explicitly labelled pre-warmup submission, excluded from every statistic.
    /// -1 means "not measured" (the case did not run).
    double cold_first_ms{-1.0};
    /// p50/p95/p99 of `latency_samples`; `-1` (and the matching `*_supported`
    /// flag in `latency_basis`) when the sample count cannot support it.
    double p50_ms{-1.0};
    double p95_ms{-1.0};
    double p99_ms{-1.0};
    size_t latency_samples{0u};
    luisa::string latency_basis{"per-round"};// per-round | per-request
    /// Command recording only (outside the timed submit/execute/wait interval).
    double encode_ms{-1.0};
    /// Peak backlog sampled right after each `commit()` (before the wait).  Not a
    /// backlog measurement for a *strict* row, whose submissions are separated by a
    /// `synchronize()` (see the note at the top of this file).  A **stream-lifetime**
    /// high-water mark, and only meaningful when `queue_sampled` is true: the default
    /// (non-trace) path never calls `QueuePeak::sample()`, and then the CSV writes
    /// `n/a` rather than a "measured" empty backlog.
    uint32_t peak_pending_requests{0u};
    uint64_t peak_pending_bytes{0u};
    uint32_t min_available_slots{0xffffffffu};
    bool queue_sampled{false};
    /// `query_file_info().committed_logical_size` of the case's own file before the
    /// first and after the last timed round.
    size_t committed_before_bytes{0u};
    size_t committed_after_bytes{0u};
    /// Non-requested bytes confirmed untouched by the post-timing replay.
    size_t guard_bytes{0u};
    /// `guard_ok` is only meaningful when the row really has guard bytes to check.
    /// A diagnostic row without a destination guard (the D2H-only reference) sets
    /// this to false and the CSV writes `guard_ok = n/a` instead of a fake `true`.
    bool guard_measured{true};
    bool guard_ok{true};
    luisa::string cache_mode_requested{"warm"};
    /// `n/a` whenever the row has **no file handle at all** (a pinned host source or
    /// an owned/raw/pinned host destination): such a row cannot have a page-cache
    /// state, so no mode may claim one.
    luisa::string cache_mode_effective{"warm-page-cache"};
    luisa::string schedule_requested{"default"};
    luisa::string schedule_effective{"not-reported"};
    luisa::string timestamp_source{"not-reported"};
    uint32_t timestamp_valid_bits{0u};
    bool counters_reported{false};
    /// AND of the two snapshots' `DStorageCounterField` bitsets: a counter is only
    /// gate-valid when **both** the before and the after snapshot reported it.
    uint64_t counter_validity_mask{0u};
    DStorageStreamCounters counters{};
    /// What the counter columns mean (`per-case-delta`, or `n/a-reference` for a
    /// harness-owned row whose activity no backend stream can attribute).  The delta
    /// is **case-scoped, not timed-only**: the baseline is taken before the cold-first
    /// round and the after-snapshot after the last timed round, so cold-first + every
    /// warmup round are included (the off-clock verification replay is not).
    luisa::string counter_scope{"n/a"};
    /// Scope of the three `counter_stream_peak_*` columns: `stream-lifetime` (a
    /// high-water mark since stream creation, which may come from an earlier case) or
    /// `n/a-reference` for a harness-owned row.
    luisa::string counter_peak_scope{"n/a"};
    /// A reported counter contradicted the row (e.g. a nonzero `d2h_bytes` on an
    /// upload row).  Such a row stays visible but is never gate-eligible.
    bool counter_anomaly{false};
    /// `--delay-io-us` gate of this row: `pass` / `fail` / `n/a` (only a selected
    /// backend *file-download* row is gated, per row and never aggregated).
    luisa::string delay_gate{"n/a"};
    /// A diagnostic row: a component-only measurement (D2H-only / write-only
    /// reference) **or** any row of a `--trace-stages` run.  Visible and useful, never
    /// an end-to-end result and never part of a gate - an instrumented run is not a
    /// performance configuration (plan section 8).
    bool diagnostic{false};
    /// True only when this row may be used by an acceptance gate: it was verified in
    /// this run, has a measured guard (or none by design), no counter anomaly **and**
    /// every declared resource budget of its route was enforced and held.
    bool gate_eligible{false};
    /// Declared resource maxima of this row's route and the outcome of enforcing them
    /// (see the "Resource budgets" section at the top of this file).
    BudgetCells budget{};
    /// Frozen reference identity (`n/a` for a backend row).
    luisa::string reference{"n/a"};
    size_t reference_slots{0u};
    size_t reference_chunk_bytes{0u};
};

struct Statistics {
    double min{0.0};
    double median{0.0};
    double mean{0.0};
    double max{0.0};
};

[[nodiscard]] size_t parse_uint(const char *text, const char *name, size_t minimum) noexcept {
    auto input = std::string_view{text};
    size_t value{};
    auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    LUISA_ASSERT(result.ec == std::errc{} && result.ptr == input.data() + input.size() && value >= minimum,
                 "{} must be an integer >= {}, got \"{}\".", name, minimum, text);
    return value;
}

[[nodiscard]] size_t parse_positive(const char *text, const char *name) noexcept {
    return parse_uint(text, name, 1u);
}

/// Deterministic 32-bit pattern word. `salt == 0` yields exactly
/// `index * 2654435761u ^ 0x9e3779b9u`, i.e. a unique word per 4-byte offset.
[[nodiscard]] uint32_t pattern_word(size_t index, size_t salt) noexcept {
    auto mixing = 0x9e3779b9u + static_cast<uint32_t>(salt * 0x85ebca6bu);
    return static_cast<uint32_t>(index) * 2654435761u ^ mixing;
}

/// Fill `data` with `pattern_word(i, salt)` for word `i`. `std::memcpy` keeps the
/// store alignment-agnostic so the byte buffer needs no special alignment.
void fill_pattern(uint8_t *data, size_t size_bytes, size_t salt) noexcept {
    auto word_count = size_bytes / sizeof(uint32_t);
    for (auto i = size_t{0u}; i < word_count; i++) {
        auto word = pattern_word(i, salt);
        std::memcpy(data + i * sizeof(uint32_t), &word, sizeof(word));
    }
    for (auto i = word_count * sizeof(uint32_t); i < size_bytes; i++) {
        data[i] = static_cast<uint8_t>(pattern_word(i, salt));
    }
}

/// Fisher-Yates on the raw `mt19937_64` output: no `std::uniform_int_distribution`
/// (whose mapping is implementation-defined) is involved, so the permutation is
/// bit-identical on every platform and standard library.
void deterministic_shuffle(luisa::vector<size_t> &values, uint64_t seed) noexcept {
    std::mt19937_64 rng{seed};
    for (auto i = values.size(); i > 1u; i--) {
        auto j = static_cast<size_t>(rng() % i);
        std::swap(values[i - 1u], values[j]);
    }
}

[[nodiscard]] luisa::vector<size_t> iota_vector(size_t count) noexcept {
    luisa::vector<size_t> values;
    values.reserve(count);
    for (auto i = size_t{0u}; i < count; i++) {
        values.push_back(i);
    }
    return values;
}

[[nodiscard]] Statistics summarize(luisa::vector<double> samples) noexcept {
    LUISA_ASSERT(!samples.empty(), "No samples to summarize.");
    luisa::sort(samples.begin(), samples.end());
    auto sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    return {samples.front(),
            samples[samples.size() / 2u],
            sum / static_cast<double>(samples.size()),
            samples.back()};
}

[[nodiscard]] bool write_binary_file(const std::filesystem::path &path,
                                     const uint8_t *data, size_t size_bytes) noexcept {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    if (!out) { return false; }
    out.write(reinterpret_cast<const char *>(data),
              static_cast<std::streamsize>(size_bytes));
    out.flush();
    out.close();
    return static_cast<bool>(out);
}

/// Read a whole file into `out`.  Returns false when the file cannot be opened or
/// read completely; `out` then holds whatever could be read.
[[nodiscard]] bool read_binary_file(const std::filesystem::path &path,
                                    luisa::vector<uint8_t> &out) noexcept {
    std::ifstream in{path, std::ios::binary};
    if (!in) { return false; }
    in.seekg(0, std::ios::end);
    auto size = in.tellg();
    if (size < 0) { return false; }
    out.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!out.empty()) {
        in.read(reinterpret_cast<char *>(out.data()),
                static_cast<std::streamsize>(out.size()));
    }
    return static_cast<bool>(in) || in.eof();
}

/// Physical size of an existing file (`SIZE_MAX` when it cannot be queried).
[[nodiscard]] size_t file_size_or_max(const std::filesystem::path &path) noexcept {
    std::error_code ec;
    auto size = std::filesystem::file_size(path, ec);
    return ec ? std::numeric_limits<size_t>::max() : static_cast<size_t>(size);
}

/// First mismatching byte of two ranges, or `size` when they are equal.
[[nodiscard]] size_t first_mismatch(luisa::span<const uint8_t> got,
                                    luisa::span<const uint8_t> want) noexcept {
    auto common = std::min(got.size(), want.size());
    auto at = size_t{0u};
    while (at < common && got[at] == want[at]) { at++; }
    return at;
}

/// Report a byte-range mismatch with its first offset.  Returns false so a caller
/// can `return report_mismatch(...)`.
[[nodiscard]] bool report_mismatch(luisa::string_view what, luisa::string_view case_name,
                                   luisa::span<const uint8_t> got,
                                   luisa::span<const uint8_t> want) noexcept {
    if (got.size() != want.size()) {
        LUISA_WARNING("verification FAILED for \"{}\" ({}): {} byte(s), expected {}.",
                      case_name, what, got.size(), want.size());
        return false;
    }
    auto at = first_mismatch(got, want);
    if (at == got.size()) { return true; }
    LUISA_WARNING("verification FAILED for \"{}\" ({}): first mismatch at byte {} of {} "
                  "(expected 0x{:02x}, got 0x{:02x}).",
                  case_name, what, at, got.size(),
                  static_cast<uint32_t>(want[at]), static_cast<uint32_t>(got[at]));
    return false;
}

/// True when every byte of `range` is `value`.
[[nodiscard]] bool all_bytes_are(luisa::span<const uint8_t> range, uint8_t value) noexcept {
    for (auto byte : range) {
        if (byte != value) { return false; }
    }
    return true;
}

/// `"frag_<04d>.bin"` with at least four digits.
[[nodiscard]] std::filesystem::path small_file_path(const std::filesystem::path &dir,
                                                    size_t index) noexcept {
    auto text = std::to_string(index);
    while (text.size() < 4u) { text.insert(text.begin(), '0'); }
    return dir / ("frag_" + text + ".bin");
}

/// `"disk_large_single_ordered"` -> `"large single ordered"`.
[[nodiscard]] luisa::string pattern_label(std::string_view case_name) noexcept {
    auto pos = case_name.find('_');
    if (pos == std::string_view::npos) { pos = 0u; } else { pos += 1u; }
    luisa::string label;
    label.reserve(case_name.size() - pos);
    for (auto c : case_name.substr(pos)) {
        label.push_back(c == '_' ? ' ' : c);
    }
    return label;
}

[[nodiscard]] const char *verify_text(bool enabled, bool verified) noexcept {
    if (!enabled) { return "skip"; }
    return verified ? "ok" : "FAIL";
}

/// The *current* value of a command-line selection, so an option diagnostic can
/// report what was really kept instead of assuming the default is still active.
[[nodiscard]] const char *direction_name(Direction direction) noexcept {
    switch (direction) {
        case Direction::Upload: return "upload";
        case Direction::Download: return "download";
        case Direction::Both: return "both";
    }
    return "upload";
}

[[nodiscard]] const char *upload_mode_name(UploadMode mode) noexcept {
    switch (mode) {
        case UploadMode::Auto: return "auto";
        case UploadMode::HostStaged: return "host-staged";
        case UploadMode::Native: return "native";
    }
    return "auto";
}

[[nodiscard]] const char *download_file_io_select_name(DownloadFileIOModeSelect mode) noexcept {
    return mode == DownloadFileIOModeSelect::HostStaged ? "host-staged" : "auto";
}

[[nodiscard]] const char *cache_mode_name(CacheMode mode) noexcept {
    switch (mode) {
        case CacheMode::Warm: return "warm";
        case CacheMode::Bypass: return "bypass";
        case CacheMode::Cold: return "cold";
    }
    return "warm";
}

[[nodiscard]] const char *schedule_mode_name(ScheduleMode mode) noexcept {
    switch (mode) {
        case ScheduleMode::Default: return "default";
        case ScheduleMode::Pipelined: return "pipelined";
        case ScheduleMode::Serial: return "serial";
    }
    return "default";
}

/// Name of the *reported* backend schedule (`DStorageStreamSchedule`).
[[nodiscard]] const char *schedule_report_name(DStorageStreamSchedule schedule) noexcept {
    switch (schedule) {
        case DStorageStreamSchedule::Pipelined: return "pipelined";
        case DStorageStreamSchedule::Serial: return "serial";
        case DStorageStreamSchedule::NotReported: return "not-reported";
    }
    return "not-reported";
}

/// Name of the *reported* timing evidence (`DStorageTimestampSource`).
[[nodiscard]] const char *timestamp_source_name(DStorageTimestampSource source) noexcept {
    switch (source) {
        case DStorageTimestampSource::HostMarker: return "host-marker";
        case DStorageTimestampSource::Fence: return "fence";
        case DStorageTimestampSource::Event: return "event";
        case DStorageTimestampSource::GpuTimestamp: return "gpu-timestamp";
        case DStorageTimestampSource::NotReported: return "not-reported";
    }
    return "not-reported";
}

/// Environment variable a backend diagnostic control of this run is armed
/// through: `LUISA_<BACKEND>_DSTORAGE_<SUFFIX>` with the backend name upper-cased
/// (`cuda` -> `LUISA_CUDA_DSTORAGE_...`, `dx` -> `LUISA_DX_DSTORAGE_...`,
/// `vk` -> `LUISA_VK_DSTORAGE_...`).
[[nodiscard]] std::string backend_env_name(std::string_view backend,
                                          std::string_view suffix) noexcept {
    std::string name{"LUISA_"};
    name.reserve(6u + backend.size() + 9u + suffix.size());
    for (auto c : backend) {
        name.push_back(static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c));
    }
    name += "_DSTORAGE_";
    name += suffix;
    return name;
}

/// True when `name` passes the exact `--case`/`--only` allowlist (empty = all).
[[nodiscard]] bool case_selected(std::vector<std::string> const &filters,
                                 std::string_view name) noexcept {
    if (filters.empty()) { return true; }
    for (auto const &filter : filters) {
        if (filter == name) { return true; }
    }
    return false;
}

/// One CSV cell.  A value containing a comma, a double quote or a line break is
/// quoted (with interior quotes doubled), because an unquoted comma in a free-form
/// cell silently shifts every following column of that row.  Values without any of
/// those characters are emitted unchanged, so the legacy 15-column layout stays
/// byte-for-byte identical to the archived recording.
[[nodiscard]] std::string csv_cell(std::string_view text) {
    auto needs_quotes = text.find_first_of(",\"\r\n") != std::string_view::npos;
    if (!needs_quotes) { return std::string{text}; }
    std::string cell;
    cell.reserve(text.size() + 2u + 8u);
    cell.push_back('"');
    for (auto c : text) {
        if (c == '"') { cell.push_back('"'); }
        cell.push_back(c);
    }
    cell.push_back('"');
    return cell;
}

/// Number of RFC4180 fields in one already serialised CSV record, or `npos` when
/// the quoting is malformed.  Used as a per-row assertion: the writer compares this
/// against the header's own field count, so a row can never be archived with a
/// different number of columns than its header.
[[nodiscard]] size_t csv_field_count(std::string_view record) noexcept {
    constexpr auto npos = std::numeric_limits<size_t>::max();
    if (record.empty()) { return npos; }
    auto fields = size_t{1u};
    auto in_quotes = false;
    for (auto i = size_t{0u}; i < record.size(); i++) {
        auto c = record[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1u < record.size() && record[i + 1u] == '"') {
                    i++;
                } else {
                    in_quotes = false;
                }
            }
        } else if (c == '"') {
            in_quotes = true;
        } else if (c == ',') {
            fields++;
        }
    }
    return in_quotes ? npos : fields;
}

[[nodiscard]] const char *csv_bool(bool value) noexcept { return value ? "true" : "false"; }

/// `ok` / `fail` / `n/a` / `skip` cell of a guard.  `n/a` (rather than `true`) is
/// what a row without any guard byte reports, so a diagnostic can never look like a
/// passing guarded measurement.
[[nodiscard]] const char *csv_guard(bool verify_enabled, bool measured, bool ok) noexcept {
    if (!verify_enabled) { return "skip"; }
    if (!measured) { return "n/a"; }
    return ok ? "ok" : "fail";
}

/// A counter is gate-valid only when both snapshots reported it.
[[nodiscard]] uint64_t counter_mask_and(DStorageStreamInfo const &before,
                                        DStorageStreamInfo const &after) noexcept {
    if (!before.counters_reported || !after.counters_reported) { return 0u; }
    return before.counter_validity_mask & after.counter_validity_mask;
}

/// True when `field` was validly reported by both snapshots of one case.
[[nodiscard]] bool counter_case_reported(uint64_t validity_mask,
                                         DStorageCounterField field) noexcept {
    return (validity_mask & dstorage_counter_bit(field)) != 0u;
}

/// Outcome of enforcing one declared resource maximum against one observation.
enum class BudgetCheck : uint8_t {
    /// `observed <= declared`, and the observation is a real measurement.
    Passed,
    /// `observed == 0`: the documented "nothing allocated / structurally zero" value.
    /// It can never exceed a nonzero maximum, and it is reported separately so a
    /// reader does not mistake it for a measured occupancy.  This outcome is only
    /// ever produced when the caller says the observation is *known*: for a field
    /// whose documented zero means "not reported" (a backend that reports no ring
    /// geometry, no staging buffer, no worker count) the caller has to pass
    /// `observation_known = false` and the row stays `Unverified` instead.
    PassedZero,
    /// `observed > declared`.
    Violated,
    /// The measured route declares no such maximum (the upload route has no readback
    /// ring, and this harness requests no upload queue capacity), so no bounded claim
    /// is made for it at all.
    NotApplicable,
    /// A maximum was declared but there is no trustworthy observation of it, so this
    /// row cannot claim the bound held.
    Unverified
};

struct BudgetCheckInput {
    const char *name;
    BudgetCheck outcome;
    uint64_t declared{0u};
    uint64_t observed{0u};
};

/// Evaluation of every budget semantic of one row.
struct BudgetEvaluation {
    luisa::string status{"ok"};
    bool ok{true};
    bool violated{false};
};

/// Classify one enforced semantic.
///
/// A missing maximum cannot be claimed (`Unverified`), a missing observation cannot be
/// verified (`Unverified`) and a *known* `0` is the documented "nothing allocated"
/// value, which no nonzero maximum can be violated by.  The caller decides whether a
/// `0` is a measurement: for the geometry fields of the public contract a reported
/// `0` means "not reported / not created yet" (see
/// `DStorageStreamInfo::effective_io_threads` and `effective_staging_buffer_size`),
/// so those call sites pass `observation_known = false` and the bound stays
/// unverified instead of passing as a zero.
[[nodiscard]] BudgetCheck classify_budget(uint64_t declared, uint64_t observed,
                                          bool observation_known) noexcept {
    if (declared == 0u || !observation_known) { return BudgetCheck::Unverified; }
    if (observed == 0u) { return BudgetCheck::PassedZero; }
    return observed > declared ? BudgetCheck::Violated : BudgetCheck::Passed;
}

/// Reduce the per-semantic outcomes of one row to its `budget_status` / `budget_ok`.
///
/// `NotApplicable` never blocks a gate: such a route makes no bounded claim about that
/// resource, and saying so is the only honest alternative to inventing a limit.  An
/// `Unverified` semantic *does* block it - a declared maximum whose observation is
/// missing has to fail the eligibility instead of being assumed to hold.
[[nodiscard]] BudgetEvaluation evaluate_budget(
    std::initializer_list<BudgetCheckInput> checks) {
    BudgetEvaluation evaluation;
    luisa::string problems;
    for (auto const &check : checks) {
        if (check.outcome == BudgetCheck::Passed ||
            check.outcome == BudgetCheck::PassedZero ||
            check.outcome == BudgetCheck::NotApplicable) {
            continue;
        }
        if (!problems.empty()) { problems.push_back(';'); }
        if (check.outcome == BudgetCheck::Violated) {
            evaluation.violated = true;
            problems += luisa::format("{}=violated({}>{})", check.name, check.observed,
                                     check.declared);
        } else {
            problems += luisa::format("{}=unverified", check.name);
        }
        evaluation.ok = false;
    }
    if (!problems.empty()) { evaluation.status = std::move(problems); }
    return evaluation;
}

/// `key=value;` cell of a counter snapshot.  Only nonzero counters are emitted so
/// the cell stays readable; `counters_reported` and `counter_validity_mask` say
/// whether the backend reports them at all, and a field that is absent from this
/// cell may be either zero or unreported.
[[nodiscard]] luisa::string counter_cell(DStorageStreamCounters const &c) noexcept {
    struct Entry {
        const char *name;
        uint64_t value;
    };
    Entry const entries[] = {
        {"commands", c.commands},
        {"descriptors", c.descriptors},
        {"coalesced_copies", c.coalesced_copies},
        {"copy_submissions", c.copy_submissions},
        {"io_submissions", c.io_submissions},
        {"io_writes", c.io_writes},
        {"command_buffers", c.command_buffers},
        {"fences", c.fences},
        {"events", c.events},
        {"callbacks", c.callbacks},
        {"slot_acquires", c.slot_acquires},
        {"slot_waits", c.slot_waits},
        {"slot_wait_us", c.slot_wait_microseconds},
        {"slot_reuses", c.slot_reuses},
        {"gpu_ready_requests", c.gpu_ready_requests},
        {"gpu_ready_bytes", c.gpu_ready_bytes},
        {"host_retired_requests", c.host_retired_requests},
        {"host_retired_bytes", c.host_retired_bytes},
        {"allocation_operations", c.allocation_operations},
        {"registration_operations", c.registration_operations},
        {"staged_fallbacks", c.staged_fallbacks},
        {"direct_io_failures", c.direct_io_failures},
        {"d2h_copies", c.d2h_copies},
        {"d2h_bytes", c.d2h_bytes},
        {"host_memcpy_bytes", c.host_memcpy_bytes},
        {"repitch_bytes", c.repitch_bytes},
        {"zero_fill_bytes", c.zero_fill_bytes},
        {"bytes_read", c.bytes_read},
        {"bytes_written", c.bytes_written},
        {"short_writes", c.short_writes},
        {"texture_staging_allocations", c.texture_staging_allocations},
        {"sparse_tile_copies", c.sparse_tile_copies},
        {"metadata_operations", c.metadata_operations},
        {"preallocation_operations", c.preallocation_operations},
        {"append_reservations", c.append_reservations},
        {"commit_stalls", c.commit_stalls},
        {"flush_operations", c.flush_operations},
        {"flush_us", c.flush_microseconds},
        {"delay_injections", c.delay_injections},
        {"injected_delay_us", c.injected_delay_microseconds},
        {"peak_readback_bytes", c.peak_readback_bytes},
        {"peak_pinned_bytes", c.peak_pinned_bytes},
        {"peak_device_staging_bytes", c.peak_device_staging_bytes},
        {"peak_operation_depth", c.peak_operation_depth},
        {"peak_worker_queue_depth", c.peak_worker_queue_depth},
        {"lock_wait_us", c.lock_wait_microseconds},
        {"lock_hold_us", c.lock_hold_microseconds},
        {"poll_operations", c.poll_operations},
        {"spin_operations", c.spin_operations},
        {"block_operations", c.block_operations},
    };
    luisa::string cell;
    for (auto const &entry : entries) {
        if (entry.value == 0u) { continue; }
        if (!cell.empty()) { cell.push_back(';'); }
        cell += luisa::format("{}={}", entry.name, entry.value);
    }
    if (cell.empty()) { cell = "none-nonzero"; }
    return cell;
}

/// Activity attributable to one workload, not the process-lifetime total of its
/// shared stream.  The delta is taken from *before the cold-first round* to *after the
/// last timed round*, so it includes the cold-first and every warmup submission
/// (`counter_scope` says so) but never the off-clock verification replay.  The three
/// `peak_*` fields are deliberately **not** subtracted: they are the stream's
/// high-water marks since creation, so subtracting them would be meaningless; the CSV
/// names those columns `counter_stream_peak_*` and records
/// `counter_peak_scope = stream-lifetime` to say exactly that (such a peak can come
/// from an earlier case of the same stream).  Monotonic operation/byte/time counters
/// use a saturating delta so a malformed backend snapshot can never wrap into a huge
/// fictitious value.
[[nodiscard]] DStorageStreamCounters counter_delta(
    DStorageStreamCounters const &before,
    DStorageStreamCounters const &after) noexcept {
    DStorageStreamCounters delta = after;
#define LC_BENCH_COUNTER_DELTA(field) \
    delta.field = after.field >= before.field ? after.field - before.field : 0u
    LC_BENCH_COUNTER_DELTA(commands);
    LC_BENCH_COUNTER_DELTA(descriptors);
    LC_BENCH_COUNTER_DELTA(coalesced_copies);
    LC_BENCH_COUNTER_DELTA(copy_submissions);
    LC_BENCH_COUNTER_DELTA(io_submissions);
    LC_BENCH_COUNTER_DELTA(io_writes);
    LC_BENCH_COUNTER_DELTA(command_buffers);
    LC_BENCH_COUNTER_DELTA(fences);
    LC_BENCH_COUNTER_DELTA(events);
    LC_BENCH_COUNTER_DELTA(callbacks);
    LC_BENCH_COUNTER_DELTA(slot_acquires);
    LC_BENCH_COUNTER_DELTA(slot_waits);
    LC_BENCH_COUNTER_DELTA(slot_wait_microseconds);
    LC_BENCH_COUNTER_DELTA(slot_reuses);
    LC_BENCH_COUNTER_DELTA(gpu_ready_requests);
    LC_BENCH_COUNTER_DELTA(gpu_ready_bytes);
    LC_BENCH_COUNTER_DELTA(host_retired_requests);
    LC_BENCH_COUNTER_DELTA(host_retired_bytes);
    LC_BENCH_COUNTER_DELTA(allocation_operations);
    LC_BENCH_COUNTER_DELTA(registration_operations);
    LC_BENCH_COUNTER_DELTA(staged_fallbacks);
    LC_BENCH_COUNTER_DELTA(direct_io_failures);
    LC_BENCH_COUNTER_DELTA(d2h_copies);
    LC_BENCH_COUNTER_DELTA(d2h_bytes);
    LC_BENCH_COUNTER_DELTA(host_memcpy_bytes);
    LC_BENCH_COUNTER_DELTA(repitch_bytes);
    LC_BENCH_COUNTER_DELTA(zero_fill_bytes);
    LC_BENCH_COUNTER_DELTA(bytes_read);
    LC_BENCH_COUNTER_DELTA(bytes_written);
    LC_BENCH_COUNTER_DELTA(short_writes);
    LC_BENCH_COUNTER_DELTA(texture_staging_allocations);
    LC_BENCH_COUNTER_DELTA(sparse_tile_copies);
    LC_BENCH_COUNTER_DELTA(metadata_operations);
    LC_BENCH_COUNTER_DELTA(preallocation_operations);
    LC_BENCH_COUNTER_DELTA(append_reservations);
    LC_BENCH_COUNTER_DELTA(commit_stalls);
    LC_BENCH_COUNTER_DELTA(flush_operations);
    LC_BENCH_COUNTER_DELTA(flush_microseconds);
    LC_BENCH_COUNTER_DELTA(delay_injections);
    LC_BENCH_COUNTER_DELTA(injected_delay_microseconds);
    LC_BENCH_COUNTER_DELTA(lock_wait_microseconds);
    LC_BENCH_COUNTER_DELTA(lock_hold_microseconds);
    LC_BENCH_COUNTER_DELTA(poll_operations);
    LC_BENCH_COUNTER_DELTA(spin_operations);
    LC_BENCH_COUNTER_DELTA(block_operations);
#undef LC_BENCH_COUNTER_DELTA
    return delta;
}

/// `latency_basis` cell: the sample source plus the percentiles that the sample
/// count actually supports (`none` = every p5x is the -1 marker).
[[nodiscard]] luisa::string latency_basis_label(
    bool per_request, dstorage_bench::LatencyPercentiles const &percentiles) noexcept {
    auto basis = luisa::string{per_request ? "per-request" : "per-round"};
    basis += ':';
    if (percentiles.p99_supported) {
        basis += "p50+p95+p99";
    } else if (percentiles.p95_supported) {
        basis += "p50+p95";
    } else if (percentiles.p50_supported) {
        basis += "p50";
    } else {
        basis += "none";
    }
    return basis;
}

/// Compile-time build mode recorded in the CSV (`NDEBUG` is the release marker of
/// every supported toolchain).
[[nodiscard]] const char *build_mode_name() noexcept {
#if defined(NDEBUG)
    return "release";
#else
    return "debug";
#endif
}

/// GPU-completion bookkeeping of one reference-ring round.
///
/// A reference ring is driven by `CommandList::add_callback()`: the backend runs
/// the callback once the submitted list retired on the GPU (a host function ordered
/// after the stream's prior copies on CUDA, the retire fence after GPU completion on
/// DX, the retirement thread's `SyncExt` on Vulkan).  That callback is therefore the
/// *only* sound place where the harness may touch a readback slot or hand its bytes
/// to the file writer.  `wait_done(n)` is the GPU credit (at least `n` chunks really
/// completed), never a stream-wide `synchronize()`: the whole point of an N-slot
/// ring is that copies stay in flight.
class RefRingCredits {

private:
    std::atomic<size_t> _done{0u};
    std::atomic<size_t> _write_failures{0u};
    mutable std::mutex _mutex;
    std::condition_variable _cv;

public:
    [[nodiscard]] size_t done() const noexcept { return _done.load(std::memory_order_acquire); }
    [[nodiscard]] size_t write_failures() const noexcept {
        return _write_failures.load(std::memory_order_acquire);
    }
    /// Callback side: publish one completed chunk (and one failed write submission).
    void publish(bool write_ok) noexcept {
        if (!write_ok) { _write_failures.fetch_add(1u, std::memory_order_acq_rel); }
        {
            std::lock_guard<std::mutex> lock{_mutex};
            _done.fetch_add(1u, std::memory_order_release);
        }
        _cv.notify_all();
    }
    /// Caller side: block until at least `target` chunks completed.  The bounded wait
    /// turns a backend that never runs its callbacks into a failed row instead of a
    /// hung benchmark.
    [[nodiscard]] bool wait_done(size_t target) noexcept {
        std::unique_lock<std::mutex> lock{_mutex};
        _cv.wait_for(lock, std::chrono::seconds{120}, [this, target] {
            return _done.load(std::memory_order_acquire) >= target;
        });
        return _done.load(std::memory_order_acquire) >= target;
    }
};

}// namespace

int main(int argc, char *argv[]) {
    luisa::fiber::scheduler fiber_scheduler;

    if (argc < 2) {
        LUISA_INFO("Usage: {} <backend:cuda|dx|vk> [options]", argc > 0 ? argv[0] : "benchmark_dstorage");
        LUISA_INFO("Options: --rounds N --warmup N --large-mb N --staging-mb N --frag-count N "
                   "--small-files N --strict-count N --dir PATH --keep-files --no-verify "
                   "--batch [--batch-unordered] --csv PATH --direction upload|download|both "
                   "--download --upload-mode auto|host-staged|native "
                   "--download-file-io auto|host-staged --download-guard-mb N "
                   "--machine LABEL --driver LABEL --filesystem LABEL --route-label LABEL");
        LUISA_INFO("Phase 07: --download-staging-mb N --download-queue-capacity N --chunk-kb N "
                   "--ring-slots N --io-threads N --cache-mode warm|bypass|cold "
                   "--schedule pipelined|serial --case NAME --only NAME[,NAME...] "
                   "--growth-quantum-mb N --append-count N --flush --delay-io-us N "
                   "--trace-stages --trace-csv PATH --reference on|off "
                   "--reference-slots N --reference-chunk-kb N");
        return 1;
    }

    Options opt;
    auto parse_direction = [](std::string_view text) noexcept -> luisa::optional<Direction> {
        if (text == "upload") { return Direction::Upload; }
        if (text == "download") { return Direction::Download; }
        if (text == "both") { return Direction::Both; }
        return luisa::nullopt;
    };
    for (auto i = 2; i < argc; i++) {
        auto arg = std::string_view{argv[i]};
        if (arg == "--rounds") {
            LUISA_ASSERT(i + 1 < argc, "--rounds needs a value.");
            opt.rounds = parse_positive(argv[++i], "--rounds");
        } else if (arg == "--warmup") {
            LUISA_ASSERT(i + 1 < argc, "--warmup needs a value.");
            // A warmup count of 0 is legal: the first timed sample then becomes
            // the reported `first_ms`.
            opt.warmup = parse_uint(argv[++i], "--warmup", 0u);
        } else if (arg == "--large-mb") {
            LUISA_ASSERT(i + 1 < argc, "--large-mb needs a value.");
            opt.large_mb = parse_positive(argv[++i], "--large-mb");
        } else if (arg == "--staging-mb") {
            LUISA_ASSERT(i + 1 < argc, "--staging-mb needs a value.");
            opt.staging_mb = parse_positive(argv[++i], "--staging-mb");
        } else if (arg == "--frag-count") {
            LUISA_ASSERT(i + 1 < argc, "--frag-count needs a value.");
            opt.frag_count = parse_positive(argv[++i], "--frag-count");
        } else if (arg == "--small-files") {
            LUISA_ASSERT(i + 1 < argc, "--small-files needs a value.");
            opt.small_files = parse_positive(argv[++i], "--small-files");
        } else if (arg == "--strict-count") {
            LUISA_ASSERT(i + 1 < argc, "--strict-count needs a value.");
            opt.strict_count = parse_positive(argv[++i], "--strict-count");
        } else if (arg == "--dir") {
            LUISA_ASSERT(i + 1 < argc, "--dir needs a value.");
            opt.dir = std::filesystem::path{argv[++i]};
        } else if (arg == "--keep-files") {
            opt.keep_files = true;
        } else if (arg == "--no-verify") {
            opt.verify = false;
        } else if (arg == "--batch") {
            opt.batch = true;
        } else if (arg == "--batch-unordered") {
            opt.batch = true;
            opt.batch_unordered = true;
        } else if (arg == "--csv") {
            LUISA_ASSERT(i + 1 < argc, "--csv needs a value.");
            opt.csv_path = argv[++i];
        } else if (arg == "--direction") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--direction needs a value (upload|download|both); "
                              "keeping \"{}\".",
                              direction_name(opt.direction));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (auto parsed = parse_direction(value)) {
                opt.direction = *parsed;
            } else {
                LUISA_WARNING("Unknown --direction \"{}\" (expected upload|download|both); "
                              "keeping \"{}\".",
                              value, direction_name(opt.direction));
            }
        } else if (arg == "--download") {
            // Convenience alias: the download workloads are always opt-in, so the
            // legacy upload run stays byte-for-byte the same.
            if (opt.direction != Direction::Download) { opt.direction = Direction::Both; }
        } else if (arg == "--upload-mode") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--upload-mode needs a value (auto|host-staged|native); "
                              "keeping \"{}\".",
                              upload_mode_name(opt.upload_mode));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "auto") {
                // `auto` is the default request: it maps to
                // `DStorageUploadFileIOMode::Auto`, i.e. the backend selects its own
                // documented upload route.
                opt.upload_mode = UploadMode::Auto;
            } else if (value == "host-staged") {
                opt.upload_mode = UploadMode::HostStaged;
            } else if (value == "native") {
                // A forced Native upload row is only measurable on a backend that
                // really reports `supports_native_file_upload`.  The capability check
                // below turns an unsupported request into a visible failure: this
                // must never silently become an `Auto` row measured under a
                // "native" label.
                opt.upload_mode = UploadMode::Native;
            } else {
                LUISA_WARNING("Unknown --upload-mode \"{}\" "
                              "(expected auto|host-staged|native); "
                              "keeping \"{}\".",
                              value, upload_mode_name(opt.upload_mode));
            }
        } else if (arg == "--download-file-io") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--download-file-io needs a value (auto|host-staged); "
                              "keeping \"{}\".",
                              download_file_io_select_name(opt.download_file_io));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "auto") {
                opt.download_file_io = DownloadFileIOModeSelect::Auto;
            } else if (value == "host-staged") {
                opt.download_file_io = DownloadFileIOModeSelect::HostStaged;
            } else if (value == "native") {
                // No backend of this SDK reports
                // `DStorageCapabilities::supports_native_file_download`, so a stream
                // that forces `DStorageFileIOMode::Native` is rejected fail-closed by
                // `create_stream()`.  A benchmark that asked for a route nothing can
                // serve is a broken configuration, not a measurement: fail the run
                // instead of silently measuring `Auto` under a `native` label.
                LUISA_WARNING("--download-file-io native cannot be measured: no backend "
                              "of this SDK reports "
                              "DStorageCapabilities::supports_native_file_download, so the "
                              "forced Native download stream would be rejected by "
                              "create_stream(). Use auto or host-staged.");
                return 1;
            } else {
                LUISA_WARNING("Unknown --download-file-io \"{}\" (expected auto|host-staged); "
                              "keeping \"{}\".",
                              value, download_file_io_select_name(opt.download_file_io));
            }
        } else if (arg == "--download-guard-mb") {
            LUISA_ASSERT(i + 1 < argc, "--download-guard-mb needs a value.");
            opt.download_guard_mb = parse_uint(argv[++i], "--download-guard-mb", 0u);
        } else if (arg == "--download-staging-mb") {
            LUISA_ASSERT(i + 1 < argc, "--download-staging-mb needs a value.");
            opt.download_staging_mb = parse_uint(argv[++i], "--download-staging-mb", 0u);
        } else if (arg == "--download-queue-capacity") {
            LUISA_ASSERT(i + 1 < argc, "--download-queue-capacity needs a value.");
            opt.download_queue_capacity = parse_uint(argv[++i], "--download-queue-capacity", 0u);
        } else if (arg == "--chunk-kb") {
            LUISA_ASSERT(i + 1 < argc, "--chunk-kb needs a value.");
            opt.chunk_kb = parse_uint(argv[++i], "--chunk-kb", 0u);
        } else if (arg == "--ring-slots") {
            LUISA_ASSERT(i + 1 < argc, "--ring-slots needs a value.");
            opt.ring_slots = parse_uint(argv[++i], "--ring-slots", 0u);
        } else if (arg == "--io-threads") {
            LUISA_ASSERT(i + 1 < argc, "--io-threads needs a value.");
            opt.io_threads = parse_uint(argv[++i], "--io-threads", 0u);
            opt.io_threads_set = true;
        } else if (arg == "--budget-readback-mb") {
            LUISA_ASSERT(i + 1 < argc, "--budget-readback-mb needs a value.");
            opt.budget_readback_mb = parse_uint(argv[++i], "--budget-readback-mb", 0u);
        } else if (arg == "--budget-device-staging-mb") {
            LUISA_ASSERT(i + 1 < argc, "--budget-device-staging-mb needs a value.");
            opt.budget_device_staging_mb =
                parse_uint(argv[++i], "--budget-device-staging-mb", 0u);
        } else if (arg == "--budget-pinned-mb") {
            LUISA_ASSERT(i + 1 < argc, "--budget-pinned-mb needs a value.");
            opt.budget_pinned_mb = parse_uint(argv[++i], "--budget-pinned-mb", 0u);
        } else if (arg == "--budget-operation-depth") {
            LUISA_ASSERT(i + 1 < argc, "--budget-operation-depth needs a value.");
            opt.budget_operation_depth = parse_uint(argv[++i], "--budget-operation-depth", 0u);
        } else if (arg == "--budget-workers") {
            LUISA_ASSERT(i + 1 < argc, "--budget-workers needs a value.");
            opt.budget_workers = parse_uint(argv[++i], "--budget-workers", 0u);
        } else if (arg == "--cache-mode") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--cache-mode needs a value (warm|bypass|cold); keeping \"{}\".",
                              cache_mode_name(opt.cache_mode));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "warm") {
                opt.cache_mode = CacheMode::Warm;
            } else if (value == "bypass") {
                opt.cache_mode = CacheMode::Bypass;
            } else if (value == "cold") {
                // `cold` is a *request*, not a claim: the harness has no proven
                // eviction procedure, so the rows say `unknown` (see the banner and
                // the CSV column).
                opt.cache_mode = CacheMode::Cold;
            } else {
                LUISA_WARNING("Unknown --cache-mode \"{}\" (expected warm|bypass|cold); "
                              "keeping \"{}\".",
                              value, cache_mode_name(opt.cache_mode));
            }
        } else if (arg == "--schedule") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--schedule needs a value (pipelined|serial); keeping \"{}\".",
                              schedule_mode_name(opt.schedule));
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "pipelined") {
                opt.schedule = ScheduleMode::Pipelined;
            } else if (value == "serial") {
                opt.schedule = ScheduleMode::Serial;
            } else {
                LUISA_WARNING("Unknown --schedule \"{}\" (expected pipelined|serial); "
                              "keeping \"{}\".",
                              value, schedule_mode_name(opt.schedule));
            }
        } else if (arg == "--case") {
            LUISA_ASSERT(i + 1 < argc, "--case needs a value.");
            opt.case_filters.emplace_back(argv[++i]);
        } else if (arg == "--only") {
            LUISA_ASSERT(i + 1 < argc, "--only needs a value.");
            // Exact, comma separated case names.  No globbing: a filter that matches
            // nothing must fail visibly instead of silently running a subset.
            auto list = std::string_view{argv[++i]};
            while (!list.empty()) {
                auto comma = list.find(',');
                auto name = list.substr(0u, comma);
                if (!name.empty()) { opt.case_filters.emplace_back(name); }
                if (comma == std::string_view::npos) { break; }
                list.remove_prefix(comma + 1u);
            }
        } else if (arg == "--growth-quantum-mb") {
            LUISA_ASSERT(i + 1 < argc, "--growth-quantum-mb needs a value.");
            opt.growth_quantum_mb = parse_uint(argv[++i], "--growth-quantum-mb", 0u);
        } else if (arg == "--append-count") {
            LUISA_ASSERT(i + 1 < argc, "--append-count needs a value.");
            opt.append_count = parse_positive(argv[++i], "--append-count");
        } else if (arg == "--flush") {
            opt.flush = true;
        } else if (arg == "--delay-io-us") {
            LUISA_ASSERT(i + 1 < argc, "--delay-io-us needs a value.");
            opt.delay_io_us = parse_positive(argv[++i], "--delay-io-us");
            opt.delay_io_us_set = true;
        } else if (arg == "--cold-first") {
            opt.cold_first = true;
        } else if (arg == "--no-cold-first") {
            opt.cold_first = false;
        } else if (arg == "--trace-stages") {
            opt.trace_stages = true;
        } else if (arg == "--trace-csv") {
            LUISA_ASSERT(i + 1 < argc, "--trace-csv needs a value.");
            opt.trace_csv_path = argv[++i];
            opt.trace_stages = true;
        } else if (arg == "--reference") {
            if (i + 1 >= argc) {
                LUISA_WARNING("--reference needs a value (on|off); keeping the default.");
                continue;
            }
            auto value = std::string_view{argv[++i]};
            if (value == "on") {
                opt.reference = 1;
            } else if (value == "off") {
                opt.reference = 0;
            } else {
                LUISA_WARNING("Unknown --reference \"{}\" (expected on|off); "
                              "keeping the default.",
                              value);
            }
        } else if (arg == "--reference-slots") {
            LUISA_ASSERT(i + 1 < argc, "--reference-slots needs a value.");
            opt.reference_slots = parse_positive(argv[++i], "--reference-slots");
        } else if (arg == "--reference-chunk-kb") {
            LUISA_ASSERT(i + 1 < argc, "--reference-chunk-kb needs a value.");
            opt.reference_chunk_kb = parse_positive(argv[++i], "--reference-chunk-kb");
        } else if (arg == "--machine") {
            LUISA_ASSERT(i + 1 < argc, "--machine needs a value.");
            opt.machine = argv[++i];
        } else if (arg == "--driver") {
            LUISA_ASSERT(i + 1 < argc, "--driver needs a value.");
            opt.driver = argv[++i];
        } else if (arg == "--filesystem") {
            LUISA_ASSERT(i + 1 < argc, "--filesystem needs a value.");
            opt.filesystem = argv[++i];
        } else if (arg == "--route-label") {
            LUISA_ASSERT(i + 1 < argc, "--route-label needs a value.");
            opt.route_label = argv[++i];
        } else {
            LUISA_ERROR_WITH_LOCATION("Unknown or incomplete option \"{}\".", argv[i]);
            return 1;
        }
    }
    // The four environment labels end up in a single CSV cell, so a comma would
    // silently split the row: replace it instead of producing a broken recording.
    auto sanitize_label = [](std::string &label) noexcept {
        for (auto &c : label) {
            if (c == ',' || c == '\n' || c == '\r') { c = ';'; }
        }
    };
    sanitize_label(opt.machine);
    sanitize_label(opt.driver);
    sanitize_label(opt.filesystem);
    sanitize_label(opt.route_label);
    auto const want_upload = opt.direction == Direction::Upload || opt.direction == Direction::Both;
    auto const want_download = opt.direction == Direction::Download || opt.direction == Direction::Both;
    // ---- phase-07 controls that only make sense on one route ---------------
    // `--delay-io-us` is gated on the backend *file-download* rows and `--schedule`
    // is verified per measured route.  Neither can be proven on an upload-only run:
    // no backend of this SDK reports a schedule for an upload stream, and the delay
    // hook of the download engine has no upload counterpart to gate.  Refusing the
    // combination is the only honest answer - silently measuring nothing would leave
    // a run that looks gated but is not.
    if (opt.delay_io_us_set && !want_download) {
        LUISA_WARNING("--delay-io-us {} cannot be gated on an upload-only run: the gate "
                      "applies to the selected backend file-download rows, and this "
                      "selection has none. Add --direction download (or both) with at "
                      "least one selected dl_file_* case.",
                      opt.delay_io_us);
        return 1;
    }
    if (opt.schedule == ScheduleMode::Serial && !want_download) {
        LUISA_WARNING("--schedule serial cannot be verified on an upload-only run: no "
                      "backend reports a diagnostic schedule for an upload stream, so "
                      "the serial baseline could never be proven. Use --direction "
                      "download (or both) and gate the download route instead.");
        return 1;
    }
    // The extended CSV metadata is written whenever the run is no longer the
    // historical upload-only, default-route measurement.  The 15-column layout is a
    // *schema* compatibility only: the default path also runs the new cold-first
    // submission, so "diffable" means the columns line up, never that the schedule
    // (or a timing) is comparable - a historical A/B needs the extended layout with
    // `--no-cold-first`, i.e. `cold_first_enabled = false`.  An explicitly labelled
    // run is extended too: the machine/driver/filesystem/route labels are exactly
    // the evidence a recording is archived with, so they must never be dropped just
    // because the direction and the route happen to be the defaults.
    auto const extended_csv =
        want_download || opt.upload_mode != UploadMode::Auto ||
        !opt.machine.empty() || !opt.driver.empty() ||
        !opt.filesystem.empty() || !opt.route_label.empty() ||
        // ---- phase 07: every new control also needs the appended columns ----
        opt.cache_mode != CacheMode::Warm || opt.schedule != ScheduleMode::Default ||
        opt.download_staging_mb != 0u || opt.download_queue_capacity != 0u ||
        opt.chunk_kb != 0u || opt.ring_slots != 0u || opt.io_threads_set ||
        opt.growth_quantum_mb != 0u || opt.append_count != kDefaultAppendCount ||
        opt.flush || opt.delay_io_us_set || opt.trace_stages || !opt.cold_first ||
        opt.reference == 1 || !opt.case_filters.empty() ||
        // A requested resource budget needs its appended columns too: a legacy
        // 15-column row has nowhere to declare (or prove) a maximum, so silently
        // dropping the request would be exactly the undeclared bound this phase
        // forbids.
        opt.budget_readback_mb != 0u || opt.budget_device_staging_mb != 0u ||
        opt.budget_pinned_mb != 0u || opt.budget_operation_depth != 0u ||
        opt.budget_workers != 0u ||
        // A `--no-verify` run must never be archived in the legacy 15-column layout:
        // that layout has no place for `verified = skip` and would claim a check
        // that never happened.  `--batch` needs a column too, otherwise a batched row
        // and a per-request row are indistinguishable in the archive.
        !opt.verify || opt.batch || opt.batch_unordered;

    LUISA_ASSERT(opt.large_mb >= kMinLargeMb,
                 "--large-mb must be >= {} to make room for the chunked fragment cases, got {}.",
                 kMinLargeMb, opt.large_mb);
    LUISA_ASSERT(opt.large_mb % 16u == 0u,
                 "--large-mb must be a multiple of 16 (the chunked cases use 16 MiB chunks), got {}.",
                 opt.large_mb);

    // `--ring-slots` / `--download-queue-capacity` land in `uint32_t` stream fields:
    // clamp loudly instead of truncating.
    auto clamp_u32 = [](size_t &value, const char *name) noexcept {
        constexpr auto limit = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
        if (value > limit) {
            LUISA_WARNING("{} {} exceeds a 32-bit stream field; clamping to {}.", name, value,
                          limit);
            value = limit;
        }
    };
    clamp_u32(opt.ring_slots, "--ring-slots");
    clamp_u32(opt.download_queue_capacity, "--download-queue-capacity");

    // Clamp the request counts. The DirectStorage reference queue holds at most
    // `DSTORAGE_MAX_QUEUE_CAPACITY` (8192) enqueued requests, so a batch of
    // fragments stays at 4096 or below.
    if (opt.frag_count > kMaxFragmentCount) {
        LUISA_WARNING("--frag-count {} exceeds the supported maximum; clamping to {} "
                      "(DirectStorage's native queue capacity is 8192 requests).",
                      opt.frag_count, kMaxFragmentCount);
        opt.frag_count = kMaxFragmentCount;
    }
    if (opt.small_files > kMaxSmallFiles) {
        LUISA_WARNING("--small-files {} exceeds the supported maximum; clamping to {}.",
                      opt.small_files, kMaxSmallFiles);
        opt.small_files = kMaxSmallFiles;
    }
    if (opt.strict_count > kMaxStrictCount) {
        LUISA_WARNING("--strict-count {} exceeds the supported maximum; clamping to {}.",
                      opt.strict_count, kMaxStrictCount);
        opt.strict_count = kMaxStrictCount;
    }

    if (opt.dir.empty()) {
        std::error_code ec;
        auto base = std::filesystem::temp_directory_path(ec);
        if (ec) {
            LUISA_WARNING("Cannot query the temporary directory ({}); using the working directory.",
                          ec.message());
            base = std::filesystem::path{"."};
        }
        opt.dir = base / "luisa_dstorage_bench";
    }

    auto [context, device] = test::create_device(argc, argv);

    auto *ext = &device;
    if (ext == nullptr) {
        LUISA_ERROR_WITH_LOCATION(
            "Backend \"{}\" has no direct storage: this benchmark needs "
            "the cuda, dx or vk backend.",
            device.backend_name());
        return 1;
    }

    std::string backend{device.backend_name()};
    if (backend.empty()) { backend = argv[1]; }
    auto supports_gdeflate = ext->supports_dstorage_compression(DStorageCompression::GDeflate);
    // Both streams must request the same staging size: on DX it is process-global
    // and latched by the first `create_stream()` call.
    auto staging_bytes = opt.staging_mb * kMiB;
    auto large_bytes = opt.large_mb * kMiB;
    if (staging_bytes < kLargeChunk) {
        LUISA_WARNING("--staging-mb {} is smaller than the 16 MiB chunk size: the chunked "
                      "cases are split into {:.1f} staging-sized transfers each, so the "
                      "measured bandwidth reflects the split path.",
                      opt.staging_mb,
                      static_cast<double>(kLargeChunk) / static_cast<double>(staging_bytes));
    }

    // An append reservation smaller than one 4 KiB page is not a meaningful growth
    // workload, so the append count is bounded by the payload.
    if (opt.append_count > large_bytes / kFragment4K) {
        auto clamped = std::max<size_t>(1u, large_bytes / kFragment4K);
        LUISA_WARNING("--append-count {} is larger than the payload allows ({} x 4 KiB); "
                      "clamping to {}.",
                      opt.append_count, clamped, clamped);
        opt.append_count = clamped;
    }
    if (opt.reference_slots > 64u) {
        LUISA_WARNING("--reference-slots {} exceeds the diagnostic ring bound; clamping to 64.",
                      opt.reference_slots);
        opt.reference_slots = 64u;
    }

    // ---- route selection (no fatal guard is entered on a bad request) ------
    auto const capabilities = ext->query_dstorage_capabilities();
    if (want_download && !capabilities.supports_download) {
        LUISA_WARNING("Backend \"{}\" reports DStorageCapabilities::supports_download = "
                      "false, so it has no download engine; run the upload direction "
                      "only (--direction upload).",
                      backend);
        return 1;
    }
    // The upload route is only prechecked when the run really creates an upload
    // stream: `--direction download --upload-mode host-staged` never touches it, so
    // it must not fail on a capability that this run would not use.
    if (want_upload && opt.upload_mode == UploadMode::HostStaged &&
        !capabilities.supports_upload_host_staged_io) {
        LUISA_WARNING("--upload-mode host-staged needs "
                      "DStorageCapabilities::supports_upload_host_staged_io, which "
                      "backend \"{}\" reports as false; the upload route cannot be "
                      "A/B'd here.",
                      backend);
        return 1;
    }
    if (want_upload && opt.upload_mode == UploadMode::Native &&
        !capabilities.supports_native_file_upload) {
        // Fail visibly instead of measuring the `Auto` route under a "native" label.
        // The plan's rule is explicit: a requested native row that the backend cannot
        // serve is a capability error, not a performance result.
        LUISA_WARNING("--upload-mode native needs "
                      "DStorageCapabilities::supports_native_file_upload, which "
                      "backend \"{}\" reports as false. Refusing to measure the "
                      "backend's default upload route under a \"native\" label; use "
                      "--upload-mode auto or host-staged.",
                      backend);
        return 1;
    }
    auto const upload_file_io_mode =
        opt.upload_mode == UploadMode::HostStaged
            ? DStorageUploadFileIOMode::HostStaged
            : opt.upload_mode == UploadMode::Native
                  ? DStorageUploadFileIOMode::Native
                  : DStorageUploadFileIOMode::Auto;
    auto const download_file_io_mode =
        opt.download_file_io == DownloadFileIOModeSelect::HostStaged
            ? DStorageFileIOMode::HostStaged
            : DStorageFileIOMode::Auto;

    // ---- phase 07: process-wide configuration and diagnostics ------------
    // `DStorageConfig::io_threads` is latched by the first stream creation, so
    // `--io-threads` has to be applied before any stream exists and cannot change
    // afterwards (one process per configuration).  The staging size is repeated so a
    // backend that also latches it through `configure()` sees the same value the
    // streams request instead of a conflicting default.
    if (opt.io_threads_set) {
        DStorageConfig config{};
        config.staging_buffer_size = staging_bytes;
        config.io_threads = static_cast<uint32_t>(opt.io_threads);
        if (!ext->configure_dstorage(config)) {
            LUISA_WARNING("configure_dstorage(io_threads = {}) was rejected by backend "
                          "\"{}\"; refusing to report an --io-threads value that did not "
                          "take effect.",
                          opt.io_threads, backend);
            return 1;
        }
    }
    // Diagnostic environment variables of this run.  They are armed exactly around
    // each `create_stream()` (that is where a backend latches them) and restored
    // immediately afterwards, so no later stream creation, file open or verification
    // pass runs with them set.
    std::string const schedule_env = backend_env_name(backend, "SCHEDULE");
    std::string const delay_env = backend_env_name(backend, "DELAY_US");
    auto create_stream = [&](DStorageStreamOption const &option) -> DStorageStream {
        luisa::vector<luisa::unique_ptr<dstorage_bench::ScopedEnvVar>> armed;
        if (opt.schedule != ScheduleMode::Default) {
            armed.emplace_back(luisa::make_unique<dstorage_bench::ScopedEnvVar>(
                schedule_env, std::string{schedule_mode_name(opt.schedule)}));
        }
        if (opt.delay_io_us_set) {
            armed.emplace_back(luisa::make_unique<dstorage_bench::ScopedEnvVar>(
                delay_env, std::to_string(opt.delay_io_us)));
        }
        return ext->create_dstorage_stream(option);
    };
    // A requested diagnostic schedule is verified **per measured route**, not once
    // per run: a route that really produced rows has to report what was requested,
    // while a `NotReported` report there is a failed gate.  A route that produced no
    // row (e.g. the memory-source upload stream of a download-only run) is not gated
    // at all.  The evaluation happens after the run, when it is known which routes
    // were really measured.
    struct ScheduleRoute {
        luisa::string who;
        DStorageStreamSchedule reported{DStorageStreamSchedule::NotReported};
        bool created{false};
        bool measured{false};
    };
    auto record_schedule = [&](ScheduleRoute &route, DStorageStream const &stream, const char *who) noexcept {
        route.who = luisa::string{who};
        route.created = true;
        route.reported = stream.query_info().schedule;
    };
    ScheduleRoute upload_schedule_route;
    ScheduleRoute download_schedule_route;
    auto schedule_route_ok = [&](ScheduleRoute const &route) noexcept {
        if (opt.schedule == ScheduleMode::Default || !route.measured) { return true; }
        if (opt.schedule == ScheduleMode::Serial) {
            if (route.reported == DStorageStreamSchedule::Serial) { return true; }
            LUISA_WARNING("{}: --schedule serial was armed through {} but the backend "
                          "reports schedule \"{}\" for the measured route, so the serial "
                          "baseline never ran. Refusing to report it.",
                          route.who.c_str(), schedule_env,
                          schedule_report_name(route.reported));
            return false;
        }
        if (route.reported == DStorageStreamSchedule::Serial) {
            LUISA_WARNING("{}: --schedule pipelined was requested but the backend reports "
                          "\"serial\" for the measured route; an inherited {} may have "
                          "been latched.",
                          route.who.c_str(), schedule_env);
            return false;
        }
        if (route.reported == DStorageStreamSchedule::NotReported) {
            // A pipelined request does not claim a baseline, so an unreported schedule is
            // reported but not a failed gate (a *serial* request over an unreported
            // schedule is, see above: the baseline would be unproven).
            LUISA_INFO("{}: --schedule pipelined was requested but the backend reports no "
                       "diagnostic schedule for the measured route; the row is pipelined "
                       "by default, not by proof.",
                       route.who.c_str());
        }
        return true;
    };
    // `--delay-io-us` is a frontend to a backend fault-injection hook, never a
    // harness sleep.  It is gated **per row** on the selected backend file-download
    // rows (see the download workload loop), because a single run-level flag lets one
    // direction's hook mask the other's absence.  There is deliberately no aggregate
    // flag here any more.
    auto delay_gate_failed = false;
    // Number of selected backend file-download rows the per-row gate really ran on;
    // zero means the selection has nothing the option could gate (a host-only or
    // empty download selection), which is rejected below instead of passing.
    auto delay_gated_rows = size_t{0u};
    // Rows whose reported per-file route contradicted the requested one without a
    // direct-I/O proof (i.e. the backend reports the enum default as a constant).
    auto route_report_conflicts = size_t{0u};
    // The frozen reference rows are on by default whenever a download stream exists.
    auto const want_reference =
        want_download && (opt.reference < 0 ? true : opt.reference == 1);

    // ---- declared resource budgets (phase 07 acceptance) ------------------
    // Every run declares its effective maxima *before* it measures anything: the
    // requested `--budget-*` controls first, otherwise a value derived from the
    // requested configuration and - for the route-specific semantics - from the
    // effective stream geometry right after `create_stream()`.  A peak observed after
    // a workload is never used to derive a maximum (that would make every bound
    // trivially true); it is only used to *enforce* one.
    dstorage_bench::PinnedAccount pinned_account;
    auto const download_guard_bytes = opt.download_guard_mb * kMiB;
    auto const upload_multi_count = std::min(opt.small_files, large_bytes / kFragment64K);
    auto const reference_slot_bytes =
        std::max<size_t>(kFragment4K, opt.reference_chunk_kb * 1024u);
    auto const reference_slot_count = std::max<size_t>(2u, opt.reference_slots);
    // What this run may pin at most, from its own requested geometry: the pinned
    // upload fixtures, the two download destinations that are pinned/owned on the
    // harness's request and the reference ring slots (`ref-ring-v2` plus its
    // D2H-only diagnostic, i.e. two independent readback rings).  It is a sum of
    // *upper* bounds, because a filtered-out case simply pins less.
    auto const derived_pinned_budget =
        (want_upload ? large_bytes + upload_multi_count * kFragment64K : size_t{0u}) +
        (want_download ? (large_bytes + download_guard_bytes) * 2u : size_t{0u}) +
        (want_reference ? reference_slot_count * reference_slot_bytes * 2u : size_t{0u});
    auto const budget_pinned_bytes = opt.budget_pinned_mb != 0u
                                         ? opt.budget_pinned_mb * kMiB
                                         : derived_pinned_budget;
    auto const budget_pinned_source = opt.budget_pinned_mb != 0u
                                          ? luisa::string{"requested"}
                                          : luisa::string{"derived:geometry"};
    // Semantic -> evidence map of this harness.  Recorded in every row so a reader can
    // never mistake a descriptive counter for an enforced bound.
    luisa::string const budget_enforced_by =
        "readback=counter:peak_readback_bytes;pinned=harness-accounting"
        "(backend-peak-pinned=descriptive-only);"
        "device_staging=geometry:staging_buffer_size"
        "(peak-device-staging-bytes=descriptive-only);slots=geometry:ring-slots;"
        "depth=counter:peak_operation_depth;workers=geometry:io_threads"
        "(peak-worker-queue-depth=descriptive-only)";
    // Rows whose declared maximum could not be verified / was exceeded, and the run's
    // own count of violations (a violation fails the run, an unverified maximum only
    // fails the row's gate eligibility).
    auto budget_violations = size_t{0u};
    auto budget_unverified_rows = size_t{0u};

    LUISA_INFO("===========================================================================================");
    LUISA_INFO("Direct-storage benchmark");
    LUISA_INFO("  {:<18}{}", "backend", backend);
    LUISA_INFO("  {:<18}{} MiB ({} byte(s))", "large_mb", opt.large_mb, large_bytes);
    LUISA_INFO("  {:<18}{} MiB ({} byte(s))", "staging_mb", opt.staging_mb, staging_bytes);
    LUISA_INFO("  {:<18}{}", "frag_count", opt.frag_count);
    LUISA_INFO("  {:<18}{}", "small_files", opt.small_files);
    LUISA_INFO("  {:<18}{}", "strict_count", opt.strict_count);
    LUISA_INFO("  {:<18}{}", "rounds", opt.rounds);
    LUISA_INFO("  {:<18}{}", "warmup", opt.warmup);
    LUISA_INFO("  {:<18}{}", "direction",
               opt.direction == Direction::Upload ? "upload"
               : opt.direction == Direction::Download ? "download"
                                                      : "both");
    LUISA_INFO("  {:<18}{}", "upload file route (requested)",
               dstorage_upload_file_io_mode_name(upload_file_io_mode));
    LUISA_INFO("  {:<18}{}", "download file route (requested)",
               dstorage_file_io_mode_name(download_file_io_mode));
    LUISA_INFO("  {:<18}{}", "supports_gdeflate", supports_gdeflate ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "supports_download", capabilities.supports_download ? "yes" : "no");
    LUISA_INFO("  {:<18}{}", "download hw-direct", capabilities.download_hardware_direct_io ? "yes" : "no");
      LUISA_INFO("  {:<18}{}", "native file download", capabilities.supports_native_file_download ? "yes" : "no");
      LUISA_INFO("  {:<18}{}", "upload host-staged", capabilities.supports_upload_host_staged_io ? "yes" : "no");
      // The plan's native-effect gate is *not* met by any current backend, and no
      // number in this recording may be read as proof that it is.  Stating the state
      // once, here, is the honest alternative to a zero counter that only proves the
      // counter was never updated.
      if (!capabilities.supports_native_file_download ||
          !capabilities.supports_native_file_upload) {
          LUISA_INFO("  {:<18}{}", "native-effect gate",
                     "NOT ESTABLISHED: this backend reports no native file route "
                     "(supports_native_file_download/upload), so there is no native row "
                     "and no zero-counter proof of a native path");
      }
    LUISA_INFO("  {:<18}{}", "temp dir", opt.dir.string());
    LUISA_INFO("  {:<18}{}", "verification", opt.verify ? "on" : "off");
    LUISA_INFO("  {:<18}{}", "csv metadata", extended_csv ? "extended" : "legacy (15 columns)");
    // ---- phase 07 --------------------------------------------------------
    LUISA_INFO("  {:<18}{}", "cache mode (requested)", cache_mode_name(opt.cache_mode));
    LUISA_INFO("  {:<18}{}", "cache mode (effective)",
               opt.cache_mode == CacheMode::Warm ? "warm-page-cache"
               : opt.cache_mode == CacheMode::Bypass ? "requested-bypass (see rows)"
                                                    : "unknown (no proven eviction)");
    LUISA_INFO("  {:<18}{}", "schedule (requested)", schedule_mode_name(opt.schedule));
    if (opt.download_staging_mb != 0u) {
        LUISA_INFO("  {:<18}{} MiB", "download staging", opt.download_staging_mb);
    }
    if (opt.download_queue_capacity != 0u) {
        LUISA_INFO("  {:<18}{}", "download queue cap", opt.download_queue_capacity);
    }
    if (opt.chunk_kb != 0u) {
        LUISA_INFO("  {:<18}{} KiB", "chunk size", opt.chunk_kb);
    }
    if (opt.ring_slots != 0u) {
        LUISA_INFO("  {:<18}{}", "ring slots", opt.ring_slots);
    }
    if (opt.io_threads_set) {
        LUISA_INFO("  {:<18}{} (configured before the first stream)", "io threads", opt.io_threads);
    }
    if (opt.growth_quantum_mb != 0u) {
        LUISA_INFO("  {:<18}{} MiB", "growth quantum", opt.growth_quantum_mb);
    }
    LUISA_INFO("  {:<18}{}", "append reservations", opt.append_count);
    LUISA_INFO("  {:<18}{}", "flush on completion", opt.flush ? "on" : "off");
    if (opt.delay_io_us_set) {
        LUISA_INFO("  {:<18}{} us through {}", "injected I/O delay", opt.delay_io_us, delay_env);
    }
    LUISA_INFO("  {:<18}{}", "stage trace", opt.trace_stages ? "on" : "off");
    if (!opt.case_filters.empty()) {
        luisa::string filters;
        for (auto const &filter : opt.case_filters) {
            if (!filters.empty()) { filters.push_back(','); }
            filters += filter;
        }
        LUISA_INFO("  {:<18}{}", "case filters", filters.c_str());
    }
    LUISA_INFO("  {:<18}{}", "build", build_mode_name());
    // ---- declared resource budgets (phase 07 acceptance) -----------------
    // The effective maxima of the route-specific semantics are printed where the
    // route is set up (they need the stream's own geometry); the pinned maximum is
    // known here already because it only depends on the requested geometry.
    auto budget_banner_cell = [](size_t requested_mb, const char *derivation) {
        return requested_mb != 0u ? luisa::format("{} MiB (requested)", requested_mb)
                                  : luisa::format("derive: {}", derivation);
    };
    LUISA_INFO("  {:<18}{}", "budget readback",
               budget_banner_cell(opt.budget_readback_mb,
                                  "--download-staging-mb / reported ring bytes")
                   .c_str());
    LUISA_INFO("  {:<18}{}", "budget device stg",
               budget_banner_cell(opt.budget_device_staging_mb,
                                  "--download-staging-mb / --staging-mb / reported")
                   .c_str());
    auto pinned_banner = luisa::format("{} byte(s) ({})", budget_pinned_bytes,
                                       budget_pinned_source);
    LUISA_INFO("  {:<18}{}", "budget pinned", pinned_banner.c_str());
    auto const depth_banner =
        opt.budget_operation_depth != 0u
            ? luisa::format("{} (requested)", opt.budget_operation_depth)
            : luisa::string{"derive: --download-queue-capacity / reported capacity / slots"};
    LUISA_INFO("  {:<18}{}", "budget op depth", depth_banner.c_str());
    auto const workers_banner =
        opt.budget_workers != 0u
            ? luisa::format("{} (requested)", opt.budget_workers)
            : luisa::string{"derive: --io-threads / reported worker count"};
    LUISA_INFO("  {:<18}{}", "budget workers", workers_banner.c_str());
    LUISA_INFO("  {:<18}{}", "budget evidence", budget_enforced_by.c_str());
    LUISA_INFO("===========================================================================================");

    luisa::vector<CaseResult> results;
    results.reserve(64u);
    auto any_failed = false;
    auto unmatched_case_filters = opt.case_filters;
    // Exact `--case` / `--only` filters: a name that matches no case of this run is
    // an error, never a silent no-op, so the caller can never believe it measured a
    // subset it did not.
    auto report_unknown_filters = [&] {
        luisa::string list;
        for (auto const &name : unmatched_case_filters) {
            if (!list.empty()) { list.push_back(','); }
            list += name;
        }
        LUISA_WARNING("--case/--only filter(s) matched no case of this run: {}.",
                      list.c_str());
    };
    auto note_case_matched = [&](std::string_view name) noexcept {
        unmatched_case_filters.erase(
            std::remove(unmatched_case_filters.begin(), unmatched_case_filters.end(),
                        std::string{name}),
            unmatched_case_filters.end());
    };
    // ---- stage trace (host markers and host-observed waits only) -----------
    // The public contract exposes no per-stage GPU timing, so every record of this
    // trace says what it really is: `host-marker` for a host interval, `host-wait`
    // for the host blocking on the stream's fence/event.  A fence-only wait can
    // never claim an exact GPU busy union, and the CSV says so in `evidence`.
    struct TraceRecord {
        std::string case_name;
        std::string phase;
        std::string evidence;
        double start_us{0.0};
        double duration_us{0.0};
        uint64_t bytes{0u};
        std::string note;
    };
    std::vector<TraceRecord> trace_records;
    auto const trace_epoch = std::chrono::steady_clock::now();
    auto trace_now_us = [&]() noexcept {
        return std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - trace_epoch)
            .count();
    };
    auto trace_add = [&](std::string_view name, std::string_view phase,
                         std::string_view evidence, double start_us, double duration_us,
                         uint64_t bytes, std::string_view note) {
        if (!opt.trace_stages) { return; }
        trace_records.push_back(TraceRecord{std::string{name}, std::string{phase},
                                             std::string{evidence}, start_us, duration_us,
                                             bytes, std::string{note}});
    };

    // All device-side resources (files, pinned ranges, streams, buffers) live in
    // this scope so that they are destroyed before the temporary directory is
    // removed: Windows refuses to delete files that are still open.
    //
    // The upload block below is the unchanged phase-01..05 benchmark: it only runs
    // when the selected direction includes upload, so `--direction download`
    // neither prepares the upload fixtures nor touches their 20 cases.
    if (want_upload) {
        std::error_code ec;
        std::filesystem::create_directories(opt.dir, ec);
        if (ec) {
            LUISA_ERROR_WITH_LOCATION("Cannot create the temporary directory \"{}\": {}",
                                      opt.dir.string(), ec.message());
            return 1;
        }

        // ---- host data ------------------------------------------------------
        // One large buffer for the single-source cases and `small_files` separate
        // 64 KiB buffers for the multi-file cases. Both are filled before any of
        // them is pinned, so `pin_memory` never sees a stale pointer.
        auto max_4k_pages = large_bytes / kFragment4K;
        auto max_64k_blocks = large_bytes / kFragment64K;
        auto frag_4k_count = std::min(opt.frag_count, max_4k_pages);
        auto frag_64k_count = std::min(opt.frag_count, max_64k_blocks);
        auto multi_count = std::min(opt.small_files, max_64k_blocks);
        auto strict_ops_count = std::min(opt.strict_count, max_64k_blocks);
        if (frag_4k_count != opt.frag_count || frag_64k_count != opt.frag_count) {
            LUISA_WARNING("--frag-count {} does not fit the {} MiB backing store; "
                          "4 KiB cases use {} request(s), 64 KiB cases use {}.",
                          opt.frag_count, opt.large_mb, frag_4k_count, frag_64k_count);
        }
        if (multi_count != opt.small_files) {
            LUISA_WARNING("--small-files {} does not fit the {} MiB destination buffer; using {}.",
                          opt.small_files, opt.large_mb, multi_count);
        }
        if (strict_ops_count != opt.strict_count) {
            LUISA_WARNING("--strict-count {} does not fit the {} MiB destination buffer; using {}.",
                          opt.strict_count, opt.large_mb, strict_ops_count);
        }

        luisa::vector<uint8_t> host_large(large_bytes);
        fill_pattern(host_large.data(), host_large.size(), 0u);

        luisa::vector<luisa::vector<uint8_t>> host_small_bufs;
        host_small_bufs.resize(multi_count);
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto &buffer = host_small_bufs[k];
            buffer.resize(kFragment64K);
            // `k + 1` keeps every small buffer's pattern distinct from the big
            // one (salt 0) and from every other small buffer.
            fill_pattern(buffer.data(), buffer.size(), k + 1u);
        }

        luisa::vector<uint8_t> verify_buf;
        if (opt.verify) { verify_buf.resize(large_bytes, kSentinel); }

        // ---- backing files --------------------------------------------------
        // Cache state of the rows (`--cache-mode`).  `warm` is the historical
        // procedure: the files are written immediately before timing, so the bytes
        // are page-cache-resident and the rows say `warm-page-cache`.  `cold` cannot
        // be proven here (no privileged drop-cache), so it *reuses* files a previous
        // process wrote and labels the effective state `unknown`; it never rewrites
        // them in this process and never claims coldness.  `bypass` keeps the warm
        // procedure but asks the file handles for uncached/direct I/O.
        auto const cold_reuse = opt.cache_mode == CacheMode::Cold;
        auto const bypass_cache = opt.cache_mode == CacheMode::Bypass;
        auto backing_is_current = [&](std::filesystem::path const &path,
                                     size_t expected_size) noexcept {
            return cold_reuse && file_size_or_max(path) == expected_size;
        };
        Clock io_clock;
        io_clock.tic();
        auto large_path = opt.dir / "large_data.bin";
        if (!backing_is_current(large_path, host_large.size())) {
            if (cold_reuse) {
                LUISA_WARNING("--cache-mode cold: \"{}\" is missing or has the wrong size, so "
                              "this run has to write it. The rows are still labelled "
                              "`unknown`, never `cold`.",
                              large_path.string());
            }
            if (!write_binary_file(large_path, host_large.data(), host_large.size())) {
                LUISA_ERROR_WITH_LOCATION("Cannot write the backing file \"{}\".", large_path.string());
                return 1;
            }
        }
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto path = small_file_path(opt.dir, k);
            if (backing_is_current(path, host_small_bufs[k].size())) { continue; }
            if (!write_binary_file(path, host_small_bufs[k].data(), host_small_bufs[k].size())) {
                LUISA_ERROR_WITH_LOCATION("Cannot write the backing file \"{}\".", path.string());
                return 1;
            }
        }
        LUISA_INFO("Backing files ready ({} MiB in \"{}\") after {:.1f} ms (cache mode {}).",
                   (large_bytes + multi_count * kFragment64K) / kMiB,
                   opt.dir.string(), io_clock.toc(), cache_mode_name(opt.cache_mode));

        // ---- streams --------------------------------------------------------
        // The *file* stream is the one that carries the requested upload route:
        // `--upload-mode host-staged` / `native` have to reach the backend through
        // `DStorageStreamOption::upload_file_io_mode` (a stream option), not only
        // through the printed banner.  The memory stream has no file side at all, so
        // it keeps the `Auto` default and is never forced.
        auto file_stream_option =
            DStorageStreamOption{DStorageStreamSource::FileSource, staging_bytes};
        file_stream_option.upload_file_io_mode = upload_file_io_mode;
        DStorageStream file_stream = create_stream(file_stream_option);
        DStorageStream mem_stream = create_stream(
            DStorageStreamOption{DStorageStreamSource::MemorySource, staging_bytes});
        if (!file_stream || !mem_stream) {
            LUISA_ERROR_WITH_LOCATION("Failed to create the DirectStorage streams.");
            return 1;
        }
        record_schedule(upload_schedule_route, file_stream, "upload file stream");
        // ---- declared resource budgets of the upload route -------------------
        // Only two semantics are declared here, and the reason is a measurement fact:
        // the upload route has no readback ring, this harness requests no upload queue
        // capacity, and every backend leaves the *upload* counter snapshot at
        // `counters_reported = false`.  Declaring a limit for those and then failing to
        // observe it would be a claim nobody measured, so they are declared `n/a` for
        // this route - the honest alternative to a fictional bound.  What is declared
        // and enforced is the device-staging maximum (the requested staging size) and
        // the harness's own pinned accounting.
        BudgetCells upload_budget;
        upload_budget.readback_req_mb = opt.budget_readback_mb;
        upload_budget.device_staging_req_mb = opt.budget_device_staging_mb;
        upload_budget.pinned_req_mb = opt.budget_pinned_mb;
        upload_budget.operation_depth_req = opt.budget_operation_depth;
        upload_budget.workers_req = opt.budget_workers;
        // `--staging-mb` is a *request* the backend resolves into its own ring geometry
        // (VK always fits at least two slots, CUDA sizes its arena from the budget), so
        // the derived maximum is the larger of the request and the geometry the stream
        // reports right here - before the first workload runs.  An explicit
        // `--budget-device-staging-mb` is asserted strictly instead.
        auto const upload_geometry_staging =
            std::max(file_stream.query_info().effective_staging_buffer_size,
                     mem_stream.query_info().effective_staging_buffer_size);
        if (opt.budget_device_staging_mb != 0u) {
            upload_budget.device_staging_bytes = opt.budget_device_staging_mb * kMiB;
        } else {
            upload_budget.device_staging_bytes = std::max(staging_bytes, upload_geometry_staging);
        }
        upload_budget.pinned_bytes = budget_pinned_bytes;
        upload_budget.source = luisa::format(
            "readback=n/a-upload-route;pinned={};device_staging={};"
            "slots=n/a-upload-route;depth=n/a-upload-route;workers=n/a-upload-route",
            budget_pinned_source,
            opt.budget_device_staging_mb != 0u
                ? "requested"
                : (upload_geometry_staging != 0u ? "derived:max(request,geometry)"
                                                 : "derived:request"));
        upload_budget.enforced_by = budget_enforced_by;
        LUISA_INFO("Upload budgets: device staging <= {} byte(s) ({}), pinned <= {} byte(s) "
                   "({}); readback/slots/depth/workers are n/a on this route.",
                   upload_budget.device_staging_bytes,
                   opt.budget_device_staging_mb != 0u
                       ? "requested"
                       : (upload_geometry_staging != 0u ? "derived:max(request,geometry)"
                                                        : "derived:request"),
                   upload_budget.pinned_bytes, budget_pinned_source.c_str());
        auto compute_stream = device.create_stream(StreamTag::COMPUTE);

        // ---- direct-storage handles ----------------------------------------
        // `--cache-mode bypass` has to reach the *file handle* (that is where a
        // backend can request uncached I/O), so the option-aware open is used; the
        // default `warm` run keeps the legacy read-only open, which is exactly what
        // the archived rows measured.
        auto open_upload_file = [&](std::filesystem::path const &path) noexcept {
            if (!bypass_cache) { return ext->open_dstorage_file(path.string()); }
            return ext->open_dstorage_file(path.string(),
                                  DStorageFileOpenOption{.bypass_os_cache = true,
                                                         .access = DStorageFileAccess::ReadOnly});
        };
        auto disk_large_file = open_upload_file(large_path);
        if (!disk_large_file) {
            LUISA_ERROR_WITH_LOCATION("Cannot open \"{}\" through the direct-storage API.", large_path.string());
            return 1;
        }
        auto host_large_pinned = ext->pin_dstorage_memory(host_large.data(), host_large.size());
        if (!host_large_pinned) {
            LUISA_ERROR_WITH_LOCATION("Cannot pin the {} byte large host buffer.", host_large.size());
            return 1;
        }
        // Harness-owned pinned memory: accounted exactly, because this is the only
        // pinned quantity the harness can honestly bound (see `budget pinned`).
        pinned_account.add(dstorage_bench::PinnedAccount::Scope::UploadFixtures,
                           host_large.size());

        luisa::vector<DStorageFile> disk_small_files;
        disk_small_files.reserve(multi_count);
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto path = small_file_path(opt.dir, k);
            auto file = open_upload_file(path);
            if (!file) {
                LUISA_ERROR_WITH_LOCATION("Cannot open \"{}\" through the direct-storage API.", path.string());
                return 1;
            }
            disk_small_files.emplace_back(std::move(file));
        }

        luisa::vector<DStorageFile> host_small_pinned;
        host_small_pinned.reserve(multi_count);
        for (auto k = size_t{0u}; k < multi_count; k++) {
            auto pinned = ext->pin_dstorage_memory(host_small_bufs[k].data(), host_small_bufs[k].size());
            if (!pinned) {
                LUISA_ERROR_WITH_LOCATION("Cannot pin the {} byte small host buffer {}.", kFragment64K, k);
                return 1;
            }
            host_small_pinned.emplace_back(std::move(pinned));
            pinned_account.add(dstorage_bench::PinnedAccount::Scope::UploadFixtures,
                               kFragment64K);
        }

        // One reusable destination for every case: the largest case writes
        // `large_bytes`, everything else only a prefix of it.
        auto dst_buf = device.create_buffer<uint8_t>(large_bytes);
        // One spec per pattern; every pattern is replayed twice (disk, then pinned
        // host memory) by the loop that materialises the case list below.
        struct PatternSpec {
            const char *disk_name;
            const char *host_name;
            luisa::vector<ReadOp> ops;
            size_t total_bytes{0u};
            size_t request_bytes{0u};
            bool multi{false};
            bool strict{false};
        };

        luisa::vector<PatternSpec> patterns;
        patterns.reserve(10u);
        auto add_pattern = [&patterns](const char *disk_name, const char *host_name,
                                       luisa::vector<ReadOp> ops,
                                       bool multi, bool strict) {
            auto total_bytes = size_t{0u};
            auto request_bytes = size_t{0u};
            for (auto const &op : ops) {
                total_bytes = std::max(total_bytes, op.dst_offset + op.size);
                request_bytes = std::max(request_bytes, op.size);
            }
            PatternSpec spec;
            spec.disk_name = disk_name;
            spec.host_name = host_name;
            spec.ops = std::move(ops);
            spec.total_bytes = total_bytes;
            spec.request_bytes = request_bytes;
            spec.multi = multi;
            spec.strict = strict;
            patterns.emplace_back(std::move(spec));
        };

        // 1. one whole-file request
        {
            luisa::vector<ReadOp> ops;
            ops.emplace_back(ReadOp{0u, 0u, 0u, large_bytes});
            add_pattern("disk_large_single_ordered", "host_large_single_ordered",
                        std::move(ops), false, false);
        }
        // 2. 16 MiB chunks in order
        {
            auto chunk_count = large_bytes / kLargeChunk;
            luisa::vector<ReadOp> ops;
            ops.reserve(chunk_count);
            for (auto i = size_t{0u}; i < chunk_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kLargeChunk, i * kLargeChunk, kLargeChunk});
            }
            add_pattern("disk_large_chunked_ordered", "host_large_chunked_ordered",
                        std::move(ops), false, false);
        }
        // 3. 16 MiB chunks with a shuffled source order
        {
            auto chunk_count = large_bytes / kLargeChunk;
            auto perm = iota_vector(chunk_count);
            deterministic_shuffle(perm, 0x123456789abcdef0ull);
            luisa::vector<ReadOp> ops;
            ops.reserve(chunk_count);
            for (auto i = size_t{0u}; i < chunk_count; i++) {
                ops.emplace_back(ReadOp{0u, perm[i] * kLargeChunk, i * kLargeChunk, kLargeChunk});
            }
            add_pattern("disk_large_chunked_unordered", "host_large_chunked_unordered",
                        std::move(ops), false, false);
        }
        // 4. back-to-back 4 KiB fragments
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_4k_count);
            for (auto i = size_t{0u}; i < frag_4k_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment4K, i * kFragment4K, kFragment4K});
            }
            add_pattern("disk_frag_4k_ordered", "host_frag_4k_ordered",
                        std::move(ops), false, false);
        }
        // 5. 4 KiB fragments scattered over the whole backing store
        {
            auto pages = iota_vector(max_4k_pages);
            deterministic_shuffle(pages, 0x4096cafeull);
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_4k_count);
            for (auto i = size_t{0u}; i < frag_4k_count; i++) {
                ops.emplace_back(ReadOp{0u, pages[i] * kFragment4K, i * kFragment4K, kFragment4K});
            }
            add_pattern("disk_frag_4k_unordered", "host_frag_4k_unordered",
                        std::move(ops), false, false);
        }
        // 6. back-to-back 64 KiB fragments
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_64k_count);
            for (auto i = size_t{0u}; i < frag_64k_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_frag_64k_ordered", "host_frag_64k_ordered",
                        std::move(ops), false, false);
        }
        // 7. 64 KiB fragments scattered over the whole backing store
        {
            auto blocks = iota_vector(max_64k_blocks);
            deterministic_shuffle(blocks, 0x6400beefull);
            luisa::vector<ReadOp> ops;
            ops.reserve(frag_64k_count);
            for (auto i = size_t{0u}; i < frag_64k_count; i++) {
                ops.emplace_back(ReadOp{0u, blocks[i] * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_frag_64k_unordered", "host_frag_64k_unordered",
                        std::move(ops), false, false);
        }
        // 8. one 64 KiB request per file, in file order
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(multi_count);
            for (auto i = size_t{0u}; i < multi_count; i++) {
                ops.emplace_back(ReadOp{i, 0u, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_multifile_64k_ordered", "host_multibuf_64k_ordered",
                        std::move(ops), true, false);
        }
        // 9. one 64 KiB request per file, in shuffled file order
        {
            auto perm = iota_vector(multi_count);
            deterministic_shuffle(perm, 0x5a11f11eull);
            luisa::vector<ReadOp> ops;
            ops.reserve(multi_count);
            for (auto i = size_t{0u}; i < multi_count; i++) {
                ops.emplace_back(ReadOp{perm[i], 0u, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_multifile_64k_unordered", "host_multibuf_64k_unordered",
                        std::move(ops), true, false);
        }
        // 10. one 64 KiB request per submission, synchronizing in between
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(strict_ops_count);
            for (auto i = size_t{0u}; i < strict_ops_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_pattern("disk_frag_64k_strict_ordered", "host_frag_64k_strict_ordered",
                        std::move(ops), false, true);
        }

        // The ten disk -> GPU cases first, then the very same ten from pinned host
        // memory, so the table reads as a list of A/B pairs.
        luisa::vector<Case> cases;
        cases.reserve(20u);
        auto make_cases = [&cases, &patterns](CaseSource source) {
            for (auto const &spec : patterns) {
                Case c;
                c.name = luisa::string{source == CaseSource::Disk ? spec.disk_name : spec.host_name};
                c.pattern = pattern_label(source == CaseSource::Disk ? spec.disk_name
                                                                     : spec.host_name);
                c.source = source;
                c.ops = spec.ops;
                c.total_bytes = spec.total_bytes;
                c.request_bytes = spec.request_bytes;
                c.multi = spec.multi;
                c.strict = spec.strict;
                cases.emplace_back(std::move(c));
            }
        };
        make_cases(CaseSource::Disk);
        make_cases(CaseSource::Host);

        LUISA_ASSERT(cases.size() == 20u, "Expected 20 benchmark cases, built {}.", cases.size());

        // ---- command construction -------------------------------------------
        // `file_index == 0` addresses the big file/buffer; the multi-file cases
        // address the per-file 64 KiB handles instead.
        auto source_of = [&](const Case &c, const ReadOp &op) -> const DStorageFile & {
            if (c.source == CaseSource::Disk) {
                return c.multi ? disk_small_files[op.file_index] : disk_large_file;
            }
            return c.multi ? host_small_pinned[op.file_index] : host_large_pinned;
        };
        auto stream_of = [&](const Case &c) -> DStorageStream & {
            return c.source == CaseSource::Disk ? file_stream : mem_stream;
        };
        auto append_command = [&](DStorageCommandList &list, const Case &c, const ReadOp &op) noexcept {
            list << source_of(c, op)
                        .view(op.src_offset, op.size)
                        .copy_to(dst_buf.view(op.dst_offset, op.size));
        };
    auto append_batch_entry = [&](DStorageReadBatchBuilder &builder,
                                  const Case &c, const ReadOp &op) noexcept {
        builder.add(source_of(c, op).view(op.src_offset, op.size),
                    dst_buf.view(op.dst_offset, op.size));
    };
    auto build_batched = [&](const Case &c) {
        DStorageCommandList list;
        if (opt.batch) {
            // The phase-1 batched path: one command for the whole case, so the
            // per-request command allocation and the per-request virtual dispatch
            // disappear from the recording cost.
            DStorageReadBatchBuilder builder;
            builder.reserve(c.ops.size());
            builder.set_unordered(opt.batch_unordered);
            builder.set_tag(1u);
            for (auto const &op : c.ops) { append_batch_entry(builder, c, op); }
            list << builder.build();
            return list;
        }
        list.reserve(c.ops.size(), 0u);
        for (auto const &op : c.ops) { append_command(list, c, op); }
        return list;
    };
        auto build_strict = [&](const Case &c) {
            luisa::vector<DStorageCommandList> lists;
            lists.reserve(c.ops.size());
            for (auto const &op : c.ops) {
                DStorageCommandList list;
                list.reserve(1u, 0u);
                append_command(list, c, op);
                lists.emplace_back(std::move(list));
            }
            return lists;
        };
        // Recording happens before `tic()`: only submission + execution is timed.  The
        // recording cost has its own `encode_ms`, and the queue backlog of the
        // submission is sampled right after `commit()` - i.e. around the commit, not
        // after the wait, where it would always read "empty".
        auto run_timed = [&](const Case &c, QueuePeak &peak) {
            auto &stream = stream_of(c);
            RunSample sample;
            sample.start_us = trace_now_us();
            Clock encode_clock;
            encode_clock.tic();
            if (c.strict) {
                auto lists = build_strict(c);
                sample.encode_ms = encode_clock.toc();
                Clock clock;
                clock.tic();
                if (!opt.trace_stages) {
                    // Historical performance path: exactly one submit+wait per
                    // strict request and no instrumentation between them.
                    for (auto &list : lists) {
                        stream << list.commit() << synchronize();
                    }
                } else {
                    sample.request_ms.reserve(lists.size());
                    for (auto &list : lists) {
                        Clock request_clock;
                        request_clock.tic();
                        Clock submit_clock;
                        submit_clock.tic();
                        stream << list.commit();
                        sample.submit_ms += submit_clock.toc();
                        Clock wait_clock;
                        wait_clock.tic();
                        stream << synchronize();
                        sample.wait_ms += wait_clock.toc();
                        sample.request_ms.push_back(request_clock.toc());
                        peak.sample(stream.query_queue_status());
                    }
                }
                sample.total_ms = clock.toc();
                return sample;
            }
            auto list = build_batched(c);
            sample.encode_ms = encode_clock.toc();
            Clock clock;
            clock.tic();
            if (!opt.trace_stages) {
                // Keep the old upload gate free of diagnostic clock/query calls.
                stream << list.commit() << synchronize();
                sample.total_ms = clock.toc();
                return sample;
            }
            Clock submit_clock;
            submit_clock.tic();
            stream << list.commit();
            sample.submit_ms = submit_clock.toc();
            peak.sample(stream.query_queue_status());
            Clock wait_clock;
            wait_clock.tic();
            stream << synchronize();
            sample.wait_ms = wait_clock.toc();
            sample.total_ms = clock.toc();
            return sample;
        };
        auto run_once = [&](const Case &c) noexcept {
            auto &stream = stream_of(c);
            if (c.strict) {
                auto lists = build_strict(c);
                for (auto &list : lists) { stream << list.commit() << synchronize(); }
            } else {
                auto list = build_batched(c);
                stream << list.commit() << synchronize();
            }
        };
        // Replay the case once onto a sentinel-filled destination *after* the timed
        // rounds and compare the readback with the host-side source bytes.  Every
        // byte the case must not write is checked too: the gaps between requested
        // ranges and the whole destination tail past the payload have to remain
        // sentinel (no bounded window - an overrun later in the destination is
        // exactly what the guard exists for).
        auto verify_case = [&](const Case &c) -> VerifyOutcome {
            VerifyOutcome outcome;
            auto total_bytes = c.total_bytes;
            // The whole destination tail is part of the guard contract.  Limiting
            // this to a small window would let an overrun anywhere later in the
            // destination escape verification (notably the multi-file cases).
            auto guard_extent = large_bytes;
            std::memset(verify_buf.data(), kSentinel, guard_extent);
            compute_stream << dst_buf.view(0u, guard_extent)
                                  .copy_from(luisa::span{verify_buf.data(), guard_extent})
                          << synchronize();
            run_once(c);
            compute_stream << dst_buf.view(0u, guard_extent)
                                  .copy_to(luisa::span{verify_buf.data(), guard_extent})
                          << synchronize();
            // Every requested destination range, byte for byte, and - afterwards -
            // every byte *between* the requested ranges.  The ranges are sorted by
            // destination offset so the gaps can be checked without a coverage mask
            // (a whole-buffer mask would cost the payload size again).
            auto order = iota_vector(c.ops.size());
            luisa::sort(order.begin(), order.end(), [&c](size_t a, size_t b) noexcept {
                return c.ops[a].dst_offset < c.ops[b].dst_offset;
            });
            auto verify_gap = [&](size_t begin, size_t end) noexcept {
                auto const bytes = luisa::span<const uint8_t>{
                    verify_buf.data() + begin, end - begin};
                if (all_bytes_are(bytes, kSentinel)) {
                    // Count the range once, not with one branch/increment per byte.
                    outcome.guard_bytes += bytes.size();
                    return true;
                }
                auto at = begin;
                while (at < end && verify_buf[at] == kSentinel) { at++; }
                LUISA_WARNING("verification FAILED for \"{}\": non-requested byte {} "
                              "(inside the payload window) was modified: expected "
                              "sentinel 0x{:02x}, got 0x{:02x}.",
                              c.name.c_str(), at, static_cast<uint32_t>(kSentinel),
                              static_cast<uint32_t>(verify_buf[at]));
                outcome.guard_ok = false;
                return false;
            };
            auto covered_end = size_t{0u};
            for (auto index : order) {
                auto const &op = c.ops[index];
                if (op.dst_offset + op.size > total_bytes) {
                    LUISA_WARNING("verification FAILED for \"{}\": request {} ends at {} "
                                  "byte(s), past the {} byte payload window.",
                                  c.name.c_str(), index, op.dst_offset + op.size, total_bytes);
                    outcome.ok = false;
                    return outcome;
                }
                if (op.dst_offset > covered_end &&
                    !verify_gap(covered_end, op.dst_offset)) {
                    return outcome;
                }
                covered_end = std::max(covered_end, op.dst_offset + op.size);
                auto *expected = c.multi
                                     ? host_small_bufs[op.file_index].data() + op.src_offset
                                     : host_large.data() + op.src_offset;
                auto *got = verify_buf.data() + op.dst_offset;
                if (std::memcmp(got, expected, op.size) == 0) { continue; }
                auto at = size_t{0u};
                while (at < op.size && got[at] == expected[at]) { at++; }
                LUISA_WARNING("verification FAILED for \"{}\": request {} (source {}, "
                              "destination offset {}, size {}), first mismatch at byte {}: "
                              "expected 0x{:02x}, got 0x{:02x}.",
                              c.name.c_str(), index, op.file_index, op.dst_offset, op.size, at,
                              static_cast<uint32_t>(expected[at < op.size ? at : op.size - 1u]),
                              static_cast<uint32_t>(got[at < op.size ? at : op.size - 1u]));
                outcome.ok = false;
                return outcome;
            }
            if (covered_end < total_bytes &&
                !verify_gap(covered_end, total_bytes)) {
                return outcome;
            }
            auto tail_bytes = guard_extent - total_bytes;
            auto const tail = luisa::span<const uint8_t>{
                verify_buf.data() + total_bytes, tail_bytes};
            if (!all_bytes_are(tail, kSentinel)) {
                auto at = total_bytes;
                while (at < guard_extent && verify_buf[at] == kSentinel) { at++; }
                LUISA_WARNING("verification FAILED for \"{}\": tail byte {} after the "
                              "payload was modified: expected sentinel 0x{:02x}, got "
                              "0x{:02x}.",
                              c.name.c_str(), at, static_cast<uint32_t>(kSentinel),
                              static_cast<uint32_t>(verify_buf[at]));
                outcome.guard_ok = false;
                return outcome;
            }
            outcome.guard_bytes += tail_bytes;
            return outcome;
        };

        // ---- run -------------------------------------------------------------
        luisa::string rule;
        rule.reserve(155u);
        for (auto i = 0u; i < 155u; i++) { rule.push_back('-'); }
        LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>12}|{:>7}",
                   "Case", "Source", "Pattern", "Reqs", "ReqSize", "TotalMiB",
                   "First(ms)", "Min(ms)", "Med(ms)", "Mean(ms)", "Max(ms)",
                   "Med(GB/s)", "Req/s", "Verify");
        LUISA_INFO("{}", rule.c_str());

        // Committed logical size of the case's own file handle (0 for a pinned host
        // row, which is not a file).  Sampled around the timed rounds so a
        // growth/append row shows what it committed.
        auto committed_size_of = [&](Case const &c) noexcept -> size_t {
            if (c.source != CaseSource::Disk) { return 0u; }
            return ext->query_dstorage_file_info(source_of(c, c.ops.front())).committed_logical_size;
        };
        for (auto const &c : cases) {
            if (!case_selected(opt.case_filters, c.name.c_str())) { continue; }
            note_case_matched(c.name.c_str());
            QueuePeak peak;
            // The explicitly labelled cold-first submission runs before the warmup,
            // is reported in `cold_first_ms`, and is excluded from every warmup/timed
            // statistic - `first_ms` keeps its historical meaning (the first warmup
            // submission, or the first timed one with `--warmup 0`).
            auto cold_first_ms = 0.0;
            auto first_ms = 0.0;
            auto first_recorded = false;
            auto encode_ms_sum = 0.0;
            luisa::vector<double> samples;
            samples.reserve(opt.rounds);
            std::vector<double> latency_samples;
            // Strict cases sample every `submit + synchronize()` pair, so their
            // percentiles describe per-request latency; every other case samples the
            // whole round.
            latency_samples.reserve(c.strict ? opt.rounds * c.ops.size() : opt.rounds);
            auto const committed_before = committed_size_of(c);
            // Per-case counter baseline: sampled **before the cold-first round** of
            // this case, so the exported counters are the activity of this workload
            // only - never the process-lifetime total of the shared upload stream
            // that the previous 19 cases already advanced.  The matching "after"
            // snapshot is taken after the last *timed* round and before the off-clock
            // verification replay (see below).
            auto const counter_info_before = stream_of(c).query_info();
            auto run_round = [&](bool timed, const char *phase) {
                auto sample = run_timed(c, peak);
                // Stage trace: the three host intervals of this submission.  The
                // encode interval is command recording (never a transfer), the
                // commit interval is `Stream::operator<<` returning, and the wait
                // interval is the host blocking on the stream's fence/event.
                trace_add(c.name.c_str(), phase, "host-marker", sample.start_us,
                          sample.encode_ms * 1e3, c.total_bytes, "command recording");
                trace_add(c.name.c_str(), phase, "host-marker",
                          sample.start_us + sample.encode_ms * 1e3,
                          sample.submit_ms * 1e3, c.total_bytes, "commit");
                trace_add(c.name.c_str(), phase, "host-wait",
                          sample.start_us + (sample.encode_ms + sample.submit_ms) * 1e3,
                          sample.wait_ms * 1e3, c.total_bytes, "synchronize");
                // `first_ms` is the first *warmup* round (or the first timed one),
                // exactly as before; the cold-first round never claims it.
                if (!first_recorded) {
                    first_ms = sample.total_ms;
                    first_recorded = true;
                }
                if (!timed) { return; }
                encode_ms_sum += sample.encode_ms;
                samples.push_back(sample.total_ms);
                if (c.strict && opt.trace_stages) {
                    for (auto value : sample.request_ms) { latency_samples.push_back(value); }
                } else {
                    latency_samples.push_back(sample.total_ms);
                }
            };
            cold_first_ms = -1.0;
            if (opt.cold_first) {
                auto const cold_sample = run_timed(c, peak);
                cold_first_ms = cold_sample.total_ms;
                if (opt.trace_stages) {
                    trace_add(c.name.c_str(), "cold-first", "host-marker",
                              cold_sample.start_us, cold_first_ms * 1e3, c.total_bytes,
                              "explicit pre-warmup submission (excluded from statistics)");
                }
            }
            for (auto w = size_t{0u}; w < opt.warmup; w++) { run_round(false, "warmup"); }
            for (auto r = size_t{0u}; r < opt.rounds; r++) { run_round(true, "timed"); }
            auto const committed_after = committed_size_of(c);
            // The counter delta ends here, i.e. *before* the verification replay:
            // that replay is explicitly off the clock and must not appear in a
            // counter that a gate or a derived throughput is compared against.
            auto const counter_info_after = stream_of(c).query_info();
            auto stats = summarize(std::move(samples));
            auto const percentiles = dstorage_bench::latency_percentiles(latency_samples);
            // Final backlog of the case's own stream, sampled once the last timed
            // round retired.  A value, never a duration.
            auto const final_status = stream_of(c).query_queue_status();
            auto const verify_start_us = trace_now_us();
            Clock verify_clock;
            verify_clock.tic();
            auto outcome = opt.verify ? verify_case(c) : VerifyOutcome{};
            auto verify_ms = verify_clock.toc();
            trace_add(c.name.c_str(), "verify", "host-marker", verify_start_us,
                      verify_ms * 1e3, c.total_bytes,
                      "sentinel replay + byte comparison (off the clock)");
            auto verified = outcome.ok && outcome.guard_ok;
            any_failed = any_failed || (opt.verify && !verified);

            CaseResult result;
            result.name = c.name;
            result.source = luisa::string{c.source == CaseSource::Disk ? "disk" : "host"};
            result.pattern = c.pattern;
            result.requests = c.ops.size();
            result.request_bytes = c.request_bytes;
            result.total_bytes = c.total_bytes;
            result.first_ms = first_ms;
            result.min_ms = stats.min;
            result.median_ms = stats.median;
            result.mean_ms = stats.mean;
            result.max_ms = stats.max;
            // Decimal GB/s: bytes / nanoseconds, and 1 ms == 1e6 ns.
            result.gbps = stats.median > 0.0
                              ? static_cast<double>(c.total_bytes) / (stats.median * 1e6)
                              : 0.0;
            result.requests_per_s = stats.median > 0.0
                                        ? static_cast<double>(c.ops.size()) / (stats.median * 1e-3)
                                        : 0.0;
            result.verified = verified;

            result.verify_ms = verify_ms;
            // ---- phase 07 measurement report ------------------------------
            result.cold_first_ms = cold_first_ms;
            result.p50_ms = percentiles.p50;
            result.p95_ms = percentiles.p95;
            result.p99_ms = percentiles.p99;
            result.latency_samples = percentiles.samples;
            result.latency_basis = latency_basis_label(c.strict && opt.trace_stages,
                                                       percentiles);
            result.encode_ms = opt.rounds == 0u
                                   ? -1.0
                                   : encode_ms_sum / static_cast<double>(opt.rounds);
            result.peak_pending_requests = peak.pending_requests;
            result.peak_pending_bytes = peak.pending_bytes;
            result.min_available_slots = peak.min_available_slots;
            // Not every run samples the queue: the default performance path submits
            // with no diagnostic query in between, so the three cells above are only
            // written when this row really sampled `query_queue_status()`.
            result.queue_sampled = peak.sampled;
            result.committed_before_bytes = committed_before;
            result.committed_after_bytes = committed_after;
            result.guard_bytes = outcome.guard_bytes;
            result.guard_ok = outcome.guard_ok;
            result.cache_mode_requested = cache_mode_name(opt.cache_mode);
            result.schedule_requested = schedule_mode_name(opt.schedule);
            result.reference = "n/a";
            if (extended_csv) {
                // The upload rows carry the same column set as the download rows, but
                // the two route columns are *not* the same thing:
                //  * `requested_*` is the mode this run asked the stream for;
                //  * `selected_*` is the per-file report of `query_file_info()` for
                //    the case's own source handle.
                // Only a disk source has a file handle to report.  A pinned host
                // source is *not* a file, so `query_file_info()` is never called on
                // it and the row says so explicitly.
                result.direction = "upload";
                result.destination = "device-buffer";
                result.file_mode = "read";
                result.host_mode = c.source == CaseSource::Disk ? "none" : "pinned";
                result.requested_upload_mode =
                    luisa::string{dstorage_upload_file_io_mode_name(upload_file_io_mode)};
                result.requested_download_mode =
                    luisa::string{dstorage_file_io_mode_name(download_file_io_mode)};
                result.final_pending_requests = final_status.pending_requests;
                result.final_available_slots = final_status.available_slots;
                result.final_pending_bytes = final_status.pending_bytes;
                // The post-timed snapshot already carries the stream geometry, the
                // schedule and the timestamp report, so it is reused here instead of
                // querying the stream a third time.
                auto const &stream_info = counter_info_after;
                result.stream_type = luisa::string{
                    dstorage_stream_type_name(stream_info.type)};
                result.native_upload_stream = stream_info.native_upload_stream_registered;
                result.native_download_stream = stream_info.native_download_stream_registered;
                result.ul_staging_bytes = stream_info.effective_staging_buffer_size;
                result.dl_ring_slots = stream_info.effective_download_ring_slots;
                result.dl_queue_capacity = stream_info.effective_download_queue_capacity;
                result.dl_chunk_bytes = stream_info.effective_download_chunk_size;
                result.dl_staging_bytes = stream_info.effective_download_staging_buffer_size;
                result.io_threads = stream_info.effective_io_threads;
                result.schedule_effective =
                    luisa::string{schedule_report_name(stream_info.schedule)};
                result.timestamp_source =
                    luisa::string{timestamp_source_name(stream_info.timestamp_source)};
                result.timestamp_valid_bits = stream_info.timestamp_valid_bits;
                // Per-case delta (see the two snapshots above), never the
                // process-lifetime total of the shared stream.
                result.counters_reported =
                    counter_info_before.counters_reported &&
                    counter_info_after.counters_reported;
                result.counter_validity_mask =
                    counter_mask_and(counter_info_before, counter_info_after);
                result.counters =
                    counter_delta(counter_info_before.counters,
                                  counter_info_after.counters);
                  result.counter_scope = "per-case-delta(cold-first+warmup+timed)";
                  result.counter_peak_scope = "stream-lifetime";
                  if (c.source == CaseSource::Disk) {
                    auto file_info = ext->query_dstorage_file_info(source_of(c, c.ops.front()));
                    result.selected_upload_mode = luisa::string{
                        dstorage_upload_file_io_mode_name(file_info.selected_upload_mode)};
                    result.selected_download_mode = luisa::string{
                        dstorage_file_io_mode_name(file_info.selected_download_mode)};
                    result.hardware_direct_upload = file_info.hardware_direct_upload;
                    result.hardware_direct_download = file_info.hardware_direct_download;
                    result.committed_bytes = file_info.committed_logical_size;
                    result.reserved_bytes = file_info.reserved_size;
                    result.growth_failed = file_info.growth_failed;
                    result.route_limited = file_info.route_limited_by_mapping_coherence;
                    result.upload_offset_alignment = file_info.upload_file_offset_alignment;
                    result.download_offset_alignment = file_info.download_file_offset_alignment;
                    result.download_size_alignment = file_info.download_file_size_alignment;
                    // The *effective* cache state is a backend report: `bypass` only
                    // becomes `hardware-direct` when the file really proves direct
                    // I/O; otherwise it stays `unproven-buffered`, and `cold` can only
                    // ever be `unknown` here (no proven eviction).
                    result.cache_mode_effective =
                        opt.cache_mode == CacheMode::Warm ? "warm-page-cache"
                        : opt.cache_mode == CacheMode::Cold ? "unknown"
                        : (file_info.hardware_direct_upload ? "hardware-direct"
                                                            : "unproven-buffered");
                } else {
                    // A pinned host range is a `MemorySource`, not a file: it has no
                    // file route, and `query_file_info()` is a *file* query.  The
                    // columns keep the `n/a` defaults and the note says why.
                    result.selected_upload_mode = "n/a";
                    result.selected_download_mode = "n/a";
                    // No file handle at all -> no page-cache state, in *every*
                    // mode.  Claiming `warm-page-cache` here used to be a label a
                    // pinned host range cannot have.
                    result.cache_mode_effective = "n/a";
                    result.note = "pinned host source: no file handle, so the cache "
                                  "state is n/a and there is no file route to report";
                }
            }

            // ---- explicit guard / gate eligibility ------------------------
            // An upload row always has a real guard: every gap inside the payload
            // window *and* the whole destination tail are re-checked as sentinel.
            result.guard_measured = true;
            // A reported `d2h_bytes` on an upload row would mean the backend moved
            // data the wrong way.  The bit of `DStorageCounterField::D2hBytes` in
            // the validity mask is what makes the zero meaningful: an unreported
            // counter is *not* evidence of zero activity.
            if (result.counters_reported &&
                counter_case_reported(result.counter_validity_mask,
                                      DStorageCounterField::D2hBytes) &&
                result.counters.d2h_bytes != 0u) {
                LUISA_WARNING("upload case \"{}\": the backend reports {} device->host "
                              "byte(s) for an upload workload; the native-effect check "
                              "fails, so this row is not gate-eligible.",
                              result.name.c_str(), result.counters.d2h_bytes);
                result.counter_anomaly = true;
            }
            // ---- declared resource budgets --------------------------------
            // Enforced *after* the case, from this row's own effective geometry: the
            // upload ring the stream really allocated and the harness's own pinned
            // accounting.  The four `n/a` semantics are the ones this route makes no
            // bounded claim about (see the upload budget declaration above).
            result.budget = upload_budget;
            result.budget.harness_pinned_peak_bytes = pinned_account.bytes();
            {
                // Read the geometry from the stream report itself (always available)
                // rather than from `ul_staging_bytes`, which the legacy 15-column layout
                // does not fill in.  A reported `0` staging size means "the backend does
                // not report its geometry", not "nothing was staged": an upload stream
                // always stages.  Passing it as a measured zero would turn an unobserved
                // geometry into a passing bound, so it is *unverified* instead.
                auto const upload_staging_observed =
                    static_cast<size_t>(counter_info_after.effective_staging_buffer_size);
                auto const staging_known = upload_staging_observed != 0u;
                auto const staging_state = classify_budget(
                    result.budget.device_staging_bytes, upload_staging_observed,
                    staging_known);
                auto const pinned_state = classify_budget(
                    result.budget.pinned_bytes, result.budget.harness_pinned_peak_bytes, true);
                auto const budget_evaluation = evaluate_budget({
                    {"readback", BudgetCheck::NotApplicable, 0u, 0u},
                    {"device_staging", staging_state, result.budget.device_staging_bytes,
                     upload_staging_observed},
                    {"pinned", pinned_state, result.budget.pinned_bytes,
                     result.budget.harness_pinned_peak_bytes},
                    {"slots", BudgetCheck::NotApplicable, 0u, 0u},
                    {"depth", BudgetCheck::NotApplicable, 0u, 0u},
                    {"workers", BudgetCheck::NotApplicable, 0u, 0u},
                });
                result.budget.status = budget_evaluation.status;
                result.budget.ok = budget_evaluation.ok;
                if (budget_evaluation.violated) {
                    budget_violations++;
                    result.counter_anomaly = true;
                    LUISA_WARNING("upload case \"{}\": a declared resource budget was "
                                  "exceeded ({}); the row is not gate-eligible and the "
                                  "run fails.",
                                  result.name.c_str(), result.budget.status.c_str());
                } else if (!budget_evaluation.ok) {
                    budget_unverified_rows++;
                    LUISA_WARNING("upload case \"{}\": a declared resource budget could not "
                                  "be verified ({}); the row is not gate-eligible. An explicit "
                                  "--budget-device-staging-mb / --budget-pinned-mb declares the "
                                  "maximum, but a staging size the backend does not report stays "
                                  "unverifiable - this run does not claim it.",
                                  result.name.c_str(), result.budget.status.c_str());
                }
            }
            result.gate_eligible = opt.verify && verified && !result.counter_anomaly &&
                                   result.budget.ok && !opt.trace_stages;
            // An instrumented row is reported (and useful for a latency breakdown) but
            // it is not a performance configuration: `--trace-stages` adds a clock and
            // a queue query inside every submission, so the row is `diagnostic` and
            // never part of a gate.
            result.diagnostic = opt.trace_stages;
            // The upload file route really produced a measured row, so it is the route
            // a requested `--schedule` has to be verified against.
            upload_schedule_route.measured = true;

            LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.2f}|{:>12.1f}|{:>7}",
                       result.name.c_str(), result.source.c_str(), result.pattern.c_str(),
                       result.requests, result.request_bytes,
                       static_cast<double>(result.total_bytes) / static_cast<double>(kMiB),
                       result.first_ms, result.min_ms, result.median_ms,
                       result.mean_ms, result.max_ms, result.gbps, result.requests_per_s,
                       verify_text(opt.verify, result.verified));
            results.emplace_back(std::move(result));
        }
        LUISA_INFO("{}", rule.c_str());
        // The upload block has no `--delay-io-us` gate: the option is gated per
        // selected backend *file-download* row, and an upload-only selection rejects
        // it outright (see the option validation in `main`).
    }// <- DStorageFile / Stream / pin handles die here, before the files are removed

    // ---- download workloads (device -> host), opt-in ----------------------
    // Everything below is the phase-06 direction: one device buffer filled with the
    // very same deterministic pattern the upload cases read, one Download stream and
    // one destination per workload.  Verification compares the published bytes *and*
    // every byte the workload must not touch (the fixed-file prefix/suffix guard, the
    // zero-filled reservation gap, the untouched host tail).
    if (want_download) {
        // The upload fixture block above has ended; its pins are no longer live.
        pinned_account.clear(dstorage_bench::PinnedAccount::Scope::UploadFixtures);
        std::error_code dl_ec;
        std::filesystem::create_directories(opt.dir, dl_ec);
        if (dl_ec) {
            LUISA_ERROR_WITH_LOCATION("Cannot create the temporary directory \"{}\": {}",
                                      opt.dir.string(), dl_ec.message());
            return 1;
        }
        luisa::vector<uint8_t> dl_pattern(large_bytes);
        fill_pattern(dl_pattern.data(), dl_pattern.size(), 0u);
        // Prefix of the positioned-grow workload: a *different* deterministic
        // pattern, so a lost prefix cannot masquerade as a correct one.
        luisa::vector<uint8_t> dl_prefix(kGapPrefixBytes);
        fill_pattern(dl_prefix.data(), dl_prefix.size(), 0x5150u);
        auto const dl_guard_bytes = opt.download_guard_mb * kMiB;

        auto dl_compute_stream = device.create_stream(StreamTag::COPY);
        auto dl_src_buf = device.create_buffer<uint8_t>(large_bytes);
        dl_compute_stream << dl_src_buf.copy_from(
                                 luisa::span<const uint8_t>{dl_pattern.data(),
                                                            dl_pattern.size()})
                          << synchronize();
        DStorageStream dl_stream = create_stream(DStorageStreamOption{
            .source = DStorageStreamSource::FileSource,
            .staging_buffer_size = staging_bytes,
            .type = DStorageStreamType::Download,
            .download_file_io_mode = download_file_io_mode,
            // `--download-staging-mb` / `--download-queue-capacity` / `--chunk-kb` /
            // `--ring-slots`: 0 keeps the backend default, so a run without these
            // options measures exactly the same stream geometry as before.
            .download_staging_buffer_size = opt.download_staging_mb * kMiB,
            .download_queue_capacity = static_cast<uint32_t>(opt.download_queue_capacity),
            .download_chunk_size = opt.chunk_kb * 1024u,
            .download_ring_slots = static_cast<uint32_t>(opt.ring_slots)});
        if (!dl_stream) {
            LUISA_ERROR_WITH_LOCATION("Failed to create the DirectStorage download stream.");
            return 1;
        }
        record_schedule(download_schedule_route, dl_stream, "download stream");
        auto const dl_stream_info = dl_stream.query_info();
        LUISA_INFO("Download stream route: type = {}, ring = {} slot(s), chunk = {} byte(s), "
                   "budget = {} byte(s), queue capacity = {}, io threads = {}{}.",
                   dstorage_stream_type_name(dl_stream_info.type),
                   dl_stream_info.effective_download_ring_slots,
                   dl_stream_info.effective_download_chunk_size,
                   dl_stream_info.effective_download_staging_buffer_size,
                   dl_stream_info.effective_download_queue_capacity,
                   dl_stream_info.effective_io_threads,
                   dl_stream_info.effective_download_ring_slots == 0u
                       ? " (all zero = the backend does not report its geometry)"
                       : "");
        // ---- declared resource budgets of the download route -----------------
        // Derived *here*, i.e. after `create_stream()` (the effective geometry is only
        // known then) and before the first workload runs.  Never from an observed peak:
        // a peak may only enforce a maximum, never define it.
        auto const dl_geometry_staging =
            dl_stream_info.effective_download_staging_buffer_size;
        auto const dl_geometry_slots =
            static_cast<size_t>(dl_stream_info.effective_download_ring_slots);
        auto const dl_geometry_capacity =
            static_cast<size_t>(dl_stream_info.effective_download_queue_capacity);
        auto const dl_geometry_workers =
            static_cast<size_t>(dl_stream_info.effective_io_threads);
        BudgetCells download_budget;
        download_budget.readback_req_mb = opt.budget_readback_mb;
        download_budget.device_staging_req_mb = opt.budget_device_staging_mb;
        download_budget.pinned_req_mb = opt.budget_pinned_mb;
        download_budget.operation_depth_req = opt.budget_operation_depth;
        download_budget.workers_req = opt.budget_workers;
        // `--download-staging-mb` / `--download-queue-capacity` / `--io-threads` are
        // *requests*: the public contract says the reported effective geometry is what a
        // request "resolves to", and a backend may add a minimum (VK always fits at
        // least two ring slots into the budget, CUDA sizes its ring from the budget).
        // A derived default therefore never declares less than the geometry the backend
        // itself reported *before the workloads*, which keeps a legitimate resolution
        // from looking like a violation.  An explicit `--budget-*` is different: that is
        // the caller asserting a maximum, and it is enforced strictly.
        auto const derived_staging_bytes = std::max(
            opt.download_staging_mb * kMiB, dl_geometry_staging);
        auto const budget_source_of = [](size_t request, size_t geometry) {
            if (request != 0u && geometry != 0u) {
                return luisa::string{"derived:max(request,geometry)"};
            }
            if (request != 0u) { return luisa::string{"derived:request"}; }
            if (geometry != 0u) { return luisa::string{"derived:geometry"}; }
            return luisa::string{"unavailable"};
        };
        auto readback_source = luisa::string{"unavailable"};
        if (opt.budget_readback_mb != 0u) {
            download_budget.readback_bytes = opt.budget_readback_mb * kMiB;
            readback_source = "requested";
        } else if (derived_staging_bytes != 0u) {
            download_budget.readback_bytes = derived_staging_bytes;
            readback_source =
                budget_source_of(opt.download_staging_mb * kMiB, dl_geometry_staging);
        }
        auto staging_source = luisa::string{"unavailable"};
        if (opt.budget_device_staging_mb != 0u) {
            download_budget.device_staging_bytes = opt.budget_device_staging_mb * kMiB;
            staging_source = "requested";
        } else if (derived_staging_bytes != 0u) {
            download_budget.device_staging_bytes = derived_staging_bytes;
            staging_source =
                budget_source_of(opt.download_staging_mb * kMiB, dl_geometry_staging);
        }
        auto slots_source = luisa::string{"unavailable"};
        if (opt.ring_slots != 0u || dl_geometry_slots != 0u) {
            download_budget.slots = std::max(opt.ring_slots, dl_geometry_slots);
            slots_source = budget_source_of(opt.ring_slots, dl_geometry_slots);
        }
        auto depth_source = luisa::string{"unavailable"};
        if (opt.budget_operation_depth != 0u) {
            download_budget.operation_depth = opt.budget_operation_depth;
            depth_source = "requested";
        } else if (opt.download_queue_capacity != 0u || dl_geometry_capacity != 0u) {
            download_budget.operation_depth =
                std::max(opt.download_queue_capacity, dl_geometry_capacity);
            depth_source = budget_source_of(opt.download_queue_capacity, dl_geometry_capacity);
        } else if (download_budget.slots != 0u) {
            // A ring of N slots can never have more than N operations outstanding, so the
            // slot count is a derivable upper bound when the backend reports no queue
            // capacity at all.
            download_budget.operation_depth = download_budget.slots;
            depth_source = "derived:slots";
        }
        auto workers_source = luisa::string{"unavailable"};
        if (opt.budget_workers != 0u) {
            download_budget.workers = opt.budget_workers;
            workers_source = "requested";
        } else if (opt.io_threads_set || dl_geometry_workers != 0u) {
            download_budget.workers = std::max(opt.io_threads, dl_geometry_workers);
            workers_source = budget_source_of(opt.io_threads_set ? opt.io_threads : 0u,
                                              dl_geometry_workers);
        }
        download_budget.pinned_bytes = budget_pinned_bytes;
        download_budget.source = luisa::format(
            "readback={};pinned={};device_staging={};slots={};depth={};workers={}",
            readback_source, budget_pinned_source, staging_source, slots_source,
            depth_source, workers_source);
        download_budget.enforced_by = budget_enforced_by;
        LUISA_INFO("Download budgets: readback <= {} byte(s) ({}), device staging <= {} byte(s) "
                   "({}), pinned <= {} byte(s) ({}), slots <= {} ({}), operation depth <= {} "
                   "({}), workers <= {} ({}).",
                   download_budget.readback_bytes, readback_source.c_str(),
                   download_budget.device_staging_bytes, staging_source.c_str(),
                   download_budget.pinned_bytes, budget_pinned_source.c_str(),
                   download_budget.slots, slots_source.c_str(),
                   download_budget.operation_depth, depth_source.c_str(),
                   download_budget.workers, workers_source.c_str());
        if (download_budget.readback_bytes == 0u || download_budget.device_staging_bytes == 0u ||
            download_budget.slots == 0u || download_budget.operation_depth == 0u ||
            download_budget.workers == 0u) {
            // Fail-closed: a declared maximum this run cannot derive is not silently
            // assumed to hold.  The affected rows report `budget_status = ...=unverified`
            // and are not gate-eligible.
            LUISA_WARNING("Backend \"{}\" reports no usable download geometry for {} of the "
                          "declared budgets. Rows whose maximum cannot be verified are not "
                          "gate-eligible; declare it explicitly (--budget-readback-mb / "
                          "--budget-device-staging-mb / --ring-slots / "
                          "--budget-operation-depth / --budget-workers) to make the bound "
                          "provable.",
                          backend,
                          (download_budget.readback_bytes == 0u ? 1u : 0u) +
                              (download_budget.device_staging_bytes == 0u ? 1u : 0u) +
                              (download_budget.slots == 0u ? 1u : 0u) +
                              (download_budget.operation_depth == 0u ? 1u : 0u) +
                              (download_budget.workers == 0u ? 1u : 0u));
        }

        enum class DlKind : uint8_t {
            FixedFile,
            ChunkedFile,
            StrictFile,
            GrowFile,
            GapFile,
            AppendFile,
            OwnedHost,
            RawHost,
            PinnedHost
        };
        struct DlWorkload {
            const char *name{""};
            const char *label{""};
            const char *destination{"file-fixed"};
            const char *file_mode{"fixed"};
            const char *host_mode{"none"};
            DlKind kind{DlKind::FixedFile};
            luisa::vector<ReadOp> ops;
            size_t total_bytes{0u};
            size_t request_bytes{0u};
            /// Append reservations (only the append workload uses more than one).
            size_t append_count{1u};
            bool strict{false};
            bool supported{true};
            luisa::string skip_reason;
        };
        // Destination state of one workload.  A growing/append destination is
        // re-created for every round (the shared frontier moves), a fixed one is
        // re-written in place.
        struct DlState {
            std::filesystem::path path;
            luisa::unique_ptr<DStorageFile> file;
            luisa::unique_ptr<DStorageHostMemory> owned;
            /// Mutable `pin_memory()` destination (page-aligned scratch, because a
            /// mutable pin only takes the imported path for an aligned range).
            std::unique_ptr<dstorage_bench::AlignedHostBytes> pinned;
            luisa::unique_ptr<DStorageFile> pinned_file;
            luisa::vector<uint8_t> raw;
            luisa::vector<luisa::shared_ptr<DStorageAppendReceipt>> receipts;
        };

        auto const dl_chunk_count = large_bytes / kLargeChunk;
        auto const dl_strict_count = std::min(opt.strict_count, large_bytes / kFragment64K);
        luisa::vector<DlWorkload> dl_workloads;
        auto add_dl = [&dl_workloads](const char *name, const char *label,
                                      const char *destination, const char *file_mode,
                                      const char *host_mode, DlKind kind,
                                      luisa::vector<ReadOp> ops, bool strict) {
            DlWorkload workload;
            workload.name = name;
            workload.label = label;
            workload.destination = destination;
            workload.file_mode = file_mode;
            workload.host_mode = host_mode;
            workload.kind = kind;
            workload.strict = strict;
            workload.request_bytes = 0u;
            workload.total_bytes = 0u;
            for (auto const &op : ops) {
                workload.total_bytes = std::max(workload.total_bytes, op.dst_offset + op.size);
                workload.request_bytes = std::max(workload.request_bytes, op.size);
            }
            workload.ops = std::move(ops);
            dl_workloads.emplace_back(std::move(workload));
        };
        // 1. one whole device range into one fixed file view
        add_dl("dl_file_fixed_whole", "file fixed whole", "file-fixed", "fixed", "none",
               DlKind::FixedFile, luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}}, false);
        // 2. 16 MiB chunks into fixed file offsets
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(dl_chunk_count);
            for (auto i = size_t{0u}; i < dl_chunk_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kLargeChunk, i * kLargeChunk, kLargeChunk});
            }
            add_dl("dl_file_chunked_ordered", "file chunked ordered", "file-fixed", "fixed",
                   "none", DlKind::ChunkedFile, std::move(ops), false);
        }
        // 3. one 64 KiB request per submission, synchronizing in between
        {
            luisa::vector<ReadOp> ops;
            ops.reserve(dl_strict_count);
            for (auto i = size_t{0u}; i < dl_strict_count; i++) {
                ops.emplace_back(ReadOp{0u, i * kFragment64K, i * kFragment64K, kFragment64K});
            }
            add_dl("dl_file_fixed_strict", "file fixed strict", "file-fixed", "fixed", "none",
                   DlKind::StrictFile, std::move(ops), true);
        }
        // 4. whole range grows a zero-length file
        add_dl("dl_file_grow_whole", "file grow whole", "file-grow", "grow", "none",
               DlKind::GrowFile, luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}}, false);
        // 5. positioned grow past EOF: the reserved gap has to read as zeros
        add_dl("dl_file_grow_gap", "file grow gap", "file-grow", "grow", "none",
               DlKind::GapFile, luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}}, false);
        // 6. `--append-count` append reservations + receipts (default 4)
        {
            auto append_count = std::max<size_t>(1u, opt.append_count);
            auto append_bytes = large_bytes / append_count;
            luisa::vector<ReadOp> ops;
            ops.reserve(append_count);
            for (auto i = size_t{0u}; i < append_count; i++) {
                ops.emplace_back(ReadOp{0u, i * append_bytes, i * append_bytes, append_bytes});
            }
            add_dl("dl_file_append", "file append", "file-append", "append", "none",
                   DlKind::AppendFile, std::move(ops), false);
            dl_workloads.back().append_count = append_count;
        }
        // 7. backend-owned Download host memory
        {
            DlWorkload workload;
            workload.name = "dl_host_owned";
            workload.label = "host owned";
            workload.destination = "host-owned";
            workload.file_mode = "host";
            workload.host_mode = "owned";
            workload.kind = DlKind::OwnedHost;
            workload.ops = luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}};
            workload.total_bytes = large_bytes;
            workload.request_bytes = large_bytes;
            // Only the allocation itself is a precondition here:
            // `supports_zero_copy_host_download` describes the *fast path* of the
            // backend, and a backend without it must still be able to download into
            // its own host memory through its staging ring (that is what the two
            // capabilities distinguish).  Gating the workload on the zero-copy flag
            // would silently skip a destination the public contract supports.
            if (!capabilities.supports_host_allocation) {
                workload.supported = false;
                workload.skip_reason =
                    "DStorageCapabilities::supports_host_allocation is false";
            }
            dl_workloads.emplace_back(std::move(workload));
        }
        // 8. caller-owned raw host bytes
        {
            DlWorkload workload;
            workload.name = "dl_host_raw";
            workload.label = "host raw";
            workload.destination = "host-raw";
            workload.file_mode = "host";
            workload.host_mode = "raw";
            workload.kind = DlKind::RawHost;
            workload.ops = luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}};
            workload.total_bytes = large_bytes;
            workload.request_bytes = large_bytes;
if (!capabilities.supports_external_host_download) {
          workload.supported = false;
          workload.skip_reason =
              "DStorageCapabilities::supports_external_host_download is false";
      }
      dl_workloads.emplace_back(std::move(workload));
  }
  // 9. mutable `pin_memory()` destination: a *registered* caller-owned range, i.e.
  // the same zero-copy import/ring choice a real caller gets from a long-lived pin
  // (as opposed to the unregistered raw bytes above).  It is gated on the same
  // external-host-download capability, because a mutable pin is exactly a
  // caller-owned external range.
  {
      DlWorkload workload;
      workload.name = "dl_host_pinned";
      workload.label = "host pinned";
      workload.destination = "host-pinned";
      workload.file_mode = "host";
      workload.host_mode = "pinned";
      workload.kind = DlKind::PinnedHost;
      workload.ops = luisa::vector<ReadOp>{ReadOp{0u, 0u, 0u, large_bytes}};
      workload.total_bytes = large_bytes;
      workload.request_bytes = large_bytes;
      if (!capabilities.supports_external_host_download) {
          workload.supported = false;
          workload.skip_reason =
              "DStorageCapabilities::supports_external_host_download is false";
      }
      dl_workloads.emplace_back(std::move(workload));
  }

        // One destination file path per workload: a growing destination is
        // truncated before every round, so a run never accumulates temp files.  The
        // workload name already is the file stem (`dl_file_fixed_whole`, ...), so it
        // is used as is - prefixing it again would produce the misleading
        // `dl_dl_*.bin`.
        auto dl_path_of = [&opt](DlWorkload const &workload) {
            return opt.dir / (std::string{workload.name} + ".bin");
        };

        // Builds the destination of the next timed round.  This whole phase
        // (destination creation, sentinel fill, command recording) is excluded from
        // the measured interval and reported as `setup_ms`.
        // Builds the destination of the next round.  This whole phase (destination
        // creation/reset, sentinel fill, command recording) is excluded from the
        // measured interval and reported as `setup_ms`.  `reset` is the post-timing
        // replay: the destination is brought back to its documented initial state
        // (sentinel / empty file / fresh prefix) so the replay's own receipts and
        // bytes are what verification sees.
        auto dl_prepare_round = [&](DlWorkload const &workload, DlState &state,
                                    luisa::vector<DStorageCommandList> &lists, bool reset,
                                    double *encode_ms) -> bool {
            state.receipts.clear();
            auto const ensure_empty_file = [&](DlWorkload const &w) -> bool {
                // A growing destination has to start from an empty file.  The
                // previous round's handle is released first: on Windows a path
                // cannot be re-created while a writable handle to it is alive.
                state.file.reset();
                state.path = dl_path_of(w);
                DStorageFileCreateOption create_option{};
                create_option.bypass_os_cache = opt.cache_mode == CacheMode::Bypass;
                create_option.growth_quantum_bytes = opt.growth_quantum_mb * kMiB;
                auto file = ext->create_dstorage_file(state.path.string(), 0u, create_option);
                if (!file) {
                    LUISA_WARNING("Cannot create the download destination \"{}\".",
                                  state.path.string());
                    return false;
                }
                state.file = luisa::make_unique<DStorageFile>(std::move(file));
                return true;
            };
            switch (workload.kind) {
                case DlKind::FixedFile:
                case DlKind::ChunkedFile:
                case DlKind::StrictFile: {
                    if (reset || !state.file) {
                        // The fixed write must leave every byte *outside* its view
                        // untouched; only the view's own bytes may change.  The whole
                        // file therefore starts as a sentinel, so a write that
                        // overruns its view, a truncated file or a lost suffix shows
                        // up as modified guard bytes.
                        state.file.reset();
                        state.path = dl_path_of(workload);
                        luisa::vector<uint8_t> baseline(workload.total_bytes + kFileGuard,
                                                        kSentinel);
                        if (!write_binary_file(state.path, baseline.data(), baseline.size())) {
                            LUISA_WARNING("Cannot create the download destination \"{}\".",
                                          state.path.string());
                            return false;
                        }
                        DStorageFileOpenOption open_option{};
                        open_option.access = DStorageFileAccess::ReadWrite;
                        open_option.bypass_os_cache = opt.cache_mode == CacheMode::Bypass;
                        auto file = ext->open_dstorage_file(state.path.string(), open_option);
                        if (!file) {
                            LUISA_WARNING("Cannot open \"{}\" as a ReadWrite DStorage file.",
                                          state.path.string());
                            return false;
                        }
                        state.file = luisa::make_unique<DStorageFile>(std::move(file));
                    }
                    break;
                }
                case DlKind::GrowFile:
                case DlKind::AppendFile: {
                    if (!ensure_empty_file(workload)) { return false; }
                    break;
                }
                case DlKind::GapFile: {
                    // An existing 64 KiB prefix, then a positioned grow past EOF with
                    // a 64 KiB hole: the prefix has to survive, the hole has to read
                    // as zeros and the payload has to land exactly.
                    state.file.reset();
                    state.path = dl_path_of(workload);
                    if (!write_binary_file(state.path, dl_prefix.data(), dl_prefix.size())) {
                        LUISA_WARNING("Cannot create the download destination \"{}\".",
                                      state.path.string());
                        return false;
                    }
                    DStorageFileOpenOption open_option{};
                    open_option.access = DStorageFileAccess::ReadWrite;
                    open_option.bypass_os_cache = opt.cache_mode == CacheMode::Bypass;
                    open_option.growth_quantum_bytes = opt.growth_quantum_mb * kMiB;
                    auto file = ext->open_dstorage_file(state.path.string(), open_option);
                    if (!file) {
                        LUISA_WARNING("Cannot open \"{}\" as a ReadWrite DStorage file.",
                                      state.path.string());
                        return false;
                    }
                    if (file.size_bytes() != kGapPrefixBytes) {
                        LUISA_WARNING("The positioned-grow prefix of \"{}\" is {} byte(s), "
                                      "expected {}.",
                                      state.path.string(), file.size_bytes(), kGapPrefixBytes);
                        return false;
                    }
                    state.file = luisa::make_unique<DStorageFile>(std::move(file));
                    break;
                }
                case DlKind::OwnedHost: {
                    if (!state.owned) {
                        auto owned = ext->allocate_dstorage_host_memory(
                            workload.total_bytes + dl_guard_bytes,
                            DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
                        if (!owned) {
                            LUISA_WARNING("Cannot allocate {} byte(s) of Download host memory.",
                                          workload.total_bytes + dl_guard_bytes);
                            return false;
                        }
                        state.owned = luisa::make_unique<DStorageHostMemory>(std::move(owned));
                        // A backend-owned Download block is still memory this harness
                        // asked for and holds: it belongs to the run's own pinned
                        // accounting, never to a backend-reported peak.
                        pinned_account.set(dstorage_bench::PinnedAccount::Scope::DownloadOwned,
                                           state.owned->size_bytes());
                    }
                    // Sentinel the whole range so the untouched tail is checked on the
                    // first round *and* on the post-timing replay.
                    std::memset(state.owned->data(), kSentinel, state.owned->size_bytes());
                    break;
                }
                case DlKind::RawHost: {
                    if (state.raw.empty()) {
                        state.raw.assign(workload.total_bytes + dl_guard_bytes, kSentinel);
                    } else {
                        std::memset(state.raw.data(), kSentinel, state.raw.size());
                    }
                    break;
                }
                case DlKind::PinnedHost: {
                    if (!state.pinned) {
                        // A mutable `pin_memory()` range is a registered caller-owned
                        // destination; the scratch is page-aligned so the backend can
                        // take its imported (zero-copy) path instead of secretly
                        // staging it.
                        state.pinned = std::make_unique<dstorage_bench::AlignedHostBytes>(
                            workload.total_bytes + dl_guard_bytes);
                        if (!state.pinned->valid()) {
                            LUISA_WARNING("Cannot allocate the {} byte(s) pinned destination.",
                                          workload.total_bytes + dl_guard_bytes);
                            return false;
                        }
                        auto pinned = ext->pin_dstorage_memory(state.pinned->data(),
                                                      state.pinned->size());
                        if (!pinned) {
                            LUISA_WARNING("Cannot pin the {} byte(s) download destination.",
                                          state.pinned->size());
                            return false;
                        }
                        if (!pinned.is_writable()) {
                            LUISA_WARNING("The mutable pin of the download destination is not "
                                          "writable; a download needs a Bidirectional pin.");
                            return false;
                        }
                        state.pinned_file = luisa::make_unique<DStorageFile>(std::move(pinned));
                        pinned_account.set(dstorage_bench::PinnedAccount::Scope::DownloadPinned,
                                           state.pinned->size());
                    }
                    std::memset(state.pinned->data(), kSentinel, state.pinned->size());
                    break;
                }
            }

            // ---- command recording (untimed) ------------------------------
            // `--flush` sets the explicit durability flag of every write (there is
            // never an implicit flush), and the batch path can carry it as a batch
            // flag instead.  Only this section is `encode_ms`; the destination
            // creation/reset above it is `setup_ms`.
            Clock encode_clock;
            encode_clock.tic();
            auto make_view = [&](ReadOp const &op) {
                DStorageDeviceView source{dl_src_buf.view(op.src_offset, op.size)};
                source.set_flush_on_completion(opt.flush);
                return source;
            };
            auto make_command = [&](ReadOp const &op) -> luisa::unique_ptr<DStorageWriteCommand> {
                auto source = make_view(op);
                switch (workload.kind) {
                    case DlKind::GrowFile:
                        // Positioned grow at offset 0, i.e. "the file grows to exactly
                        // the payload".
                        return state.file->copy_from(0u, source);
                    case DlKind::GapFile:
                        // Positioned grow past EOF: the reservation has to create the
                        // zero gap instead of writing a fixed view (the prefix file is
                        // only kGapPrefixBytes long).
                        return state.file->copy_from(kGapPrefixBytes + kGapBytes, source);
                    case DlKind::AppendFile: {
                        auto request = state.file->append_from(source);
                        state.receipts.emplace_back(request.receipt);
                        return std::move(request.command);
                    }
                    case DlKind::OwnedHost:
                        return source.copy_to(*state.owned);
                    case DlKind::RawHost:
                        return source.copy_to(state.raw.data(), state.raw.size());
                    case DlKind::PinnedHost:
                        return source.copy_to(state.pinned_file->view(0u, op.size));
                    case DlKind::FixedFile:
                    case DlKind::ChunkedFile:
                    case DlKind::StrictFile:
                    default:
                        return source.copy_to(state.file->view(op.dst_offset, op.size));
                }
            };
            lists.clear();
            if (workload.strict) {
                // `--batch` never applies to the strict workload: it exists to
                // measure one request per submission.
                lists.reserve(workload.ops.size());
                for (auto const &op : workload.ops) {
                    DStorageCommandList list;
                    list.reserve(1u, 0u);
                    list << make_command(op);
                    lists.emplace_back(std::move(list));
                }
            } else if (opt.batch) {
                // `--batch` / `--batch-unordered`: one `DStorageWriteBatchBuilder`
                // command for the whole workload, i.e. the write-side counterpart of
                // the upload batch path.  Every case writes pairwise disjoint
                // destination ranges, which is exactly what the unordered flag
                // allows.
                DStorageWriteBatchBuilder builder;
                builder.reserve(workload.ops.size());
                builder.set_unordered(opt.batch_unordered);
                builder.set_flush_on_completion(opt.flush);
                builder.set_tag(1u);
                for (auto const &op : workload.ops) {
                    auto source = make_view(op);
                    switch (workload.kind) {
                        case DlKind::GrowFile:
                            builder.add(source, *state.file);
                            break;
                        case DlKind::GapFile:
                            builder.add_positioned(kGapPrefixBytes + kGapBytes, source,
                                                   *state.file);
                            break;
                        case DlKind::AppendFile:
                            state.receipts.emplace_back(
                                builder.add_append(source, *state.file));
                            break;
                        case DlKind::OwnedHost:
                            builder.add_memory(source, *state.owned);
                            break;
                        case DlKind::RawHost:
                            builder.add_raw(source, state.raw.data(), state.raw.size());
                            break;
                        case DlKind::PinnedHost:
                            builder.add_fixed(source, state.pinned_file->view(0u, op.size));
                            break;
                        case DlKind::FixedFile:
                        case DlKind::ChunkedFile:
                        case DlKind::StrictFile:
                        default:
                            builder.add_fixed(source, state.file->view(op.dst_offset, op.size));
                            break;
                    }
                }
                DStorageCommandList list;
                list << builder.build();
                lists.emplace_back(std::move(list));
            } else {
                DStorageCommandList list;
                list.reserve(workload.ops.size(), 0u);
                for (auto const &op : workload.ops) { list << make_command(op); }
                lists.emplace_back(std::move(list));
            }
            if (encode_ms != nullptr) { *encode_ms = encode_clock.toc(); }
            return true;
        };

        // Byte-exact verification of the current destination state, including every
        // byte the workload must not touch.
        // Byte-exact verification of the *replay's* destination state, including
        // every byte the workload must not touch.  `state` must hold the replay's
        // own receipts (append) - never an earlier round's.
        auto dl_verify = [&](DlWorkload const &workload, DlState &state) -> VerifyOutcome {
            VerifyOutcome outcome;
            auto const case_name = luisa::string_view{workload.name};
            auto const host_tail_ok = [&](uint8_t const *data, size_t total,
                                          size_t size) noexcept {
                if (size < total) {
                    LUISA_WARNING("verification FAILED for \"{}\": the host destination "
                                  "is smaller than the payload.",
                                  case_name);
                    return false;
                }
                auto tail = size - total;
                if (!all_bytes_are(luisa::span<const uint8_t>{data + total, tail}, kSentinel)) {
                    LUISA_WARNING("verification FAILED for \"{}\": the {} byte(s) of host "
                                  "tail after the download were modified.",
                                  case_name, tail);
                    return false;
                }
                outcome.guard_bytes += tail;
                return true;
            };
            switch (workload.kind) {
                case DlKind::FixedFile:
                case DlKind::ChunkedFile:
                case DlKind::StrictFile: {
                    auto size = file_size_or_max(state.path);
                    if (size != workload.total_bytes + kFileGuard) {
                        LUISA_WARNING("verification FAILED for \"{}\": the file is {} byte(s), "
                                      "expected {} (payload {} + guard {}).",
                                      case_name, size, workload.total_bytes + kFileGuard,
                                      workload.total_bytes, kFileGuard);
                        outcome.ok = false;
                        return outcome;
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) {
                        LUISA_WARNING("verification FAILED for \"{}\": cannot read back \"{}\".",
                                      case_name, state.path.string());
                        outcome.ok = false;
                        return outcome;
                    }
                    if (!report_mismatch("payload", case_name,
                                         luisa::span<const uint8_t>{bytes.data(),
                                                                    workload.total_bytes},
                                         luisa::span<const uint8_t>{dl_pattern.data(),
                                                                    workload.total_bytes})) {
                        outcome.ok = false;
                        return outcome;
                    }
                    auto guard = luisa::span<const uint8_t>{
                        bytes.data() + workload.total_bytes, kFileGuard};
                    if (!all_bytes_are(guard, kSentinel)) {
                        LUISA_WARNING("verification FAILED for \"{}\": the {} byte(s) of guard "
                                      "after the fixed write were modified.",
                                      case_name, kFileGuard);
                        outcome.guard_ok = false;
                        return outcome;
                    }
                    outcome.guard_bytes += kFileGuard;
                    return outcome;
                }
                case DlKind::GrowFile: {
                    auto size = file_size_or_max(state.path);
                    if (size != workload.total_bytes) {
                        LUISA_WARNING("verification FAILED for \"{}\": the grown file is {} "
                                      "byte(s), expected {}.",
                                      case_name, size, workload.total_bytes);
                        outcome.ok = false;
                        return outcome;
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) {
                        outcome.ok = false;
                        return outcome;
                    }
                    outcome.ok = report_mismatch(
                        "grown bytes", case_name,
                        luisa::span<const uint8_t>{bytes.data(), bytes.size()},
                        luisa::span<const uint8_t>{dl_pattern.data(), workload.total_bytes});
                    return outcome;
                }
                case DlKind::GapFile: {
                    auto expected_size = kGapPrefixBytes + kGapBytes + workload.total_bytes;
                    auto size = file_size_or_max(state.path);
                    if (size != expected_size) {
                        LUISA_WARNING("verification FAILED for \"{}\": the file is {} byte(s), "
                                      "expected {} (prefix {} + gap {} + payload {}).",
                                      case_name, size, expected_size, kGapPrefixBytes,
                                      kGapBytes, workload.total_bytes);
                        outcome.ok = false;
                        return outcome;
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) {
                        outcome.ok = false;
                        return outcome;
                    }
                    if (!report_mismatch("prefix", case_name,
                                         luisa::span<const uint8_t>{bytes.data(),
                                                                    kGapPrefixBytes},
                                         luisa::span<const uint8_t>{dl_prefix.data(),
                                                                    kGapPrefixBytes})) {
                        outcome.ok = false;
                        return outcome;
                    }
                    auto gap = luisa::span<const uint8_t>{bytes.data() + kGapPrefixBytes,
                                                          kGapBytes};
                    if (!all_bytes_are(gap, 0u)) {
                        LUISA_WARNING("verification FAILED for \"{}\": the {} byte(s) reservation "
                                      "gap of the positioned grow is not zero.",
                                      case_name, kGapBytes);
                        outcome.ok = false;
                        return outcome;
                    }
                    outcome.guard_bytes += kGapBytes;
                    outcome.ok = report_mismatch(
                        "positioned payload", case_name,
                        luisa::span<const uint8_t>{bytes.data() + kGapPrefixBytes + kGapBytes,
                                                   workload.total_bytes},
                        luisa::span<const uint8_t>{dl_pattern.data(), workload.total_bytes});
                    return outcome;
                }
                case DlKind::AppendFile: {
                    auto size = file_size_or_max(state.path);
                    auto const append_count = std::max<size_t>(1u, workload.append_count);
                    auto const append_bytes = workload.total_bytes / append_count;
                    if (size != workload.total_bytes) {
                        LUISA_WARNING("verification FAILED for \"{}\": the appended file is {} "
                                      "byte(s), expected {}.",
                                      case_name, size, workload.total_bytes);
                        outcome.ok = false;
                        return outcome;
                    }
                    if (state.receipts.size() != append_count) {
                        LUISA_WARNING("verification FAILED for \"{}\": {} append receipt(s), "
                                      "expected {} (the append workload must commit exactly "
                                      "one reservation per request).",
                                      case_name, state.receipts.size(), append_count);
                        outcome.ok = false;
                        return outcome;
                    }
                    for (auto i = size_t{0u}; i < state.receipts.size(); i++) {
                        auto const &receipt = state.receipts[i];
                        if (receipt == nullptr || !receipt->complete()) {
                            LUISA_WARNING("verification FAILED for \"{}\": append {} did not "
                                          "complete.",
                                          case_name, i);
                            outcome.ok = false;
                            return outcome;
                        }
                        // The reserved offset is exact.  The *committed* size is the
                        // logical file size the backend published on that receipt, and
                        // the public contract does not promise that an earlier receipt
                        // only sees its own frontier: a backend may publish the batch
                        // frontier on every receipt of a batched append.  What must
                        // hold is monotonicity, a frontier that covers the receipt's
                        // own reservation, and the exact total on the last receipt.
                        auto want_offset = i * append_bytes;
                        auto want_committed = (i + 1u) * append_bytes;
                        auto const last = i + 1u == state.receipts.size();
                        auto const committed = receipt->committed_size();
                        if (receipt->offset_bytes() != want_offset ||
                            committed < want_committed ||
                            committed > workload.total_bytes ||
                            (last && committed != workload.total_bytes) ||
                            (i != 0u &&
                             committed < state.receipts[i - 1u]->committed_size())) {
                            LUISA_WARNING("verification FAILED for \"{}\": append {} reserved "
                                          "offset {} / committed {} (expected offset {}, a "
                                          "frontier in [{}, {}]{}).",
                                          case_name, i, receipt->offset_bytes(), committed,
                                          want_offset, want_committed,
                                          workload.total_bytes,
                                          last ? " and exactly the total on the last receipt"
                                               : "");
                            outcome.ok = false;
                            return outcome;
                        }
                    }
                    luisa::vector<uint8_t> bytes;
                    if (!read_binary_file(state.path, bytes)) {
                        outcome.ok = false;
                        return outcome;
                    }
                    outcome.ok = report_mismatch(
                        "appended bytes", case_name,
                        luisa::span<const uint8_t>{bytes.data(), bytes.size()},
                        luisa::span<const uint8_t>{dl_pattern.data(), workload.total_bytes});
                    return outcome;
                }
                case DlKind::OwnedHost: {
                    auto total = workload.total_bytes;
                    if (!state.owned || state.owned->size_bytes() < total) {
                        LUISA_WARNING("verification FAILED for \"{}\": the owned host "
                                      "allocation is smaller than the payload.",
                                      case_name);
                        outcome.ok = false;
                        return outcome;
                    }
                    auto *data = static_cast<const uint8_t *>(state.owned->data());
                    if (data == nullptr) {
                        outcome.ok = false;
                        return outcome;
                    }
                    outcome.ok = report_mismatch(
                        "owned host bytes", case_name,
                        luisa::span<const uint8_t>{data, total},
                        luisa::span<const uint8_t>{dl_pattern.data(), total});
                    if (!outcome.ok) { return outcome; }
                    outcome.guard_ok = host_tail_ok(data, total, state.owned->size_bytes());
                    return outcome;
                }
                case DlKind::PinnedHost: {
                    if (!state.pinned || !state.pinned->valid() ||
                        state.pinned->size() < workload.total_bytes) {
                        LUISA_WARNING("verification FAILED for \"{}\": the pinned "
                                      "destination is smaller than the payload.",
                                      case_name);
                        outcome.ok = false;
                        return outcome;
                    }
                    auto *data = state.pinned->data();
                    outcome.ok = report_mismatch(
                        "pinned host bytes", case_name,
                        luisa::span<const uint8_t>{data, workload.total_bytes},
                        luisa::span<const uint8_t>{dl_pattern.data(), workload.total_bytes});
                    if (!outcome.ok) { return outcome; }
                    outcome.guard_ok = host_tail_ok(data, workload.total_bytes,
                                                    state.pinned->size());
                    return outcome;
                }
                case DlKind::RawHost: {
                    auto total = workload.total_bytes;
                    if (state.raw.size() < total) {
                        LUISA_WARNING("verification FAILED for \"{}\": the raw host "
                                      "range is smaller than the payload.",
                                      case_name);
                        outcome.ok = false;
                        return outcome;
                    }
                    outcome.ok = report_mismatch(
                        "raw host bytes", case_name,
                        luisa::span<const uint8_t>{state.raw.data(), total},
                        luisa::span<const uint8_t>{dl_pattern.data(), total});
                    if (!outcome.ok) { return outcome; }
                    outcome.guard_ok = host_tail_ok(state.raw.data(), total, state.raw.size());
                    return outcome;
                }
            }
            outcome.ok = false;
            return outcome;
        };

        LUISA_INFO("Download workloads: {} MiB payload each, {} guard byte(s), {} round(s) "
                   "+ {} warmup.",
                   opt.large_mb, dl_guard_bytes, opt.rounds, opt.warmup);
        luisa::string dl_rule;
        dl_rule.reserve(155u);
        for (auto i = 0u; i < 155u; i++) { dl_rule.push_back('-'); }
        LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>10}|{:>12}|{:>7}",
                   "Case", "Source", "Pattern", "Reqs", "ReqSize", "TotalMiB",
                   "First(ms)", "Min(ms)", "Med(ms)", "Mean(ms)", "Max(ms)",
                   "Med(GB/s)", "Req/s", "Verify");
        LUISA_INFO("{}", dl_rule.c_str());

        for (auto const &workload : dl_workloads) {
            pinned_account.clear(dstorage_bench::PinnedAccount::Scope::DownloadOwned);
            pinned_account.clear(dstorage_bench::PinnedAccount::Scope::DownloadPinned);
            if (!workload.supported) {
                LUISA_INFO("Skipping download workload \"{}\": {}.", workload.name,
                           workload.skip_reason);
                continue;
            }
            if (!case_selected(opt.case_filters, workload.name)) { continue; }
            note_case_matched(workload.name);
            DlState state;
            // Counter baseline of this workload: sampled before its cold-first round,
            // so the row exports this case's activity only (not the shared download
            // stream's process-lifetime total).
            auto const counter_info_before = dl_stream.query_info();
            luisa::vector<DStorageCommandList> lists;
            luisa::vector<double> samples;
            samples.reserve(opt.rounds);
            std::vector<double> latency_samples;
            latency_samples.reserve(workload.strict ? opt.rounds * workload.ops.size()
                                                    : opt.rounds);
            QueuePeak peak;
            auto first_ms = 0.0;
            auto first_recorded = false;
            auto setup_ms_sum = 0.0;
            size_t setup_rounds = 0u;
            auto encode_ms_sum = 0.0;
            auto prepared = true;
            // Committed logical size of the workload's own file, sampled around the
            // timed rounds (0 for a host destination, which has no file).
            auto committed_size = [&]() noexcept -> size_t {
                if (!state.file) { return 0u; }
                return ext->query_dstorage_file_info(*state.file).committed_logical_size;
            };
            auto committed_before = size_t{0u};
            auto committed_after = size_t{0u};
            auto committed_sampled = false;
            // One full round: setup (untimed), then commit + wait (timed), with the
            // queue backlog sampled right after the commit.  `encode_ms` is the
            // recording time inside the setup phase, reported separately.
            auto run_round = [&](bool timed, const char *phase) -> luisa::optional<double> {
                auto const round_start_us = trace_now_us();
                Clock setup_clock;
                setup_clock.tic();
                auto encode_ms = 0.0;
                auto ok = dl_prepare_round(workload, state, lists, false, &encode_ms);
                auto setup_ms = setup_clock.toc();
                setup_ms_sum += setup_ms;
                setup_rounds++;
                if (!ok) { return luisa::nullopt; }
                if (!committed_sampled) {
                    committed_before = committed_size();
                    committed_sampled = true;
                }
                Clock clock;
                clock.tic();
                auto submit_ms = 0.0;
                auto wait_ms = 0.0;
                if (!opt.trace_stages) {
                    // Default performance path: no diagnostic clock/query calls.
                    // Strict percentiles come from the explicit --trace-stages run.
                    for (auto &list : lists) {
                        dl_stream << list.commit() << synchronize();
                    }
                } else if (workload.strict) {
                    for (auto &list : lists) {
                        Clock request_clock;
                        request_clock.tic();
                        Clock submit_clock;
                        submit_clock.tic();
                        dl_stream << list.commit();
                        submit_ms += submit_clock.toc();
                        Clock wait_clock;
                        wait_clock.tic();
                        dl_stream << synchronize();
                        wait_ms += wait_clock.toc();
                        // Close the per-request sample before the queue query.
                        if (timed) { latency_samples.push_back(request_clock.toc()); }
                        peak.sample(dl_stream.query_queue_status());
                    }
                } else {
                    for (auto &list : lists) {
                        Clock submit_clock;
                        submit_clock.tic();
                        dl_stream << list.commit();
                        submit_ms += submit_clock.toc();
                        peak.sample(dl_stream.query_queue_status());
                        Clock wait_clock;
                        wait_clock.tic();
                        dl_stream << synchronize();
                        wait_ms += wait_clock.toc();
                    }
                }
                auto ms = clock.toc();
                // Stage trace: setup (destination reset + recording), encode, the
                // host `commit()` call and the host wait.  Fence-only evidence: no
                // GPU timestamp is invented here.
                auto const encode_start_us = round_start_us + setup_ms * 1e3;
                trace_add(workload.name, phase, "host-marker", round_start_us,
                          setup_ms * 1e3, workload.total_bytes,
                          "destination reset + sentinel fill (setup)");
                trace_add(workload.name, phase, "host-marker", encode_start_us,
                          encode_ms * 1e3, workload.total_bytes, "command recording");
                trace_add(workload.name, phase, "host-marker",
                          encode_start_us + encode_ms * 1e3, submit_ms * 1e3,
                          workload.total_bytes, "commit");
                trace_add(workload.name, phase, "host-wait",
                          encode_start_us + (encode_ms + submit_ms) * 1e3,
                          wait_ms * 1e3, workload.total_bytes, "synchronize");
                // Per-round committed size of the destination file, so growth rows
                // can be replayed against the frontier they really committed.  It is
                // carried in the trace's `bytes` field (a value, not a duration).
                if (opt.trace_stages && state.file) {
                    trace_add(workload.name, phase, "host-marker", round_start_us, 0.0,
                              committed_size(), "committed_logical_size after the round");
                }
                if (timed) {
                    if (!workload.strict || !opt.trace_stages) {
                        latency_samples.push_back(ms);
                    }
                    encode_ms_sum += encode_ms;
                }
                return ms;
            };
            // 1. the explicitly labelled cold-first submission (excluded from stats)
            luisa::optional<double> cold_first;
            if (opt.cold_first) { cold_first = run_round(false, "cold-first"); }
            if (opt.cold_first && !cold_first) {
                LUISA_WARNING("Download workload \"{}\" could not be prepared; skipping it.",
                              workload.name);
                any_failed = true;
                continue;
            }
            auto cold_first_value = cold_first ? *cold_first : -1.0;
            for (auto w = size_t{0u}; w < opt.warmup; w++) {
                auto ms = run_round(false, "warmup");
                if (!ms) { prepared = false; break; }
                // `first_ms` keeps its historical meaning: the first warmup round (or
                // the first timed one with `--warmup 0`).
                if (!first_recorded) {
                    first_ms = *ms;
                    first_recorded = true;
                }
            }
            if (prepared) {
                for (auto r = size_t{0u}; r < opt.rounds; r++) {
                    auto ms = run_round(true, "timed");
                    if (!ms) { prepared = false; break; }
                    if (!first_recorded) {
                        first_ms = *ms;
                        first_recorded = true;
                    }
                    samples.push_back(*ms);
                }
            }
            if (!prepared || samples.empty()) {
                LUISA_WARNING("Download workload \"{}\" could not be prepared; skipping it.",
                              workload.name);
                any_failed = true;
                continue;
            }
            committed_after = committed_size();
            // Counter delta ends with the last *timed* round: the verification replay
            // below is explicitly off the clock, so an extra submission must never
            // leak into `counter_d2h_bytes` / `counter_bytes_written` /
            // `counter_commands` (it used to add one whole payload at the default
            // round count).
            auto const counter_info_after = dl_stream.query_info();
            auto stats = summarize(std::move(samples));
            auto const percentiles = dstorage_bench::latency_percentiles(
                std::vector<double>{latency_samples.begin(), latency_samples.end()});
            // Final backlog of the download stream, sampled once the last timed round
            // retired.  A value, never a duration.
            auto const final_status = dl_stream.query_queue_status();
            // ---- fresh sentinel replay after the timing -------------------
            // The destination is reset to its documented initial state and the
            // workload is submitted once more *off the clock*; verification then uses
            // this replay's own receipts and bytes (never the last timed round's).
            auto replayed = opt.verify
                                ? dl_prepare_round(workload, state, lists, true, nullptr)
                                : false;
            if (replayed) {
                for (auto &list : lists) { dl_stream << list.commit() << synchronize(); }
            } else if (opt.verify) {
                LUISA_WARNING("Download workload \"{}\": the post-timing replay could not be "
                              "prepared; the row cannot be verified.",
                              workload.name);
            }
            // The route report has to be read while the handle is still open, and the
            // handle is then released *before* the verification reads the file from
            // the OS: a backend may open a writable file without sharing (Windows
            // refuses a second open of such a file), and every `DStorageFile` is safe
            // to destroy once the stream synchronized.
            auto has_file_info = state.file != nullptr;
            auto file_info = has_file_info ? ext->query_dstorage_file_info(*state.file)
                                           : DStorageFileInfo{};
            // True when the per-file route report contradicts the requested route
            // without a direct-I/O proof: such a row cannot claim its route.
            auto route_unproven = false;
            // The replay above already ran; nothing here may read a counter again
            // (the snapshot was taken before it on purpose).
            state.file.reset();
            auto const verify_start_us = trace_now_us();
            Clock verify_clock;
            verify_clock.tic();
            auto outcome = replayed ? dl_verify(workload, state) : VerifyOutcome{};
            auto verify_ms = verify_clock.toc();
            trace_add(workload.name, "verify", "host-marker", verify_start_us,
                      verify_ms * 1e3, workload.total_bytes,
                      "sentinel replay + byte comparison (off the clock)");
            auto verified = replayed && outcome.ok && outcome.guard_ok;
            any_failed = any_failed || (opt.verify && !verified);

            CaseResult result;
            result.name = luisa::string{workload.name};
            result.source = "device";
            result.pattern = luisa::string{workload.label};
            result.requests = workload.ops.size();
            result.request_bytes = workload.request_bytes;
            result.total_bytes = workload.total_bytes;
            result.first_ms = first_ms;
            result.min_ms = stats.min;
            result.median_ms = stats.median;
            result.mean_ms = stats.mean;
            result.max_ms = stats.max;
            result.gbps = stats.median > 0.0
                              ? static_cast<double>(workload.total_bytes) / (stats.median * 1e6)
                              : 0.0;
            result.requests_per_s = stats.median > 0.0
                                        ? static_cast<double>(workload.ops.size()) /
                                              (stats.median * 1e-3)
                                        : 0.0;
            result.verified = verified;
            result.direction = "download";
            result.destination = luisa::string{workload.destination};
            result.file_mode = luisa::string{workload.file_mode};
            result.host_mode = luisa::string{workload.host_mode};
            result.stream_type = luisa::string{
                dstorage_stream_type_name(dl_stream_info.type)};
            result.native_download_stream = dl_stream_info.native_download_stream_registered;
            result.native_upload_stream = dl_stream_info.native_upload_stream_registered;
            result.dl_ring_slots = dl_stream_info.effective_download_ring_slots;
            result.dl_queue_capacity = dl_stream_info.effective_download_queue_capacity;
            result.dl_chunk_bytes = dl_stream_info.effective_download_chunk_size;
            result.dl_staging_bytes = dl_stream_info.effective_download_staging_buffer_size;
            result.io_threads = dl_stream_info.effective_io_threads;
            // Average over the rounds that were really prepared (not over the
            // requested round count): a partially prepared case must not understate
            // its setup cost.
            result.setup_ms = setup_rounds == 0u
                                  ? -1.0
                                  : setup_ms_sum / static_cast<double>(setup_rounds);
            result.verify_ms = verify_ms;
            // ---- phase 07 measurement report ------------------------------
            result.cold_first_ms = cold_first_value;
            result.p50_ms = percentiles.p50;
            result.p95_ms = percentiles.p95;
            result.p99_ms = percentiles.p99;
            result.latency_samples = percentiles.samples;
            result.latency_basis = latency_basis_label(workload.strict && opt.trace_stages,
                                                       percentiles);
            result.encode_ms = opt.rounds == 0u
                                   ? -1.0
                                   : encode_ms_sum / static_cast<double>(opt.rounds);
              result.peak_pending_requests = peak.pending_requests;
              result.peak_pending_bytes = peak.pending_bytes;
              result.min_available_slots = peak.min_available_slots;
              // See the upload row: the three cells above are only a measurement when
              // the default (non-trace) path sampled the queue - which it does not.
              result.queue_sampled = peak.sampled;
              result.committed_before_bytes = committed_before;
            result.committed_after_bytes = committed_after;
            result.guard_bytes = outcome.guard_bytes;
            result.guard_ok = outcome.guard_ok;
            result.cache_mode_requested = cache_mode_name(opt.cache_mode);
            result.schedule_requested = schedule_mode_name(opt.schedule);
            result.schedule_effective =
                luisa::string{schedule_report_name(dl_stream_info.schedule)};
            result.timestamp_source =
                luisa::string{timestamp_source_name(dl_stream_info.timestamp_source)};
            result.timestamp_valid_bits = dl_stream_info.timestamp_valid_bits;
            result.counters_reported =
                counter_info_before.counters_reported &&
                counter_info_after.counters_reported;
            result.counter_validity_mask =
                counter_mask_and(counter_info_before, counter_info_after);
            result.counters = counter_delta(counter_info_before.counters,
                                            counter_info_after.counters);
              result.counter_scope = "per-case-delta(cold-first+warmup+timed)";
              result.counter_peak_scope = "stream-lifetime";
              result.reference = "n/a";
            result.requested_upload_mode =
                luisa::string{dstorage_upload_file_io_mode_name(upload_file_io_mode)};
            result.requested_download_mode =
                luisa::string{dstorage_file_io_mode_name(download_file_io_mode)};
            result.final_pending_requests = final_status.pending_requests;
            result.final_available_slots = final_status.available_slots;
            result.final_pending_bytes = final_status.pending_bytes;
            if (has_file_info) {
                result.selected_upload_mode =
                    luisa::string{dstorage_upload_file_io_mode_name(
                        file_info.selected_upload_mode)};
                result.selected_download_mode =
                    luisa::string{dstorage_file_io_mode_name(
                        file_info.selected_download_mode)};
                result.hardware_direct_upload = file_info.hardware_direct_upload;
                result.hardware_direct_download = file_info.hardware_direct_download;
                result.committed_bytes = file_info.committed_logical_size;
                result.reserved_bytes = file_info.reserved_size;
                result.growth_failed = file_info.growth_failed;
                result.route_limited = file_info.route_limited_by_mapping_coherence;
                result.upload_offset_alignment = file_info.upload_file_offset_alignment;
                result.download_offset_alignment = file_info.download_file_offset_alignment;
                result.download_size_alignment = file_info.download_file_size_alignment;
                // Effective cache state: only a backend proof turns `bypass` into
                // `hardware-direct`; `cold` stays `unknown` because this harness has no
                // proven eviction procedure.
                result.cache_mode_effective =
                    opt.cache_mode == CacheMode::Warm ? "warm-page-cache"
                    : opt.cache_mode == CacheMode::Cold ? "unknown"
                    : (file_info.hardware_direct_download ? "hardware-direct"
                                                          : "unproven-buffered");
                result.note = luisa::format(
                    "file route: per-file backend report; stream requested {}",
                    dstorage_file_io_mode_name(download_file_io_mode));
                // The per-file route is a *backend report*, and the public contract has
                // no "not implemented" sentinel for `selected_download_mode`: a backend
                // that never fills it reports the enum default (`Auto`) for every file.
                // When the row proves direct I/O, or the request was `Auto` anyway, the
                // report cannot be contradicted; otherwise a request/response mismatch
                // is recorded as exactly that instead of being presented as a route
                // measurement.
                if (download_file_io_mode != DStorageFileIOMode::Auto &&
                    !file_info.hardware_direct_download &&
                    file_info.selected_download_mode != download_file_io_mode) {
                    route_report_conflicts++;
                    // The row stays visible, but it cannot claim the route it was asked
                    // for: the per-file report (the only route evidence the contract
                    // has) contradicts the request, so the row is not gate-eligible.
                    route_unproven = true;
                    result.note += luisa::format(
                        "; the reported per-file route (\"{}\") contradicts the requested "
                        "one without a direct-I/O proof, so it is an unimplemented report "
                        "and not a measurement",
                        dstorage_file_io_mode_name(file_info.selected_download_mode));
                }
                if (opt.cache_mode == CacheMode::Bypass) {
                    result.note += "; verification reads the destination through the OS "
                                    "page cache after the DStorage handle is released, so a "
                                    "stale buffered read is possible once direct I/O is "
                                    "really honoured";
                }
            } else {
                // A host destination is not a file: the per-file report is `n/a` and
                // the note names the requested stream mode instead of pretending the
                // host row carries a file route.
                result.selected_upload_mode = "n/a";
                result.selected_download_mode = "n/a";
                // No file handle -> no page-cache state in any mode (a host
                // destination cannot be "warm-page-cache").
                result.cache_mode_effective = "n/a";
                result.note = luisa::format(
                    "host destination: no file handle, so the cache state is n/a and "
                    "there is no file route; stream requested {}",
                    dstorage_file_io_mode_name(download_file_io_mode));
            }

            // ---- explicit guard / per-row delay gate / gate eligibility ----
            // A download row always has a real guard: the fixed-file prefix/suffix,
            // the zero reservation gap or the host sentinel tail is re-checked by
            // `dl_verify()` on the replay.
            result.guard_measured = true;
            // `--delay-io-us` is gated **per selected backend file-download row**:
            // this row's own counter delta has to prove that the hook fired, and the
            // `DStorageCounterField::DelayInjections` bit has to be valid - an
            // unreported counter is not evidence of anything, so a zero cannot pass
            // the gate on its own.
            if (opt.delay_io_us_set && has_file_info) {
                delay_gated_rows++;
                auto const injections_reported =
                    result.counters_reported &&
                    counter_case_reported(result.counter_validity_mask,
                                          DStorageCounterField::DelayInjections);
                if (!injections_reported) {
                    result.delay_gate = "fail";
                    delay_gate_failed = true;
                    any_failed = true;
                    LUISA_WARNING("download workload \"{}\": --delay-io-us {} was armed "
                                  "through {} but the backend does not report a valid "
                                  "delay_injections counter for this case "
                                  "(counters_reported = {}, validity mask = 0x{:x}), so "
                                  "the injection cannot be proven.",
                                  workload.name, opt.delay_io_us, delay_env,
                                  result.counters_reported ? "true" : "false",
                                  result.counter_validity_mask);
                } else if (result.counters.delay_injections == 0u) {
                    result.delay_gate = "fail";
                    delay_gate_failed = true;
                    any_failed = true;
                    LUISA_WARNING("download workload \"{}\": --delay-io-us {} was armed "
                                  "through {} but this row counted no injection at all; "
                                  "the backend has no hook at its I/O wait point, and a "
                                  "harness sleep is not a substitute for it.",
                                  workload.name, opt.delay_io_us, delay_env);
                } else {
                    result.delay_gate = "pass";
                }
            }
            // A counter that contradicts the row makes it ineligible for any gate
            // (visible, never silently gated).  `d2h_bytes` on a *file* download is
            // expected; a reported `bytes_written` of zero on a write route is not.
            if (has_file_info && result.counters_reported &&
                counter_case_reported(result.counter_validity_mask,
                                      DStorageCounterField::BytesWritten) &&
                result.counters.bytes_written == 0u &&
                result.counters.bytes_read == 0u) {
                LUISA_WARNING("download workload \"{}\": the backend reports a valid "
                              "bytes_written counter but this row wrote zero bytes; the "
                              "row is not gate-eligible.",
                              workload.name);
                result.counter_anomaly = true;
            }
            // ---- declared resource budgets --------------------------------
            // Enforced from this row's own evidence, never from a run-level average:
            //  * readback / operation depth: the validity-masked stream *peak* of the
            //    row (`peak_*` is a high-water mark since stream creation, so
            //    "peak <= declared" is the lifetime bound the row can claim).  An
            //    unreported peak stays unverified - a zero without the mask bit is not
            //    a measurement;
            //  * device staging / slots / workers: the actual effective geometry of the
            //    measured route;
            //  * pinned: the harness's own accounting (the backend's `peak_pinned_bytes`
            //    means something else and stays descriptive).
            result.budget = download_budget;
            result.budget.harness_pinned_peak_bytes = pinned_account.bytes();
            {
                auto const readback_known =
                    result.counters_reported &&
                    counter_case_reported(result.counter_validity_mask,
                                          DStorageCounterField::PeakReadbackBytes);
                auto const depth_known =
                    result.counters_reported &&
                    counter_case_reported(result.counter_validity_mask,
                                          DStorageCounterField::PeakOperationDepth);
                // A reported `0` geometry field means "the backend does not report it"
                // (`effective_io_threads` = "0 = not reported / worker-free path",
                // `effective_staging_buffer_size` = "0 when it does not report it"), not
                // "nothing was allocated".  Those zeroes are therefore passed as an
                // *unknown* observation, so the row reports `unverified` and is not
                // gate-eligible instead of passing as a measured zero.
                auto const staging_known = result.dl_staging_bytes != 0u;
                auto const slots_known = result.dl_ring_slots != 0u;
                auto const workers_known = result.io_threads != 0u;
                auto const readback_state =
                    classify_budget(result.budget.readback_bytes,
                                    result.counters.peak_readback_bytes, readback_known);
                auto const staging_state =
                    classify_budget(result.budget.device_staging_bytes,
                                    result.dl_staging_bytes, staging_known);
                auto const pinned_state =
                    classify_budget(result.budget.pinned_bytes,
                                    result.budget.harness_pinned_peak_bytes, true);
                auto const slots_state =
                    classify_budget(result.budget.slots,
                                    static_cast<uint64_t>(result.dl_ring_slots), slots_known);
                auto const depth_state =
                    classify_budget(result.budget.operation_depth,
                                    result.counters.peak_operation_depth, depth_known);
                auto const workers_state =
                    classify_budget(result.budget.workers,
                                    static_cast<uint64_t>(result.io_threads), workers_known);
                auto const budget_evaluation = evaluate_budget({
                    {"readback", readback_state, result.budget.readback_bytes,
                     result.counters.peak_readback_bytes},
                    {"device_staging", staging_state, result.budget.device_staging_bytes,
                     result.dl_staging_bytes},
                    {"pinned", pinned_state, result.budget.pinned_bytes,
                     result.budget.harness_pinned_peak_bytes},
                    {"slots", slots_state, result.budget.slots, result.dl_ring_slots},
                    {"depth", depth_state, result.budget.operation_depth,
                     result.counters.peak_operation_depth},
                    {"workers", workers_state, result.budget.workers, result.io_threads},
                });
                result.budget.status = budget_evaluation.status;
                result.budget.ok = budget_evaluation.ok;
                if (budget_evaluation.violated) {
                    budget_violations++;
                    result.counter_anomaly = true;
                    LUISA_WARNING("download workload \"{}\": a declared resource budget was "
                                  "exceeded ({}); the row is not gate-eligible and the run "
                                  "fails.",
                                  workload.name, result.budget.status.c_str());
                } else if (!budget_evaluation.ok) {
                    budget_unverified_rows++;
                    LUISA_WARNING("download workload \"{}\": a declared resource budget could "
                                  "not be verified ({}); the row is not gate-eligible. An "
                                  "explicit --budget-* option (or --ring-slots / --io-threads) "
                                  "declares the maximum, but a semantic the backend reports no "
                                  "geometry for (a documented `0` = \"not reported\") stays "
                                  "unverifiable either way - this run does not claim it.",
                                  workload.name, result.budget.status.c_str());
                }
            }
            result.gate_eligible = opt.verify && verified && !result.counter_anomaly &&
                                   result.delay_gate != "fail" && result.budget.ok &&
                                   !route_unproven && !opt.trace_stages;
            // A `--trace-stages` row is instrumented inside the timed region (clock +
            // queue query per submission), so it is a diagnostic row and never part of
            // a gate, however good the numbers look.
            result.diagnostic = opt.trace_stages;
            download_schedule_route.measured = true;

            LUISA_INFO("{:<30}|{:<6}|{:<26}|{:>6}|{:>10}|{:>9.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.2f}|{:>12.1f}|{:>7}",
                       result.name.c_str(), result.source.c_str(), result.pattern.c_str(),
                       result.requests, result.request_bytes,
                       static_cast<double>(result.total_bytes) / static_cast<double>(kMiB),
                       result.first_ms, result.min_ms, result.median_ms,
                       result.mean_ms, result.max_ms, result.gbps, result.requests_per_s,
                       verify_text(opt.verify, result.verified));
            results.emplace_back(std::move(result));
        }
        LUISA_INFO("{}", dl_rule.c_str());
        if (route_report_conflicts != 0u) {
            LUISA_WARNING("{} of the download file row(s) report a per-file route that "
                          "contradicts the requested --download-file-io without a "
                          "direct-I/O proof. `DStorageFileInfo::selected_download_mode` "
                          "is a backend report with no \"not implemented\" sentinel, so "
                          "such a row cannot claim its route: it is not gate-eligible "
                          "and says so in its `notes` cell.",
                          route_report_conflicts);
        }
        // The `--delay-io-us` gate is per *row* (`delay_gate` of every selected
        // backend file-download row) and was already evaluated inside the loop above;
        // there is deliberately no run-level aggregate here.
        if (opt.delay_io_us_set && delay_gated_rows == 0u) {
            LUISA_WARNING("--delay-io-us {} was requested but this selection contains no "
                          "backend file-download row (a host-only or filtered download "
                          "selection); the option is only gated on the backend "
                          "file-download route, so it is rejected instead of passing "
                          "vacuously.",
                          opt.delay_io_us);
            any_failed = true;
            delay_gate_failed = true;
        }


// ---- frozen reference implementations (phase 07) --------------------
        // Two archived references of the *same* large contiguous device->file
        // workload, so the backend's own download rows have an honest competitor:
        //
        //   ref_simple_whole       ordinary `BufferDownloadCommand`
        //                          (`BufferView::copy_to(span)`) on an ordinary compute
        //                          stream - *not* the backend's `dl_stream` - followed
        //                          by one positional write; functional comparison only,
        //                          never a tuned baseline.
        //   ref_pinned_ring_whole  a real N-slot pinned readback ring: N independent
        //                          `Download` allocations, one compute stream per slot,
        //                          up to N device->host copies in flight at once, a
        //                          `CommandList` GPU-completion callback handing each
        //                          chunk to `PositionalFileWriter`, and a
        //                          completed-write target that gates slot reuse.
        //   ref_d2h_only_whole     the same readback ring without any file write
        //                          (diagnostic).
        //   ref_async_write_whole  the write ring without any GPU work (diagnostic, its
        //                          slabs are pre-filled *outside* the timed region).
        //
        // Why one stream per slot: `CommandList::add_callback()` runs the callback after
        // the list retired on the GPU, but the callback is also that stream's tail - on
        // CUDA it is a stream host task, so later work of the *same* stream cannot start
        // before it ran.  One stream per slot therefore keeps N copies genuinely in
        // flight while the callback stays the sound (race-free) place where a slot's
        // bytes may be handed to the writer.  Every write is positional, on a handle the
        // harness opened itself - never the backend's, whose DX handle is already
        // associated with the download engine's completion port.
        //
        // The final wait of a reference is the actual end-to-end wait: every copy (and
        // therefore every write submission) completed, plus the writer's queue drain,
        // plus an OS flush only when `--flush` was requested.  Only then does the
        // sentinel verification run.
        //
        // A reference row is only emitted for `--cache-mode warm`: the harness-owned
        // handle is opened without bypass flags, so under `bypass`/`cold` the row would
        // compare a page-cache-warm competitor against backend rows that requested a
        // different cache state - the mixed-cache comparison the plan forbids.  The
        // implementation/settings are frozen in the row fields `reference`,
        // `reference_slots` and `reference_chunk_bytes`.
        if (want_reference && opt.cache_mode != CacheMode::Warm) {
            if (opt.reference == 1) {
                LUISA_WARNING("--reference on was requested together with --cache-mode {}: "
                              "the harness-owned reference writes through a plain OS handle "
                              "(no bypass flags), so it would always run page-cache-warm and "
                              "could not be compared against backend rows that asked for a "
                              "different cache state. Refusing the comparison.",
                              cache_mode_name(opt.cache_mode));
                any_failed = true;
            } else {
                LUISA_INFO("Reference rows are not emitted under --cache-mode {}: the "
                           "harness-owned handle cannot request that cache state, so the "
                           "comparison would mix cache states. Use --cache-mode warm for the "
                           "reference comparison.",
                           cache_mode_name(opt.cache_mode));
            }
        }
        auto const reference_allowed = want_reference && opt.cache_mode == CacheMode::Warm;
        if (reference_allowed) {
            auto const ref_chunk_bytes =
                std::max<size_t>(kFragment4K, opt.reference_chunk_kb * 1024u);
            auto const ref_slots = std::max<size_t>(2u, opt.reference_slots);
            auto const ref_total = large_bytes;
            auto const ref_chunk_count = (ref_total + ref_chunk_bytes - 1u) / ref_chunk_bytes;
            auto const ref_path = opt.dir / "ref_download.bin";
            luisa::vector<uint8_t> ref_baseline(ref_total + kFileGuard, kSentinel);
            luisa::vector<uint8_t> ref_readback;
            auto ref_chunk_size = [&](size_t index) noexcept {
                auto offset = index * ref_chunk_bytes;
                return std::min(ref_chunk_bytes, ref_total - offset);
            };
            auto ref_reset = [&]() noexcept {
                // Untimed setup: the whole file returns to the sentinel so the replay
                // proves the payload *and* the guard bytes.
                return write_binary_file(ref_path, ref_baseline.data(), ref_baseline.size());
            };
            /// Committed logical size of the reference's own destination file, read back
            /// from the file system (`0` when it has no destination file at all - the
            /// D2H-only component - and never a sentinel on a read error).
            auto ref_committed = [&]() noexcept -> size_t {
                auto size = file_size_or_max(ref_path);
                return size == std::numeric_limits<size_t>::max() ? size_t{0u} : size;
            };
            auto ref_verify_file = [&](std::string_view name) -> VerifyOutcome {
                VerifyOutcome outcome;
                // The reference *always* has a guard: the file is rewritten to
                // `ref_total + kFileGuard` bytes before every round and this function
                // verifies the trailing `kFileGuard` bytes.  Claiming it up front keeps
                // a guard *failure* visible as `guard_ok = fail` instead of "n/a" - a
                // failed guard must never look like an unmeasured one.
                outcome.guard_bytes = kFileGuard;
                auto size = file_size_or_max(ref_path);
                if (size != ref_total + kFileGuard) {
                    LUISA_WARNING("verification FAILED for \"{}\": the file is {} byte(s), "
                                  "expected {} (payload {} + guard {}).",
                                  name, size, ref_total + kFileGuard, ref_total, kFileGuard);
                    outcome.ok = false;
                    outcome.guard_ok = false;
                    return outcome;
                }
                if (!read_binary_file(ref_path, ref_readback)) {
                    LUISA_WARNING("verification FAILED for \"{}\": cannot read back \"{}\".",
                                  name, ref_path.string());
                    outcome.ok = false;
                    outcome.guard_ok = false;
                    return outcome;
                }
                outcome.ok = report_mismatch(
                    "reference payload", name,
                    luisa::span<const uint8_t>{ref_readback.data(), ref_total},
                    luisa::span<const uint8_t>{dl_pattern.data(), ref_total});
                if (!outcome.ok) { outcome.guard_ok = false; return outcome; }
                if (!all_bytes_are(luisa::span<const uint8_t>{ref_readback.data() + ref_total,
                                                              kFileGuard},
                                   kSentinel)) {
                    LUISA_WARNING("verification FAILED for \"{}\": the {} byte(s) of guard after "
                                  "the reference write were modified.",
                                  name, kFileGuard);
                    outcome.guard_ok = false;
                    return outcome;
                }
                outcome.guard_bytes = kFileGuard;
                return outcome;
            };
            // Slot ring of the readback reference: one independent `Download` allocation
            // per slot, so a slot is reused only after its copy completed and its write
            // retired.
            //
            // The slots are `shared_ptr`-owned on purpose (see `make_ring` below): a
            // callback that runs after a bounded wait already failed must not touch
            // freed memory.
            struct RefRing {
                luisa::vector<std::shared_ptr<DStorageHostMemory>> slots;
                /// Sum of the **actual** `size_bytes()` of every slot.  A backend may
                /// round an allocation up, and the pinned account has to report what was
                /// really allocated, not what was requested.
                size_t accounted_bytes{0u};
                bool valid{false};
            };
            pinned_account.clear(dstorage_bench::PinnedAccount::Scope::DownloadOwned);
            pinned_account.clear(dstorage_bench::PinnedAccount::Scope::DownloadPinned);
            auto make_ring = [&](size_t slot_bytes, dstorage_bench::PinnedAccount::Scope scope) {
                RefRing ring;
                ring.slots.reserve(ref_slots);
                for (auto i = size_t{0u}; i < ref_slots; i++) {
                    auto slot = ext->allocate_dstorage_host_memory(
                        slot_bytes, DStorageHostMemoryOption{.usage = DStorageHostMemoryUsage::Download});
                    if (!slot) {
                        LUISA_WARNING("Cannot allocate reference slot {} ({} byte(s)).",
                                      i, slot_bytes);
                        ring.valid = false;
                        return ring;
                    }
                    if (slot.size_bytes() < slot_bytes) {
                        LUISA_WARNING("Reference slot {} reports {} byte(s), expected {}.",
                                      i, slot.size_bytes(), slot_bytes);
                        ring.valid = false;
                        return ring;
                    }
                    // Account the *reported* size (which may be larger than the request)
                    // and keep the block alive through a `shared_ptr`: the ring callback
                    // and the writer job each take a reference, so a timeout can free
                    // the ring while a late callback/write would still read it.
                    ring.accounted_bytes += slot.size_bytes();
                    ring.slots.emplace_back(
                        std::make_shared<DStorageHostMemory>(std::move(slot)));
                    // The complete ring is accounted once below, not once per round.
                }
                ring.valid = true;
                pinned_account.set(scope, ring.accounted_bytes);
                return ring;
            };
            // One compute stream per slot - see the "why one stream per slot" note above.
            struct RefStreamRing {
                luisa::vector<Stream> streams;
                bool valid{false};
            };
            auto make_stream_ring = [&]() {
                RefStreamRing ring;
                ring.streams.reserve(ref_slots);
                for (auto i = size_t{0u}; i < ref_slots; i++) {
                    auto stream = device.create_stream(StreamTag::COPY);
                    if (!stream) {
                        LUISA_WARNING("Cannot create reference compute stream {}.", i);
                        ring.valid = false;
                        return ring;
                    }
                    ring.streams.emplace_back(std::move(stream));
                }
                ring.valid = true;
                return ring;
            };
            // One reference row.  It runs the same cold-first / warmup / timed-round
            // schedule as every other case (so `cold_first_ms` and `first_ms` mean the
            // same thing), with the *untimed* destination reset timed separately as
            // `setup_ms`; the replay after the timed rounds is the off-clock
            // verification.  A failing setup, cold-first, warmup or timed round fails
            // the row *and* the run: a reference that silently dropped a round would
            // understate its own cost.
            auto run_reference = [&](const char *name, const char *label,
                                     const char *reference_id, const char *host_mode,
                                     bool diagnostic, auto &&setup_body, auto &&round_body,
                                     auto &&replay_body, auto &&committed_probe) {
                luisa::vector<double> samples;
                samples.reserve(opt.rounds);
                auto setup_ms_sum = 0.0;
                auto setup_rounds = size_t{0u};
                // Committed logical size of the reference's own file, sampled after the
                // first round's setup (which writes it) and again after the last timed
                // round.  `0` for the reference without a destination file.
                auto committed_before = size_t{0u};
                auto committed_after = size_t{0u};
                auto committed_sampled = false;
                auto run_setup = [&]() noexcept -> bool {
                    Clock setup_clock;
                    setup_clock.tic();
                    auto ok = setup_body();
                    setup_ms_sum += setup_clock.toc();
                    setup_rounds++;
                    if (ok && !committed_sampled) {
                        committed_before = committed_probe();
                        committed_sampled = true;
                    }
                    return ok;
                };
                auto fail = [&](std::string_view phase) {
                    LUISA_WARNING("Reference \"{}\" could not run its {} round; skipping the "
                                  "row and failing the run.",
                                  name, phase);
                    any_failed = true;
                };
                // 1. the explicitly labelled cold-first submission (never a statistic)
                auto cold_first = -1.0;
                if (opt.cold_first) {
                    if (!run_setup()) { fail("cold-first (setup)"); return; }
                    cold_first = round_body();
                    if (cold_first < 0.0) { fail("cold-first"); return; }
                }
                auto first_ms = 0.0;
                auto first_recorded = false;
                // 2. warmups: a warmup failure is fatal, never absorbed
                for (auto w = size_t{0u}; w < opt.warmup; w++) {
                    if (!run_setup()) { fail("warmup (setup)"); return; }
                    auto const ms = round_body();
                    if (ms < 0.0) { fail("warmup"); return; }
                    if (!first_recorded) {
                        first_ms = ms;
                        first_recorded = true;
                    }
                }
                // 3. timed rounds
                for (auto r = size_t{0u}; r < opt.rounds; r++) {
                    if (!run_setup()) { fail("timed (setup)"); return; }
                    auto const ms = round_body();
                    if (ms < 0.0) { fail("timed"); return; }
                    if (!first_recorded) {
                        first_ms = ms;
                        first_recorded = true;
                    }
                    samples.push_back(ms);
                }
                if (samples.empty()) { fail("timed"); return; }
                // The committed size of the reference's own destination, read back from
                // the file rather than invented from the geometry.
                committed_after = committed_probe();
                // 4. the off-clock replay + sentinel verification of the reference
                Clock verify_clock;
                verify_clock.tic();
                auto outcome = VerifyOutcome{};
                if (opt.verify) { outcome = replay_body(); }
                auto const verify_ms = verify_clock.toc();
                auto const verified = opt.verify && outcome.ok && outcome.guard_ok;
                any_failed = any_failed || (opt.verify && !verified);
                auto stats = summarize(luisa::vector<double>{samples.begin(), samples.end()});
                auto const percentiles = dstorage_bench::latency_percentiles(
                    std::vector<double>{samples.begin(), samples.end()});
                CaseResult row;
                row.name = name;
                row.source = "device";
                row.pattern = label;
                row.requests = ref_chunk_count;
                row.request_bytes = ref_chunk_bytes;
                row.total_bytes = ref_total;
                row.first_ms = first_ms;
                row.min_ms = stats.min;
                row.median_ms = stats.median;
                row.mean_ms = stats.mean;
                row.max_ms = stats.max;
                row.gbps = stats.median > 0.0
                               ? static_cast<double>(ref_total) / (stats.median * 1e6)
                               : 0.0;
                row.requests_per_s = stats.median > 0.0
                                         ? static_cast<double>(ref_chunk_count) / (stats.median * 1e-3)
                                         : 0.0;
                row.verified = verified;
                row.direction = "download-reference";
                row.destination = "file-fixed";
                row.file_mode = "fixed";
                row.host_mode = host_mode;
                row.stream_type = "reference";
                row.cold_first_ms = cold_first;
                row.p50_ms = percentiles.p50;
                row.p95_ms = percentiles.p95;
                row.p99_ms = percentiles.p99;
                row.latency_samples = percentiles.samples;
                row.latency_basis = latency_basis_label(false, percentiles);
                // Command recording of a harness-owned row is not instrumented, so it is
                // reported as *not measured* instead of a fabricated `0.0`.
                row.encode_ms = -1.0;
                row.setup_ms = setup_rounds == 0u
                                   ? -1.0
                                   : setup_ms_sum / static_cast<double>(setup_rounds);
                row.verify_ms = verify_ms;
                row.guard_bytes = outcome.guard_bytes;
                row.guard_measured = outcome.guard_bytes != 0u;
                row.guard_ok = outcome.guard_ok;
                // The reference writes a real file: its committed size is a value the
                // row can report (0 when it has no destination file at all).
                row.committed_bytes = committed_after;
                row.committed_before_bytes = committed_before;
                row.committed_after_bytes = committed_after;
                // A reference has no DStorage queue to sample: the three backlog cells
                // stay `n/a` instead of claiming a measured empty queue.
                row.queue_sampled = false;
                row.peak_pending_requests = 0u;
                row.peak_pending_bytes = 0u;
                row.min_available_slots = 0xffffffffu;
                row.cache_mode_requested = cache_mode_name(opt.cache_mode);
                // Truthful here: the reference file is rewritten before every round and
                // its handle requests no bypass, so it is page-cache-warm by construction
                // (and rows are only emitted for `--cache-mode warm`).
                row.cache_mode_effective = "warm-page-cache";
                row.schedule_requested = schedule_mode_name(opt.schedule);
                row.schedule_effective = "n/a (harness-owned reference)";
                row.timestamp_source = "host-marker";
                row.timestamp_valid_bits = 0u;
                row.counters_reported = false;
                row.counter_validity_mask = 0u;
                row.counter_scope = "n/a-reference";
                row.counter_peak_scope = "n/a-reference";
                row.reference = reference_id;
                row.reference_slots = ref_slots;
                row.reference_chunk_bytes = ref_chunk_bytes;
                row.requested_upload_mode =
                    luisa::string{dstorage_upload_file_io_mode_name(upload_file_io_mode)};
                row.requested_download_mode =
                    luisa::string{dstorage_file_io_mode_name(download_file_io_mode)};
                row.selected_upload_mode = "n/a";
                row.selected_download_mode = "n/a";
                // An instrumented run (`--trace-stages`) is not a performance
                // configuration, so every one of its rows - including a reference - is
                // diagnostic and never gate-eligible.
                row.diagnostic = diagnostic || opt.trace_stages;
                row.delay_gate = "n/a";
                // ---- declared resource budgets ----------------------------
                // A harness-owned row has no backend stream, so the backend semantics
                // (readback / device staging / slots / depth / workers) are `n/a`: this
                // row makes no claim about them.  What it *does* claim is the harness's
                // own pinned accounting - the ring slots above are real pinned memory -
                // and that is enforced here, against the same declared maximum.
                //
                // The budget *provenance* is reference-specific: copying the download
                // route's `budget_source`/`budget_enforced_by` would name semantics this
                // row evaluates as n/a, so only the pinned entries are carried over.
                row.budget.readback_req_mb = download_budget.readback_req_mb;
                row.budget.device_staging_req_mb = download_budget.device_staging_req_mb;
                row.budget.pinned_req_mb = download_budget.pinned_req_mb;
                row.budget.operation_depth_req = download_budget.operation_depth_req;
                row.budget.workers_req = download_budget.workers_req;
                row.budget.pinned_bytes = download_budget.pinned_bytes;
                row.budget.source = luisa::format(
                    "readback=n/a-reference;pinned={};device_staging=n/a-reference;"
                    "slots=n/a-reference;depth=n/a-reference;workers=n/a-reference",
                    budget_pinned_source);
                row.budget.enforced_by =
                    "pinned=harness-accounting(backend-peak-pinned=descriptive-only;"
                    "the account is the sum of live harness scopes, i.e. a run-lifetime "
                    "high-water mark);readback/staging/slots/depth/workers=n/a-reference "
                    "(a harness-owned row has no backend stream)";
                row.budget.harness_pinned_peak_bytes = pinned_account.bytes();
                {
                    auto const pinned_state =
                        classify_budget(row.budget.pinned_bytes,
                                        row.budget.harness_pinned_peak_bytes, true);
                    auto const budget_evaluation = evaluate_budget({
                        {"readback", BudgetCheck::NotApplicable, 0u, 0u},
                        {"device_staging", BudgetCheck::NotApplicable, 0u, 0u},
                        {"pinned", pinned_state, row.budget.pinned_bytes,
                         row.budget.harness_pinned_peak_bytes},
                        {"slots", BudgetCheck::NotApplicable, 0u, 0u},
                        {"depth", BudgetCheck::NotApplicable, 0u, 0u},
                        {"workers", BudgetCheck::NotApplicable, 0u, 0u},
                    });
                    row.budget.status = budget_evaluation.status;
                    row.budget.ok = budget_evaluation.ok;
                    if (budget_evaluation.violated) {
                        budget_violations++;
                        LUISA_WARNING("reference \"{}\": the declared harness pinned budget "
                                      "was exceeded ({}); the row is not gate-eligible and "
                                      "the run fails.",
                                      name, row.budget.status.c_str());
                    } else if (!budget_evaluation.ok) {
                        budget_unverified_rows++;
                    }
                }
                row.gate_eligible = !row.diagnostic && opt.verify && verified && row.budget.ok;
                row.note = luisa::format(
                    "frozen reference {}: {} slot(s) x {} KiB, {} request(s), own OS handle "
                    "(never the backend's), GPU-completion callbacks + completed-write "
                    "targets, final wait = GPU completion + writer drain{}; counters are n/a "
                    "(a harness-owned row is not attributable to a backend stream) and "
                    "encode_ms is not measured",
                    reference_id, ref_slots, opt.reference_chunk_kb, ref_chunk_count,
                    opt.flush ? " + OS flush" : "");
                LUISA_INFO("{:<28}|{:<6}|{:<28}|{:>6}|{:>10}|{:>9.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.3f}|{:>10.2f}|{:>12.1f}|{:>7}",
                           row.name.c_str(), row.source.c_str(), row.pattern.c_str(),
                           row.requests, row.request_bytes,
                           static_cast<double>(row.total_bytes) / static_cast<double>(kMiB),
                           row.first_ms, row.min_ms, row.median_ms, row.mean_ms, row.max_ms,
                           row.gbps, row.requests_per_s,
                           verify_text(opt.verify, row.verified));
                results.emplace_back(std::move(row));
            };
            LUISA_INFO("Frozen references: {} MiB contiguous, {} slot(s), {} KiB chunk(s), "
                       "versions ref-simple-v1 / ref-ring-v2 / ref-d2h-only-v2 / "
                       "ref-write-only-v1.",
                       opt.large_mb, ref_slots, opt.reference_chunk_kb);

            // (1) simple reference: an ordinary BufferDownloadCommand on a compute stream
            // plus one positional write.  Functional comparison only.
            if (case_selected(opt.case_filters, "ref_simple_whole")) {
                note_case_matched("ref_simple_whole");
                luisa::vector<uint8_t> host(ref_total);
                auto setup_body = [&]() noexcept {
                    if (!ref_reset()) { return false; }
                    // Poison the host stage (untimed) so a download that publishes
                    // nothing cannot pass verification with the previous round's bytes.
                    std::memset(host.data(), kSentinel, host.size());
                    return true;
                };
                auto round_body = [&]() noexcept {
                    auto writer = dstorage_bench::PositionalFileWriter{};
                    if (!writer.open(ref_path)) { return -1.0; }
                    Clock clock;
                    clock.tic();
                    // Ordinary `BufferDownloadCommand` on an ordinary compute stream.
                    dl_compute_stream
                        << dl_src_buf.view(0u, ref_total)
                               .copy_to(luisa::span{host.data(), host.size()})
                        << synchronize();
                    if (!writer.write_at(0u, host.data(), host.size())) { return -1.0; }
                    // The optional OS flush is part of the measured final wait.
                    if (opt.flush && !writer.flush()) { return -1.0; }
                    return clock.toc();
                };
                auto replay_body = [&]() -> VerifyOutcome {
                    if (!setup_body() || round_body() < 0.0) {
                        VerifyOutcome failed;
                        failed.ok = false;
                        return failed;
                    }
                    return ref_verify_file("ref_simple_whole");
                };
                run_reference("ref_simple_whole", "reference simple", "ref-simple-v1",
                              "pageable", false, setup_body, round_body, replay_body,
                              ref_committed);
            }
            // (2) tuned N-slot pinned ring + asynchronous positional writes (`ref-ring-v2`).
            if (case_selected(opt.case_filters, "ref_pinned_ring_whole")) {
                note_case_matched("ref_pinned_ring_whole");
                auto ring = make_ring(ref_chunk_bytes,
                                      dstorage_bench::PinnedAccount::Scope::ReferenceRing);
                auto streams = make_stream_ring();
                if (!ring.valid || !streams.valid) {
                    any_failed = true;
                } else {
                    auto setup_body = [&]() noexcept { return ref_reset(); };
                    auto round_body = [&]() noexcept {
                        // The writer is round-local (private handle, fresh session) and is
                        // shared with the callbacks through a `shared_ptr`, so a late
                        // callback can never touch a destroyed writer.
                        struct RoundState {
                            RefRingCredits credits;
                            dstorage_bench::PositionalFileWriter writer;
                        };
                        auto state = std::make_shared<RoundState>();
                        if (!state->writer.open(ref_path)) { return -1.0; }
                        Clock clock;
                        clock.tic();
                        for (auto i = size_t{0u}; i < ref_chunk_count; i++) {
                            auto const slot_index = i % ref_slots;
                            auto const offset = i * ref_chunk_bytes;
                            auto const size = ref_chunk_size(i);
                            // Completed-write credit, per slot: the write that read these
                            // bytes for chunk `i - ref_slots` (i.e. the previous chunk of
                            // this slot) has to be retired before the GPU may overwrite
                            // them.  A global FIFO count would not be sound here, because
                            // the callbacks of different slots submit their writes in GPU
                            // completion order; the writer tags every job with its slot.
                            // (The GPU-side credit is the per-slot stream itself: chunk
                            // `i - ref_slots` was submitted to the same stream and its
                            // callback is that stream's tail.)
                            auto const slot_chunk = i / ref_slots;
                            if (slot_chunk != 0u &&
                                !state->writer.wait_tag_completed(
                                    static_cast<uint32_t>(slot_index), slot_chunk)) {
                                return -1.0;
                            }
                            auto slot = ring.slots[slot_index];// shared ownership
                            auto *bytes = static_cast<uint8_t *>(slot->data());
                            CommandList list;
                            list.reserve(1u, 1u);
                            list << dl_src_buf.view(offset, size)
                                        .copy_to(luisa::span{bytes, size});
                            // The callback is the only sound place to touch the slot: the
                            // backend runs it after the copy retired on the GPU, and it
                            // hands the bytes to the positional writer from there.
                            //
                            // Lifetime: the callback holds its own `shared_ptr` to the
                            // slot *and* passes it to the writer, whose job keeps it
                            // alive until the write retired.  Both the GPU credit and
                            // the completed-write target are bounded waits; when one of
                            // them gives up, this round fails and the ring goes away,
                            // but a late callback or a still-running write keeps the
                            // block alive instead of reading freed memory.
                            list.add_callback([state, offset, size, slot, slot_index] {
                                auto const write_ok = state->writer.submit(
                                    offset, slot->data(), size,
                                    static_cast<uint32_t>(slot_index), slot);
                                state->credits.publish(write_ok);
                            });
                            streams.streams[slot_index] << list.commit();
                        }
                        // The actual final wait: every copy completed (which implies every
                        // write was submitted), then the writer's queue drained.
                        if (!state->credits.wait_done(ref_chunk_count)) { return -1.0; }
                        if (!state->writer.wait_all()) { return -1.0; }
                        if (state->credits.write_failures() != 0u) { return -1.0; }
                        if (opt.flush && !state->writer.flush()) { return -1.0; }
                        return clock.toc();
                    };
                    auto replay_body = [&]() -> VerifyOutcome {
                        if (!setup_body() || round_body() < 0.0) {
                            VerifyOutcome failed;
                            failed.ok = false;
                            return failed;
                        }
                        return ref_verify_file("ref_pinned_ring_whole");
                    };
                    run_reference("ref_pinned_ring_whole", "reference pinned ring", "ref-ring-v2",
                                  "pinned", false, setup_body, round_body, replay_body,
                                  ref_committed);
                }
            }
            // (3) diagnostic: the readback ring only, on its own slots, no file I/O.
            pinned_account.clear(dstorage_bench::PinnedAccount::Scope::ReferenceRing);
            if (case_selected(opt.case_filters, "ref_d2h_only_whole")) {
                note_case_matched("ref_d2h_only_whole");
                auto ring = make_ring(ref_chunk_bytes,
                                      dstorage_bench::PinnedAccount::Scope::D2hRing);
                auto streams = make_stream_ring();
                if (!ring.valid || !streams.valid) {
                    any_failed = true;
                } else {
                    auto setup_body = []() noexcept { return true; };
                    auto round_body = [&]() noexcept {
                        auto credits = std::make_shared<RefRingCredits>();
                        Clock clock;
                        clock.tic();
                        for (auto i = size_t{0u}; i < ref_chunk_count; i++) {
                            auto const slot_index = i % ref_slots;
                            auto const offset = i * ref_chunk_bytes;
                            auto const size = ref_chunk_size(i);
                            auto *slot = ring.slots[slot_index].get();
                            auto *bytes = static_cast<uint8_t *>(slot->data());
                            CommandList list;
                            list.reserve(1u, 1u);
                            list << dl_src_buf.view(offset, size)
                                        .copy_to(luisa::span{bytes, size});
                            list.add_callback([credits] { credits->publish(true); });
                            // Per-slot stream: chunk `i - ref_slots` used this stream
                            // before, so its copy completed (or is ahead of us in the same
                            // queue) before this one may overwrite the slot.
                            streams.streams[slot_index] << list.commit();
                        }
                        // The only wait of this diagnostic: every copy completed.
                        if (!credits->wait_done(ref_chunk_count)) { return -1.0; }
                        return clock.toc();
                    };
                    // The replay *is* the verification here: every chunk is read back into
                    // its slot and compared with the device data it must contain.  There is
                    // no destination file, so no guard bytes are measured.
                    auto replay_body = [&]() -> VerifyOutcome {
                        VerifyOutcome outcome;
                        for (auto i = size_t{0u}; i < ref_chunk_count; i++) {
                            auto const slot_index = i % ref_slots;
                            auto const offset = i * ref_chunk_bytes;
                            auto const size = ref_chunk_size(i);
                            auto *slot = ring.slots[slot_index].get();
                            auto *bytes = static_cast<uint8_t *>(slot->data());
                            std::memset(bytes, kSentinel, size);
                            streams.streams[slot_index]
                                << dl_src_buf.view(offset, size)
                                       .copy_to(luisa::span{bytes, size})
                                << synchronize();
                            if (std::memcmp(bytes, dl_pattern.data() + offset, size) != 0) {
                                LUISA_WARNING("verification FAILED for \"ref_d2h_only_whole\": "
                                              "slot content of chunk {} does not match.",
                                              i);
                                outcome.ok = false;
                                return outcome;
                            }
                        }
                        return outcome;
                    };
                    LUISA_INFO("Reference \"ref_d2h_only_whole\" is a diagnostic: it measures "
                               "the readback ring only and is never an end-to-end throughput "
                               "result.");
                    run_reference("ref_d2h_only_whole", "reference d2h only",
                                  "ref-d2h-only-v2", "owned", true, setup_body, round_body,
                                  replay_body,
                                  []() noexcept -> size_t { return 0u; });
                }
            }
            // (4) diagnostic: asynchronous positional writes only (no GPU work).
            pinned_account.clear(dstorage_bench::PinnedAccount::Scope::D2hRing);
            if (case_selected(opt.case_filters, "ref_async_write_whole")) {
                note_case_matched("ref_async_write_whole");
                // One pre-filled slab per slot; a batch of `ref_slots` chunks is
                // submitted, drained, and the slabs are refilled *outside* the timed
                // region, so the timed span is submit + final wait only.
                std::vector<std::unique_ptr<dstorage_bench::AlignedHostBytes>> slabs;
                slabs.reserve(ref_slots);
                auto ok = true;
                for (auto i = size_t{0u}; i < ref_slots && ok; i++) {
                    slabs.emplace_back(std::make_unique<dstorage_bench::AlignedHostBytes>(
                        ref_chunk_bytes));
                    ok = slabs.back()->valid();
                }
                if (!ok) {
                    LUISA_WARNING("Cannot allocate the reference write-only slabs.");
                    any_failed = true;
                } else {
                    auto setup_body = [&]() noexcept { return ref_reset(); };
                    auto round_body = [&]() noexcept {
                        auto writer = dstorage_bench::PositionalFileWriter{};
                        if (!writer.open(ref_path)) { return -1.0; }
                        auto total_ms = 0.0;
                        for (auto batch = size_t{0u}; batch * ref_slots < ref_chunk_count; batch++) {
                            // Untimed refill of the slab that this batch writes.
                            for (auto s = size_t{0u}; s < ref_slots; s++) {
                                auto i = batch * ref_slots + s;
                                if (i >= ref_chunk_count) { break; }
                                auto offset = i * ref_chunk_bytes;
                                auto size = ref_chunk_size(i);
                                std::memcpy(slabs[s]->data(), dl_pattern.data() + offset, size);
                            }
                            Clock clock;
                            clock.tic();
                            for (auto s = size_t{0u}; s < ref_slots; s++) {
                                auto i = batch * ref_slots + s;
                                if (i >= ref_chunk_count) { break; }
                                auto offset = i * ref_chunk_bytes;
                                auto size = ref_chunk_size(i);
                                if (!writer.submit(offset, slabs[s]->data(), size)) {
                                    return -1.0;
                                }
                            }
                            if (!writer.wait_all()) { return -1.0; }
                            total_ms += clock.toc();
                        }
                        if (opt.flush) {
                            Clock flush_clock;
                            flush_clock.tic();
                            if (!writer.flush()) { return -1.0; }
                            total_ms += flush_clock.toc();
                        }
                        return total_ms;
                    };
                    auto replay_body = [&]() -> VerifyOutcome {
                        if (!setup_body() || round_body() < 0.0) {
                            VerifyOutcome failed;
                            failed.ok = false;
                            return failed;
                        }
                        return ref_verify_file("ref_async_write_whole");
                    };
                    run_reference("ref_async_write_whole", "reference async write",
                                  "ref-write-only-v1", "pageable", true, setup_body,
                                  round_body, replay_body, ref_committed);
                }
            }
        }
    }// <- download files/streams die here, before the directory is removed

// ---- CSV ----------------------------------------------------------
    // A default run keeps the historical 15-column layout so a new recording can be
    // diffed against the archived pre-06 baselines.  A run that includes download
    // workloads, a non-default upload route, an explicit metadata label, a phase-07
    // control, `--batch` or `--no-verify` appends the metadata columns:
    //  * `requested_*` = the mode this run asked the stream for;
    //  * `file_report_selected_*` = the *per-file backend report* of
    //    `query_file_info()` (`n/a` for a pinned/owned host row, which has no file
    //    route at all);
    //  * geometry/route flags from `query_stream_info()` / `query_file_info()`;
    //  * the *requested* workload/geometry knobs (`req_*`), the batch/flush/delay
    //    configuration and the exact case filter that produced the table;
    //  * `final_*` = `query_queue_status()` sampled after the last timed round;
    //  * the free-form `--machine/--driver/--filesystem/--route-label` labels.
    // `verified` reads `skip` in an extended run when `--no-verify` was given; the
    // legacy 15-column layout is only used when verification really ran, so it can
    // keep its historical `true` and still diff cleanly.
    //
    // Every free-form cell goes through `csv_cell()` (quoted when it contains a
    // comma, a quote or a line break) and every serialised row is checked against the
    // header's own field count before it is written: an unquoted comma can never
    // shift the columns of the row it belongs to or of the rows after it.
    if (!opt.csv_path.empty()) {
        std::ofstream csv{opt.csv_path, std::ios::out | std::ios::trunc};
        if (!csv) {
            LUISA_WARNING("Cannot open the CSV file \"{}\" for writing; skipping CSV output.",
                          opt.csv_path);
        } else {
            auto const batch_mode = !opt.batch
                                        ? "off"
                                        : (opt.batch_unordered ? "unordered" : "ordered");
            luisa::string case_filter_cell{"all"};
            if (!opt.case_filters.empty()) {
                case_filter_cell.clear();
                for (auto const &filter : opt.case_filters) {
                    if (!case_filter_cell.empty()) { case_filter_cell.push_back(';'); }
                    case_filter_cell += filter;
                }
            }
            std::string header =
                "backend,case,source,pattern,requests,req_bytes,total_bytes,"
                "first_ms,min_ms,median_ms,mean_ms,max_ms,median_gbps,req_per_s,verified";
            if (extended_csv) {
                header +=
                    ",direction,destination,file_mode,host_mode,stream_type,"
                    "requested_upload_file_io_mode,requested_download_file_io_mode,"
                    "file_report_selected_upload_mode,file_report_selected_download_mode,"
                    "hardware_direct_upload,hardware_direct_download,"
                    "native_upload_stream_registered,native_download_stream_registered,"
                    "ul_staging_bytes,dl_ring_slots,dl_chunk_bytes,dl_staging_bytes,dl_queue_capacity,"
                    "io_threads,committed_bytes,reserved_bytes,growth_failed,"
                    "route_limited_by_mapping_coherence,upload_file_offset_alignment,"
                    "download_file_offset_alignment,download_file_size_alignment,"
                    "final_pending_requests,final_available_slots,final_pending_bytes,"
                    "machine,driver,filesystem,route_label,"
                    "setup_ms,verify_ms,notes";
                // ---- phase 07: appended *after* every pre-existing column ----
                // `counter_stream_peak_*` is not a per-case value: it is the stream's
                // high-water mark since creation (`counter_scope` says so).
                header +=
                    ",cache_mode_requested,cache_mode_effective,build,rounds_timed,"
                    "warmup_rounds,cold_first_ms,p50_ms,p95_ms,p99_ms,latency_samples,"
                    "latency_basis,encode_ms,peak_pending_requests,peak_pending_bytes,"
                    "min_available_slots,queue_sampled,schedule_requested,schedule_effective,"
                    "timestamp_source,timestamp_valid_bits,committed_before_bytes,"
                    "committed_after_bytes,guard_bytes,guard_ok,counters_reported,"
                    "counter_commands,counter_copy_submissions,counter_io_submissions,"
                    "counter_io_writes,counter_d2h_bytes,counter_host_memcpy_bytes,"
                    "counter_bytes_read,counter_bytes_written,counter_slot_waits,"
                    "counter_delay_injections,counter_flush_operations,"
                    "counter_metadata_operations,counter_append_reservations,"
                    "counter_staged_fallbacks,counter_stream_peak_readback_bytes,"
                    "counter_stream_peak_pinned_bytes,counter_stream_peak_operation_depth,"
                    "reference,reference_slots,reference_chunk_bytes,counters";
                // ---- the requested configuration and the gate bookkeeping ----
                header +=
                    ",counter_scope,counter_peak_scope,counter_validity_mask,guard_measured,"
                    "diagnostic,gate_eligible,delay_gate,counter_anomaly,"
                    "req_large_mb,req_staging_mb,req_frag_count,req_small_files,"
                    "req_strict_count,req_download_staging_mb,req_download_queue_capacity,"
                    "req_chunk_kb,req_ring_slots,req_io_threads,req_growth_quantum_mb,"
                    "req_append_count,batch_mode,flush,delay_io_us,verify_enabled,"
                    "trace_stages,req_case_filter";
                // ---- declared resource budgets (phase 07 acceptance) -----------
                // Requested first, then the effective maxima this run really declared
                // (derived from the requested configuration and the effective geometry
                // *before* the workloads), then the per-row enforcement outcome.
                header +=
                    ",budget_readback_req_mb,budget_pinned_req_mb,"
                    "budget_device_staging_req_mb,budget_operation_depth_req,"
                    "budget_workers_req,budget_readback_effective_bytes,"
                    "budget_device_staging_effective_bytes,budget_pinned_effective_bytes,"
                    "budget_slots_effective,budget_operation_depth_effective,"
                    "budget_workers_effective,budget_harness_pinned_peak_bytes,"
                    "budget_source,budget_enforced_by,budget_status,budget_ok,"
                    "cold_first_enabled";
            }
            csv << header << '\n';
            auto const expected_fields = csv_field_count(header);
            if (expected_fields == std::numeric_limits<size_t>::max()) {
                LUISA_WARNING("The CSV header of \"{}\" is not well formed; refusing to write "
                              "rows that cannot be validated against it.",
                              opt.csv_path);
                any_failed = true;
            } else {
                auto written = size_t{0u};
                for (auto const &r : results) {
                    std::ostringstream row;
                    row << csv_cell(backend) << ',' << csv_cell(r.name) << ','
                        << csv_cell(r.source) << ',' << csv_cell(r.pattern) << ','
                        << r.requests << ',' << r.request_bytes << ',' << r.total_bytes << ','
                        << std::fixed << std::setprecision(6)
                        << r.first_ms << ',' << r.min_ms << ',' << r.median_ms << ','
                        << r.mean_ms << ',' << r.max_ms << ','
                        << std::setprecision(3) << r.gbps << ','
                        << std::setprecision(1) << r.requests_per_s << ','
                        // An extended recording says `skip` when verification did not
                        // run: `true` would claim a check that never happened.  The
                        // legacy layout is only used when verification ran, so its
                        // historical value stays diffable.
                        << (extended_csv ? (opt.verify ? csv_bool(r.verified) : "skip")
                                         : csv_bool(r.verified));
                    if (extended_csv) {
                        // Timings: `*_ms` above are end-to-end (submit + execute + wait).
                        // `setup_ms` (destination creation + recording) and `verify_ms`
                        // (the byte-exact verification) are excluded from them and
                        // reported here; the public contract exposes no per-stage GPU/IO
                        // timing, so none is reported.
                        row << ',' << csv_cell(r.direction) << ',' << csv_cell(r.destination)
                            << ',' << csv_cell(r.file_mode) << ',' << csv_cell(r.host_mode)
                            << ',' << csv_cell(r.stream_type)
                            << ',' << csv_cell(r.requested_upload_mode)
                            << ',' << csv_cell(r.requested_download_mode)
                            << ',' << csv_cell(r.selected_upload_mode)
                            << ',' << csv_cell(r.selected_download_mode)
                            << ',' << csv_bool(r.hardware_direct_upload)
                            << ',' << csv_bool(r.hardware_direct_download)
                            << ',' << csv_bool(r.native_upload_stream)
                            << ',' << csv_bool(r.native_download_stream)
                            << ',' << r.ul_staging_bytes
                            << ',' << r.dl_ring_slots << ',' << r.dl_chunk_bytes
                            << ',' << r.dl_staging_bytes << ',' << r.dl_queue_capacity
                            << ',' << r.io_threads << ',' << r.committed_bytes
                            << ',' << r.reserved_bytes
                            << ',' << csv_bool(r.growth_failed)
                            << ',' << csv_bool(r.route_limited)
                            << ',' << r.upload_offset_alignment
                            << ',' << r.download_offset_alignment
                            << ',' << r.download_size_alignment
                            << ',' << r.final_pending_requests
                            << ',' << r.final_available_slots
                            << ',' << r.final_pending_bytes
                            << ',' << csv_cell(opt.machine) << ',' << csv_cell(opt.driver)
                            << ',' << csv_cell(opt.filesystem) << ',' << csv_cell(opt.route_label)
                            << ',' << std::setprecision(6) << r.setup_ms
                            << ',' << std::setprecision(6) << r.verify_ms
                            << ',' << csv_cell(r.note)
                            // ---- phase 07 --------------------------------------
                            << ',' << csv_cell(r.cache_mode_requested)
                            << ',' << csv_cell(r.cache_mode_effective)
                            << ',' << build_mode_name() << ',' << opt.rounds
                            << ',' << opt.warmup
                            << ',' << std::setprecision(6) << r.cold_first_ms
                            << ',' << std::setprecision(6) << r.p50_ms
                            << ',' << std::setprecision(6) << r.p95_ms
                            << ',' << std::setprecision(6) << r.p99_ms
                            << ',' << r.latency_samples << ',' << csv_cell(r.latency_basis)
                            << ',' << std::setprecision(6) << r.encode_ms
                            << ',' << (r.queue_sampled
                                           ? std::to_string(r.peak_pending_requests)
                                           : std::string{"n/a"})
                            << ',' << (r.queue_sampled
                                           ? std::to_string(r.peak_pending_bytes)
                                           : std::string{"n/a"})
                            << ',' << (r.queue_sampled
                                           ? std::to_string(r.min_available_slots)
                                           : std::string{"n/a"})
                            << ',' << csv_bool(r.queue_sampled)
                            << ',' << csv_cell(r.schedule_requested)
                            << ',' << csv_cell(r.schedule_effective)
                            << ',' << csv_cell(r.timestamp_source) << ',' << r.timestamp_valid_bits
                            << ',' << r.committed_before_bytes << ',' << r.committed_after_bytes
                            << ',' << r.guard_bytes
                            << ',' << csv_guard(opt.verify, r.guard_measured, r.guard_ok)
                            << ',' << csv_bool(r.counters_reported)
                            << ',' << r.counters.commands
                            << ',' << r.counters.copy_submissions
                            << ',' << r.counters.io_submissions
                            << ',' << r.counters.io_writes
                            << ',' << r.counters.d2h_bytes
                            << ',' << r.counters.host_memcpy_bytes
                            << ',' << r.counters.bytes_read
                            << ',' << r.counters.bytes_written
                            << ',' << r.counters.slot_waits
                            << ',' << r.counters.delay_injections
                            << ',' << r.counters.flush_operations
                            << ',' << r.counters.metadata_operations
                            << ',' << r.counters.append_reservations
                            << ',' << r.counters.staged_fallbacks
                            << ',' << r.counters.peak_readback_bytes
                            << ',' << r.counters.peak_pinned_bytes
                            << ',' << r.counters.peak_operation_depth
                            << ',' << csv_cell(r.reference) << ',' << r.reference_slots
                            << ',' << r.reference_chunk_bytes
                            << ',' << csv_cell(counter_cell(r.counters))
                            // ---- configuration + gate bookkeeping --------------
                            << ',' << csv_cell(r.counter_scope)
                            << ',' << csv_cell(r.counter_peak_scope)
                            << ',' << luisa::format("0x{:x}", r.counter_validity_mask)
                            << ',' << csv_bool(r.guard_measured)
                            << ',' << csv_bool(r.diagnostic)
                            << ',' << csv_bool(r.gate_eligible)
                            << ',' << csv_cell(r.delay_gate)
                            << ',' << csv_bool(r.counter_anomaly)
                            << ',' << opt.large_mb << ',' << opt.staging_mb
                            << ',' << opt.frag_count << ',' << opt.small_files
                            << ',' << opt.strict_count << ',' << opt.download_staging_mb
                            << ',' << opt.download_queue_capacity << ',' << opt.chunk_kb
                            << ',' << opt.ring_slots << ','
                            << (opt.io_threads_set ? std::to_string(opt.io_threads)
                                                   : std::string{"default"})
                            << ',' << opt.growth_quantum_mb << ',' << opt.append_count
                            << ',' << batch_mode
                            << ',' << csv_bool(opt.flush)
                            << ',' << (opt.delay_io_us_set ? std::to_string(opt.delay_io_us)
                                                           : std::string{"off"})
                            << ',' << csv_bool(opt.verify)
                            << ',' << csv_bool(opt.trace_stages)
                            << ',' << csv_cell(case_filter_cell)
                            // ---- declared resource budgets --------------------
                            << ',' << r.budget.readback_req_mb
                            << ',' << r.budget.pinned_req_mb
                            << ',' << r.budget.device_staging_req_mb
                            << ',' << r.budget.operation_depth_req
                            << ',' << r.budget.workers_req
                            << ',' << r.budget.readback_bytes
                            << ',' << r.budget.device_staging_bytes
                            << ',' << r.budget.pinned_bytes
                            << ',' << r.budget.slots
                            << ',' << r.budget.operation_depth
                            << ',' << r.budget.workers
                            << ',' << r.budget.harness_pinned_peak_bytes
                            << ',' << csv_cell(r.budget.source)
                            << ',' << csv_cell(r.budget.enforced_by)
                            << ',' << csv_cell(r.budget.status)
                            << ',' << csv_bool(r.budget.ok)
                            << ',' << csv_bool(opt.cold_first);
                    }
                    auto const text = row.str();
                    auto const fields = csv_field_count(text);
                    if (fields != expected_fields) {
                        // Never archive a row whose columns do not line up with the
                        // header: it would shift every following column of that row
                        // (this is exactly how an unquoted comma in `notes` used to
                        // corrupt the reference rows) and the run fails instead.
                        LUISA_WARNING("CSV row for \"{}\" has {} field(s), the header has {}; "
                                      "refusing to write it ({} free-form cell(s) probably need "
                                      "quoting).",
                                      r.name.c_str(), fields, expected_fields,
                                      extended_csv ? 5 : 0);
                        any_failed = true;
                        continue;
                    }
                    csv << text << '\n';
                    written++;
                }
                csv.flush();
                LUISA_INFO("Wrote {} of {} row(s) to the CSV file \"{}\" ({} metadata).",
                           written, results.size(), opt.csv_path,
                           extended_csv ? "extended" : "legacy");
            }
        }
    }

    // ---- stage trace -----------------------------------------------------
    // Host markers and host-observed waits only: the public contract exposes no
    // per-stage GPU timing, so a record never claims a GPU timestamp.  The
    // `timestamp_source` column of the results CSV says which evidence a backend
    // reports at all (`not-reported` / `host-marker` / `fence` / `event` /
    // `gpu-timestamp`).
    if (opt.trace_stages) {
        if (opt.trace_csv_path.empty()) {
            LUISA_INFO("Stage trace: {} record(s) collected (no --trace-csv path given).",
                       trace_records.size());
        } else {
            std::ofstream trace{opt.trace_csv_path, std::ios::out | std::ios::trunc};
            if (!trace) {
                LUISA_WARNING("Cannot open the trace CSV \"{}\" for writing.",
                              opt.trace_csv_path);
            } else {
                std::string const trace_header =
                    "backend,case,phase,evidence,start_us,duration_us,bytes,notes";
                trace << trace_header << '\n';
                auto const trace_fields = csv_field_count(trace_header);
                for (auto const &record : trace_records) {
                    // Same rule as the results CSV: a free-form `notes` cell is quoted
                    // and the record has to match the header's field count.
                    std::ostringstream row;
                    row << csv_cell(backend) << ',' << csv_cell(record.case_name) << ','
                        << csv_cell(record.phase) << ',' << csv_cell(record.evidence) << ','
                        << std::fixed << std::setprecision(3) << record.start_us << ','
                        << std::setprecision(3) << record.duration_us << ','
                        << record.bytes << ',' << csv_cell(record.note);
                    auto const text = row.str();
                    if (csv_field_count(text) != trace_fields) {
                        LUISA_WARNING("Stage-trace record for \"{}\" does not match its "
                                      "header; refusing to write it.",
                                      record.case_name);
                        any_failed = true;
                        continue;
                    }
                    trace << text << '\n';
                }
                trace.flush();
                LUISA_INFO("Wrote {} stage record(s) to \"{}\" (host/fence evidence only).",
                           trace_records.size(), opt.trace_csv_path);
            }
        }
    }

    // ---- cleanup ---------------------------------------------------------
    if (opt.keep_files) {
        LUISA_INFO("Keeping the temporary directory \"{}\" (--keep-files).", opt.dir.string());
    } else {
        std::error_code ec;
        std::filesystem::remove_all(opt.dir, ec);
        if (ec) {
            LUISA_WARNING("Cannot remove the temporary directory \"{}\": {}",
                          opt.dir.string(), ec.message());
        } else {
            LUISA_INFO("Removed the temporary directory \"{}\".", opt.dir.string());
        }
    }

    // Diagnostic gates of the phase-07 controls: a requested backend knob that did not
    // take effect invalidates the row, so it fails the run instead of being printed.
    //
    // `--delay-io-us` was evaluated *per row* inside the download loop (a row whose
    // `delay_gate` is `fail` already set `any_failed`); `delay_gate_failed` only adds
    // the case of a run that selected no backend file-download row at all.  There is
    // no aggregate "some stream injected" flag any more, because that let one
    // direction's hook mask the other's absence.
    if (opt.delay_io_us_set && delay_gate_failed) {
        LUISA_WARNING("--delay-io-us {} was armed through {} but no selected backend "
                      "file-download row observed an injection; the backend has no hook "
                      "at the I/O wait point, and a harness sleep is not a substitute "
                      "for it.",
                      opt.delay_io_us, delay_env);
        any_failed = true;
    }
    // The schedule is verified per *measured* route: a serial baseline that the
    // backend does not report (or reports as pipelined) never ran, and an
    // upload-only serial request was already rejected above because no backend
    // reports a schedule for an upload stream.
    any_failed = any_failed || !schedule_route_ok(upload_schedule_route);
    any_failed = any_failed || !schedule_route_ok(download_schedule_route);
    // Declared resource budgets (phase 07 acceptance): a case that exceeded one of the
    // maxima this run declared *before* measuring makes the run fail, and a maximum the
    // run could not verify makes the affected rows ineligible for any gate.  Neither is
    // ever silently dropped.
    if (budget_violations != 0u) {
        LUISA_WARNING("{} case(s) exceeded a declared resource budget. A bounded run may "
                      "not exceed its own declared maximum, so this recording is not an "
                      "acceptance result (see `budget_status` of the rows).",
                      budget_violations);
        any_failed = true;
    }
    if (budget_unverified_rows != 0u) {
        LUISA_WARNING("{} case(s) declared a resource maximum this run could not verify; "
                      "those rows report `budget_status = <semantic>=unverified` and are "
                      "never `gate_eligible` (fail-closed: the harness does not claim a "
                      "bound it cannot prove).",
                      budget_unverified_rows);
    }
      LUISA_INFO("Resource budgets: harness/reference pinned {:.3f} MiB ({} byte(s)), {} "
                 "violation(s), {} row(s) with an unverifiable maximum.",
                 static_cast<double>(pinned_account.bytes()) / static_cast<double>(kMiB),
                 pinned_account.bytes(), budget_violations, budget_unverified_rows);
      // Native effect (plan section 8): a row only proves the native path when it
      // reports a *registered* native stream; no zero counter can stand in for that.
      auto const native_rows =
          std::count_if(results.begin(), results.end(), [](CaseResult const &r) noexcept {
              return r.native_upload_stream || r.native_download_stream;
          });
      if (native_rows == 0) {
          LUISA_INFO("Native-effect gate: NOT ESTABLISHED - none of the {} measured row(s) "
                     "reports a registered native stream, so this recording contains no "
                     "native route and no zero-counter proof of one (counter_d2h_bytes = 0 "
                     "without a valid mask means \"not reported\").",
                     results.size());
      } else {
          LUISA_INFO("Native-effect gate: {} of {} measured row(s) report a registered "
                     "native stream (see native_upload_stream_registered / "
                     "native_download_stream_registered).",
                     static_cast<size_t>(native_rows), results.size());
      }
    if (!unmatched_case_filters.empty()) {
        // Every requested exact name has to match a case of this run.
        report_unknown_filters();
        return 1;
    }
    if (any_failed) {
        LUISA_WARNING("DStorage benchmark FAILED: at least one case did not reproduce its "
                      "source data, or a requested diagnostic control did not take effect "
                      "(see the warnings above).");
        return 1;
    }
    LUISA_INFO("DStorage benchmark finished: {} case(s) measured{}.", results.size(),
               opt.verify ? ", all verified" : ", verification skipped");
    return 0;
}
