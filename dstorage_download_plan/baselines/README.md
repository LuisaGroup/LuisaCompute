# DStorage upload baselines (pre-06 and post-06)

Phase-07 recordings are separated under `phase07/`; read
`phase07/README.md` and `../07_performance_evidence.md` for their paired protocols and
explicitly unmet gates.  The files below remain the unchanged phase-06 archive.

This directory holds the archived benchmark CSVs of the phase-06 work, in two kinds:
one-round **smoke** files, and the multi-round **pre/post upload pair** that the
comparability statement is based on. Every file was produced on the same machine with the
archived XMake test target; no value in them has been edited.

## Files

| file | rows | columns | what it is |
|---|---|---|---|
| `pre06_{dx,vk,cuda}_upload.csv` | 20 | 15 | one-round smoke baselines captured before the phase-06 benchmark changes |
| `pre06_{be}_upload_5rounds.csv` | 20 | 15 | the **pre-change** upload recordings: pre-phase-06 harness, 5 rounds, 1 warmup |
| `post06_{be}_upload_5rounds.csv` | 20 | 15 | the **current** upload recordings, identical arguments, same machine |
| `post06_{be}_upload_host_staged_5rounds.csv` (`vk`, `cuda`) | 20 | 51 | forced upload `HostStaged` on the two backends that advertise it |
| `post06_{be}_both.csv` | 28 | 51 | `--direction both`: 20 upload + 8 download cases |
| `post06_{be}_download_host_staged.csv` | 8 | 51 | forced `--download-file-io host-staged` |

`{be}` is `dx`, `vk` or `cuda`. All 20 upload case names, sources, request counts and request
sizes are identical in every upload file above (checked programmatically per backend), and
every row in every file is `verified = true`.

## What the smoke baselines are, and what they are not

* They are **smoke baselines**: one timed round, `--warmup 0`, `--large-mb 16`. Every row
  therefore has `first_ms == min_ms == median_ms == mean_ms == max_ms`.
* They carry **no** machine/driver/filesystem/route labels - those options did not exist when
  they were captured. They prove that the 20 upload patterns ran and verified and give an
  order-of-magnitude reference; they are not a noise-controlled measurement.
* The noise-controlled comparison is the `*_upload_5rounds.csv` pair below, not these files.
  A claim is never made from the smoke files alone.

## The multi-round protocol

Both members of the pair use the same arguments:

```
--rounds 5 --warmup 1 --large-mb 16 --frag-count 16 --small-files 4 --strict-count 4 --upload-mode legacy
```

* `pre06_*_upload_5rounds.csv` was captured by temporarily compiling the **pre-phase-06
  harness** (`git show HEAD:src/tests/benchmark/benchmark_dstorage.cpp`) and then restoring the
  current harness in a `finally` block, so the working tree ended with the current sources and
  the restoration was checked.
* `post06_*_upload_5rounds.csv` was captured identically with the current harness.
* Both are the historical **15-column** schema, so the two files diff row by row.

## The equivalence statement they support

> The upload path executes the **same workloads and produces the same verified bytes**, with
> timing changes inside the observed **run-order and microbenchmark noise**.

That is the whole claim. It is *not* "all measurement ranges overlap", and it is not a
universal performance guarantee.

Per-case post/pre median ratios in the archived pair span about 0.66-1.00 on dx, 0.82-1.54 on
vk and 0.91-1.13 on cuda; the large transfers stay at 0.98-1.02 on all three backends.

The one ratio that looked like a regression - vk `disk_frag_64k_unordered`, post/pre median
1.54 - is the smallest case in the table (tens of microseconds) and turned out to be
**run-order noise**:

* repeating the same pair with the execution order reversed gave a ratio of **0.64**, i.e. the
  sign of the difference follows the order, not the harness;
* two extra interleaved repeats of the pair gave 1.12 and 1.23;
* the pre-change harness alone varied by ~25% between two of its own repeats (0.755).

Those extra vk interleaved repeats and the reversed-order A/B were run for exactly this
reason. Their six raw CSVs and command/order notes are archived unedited in
`interleaved/`; the canonical one-shot 5-round pair per backend remains in this directory.

## Exact archived commands

The one-round smoke files were produced with the default temporary directory
(`%TEMP%\luisa_dstorage_bench`, removed on exit):

```bash
xmake run benchmark_dstorage dx --rounds 1 --warmup 0 --large-mb 16 --frag-count 16 --small-files 4 --strict-count 4 --csv pre06_dx_upload.csv
xmake run benchmark_dstorage vk --rounds 1 --warmup 0 --large-mb 16 --frag-count 16 --small-files 4 --strict-count 4 --csv pre06_vk_upload.csv
xmake run benchmark_dstorage cuda --rounds 1 --warmup 0 --large-mb 16 --frag-count 16 --small-files 4 --strict-count 4 --csv pre06_cuda_upload.csv
```

The HostStaged, forced-download and `--direction both` files use the same workload arguments
(16 MiB large transfer, 16 fragments, 4 small files, 4 strict) plus `--csv <file>`, the
direction/mode options and the metadata labels listed below. Reproduce the 15-column files
with the current binary by dropping the three downloads from a default run:

```bash
xmake run benchmark_dstorage dx --rounds 5 --warmup 1 --large-mb 16 --frag-count 16 --small-files 4 --strict-count 4 --csv new_dx_upload.csv
```

A default run (`--direction upload`, `--upload-mode legacy`, no metadata labels) still writes
the same **15-column** schema, so `diff` against `pre06_*_upload*.csv` and
`post06_*_upload_5rounds.csv` stays meaningful. Any run that includes downloads, a
non-legacy upload route **or an explicit metadata label** writes the extended schema and is
deliberately *not* byte-comparable with the 15-column files.

## CSV schema (15-column files)

```text
backend,case,source,pattern,requests,req_bytes,total_bytes,
first_ms,min_ms,median_ms,mean_ms,max_ms,median_gbps,req_per_s,verified
```

* `source` is `disk` (file source) or `host` (pinned host source).
* `first_ms` is the first submitted batch; with `--rounds 1` it equals the other timing
  columns.
* `verified` is `true` for every row: the GPU readback comparison ran and matched.

## Extended schema (51-column files)

The 15 columns above plus a `direction`-to-`notes` tail: direction/destination/mode fields,
requested versus per-file route (`file_report_selected_*`), hardware-direct and native
registration flags, `ul_staging_bytes`, `dl_ring_slots`, `dl_chunk_bytes`,
`dl_staging_bytes`, `dl_queue_capacity`, `io_threads`, the growth/commit fields, the file
alignment fields, one final `query_queue_status()` snapshot, the machine/driver/filesystem/
route labels, `setup_ms`, `verify_ms` and `notes`.

* `ul_staging_bytes` is the **actually allocated** upload ring: `0` on a download stream and
  on a `Legacy` CUDA stream whose lazy ring does not exist yet. It is `16777216` (16 MiB) on
  every vk HostStaged row and `67108864` (64 MiB) on the cuda HostStaged disk rows.
* `setup_ms = -1` marks rows whose setup is not measured (the legacy upload path keeps its
  historical pre-recorded setup instead of paying a timed re-recording).
* A pinned or owned host row reports `n/a` for the per-file route instead of inventing one.
* `verified` is `skip` in an extended run started with `--no-verify`.

## Machine / driver / filesystem metadata

All files in this directory were produced on the same machine, but only the extended
(51-column) files **carry** the labels:

| field | value |
|---|---|
| CPU | AMD Ryzen 9 7950X3D 16-Core |
| GPU | NVIDIA GeForce RTX 4080 SUPER, driver `32.0.16.2147` (CUDA driver value `13050`) |
| OS | Windows 11 Pro Insider Preview, 10.0.26320 |
| filesystem | NTFS (the benchmark's temp directory is on `C:`) |
| route labels | e.g. `both/legacy/auto`, `upload/host-staged/auto`, `download/legacy/host-staged` |

The 15-column files (the smoke baselines and both 5-round upload files) have no label
columns because the options did not exist on the pre-change harness. Their attribution to
this machine is recorded here **after the fact** from the same session and the same build
tree, not from the CSV itself; nothing in those files proves it.


## Notes

* The archived numbers are what they are; nothing here re-runs or re-validates them.
* The fixes made after review did not change the upload protocol: a default run still executes
  the same 20 cases, the same requests and the same verification, and still writes the
  15-column CSV.
* Raw repeat/reverse CSVs from the noise investigation are archived unedited in
  `interleaved/` with their execution-order notes.
