# Vulkan interleaved A/B recordings

These six raw, 20-row CSVs preserve the follow-up compatibility checks described in
`../README.md` and `../../06_rollout_evidence.md`. Every run used the same release binary
configuration and arguments:

```text
--rounds 5 --warmup 1 --large-mb 16 --frag-count 16 --small-files 4 --strict-count 4
```

`pre` was compiled from `HEAD:src/tests/benchmark/benchmark_dstorage.cpp`; `post` used the
phase-06 harness. The harness source was restored and the current target rebuilt after each
swap. Runs alternate pre/post in `repeat1` and `repeat2`; the `reverse` pair deliberately
runs post first and pre second.

All 20 cases verified byte-exactly in every file. Case names, source kinds, request counts,
request sizes and total sizes match the canonical pre/post recordings.

For `disk_frag_64k_unordered`, the post/pre median ratios were 1.54, 1.12 and 1.23 in the
initial/repeat pairs. Reversing execution order produced 0.64. This microcase therefore
exhibits run-order noise, not a persistent post-only slowdown. The large single/chunked
cases remained within approximately 0.98–1.02 across those comparisons. These files are
raw evidence, not a claim that every five-round min/max interval overlaps or that future
hosts will see identical timings.
