# Phase-07 raw evidence archive

Read `../../07_performance_evidence.md` first.  It interprets these files and lists the
failed/unmet gates.  In particular, this directory is not a blanket performance pass.

All files are text.  No executable, backend DLL, crash dump or binary fixture is archived.
The final backend/full/delay/latency recordings use the 140-column phase-07 schema; the
pre-07 upload baseline uses 51 columns.  The A/A null recording predates three report-only
schema additions and has 137 columns; its original comparison report is preserved.

## Layout

- `upload/<backend>/`: ten pre-07 baseline and ten current candidate CSVs, the explicit
  `legacy.json` manifest, `paired.csv`, and `comparison.txt`.  Pair `NN` is one acquisition
  pair; even pairs ran baseline then candidate, odd pairs candidate then baseline.
- `aa_null/<backend>/`: ten pairs in which both sides use the identical current binary;
  this is the environment/noise control, not an optimization result.
- `route/<backend>/`: ten pipelined and ten serial CSVs, plus `route_report.txt`.  The
  pipelined files contain the fixed backend row, simple/tuned references and two component
  diagnostics.  Serial files contain the fixed backend row only.  DX exits 1 because its
  8.3 ratio is 1.0697; Vulkan/CUDA exit 2 because real GPU overlap is unproven.
- `full_download/`: one 13-row, fully verified download/reference matrix per backend,
  including 4 MiB growth quantum and 16 appends.
- `delay_final/`: counted per-row worker-delay recordings and expected native/budget
  failure logs.
- `latency_trace/`: diagnostic strict-latency CSVs and host-marker/host-wait trace CSVs.
- `logs/`: final normal/validated integration runs and the legacy/tutorial/planner/refcount/
  copy/sparse checks.  The superseded CUDA timeout log is intentionally not archived.

## Common configuration

Machine context: Ryzen 9 7950X3D, RTX 4080 SUPER, Windows 11 10.0.26320, NVIDIA
32.0.16.2147, CUDA 13050, NTFS temporary directory.  The raw label cells are empty for
legacy-compatible pairing; the evidence document carries this sidecar provenance.
Everything is a release XMake build.  No validation, sanitizer or verbose tracing run is
used as clean performance timing.

The final upload commands on each side are equivalent to:

```text
--direction upload --rounds 100 --warmup 5 --large-mb 16
--frag-count 16 --small-files 4 --strict-count 128 --route-label phase07-final
```

Candidates additionally use `--no-cold-first`, so both sides have the historical schedule.
Tracing and queue sampling are off.  `legacy.json` explicitly declares the fields the old
51-column archive cannot carry, including `cold_first_enabled=false` and
`trace_stages=false`.

The route protocol uses 20 timed rounds, 3 warmups, cold-first on, 16 MiB payloads,
4 MiB chunks, requested 4 slots/4 operations/2 workers, forced+reported HostStaged and
`ref-ring-v2` with 4 slots/4 MiB chunks.  Explicit maxima are 16 MiB readback, 72 MiB
caller-visible pinned memory, 16 MiB device staging, 4 operations and 2 workers.  Serial
DX resolves to one slot/one operation; this is intentional and reported.

## Reproduce the comparisons

The comparison interface deliberately takes repeated options, not an ambiguous glob.
For example, from the repository root:

```python
from pathlib import Path
import subprocess, sys

root = Path.cwd()
backend = "cuda"  # dx / vk / cuda
p = root / "dstorage_download_plan/baselines/phase07/upload" / backend
cmd = [sys.executable, "scripts/benchmark/dstorage_compare.py",
       "--legacy-manifest", str(p / "legacy.json"),
       "--legacy-assume-gate-eligible",
       "--require-case-set", "upload20", "--bootstrap", "20000"]
if backend != "vk":
    # The upload resource proof remains unestablished; this never waives a violation.
    cmd += ["--allow-unverified-budgets"]
for i in range(10):
    cmd += ["--baseline-run", str(p / f"baseline_{i:02d}.csv")]
for i in range(10):
    cmd += ["--candidate-run", str(p / f"candidate_{i:02d}.csv")]
raise SystemExit(subprocess.call(cmd, cwd=root))
```

For a route report:

```python
from pathlib import Path
import subprocess, sys
p = Path.cwd() / "dstorage_download_plan/baselines/phase07/route/cuda"
cmd = [sys.executable, "scripts/benchmark/dstorage_compare.py", "--mode", "route"]
for i in range(10):
    cmd += ["--run", str(p / f"pipeline_{i:02d}.csv")]
for i in range(10):
    cmd += ["--serial-run", str(p / f"serial_{i:02d}.csv")]
raise SystemExit(subprocess.call(cmd))
```

Run the file-independent tooling tests with:

```text
python scripts/benchmark/dstorage_compare.py --self-test
```

Expected result: 43/43 pass.  The script rejects an MDD larger than the regression
threshold instead of printing a false PASS, so DX upload exits 2 as inconclusive.
