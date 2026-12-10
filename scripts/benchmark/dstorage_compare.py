#!/usr/bin/env python3
"""Noise-controlled A/B comparison of repeated `benchmark_dstorage` recordings.

What this tool is
-----------------
The phase-07 acceptance procedure (plan sections 8.2-8.4) needs a *paired,
repeated, interleaved* A/B measurement: at least ten alternating baseline and
candidate runs, paired by run index, a per-case median of the paired per-run
ratios, a geometric mean over a **fixed** case set, and a confidence interval /
minimum detectable difference that is computed by resampling **run indices**, not
cases.  This script implements exactly that, plus the same-route acceptance
report of 8.3/8.4 (``--mode route``).

What this tool is *not*
-----------------------
The older two-file form - one CSV per side, bootstrap over *cases* - is **not**
a gate and is not implemented any more: a case bootstrap measures the spread
between 4 KiB and 256 MiB workloads, not run-to-run noise, so it cannot decide
whether a change is real.  Passing two positional CSV paths (or one
``--baseline-run`` plus one ``--candidate-run``) therefore selects an
**explicitly descriptive, single-run mode**: it prints the per-case ratios and
the geomean, states that no CI/MDD/gate exists for one run per side, and always
exits 0 (data errors excepted).

Usage
-----
    # 10+ interleaved rounds per side, gated
    python scripts/benchmark/dstorage_compare.py \\
        --baseline-run b01.csv --baseline-run b02.csv ... --baseline-run b10.csv \\
        --candidate-run c01.csv --candidate-run c02.csv ... --candidate-run c10.csv \\
        --metric median_ms --require-case-set upload20 --csv paired.csv

    # one run per side: descriptive only, never a gate
    python scripts/benchmark/dstorage_compare.py baseline.csv candidate.csv

    # same-route acceptance (plan 8.3 / 8.4); a PASS needs >= 10 paired runs,
    # the frozen reference, the selected host-staged route and a real serial baseline
    python scripts/benchmark/dstorage_compare.py --mode route \\
        --run staged01.csv --run staged02.csv ... --run staged10.csv \\
        --serial-run serial01.csv --serial-run serial02.csv ... --serial-run serial10.csv

    # an archived pre-07 baseline against new (extended-layout) candidates (opt-in)
    python scripts/benchmark/dstorage_compare.py \\
        --baseline-run pre07_a.csv --baseline-run pre07_b.csv ... \\
        --candidate-run new_a.csv --candidate-run new_b.csv ... \\
        --legacy-baseline --legacy-case-set upload20 \\
        --legacy-rounds 5 --legacy-warmup 1 --legacy-build release \\
        --legacy-large-mb 256 --legacy-frag-count 1024 \\
        --legacy-column req_small_files=256 --legacy-column req_strict_count=128 \\
    --legacy-column cold_first_enabled=false --legacy-column trace_stages=false \\
    --legacy-column schedule_requested=default \\
        ... --legacy-assume-gate-eligible

    # synthetic checks of the statistics and the route bound (no files needed)
    python scripts/benchmark/dstorage_compare.py --self-test

Statistics
----------
* ratio of a case in a run = candidate / baseline, in the metric's own unit;
* per-case estimate = **median over runs** of the paired per-run ratios;
* geomean = geometric mean of the per-case estimates over the fixed case set;
* 95 % CI and MDD = percentile bootstrap that resamples **run indices with
  replacement** and recomputes the whole pipeline (per-case median over the
  resampled runs, then the geomean), so the interval shrinks as more runs are
  added and it measures run-to-run noise;
* the minimum detectable difference is the half width of that interval.

Gates
-----
A case (and the geomean) whose median paired ratio is worse by more than
``--regression-pct`` (default 5 %) is a **regression** and makes the run fail; a
worse-but-smaller change between ``--investigate-pct`` (default 3 %) and the
regression threshold is reported as **investigate**.  Reference rows are
excluded from every statistic by default (``--include-reference`` opts in), and a
row is only used when the benchmark marked it ``gate_eligible = true``.

A gate additionally requires the **explicit fixed case set**
(``--require-case-set upload20|download|upload20+download`` or
``--require-cases A,B,...``): a geomean over whatever cases two recordings happen
to share is not the plan's gate.  Without one the tool exits 2 and asks for the
set (use ``--descriptive`` for an unrestricted report).

The comparison is only a gate when it can *decide* the question.  If the minimum
detectable difference (``MDD``, the half width of the bootstrap interval) is larger
than ``--regression-pct``, a regression of that size is indistinguishable from
run-to-run noise: the report prints ``NOT ESTABLISHED`` and exits 2 instead of
claiming a pass.

Two recordings are only comparable when their configuration is identical: every
column of ``MUST_MATCH`` (which includes ``backend`` and ``trace_stages``), the
``machine``/``driver``/``filesystem`` labels whenever one side states them, and the
per-route declared resource maxima.  ``--allow-config-diff`` starts out **empty** -
there is no column a gate silently ignores - and the report always names the columns
it was told to skip.  ``reference_slots``/``reference_chunk_bytes`` are *per-row*
(backend rows carry 0, reference rows carry the frozen geometry), so they are not
run-level configuration; route mode checks the frozen reference explicitly.

A row whose ``budget_ok`` cell is not ``true`` is excluded from every gate as well,
independently of ``gate_eligible``: that cell is the benchmark's own resource-budget
verdict (a declared maximum was exceeded, or could not be verified at all).  The
report prints the declared effective maxima (``declared budgets``), and the per-row
``budget_source``/``budget_status`` cells say which route declared what and what
enforced it.

Route mode (``--mode route``)
-----------------------------
``--mode route`` decides two independent questions:

* **8.3** - the pipelined staged row against the **frozen** reference
  (``ref_pinned_ring_whole`` / ``ref-ring-v2``).  It is a throughput ratio, so it
  does not need a GPU timestamp.  It *does* need gate-eligible, verified rows, the
  frozen reference id (``--reference-id``, default ``ref-ring-v2``), a recorded,
  nonzero and run-independent reference slot count / chunk size, and a staged row
  whose **selected** file route (``file_report_selected_download_mode``) is the
  requested one (``--route-file-io``, default ``host-staged``).  A request alone is
  not a measurement of a route.
* **8.4** - real overlap.  It needs the paired ``--schedule serial`` baseline
  (``schedule_requested = serial`` **and** ``schedule_effective = serial``), the two
  component diagnostics, and a **valid GPU timestamp** on the staged and serial
  rows.  Without that timestamp 8.4 stays NOT ESTABLISHED even when the
  host-observed numbers look good: host markers cannot prove that two stages
  overlapped on the device.

A PASS therefore needs: 8.3, 8.4a and 8.4b all passing, the GPU-timestamp
prerequisite met, at least ``ROUTE_MIN_RUNS`` (10) paired staged/serial runs, and
a configuration that is identical across every run (``ROUTE_RUN_COLUMNS``).  Anything
else exits 2 with the missing piece named - and an 8.3 pass can be reported on its
own while the overall verdict stays NOT ESTABLISHED.

Route mode: the component bound is the *slower* component
---------------------------------------------------------
``--mode route`` needs two component diagnostics next to the end-to-end rows:
``ref_d2h_only_whole`` (the readback ring without a file write) and
``ref_async_write_whole`` (the write ring without GPU work).  A *serial* pipeline
runs those two stages one after the other, so the shortest possible time for the
bytes is the **slower** of the two - ``max(t_d2h, t_write)``, i.e. the minimum of
the two component throughputs.  The 8.4b ratio is therefore::

    ratio = staged / max(t_d2h, t_write)        # needs ratio <= 1 / floor

Taking ``min()`` of the two component *times* (the pre-correction behaviour) compares
the pipeline against the *faster* stage and can turn a real regression into a pass;
``--self-test`` pins the difference with a synthetic case where the two formulas
disagree (staged 25 ms, d2h 10 ms, write 30 ms: the correct ratio is 0.83, the
``min()`` ratio would be 2.50).

Archived pre-07 baselines (opt-in, explicitly declared)
------------------------------------------------------
A pre-07 recording has no phase-07 columns at all - the 15-column layout has no
run-level configuration and the 51-column one has no gate bookkeeping - so a gated
comparison against one is **not** assumed to be configured like the candidate.  It
is only possible when the operator states the archived recording's configuration
explicitly, with either scalar options or a sidecar manifest::

    --legacy-baseline                 # the --baseline-run files are pre-07 archives
    --legacy-case-set upload20        # the fixed case set the archive contains
    --legacy-rounds 5 --legacy-warmup 1 --legacy-large-mb 256
    --legacy-frag-count 1024 --legacy-build release
    --legacy-staging-mb 64 --legacy-small-files 256 --legacy-strict-count 128
    --legacy-column req_chunk_kb=0    # any other MUST_MATCH column, NAME=VALUE
    --legacy-manifest legacy.json     # or all of it in one JSON object
    --legacy-assume-gate-eligible     # the operator states the archive is usable

A manifest is a JSON object with the short names above (``rounds``, ``warmup``,
``build``, ``large_mb``, ``frag_count``, ``small_files``, ``strict_count``,
``staging_mb``, ``chunk_kb``, ``download_staging_mb``,
``download_queue_capacity``, ``ring_slots``, ``io_threads``,
``growth_quantum_mb``, ``append_count``, ``batch_mode``, ``flush``,
``delay_io_us``, ``cache_mode``, ``schedule``, ``case_filter``,
``reference_slots``, ``reference_chunk_bytes``, ``case_set``) and/or a ``columns``
object keyed by the CSV column names.  Unknown keys are an error (a typo may not
silently drop a declaration), and a scalar option that contradicts the manifest is
an error too.

The phase-07 columns a pre-07 archive cannot carry have to be **declared** for a
gated comparison.  In particular ``cold_first_enabled`` (a pre-07 archive never ran
the cold-first submission, so a like-for-like historical A/B states it - and the
candidate is recorded with ``--no-cold-first`` when the archive really is
schedule-compatible) and ``trace_stages`` (an instrumented run is never a
performance configuration).  ``backend`` and any other column the archive itself
carries *and* the candidate agrees with is derived from the recording instead of
being declared.

Validation rules of the legacy path (each one fails with exit code 2):

* every baseline file must really be a pre-07 recording (no ``gate_eligible``
  column) and every one of its rows must be ``verified = true``;
* its case names must be exactly the declared ``--legacy-case-set`` (and so must
  the candidate's);
* a declared value must agree with the archive **and** with the candidate wherever
  that column exists - a declaration never overrides a recording;
* every ``MUST_MATCH`` column must be resolved (from the archive, the declaration
  or the candidate) or be listed in ``--allow-config-diff``.  An absent field is
  never treated as matching: the report lists exactly what is missing;
* ``--legacy-assume-gate-eligible`` is mandatory, because a pre-07 CSV has no
  per-row eligibility column and this tool cannot invent one.

The report prints the provenance of every run-level field
(``csv``/``declared``/``csv=declared``) and states that the legacy rows'
eligibility is operator-asserted, not column-verified.

Self-test
---------
``--self-test`` runs file-independent synthetic checks: the route component bound
(including the ``min()``/``max()`` discrimination above), the paired-vs-unpaired
ratio behaviour, the run-index bootstrap (zero width for identical ratios, finite
ordering), the nearest-rank percentile basis (``ceil(q*N)-1``, the same formula as
the C++ harness), the ``MDD > regression threshold`` refusal, the explicit
case-set requirement, the backend/label comparisons, the clean refusal of a
malformed CSV row, and end-to-end route verdicts built from temporary CSVs (a
complete 10+10 set passes; a missing serial baseline, too few runs, a weakened
reference, a wrong selected route, a serial-labelled staged side, a serial side
without a reported serial schedule and a host-marker-only timing set all exit 2;
a real 8.4b shortfall exits 1).  It exits 0 only when every check holds.

Exit codes: 0 = gate passed (or descriptive report written), 1 = gate failed or
the inputs are inconsistent, 2 = the comparison cannot be a gate at all
(too few runs, missing columns, rows not gate-eligible, prerequisite not met).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import random
import statistics
import sys
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Metrics whose ratio must be *below* 1.0 to be an improvement.
LOWER_IS_BETTER = ("median_ms", "mean_ms", "min_ms", "max_ms", "first_ms",
                   "cold_first_ms", "p50_ms", "p95_ms", "p99_ms", "encode_ms",
                   "setup_ms", "verify_ms")
# Metrics whose ratio must be *above* 1.0 to be an improvement.
HIGHER_IS_BETTER = ("median_gbps", "req_per_s")

# The fixed upload case set of the plan (ten disk cases, then the same ten from
# pinned host memory).
UPLOAD20 = (
    "disk_large_single_ordered", "disk_large_chunked_ordered",
    "disk_large_chunked_unordered", "disk_frag_4k_ordered",
    "disk_frag_4k_unordered", "disk_frag_64k_ordered",
    "disk_frag_64k_unordered", "disk_multifile_64k_ordered",
    "disk_multifile_64k_unordered", "disk_frag_64k_strict_ordered",
    "host_large_single_ordered", "host_large_chunked_ordered",
    "host_large_chunked_unordered", "host_frag_4k_ordered",
    "host_frag_4k_unordered", "host_frag_64k_ordered",
    "host_frag_64k_unordered", "host_multibuf_64k_ordered",
    "host_multibuf_64k_unordered", "host_frag_64k_strict_ordered",
)
# The nine backend download workloads (references are not part of the set).
DOWNLOAD9 = (
    "dl_file_fixed_whole", "dl_file_chunked_ordered", "dl_file_fixed_strict",
    "dl_file_grow_whole", "dl_file_grow_gap", "dl_file_append",
    "dl_host_owned", "dl_host_raw", "dl_host_pinned",
)
CASE_SETS = {
    "upload20": UPLOAD20,
    "download": DOWNLOAD9,
    "upload20+download": UPLOAD20 + DOWNLOAD9,
}

# Run-level configuration that has to be identical on both sides.  A column that
# is missing from some input is reported as "unchecked"; a column that is
# required by `GATE_REQUIRED` prevents a gated comparison when it is missing.
MUST_MATCH = (
    "backend", "rounds_timed", "warmup_rounds", "build", "cache_mode_requested",
    "schedule_requested", "req_large_mb", "req_staging_mb", "req_frag_count",
    "req_small_files", "req_strict_count", "req_download_staging_mb",
    "req_download_queue_capacity", "req_chunk_kb", "req_ring_slots",
    "req_io_threads", "req_growth_quantum_mb", "req_append_count", "batch_mode",
    "flush", "delay_io_us", "verify_enabled", "trace_stages", "req_case_filter",
    "cold_first_enabled",
)
# Columns whose value is *per row*, not run-level: a backend row carries `n/a`/`0`/`0`
# and a reference row carries the frozen reference's own geometry, so a
# constant-within-run check would reject every real recording.  They are still
# accepted as a legacy declaration (the archive's reference settings) but are never a
# run-level match; route mode (`--mode route`) checks them explicitly.
PER_ROW_COLUMNS = ("reference_slots", "reference_chunk_bytes")
# Free-form labels of a recording.  They are compared whenever at least one side states
# a value: measuring the same A/B on a different machine, driver or filesystem is not
# the phase-07 comparison.
LABEL_COLUMNS = ("machine", "driver", "filesystem")
# Columns a gated comparison cannot work without.
GATE_REQUIRED = ("rounds_timed", "warmup_rounds", "build", "verify_enabled",
                 "req_large_mb", "req_frag_count", "gate_eligible")
MIN_RUNS = 10
# Route mode (8.3/8.4) needs the same repeated, paired evidence: a PASS from one or two
# runs would be a single measurement of a noisy pipeline.
ROUTE_MIN_RUNS = 10
# The frozen competitor of 8.3 (`ref-ring-v2` in `benchmark_dstorage`).
ROUTE_FROZEN_REFERENCE = "ref-ring-v2"
# Configuration a route comparison must share between the staged and the serial side.
# `schedule_requested` is deliberately *not* here: the two sides have to differ there,
# and route mode checks it explicitly (`schedule_problems`).  The frozen reference
# identity (`reference`, `reference_slots`, `reference_chunk_bytes`) is per *row*, so
# it is checked separately too (`reference_problems`) and a rewritten reference cannot
# slip through as "another row".
ROUTE_RUN_COLUMNS = (
    "backend", "rounds_timed", "warmup_rounds", "build", "cache_mode_requested",
    "cold_first_enabled", "trace_stages", "verify_enabled", "flush",
    "req_large_mb", "req_download_staging_mb", "req_download_queue_capacity",
    "req_chunk_kb", "req_ring_slots", "req_io_threads",
)
# Membership map of the run-level columns (a legacy declaration may name one directly).
MUST_MATCH_SET = {column: column for column in MUST_MATCH + PER_ROW_COLUMNS}

# Short option names of an archived pre-07 recording's run-level configuration,
# mapped to the CSV column each one declares.  A pre-07 CSV has no phase-07 column
# block, so these are the values the operator has to state explicitly before a
# gated comparison may use such a file (`--legacy-baseline`).
LEGACY_FIELDS = {
    "rounds": "rounds_timed",
    "warmup": "warmup_rounds",
    "build": "build",
    "large_mb": "req_large_mb",
    "frag_count": "req_frag_count",
    "small_files": "req_small_files",
    "strict_count": "req_strict_count",
    "staging_mb": "req_staging_mb",
    "chunk_kb": "req_chunk_kb",
    "download_staging_mb": "req_download_staging_mb",
    "download_queue_capacity": "req_download_queue_capacity",
    "ring_slots": "req_ring_slots",
    "io_threads": "req_io_threads",
    "growth_quantum_mb": "req_growth_quantum_mb",
    "append_count": "req_append_count",
    "batch_mode": "batch_mode",
    "flush": "flush",
    "delay_io_us": "delay_io_us",
    "cache_mode": "cache_mode_requested",
    "schedule": "schedule_requested",
    "case_filter": "req_case_filter",
    "reference_slots": "reference_slots",
    "reference_chunk_bytes": "reference_chunk_bytes",
}
# Scalar CLI options of the legacy declaration: option name -> short name.
LEGACY_CLI_OPTIONS = {
    "legacy_rounds": "rounds",
    "legacy_warmup": "warmup",
    "legacy_build": "build",
    "legacy_large_mb": "large_mb",
    "legacy_frag_count": "frag_count",
    "legacy_small_files": "small_files",
    "legacy_strict_count": "strict_count",
    "legacy_staging_mb": "staging_mb",
}


def _die(message: str, code: int = 1) -> "NoReturn":
    """Print `message` to stderr and exit: 1 = inconsistent input / failed gate,
    2 = the comparison cannot be a gate at all."""
    print(message, file=sys.stderr)
    raise SystemExit(code)


def _parse_float(text: Optional[str]) -> Optional[float]:
    """Parse a CSV cell as a float; `None` for empty/invalid values."""
    if text is None:
        return None
    text = text.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _geomean(values: Sequence[float]) -> float:
    if not values:
        return float("nan")
    if any(value <= 0.0 for value in values):
        return float("nan")
    return math.exp(sum(math.log(value) for value in values) / float(len(values)))


def _percentile(ascending: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an ascending sequence (`ceil(q * N) - 1`).

    The same definition as `nearest_rank_percentile()` of the C++ harness: the
    1-based nearest rank is `ceil(q * N)` and the zero-based index is one less (clamped
    into range).  `int(q * N)` would be one rank above it.
    """
    if not ascending:
        return float("nan")
    rank = int(math.ceil(q * float(len(ascending))))
    index = 0 if rank <= 0 else rank - 1
    if index >= len(ascending):
        index = len(ascending) - 1
    return ascending[index]


def _metric_direction(metric: str) -> Tuple[bool, bool]:
    lower = metric in LOWER_IS_BETTER
    higher = metric in HIGHER_IS_BETTER
    return lower, higher


def _improvement_pct(ratio: float, lower_is_better: bool) -> float:
    """Positive = better, in percent, whatever the metric direction is."""
    if math.isnan(ratio):
        return float("nan")
    if lower_is_better:
        return (1.0 - ratio) * 100.0
    return (ratio - 1.0) * 100.0


class Run:
    """One `benchmark_dstorage --csv` recording."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise SystemExit("{}: no CSV header found".format(path))
            self.fieldnames = list(reader.fieldnames)
            self.rows: List[Dict[str, str]] = []
            for row in reader:
                # `csv.DictReader` collects surplus fields under the `None` key.  A row
                # with more fields than the header (an unquoted comma in a free-form
                # cell, a truncated file) must be a clean error, never an
                # `AttributeError` from `value.strip()` on a list further down.
                surplus = row.pop(None, None)
                if surplus:
                    raise SystemExit(
                        "{}: line {} has {} field(s) more than the header ({} columns); "
                        "the CSV is malformed or a free-form cell is not quoted".format(
                            path, reader.line_num, len(surplus), len(self.fieldnames)))
                if any(not isinstance(value, str) for value in row.values() if value):
                    raise SystemExit(
                        "{}: line {} has a cell that is not a single field; the CSV is "
                        "malformed".format(path, reader.line_num))
                if any((value or "").strip() for value in row.values()):
                    self.rows.append(row)
        if not self.rows:
            raise SystemExit("{}: no data rows found".format(path))
        self.has_direction = "direction" in self.fieldnames
        self.by_key: Dict[Tuple[str, str], Dict[str, str]] = {}
        for row in self.rows:
            key = self.key(row)
            if key in self.by_key:
                raise SystemExit(
                    "{}: duplicate row for case \"{}\"{}".format(
                        path, key[1],
                        " (direction {})".format(key[0]) if key[0] else ""))
            self.by_key[key] = row

    def key(self, row: Dict[str, str]) -> Tuple[str, str]:
        direction = (row.get("direction") or "").strip() if self.has_direction else ""
        return direction, (row.get("case") or "").strip()

    @staticmethod
    def is_reference(row: Dict[str, str]) -> bool:
        if (row.get("direction") or "").strip() == "download-reference":
            return True
        return (row.get("stream_type") or "").strip() == "reference"

    def label(self) -> str:
        return self.path


def _load_runs(paths: Sequence[str], what: str) -> List[Run]:
    if not paths:
        raise SystemExit("no {} CSV given".format(what))
    return [Run(path) for path in paths]


def _check_schema(runs: Sequence[Run], metric: str) -> None:
    if len({run.has_direction for run in runs}) != 1:
        raise SystemExit(
            "mixed CSV schemas: some inputs carry a `direction` column (extended "
            "recording) and some do not (legacy 15-column). Re-record the legacy "
            "side with `--direction both` or use matching files.")
    for run in runs:
        if metric not in run.fieldnames:
            raise SystemExit("{}: no `{}` column".format(run.path, metric))
        if "case" not in run.fieldnames:
            raise SystemExit("{}: no `case` column".format(run.path))


def _case_set(runs: Sequence[Run], include_reference: bool) -> List[Tuple[str, str]]:
    """The case keys shared by *every* input (references excluded by default)."""
    sets = []
    for run in runs:
        keys = {key for key, row in run.by_key.items()
                if include_reference or not Run.is_reference(row)}
        sets.append(keys)
    shared = set.intersection(*sets) if sets else set()
    if not shared:
        raise SystemExit("the input CSVs have no case in common")
    for run, keys in zip(runs, sets):
        missing = sorted(shared.symmetric_difference(keys))
        if missing:
            raise SystemExit(
                "{}: the case set differs from the other inputs ({} case(s): {})".format(
                    run.path, len(missing), ", ".join(
                        "{}/{}".format(direction, name) if direction else name
                        for direction, name in missing[:6])))
    return sorted(shared)


def _reference_keys(runs: Sequence[Run]) -> List[Tuple[str, str]]:
    keys = set()
    for run in runs:
        keys |= {key for key, row in run.by_key.items() if Run.is_reference(row)}
    return sorted(keys)


def _allowed_columns(allow_diff) -> set:
    """The set of run-level columns a caller explicitly allows to differ."""
    text = allow_diff if isinstance(allow_diff, str) else ",".join(allow_diff or ())
    return {name.strip() for name in text.split(",") if name.strip()}


def _check_config(runs: Sequence[Run], allow_diff: Sequence[str]
                  ) -> Tuple[Dict[str, str], List[str]]:
    """Compare the run-level configuration; return (values, unchecked columns)."""
    allowed = _allowed_columns(allow_diff)
    checked: Dict[str, str] = {}
    unchecked: List[str] = []
    for column in MUST_MATCH:
        if column in allowed:
            continue
        if not all(column in run.fieldnames for run in runs):
            unchecked.append(column)
            continue
        per_run_values = []
        for run in runs:
            values = {(row.get(column) or "").strip() for row in run.rows}
            if len(values) != 1:
                _die("{}: column `{}` is not constant inside one recording ({} "
                     "distinct value(s)); refusing to treat it as run-level "
                     "configuration".format(run.path, column, len(values)), 2)
            per_run_values.append(values.pop())
        distinct = sorted(set(per_run_values))
        if len(distinct) != 1:
            _die("configuration mismatch in `{}`: {}. Two recordings with different "
                 "settings are not comparable (use --allow-config-diff {} to compare "
                 "them anyway).".format(
                     column,
                     ", ".join("{}={}".format(run.path, value)
                               for run, value in zip(runs, per_run_values)),
                     column), 2)
        checked[column] = distinct[0]
    return checked, unchecked


def _check_labels(runs: Sequence["Run"], allow_diff: Sequence[str]
                  ) -> Tuple[Dict[str, str], List[str]]:
    """Compare the free-form `machine` / `driver` / `filesystem` labels.

    They are *caller supplied* labels (`--machine/--driver/--filesystem`), so a
    recording that never had one cannot be compared on it.  The comparison is therefore
    made as soon as **one** side states a nonempty value: an A/B between two different
    machines, drivers or filesystems is not the phase-07 comparison, and an unlabelled
    side is reported as a gap in the evidence instead of being silently assumed equal.

    Returns ``(checked, notes)``; a real mismatch is a hard error (unless the column is
    listed in ``--allow-config-diff``).
    """
    allowed = _allowed_columns(allow_diff)
    checked: Dict[str, str] = {}
    notes: List[str] = []
    for column in LABEL_COLUMNS:
        if column in allowed:
            continue
        if not all(column in run.fieldnames for run in runs):
            notes.append("{} (not recorded by every input)".format(column))
            continue
        per_run_values = []
        for run in runs:
            values = {(row.get(column) or "").strip() for row in run.rows}
            if len(values) != 1:
                _die("{}: column `{}` is not constant inside one recording ({} distinct "
                     "value(s)); refusing to treat it as a run-level label".format(
                         run.path, column, len(values)), 2)
            per_run_values.append(values.pop())
        if not any(per_run_values):
            notes.append("{} (not labelled; record it with --{} to make the "
                         "comparison specific)".format(column, column))
            continue
        distinct = sorted(set(per_run_values))
        if len(distinct) != 1:
            _die("{} mismatch: {}. Two recordings made on different hardware or file "
                 "systems are not comparable (use --allow-config-diff {} to compare them "
                 "anyway).".format(
                     column,
                     ", ".join("{}={!r}".format(run.path, value)
                               for run, value in zip(runs, per_run_values)),
                     column), 2)
        checked[column] = distinct[0]
    return checked, notes


def _ratios(baselines: Sequence[Run], candidates: Sequence[Run],
            keys: Sequence[Tuple[str, str]], metric: str,
            gate_only: bool,
            legacy_baseline: bool = False,
            allow_unverified_budgets: bool = False
            ) -> Tuple[Dict[Tuple[str, str], List[float]],
                       List[str], List[str], List[str]]:
    """Per-case per-run ratios, plus unpaired cases, non-eligible rows and
    diagnostic rows (which are never gated).

    `legacy_baseline` skips the per-row eligibility/diagnostic check of the *baseline*
    side only: a pre-07 archive has no `gate_eligible`/`diagnostic` columns, so its
    eligibility is the operator's explicit assertion plus the archive's own
    `verified = true` rows (both checked before any statistic is computed)."""
    ratios: Dict[Tuple[str, str], List[float]] = {}
    unpaired: List[str] = []
    ineligible: List[str] = []
    diagnostics: List[str] = []
    for key in keys:
        per_run: List[float] = []
        reason = ""
        for index, (base, cand) in enumerate(zip(baselines, candidates)):
            base_row = base.by_key[key]
            cand_row = cand.by_key[key]
            if gate_only:
                for row, side in ((base_row, "baseline"), (cand_row, "candidate")):
                    if legacy_baseline and side == "baseline":
                        continue
                    if (row.get("diagnostic") or "").strip().lower() == "true":
                        reason = ("diagnostic row of {} run {} (reported, never "
                                  "gated)".format(side, index + 1))
                        break
                    # A row whose declared resource budget was exceeded - or could not be
                    # verified at all - is never part of a gate, whatever its
                    # `gate_eligible` cell says (the column is defence in depth: the
                    # benchmark already folds `budget_ok` into `gate_eligible`).
                    budget_cell = (row.get("budget_ok") or "").strip().lower()
                    budget_status = (row.get("budget_status") or "").strip().lower()
                    budget_waived = False
                    if budget_cell and budget_cell != "true":
                        budget_waived = (
                            allow_unverified_budgets and "unverified" in budget_status and
                            "violat" not in budget_status and "exceed" not in budget_status)
                        if not budget_waived:
                            reason = ("row reports budget_ok = \"{}\" in {} run {} (a declared "
                                      "resource budget was exceeded or could not be "
                                      "verified)".format(budget_cell, side, index + 1))
                            break
                    if (row.get("gate_eligible") or "").strip().lower() != "true":
                        # The explicit unverified-budget mode only waives that one
                        # prerequisite, never verification/guards/errors/counters.
                        independently_correct = (
                            budget_waived and
                            (row.get("verified") or "").strip().lower() == "true" and
                            (row.get("guard_ok") or "").strip().lower() in ("ok", "true") and
                            (row.get("counter_anomaly") or "").strip().lower() != "true" and
                            (row.get("delay_gate") or "").strip().lower() != "fail")
                        if not independently_correct:
                            reason = ("row is not gate_eligible in {} run {} "
                                      "(verified=/guard=/counter anomaly; see the CSV)"
                                      .format(side, index + 1))
                            break
                if reason:
                    break
            base_value = _parse_float(base_row.get(metric))
            cand_value = _parse_float(cand_row.get(metric))
            if base_value is None or cand_value is None:
                reason = "no numeric {}".format(metric)
                break
            if base_value <= 0.0 or cand_value <= 0.0:
                # An unsupported percentile is -1 and a zero rate is not a ratio.
                reason = "{} is not a positive number (unsupported percentile?)".format(metric)
                break
            per_run.append(cand_value / base_value)
        if reason:
            if gate_only and "diagnostic" in reason:
                diagnostics.append("{}: {}".format(key[1], reason))
            elif gate_only and "gate_eligible" in reason:
                ineligible.append("{}: {}".format(key[1], reason))
            else:
                unpaired.append("{}: {}".format(key[1], reason))
            continue
        ratios[key] = per_run
    return ratios, unpaired, ineligible, diagnostics


def _bootstrap_over_runs(ratios: Dict[Tuple[str, str], List[float]],
                         resamples: int, seed: int,
                         confidence: float = 0.95) -> Tuple[float, float]:
    """Percentile bootstrap of the geomean that resamples **run indices**.

    One replicate draws `R` run indices with replacement (the same draws for every
    case, which keeps the A/B pairing of a run intact), reduces each case with the
    median over the drawn runs, and takes the geomean over the fixed case set.
    """
    keys = list(ratios)
    if not keys:
        return float("nan"), float("nan")
    runs = len(ratios[keys[0]])
    if runs == 0:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    replicates: List[float] = []
    for _ in range(max(1, resamples)):
        draws = [rng.randrange(runs) for _ in range(runs)]
        per_case = [statistics.median([ratios[key][index] for index in draws])
                    for key in keys]
        replicates.append(_geomean(per_case))
    replicates = [value for value in replicates if not math.isnan(value)]
    if not replicates:
        return float("nan"), float("nan")
    replicates.sort()
    alpha = (1.0 - confidence) / 2.0
    return _percentile(replicates, alpha), _percentile(replicates, 1.0 - alpha)


def _normalize_name(text: Optional[str]) -> str:
    """Compare enum spellings that differ only in case/separators (`HostStaged`
    vs `host-staged`)."""
    return (text or "").strip().lower().replace("-", "").replace("_", "")


def _label(key: Tuple[str, str]) -> str:
    return "{} [{}]".format(key[1], key[0]) if key[0] else key[1]


def _print_pairs(rows: Sequence[Tuple[Tuple[str, str], float, List[float]]],
                 lower_is_better: bool) -> None:
    print("{:<46}{:>10}{:>12}{:>10}".format("case", "ratio", "change%", "runs"))
    for key, ratio, per_run in rows:
        print("{:<46}{:>10.4f}{:>11.2f}%{:>10}".format(
            _label(key)[:46], ratio, _improvement_pct(ratio, lower_is_better),
            len(per_run)))


def _classify(rows: Sequence[Tuple[Tuple[str, str], float, List[float]]],
              lower_is_better: bool, investigate_pct: float,
              regression_pct: float) -> Tuple[List[Tuple[str, float]],
                                              List[Tuple[str, float]]]:
    regressions: List[Tuple[str, float]] = []
    investigate: List[Tuple[str, float]] = []
    for key, ratio, _ in rows:
        change = _improvement_pct(ratio, lower_is_better)
        if change <= -abs(regression_pct):
            regressions.append((_label(key), change))
        elif change <= -abs(investigate_pct):
            investigate.append((_label(key), change))
    return regressions, investigate


def _write_csv(path: str, rows: Sequence[Tuple[Tuple[str, str], float, List[float]]],
               metric: str, lower_is_better: bool) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "direction", "metric", "median_ratio", "change_pct",
                         "runs"] + ["ratio_run{}".format(i + 1) for i in range(
                             len(rows[0][2]) if rows else 0)])
        for (direction, name), ratio, per_run in rows:
            writer.writerow([name, direction, metric, "{:.9g}".format(ratio),
                             "{:.6f}".format(_improvement_pct(ratio, lower_is_better)),
                             len(per_run)] + ["{:.9g}".format(value) for value in per_run])
    print("wrote paired table to {}".format(path))


def _legacy_cell(value: object, path: str, key: str) -> str:
    """One declared value as the exact CSV cell text it has to match."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return "{:g}".format(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise SystemExit(
        "{}: the declaration of \"{}\" must be a nonempty scalar, got {!r}".format(
            path, key, value))


def _load_legacy_manifest(path: str) -> Tuple[Dict[str, str], str]:
    """Read a sidecar JSON manifest of an archived pre-07 recording.

    Accepted keys are the short names of `LEGACY_FIELDS`, a `columns` object keyed by
    the CSV column names, and `case_set`.  Any other key is an error: a typo must
    never silently drop a declaration.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as error:
        raise SystemExit("{}: cannot read the legacy manifest ({})".format(path, error))
    except json.JSONDecodeError as error:
        raise SystemExit("{}: the legacy manifest is not valid JSON ({})".format(path, error))
    if not isinstance(data, dict):
        raise SystemExit("{}: the legacy manifest must be a JSON object".format(path))
    declared: Dict[str, str] = {}
    case_set = ""
    for key, value in data.items():
        if key == "columns":
            if not isinstance(value, dict):
                raise SystemExit("{}: `columns` must be a JSON object".format(path))
            for column, cell in value.items():
                if column not in MUST_MATCH and column not in PER_ROW_COLUMNS:
                    raise SystemExit(
                        "{}: `columns` names \"{}\", which is not a column this tool "
                        "can check (known: {})".format(
                            path, column, ", ".join(MUST_MATCH + PER_ROW_COLUMNS)))
                text = _legacy_cell(cell, path, column)
                if declared.get(column, text) != text:
                    raise SystemExit(
                        "{}: `{}` is declared twice with different values".format(
                            path, column))
                declared[column] = text
            continue
        if key == "case_set":
            if not isinstance(value, str) or value not in CASE_SETS:
                raise SystemExit(
                    "{}: `case_set` must be one of {}".format(
                        path, ", ".join(sorted(CASE_SETS))))
            case_set = value
            continue
        if key not in LEGACY_FIELDS:
            raise SystemExit(
                "{}: unknown manifest key \"{}\" (expected one of {}, `columns` or "
                "`case_set`)".format(path, key, ", ".join(sorted(LEGACY_FIELDS))))
        column = LEGACY_FIELDS[key]
        text = _legacy_cell(value, path, key)
        if declared.get(column, text) != text:
            raise SystemExit(
                "{}: `{}` is declared twice with different values".format(path, column))
        declared[column] = text
    return declared, case_set


def _legacy_declaration(args: argparse.Namespace) -> Tuple[Dict[str, str], str]:
    """Merge the scalar legacy options, `--legacy-column` and the manifest.

    Nothing here is allowed to silently override anything else: two different values
    for one column are a hard error, so a declaration always has exactly one source.
    """
    declared: Dict[str, str] = {}
    case_set = ""
    if args.legacy_manifest:
        declared, case_set = _load_legacy_manifest(args.legacy_manifest)

    def declare(column: str, text: str, origin: str) -> None:
        if column in declared and declared[column] != text:
            raise SystemExit(
                "legacy declaration conflict for `{}`: \"{}\" (from {}) vs \"{}\" (from "
                "{})".format(column, declared[column], args.legacy_manifest or "manifest",
                             text, origin))
        declared[column] = text

    for option, short in sorted(LEGACY_CLI_OPTIONS.items()):
        value = getattr(args, option, None)
        if value is not None:
            declare(LEGACY_FIELDS[short], str(value),
                    "--{}".format(option.replace("_", "-")))
    for entry in args.legacy_column or []:
        name, separator, text = entry.partition("=")
        name, text = name.strip(), text.strip()
        if not separator or not name or not text:
            raise SystemExit(
                "--legacy-column needs NAME=VALUE, got \"{}\"".format(entry))
        column = MUST_MATCH_SET.get(name) or LEGACY_FIELDS.get(name)
        if column is None:
            raise SystemExit(
                "--legacy-column \"{}\": \"{}\" is neither one of the run-level "
                "columns ({}) nor one of the short names ({}).".format(
                    entry, name, ", ".join(MUST_MATCH + PER_ROW_COLUMNS),
                    ", ".join(sorted(LEGACY_FIELDS))))
        declare(column, text, "--legacy-column")
    if args.legacy_case_set:
        if case_set and case_set != args.legacy_case_set:
            raise SystemExit(
                "legacy case-set conflict: the manifest says \"{}\", --legacy-case-set "
                "says \"{}\"".format(case_set, args.legacy_case_set))
        case_set = args.legacy_case_set
    return declared, case_set


def _align_legacy_keys(baselines: Sequence[Run], candidates: Sequence[Run]) -> None:
    """Key the archived rows exactly the way the candidate rows are keyed.

    A pre-07 CSV has no `direction` column, so `Run` keys its rows by case name only
    (empty direction).  Every case name appears exactly once on the candidate side, so
    the candidate's direction is the only sound key for the archived row of that case;
    a name that is ambiguous there cannot be matched at all and is refused.
    """
    directions: Dict[str, str] = {}
    for direction, name in candidates[0].by_key:
        if name in directions and directions[name] != direction:
            raise SystemExit(
                "candidate case \"{}\" appears with two directions; a pre-07 baseline "
                "(which has no `direction` column) cannot be matched to it".format(name))
        directions[name] = direction
    for run in baselines:
        remapped: Dict[Tuple[str, str], Dict[str, str]] = {}
        for (direction, name), row in run.by_key.items():
            if name in remapped or (name not in directions and direction):
                raise SystemExit(
                    "{}: cannot align the archived row \"{}\" with a candidate case "
                    "of the same name".format(run.path, name))
            remapped[(directions.get(name, direction), name)] = row
        run.by_key = remapped


def _derive_from_archive(column: str, baselines: Sequence["Run"],
                         candidates: Sequence["Run"]) -> Optional[str]:
    """A run-level value the archived recording *itself* proves, or ``None``.

    A pre-07 CSV has no phase-07 configuration block, but it may still carry a column
    this tool compares (the 51-column layout carries `backend`, for instance).  Such a
    column is resolved when it is present and constant in every archive run *and*
    agrees with every candidate row - a declaration is then unnecessary, and the value
    is still proven rather than assumed.  Anything else stays unresolved.
    """
    values = set()
    for run in baselines:
        if column not in run.fieldnames:
            return None
        per_row = {(row.get(column) or "").strip() for row in run.rows}
        if len(per_row) != 1:
            return None
        values.add(per_row.pop())
    if len(values) != 1:
        return None
    value = values.pop()
    if not value:
        return None
    for run in candidates:
        if column not in run.fieldnames:
            return None
        if any((row.get(column) or "").strip() != value for row in run.rows):
            return None
    return value


def _verify_legacy(declared: Dict[str, str], case_set: str,
                   baselines: Sequence[Run], candidates: Sequence[Run],
                   allowed: Iterable[str]) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Validate a declared pre-07 configuration against both recordings.

    Returns ``(checked, unchecked, problems)``.  ``checked`` maps a run-level column to
    the single value that was verified on both sides (declared *and* consistent with
    every recording that carries it), ``unchecked`` lists the columns this comparison
    still cannot speak about, and ``problems`` are hard failures - an absent field is
    never treated as matching.
    """
    problems: List[str] = []
    checked: Dict[str, str] = {}
    allowed_set = _allowed_columns(allowed)
    required_cases = set(CASE_SETS[case_set])

    # 1. the baseline side must really be an archive (no phase-07 gate columns).
    for run in baselines:
        if "gate_eligible" in run.fieldnames:
            problems.append(
                "{}: carries a `gate_eligible` column, i.e. it is already a phase-07 "
                "recording; drop --legacy-baseline".format(run.path))
        elif "rounds_timed" in run.fieldnames:
            problems.append(
                "{}: already carries the phase-07 configuration columns "
                "(`rounds_timed`); drop --legacy-baseline".format(run.path))

    # 2. every archived row has to be verified: a pre-07 CSV has no per-row
    #    eligibility column, so `verified` is the only machine-checkable part of it.
    for run in baselines:
        unverified = sorted(name for (direction, name), row in run.by_key.items()
                            if (row.get("verified") or "").strip().lower() != "true")
        if unverified:
            problems.append(
                "{}: {} archived row(s) are not `verified = true` ({}); an unverified "
                "archive cannot be a baseline".format(
                    run.path, len(unverified), ", ".join(unverified[:5])))

    # 3. the fixed case set has to be identical on both sides.  Reference rows are not
    #    part of any case set: they are harness-owned competitors, and a default
    #    download recording emits them next to the backend rows.
    for run in list(baselines) + list(candidates):
        names = {key[1] for key, row in run.by_key.items()
                 if not Run.is_reference(row)}
        if names != required_cases:
            missing = sorted(required_cases - names)
            extra = sorted(names - required_cases)
            problems.append(
                "{}: the case set is not the declared \"{}\" set (missing {}, "
                "unexpected {})".format(run.path, case_set, missing or "none",
                                        extra or "none"))

    # 4. a declaration must agree with every recording that carries the column.
    per_row_declared: List[str] = []
    for column, value in sorted(declared.items()):
        if column in PER_ROW_COLUMNS:
            # A per-row column.  The archive may state the reference geometry it was
            # recorded with, but the candidate's *reference row* carries it while its
            # backend rows carry 0, so there is no single run-level value to compare
            # here; `--mode route` verifies the frozen reference explicitly.
            per_row_declared.append("{}={} (per-row; checked by --mode route)".format(
                column, value))
            continue
        if column not in MUST_MATCH:
            problems.append(
                "`{}` is not a run-level column this tool compares".format(column))
            continue
        for side, runs in (("legacy", baselines), ("candidate", candidates)):
            observed = set()
            for run in runs:
                if column not in run.fieldnames:
                    continue
                observed |= {(row.get(column) or "").strip() for row in run.rows}
            if not observed:
                continue
            if len(observed) != 1:
                problems.append(
                    "`{}` is not constant inside the {} side ({} distinct value(s)); a "
                    "declaration cannot fix that".format(column, side, len(observed)))
                continue
            actual = observed.pop()
            if actual != value:
                problems.append(
                    "`{}`: declared \"{}\" but the {} recording says \"{}\"".format(
                        column, value, side, actual))
                continue
        checked[column] = value

    # 5. `verify_enabled` is derivable from the archive itself: every legacy row being
    #    `verified = true` could only happen with verification on.  The derivation may
    #    never *override* what a candidate recording says - a `--no-verify` candidate
    #    would otherwise print `verify_enabled = true` next to its own `false` (and its
    #    rows could not have been verified anyway).
    if "verify_enabled" not in checked and "verify_enabled" not in allowed_set:
        candidate_values = set()
        for run in candidates:
            if "verify_enabled" in run.fieldnames:
                candidate_values |= {(row.get("verify_enabled") or "").strip()
                                     for row in run.rows}
        if not candidate_values:
            checked["verify_enabled"] = "true"
        elif len(candidate_values) > 1:
            problems.append(
                "`verify_enabled` is not constant inside the candidate recording(s) "
                "({}); a derived value cannot fix that".format(
                    ", ".join(sorted(candidate_values))))
        elif candidate_values == {"true"}:
            checked["verify_enabled"] = "true"
        else:
            problems.append(
                "`verify_enabled`: every archived row is `verified = true`, but the "
                "candidate recording says \"{}\". A `--no-verify` candidate is not a "
                "like-for-like comparison (and its own rows are not verified "
                "either).".format(candidate_values.pop()))

    # 6. nothing may stay unresolved: an absent field is not "matching".  A column the
    #    archive itself carries (constant there and agreeing with every candidate) *is*
    #    resolved - a declaration is only needed for what the archive cannot show.
    unchecked: List[str] = list(per_row_declared)
    for column in MUST_MATCH:
        if column in checked or column in allowed_set:
            continue
        derived = _derive_from_archive(column, baselines, candidates)
        if derived is not None:
            checked[column] = derived
            continue
        unchecked.append(column)
        problems.append(
            "`{}` is not declared and the archive does not carry it; state it with "
            "--legacy-column {}=<value> (or `columns` in --legacy-manifest), or "
            "explicitly exclude it with --allow-config-diff {}".format(
                column, column, column))
    return checked, unchecked, problems


BUDGET_CONFIG_COLUMNS = ("budget_readback_effective_bytes",
                         "budget_device_staging_effective_bytes",
                         "budget_pinned_effective_bytes", "budget_slots_effective",
                         "budget_operation_depth_effective", "budget_workers_effective")


def _check_budget_config(runs: Sequence["Run"]) -> Optional[str]:
    """The declared resource maxima are run configuration: both sides must declare the same.

    They are per *row* - the upload route and the download route legitimately declare
    different maxima, and `budget_source` says why - so the comparable object is the set
    of ``(direction, maxima...)`` tuples of one recording, not a single constant value.
    Returns a fingerprint for the report, or ``None`` when the recording predates the
    budget columns (a pre-07 archive has none).
    """
    if any(not all(column in run.fieldnames for column in BUDGET_CONFIG_COLUMNS)
           for run in runs):
        return None
    fingerprints: Dict[str, frozenset] = {}
    for run in runs:
        entries = set()
        for direction, _name in run.by_key:
            row = run.by_key[(direction, _name)]
            entries.add((direction,) + tuple((row.get(column) or "").strip()
                                             for column in BUDGET_CONFIG_COLUMNS))
        fingerprints[run.path] = frozenset(entries)
    distinct = set(fingerprints.values())
    if len(distinct) > 1:
        _die("budget configuration mismatch: the recordings declare {} different sets of "
             "resource maxima. A paired comparison needs the same declared maxima on both "
             "sides (see `budget_source`/`budget_status` of the rows).".format(
                 len(distinct)), 2)
    label_of = ("readback", "device_staging", "pinned", "slots", "operation_depth",
                "workers")
    lines = []
    for direction, *values in sorted(distinct.pop()):
        lines.append("{}{}".format(
            "{}: ".format(direction) if direction else "",
            ", ".join("{}<={}".format(label, value) for label, value in
                      zip(label_of, values))))
    return " | ".join(lines)


def _budget_summary(runs: Sequence["Run"]) -> Tuple[str, str]:
    """The resource maxima the recordings declare and the observed pinned peak.

    The declarations are per row (an upload row and a download row legitimately declare
    different sets), so the summary prints the largest declared maximum of each resource
    over every input - an upper bound of what the recordings claim, never an average.

    ``budget_harness_pinned_peak_bytes`` is deliberately **not** part of that list: it is
    an *observation* (the run-lifetime high-water mark of the harness's own pinned
    account), not a budget the run declared.  Printing it as a "declared budget" would
    present a measurement as a bound.  It is returned separately, and it is a lower
    bound of the pinned host memory the run caused (a backend-internal fallback is
    invisible to the harness).

    Returns ``(declared, observed_peak)``; both are ``""`` for a pre-budget schema.
    """
    columns = ("budget_readback_effective_bytes", "budget_device_staging_effective_bytes",
               "budget_pinned_effective_bytes", "budget_slots_effective",
               "budget_operation_depth_effective", "budget_workers_effective")
    labels = ("readback", "device_staging", "pinned", "slots", "operation_depth",
              "workers")
    declared: Dict[str, float] = {}
    observed_peak = 0.0
    for run in runs:
        for column in columns + ("budget_harness_pinned_peak_bytes",):
            if column not in run.fieldnames:
                continue
            for row in run.rows:
                value = _parse_float(row.get(column))
                if value is None:
                    continue
                if column == "budget_harness_pinned_peak_bytes":
                    observed_peak = max(observed_peak, value)
                else:
                    declared[column] = max(declared.get(column, 0.0), value)
    declared_text = ", ".join("{}<={:g}".format(label, declared[column])
                              for column, label in zip(columns, labels)
                              if column in declared)
    recorded = any("budget_harness_pinned_peak_bytes" in run.fieldnames
                   for run in runs)
    observed_text = "{:g}".format(observed_peak) if recorded else ""
    return declared_text, observed_text


def mode_ab(args: argparse.Namespace) -> int:
    lower_is_better, higher_is_better = _metric_direction(args.metric)
    if not lower_is_better and not higher_is_better:
        raise SystemExit(
            "--metric {} is not a known latency/throughput column (latency: {}; "
            "throughput: {})".format(
                args.metric, ", ".join(sorted(LOWER_IS_BETTER)),
                ", ".join(sorted(HIGHER_IS_BETTER))))

    baselines = _load_runs(args.baseline_run, "baseline")
    candidates = _load_runs(args.candidate_run, "candidate")
    if len(baselines) != len(candidates):
        raise SystemExit(
            "{} baseline run(s) but {} candidate run(s): a paired comparison needs "
            "the same number of interleaved rounds on both sides".format(
                len(baselines), len(candidates)))
    runs = list(baselines) + list(candidates)

    # ---- archived pre-07 baselines: opt-in and fully declared --------------
    legacy = bool(args.legacy_baseline) or bool(args.legacy_manifest)
    legacy_checked: Dict[str, str] = {}
    legacy_unchecked: List[str] = []
    legacy_problems: List[str] = []
    legacy_case_set = ""
    if legacy:
        if not args.baseline_run:
            _die("--legacy-baseline / --legacy-manifest compares archived --baseline-run "
                 "CSVs against --candidate-run CSVs; no baseline was given", 2)
        if not args.legacy_assume_gate_eligible:
            _die("--legacy-baseline needs --legacy-assume-gate-eligible: a pre-07 CSV "
                 "has no per-row `gate_eligible` column, so this tool has to be told "
                 "that the archived rows are usable as a baseline (the report states "
                 "that the eligibility is operator-asserted, not column-verified).", 2)
        # A pre-07 baseline has no `direction` column, so the mixed-schema check only
        # applies to the candidates.
        for run in candidates:
            _check_schema([run], args.metric)
        for run in baselines:
            for column in (args.metric, "case"):
                if column not in run.fieldnames:
                    raise SystemExit("{}: no `{}` column".format(run.path, column))
        declared, legacy_case_set = _legacy_declaration(args)
        if not legacy_case_set:
            _die("--legacy-baseline needs the archived case set: pass --legacy-case-set "
                 "{{{}}} (or `case_set` in the manifest). It is never inferred, because "
                 "the geomean is only meaningful over a fixed, declared set.".format(
                     ", ".join(sorted(CASE_SETS))), 2)
        # A pre-07 row has no `direction` column: key it like the candidate.
        _align_legacy_keys(baselines, candidates)
        legacy_checked, legacy_unchecked, legacy_problems = _verify_legacy(
            declared, legacy_case_set, baselines, candidates,
            args.allow_config_diff or ())
    else:
        _check_schema(runs, args.metric)

    run_pairs = len(baselines)
    descriptive = bool(args.descriptive) or run_pairs == 1
    if not descriptive and run_pairs < MIN_RUNS:
        _die("{} run pair(s): a gate needs at least {} paired interleaved "
             "repetitions (use --descriptive to report {} run(s) without claiming a "
             "gate)".format(run_pairs, MIN_RUNS, run_pairs), 2)

    if legacy:
        # The candidates still have to be mutually consistent, and the declared legacy
        # configuration was verified against both sides above.  A declared value that
        # contradicts the candidate is reported as a problem by `_verify_legacy`; it is
        # *never* allowed to overwrite what the candidate recording says, so the printed
        # configuration always matches the data.
        checked, unchecked = _check_config(candidates, args.allow_config_diff or ())
        for column, value in legacy_checked.items():
            if column in checked and checked[column] != value:
                # Keep the recording's own value - `_verify_legacy` already reported the
                # contradiction as a problem, and a report must never print a value the
                # data does not have.
                continue
            checked[column] = value
        unchecked = legacy_unchecked + unchecked
    else:
        checked, unchecked = _check_config(runs, args.allow_config_diff or ())
    labels_checked, label_notes = _check_labels(
        candidates if legacy else runs, args.allow_config_diff or ())
    checked.update(labels_checked)
    if legacy and legacy_problems:
        if descriptive:
            print("legacy baseline: {} declaration problem(s); this report stays "
                  "descriptive and is not a gate:".format(len(legacy_problems)))
            for text in legacy_problems:
                print("  {}".format(text))
            print("")
        else:
            _die("the archived baseline is not fully declared:\n  " +
                 "\n  ".join(legacy_problems) +
                 "\nAn absent field is never treated as matching; declare it (see "
                 "--legacy-baseline in the module docstring) or exclude it explicitly "
                 "with --allow-config-diff.", 2)
    if not descriptive:
        gate_schema = candidates[0] if legacy else runs[0]
        missing = [column for column in GATE_REQUIRED
                   if column not in gate_schema.fieldnames]
        if missing:
            _die("the inputs lack the column(s) {} needed for a gated comparison; "
                 "re-record with a phase-07 `benchmark_dstorage` and use "
                 "--descriptive for the old schema".format(", ".join(missing)), 2)

    keys = _case_set(runs, args.include_reference)
    reference_keys = sorted(set(_reference_keys(runs)) - set(keys))
    if args.require_cases:
        required = [name.strip() for name in args.require_cases.split(",") if name.strip()]
    elif args.require_case_set and args.require_case_set != "none":
        required = list(CASE_SETS[args.require_case_set])
    elif legacy:
        # The declared archived case set *is* the fixed set of this comparison.
        required = list(CASE_SETS[legacy_case_set])
    else:
        required = []
    if not required and not descriptive:
        # The plan's 8.2 gate is defined over a fixed case set: a geomean over whatever
        # cases two recordings happen to share is not that gate (and would silently
        # shrink when a case is dropped).
        _die("a gate needs the fixed case set: pass --require-case-set {{{}}} (or "
             "--require-cases NAME,NAME,...). Without it the comparison would run "
             "over whatever cases the inputs happen to share, which is not the "
             "plan's fixed-set gate; use --descriptive for an unrestricted "
             "report.".format(", ".join(sorted(CASE_SETS))), 2)
    if required:
        have = {name for _, name in keys}
        missing = [name for name in required if name not in have]
        extra = sorted(have - set(required))
        if missing or extra:
            raise SystemExit(
                "case-set mismatch: missing {}, unexpected {}. The geomean is only "
                "meaningful over a fixed, declared set.".format(
                    missing or "none", extra or "none"))
        keys = [key for key in keys if key[1] in set(required)]

    if args.include_reference:
        print("WARNING: download-reference rows are included in the table; the ones "
              "that are harness-owned are build-invariant and dilute the geomean, so "
              "they are excluded by default.\n")
    ratios, unpaired, ineligible, diagnostics = _ratios(
        baselines, candidates, keys, args.metric, gate_only=not descriptive,
        legacy_baseline=legacy,
        allow_unverified_budgets=args.allow_unverified_budgets)
    if not ratios:
        if ineligible:
            print("NOT ESTABLISHED: no case of the fixed set is gate-eligible.")
        else:
            print("no comparable case with a positive {} - nothing to compare "
                  "(unsupported percentile? unpaired case set?)".format(args.metric))
        return 2
    if diagnostics:
        print("diagnostic rows (reported, never part of a gate):")
        for text in diagnostics:
            print("  {}".format(text))
        print("")
    if ineligible:
        print("rows that are not gate-eligible:")
        for text in ineligible:
            print("  {}".format(text))
        print("")
    if unpaired:
        print("unpaired cases (excluded from every statistic):")
        for text in unpaired:
            print("  {}".format(text))
        print("")

    rows = sorted(((key, _median(per_run), per_run)
                   for key, per_run in ratios.items()),
                  key=lambda entry: entry[1], reverse=not lower_is_better)
    geomean = _geomean([row[1] for row in rows])

    print("mode                : {}".format(
        "descriptive (single run per side, no CI/MDD/gate)" if descriptive
        else "paired A/B gate ({} interleaved run pairs)".format(run_pairs)))
    print("metric              : {} ({})".format(
        args.metric, "lower is better" if lower_is_better else "higher is better"))
    print("case set            : {} case(s){}".format(
        len(rows),
        "" if required else " (derived from the inputs; pass --require-case-set "
                            "upload20 to declare the fixed plan set)"))
    print("reference rows      : {}{}".format(
        "{} case(s) excluded".format(len(reference_keys)) if reference_keys
        else "none found",
        "" if not reference_keys or args.include_reference
        else " (--include-reference to compare them)"))
    if args.allow_unverified_budgets:
        print("resource budgets    : NOT ESTABLISHED - unverified geometry was explicitly "
              "allowed for this A/B; budget violations remain hard failures")
    if checked:
        print("configuration       : {} column(s) identical on both sides".format(
            len(checked)))
    allowed_diffs = sorted(_allowed_columns(args.allow_config_diff))
    if allowed_diffs:
        # Never let an allowed difference disappear from the report: the equality check
        # skipped these columns on purpose, and a reader has to see which ones.
        print("config allowed to differ : {} (excluded from the equality check on "
              "purpose; the default is an empty list)".format(", ".join(allowed_diffs)))
    if label_notes:
        print("hardware labels     : {} (a mismatch is refused; an unlabelled side is "
              "a gap in the evidence, not a match)".format("; ".join(label_notes)))
    if unchecked:
        print("unchecked columns : {}".format(", ".join(unchecked)))
    budgets, pinned_peak = _budget_summary(runs)
    if budgets:
        print("declared budgets    : {} (largest effective maximum over all rows; the "
              "per-row `budget_source`/`budget_status` cells say which route declared "
              "what)".format(budgets))
    if pinned_peak:
        print("harness pinned peak : {} byte(s) observed (run-lifetime high-water mark "
              "of the harness/reference account - an observation, not a declared "
              "budget, and a lower bound: backend-internal fallback copies are "
              "invisible to it)".format(pinned_peak))
    budget_config = _check_budget_config(runs)
    if budget_config:
        print("budget declaration  : {} (identical on both sides)".format(budget_config))
    if legacy:
        print("legacy baseline     : {} archived pre-07 recording(s), declared case "
              "set \"{}\", declared configuration verified against both sides".format(
                  len(baselines), legacy_case_set))
        if legacy_checked:
            print("legacy declaration  : {}".format(", ".join(
                "{}={}".format(column, value)
                for column, value in sorted(legacy_checked.items()))))
        print("legacy eligibility  : operator-asserted (--legacy-assume-gate-eligible) "
              "plus `verified = true` rows in the archive; a pre-07 CSV has no "
              "`gate_eligible` column, so this tool cannot column-verify it")
        print("legacy schema       : {} (pre-07: no rounds_timed/gate_eligible)".format(
            "15-column" if not baselines[0].has_direction else "51-column extended"))
    print("")
    if not args.quiet:
        _print_pairs(rows, lower_is_better)
        print("")

    regressions, investigate = _classify(rows, lower_is_better,
                                         args.investigate_pct, args.regression_pct)
    geomean_change = _improvement_pct(geomean, lower_is_better)
    print("geomean ratio       : {:.6f} ({:+.2f}%)".format(geomean, geomean_change))

    mdd_pct = float("nan")
    if descriptive:
        print("CI / MDD            : not computed - one run per side cannot estimate "
              "run-to-run noise, so no confidence interval, no MDD and no gate")
    else:
        ci_low, ci_high = _bootstrap_over_runs(ratios, args.bootstrap, args.seed)
        if math.isnan(ci_low) or math.isnan(ci_high):
            print("CI / MDD            : undefined")
        else:
            mdd_pct = 0.5 * (ci_high - ci_low) / geomean * 100.0 if geomean > 0.0 \
                else float("nan")
            low_change = _improvement_pct(ci_low, lower_is_better)
            high_change = _improvement_pct(ci_high, lower_is_better)
            print("bootstrap 95% CI    : [{:.6f}, {:.6f}]  ({:+.2f}% .. {:+.2f}%, "
                  "{} run indices resampled, {} pairs, seed {})".format(
                      ci_low, ci_high, min(low_change, high_change),
                      max(low_change, high_change), args.bootstrap, run_pairs,
                      args.seed))
            print("MDD (95%)           : {:.2f}%  (smallest geomean change this many "
                  "runs can distinguish from run-to-run noise)".format(abs(mdd_pct)))

    # A comparison whose minimum detectable difference is larger than the regression
    # threshold cannot decide the question it is used for: a 5 % regression is then
    # indistinguishable from run-to-run noise, so "no regression found" is not evidence
    # of no regression.  Such a report is NOT ESTABLISHED, never a pass.
    mdd_established = (not math.isnan(mdd_pct) and
                       abs(mdd_pct) <= abs(args.regression_pct))

    print("")
    if regressions:
        print("regressions beyond {:.2f}%:".format(abs(args.regression_pct)))
        for label, change in regressions:
            print("  {:<44}{:+.2f}%".format(label[:44], change))
    else:
        print("regressions beyond {:.2f}%: none".format(abs(args.regression_pct)))
    if investigate:
        print("investigate beyond {:.2f}% (below the regression gate):".format(
            abs(args.investigate_pct)))
        for label, change in investigate:
            print("  {:<44}{:+.2f}%".format(label[:44], change))
    else:
        print("investigate beyond {:.2f}%: none".format(abs(args.investigate_pct)))

    geomean_regression = geomean_change <= -abs(args.regression_pct)
    if geomean_regression:
        print("geomean gate        : REGRESSION ({:+.2f}% vs -{:.2f}%)".format(
            geomean_change, abs(args.regression_pct)))
    elif geomean_change <= -abs(args.investigate_pct):
        print("geomean gate        : investigate ({:+.2f}%)".format(geomean_change))
    elif not descriptive and not mdd_established:
        print("geomean gate        : inconclusive (MDD {:.2f}% exceeds the {:.2f}% "
              "regression threshold, so this run count cannot decide it)".format(
                  abs(mdd_pct), abs(args.regression_pct)))
    else:
        print("geomean gate        : pass ({:+.2f}%)".format(geomean_change))

    if args.csv:
        _write_csv(args.csv, rows, args.metric, lower_is_better)

    if descriptive:
        print("")
        print("DESCRIPTIVE ONLY: single-run ratios are not a phase-07 gate. Record at "
              "least {} interleaved run pairs to gate.".format(MIN_RUNS))
        return 0
    regressed = bool(regressions) or geomean_regression
    if (ineligible or unpaired) and not regressed:
        # A gate over an incomplete or not-gate-eligible fixed set cannot be signed
        # off, no matter what the numbers say.
        print("")
        print("NOT ESTABLISHED: the fixed case set is incomplete or not "
              "gate-eligible (see above), so this comparison is not a gate.")
        return 2
    if regressed:
        print("")
        print("FAILED: a case or the geomean regressed beyond {:.2f}%"
              .format(abs(args.regression_pct)))
        return 0 if args.no_fail else 1
    if not mdd_established:
        print("")
        print("NOT ESTABLISHED: the minimum detectable difference ({:.2f}%) exceeds "
              "the regression threshold ({:.2f}%), so this comparison cannot tell a "
              "regression of that size from run-to-run noise. No regression was "
              "found, but absence of evidence is not a pass - record more interleaved "
              "run pairs.".format(abs(mdd_pct), abs(args.regression_pct)))
        return 2
    return 0


def _slower_component(d2h: Optional[float],
                      write: Optional[float]) -> Tuple[float, str, int]:
    """The slower of the two serial component stages, its name and the row count.

    ``ref_d2h_only_whole`` and ``ref_async_write_whole`` are the two stages a serial
    "read back, then write the bytes" pipeline runs one after the other.  The bound a
    pipelined implementation is compared against is therefore the *longer* of the two
    times - ``max(t_d2h, t_write)``, i.e. the lower of the two component
    throughputs (1 / max = min(1 / t_d2h, 1 / t_write)).  ``min()`` of the two times
    would compare the pipeline against the *faster* stage, which is not a bound at all
    and can turn a regression into a pass.
    """
    known = [(value, name) for value, name in ((d2h, "d2h"), (write, "write-only"))
             if value]
    if not known:
        return float("nan"), "", 0
    value, name = max(known)
    return value, name, len(known)


def mode_route(args: argparse.Namespace) -> int:
    """Same-route acceptance report of plan 8.3 / 8.4.

    Two verdicts are decided separately on purpose:

    * **8.3** is a throughput ratio (pipelined staged row against the frozen
      reference).  It needs gate-eligible, verified rows and the *frozen* reference
      identity - it does not need a GPU timestamp.
    * **8.4** is *real overlap*: it needs the serial baseline and the two component
      diagnostics, and it only means anything with GPU-side timing evidence.  Without
      a valid GPU timestamp the 8.4 part stays NOT ESTABLISHED even when the
      host-observed numbers look good - host markers cannot prove that two stages
      overlapped on the device.

    So the report can say "8.3 passes" while the overall verdict stays NOT
    ESTABLISHED.  A PASS requires all of 8.3, 8.4a, 8.4b *and* the GPU-timestamp
    prerequisite, at least :data:`ROUTE_MIN_RUNS` paired runs on both sides, and
    recordings whose configuration is identical.
    """
    staged_runs = _load_runs(args.run, "candidate")
    serial_runs = _load_runs(args.serial_run, "serial") if args.serial_run else []
    if serial_runs and len(serial_runs) != len(staged_runs):
        raise SystemExit(
            "{} staged run(s) but {} serial run(s): the 8.4 speed-up has to be "
            "paired by run index".format(len(staged_runs), len(serial_runs)))
    runs = staged_runs + serial_runs
    _check_schema(runs, "median_ms")

    def value(run: Run, name: str, metric: str = "median_ms") -> Optional[float]:
        for key, row in run.by_key.items():
            if key[1] == name:
                return _parse_float(row.get(metric))
        return None

    def row_of(run: Run, name: str) -> Optional[Dict[str, str]]:
        for key, row in run.by_key.items():
            if key[1] == name:
                return row
        return None

    def prerequisite(run: Run, names: Sequence[str], require_e2e: bool = True) -> List[str]:
        """Presence + eligibility of the rows of one recording.

        `require_e2e` is false for the two *component* diagnostics
        (`ref_d2h_only_whole` / `ref_async_write_whole`): they are deliberately not
        end-to-end rows, so they are never `gate_eligible`; they only have to be
        present and verified.
        """
        problems: List[str] = []
        for name in names:
            row = row_of(run, name)
            if row is None:
                problems.append("{}: row {} is missing".format(run.path, name))
                continue
            if require_e2e:
                if (row.get("gate_eligible") or "").strip().lower() != "true":
                    problems.append("{}: row {} is not gate_eligible".format(
                        run.path, name))
            elif (row.get("verified") or "").strip().lower() != "true":
                problems.append(
                    "{}: component row {} is not verified (its bound is only usable "
                    "from a verified recording)".format(run.path, name))
        return problems

    def gpu_timestamp_problems(run: Run, names: Sequence[str]) -> List[str]:
        """8.4's prerequisite: a valid GPU timestamp on the backend rows.

        A harness-owned reference/component row reports `host-marker` by construction
        (it is harness code, not backend work), so it is not checked here.
        """
        problems: List[str] = []
        for name in names:
            row = row_of(run, name)
            if row is None:
                continue  # already reported by `prerequisite`
            source = (row.get("timestamp_source") or "").strip()
            if source != "gpu-timestamp":
                problems.append(
                    "{}: row {} reports timestamp_source = \"{}\" - 8.4 (real "
                    "overlap) needs a valid GPU timestamp, not a host marker".format(
                        run.path, name, source or "missing"))
                continue
            bits = _parse_float(row.get("timestamp_valid_bits"))
            if bits is None or bits < 1.0:
                problems.append(
                    "{}: row {} reports no valid GPU timestamp bits".format(
                        run.path, name))
        return problems

    def route_problems(run: Run) -> List[str]:
        """The staged rows must be recorded on the requested *selected* route."""
        problems: List[str] = []
        if not args.route_file_io:
            return problems
        expected = _normalize_name(args.route_file_io)
        row = row_of(run, args.staged_case)
        if row is None:
            return problems  # already reported by `prerequisite`
        requested = (row.get("requested_download_file_io_mode") or "").strip()
        selected = (row.get("file_report_selected_download_mode") or "").strip()
        if _normalize_name(requested) != expected:
            problems.append(
                "{}: row {} was recorded with --download-file-io \"{}\", not "
                "\"{}\" - not the same route".format(
                    run.path, args.staged_case, requested or "unknown",
                    args.route_file_io))
        if _normalize_name(selected) != expected:
            # The *selected* route is the backend's per-file report of what the file
            # really used; a request alone does not prove the route.
            problems.append(
                "{}: row {} reports file_report_selected_download_mode = \"{}\" for "
                "the staged file; the report needs the selected route to be "
                "\"{}\" (a request is not a measurement)".format(
                    run.path, args.staged_case, selected or "n/a", args.route_file_io))
        return problems

    def schedule_problems(run: Run, want_serial: bool) -> List[str]:
        problems: List[str] = []
        row = row_of(run, args.staged_case)
        if row is None:
            return problems
        requested = _normalize_name(row.get("schedule_requested"))
        effective = _normalize_name(row.get("schedule_effective"))
        if want_serial:
            if requested != "serial":
                problems.append(
                    "{}: the serial side was recorded with schedule_requested = "
                    "\"{}\", not \"serial\"; an ordinary pipelined run is not the "
                    "8.4a baseline".format(
                        run.path, (row.get("schedule_requested") or "").strip() or
                        "unknown"))
            if effective != "serial":
                problems.append(
                    "{}: the serial side reports schedule_effective = \"{}\"; the "
                    "backend did not report a serial schedule, so the baseline never "
                    "ran as serial".format(
                        run.path, (row.get("schedule_effective") or "").strip() or
                        "unknown"))
        else:
            if requested == "serial" or effective == "serial":
                problems.append(
                    "{}: the staged side reports schedule {{requested = \"{}\", "
                    "effective = \"{}\"}}; a serial measurement cannot be the "
                    "pipelined side of the 8.4a speed-up".format(
                        run.path, (row.get("schedule_requested") or "").strip(),
                        (row.get("schedule_effective") or "").strip()))
        return problems

    def reference_problems(runs_: Sequence[Run]) -> List[str]:
        """The frozen reference id/geometry must be present, frozen and consistent."""
        problems: List[str] = []
        seen: Dict[str, Tuple[str, Optional[float], Optional[float]]] = {}
        for run in runs_:
            row = row_of(run, args.reference_case)
            if row is None:
                continue  # already reported by `prerequisite`
            rid = (row.get("reference") or "").strip()
            slots = _parse_float(row.get("reference_slots"))
            chunk = _parse_float(row.get("reference_chunk_bytes"))
            seen[run.path] = (rid, slots, chunk)
            if rid != args.reference_id:
                problems.append(
                    "{}: the reference row reports reference = \"{}\", but the frozen "
                    "competitor is \"{}\" - a rewritten reference is not the "
                    "archived one".format(run.path, rid or "n/a", args.reference_id))
            if slots is None or slots < 1.0:
                problems.append(
                    "{}: the reference row reports reference_slots = \"{}\"; the "
                    "frozen slot count is not recorded".format(
                        run.path, (row.get("reference_slots") or "").strip() or "n/a"))
            if chunk is None or chunk < 1.0:
                problems.append(
                    "{}: the reference row reports reference_chunk_bytes = \"{}\"; "
                    "the frozen chunk size is not recorded".format(
                        run.path, (row.get("reference_chunk_bytes") or "").strip() or
                        "n/a"))
        distinct = {entry for entry in seen.values() if entry[1] and entry[2]}
        if len(distinct) > 1:
            problems.append(
                "the reference geometry is not the same in every run ({}); the 8.3 "
                "ratio would compare against different competitors".format(
                    ", ".join("{}={} slot(s) x {} byte(s)".format(path, entry[1],
                                                                    entry[2])
                              for path, entry in sorted(seen.items()))))
        return problems

    def configuration_problems(runs_: Sequence[Run]) -> List[str]:
        """The staged and serial recordings must share one configuration."""
        problems: List[str] = []
        for column in ROUTE_RUN_COLUMNS:
            per_run: Dict[str, str] = {}
            for run in runs_:
                if column not in run.fieldnames:
                    problems.append(
                        "{}: no `{}` column - the recorded configuration cannot be "
                        "compared".format(run.path, column))
                    continue
                values = {(row.get(column) or "").strip() for row in run.rows}
                if len(values) != 1:
                    problems.append(
                        "{}: `{}` is not constant inside one recording ({} "
                        "distinct value(s))".format(run.path, column, len(values)))
                    continue
                per_run[run.path] = values.pop()
            distinct = sorted(set(per_run.values()))
            if len(distinct) > 1:
                problems.append(
                    "`{}` differs between the runs ({}); 8.3/8.4 compare measurements "
                    "of one configuration".format(
                        column,
                        ", ".join("{}={}".format(path, value)
                                  for path, value in sorted(per_run.items()))))
        return problems

    problems: List[str] = []
    for run in staged_runs:
        problems += prerequisite(run, [args.staged_case])
        problems += prerequisite(run, [args.reference_case])
        problems += prerequisite(run, [args.d2h_case, args.write_case], False)
        problems += route_problems(run)
        problems += schedule_problems(run, False)
    for run in serial_runs:
        problems += prerequisite(run, [args.staged_case])
        problems += route_problems(run)
        problems += schedule_problems(run, True)
    problems += reference_problems(runs)
    problems += configuration_problems(runs)

    # 8.4's own prerequisite (never mixed into 8.3): GPU-side timing evidence on the
    # rows that carry the overlap claim.
    gpu_problems: List[str] = []
    for run in staged_runs:
        gpu_problems += gpu_timestamp_problems(run, [args.staged_case])
    for run in serial_runs:
        gpu_problems += gpu_timestamp_problems(run, [args.staged_case])

    print("mode                : same-route acceptance (plan 8.3 / 8.4)")
    print("staged case         : {}".format(args.staged_case))
    print("tuned reference     : {} (frozen id \"{}\"; the recorded reference slot "
          "count and chunk size are verified from the rows)".format(
              args.reference_case, args.reference_id))
    print("component floors    : slower (max) of {}, {} <- the serial pipeline runs "
          "both stages one after the other, so the slower one is the bound".format(
              args.d2h_case, args.write_case))
    print("runs                : {} staged, {} serial (a PASS needs >= {} paired runs "
          "on both sides)".format(len(staged_runs), len(serial_runs), ROUTE_MIN_RUNS))
    print("")
    if problems:
        print("prerequisite        : NOT PASSED")
        for text in problems[:12]:
            print("  {}".format(text))
        if len(problems) > 12:
            print("  ... and {} more".format(len(problems) - 12))
    else:
        print("prerequisite        : passed (rows gate-eligible on the requested and "
              "selected route, frozen reference, identical configuration)")
    if gpu_problems:
        print("8.4 GPU prerequisite: NOT PASSED")
        for text in gpu_problems[:6]:
            print("  {}".format(text))
        if len(gpu_problems) > 6:
            print("  ... and {} more".format(len(gpu_problems) - 6))
    else:
        print("8.4 GPU prerequisite: passed (valid GPU timestamps on every staged and "
              "serial row)")

    rows = []
    staged_vs_ref: List[float] = []
    speedups: List[float] = []
    floors: List[float] = []
    slow_components: List[str] = []
    for index, run in enumerate(staged_runs):
        staged = value(run, args.staged_case)
        reference = value(run, args.reference_case)
        d2h = value(run, args.d2h_case)
        write = value(run, args.write_case)
        serial = value(serial_runs[index], args.staged_case) if serial_runs else None
        ratio = (staged / reference) if staged and reference else float("nan")
        speedup = (serial / staged) if staged and serial else float("nan")
        # The 8.4b bound is the *slower* component (max of the two serial stage
        # times = minimum component throughput), never the faster one.
        component, component_name, _ = _slower_component(d2h, write)
        floor = (staged / component) if staged and component else float("nan")
        if not math.isnan(ratio):
            staged_vs_ref.append(ratio)
        if not math.isnan(speedup):
            speedups.append(speedup)
        if not math.isnan(floor):
            floors.append(floor)
            slow_components.append(component_name)
        rows.append((index + 1, staged, reference, ratio, serial, speedup, floor,
                     component_name))

    print("")
    print("{:<5}{:>12}{:>14}{:>10}{:>12}{:>10}{:>12}{:>12}".format(
        "run", "staged_ms", "reference_ms", "ratio", "serial_ms", "speedup",
        "vs slower", "slower"))
    for (index, staged, reference, ratio, serial, speedup, floor,
         component_name) in rows:
        print("{:<5}{:>12}{:>14}{:>10}{:>12}{:>10}{:>12}{:>12}".format(
            index,
            "-" if staged is None else "{:.3f}".format(staged),
            "-" if reference is None else "{:.3f}".format(reference),
            "-" if math.isnan(ratio) else "{:.4f}".format(ratio),
            "-" if serial is None else "{:.3f}".format(serial),
            "-" if math.isnan(speedup) else "{:.4f}x".format(speedup),
            "-" if math.isnan(floor) else "{:.4f}x".format(floor),
            component_name or "-"))
    if len(set(slow_components)) > 1:
        print("note                : the slower component differs between runs "
              "({}); the median below mixes both, so the per-run column is the "
              "authoritative one".format(", ".join(sorted(set(slow_components)))))
    print("")

    verdict: List[str] = []
    staged_ok = None
    if staged_vs_ref:
        median_ratio = _median(staged_vs_ref)
        staged_ok = median_ratio <= 1.0 + abs(args.staged_pct) / 100.0
        verdict.append(
            "8.3 staged vs tuned reference: median ratio {:.4f} (limit {:.2f}%) -> "
            "{}".format(median_ratio, abs(args.staged_pct),
                        "pass" if staged_ok else "FAIL"))
    else:
        verdict.append("8.3 staged vs tuned reference: not evaluated (rows missing)")
    serial_ok = None
    if speedups:
        median_speedup = _median(speedups)
        serial_ok = median_speedup >= args.serial_speedup
        verdict.append(
            "8.4a pipelined vs serial: median speed-up {:.4f}x (needs >= {:.2f}x) -> "
            "{}{}".format(median_speedup, args.serial_speedup,
                          "pass" if serial_ok else "FAIL",
                          "" if not serial_ok or not gpu_problems
                          else " on host-observed timings (NOT ESTABLISHED: no GPU "
                               "timestamp)"))
    else:
        verdict.append("8.4a pipelined vs serial: not evaluated (pass --serial-run "
                       "with the same number of runs as --run)")
    floor_ok = None
    if floors:
        median_floor = _median(floors)
        # staged / max(d2h, write) <= 1 / floor  <=>  staged >= floor * slower stage
        floor_ok = median_floor <= 1.0 / args.component_floor
        verdict.append(
            "8.4b pipelined vs slower component (max(d2h, write-only) = min component "
            "throughput): median ratio {:.4f}x (needs < {:.4f}x, i.e. at least {:.2f}x "
            "of that component) -> {}{}".format(
                median_floor, 1.0 / args.component_floor, args.component_floor,
                "pass" if floor_ok else "FAIL",
                "" if not floor_ok or not gpu_problems
                else " on host-observed timings (NOT ESTABLISHED: no GPU "
                     "timestamp)"))
    else:
        verdict.append("8.4b pipelined vs slower component (max(d2h, write-only)): not "
                       "evaluated (component rows missing)")

    for line in verdict:
        print(line)
    print("")
    if staged_ok is False or serial_ok is False or floor_ok is False:
        print("VERDICT: FAIL")
        return 1 if not args.no_fail else 0
    blockers: List[str] = []
    if problems:
        blockers.append("the route/reference/configuration prerequisite is not passed")
    if gpu_problems:
        blockers.append("8.4 has no valid GPU timestamp, so real overlap is unproven")
    if staged_ok is None or serial_ok is None or floor_ok is None:
        blockers.append("the required rows or the serial baseline are missing")
    if len(staged_runs) < ROUTE_MIN_RUNS or len(serial_runs) < ROUTE_MIN_RUNS:
        blockers.append("only {} staged / {} serial run(s) - a PASS needs >= {} "
                        "paired runs".format(len(staged_runs), len(serial_runs),
                                             ROUTE_MIN_RUNS))
    if blockers:
        print("VERDICT: NOT ESTABLISHED - " + "; ".join(blockers) + ".")
        return 2
    print("VERDICT: PASS")
    return 0


# Column sets of the synthetic recordings the self-test writes to a temp directory.
_SYNTH_AB_COLUMNS = ("backend", "case", "median_ms", "gate_eligible", "direction",
                     "rounds_timed", "warmup_rounds", "build", "verify_enabled",
                     "cold_first_enabled", "trace_stages", "schedule_requested",
                     "req_large_mb", "req_frag_count", "machine", "driver",
                     "filesystem")
# A route recording has to carry the *configuration*, the *selected* route and the
# frozen reference identity: those are exactly what `--mode route` verifies.
_SYNTH_ROUTE_COLUMNS = ("backend", "case", "median_ms", "direction", "gate_eligible",
                        "verified", "timestamp_source", "timestamp_valid_bits",
                        "requested_download_file_io_mode",
                        "file_report_selected_download_mode",
                        "schedule_requested", "schedule_effective", "reference",
                        "reference_slots", "reference_chunk_bytes",
                        "rounds_timed", "warmup_rounds", "build",
                        "cache_mode_requested", "cold_first_enabled", "trace_stages",
                        "verify_enabled", "flush", "req_large_mb",
                        "req_download_staging_mb", "req_download_queue_capacity",
                        "req_chunk_kb", "req_ring_slots", "req_io_threads")
# The frozen reference the synthetic route recordings carry (`ref-ring-v2`).
_SYNTH_REFERENCE_SLOTS = "4"
_SYNTH_REFERENCE_CHUNK = "16777216"


def _write_synthetic_csv(path: str, rows: Sequence[Dict[str, str]],
                         columns: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in columns})


def _synthetic_ab_rows(levels: Sequence[float], scale: float,
                       case_scales: Optional[Dict[str, float]] = None
                       ) -> List[Dict[str, str]]:
    """One synthetic A/B recording: `case_a`/`case_b` at `scale * level`.

    `case_scales` overrides the factor of one case (`{"case_a": 1.10}`), which is how
    the self-test builds a per-case regression inside a dataset whose other case
    improved."""
    factors = dict(case_scales or {})
    rows: List[Dict[str, str]] = []
    names = ["case_a", "case_b"]
    for name in (case_scales or {}):
        if name not in names:
            names.append(name)
    for level in levels:
        for name in names:
            factor = factors.get(name, scale)
            rows.append({"backend": "synthetic", "case": name, "direction": "upload",
                         "median_ms": "{:.6f}".format(factor * level),
                         "gate_eligible": "true", "rounds_timed": "5",
                         "warmup_rounds": "1", "build": "release",
                         "verify_enabled": "true", "cold_first_enabled": "true",
                         "trace_stages": "false", "schedule_requested": "default",
                         "req_large_mb": "256",
                         "req_frag_count": "1024", "machine": "synthetic-box",
                         "driver": "synthetic-driver",
                         "filesystem": "synthetic-fs"})
    return rows


def _synthetic_route_rows(staged_ms: float, reference_ms: float, d2h_ms: float,
                          write_ms: float, serial_ms: float,
                          serial: bool = False, gpu_timestamp: bool = True,
                          reference_id: str = ROUTE_FROZEN_REFERENCE,
                          reference_slots: str = _SYNTH_REFERENCE_SLOTS,
                          reference_chunk: str = _SYNTH_REFERENCE_CHUNK,
                          selected_route: str = "HostStaged",
                          schedule_effective: Optional[str] = None,
                          schedule_requested: Optional[str] = None) -> Dict[str, str]:
    """One synthetic route recording (staged or serial) with its component rows.

    Every run-level column of `ROUTE_RUN_COLUMNS` is filled with the same value, so a
    pair of recordings is configuration-compatible by construction; the individual
    checks below overwrite exactly one of them to make a specific point.
    """
    common = {"backend": "synthetic", "direction": "download", "gate_eligible": "true",
              "verified": "true", "timestamp_source": "gpu-timestamp",
              "timestamp_valid_bits": "64",
              "requested_download_file_io_mode": "host-staged",
              "file_report_selected_download_mode": selected_route,
              "schedule_requested": (schedule_requested if schedule_requested is not None
                                     else ("serial" if serial else "default")),
              "schedule_effective": (schedule_effective if schedule_effective is not None
                                     else ("serial" if serial else "not-reported")),
              "rounds_timed": "5", "warmup_rounds": "1", "build": "release",
              "cache_mode_requested": "warm", "cold_first_enabled": "true",
              "trace_stages": "false", "verify_enabled": "true", "flush": "false",
              "req_large_mb": "256", "req_download_staging_mb": "0",
              "req_download_queue_capacity": "0", "req_chunk_kb": "0",
              "req_ring_slots": "0", "req_io_threads": "default",
              "reference": "n/a", "reference_slots": "0",
              "reference_chunk_bytes": "0"}
    if not gpu_timestamp:
        common = dict(common, timestamp_source="host-marker", timestamp_valid_bits="0")
    rows = {}
    rows["dl_file_fixed_whole"] = dict(common, case="dl_file_fixed_whole",
                                       median_ms="{:.6f}".format(staged_ms))
    rows["ref_pinned_ring_whole"] = dict(
        common, case="ref_pinned_ring_whole", median_ms="{:.6f}".format(reference_ms),
        reference=reference_id, reference_slots=reference_slots,
        reference_chunk_bytes=reference_chunk,
        timestamp_source="host-marker", timestamp_valid_bits="0",
        schedule_requested="n/a", schedule_effective="n/a (harness-owned reference)")
    # The two component diagnostics are deliberately not end-to-end rows: they only
    # have to be `verified`, which is exactly what the route report demands.
    rows["ref_d2h_only_whole"] = dict(
        common, case="ref_d2h_only_whole", median_ms="{:.6f}".format(d2h_ms),
        gate_eligible="false", timestamp_source="host-marker", timestamp_valid_bits="0",
        reference="ref-d2h-only-v2", reference_slots=reference_slots,
        reference_chunk_bytes=reference_chunk, schedule_requested="n/a",
        schedule_effective="n/a (harness-owned reference)")
    rows["ref_async_write_whole"] = dict(
        common, case="ref_async_write_whole", median_ms="{:.6f}".format(write_ms),
        gate_eligible="false", timestamp_source="host-marker", timestamp_valid_bits="0",
        reference="ref-write-only-v1", reference_slots=reference_slots,
        reference_chunk_bytes=reference_chunk, schedule_requested="n/a",
        schedule_effective="n/a (harness-owned reference)")
    return rows


def mode_self_test(args: argparse.Namespace) -> int:
    """File-independent synthetic checks of the statistics and the route bound."""
    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, condition: object, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    def run_captured(function, argv: Sequence[str]) -> Tuple[int, str]:
        """Run one mode with its stdout *and* stderr captured (`_die` writes stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = function(build_parser().parse_args(list(argv)))
            except SystemExit as exit_request:
                if isinstance(exit_request.code, int):
                    code = exit_request.code
                else:
                    # `raise SystemExit("message")`: keep the text so a check can see it.
                    code = 1
                    if exit_request.code:
                        out.write(str(exit_request.code))
        return code, out.getvalue() + err.getvalue()

    # ---- 1. the 8.4b bound is the *slower* component ----------------------
    value, name, count = _slower_component(10.0, 30.0)
    check("bound uses max(d2h, write-only) = 30 ms",
          value == 30.0 and name == "write-only" and count == 2,
          "got {} from {}".format(value, name or "-"))
    swapped, swapped_name, _ = _slower_component(30.0, 10.0)
    check("bound is symmetric in the two components",
          swapped == 30.0 and swapped_name == "d2h",
          "got {} from {}".format(swapped, swapped_name or "-"))
    one_sided, one_name, one_count = _slower_component(None, 30.0)
    check("a single known component is still the bound",
          one_sided == 30.0 and one_name == "write-only" and one_count == 1,
          "got {} from {}".format(one_sided, one_name or "-"))
    check("no component -> no bound", math.isnan(_slower_component(None, None)[0]))
    staged, d2h, write, floor = 25.0, 10.0, 30.0, 0.70
    correct = staged / _slower_component(d2h, write)[0]
    wrong = staged / min(d2h, write)
    check("staged 25 ms over the slower component is 0.833x (passes the 0.70 floor)",
          abs(correct - 5.0 / 6.0) < 1e-12, "got {:.6f}".format(correct))
    check("the min() formula would have reported 2.5x and failed the same floor",
          abs(wrong - 2.5) < 1e-12 and wrong > 1.0 / floor,
          "got {:.6f} (limit {:.4f})".format(wrong, 1.0 / floor))

    # ---- 2. paired ratios, bootstrap and the two end-to-end verdicts ------
    with tempfile.TemporaryDirectory(prefix="dstorage_compare_selftest_") as workdir:
        def path(name: str) -> str:
            return os.path.join(workdir, name)

        # (a) a *per-run level drift* of 12x must cancel: the paired ratio stays 0.90.
        levels = [10.0 + 10.0 * index for index in range(12)]
        baseline_csvs: List[str] = []
        candidate_csvs: List[str] = []
        for index, level in enumerate(levels):
            baseline = path("base_{:02d}.csv".format(index))
            candidate = path("cand_{:02d}.csv".format(index))
            _write_synthetic_csv(
                baseline, _synthetic_ab_rows([level], 1.0), _SYNTH_AB_COLUMNS)
            _write_synthetic_csv(
                candidate, _synthetic_ab_rows([level], 0.90), _SYNTH_AB_COLUMNS)
            baseline_csvs.append(baseline)
            candidate_csvs.append(candidate)
        argv = ["--metric", "median_ms", "--bootstrap", "2000", "--seed", "7",
                "--require-cases", "case_a,case_b"]
        for item in baseline_csvs:
            argv += ["--baseline-run", item]
        for item in candidate_csvs:
            argv += ["--candidate-run", item]
        code, output = run_captured(mode_ab, argv)
        check("paired A/B of a 12x level drift with a 0.90x ratio passes the gate",
              code == 0, "exit {}".format(code))
        check("the paired geomean is 0.900000 (the drift cancels)",
              "geomean ratio       : 0.900000" in output,
              [line for line in output.splitlines() if "geomean ratio" in line][:1])
        check("identical paired ratios give a zero-width CI / zero MDD",
              "MDD (95%)           : 0.00%" in output,
              [line for line in output.splitlines() if "MDD" in line][:1])

        # (b) a per-case 1.10x regression has to be caught even though the other case
        #     improved by the same amount (the geomean alone would hide it).
        regressed: List[str] = []
        for index, level in enumerate(levels):
            item = path("reg_cand_{:02d}.csv".format(index))
            _write_synthetic_csv(
                item,
                _synthetic_ab_rows([level], 1.0,
                                   case_scales={"case_a": 1.10, "case_b": 0.90}),
                _SYNTH_AB_COLUMNS)
            regressed.append(item)
        regressed_argv = ["--metric", "median_ms", "--bootstrap", "2000", "--seed", "7",
                          "--require-cases", "case_a,case_b"]
        for item in baseline_csvs:
            regressed_argv += ["--baseline-run", item]
        for item in regressed:
            regressed_argv += ["--candidate-run", item]
        code, output = run_captured(mode_ab, regressed_argv)
        check("a per-case 1.10x regression fails the gate although the geomean is flat",
              code == 1, "exit {}".format(code))

        # (c) the estimate is the median of the *paired* ratios, not a ratio of medians.
        mixed_levels = [10.0, 100.0] * 6
        mixed_base: List[str] = []
        mixed_cand: List[str] = []
        for index, level in enumerate(mixed_levels):
            scale = 0.90 if index % 2 == 0 else 1.0
            base_path = path("mix_base_{:02d}.csv".format(index))
            cand_path = path("mix_cand_{:02d}.csv".format(index))
            _write_synthetic_csv(
                base_path,
                _synthetic_ab_rows([level], 1.0, case_scales={"case_a": 1.0}),
                _SYNTH_AB_COLUMNS)
            _write_synthetic_csv(
                cand_path,
                _synthetic_ab_rows([level], 1.0,
                                   case_scales={"case_a": scale, "case_b": 1.0}),
                _SYNTH_AB_COLUMNS)
            mixed_base.append(base_path)
            mixed_cand.append(cand_path)
        mixed_argv = ["--metric", "median_ms", "--bootstrap", "2000", "--seed", "3",
                      "--require-cases", "case_a,case_b"]
        for item in mixed_base:
            mixed_argv += ["--baseline-run", item]
        for item in mixed_cand:
            mixed_argv += ["--candidate-run", item]
        code, output = run_captured(mode_ab, mixed_argv)
        case_a_line = [line for line in output.splitlines()
                       if line.startswith("case_a") and "0.9500" in line]
        check("the per-case estimate is the median of the paired ratios (0.9500), not "
              "a ratio of the medians (0.9909)",
              bool(case_a_line), case_a_line[:1])

        # (d) route verdicts: the correct bound passes where the min()-of-times bound
        #     would fail, a real shortfall still fails, and every one of the new
        #     requirements (paired run count, frozen reference, selected route, serial
        #     schedule, GPU timestamp for 8.4) really blocks a PASS.
        def make_route(staged_ms: float, reference_ms: float, d2h_ms: float = 10.0,
                       write_ms: float = 30.0, serial: bool = False,
                       serial_ms: float = 40.0, gpu: bool = True,
                       schedule_requested: Optional[str] = None,
                       **overrides):
            """Factory of one route recording's kwargs (one run index)."""
            def factory(index: int) -> Dict[str, object]:
                kwargs: Dict[str, object] = dict(
                    staged_ms=(serial_ms if serial else staged_ms) + 0.5 * float(index),
                    reference_ms=reference_ms + 0.5 * float(index),
                    d2h_ms=d2h_ms, write_ms=write_ms, serial_ms=serial_ms,
                    serial=serial, gpu_timestamp=gpu,
                    schedule_requested=schedule_requested)
                kwargs.update(overrides)
                return kwargs
            return factory

        def route_files(prefix: str, count: int, factory) -> List[str]:
            items: List[str] = []
            for index in range(count):
                rows = _synthetic_route_rows(**factory(index))
                item = path("{}_{:02d}.csv".format(prefix, index))
                _write_synthetic_csv(item, list(rows.values()), _SYNTH_ROUTE_COLUMNS)
                items.append(item)
            return items

        def route_argv(staged: Sequence[str], serial: Sequence[str]) -> List[str]:
            argv = ["--mode", "route"]
            for item in staged:
                argv += ["--run", item]
            for item in serial:
                argv += ["--serial-run", item]
            return argv

        good_staged = route_files("route_staged", ROUTE_MIN_RUNS,
                                  make_route(25.0, 26.0))
        good_serial = route_files("route_serial", ROUTE_MIN_RUNS,
                                  make_route(25.0, 26.0, serial=True))
        code, output = run_captured(mode_route, route_argv(good_staged, good_serial))
        check("a complete 10+10 route set passes 8.3 / 8.4a / 8.4b", code == 0,
              [line for line in output.splitlines() if "VERDICT" in line][:1])
        check("the route report names the slower component bound",
              "slower component" in output, "")

        # A missing serial baseline can never be a PASS (it used to be skipped).
        code, output = run_captured(mode_route, route_argv(good_staged, []))
        check("a missing serial baseline is NOT ESTABLISHED (exit 2)",
              code == 2 and "NOT ESTABLISHED" in output, "exit {}".format(code))

        # Fewer than ROUTE_MIN_RUNS paired runs cannot decide a noisy pipeline.
        short_staged = route_files("route_short_staged", 2, make_route(25.0, 26.0))
        short_serial = route_files("route_short_serial", 2,
                                   make_route(25.0, 26.0, serial=True))
        code, output = run_captured(mode_route, route_argv(short_staged, short_serial))
        check("fewer than {} paired route runs is NOT ESTABLISHED (exit 2)".format(
                  ROUTE_MIN_RUNS),
              code == 2 and "paired runs" in output, "exit {}".format(code))

        # 8.3 is a throughput ratio and stands on its own; 8.4 (real overlap) needs a
        # GPU timestamp, so the overall verdict must stay NOT ESTABLISHED.
        no_gpu_staged = route_files("route_nogpu_staged", ROUTE_MIN_RUNS,
                                    make_route(25.0, 26.0, gpu=False))
        no_gpu_serial = route_files("route_nogpu_serial", ROUTE_MIN_RUNS,
                                    make_route(25.0, 26.0, serial=True, gpu=False))
        code, output = run_captured(mode_route,
                                    route_argv(no_gpu_staged, no_gpu_serial))
        check("8.3 still reports pass without a GPU timestamp, the overall verdict does "
              "not (exit 2)",
              code == 2 and "8.3 staged vs tuned reference" in output and
              "-> pass" in output and "NOT ESTABLISHED" in output,
              [line for line in output.splitlines() if "8.3" in line][:1] +
              [line for line in output.splitlines() if "VERDICT" in line][:1])

        # A rewritten/weakened reference must be refused, not just noted.
        weak_ref_staged = route_files("route_weakref", ROUTE_MIN_RUNS,
                                      make_route(25.0, 26.0,
                                                 reference_id="ref-ring-v1"))
        code, output = run_captured(mode_route, route_argv(weak_ref_staged, good_serial))
        check("a reference row that is not {} is refused (exit 2)".format(
                  ROUTE_FROZEN_REFERENCE),
              code == 2 and "ref-ring-v1" in output, "exit {}".format(code))

        # The *selected* route is what proves the file route; a request alone is not.
        wrong_route_staged = route_files("route_wrongroute", ROUTE_MIN_RUNS,
                                         make_route(25.0, 26.0,
                                                    selected_route="Legacy"))
        code, output = run_captured(mode_route,
                                    route_argv(wrong_route_staged, good_serial))
        check("a staged row whose selected route is not the requested one is refused "
              "(exit 2)",
              code == 2 and "file_report_selected_download_mode" in output,
              "exit {}".format(code))

        # A serial-labelled staged side would make the 8.4a speed-up meaningless.
        serial_staged = route_files("route_serialstaged", ROUTE_MIN_RUNS,
                                    make_route(25.0, 26.0,
                                               schedule_requested="serial"))
        code, output = run_captured(mode_route, route_argv(serial_staged, good_serial))
        check("a staged side recorded with --schedule serial is refused (exit 2)",
              code == 2 and "serial measurement" in output, "exit {}".format(code))

        # A serial side the backend never reported as serial is not the baseline.
        fake_serial = route_files("route_fakeserial", ROUTE_MIN_RUNS,
                                  make_route(25.0, 26.0, serial=True,
                                             schedule_effective="not-reported"))
        code, output = run_captured(mode_route, route_argv(good_staged, fake_serial))
        check("a serial side without a reported serial schedule is refused (exit 2)",
              code == 2 and "schedule_effective" in output, "exit {}".format(code))

        slow_staged = route_files("route_slow_staged", ROUTE_MIN_RUNS,
                                  make_route(50.0, 26.0))
        code, output = run_captured(mode_route, route_argv(slow_staged, good_serial))
        check("8.4b fails when the pipeline is slower than the 0.70x bound",
              code == 1, "exit {}".format(code))

        # (e) legacy-baseline path: an undeclared archive is refused, a fully declared
        #     one is a real gate.
        legacy_cases = list(UPLOAD20)
        archive_runs: List[str] = []
        legacy_candidates: List[str] = []
        for index in range(10):
            level = 10.0 + float(index)
            archive = path("pre07_{:02d}.csv".format(index))
            _write_synthetic_csv(
                archive,
                [{"backend": "synthetic", "case": name,
                  "median_ms": "{:.6f}".format(level), "verified": "true"}
                 for name in legacy_cases],
                ("backend", "case", "median_ms", "verified"))
            candidate = path("legacy_cand_{:02d}.csv".format(index))
            _write_synthetic_csv(
                candidate,
                [{"backend": "synthetic", "case": name, "direction": "upload",
                  "median_ms": "{:.6f}".format(0.95 * level),
                  "gate_eligible": "true", "rounds_timed": "5", "warmup_rounds": "1",
                  "build": "release", "verify_enabled": "true",
                  "cold_first_enabled": "false", "trace_stages": "false",
                  "schedule_requested": "default", "req_large_mb": "256",
                  "req_frag_count": "1024"}
                 for name in legacy_cases],
                _SYNTH_AB_COLUMNS)
            archive_runs.append(archive)
            legacy_candidates.append(candidate)
        legacy_argv = ["--metric", "median_ms", "--bootstrap", "2000", "--seed", "5"]
        for item in archive_runs:
            legacy_argv += ["--baseline-run", item]
        for item in legacy_candidates:
            legacy_argv += ["--candidate-run", item]
        code, _ = run_captured(mode_ab, legacy_argv + ["--legacy-baseline"])
        check("a pre-07 archive without --legacy-assume-gate-eligible is refused (exit 2)",
              code == 2, "exit {}".format(code))
        partial = legacy_argv + ["--legacy-baseline", "--legacy-assume-gate-eligible",
                                 "--legacy-case-set", "upload20", "--legacy-rounds", "5",
                                 "--legacy-warmup", "1", "--legacy-build", "release",
                                 "--legacy-large-mb", "256",
                                 "--legacy-frag-count", "1024"]
        code, output = run_captured(mode_ab, partial)
        check("a partially declared pre-07 archive is refused (exit 2)", code == 2,
              "exit {}".format(code))
        check("the refusal names the undeclared columns",
              "is not declared and the archive does not carry it" in output, "")
        declared_columns = {
            "cache_mode_requested": "warm",
            "req_staging_mb": "64",
            "req_small_files": "256",
            "req_strict_count": "128",
            "req_download_staging_mb": "0",
            "req_download_queue_capacity": "0",
            "req_chunk_kb": "0",
            "req_ring_slots": "0",
            "req_io_threads": "default",
            "req_growth_quantum_mb": "0",
            "req_append_count": "4",
            "batch_mode": "off",
            "flush": "false",
            "delay_io_us": "off",
            "req_case_filter": "all",
            # Both are mandatory *run-level* declarations of a phase-07 comparison:
            # a pre-07 archive never had a cold-first submission and never recorded a
            # stage trace, so a like-for-like historical A/B states both here.
            # A pre-07 archive never ran the cold-first submission, so the
            # like-for-like record is `false` on both sides (the candidate is recorded
            # with `--no-cold-first`).
            "cold_first_enabled": "false",
            "trace_stages": "false",
            # A pre-07 archive has no run-level schedule; a historical A/B is a default
            # (pipelined) schedule on both sides.
            "schedule_requested": "default",
            # Per-row columns of the *reference*: declared here so the declaration path
            # is exercised, but never treated as run-level equality (the candidate's
            # backend rows carry 0).
            "reference_slots": "4",
            "reference_chunk_bytes": "16777216",
        }
        complete = list(partial)
        for column, value in sorted(declared_columns.items()):
            complete += ["--legacy-column", "{}={}".format(column, value)]
        code, output = run_captured(mode_ab, complete)
        check("a fully declared pre-07 archive against extended-layout candidates passes",
              code == 0, "exit {}".format(code))
        check("the report states that the legacy eligibility is operator-asserted",
              "operator-asserted" in output, "")
        check("the declared legacy configuration is reported",
              "legacy declaration" in output, "")
        # A `--no-verify` candidate can never inherit the archive's `verify_enabled`:
        # the derivation must not override what the recording says.
        noverify_rows = [{"backend": "synthetic", "case": name, "direction": "upload",
                          "median_ms": "{:.6f}".format(0.95 * 10.0),
                          "gate_eligible": "true", "rounds_timed": "5",
                          "warmup_rounds": "1", "build": "release",
                          "verify_enabled": "false", "cold_first_enabled": "false",
                          "trace_stages": "false", "schedule_requested": "default",
                          "req_large_mb": "256", "req_frag_count": "1024"}
                         for name in legacy_cases]
        noverify_csv = path("legacy_cand_noverify.csv")
        _write_synthetic_csv(noverify_csv, noverify_rows, _SYNTH_AB_COLUMNS)
        noverify_argv = list(complete)
        noverify_argv[noverify_argv.index("--candidate-run") + 1] = noverify_csv
        code, output = run_captured(mode_ab, noverify_argv)
        check("a --no-verify candidate cannot inherit the archive's verify_enabled",
              code == 2 and "verify_enabled" in output, "exit {}".format(code))

        # A declaration that contradicts the archive is refused instead of overriding it.
        conflict = list(complete)
        conflict[conflict.index("--legacy-rounds") + 1] = "7"
        code, output = run_captured(mode_ab, conflict)
        check("a declaration that contradicts the candidate recording is refused",
              code == 2 and "but the candidate recording says" in output,
              "exit {}".format(code))
        # The same declaration works as a sidecar manifest, and an unknown key in it is
        # an error (a typo may not silently drop a declaration).
        manifest = path("legacy.json")
        with open(manifest, "w", encoding="utf-8") as handle:
            json.dump({"rounds": 5, "warmup": 1, "build": "release", "large_mb": 256,
                       "frag_count": 1024, "case_set": "upload20",
                       "columns": {column: value for column, value
                                   in declared_columns.items()}}, handle)
        manifest_argv = ["--metric", "median_ms", "--bootstrap", "2000", "--seed", "5",
                         "--legacy-manifest", manifest,
                         "--legacy-assume-gate-eligible"]
        for item in archive_runs:
            manifest_argv += ["--baseline-run", item]
        for item in legacy_candidates:
            manifest_argv += ["--candidate-run", item]
        code, output = run_captured(mode_ab, manifest_argv)
        check("a sidecar manifest declares the same archive (exit 0)", code == 0,
              "exit {}".format(code))
        with open(manifest, "w", encoding="utf-8") as handle:
            json.dump({"rounds": 5, "typo_key": 1}, handle)
        code, _ = run_captured(mode_ab, ["--legacy-manifest", manifest,
                                         "--legacy-assume-gate-eligible",
                                         "--baseline-run", archive_runs[0],
                                         "--candidate-run", legacy_candidates[0]])
        check("an unknown manifest key is refused (exit 1)", code == 1,
              "exit {}".format(code))

        # (f) the historical two-positional form stays a descriptive report.
        positional = [baseline_csvs[0], candidate_csvs[0]]
        code, output = run_captured(lambda _namespace: main(positional), [])
        check("the positional two-file form stays descriptive and exits 0",
              code == 0 and "DESCRIPTIVE ONLY" in output, "exit {}".format(code))

        # (g) the benchmark's own budget verdict is honoured even if a row claims
        #     `gate_eligible = true` next to it (defence in depth), and two recordings
        #     with different declared maxima are not comparable.
        budget_columns = _SYNTH_AB_COLUMNS + ("budget_ok",) + BUDGET_CONFIG_COLUMNS
        budget_rows = _synthetic_ab_rows([10.0], 0.90)
        for row in budget_rows:
            row["budget_ok"] = "true"
            for index, column in enumerate(BUDGET_CONFIG_COLUMNS):
                row[column] = str(1000 + index)
        budget_baselines: List[str] = []
        for index in range(10):
            item = path("budget_base_{:02d}.csv".format(index))
            _write_synthetic_csv(item, budget_rows, budget_columns)
            budget_baselines.append(item)
        flagged = [dict(row) for row in budget_rows]
        flagged[0] = dict(flagged[0], budget_ok="false")
        flagged_csv = path("budget_cand_flagged.csv")
        _write_synthetic_csv(flagged_csv, flagged, budget_columns)
        drifted = [dict(row) for row in budget_rows]
        drifted[0] = dict(drifted[0], budget_workers_effective="64")
        drifted_csv = path("budget_cand_drifted.csv")
        _write_synthetic_csv(drifted_csv, drifted, budget_columns)
        budget_argv = ["--metric", "median_ms", "--bootstrap", "500", "--seed", "1",
                       "--require-cases", "case_a,case_b"]
        for item in budget_baselines:
            budget_argv += ["--baseline-run", item]
        for item in budget_baselines:
            budget_argv += ["--candidate-run", item]
        flagged_argv = list(budget_argv)
        flagged_argv[flagged_argv.index("--candidate-run") + 1] = flagged_csv
        code, output = run_captured(mode_ab, flagged_argv)
        check("a row with budget_ok = false is excluded and blocks the gate (exit 2)",
              code == 2 and "budget_ok" in output, "exit {}".format(code))
        check("the report shows the declared resource maxima",
              "declared budgets" in output and "budget declaration" in output, "")
        drifted_argv = list(budget_argv)
        drifted_argv[drifted_argv.index("--candidate-run") + 1] = drifted_csv
        code, output = run_captured(mode_ab, drifted_argv)
        check("a different declared maximum makes the pair incomparable (exit 2)",
              code == 2 and "budget configuration mismatch" in output,
              "exit {}".format(code))

        # (h) a gate needs the explicit fixed case set: a geomean over whatever cases
        #     the inputs happen to share is not the plan's fixed-set gate.
        implicit_argv = ["--metric", "median_ms", "--bootstrap", "500", "--seed", "1"]
        for item in baseline_csvs:
            implicit_argv += ["--baseline-run", item]
        for item in candidate_csvs:
            implicit_argv += ["--candidate-run", item]
        code, output = run_captured(mode_ab, implicit_argv)
        check("a gate without --require-case-set/--require-cases is refused (exit 2)",
              code == 2 and "fixed case set" in output, "exit {}".format(code))

        # (i) MDD larger than the regression threshold: a 5% regression is then
        #     indistinguishable from noise, so "no regression found" is NOT a pass.
        noisy_base: List[str] = []
        noisy_cand: List[str] = []
        for index in range(MIN_RUNS):
            level = 20.0
            base_item = path("noisy_base_{:02d}.csv".format(index))
            _write_synthetic_csv(
                base_item, _synthetic_ab_rows([level], 1.0), _SYNTH_AB_COLUMNS)
            # One case alternates 0.80x / 1.20x: the median stays 1.00 and the
            # bootstrap interval is ~[0.81, 1.19], i.e. MDD ~19 % > 5 %.
            scale = 0.80 if index % 2 == 0 else 1.20
            cand_item = path("noisy_cand_{:02d}.csv".format(index))
            _write_synthetic_csv(
                cand_item,
                _synthetic_ab_rows([level], 1.0,
                                   case_scales={"case_a": scale, "case_b": 1.0}),
                _SYNTH_AB_COLUMNS)
            noisy_base.append(base_item)
            noisy_cand.append(cand_item)
        noisy_argv = ["--metric", "median_ms", "--bootstrap", "2000", "--seed", "7",
                      "--require-cases", "case_a,case_b"]
        for item in noisy_base:
            noisy_argv += ["--baseline-run", item]
        for item in noisy_cand:
            noisy_argv += ["--candidate-run", item]
        code, output = run_captured(mode_ab, noisy_argv)
        check("an MDD above the regression threshold is NOT ESTABLISHED (exit 2, no "
              "PASS)",
              code == 2 and "minimum detectable difference" in output and
              "geomean gate        : pass" not in output,
              "exit {} / {}".format(code,
                                    [line for line in output.splitlines()
                                     if "MDD" in line or "geomean gate" in line][:2]))

        # (j) a different backend is not the phase-07 A/B.
        other_backend = [dict(row, backend="other-backend")
                         for row in _synthetic_ab_rows([10.0], 0.90)]
        other_backend_csv = path("backend_cand.csv")
        _write_synthetic_csv(other_backend_csv, other_backend, _SYNTH_AB_COLUMNS)
        backend_argv = list(budget_argv)
        backend_argv[backend_argv.index("--candidate-run") + 1] = other_backend_csv
        code, output = run_captured(mode_ab, backend_argv)
        check("a different `backend` makes the pair incomparable (exit 2)",
              code == 2 and "configuration mismatch in `backend`" in output,
              "exit {}".format(code))

        # (k) the machine/driver/filesystem labels are compared when stated.
        other_machine = [dict(row, machine="another-box")
                         for row in _synthetic_ab_rows([10.0], 0.90)]
        other_machine_csv = path("machine_cand.csv")
        _write_synthetic_csv(other_machine_csv, other_machine, _SYNTH_AB_COLUMNS)
        machine_argv = list(budget_argv)
        machine_argv[machine_argv.index("--candidate-run") + 1] = other_machine_csv
        code, output = run_captured(mode_ab, machine_argv)
        check("a different `machine` label makes the pair incomparable (exit 2)",
              code == 2 and "machine mismatch" in output, "exit {}".format(code))

        # (l) a malformed row (more fields than the header) is a clean error, not a
        #     traceback from a later `value.strip()`.
        malformed = path("malformed.csv")
        with open(malformed, "w", newline="", encoding="utf-8") as handle:
            handle.write("backend,case,median_ms,verified\n")
            handle.write("synthetic,case_a,10.0,true,unexpected-extra-field\n")
        code, output = run_captured(
            lambda _namespace: main(["--metric", "median_ms", malformed, malformed]), [])
        check("a row with more fields than the header is refused cleanly",
              code == 1 and "more than the header" in output,
              "exit {} / {}".format(code, output.strip()[:80]))

        # (m) the nearest-rank percentile is `ceil(q*N)-1`, in Python as in C++.
        ascending = [float(value) for value in range(1, 21)]
        check("p95 of 20 samples is the 19th value (ceil(0.95*20)-1 = index 18)",
              _percentile(ascending, 0.95) == 19.0,
              "got {}".format(_percentile(ascending, 0.95)))
        check("p99 of 20 samples is the maximum (index 19)",
              _percentile(ascending, 0.99) == 20.0,
              "got {}".format(_percentile(ascending, 0.99)))
        hundred = [float(value) for value in range(1, 101)]
        check("p99 of 100 samples is the 99th value (index 98)",
              _percentile(hundred, 0.99) == 99.0,
              "got {}".format(_percentile(hundred, 0.99)))

    failed = [item for item in checks if not item[1]]
    for name, passed, detail in checks:
        print("[{}] {}".format("PASS" if passed else "FAIL", name))
        if not passed and detail:
            print("       {}".format(detail))
    print("")
    if failed:
        print("SELF-TEST FAILED: {} of {} check(s) did not hold.".format(
            len(failed), len(checks)))
        return 1
    print("SELF-TEST PASSED: {} check(s).".format(len(checks)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Noise-controlled paired A/B comparison of repeated "
                    "benchmark_dstorage CSV recordings.")
    parser.add_argument("baseline", nargs="?", default="",
                        help="single-run descriptive mode: baseline CSV")
    parser.add_argument("candidate", nargs="?", default="",
                        help="single-run descriptive mode: candidate CSV")
    parser.add_argument("--mode", choices=("ab", "route"), default="ab",
                        help="ab (default) = repeated paired comparison; "
                             "route = same-route acceptance report (8.3/8.4)")
    parser.add_argument("--baseline-run", action="append", default=[],
                        metavar="CSV", help="baseline round (repeatable, >=10 for a gate)")
    parser.add_argument("--candidate-run", action="append", default=[],
                        metavar="CSV", help="candidate round (repeatable, paired by index)")
    parser.add_argument("--run", action="append", default=[], metavar="CSV",
                        help="route mode: staged/pipelined run (repeatable)")
    parser.add_argument("--serial-run", action="append", default=[], metavar="CSV",
                        help="route mode: --schedule serial run (repeatable)")
    parser.add_argument("--metric", default="median_ms",
                        help="column compared per case (default: median_ms)")
    parser.add_argument("--bootstrap", type=int, default=20000,
                        help="bootstrap resamples of run indices (default: 20000)")
    parser.add_argument("--seed", type=int, default=0,
                        help="bootstrap RNG seed (default: 0)")
    parser.add_argument("--investigate-pct", type=float, default=3.0,
                        help="report a change worse than this as investigate "
                             "(default: 3.0)")
    parser.add_argument("--regression-pct", type=float, default=5.0,
                        help="per-case/geomean regression gate in percent (default: 5.0)")
    parser.add_argument("--require-cases", default="",
                        help="comma separated exact case names of the fixed set")
    parser.add_argument("--require-case-set", default="",
                        choices=("", "none", "upload20", "download", "upload20+download"),
                        help="declared fixed case set (mandatory for a gate; an "
                             "unrestricted report must use --descriptive)")
    parser.add_argument("--include-reference", action="store_true",
                        help="include download-reference rows (excluded by default)")
    parser.add_argument("--allow-config-diff", default="",
                        help="comma separated run-level columns allowed to differ "
                             "between the two sides (default: empty - a gate compares "
                             "every configuration column; route mode handles the "
                             "schedule explicitly)")
    parser.add_argument("--descriptive", action="store_true",
                        help="force the descriptive single-run report even with "
                             ">=10 run pairs (no CI/MDD/gate)")
    parser.add_argument("--allow-unverified-budgets", action="store_true",
                        help="allow an A/B report when only resource geometry is unverified; "
                             "the resource gate stays NOT ESTABLISHED and violations still fail")
    parser.add_argument("--no-fail", action="store_true",
                        help="report a regression but keep exit code 0")
    parser.add_argument("--csv", default="", help="write the paired table to this CSV")
    parser.add_argument("--quiet", action="store_true", help="only print summary lines")
    # route-mode thresholds
    parser.add_argument("--staged-case", default="dl_file_fixed_whole")
    parser.add_argument("--reference-case", default="ref_pinned_ring_whole")
    parser.add_argument("--d2h-case", default="ref_d2h_only_whole")
    parser.add_argument("--write-case", default="ref_async_write_whole")
    parser.add_argument("--staged-pct", type=float, default=5.0,
                        help="8.3 limit of the staged row over the tuned reference")
    parser.add_argument("--serial-speedup", type=float, default=1.25,
                        help="8.4a required pipelined-over-serial speed-up")
    parser.add_argument("--component-floor", type=float, default=0.70,
                        help="8.4b required fraction of the slower component "
                             "(max(d2h, write-only) time)")
    parser.add_argument("--route-file-io", default="host-staged",
                        help="download file route the staged run must have recorded "
                             "*and* reported as selected (default: host-staged; empty "
                             "disables the check)")
    parser.add_argument("--reference-id", default=ROUTE_FROZEN_REFERENCE,
                        help="the frozen reference id the staged rows must carry "
                             "(default: {})".format(ROUTE_FROZEN_REFERENCE))
    # ---- archived pre-07 baselines (opt-in, fully declared) ----------------
    parser.add_argument("--legacy-baseline", action="store_true",
                        help="the --baseline-run files are archived pre-07 (15/51-column) "
                             "recordings; their run-level configuration must be declared")
    parser.add_argument("--legacy-manifest", default="", metavar="JSON",
                        help="sidecar manifest with the archived recording's run-level "
                             "configuration (see the module docstring)")
    parser.add_argument("--legacy-case-set", default="",
                        choices=("", "upload20", "download", "upload20+download"),
                        help="fixed case set the archive contains (mandatory for "
                             "--legacy-baseline)")
    parser.add_argument("--legacy-rounds", type=int, default=None, metavar="N",
                        help="timed rounds the archive was recorded with")
    parser.add_argument("--legacy-warmup", type=int, default=None, metavar="N",
                        help="warmup rounds the archive was recorded with")
    parser.add_argument("--legacy-build", default=None, metavar="B",
                        help="build mode the archive was recorded with")
    parser.add_argument("--legacy-large-mb", type=int, default=None, metavar="N",
                        help="--large-mb the archive was recorded with")
    parser.add_argument("--legacy-frag-count", type=int, default=None, metavar="N",
                        help="--frag-count the archive was recorded with")
    parser.add_argument("--legacy-small-files", type=int, default=None, metavar="N",
                        help="--small-files the archive was recorded with")
    parser.add_argument("--legacy-strict-count", type=int, default=None, metavar="N",
                        help="--strict-count the archive was recorded with")
    parser.add_argument("--legacy-column", action="append", default=[], metavar="NAME=VALUE",
                        help="declare any other run-level column of the archive "
                             "(repeatable; NAME is a MUST_MATCH column or a short name)")
    parser.add_argument("--legacy-assume-gate-eligible", action="store_true",
                        help="assert that the archived rows are usable as a baseline "
                             "(a pre-07 CSV has no gate_eligible column)")
    parser.add_argument("--self-test", action="store_true", dest="self_test",
                        help="run the synthetic self-tests (route bound, paired "
                             "bootstrap, end-to-end verdicts) and exit")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return mode_self_test(args)
    # The historical two-positional-argument form is *descriptive only*.
    if args.baseline and args.candidate and not args.baseline_run and not args.candidate_run:
        if args.mode != "ab":
            raise SystemExit("positional CSVs are only valid in --mode ab")
        args.baseline_run = [args.baseline]
        args.candidate_run = [args.candidate]
        args.descriptive = True
        print("single run per side: DESCRIPTIVE report (a case-bootstrap of one "
              "recording per side is not a gate)\n")
    if args.mode == "route":
        return mode_route(args)
    return mode_ab(args)


if __name__ == "__main__":
    sys.exit(main())