#!/usr/bin/env python3
"""Sync LuisaGroup's forked submodules with their official upstream repositories via `gh`.

Supported targets (all of them by default; pass keys to update a subset):
  In root (`LuisaCompute`):
    spdlog         -> src/ext/spdlog              (LuisaGroup/spdlog)
    EASTL          -> src/ext/EASTL               (LuisaGroup/EASTL)
    reproc         -> src/ext/reproc              (LuisaGroup/reproc)
    marl           -> src/ext/marl                (LuisaGroup/marl)
    glslang        -> src/ext/glslang             (LuisaGroup/glslang)
    SPIRV-Tools    -> src/ext/SPIRV-Tools         (LuisaGroup/SPIRV-Tools)
  In EASTL:
    mimalloc       -> src/ext/EASTL/packages/mimalloc (LuisaGroup/mimalloc, branch dev3)

How it works:
  1. Uses `gh repo view` to find each fork's official parent repository and default branch.
     The branch to track comes from (highest priority first):
       `--branch NAME=BRANCH` override > `.gitmodules` `branch =` entry > fork default branch.
     (For example mimalloc tracks `dev3` from EASTL's `.gitmodules`, even though
     microsoft/mimalloc's default branch is `main3`.)
  2. Compares the fork branch with `<upstream_owner>:<branch>` via `gh api .../compare`.
     If the fork is already up to date (`behind_by == 0`), no remote merge is needed.
  3. Otherwise performs a server-side three-way merge through GitHub's merge API via
     `gh api -X POST repos/<fork>/merges` (`base` = fork branch, `head` = exact upstream commit SHA).
     Why not `gh repo sync`? `gh repo sync` calls GitHub's `merge-upstream` endpoint, which
     pulls the upstream's *default* branch (wrong for mimalloc's `dev3`), and on divergence
     either asks for `--force` (which hard-resets the fork branch and destroys fork-only
     commits) or fails with a generic non-fast-forward error. The `merges` endpoint always
     merges the exact upstream branch commit into the fork branch while preserving fork
     commits, and atomically leaves the fork branch untouched on conflict (HTTP 409).
  4. For targets whose remote branch sync succeeded, updates the local submodule checkout
     to `origin/<branch>` using non-destructive git operations (fetch + `merge --ff-only`,
     never resetting local commits and refusing to touch tracked uncommitted edits).
     Local updates are skipped for targets whose remote sync failed.

Failures (including merge conflicts and dirty/diverged local checkouts) never abort the
batch: every target is attempted, and all reasons are collected and printed together in
the final report at the end of the script. Exit code is 0 iff all targets succeeded.

Parent repositories' submodule gitlink pointers are left unstaged/uncommitted; a hint is
printed at the end showing which gitlinks changed locally.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Target:
    key: str               # short CLI name (e.g. "EASTL", "mimalloc")
    path: Path             # path relative to LuisaCompute root
    parent_repo: Path      # containing repo relative to root ("." or "src/ext/EASTL")
    rel_path_in_parent: str  # path used by `git add` inside parent_repo
    gitmodules_name: str   # submodule section name inside parent_repo/.gitmodules


TARGETS: tuple[Target, ...] = (
    Target("spdlog", Path("src/ext/spdlog"), Path("."), "src/ext/spdlog", "src/ext/spdlog"),
    Target("EASTL", Path("src/ext/EASTL"), Path("."), "src/ext/EASTL", "src/ext/EASTL"),
    Target("reproc", Path("src/ext/reproc"), Path("."), "src/ext/reproc", "src/ext/reproc"),
    Target("marl", Path("src/ext/marl"), Path("."), "src/ext/marl", "src/ext/marl"),
    Target("glslang", Path("src/ext/glslang"), Path("."), "src/ext/glslang", "src/ext/glslang"),
    Target("SPIRV-Tools", Path("src/ext/SPIRV-Tools"), Path("."), "src/ext/SPIRV-Tools", "src/ext/SPIRV-Tools"),
    Target("mimalloc", Path("src/ext/EASTL/packages/mimalloc"), Path("src/ext/EASTL"),
           "packages/mimalloc", "packages/mimalloc"),
)


@dataclass
class CommandResult:
    args: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


Runner = Callable[[list[str], Path | None, int], CommandResult]


def run_command(args: list[str], cwd: Path | None = None, timeout: int = 600) -> CommandResult:
    """Run a command without shell, decoding UTF-8 safely (MSVC/git output on Windows)."""
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return CommandResult(args=args, returncode=proc.returncode,
                             stdout=proc.stdout or "", stderr=proc.stderr or "")
    except subprocess.TimeoutExpired:
        return CommandResult(args=args, returncode=-1,
                             stderr=f"command timed out after {timeout}s: {' '.join(args[:3])}")
    except OSError as exc:
        return CommandResult(args=args, returncode=-1, stderr=f"failed to run {args[0]}: {exc}")


@dataclass
class TargetPlan:
    target: Target
    fork: str = ""             # e.g. "LuisaGroup/spdlog"
    upstream: str = ""         # e.g. "gabime/spdlog"
    branch: str = ""
    upstream_sha: str = ""
    fork_sha: str = ""
    ahead_by: int = 0          # fork commits not in upstream
    behind_by: int = 0         # upstream commits not in fork
    compare_status: str = ""


@dataclass
class Failure:
    stage: str                 # "prepare", "remote sync", "local update"
    reasons: list[str]


@dataclass
class SyncResult:
    target: Target
    plan: TargetPlan | None = None
    failures: list[Failure] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    remote_ok: bool = True
    local_ok: bool = True
    local_head_before: str = ""
    local_head_after: str = ""
    remote_new_sha: str = ""

    @property
    def ok(self) -> bool:
        return self.remote_ok and self.local_ok and not self.failures


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def parse_github_full_name(url: str) -> str | None:
    """Extract 'owner/repo' from an HTTPS or SSH GitHub URL."""
    m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?\s*$", url.strip())
    return f"{m.group(1)}/{m.group(2)}" if m else None


def read_gitmodules_entries(gitmodules: Path, runner: Runner, timeout: int) -> dict[str, dict[str, str]]:
    """Read .gitmodules entries keyed by submodule `path` using `git config`."""
    proc = runner(
        ["git", "config", "--file", str(gitmodules), "--get-regexp", r"^submodule\..*\."],
        None, timeout,
    )
    if not proc.ok and proc.returncode != 1:  # 1 = no matches
        return {}
    raw: dict[str, dict[str, str]] = {}
    for line in proc.stdout.splitlines():
        key, _, value = line.partition(" ")
        parts = key.split(".")
        if len(parts) >= 3:
            raw.setdefault(parts[1], {})[parts[-1]] = value
    return {fields["path"]: fields for fields in raw.values()
            if "path" in fields}


# ---------------------------------------------------------------------------
# Failure reason formatting
# ---------------------------------------------------------------------------

def _clean_gh_error(proc: CommandResult) -> list[str]:
    text = "\n".join(part for part in (proc.stderr.strip(), proc.stdout.strip()) if part)
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("[rtk]"):
            lines.append(line)
    return lines or [f"command exited with code {proc.returncode} (no output)"]


def describe_remote_failure(plan: TargetPlan, proc: CommandResult) -> list[str]:
    raw_lines = _clean_gh_error(proc)
    joined = "\n".join(raw_lines)
    lower = joined.lower()
    m = re.search(r"HTTP (\d{3})", joined)
    status = int(m.group(1)) if m else None

    reasons: list[str] = []
    if status == 409 or "merge conflict" in lower:
        reasons.append(
            f"Merge conflict between fork branch '{plan.branch}' and official branch "
            f"'{plan.upstream}@{plan.branch}' ({plan.upstream_sha[:12]})."
        )
    elif status in (401, 403) or "authentication" in lower:
        reasons.append("GitHub authentication or permission failure while merging upstream.")
        if "workflow" in lower:
            reasons.append("Hint: upstream changes touch workflow files; run `gh auth refresh -s workflow`.")
    elif status == 422:
        reasons.append("GitHub rejected the merge request (HTTP 422).")
    elif proc.returncode == -1:
        reasons.append("Remote sync command failed or timed out before completion.")
    else:
        reasons.append(f"Remote merge failed (exit code {proc.returncode}).")

    reasons.append(f"GitHub response: {' | '.join(raw_lines)}")
    reasons.append(
        f"Divergence: fork branch is ahead by {plan.ahead_by} commit(s) and behind "
        f"upstream by {plan.behind_by} commit(s)."
    )
    if status == 409 or "merge conflict" in lower:
        reasons.append(
            f"Manual resolution needed: merge '{plan.upstream}' branch '{plan.branch}' into "
            f"fork branch '{plan.branch}', resolve conflicts, and push."
        )
    return reasons


# ---------------------------------------------------------------------------
# Updater
# ---------------------------------------------------------------------------

class SubmoduleUpdater:
    def __init__(
        self,
        repo_root: Path = PROJECT_ROOT,
        jobs: int = 4,
        remote_only: bool = False,
        dry_run: bool = False,
        timeout: int = 600,
        runner: Runner | None = None,
        branch_overrides: dict[str, str] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.jobs = max(1, jobs)
        self.remote_only = remote_only
        self.dry_run = dry_run
        self.timeout = timeout
        self.runner = runner or run_command
        self.branch_overrides = {k.lower(): v for k, v in (branch_overrides or {}).items()}
        self._print_lock = threading.Lock()
        self.gitmodules_cache: dict[Path, dict[str, dict[str, str]]] = {}

    # -- low-level helpers -------------------------------------------------

    def _git(self, cwd: Path, args: list[str]) -> CommandResult:
        return self.runner(["git", *args], cwd, self.timeout)

    def _gh(self, args: list[str]) -> CommandResult:
        return self.runner(["gh", *args], self.repo_root, self.timeout)

    def _gitmodules_fields(self, target: Target) -> dict[str, str]:
        gm_path = (self.repo_root / target.parent_repo / ".gitmodules").resolve()
        if gm_path not in self.gitmodules_cache:
            self.gitmodules_cache[gm_path] = read_gitmodules_entries(gm_path, self.runner, self.timeout)
        return self.gitmodules_cache[gm_path].get(target.gitmodules_name, {})

    def _emit(self, lines: list[str]) -> None:
        with self._print_lock:
            print("\n".join(lines), flush=True)

    def _is_initialized_repo(self, sm_path: Path) -> bool:
        proc = self._git(sm_path, ["rev-parse", "--show-toplevel"]) if sm_path.exists() else None
        if proc is None or not proc.ok:
            return False
        try:
            return Path(proc.stdout.strip()).resolve() == sm_path.resolve()
        except OSError:
            return False

    # -- step 1: metadata & comparison -------------------------------------

    def prepare(self, target: Target) -> SyncResult:
        result = SyncResult(target)
        fields = self._gitmodules_fields(target)
        sm_path = self.repo_root / target.path

        url = fields.get("url", "")
        if self._is_initialized_repo(sm_path):
            remote = self._git(sm_path, ["remote", "get-url", "origin"])
            if remote.ok and remote.stdout.strip():
                url = remote.stdout.strip()
        fork_from_url = parse_github_full_name(url) if url else None
        if not fork_from_url:
            result.remote_ok = False
            result.failures.append(Failure("prepare", [
                f"Could not determine GitHub fork URL from origin remote / .gitmodules (got '{url or 'none'}')."
            ]))
            return result

        view = self._gh(["repo", "view", fork_from_url, "--json",
                         "nameWithOwner,defaultBranchRef,parent"])
        if not view.ok:
            result.remote_ok = False
            result.failures.append(Failure("prepare", [
                f"`gh repo view {fork_from_url}` failed: {' | '.join(_clean_gh_error(view))}"
            ]))
            return result
        try:
            info = json.loads(view.stdout)
            fork_full = info["nameWithOwner"]
            default_branch = info["defaultBranchRef"]["name"]
            parent = info.get("parent")
        except (ValueError, KeyError, TypeError) as exc:
            result.remote_ok = False
            result.failures.append(Failure("prepare", [f"Unexpected `gh repo view` JSON for {fork_from_url}: {exc}"]))
            return result

        if not parent or not parent.get("owner") or not parent.get("name"):
            result.remote_ok = False
            result.failures.append(Failure("prepare", [
                f"{fork_full} is not a GitHub fork with a parent repository; cannot find official upstream."
            ]))
            return result
        upstream_full = f"{parent['owner']['login']}/{parent['name']}"

        branch = (self.branch_overrides.get(target.key.lower())
                  or fields.get("branch")
                  or default_branch)
        plan = TargetPlan(target=target, fork=fork_full, upstream=upstream_full, branch=branch)

        branch_path = quote(branch, safe="/")
        up_ref = self._gh(["api", f"repos/{upstream_full}/git/ref/heads/{branch_path}", "--jq", ".object.sha"])
        if not up_ref.ok or not up_ref.stdout.strip():
            up_def = self._gh(["repo", "view", upstream_full, "--json", "defaultBranchRef",
                               "--jq", ".defaultBranchRef.name"])
            up_default = up_def.stdout.strip() if up_def.ok else "unknown"
            result.plan = plan
            result.remote_ok = False
            result.failures.append(Failure("prepare", [
                f"Branch '{branch}' was not found on official upstream {upstream_full} "
                f"(upstream default branch is '{up_default}').",
                "Pass `--branch <name>=<branch>` to select a valid tracking branch explicitly.",
            ]))
            return result
        plan.upstream_sha = up_ref.stdout.strip()

        fork_ref = self._gh(["api", f"repos/{fork_full}/git/ref/heads/{branch_path}", "--jq", ".object.sha"])
        if not fork_ref.ok or not fork_ref.stdout.strip():
            result.plan = plan
            result.remote_ok = False
            result.failures.append(Failure("prepare", [
                f"Branch '{branch}' was not found on fork {fork_full}: {' | '.join(_clean_gh_error(fork_ref))}"
            ]))
            return result
        plan.fork_sha = fork_ref.stdout.strip()

        upstream_owner = upstream_full.split("/", 1)[0]
        base = f"{upstream_owner}:{quote(branch, safe='')}"
        head = quote(branch, safe="")
        cmp = self._gh(["api", f"repos/{fork_full}/compare/{base}...{head}"])
        if not cmp.ok:
            result.plan = plan
            result.remote_ok = False
            result.failures.append(Failure("prepare", [
                f"Failed to compare fork '{branch}' against upstream '{upstream_full}:{branch}': "
                f"{' | '.join(_clean_gh_error(cmp))}"
            ]))
            return result
        try:
            data = json.loads(cmp.stdout)
            plan.ahead_by = int(data.get("ahead_by", 0))
            plan.behind_by = int(data.get("behind_by", 0))
            plan.compare_status = str(data.get("status", ""))
        except (ValueError, TypeError) as exc:
            result.plan = plan
            result.remote_ok = False
            result.failures.append(Failure("prepare", [f"Unexpected compare JSON: {exc}"]))
            return result

        result.plan = plan
        return result

    # -- step 2: remote merge on GitHub via gh -----------------------------

    def sync_remote(self, result: SyncResult) -> None:
        plan = result.plan
        assert plan is not None
        lines = [
            f"[{plan.target.key}] {plan.fork}:{plan.branch} <- {plan.upstream}:{plan.branch}",
            f"  path={plan.target.path} fork_sha={plan.fork_sha[:12]} upstream_sha={plan.upstream_sha[:12]}",
            f"  compare: {plan.compare_status} (fork ahead {plan.ahead_by}, behind {plan.behind_by})",
        ]
        if plan.behind_by == 0:
            result.remote_new_sha = plan.fork_sha
            lines.append("  [OK] remote fork branch already contains upstream tip; nothing to merge")
            self._emit(lines)
            return

        msg = f"Merge {plan.upstream} branch '{plan.branch}' into {plan.fork} branch '{plan.branch}'"
        merge_cmd = ["api", "-X", "POST", f"repos/{plan.fork}/merges",
                     "-f", f"base={plan.branch}", "-f", f"head={plan.upstream_sha}",
                     "-f", f"commit_message={msg}"]
        if self.dry_run:
            lines.append(f"  [DRY-RUN] would run: gh {' '.join(merge_cmd[:4])} ...")
            result.remote_new_sha = plan.fork_sha
            self._emit(lines)
            return

        proc = self._gh(merge_cmd)
        if not proc.ok:
            result.remote_ok = False
            result.failures.append(Failure("remote sync", describe_remote_failure(plan, proc)))
            lines.append("  [FAIL] remote merge failed (see final report for details)")
            self._emit(lines)
            return

        new_sha = ""
        if proc.stdout.strip():
            try:
                new_sha = str(json.loads(proc.stdout).get("sha") or "")
            except ValueError:
                new_sha = ""
        if not new_sha:
            ref = self._gh(["api", f"repos/{plan.fork}/git/ref/heads/{quote(plan.branch, safe='/')}",
                            "--jq", ".object.sha"])
            new_sha = ref.stdout.strip() if ref.ok and ref.stdout.strip() else plan.fork_sha
        result.remote_new_sha = new_sha
        lines.append(f"  [OK] merged upstream on GitHub: {plan.fork_sha[:12]} -> {new_sha[:12]}")
        self._emit(lines)

    # -- step 3: local submodule checkout update ---------------------------

    def update_local(self, result: SyncResult) -> None:
        plan = result.plan
        assert plan is not None
        sm_path = self.repo_root / plan.target.path
        if not self._is_initialized_repo(sm_path):
            result.local_ok = False
            result.failures.append(Failure("local update", [
                f"Local submodule repository is not initialized at {plan.target.path}; "
                f"run `git submodule update --init {plan.target.path.as_posix()}` first "
                "(or pass --remote-only).",
            ]))
            self._emit([f"[{plan.target.key}] [FAIL] local checkout: uninitialized submodule (see final report)"])
            return

        # Ignore nested submodule gitlink dirtiness (e.g. EASTL's packages/mimalloc).
        unstaged = self._git(sm_path, ["diff", "--quiet", "--ignore-submodules=all"])
        staged = self._git(sm_path, ["diff", "--cached", "--quiet", "--ignore-submodules=all"])
        if unstaged.returncode == 1 or staged.returncode == 1:
            result.local_ok = False
            result.failures.append(Failure("local update", [
                f"Local repository at {plan.target.path} has uncommitted or staged changes in tracked files.",
                "Commit or stash them before running this script (submodule gitlink changes are ignored).",
            ]))
            self._emit([f"[{plan.target.key}] [FAIL] local checkout: dirty working tree (see final report)"])
            return

        before = self._git(sm_path, ["rev-parse", "--short", "HEAD"])
        result.local_head_before = before.stdout.strip() if before.ok else "unknown"

        if self.dry_run:
            self._emit([f"[{plan.target.key}] [DRY-RUN] would update local checkout to origin/{plan.branch}"])
            result.local_head_after = result.local_head_before
            return

        fetch = self._git(sm_path, ["fetch", "origin",
                                    f"+refs/heads/{plan.branch}:refs/remotes/origin/{plan.branch}"])
        if not fetch.ok:
            result.local_ok = False
            result.failures.append(Failure("local update", [
                f"`git fetch origin` failed: {' | '.join(_clean_gh_error(fetch))}"
            ]))
            self._emit([f"[{plan.target.key}] [FAIL] local fetch failed (see final report)"])
            return

        cur = self._git(sm_path, ["rev-parse", "--abbrev-ref", "HEAD"])
        cur_branch = cur.stdout.strip() if cur.ok else ""
        steps: list[list[str]] = []
        if cur_branch != plan.branch:
            exists = self._git(sm_path, ["show-ref", "--verify", "--quiet", f"refs/heads/{plan.branch}"])
            if exists.returncode == 0:
                steps.append(["checkout", plan.branch])
                steps.append(["merge", "--ff-only", f"origin/{plan.branch}"])
            else:
                steps.append(["checkout", "-b", plan.branch, "--track", f"origin/{plan.branch}"])
        else:
            steps.append(["merge", "--ff-only", f"origin/{plan.branch}"])

        for step in steps:
            p = self._git(sm_path, step)
            if not p.ok:
                result.local_ok = False
                result.failures.append(Failure("local update", [
                    f"`git {' '.join(step)}` failed in {plan.target.path}: {' | '.join(_clean_gh_error(p))}"
                ]))
                self._emit([f"[{plan.target.key}] [FAIL] local checkout update failed (see final report)"])
                return

        after = self._git(sm_path, ["rev-parse", "--short", "HEAD"])
        result.local_head_after = after.stdout.strip() if after.ok else "unknown"
        self._emit([f"[{plan.target.key}] [OK] local checkout updated: "
                    f"{result.local_head_before} -> {result.local_head_after}"])

    # -- orchestration -----------------------------------------------------

    def run(self, targets: list[Target]) -> list[SyncResult]:
        results: dict[str, SyncResult] = {}
        # Populate .gitmodules caches before spawning worker threads.
        for t in targets:
            self._gitmodules_fields(t)

        # Phase 1: resolve metadata in parallel.
        with ThreadPoolExecutor(max_workers=self.jobs, thread_name_prefix="meta") as pool:
            for res in pool.map(self.prepare, targets):
                results[res.target.key] = res

        # Phase 2: remote merges in parallel (independent GitHub API calls).
        to_sync = [results[t.key] for t in targets]
        with ThreadPoolExecutor(max_workers=self.jobs, thread_name_prefix="sync") as pool:
            list(pool.map(self.sync_remote, to_sync))

        # Phase 3: update local checkouts for successful remote syncs.
        # Root-level submodules first, then nested ones (e.g. mimalloc inside EASTL).
        if not self.remote_only:
            ready = [r for r in to_sync if r.remote_ok and r.failures == []]
            root_ready = [r for r in ready if r.plan and r.plan.target.parent_repo == Path(".")]
            nested_ready = [r for r in ready if r.plan and r.plan.target.parent_repo != Path(".")]
            with ThreadPoolExecutor(max_workers=self.jobs, thread_name_prefix="local") as pool:
                list(pool.map(self.update_local, root_ready))
            for r in nested_ready:
                self.update_local(r)

        return [results[t.key] for t in targets]


# ---------------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------------

def format_summary(results: list[SyncResult], dry_run: bool = False, remote_only: bool = False) -> str:
    out: list[str] = []
    line = "=" * 76
    out.append(line)
    title = "SUBMODULE SYNC FINAL REPORT"
    if dry_run:
        title += " (DRY RUN)"
    out.append(title)
    out.append(line)

    ok_results = [r for r in results if r.ok]
    failed_results = [r for r in results if not r.ok]
    out.append(f"Succeeded: {len(ok_results)}/{len(results)}    Failed: {len(failed_results)}/{len(results)}")

    if ok_results:
        out.append("")
        out.append("[OK] Succeeded targets:")
        for r in ok_results:
            p = r.plan
            if p is None:
                out.append(f"  [OK] {r.target.key}")
                continue
            remote_desc = ("would merge upstream" if dry_run and p.behind_by > 0 else
                           "already up to date" if p.behind_by == 0 else
                           f"remote updated to {r.remote_new_sha[:12]}")
            if dry_run or remote_only:
                local_desc = " (remote only)" if remote_only and not dry_run else ""
            else:
                local_desc = f", local {r.local_head_before}->{r.local_head_after}" if r.local_head_after else ""
            out.append(f"  [OK] {p.target.key:<12} {p.fork}:{p.branch} <- {p.upstream}:{p.branch}: "
                       f"{remote_desc}{local_desc}")

    if failed_results:
        out.append("")
        out.append("[FAIL] Failed targets and reasons:")
        for r in failed_results:
            p = r.plan
            header = f"  - {r.target.key} ({r.target.path.as_posix()})"
            if p:
                header += f" [{p.fork}:{p.branch} <- {p.upstream}:{p.branch}]"
            out.append(header)
            for failure in r.failures:
                out.append(f"      [{failure.stage}]")
                for reason in failure.reasons:
                    out.append(f"        {reason}")

    # Report parent gitlink pointers that moved locally (never auto-committed).
    moved_by_parent: dict[str, list[str]] = {}
    for r in results:
        if (r.ok and r.plan and r.local_head_after and r.local_head_before
                and r.local_head_after != r.local_head_before):
            parent_str = r.plan.target.parent_repo.as_posix()
            moved_by_parent.setdefault(parent_str, []).append(r.plan.target.rel_path_in_parent)
    if moved_by_parent and not dry_run:
        out.append("")
        out.append("[INFO] Local submodule commits changed; parent gitlink pointers were left unstaged.")
        out.append("       To stage them (after reviewing `git submodule status`), run:")
        for parent_str, paths in moved_by_parent.items():
            prefix = "" if parent_str == "." else f"-C {parent_str} "
            out.append(f"         git {prefix}add {' '.join(paths)}")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def select_targets(names: list[str]) -> tuple[list[Target], list[str]]:
    if not names:
        return list(TARGETS), []
    lookup = {t.key.lower(): t for t in TARGETS}
    lookup.update({t.path.as_posix().lower(): t for t in TARGETS})
    chosen: list[Target] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for name in names:
        t = lookup.get(name.lower())
        if t is None:
            unknown.append(name)
        elif t.key not in seen:
            seen.add(t.key)
            chosen.append(t)
    # Preserve canonical ordering when all are selected via defaults; custom order otherwise.
    return chosen, unknown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Batch-sync LuisaGroup forked submodules from official upstream via gh.",
        epilog="Examples:\n"
               "  python scripts/update_luisa_submodules.py\n"
               "  python scripts/update_luisa_submodules.py spdlog mimalloc\n"
               "  python scripts/update_luisa_submodules.py --dry-run\n"
               "  python scripts/update_luisa_submodules.py --branch mimalloc=dev3 --remote-only\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("names", nargs="*",
                    help="Submodule keys to update (default: all supported). Keys: "
                         + ", ".join(t.key for t in TARGETS))
    ap.add_argument("--repo", type=Path, default=PROJECT_ROOT,
                    help="LuisaCompute repository root (default: parent of scripts/)")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="parallel workers (default: 4)")
    ap.add_argument("--branch", action="append", default=[], metavar="NAME=BRANCH",
                    help="Override tracking branch for a submodule key (repeatable)")
    ap.add_argument("--remote-only", action="store_true",
                    help="Only sync remote forks on GitHub; do not touch local submodule checkouts")
    ap.add_argument("--dry-run", action="store_true",
                    help="Resolve and compare via gh, but do not merge remotely or modify local repos")
    ap.add_argument("--timeout", type=int, default=600, help="Per-command timeout in seconds (default: 600)")
    args = ap.parse_args(argv)

    targets, unknown = select_targets(args.names)
    if unknown:
        print(f"[ERROR] Unknown submodule name(s): {', '.join(unknown)}. "
              f"Supported: {', '.join(t.key for t in TARGETS)}", file=sys.stderr)
        return 2

    branch_overrides: dict[str, str] = {}
    valid_keys = {t.key.lower() for t in TARGETS}
    for item in args.branch:
        name, sep, branch = item.partition("=")
        if not sep or not name or not branch or name.lower() not in valid_keys:
            print(f"[ERROR] Invalid --branch value '{item}'; expected NAME=BRANCH with NAME in "
                  f"{', '.join(t.key for t in TARGETS)}", file=sys.stderr)
            return 2
        branch_overrides[name.lower()] = branch

    for tool in ("gh", "git"):
        if shutil.which(tool) is None:
            print(f"[ERROR] Required tool '{tool}' was not found on PATH.", file=sys.stderr)
            return 2

    # Preflight authentication once (gh also honors GH_TOKEN / GITHUB_TOKEN env vars).
    auth = run_command(["gh", "auth", "status"], args.repo.resolve(), 60)
    if not auth.ok:
        print(f"[ERROR] `gh auth status` failed; please run `gh auth login` first:\n"
              f"{(auth.stderr or auth.stdout).strip()}", file=sys.stderr)
        return 2

    print(f"[INFO] Syncing {len(targets)} submodule(s) via gh (remote_only={args.remote_only}, "
          f"dry_run={args.dry_run}, jobs={max(1, args.jobs)}).\n", flush=True)

    updater = SubmoduleUpdater(
        repo_root=args.repo,
        jobs=args.jobs,
        remote_only=args.remote_only,
        dry_run=args.dry_run,
        timeout=args.timeout,
        branch_overrides=branch_overrides,
    )
    results = updater.run(targets)
    print("\n" + format_summary(results, dry_run=args.dry_run, remote_only=args.remote_only))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
