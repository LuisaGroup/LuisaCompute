---
name: git
description: Show uncommitted changes and commit history via git. Use when: (1) inspecting what changed in a file before committing, (2) checking diff of tracked/new/deleted files, (3) reviewing a specific commit's changes, (4) listing files changed in a commit.
---

# Git

Use native, non-interactive git commands to inspect changes. Run them from the
repository root and keep path lists explicit so unrelated user work stays out
of a commit. In an interactive terminal prefix `--no-pager`
(`git --no-pager show <commit>`); piped output is never paged.

## Inspect working-tree changes

```bash
git status --short
git diff --check
git diff --stat
git diff -- <tracked-file> [tracked-file ...]
git diff --no-index -- /dev/null <new-untracked-file>
```

Before committing, inspect every intended tracked file and every intended new
file. Do not stage unrelated untracked files merely because they appear in
`git status`.

Non-zero exit codes are data, not failures: `git diff --check` exits 2 when it
finds whitespace errors, and `git diff --no-index` exits 1 when the two sides
differ (0 when identical).

19 vendored libraries under `src/ext/` are git submodules: 18 sit directly at
`src/ext/<name>` and one is nested at `src/ext/stb/stb` (inside the ordinary
tracked directory `src/ext/stb/`; the remaining `src/ext/` entries are ordinary
tracked files/dirs). In `git status --short`, submodule codes differ by state:
` M` = unstaged new commit (HEAD differs from index gitlink), ` m` = dirty
tracked content, ` ?` = untracked content, `M ` = staged gitlink pointer
change. Read a pointer or dirty-content change with
`git diff --ignore-submodules=none -- src/ext/<name>` (scope the nested one to
`src/ext/stb/stb`), hide these entries with
`git diff --ignore-submodules=all`, list them with `git submodule status`, and
never stage a `src/ext/*` gitlink unless updating it is the task.

## Inspect commits

```bash
git show --stat --oneline <commit>
git show --format=fuller --find-renames <commit> -- <path> [path ...]
git diff "<commit>^" <commit> -- <path> [path ...]
```

(Quote `"<commit>^"` / `"<commit>^1"` or use `<commit>~1` — Windows `cmd.exe`
strips an unquoted `^`, silently turning `HEAD^ HEAD` into `HEAD HEAD` and
breaking `HEAD^1`.)
For a root commit, use `git show <commit>` because `<commit>^` does not exist.
Use `git diff --name-status "<commit>^" <commit>` (or
`git show --name-status --format= <commit>`) when only a commit's changed-file
inventory is needed; bare `git diff --name-status` inspects the working tree.

For a merge commit, plain `git show` prints only the combined diff (files that
differ from *every* parent), which usually looks nearly empty. Count parents with
`git rev-list --parents -n1 <commit>`, then read per-parent changes with
`git show -m --stat --oneline <commit>` or first-parent changes with
`git diff --stat "<commit>^1" <commit> -- <path>`.

## SDK package metadata

`scripts/update_sha256.py` and `scripts/sdks.cmake` have been removed (along
with `LUISA_COMPUTE_DX_SDK`, `LUISA_COMPUTE_VK_SDK_DOWNLOAD_URL`, and
`LUISA_COMPUTE_VK_SDK_SHA256`). SDK archive names now live solely in
`scripts/find_sdk.lua` (`dx_sdk.name` and `vk_sdk.name`, with no pinned SHA256
file — local zip hashes are used only for extraction caching). Update them
either by editing `scripts/find_sdk.lua` directly or via
`python scripts/pack_dxsdk.py <dxc_source_dir>`, which builds/packages into
`SDKs/`, uploads, and rewrites both entries in `scripts/find_sdk.lua`.
