#!/usr/bin/env bash
# Git for Windows on hosted runners may lack Info-ZIP. The Vulkan SDK
# setup action only uses unzip to unpack its Ninja release archive.
set -euo pipefail
if command -v unzip >/dev/null 2>&1; then
    exit 0
fi
command -v cmake >/dev/null
temp_dir="$(cygpath -au "$RUNNER_TEMP")"
shim_dir="$(mktemp -d "$temp_dir/luisa-vulkan-unzip.XXXXXX")"
cat > "$shim_dir/unzip" <<'SHIM'
#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 || $1 != -d ]]; then
    echo "Vulkan SDK unzip fallback expects: unzip -d DEST ARCHIVE.zip" >&2
    exit 2
fi
archive="$(cd -- "$(dirname -- "$3")" && pwd)/$(basename -- "$3")"
mkdir -p -- "$2"
cd -- "$2"
cmake -E tar xf "$archive"
SHIM
chmod +x "$shim_dir/unzip"
# GitHub expects a native Windows path in GITHUB_PATH.
cygpath -aw "$shim_dir" >> "$(cygpath -au "$GITHUB_PATH")"
