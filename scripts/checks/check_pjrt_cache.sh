#!/usr/bin/env bash
# Exercise the installer offline using the real, pinned inputs in a prepared DIR.
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "usage: $0 DIR (from ./scripts/pjrt/build_native.sh)" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
inputs=$(cd -- "$1" && pwd -P)
export PJRT_FIXTURE="$inputs"
export XDG_CACHE_HOME="$work/user cache"
export PATH="$work:$PATH"
cat > "$work/curl" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
while (( $# )); do
    case $1 in
        https://*) name=${1##*/} ;;
        -o) shift; dst=$1 ;;
    esac
    shift
done
echo "$name" >> "$XDG_CACHE_HOME/downloads"
cp -- "$PJRT_FIXTURE/$name" "$dst"
SH
chmod +x "$work/curl"

# A bad first response must not poison the cache or publish a local plugin.
archive=pjrt_cpu_linux_amd64.tar.gz
mkdir "$work/broken"
echo damaged > "$work/broken/$archive"
if PJRT_FIXTURE="$work/broken" "$root/scripts/pjrt/pjrt_artifacts.sh" --cpu "$work/first" 2>"$work/error"; then
    echo "Accepted invalid download" >&2
    exit 1
fi
grep -q SHA256 "$work/error"
test ! -e "$work/first/pjrt_cpu.so"
: > "$XDG_CACHE_HOME/downloads"

# Both installers start cold. Only one should fetch any given digest.
"$root/scripts/pjrt/build_native.sh" "$work/first" &
first=$!
"$root/scripts/pjrt/build_native.sh" "$work/second" &
second=$!
wait "$first"
wait "$second"
test "$(cat "$XDG_CACHE_HOME/downloads")" = "$archive"
for dir in "$work/first" "$work/second"; do
    cmp "$PJRT_FIXTURE/$archive" "$dir/$archive"
    cmp "$PJRT_FIXTURE/pjrt_cpu.so" "$dir/pjrt_cpu.so"
    test ! -e "$dir/pjrt_c_api.h"
    test ! -e "$dir/liberythro_pjrt.so"
done

# No more downloads available. Modifying one checkout must leave the cache intact.
echo damaged > "$work/first/$archive"
if "$root/scripts/pjrt/pjrt_artifacts.sh" --cpu "$work/first" 2>"$work/error"; then
    echo "Accepted damaged local CPU archive" >&2
    exit 1
fi
grep -q SHA256 "$work/error"
export PJRT_FIXTURE="$work/missing"
plugin=$("$root/scripts/pjrt/pjrt_artifacts.sh" --cpu "$work/third")
cmp "$plugin" "$work/second/pjrt_cpu.so"
cached=("$XDG_CACHE_HOME"/erythro/pjrt/*/"$archive")
echo damaged > "${cached[0]}"
if "$root/scripts/pjrt/pjrt_artifacts.sh" --cpu "$work/rejected" 2>"$work/error"; then
    echo "Accepted damaged shared archive" >&2
    exit 1
fi
grep -q SHA256 "$work/error"
test ! -e "$work/rejected/$archive"
"$root/scripts/pjrt/pjrt_artifacts.sh" --cpu "$work/second" >/dev/null

# Regeneration has an independent, optional download.
export PJRT_FIXTURE="$inputs"
if [[ -f $inputs/pjrt_c_api.h ]]; then
    "$root/scripts/pjrt/pjrt_artifacts.sh" --header "$work/header"
    "$root/scripts/pjrt/pjrt_artifacts.sh" --check-header "$work/header"
    test ! -e "$work/header/pjrt_cpu.so"
    echo damaged > "$work/header/pjrt_c_api.h"
    if "$root/scripts/pjrt/pjrt_artifacts.sh" --check-header "$work/header" 2>"$work/error"; then
        echo "Accepted damaged header" >&2
        exit 1
    fi
    grep -q SHA256 "$work/error"
fi

# CUDA can install into its own empty directory.
if compgen -G "$PJRT_FIXTURE/jax_cuda13_pjrt-*.whl" >/dev/null; then
    "$root/scripts/pjrt/install_cuda.sh" "$work/gpu"
    export PJRT_FIXTURE="$work/missing"
    "$root/scripts/pjrt/install_cuda.sh" "$work/second"
    cmp "$work/gpu/pjrt_cuda.so" "$work/second/pjrt_cuda.so"
    echo damaged > "$work/second/pjrt_cuda.so"
    if "$root/scripts/pjrt/install_cuda.sh" --check "$work/second" 2>"$work/error"; then
        echo "Accepted damaged installed GPU plugin" >&2
        exit 1
    fi
    grep -q "plugin differs" "$work/error"
fi
echo "PJRT installer checks passed"
