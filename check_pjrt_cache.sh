#!/usr/bin/env bash
# Exercise the installer offline using the real, pinned inputs in a prepared DIR.
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "usage: $0 DIR (from ./build_native.sh)" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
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

# A bad first response must not poison the cache or publish a local header.
mkdir "$work/broken"
echo damaged > "$work/broken/pjrt_c_api.h"
if PJRT_FIXTURE="$work/broken" "$root/pjrt_artifacts.sh" --cpu "$work/first" 2>"$work/error"; then
    echo "Accepted invalid download" >&2
    exit 1
fi
grep -q SHA256 "$work/error"
test ! -e "$work/first/pjrt_c_api.h"
: > "$XDG_CACHE_HOME/downloads"

# Both installers start cold. Only one should fetch any given digest.
"$root/build_native.sh" "$work/first" &
first=$!
"$root/build_native.sh" "$work/second" &
second=$!
wait "$first"
wait "$second"
archive=pjrt_cpu_linux_amd64.tar.gz
for file in pjrt_c_api.h "$archive"; do
    test "$(grep -Fxc "$file" "$XDG_CACHE_HOME/downloads")" = 1
    cmp "$PJRT_FIXTURE/$file" "$work/first/$file"
    cmp "$PJRT_FIXTURE/$file" "$work/second/$file"
done
cmp "$work/first/pjrt_cpu.so" "$work/second/pjrt_cpu.so"

# No more downloads available. Modifying one checkout must leave the cache intact.
echo damaged > "$work/first/pjrt_c_api.h"
if "$root/pjrt_artifacts.sh" --cpu "$work/first" 2>"$work/error"; then
    echo "Accepted damaged local header" >&2
    exit 1
fi
grep -q SHA256 "$work/error"
export PJRT_FIXTURE="$work/missing"
plugin=$("$root/pjrt_artifacts.sh" --cpu "$work/third")
cmp "$plugin" "$work/second/pjrt_cpu.so"
cached=("$XDG_CACHE_HOME"/erythro/pjrt/*/"$archive")
echo damaged > "${cached[0]}"
if "$root/pjrt_artifacts.sh" --cpu "$work/rejected" 2>"$work/error"; then
    echo "Accepted damaged shared archive" >&2
    exit 1
fi
grep -q SHA256 "$work/error"
test ! -e "$work/rejected/$archive"
"$root/pjrt_artifacts.sh" --cpu "$work/second" >/dev/null

# Exercise the GPU installer only when an offline wheel was supplied.
export PJRT_FIXTURE="$inputs"
if compgen -G "$PJRT_FIXTURE/jax_cuda13_pjrt-*.whl" >/dev/null; then
    "$root/install_cuda.sh" "$work/first"
    export PJRT_FIXTURE="$work/missing"
    "$root/install_cuda.sh" "$work/second"
    cmp "$work/first/pjrt_cuda.so" "$work/second/pjrt_cuda.so"
    echo damaged > "$work/second/pjrt_cuda.so"
    if "$root/install_cuda.sh" --check "$work/second" 2>"$work/error"; then
        echo "Accepted damaged installed GPU plugin" >&2
        exit 1
    fi
    grep -q "plugin differs" "$work/error"
fi
echo "PJRT installer checks passed"
