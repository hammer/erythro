# Shared by the CPU and GPU installers. Stage beside the destination so every
# publication is an atomic rename, even if the user cache is on another mount.
stage_pjrt_install() {
    command -v flock >/dev/null || {
        echo "Install flock (util-linux) to coordinate PJRT installers" >&2
        exit 1
    }
    exec 9<.
    flock 9
    stage=$(mktemp -d .pjrt-install.XXXXXXXX)
    trap 'rm -rf -- "$stage"' EXIT
}

verify_pjrt_file() {
    local digest
    digest=$(sha256sum < "$1")
    if [[ ${digest%% *} != "$2" ]]; then
        echo "Unexpected SHA256 for ${3:-$1}. Remove the corrupt file and retry." >&2
        exit 1
    fi
}

# Serialize only the download for this digest across separate installations.
# Copying instead of linking keeps a later local overwrite out of the cache.
stage_pjrt_download() (
    local file=$1 checksum=$2 url=$3
    local cache="$stage" base=${XDG_CACHE_HOME:-}
    if [[ $base != /* ]]; then base=${HOME:+$HOME/.cache}; fi
    if [[ -n "$base" ]]; then
        cache="$base/erythro/pjrt/$checksum"
        mkdir -p -- "$cache"
        exec 8>>"$cache/.lock"
        flock 8
    fi
    if [[ ! -e "$cache/$file" ]]; then
        local tmp
        tmp=$(mktemp -- "$cache/.download.XXXXXXXX")
        trap 'rm -f -- "$tmp"' EXIT
        curl -fsSL --retry 3 --proto '=https' "$url" -o "$tmp"
        verify_pjrt_file "$tmp" "$checksum" "$url"
        mv -fT -- "$tmp" "$cache/$file"
    fi
    if [[ "$cache" != "$stage" ]]; then
        cp --reflink=auto -- "$cache/$file" "$stage/$file"
        verify_pjrt_file "$stage/$file" "$checksum" "$cache/$file"
    fi
)

fetch_pjrt_file() {
    local file=$1 checksum=$2 url=$3
    if [[ -e "$file" ]]; then
        verify_pjrt_file "$file" "$checksum"
        return
    fi
    stage_pjrt_download "$file" "$checksum" "$url"
    mv -fT -- "$stage/$file" "$file"
}
