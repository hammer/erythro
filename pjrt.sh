#!/usr/bin/env bash
# Discover only plugins in the trusted directory supplied by the caller.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$root/pjrt_cache.sh"
source "$root/cuda_runtime.sh"

usage() {
    echo "usage: $0 list DIR
       $0 install DIR cpu|cuda|rocm|tpu [FILE SHA256]
       $0 run DIR auto|cpu|cuda|rocm|tpu train|compare RECIPE" >&2
    exit 2
}

# Inspect the binary before publishing it. PJRT validates ABI and platform when
# creating the client, since the wheel name alone cannot establish either.
install_plugin() {
    local kind=$1 file=${2:-} digest=${3:-} url input member payload
    if [[ $# == 3 ]]; then
        [[ $digest =~ ^[0-9a-f]{64}$ && -f $file ]] || usage
        file=$(realpath -e -- "$file")
    fi
    cd -- "$directory"
    stage_pjrt_install
    if [[ $# == 3 ]]; then
        input="$stage/input"
        cp --reflink=auto -- "$file" "$input"
        verify_pjrt_file "$input" "$digest" "$file"
    else
        case $kind in
            rocm)
                digest=336e7a08bd146122e91dfd046d8cf94a5f1dd6bd07fa74da67546c6869b8f373
                url=https://files.pythonhosted.org/packages/2a/07/d25a1820436b5a10eb39258b678c1060e4eca86b5fd8bb8de02ab51e36d7/jax_rocm7_pjrt-0.12.2-py3-none-manylinux_2_27_x86_64.whl
                ;;
            tpu)
                digest=78729acd20070c9fa7dbfd2fd74e74cdbf9ffc711fe34e4ab33a79d0a6bba2b6
                url=https://files.pythonhosted.org/packages/6c/88/dad9a4dc154a110eb9cd66a308224b77cf18ce0e43bb07c96f7d0535bc9b/libtpu-0.0.55-cp312-cp312-manylinux_2_31_x86_64.whl
                ;;
        esac
        file=${url##*/}
        fetch_pjrt_file "$file" "$digest" "$url"
        input=$file
    fi
    if [[ $file == *.whl ]]; then
        case $kind in
            cuda) payload=xla_cuda_plugin.so ;;
            rocm) payload=xla_rocm_plugin.so ;;
            tpu) payload=libtpu.so ;;
            *) echo "Supply a CPU shared library directly." >&2; exit 1 ;;
        esac
        member=$(unzip -Z1 "$input" | awk -F/ -v name="$payload" '$NF == name {print}')
        if [[ ! $member =~ ^[a-zA-Z0-9_./+-]+$ ]]; then
            echo "Expected exactly one $payload in $file" >&2
            exit 1
        fi
        unzip -p "$input" "$member" > "$stage/plugin"
    else
        mv -T -- "$input" "$stage/plugin"
    fi
    if ! readelf -W --dyn-syms "$stage/plugin" |
        awk '$4 == "FUNC" && $7 != "UND" && $8 ~ /^GetPjrtApi(@|$)/ {found=1} END {exit !found}'; then
        echo "Expected a PJRT shared library exporting GetPjrtApi. Install binutils for readelf." >&2
        exit 1
    fi
    mv -fT -- "$stage/plugin" "pjrt_$kind.so"
}

# Auto is conservative. Explicit requests go to the real driver even when a
# container hides the device nodes used for discovery.
visible() {
    case $1 in
        cpu) return 0 ;;
        cuda)
            case ${CUDA_VISIBLE_DEVICES-unset} in ''|-1) return 1 ;; esac
            case ${NVIDIA_VISIBLE_DEVICES-unset} in ''|none|void) return 1 ;; esac
            compgen -G '/dev/nvidia[0-9]*' >/dev/null ||
                { command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep '^GPU ' >/dev/null; }
            ;;
        rocm)
            case ${ROCR_VISIBLE_DEVICES-unset}:${HIP_VISIBLE_DEVICES-unset} in
                :*|*:|-1:*|*:-1) return 1 ;;
            esac
            [[ -e /dev/kfd ]]
            ;;
        tpu)
            case ${TPU_VISIBLE_CHIPS-unset} in ''|-1) return 1 ;; esac
            compgen -G '/dev/accel[0-9]*' >/dev/null ||
                compgen -G '/dev/accel/accel[0-9]*' >/dev/null
            ;;
    esac
}

[[ $# -ge 2 && -n $2 ]] || usage
if [[ $1 == install && $# == 3 ]]; then
    case $3 in
        cpu) exec "$root/build_native.sh" "$2" ;;
        cuda) exec "$root/install_cuda.sh" "$2" ;;
    esac
fi
directory=$(realpath -e -- "$2")
if [[ ! -f "$directory/liberythro_pjrt.so" ]]; then
    echo "Missing PJRT adapter. Run ./build_native.sh DIR first." >&2
    exit 1
fi
case $1 in
    list) [[ $# == 2 ]] || usage ;;
    run) [[ $# == 5 && ( $4 == train || $4 == compare ) ]] || usage ;;
    install) [[ $# == 3 || $# == 5 ]] || usage ;;
    *) usage ;;
esac
backend=${3:-auto}
case $backend in
    auto) [[ $1 != install ]] || usage ;;
    cpu|cuda|rocm|tpu) ;;
    *) usage ;;
esac
if [[ $1 == install ]]; then
    install_plugin "${@:3}"
    exit
fi

if [[ $backend == auto ]]; then
    candidates=()
    for kind in cuda rocm tpu cpu; do
        plugin="$directory/pjrt_$kind.so"
        [[ -f $plugin ]] || continue
        state=unavailable
        if visible "$kind"; then
            state=visible
            if [[ $kind != cpu || ${#candidates[@]} == 0 ]]; then candidates+=("$kind"); fi
        fi
        if [[ $1 == list ]]; then printf '%s\t%s\t%s\n' "$kind" "$state" "$plugin"; fi
    done
    if [[ $1 == list ]]; then exit 0; fi
    if [[ ${#candidates[@]} != 1 ]]; then
        echo "Auto found ${#candidates[@]} choices. Inspect '$0 list $directory' and specify a backend." >&2
        exit 1
    fi
    backend=${candidates[0]}
fi
if [[ ! -f "$directory/pjrt_$backend.so" ]]; then
    echo "Missing $backend plugin in $directory. Run '$0 list $directory' to inspect the installation." >&2
    exit 1
fi
if [[ $backend == cuda ]]; then activate_cuda_runtime "$directory"; fi
if [[ ! -x "$root/rill/run" ]]; then
    echo "Build the trainer with blood build rill.main --release -o rill/run" >&2
    exit 1
fi
command=$4
if [[ $backend != cpu ]]; then command="$4-$backend"; fi
echo "Using $backend PJRT from $directory" >&2
exec "$root/rill/run" "$command" "$directory" "$5"
