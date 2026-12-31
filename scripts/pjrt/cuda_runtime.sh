# Sourced by the installer and Hemax launcher. The runtime is optional and local
# to the PJRT installation. Its libraries never enter the system loader cache.
check_cuda_path() {
    if [[ $1 =~ [[:space:]:] ]]; then
        echo "Use a CUDA runtime directory without whitespace or colons for XLA and the dynamic loader." >&2
        exit 1
    fi
}

install_cuda_runtime() {
    local lock=$1 digest name checksum url wheel path
    digest=$(sha256sum < "$lock")
    name="cuda-runtime-${digest%% *}"
    if [[ -d "$name" ]]; then
        (cd "$name" && sha256sum --quiet -c SHA256SUMS)
    else
        mkdir "$stage/runtime"
        while read -r checksum url; do
            [[ -z $checksum || $checksum == '#'* ]] && continue
            [[ $checksum =~ ^[a-f0-9]{64}$ && $url == https://files.pythonhosted.org/packages/*/*.whl ]] || {
                echo "Invalid CUDA lock entry in $lock" >&2
                exit 1
            }
            wheel=${url##*/}
            echo "Staging $wheel" >&2
            if [[ -e "$wheel" ]]; then
                verify_pjrt_file "$wheel" "$checksum"
                path=$wheel
            else
                stage_pjrt_download "$wheel" "$checksum" "$url"
                path="$stage/$wheel"
            fi
            # Preserve NVIDIA's wheel layout, including license notices and relative RPATHs.
            unzip -oq "$path" -d "$stage/runtime"
            if [[ $path == "$stage/$wheel" ]]; then rm -- "$path"; fi
        done < "$lock"
        cp -- "$lock" "$stage/runtime/cuda13.lock"
        (
            cd "$stage/runtime"
            test -x nvidia/cu13/bin/ptxas
            test -s nvidia/cu13/nvvm/libdevice/libdevice.10.bc
            test -s nvidia/cu13/lib/libcublas.so.13
            test -s nvidia/cudnn/lib/libcudnn.so.9
            test -s nvidia/nccl/lib/libnccl.so.2
            find . -type f ! -name SHA256SUMS -print0 | xargs -0 sha256sum > SHA256SUMS
        )
        mv -T -- "$stage/runtime" "$name"
    fi
    ln -s -- "$name" "$stage/cuda-runtime"
    mv -fT -- "$stage/cuda-runtime" cuda-runtime
}

activate_cuda_runtime() {
    local dir=$1 runtime nvidia toolkit
    if [[ ! -e "$dir/cuda-runtime" && ! -L "$dir/cuda-runtime" ]]; then return; fi
    runtime=$(realpath -e -- "$dir/cuda-runtime")
    nvidia="$runtime/nvidia"
    toolkit="$nvidia/cu13"
    check_cuda_path "$runtime"
    if [[ ${XLA_FLAGS:-} == *--xla_gpu_cuda_data_dir* ]]; then
        echo "Remove --xla_gpu_cuda_data_dir from XLA_FLAGS to use the bundled CUDA runtime." >&2
        exit 1
    fi
    export PATH="$toolkit/bin:$PATH"
    export LD_LIBRARY_PATH="$toolkit/lib:$nvidia/cudnn/lib:$nvidia/nccl/lib:$nvidia/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$toolkit"
}
