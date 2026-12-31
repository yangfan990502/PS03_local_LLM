#!/bin/bash
# Runs inside the image build. Downloads only the CUDA 13.2 compiler into
# /usr/local/cuda and points it at the runtime libraries already in the base image.
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY || true

PREFIX=/usr/local/cuda
PY_CUDA=/usr/local/lib/python3.12/dist-packages/nvidia/cu13

mkdir -p "$PREFIX/include" "$PREFIX/lib"

python3 - << 'PY'
import os
import json
import pathlib
import tarfile
import urllib.request

base = "https://developer.download.nvidia.cn/compute/cuda/redist/"
print("fetch redistrib_13.2.1.json", flush=True)
with urllib.request.urlopen(base + "redistrib_13.2.1.json", timeout=120) as resp:
    index = json.load(resp)

want = ["cuda_crt", "cuda_cudart", "cuda_cccl", "cuda_nvml_dev", "libnvfatbin", "libnvvm", "cuda_nvcc"]
tmpdir = pathlib.Path("/tmp/cuda-redist")
prefix = pathlib.Path("/usr/local/cuda")
tmpdir.mkdir(parents=True, exist_ok=True)

for key in want:
    rel = index[key]["linux-x86_64"]["relative_path"]
    dest = tmpdir / os.path.basename(rel)
    print(f"get {key}", flush=True)
    urllib.request.urlretrieve(base + rel, dest)
    extract_root = tmpdir / key
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest) as archive:
        archive.extractall(extract_root)
    tops = [path for path in extract_root.iterdir() if path.is_dir()]
    if len(tops) != 1:
        raise SystemExit(f"unexpected archive layout for {key}: {list(extract_root.iterdir())}")
    os.system(f"cp -a {tops[0]}/. {prefix}/")
PY

ln -sfn lib "$PREFIX/lib64"
printf 'CUDA Version 13.2.1\n' > "$PREFIX/version.txt"

# Runtime headers (cuBLAS and the CUDA driver API) shipped with the base image.
cp -an "$PY_CUDA/include/." "$PREFIX/include/" || true

link_soname() {
    local name="$1"
    local src
    src=$(find "$PY_CUDA/lib" -maxdepth 1 -name "${name}.so.*" ! -name "*.so.*.*" | head -n 1)
    if [[ -z "$src" ]]; then
        echo "missing runtime library ${name}" >&2
        exit 1
    fi
    ln -sfn "$src" "$PREFIX/lib/${name}.so"
}

# cudart comes from the compiler redist. The larger runtime libs stay in the base image.
link_soname libcublas
link_soname libcublasLt
link_soname libnvJitLink
link_soname libnvrtc

if [[ ! -x "$PREFIX/bin/nvcc" || ! -e "$PREFIX/nvvm/libdevice/libdevice.10.bc" || ! -e "$PREFIX/include/nvml.h" ]]; then
    echo "CUDA compiler layout is incomplete" >&2
    find "$PREFIX" -iname 'libdevice*' -o -iname 'nvcc' -o -iname 'libnvvm*' | head -n 50 >&2
    exit 1
fi

"$PREFIX/bin/nvcc" --version
echo "CUDA compiler ready"
