# CUDA stays in this image. The host only needs the NVIDIA driver and the
# NVIDIA container runtime, which are already installed.
FROM pytorch/pytorch:2.14.0-cuda13.2-cudnn9-runtime AS build

ENV DEBIAN_FRONTEND=noninteractive \
    CUDAToolkit_ROOT=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/cuda/lib

# The Docker client injects a local proxy that is not running. Clear it for
# this build only; the user's Docker config is left unchanged.
RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        python3 \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/install_cuda_compiler.sh /tmp/install_cuda_compiler.sh
RUN bash /tmp/install_cuda_compiler.sh

WORKDIR /src
COPY llama.cpp/ /src/

RUN cmake -B build \
        -DGGML_CUDA=ON \
        -DGGML_NATIVE=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=89 \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TESTS=OFF \
        -DGGML_BACKEND_DL=OFF \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_CUDA_NCCL=OFF \
    && cmake --build build --config Release -j 8 --target llama-server llama-cli

FROM pytorch/pytorch:2.14.0-cuda13.2-cudnn9-runtime

RUN unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY \
    && apt-get update && apt-get install -y --no-install-recommends \
        curl \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/build/bin/llama-server /src/build/bin/llama-cli /usr/local/bin/

ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib \
    LLAMA_ARG_HOST=0.0.0.0 \
    LLAMA_ARG_PORT=8080

EXPOSE 8080
ENTRYPOINT ["llama-server"]
