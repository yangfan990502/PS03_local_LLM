# 本地大模型部署记录

这台机器上部署过两个本地模型。仓库里只保留脚本、Docker 构建方式和这次部署里实际碰到的约束。模型权重不入库。

## 机器

| 项目 | 情况 |
| --- | --- |
| GPU | RTX 4090，显存约 48 GB |
| 内存 | 32 GB |
| CPU | i9-14900KF |
| 系统 | Ubuntu 22.04，NVIDIA 驱动 595，容器运行时已可用 |
| 推理 | llama.cpp，CUDA 放在 Docker 镜像里 |

完整的 DeepSeek-V3 / V4 是超大 MoE，量化后仍要上百 GB。显存加内存装不下，所以没有走完整模型。

## 为什么 CUDA 在 Docker 里

本机没有安装 CUDA toolkit，也没有改 Docker 的全局配置。宿主机只提供驱动和 `nvidia-container-toolkit`。

构建镜像时遇到过这些事：

- Docker 客户端会给构建过程注入 `127.0.0.1:7890` 代理，当时这个代理没有在跑。Dockerfile 里在 `apt-get` 和下载 CUDA 编译器之前清掉了代理环境变量，没有改用户的 Docker 配置。
- 基础镜像用的是本机已有的 `pytorch/pytorch:2.14.0-cuda13.2-cudnn9-runtime`。这个镜像有 CUDA 13.2 运行库，没有 `nvcc`。
- 编译器从 NVIDIA 的 CUDA 13.2.1 redistributable 装进镜像，包括 `cuda_nvcc`、`libnvvm`、`cuda_cccl`、`cuda_nvml_dev`。第一次编译失败是因为缺少 `nvml.h`，补上 `cuda_nvml_dev` 之后才通过。
- 目标架构是 RTX 4090 的 `sm_89`。
- 构建时 Hugging Face 直连超时，llama.cpp 的网页资源没有打进镜像。对话走 API 和终端客户端。

镜像名：`deepseek-locate/llama.cpp:server-cuda`。

llama.cpp 固定在 `4f9c6e7bfd87267bc80fee13132d0c6227ccf247`。

## DeepSeek-R1-Distill-Qwen-32B

选它是因为 48 GB 显存装得下较高量化，而且比 70B 蒸馏版留得出更长上下文。

| 项目 | 取值 |
| --- | --- |
| 格式 | GGUF |
| 量化 | Q6_K |
| 文件 | `bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF` 的 `DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf` |
| 大小 | 26886154400 字节 |
| 本地路径 | `models/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf` |
| 上下文 | 16384 |
| 采样 | temperature 0.6，top_p 0.95 |

Hugging Face 直连不通，下载走 `hf-mirror.com`。签名地址大约一小时过期，所以用分段续传。实测大约 7 MB/s，整文件大约一个多小时。

实测：模型在 GPU 上约占 30 GB 显存，生成大约 29 token/s。

## Qwen4-35B-A3B

这是 35B 总参数、每次约 3B 激活的混合专家模型，另外有一张大约 20B 的 n-gram 词表。量化包拆成两个文件：第一个是主体，第二个只是这张词表。

在这台 48 GB 显存、32 GB 内存的机器上，选的是 Unsloth `UD-Q5_K_XL`：

| 分片 | 大小 |
| --- | --- |
| `Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf` | 27838636640 字节 |
| `Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf` | 15360344256 字节 |

Q6 / Q8 整包超过 48 GB 显存。若把它们的 Q8 词表卸到内存，词表大约 21.8 GB，而这台机器当时可用内存大约 18 GB，交换分区已经占满。Q5 的主体加词表可以一起交给 GPU。实际加载后，主体大约占 28 GB 显存；词表按 llama.cpp 的按需读取留在文件映射里，没有整张进入显存。

| 项目 | 取值 |
| --- | --- |
| 本地目录 | `qwen4-35b-a3b/` |
| 上下文 | 32768 |
| 采样 | temperature 1.0，top_p 0.95，top_k 20，min_p 0 |
| 思考 | `--reasoning-effort high` |

实测：`1+1` 回答为 2，生成大约 122 token/s。视觉投影和 MTP 草稿模型没有部署。

两个服务都用 8080，同一时间只开一个。

## 重新部署

需要 NVIDIA 驱动、Docker，以及能使用 GPU 的 NVIDIA 容器运行时。

```bash
scripts/fetch_llama.sh
docker build -t deepseek-locate/llama.cpp:server-cuda .
```

下载 DeepSeek：

```bash
python3 scripts/download_gguf.py
scripts/serve.sh
scripts/chat.sh
```

下载 Qwen4：

```bash
python3 qwen4-35b-a3b/download.py
qwen4-35b-a3b/serve.sh
qwen4-35b-a3b/chat.sh
```

终端对话里，`/clear` 清空上下文，`/think` 切换是否显示思考过程，`/exit` 退出。接口是 `http://127.0.0.1:8080/v1/chat/completions`。
