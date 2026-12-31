# 部署

本轮只验证 RTX 4090。宿主机需要 NVIDIA 驱动、Docker 和 NVIDIA 容器运行时。不要改宿主机 CUDA、系统 Python 或 Docker 全局配置。

## 环境检查

```bash
scripts/local-llm.sh doctor --device rtx4090
scripts/local-llm.sh list-models
```

## 入口

```bash
python3 -m local_llm doctor
python3 -m local_llm list-models
python3 -m local_llm build --device rtx4090
python3 -m local_llm download --model qwen4-35b-a3b
python3 -m local_llm start --device rtx4090 --model qwen4-35b-a3b
python3 -m local_llm status
python3 -m local_llm health
python3 -m local_llm logs --model qwen4-35b-a3b
python3 -m local_llm chat --model qwen4-35b-a3b
python3 -m local_llm stop
python3 -m local_llm benchmark --model qwen4-35b-a3b
```

系统 Python 3.10 需要能找到 `src/`。可以用：

```bash
scripts/local-llm.sh doctor
```

4090 默认镜像是 `deepseek-locate/llama.cpp:server-cuda13.2-sm89`。`build` 在该镜像已存在时直接复用。旧镜像 `deepseek-locate/llama.cpp:server-cuda` 保留为回滚选项：

```bash
scripts/local-llm.sh start --device rtx4090 --model qwen4-35b-a3b \
  --image deepseek-locate/llama.cpp:server-cuda
```

```bash
scripts/local-llm.sh build --device rtx4090 --recipe nvidia
```

已完整存在的模型不会重新下载。

## 默认网络

V2 默认发布 `127.0.0.1:8080`。MyEdge 当前监听 `127.0.0.1:8000`，不依赖把 8080 暴露到局域网。两者仍不能同时把大模型装进同一块 GPU。

如果需要用 PS03 复现 MyEdge 的 8000 端口：

```bash
scripts/local-llm.sh start --device rtx4090 --model qwen4-35b-a3b --port 8000
```

当前生产中的 MyEdge 仍使用原来的 `myedge-qwen4-35b-a3b` 容器，不要为了统一端口去改它。

## 切换模型

先 `stop`，确认状态为 STOPPED，再 `start --model` 另一个模型。启动前会检查端口、已运行的本工程服务，以及显存是否达到初步预算。

## 回滚到 V1

1. `scripts/local-llm.sh stop`
2. 如需回到 V2 之前的代码，检出 `db81dde3eb089af75a0b6c5265423e3b1afaa71f`。
3. 确认镜像 `deepseek-locate/llama.cpp:server-cuda` 仍在。
4. 使用原来的 `scripts/serve.sh` 或 `qwen4-35b-a3b/serve.sh`，或继续用 V2 命令但加上 `--image deepseek-locate/llama.cpp:server-cuda`。

不要删除旧镜像，也不要移动模型文件。
