# 架构

V2 把设备参数和模型参数分开，再用一个命令行入口管理下载、启动、对话和测试。

```text
configs/devices/*.toml     设备、镜像、监听地址、端口、允许的绑定地址
configs/models/*.toml      模型来源、分片、上下文、采样、思考和下载地址
src/local_llm/             配置、下载、构建、运行、健康检查、对话、基准测试
scripts/local-llm.sh       统一入口
scripts/*.sh, qwen4-*/     V1 入口，保留用于回滚
```

配置优先级：

```text
CLI 显式参数
    ↓
模型配置
    ↓
设备配置
    ↓
程序默认值
```

监听地址属于设备安全约束。模型配置不能改它。即使 CLI 传入 `--bind-host`，也必须落在设备配置的 `allowed_bind_hosts` 里。当前 4090 只允许 `127.0.0.1` 和 `::1`。

运行时一次只启动一个本工程管理的容器。容器必须带有标签 `ps03.local_llm=true`。名称相同或带有 `local-llm-` 前缀，都不足以证明归属。它不会停止 `myedge-*` 或其他无关容器，也不会删除已有镜像。

宿主机默认把 API 发布到 `127.0.0.1:8080`。容器内仍监听 `0.0.0.0:8080`，这样端口映射才能工作。

模型文件继续使用原来的路径：

- DeepSeek：`models/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf`
- Qwen4：`qwen4-35b-a3b/` 下的两个分片

没有为了新目录去移动这些文件。

已验证设备只有 RTX 4090。`configs/devices/rtx5070ti.example.toml` 只是模板，不表示已经兼容。本轮没有 Jetson AGX 配置，避免把 x86 CUDA 镜像用到 ARM64 平台。

MyEdge 当前使用 `127.0.0.1:8000`，不依赖 V1 把 8080 发布到所有网卡。V2 默认改到本机回环地址，不会改 MyEdge 主工程。
