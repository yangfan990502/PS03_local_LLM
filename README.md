# PS03_local_LLM

本地大模型部署工程。V2 用配置文件描述设备和模型，用同一个入口完成下载、启动、对话和性能测试。模型权重不入库。

当前已在 RTX 4090 上部署：

- DeepSeek-R1-Distill-Qwen-32B，Q6_K，上下文 16384
- Qwen4-35B-A3B，UD-Q5_K_XL，上下文 32768，两个 GGUF 分片

V1 实测基线见 [docs/baseline/rtx4090_v1.md](docs/baseline/rtx4090_v1.md)。V2 回归见 [docs/baseline/rtx4090_v2.md](docs/baseline/rtx4090_v2.md)。RC 整改见 [docs/release/v2.0_rc_review.md](docs/release/v2.0_rc_review.md)。完整交付报告见 [docs/refactor_v2_report.md](docs/refactor_v2_report.md)。

## 已验证与未验证

| 项目 | 状态 |
| --- | --- |
| RTX 4090 | 已验证 |
| RTX 5070 Ti | 只有配置模板，未验证 |
| Jetson AGX | 本轮不涉及 |
| 原有 CUDA 镜像 | 保留为回滚选项 |
| 新 NVIDIA CUDA 镜像 | 4090 默认镜像，已实测 |

## 使用

需要 NVIDIA 驱动、Docker，以及能使用 GPU 的 NVIDIA 容器运行时。CUDA 编译和推理都在镜像里完成。

```bash
scripts/local-llm.sh doctor
scripts/local-llm.sh list-models
scripts/local-llm.sh build --device rtx4090
scripts/local-llm.sh start --device rtx4090 --model deepseek-r1-32b
scripts/local-llm.sh chat --model deepseek-r1-32b
scripts/local-llm.sh benchmark --model deepseek-r1-32b
scripts/local-llm.sh stop
```

换 Qwen4 时把模型 ID 换成 `qwen4-35b-a3b`。两个模型不要同时加载。

默认 API：`http://127.0.0.1:8080/v1/chat/completions`。

终端对话里，`/clear` 清空上下文，`/think` 切换是否显示思考过程，`/exit` 退出。

## 配置

- 设备：`configs/devices/rtx4090.toml`
- 模型：`configs/models/*.toml`
- RTX 5070 Ti 只有 `configs/devices/rtx5070ti.example.toml`

已有模型仍放在原来的路径，没有搬迁。

## V1 入口

这些脚本仍然保留，便于回滚：

```bash
scripts/serve.sh
scripts/chat.sh
qwen4-35b-a3b/serve.sh
qwen4-35b-a3b/chat.sh
```

## 文档

- [架构](docs/architecture.md)
- [部署](docs/deployment.md)
- [模型管理](docs/model_management.md)
- [排查](docs/troubleshooting.md)
- [V1 基线](docs/baseline/rtx4090_v1.md)
- [V2 回归](docs/baseline/rtx4090_v2.md)
- [V2 交付报告](docs/refactor_v2_report.md)
- [RC 审查整改](docs/release/v2.0_rc_review.md)
- [RC 回归](docs/release/v2.0_rc_regression.md)
- [发布检查单](docs/release/v2.0_release_checklist.md)
