# PS03_local_LLM V2.0 交付报告

日期：2026-12-31  
分支：`refactor/v2-multi-device-runtime`  
未合并到 `main`。

## 1. 原工程问题

V1 是按模型分开的脚本集合：

- DeepSeek 和 Qwen4 各自维护下载、启动和聊天入口。
- 设备参数、模型参数和启动命令写在脚本里。
- 下载器先把目标文件扩到最终大小，文件大小不能证明下载完成。
- 状态文件直接覆盖写入，中断后“下载中”分块不容易恢复。
- 默认把 8080 发布到所有网卡。
- 没有统一的健康检查、日志和性能测试入口。

## 2. V2.0 工程架构

配置驱动。设备配置和模型配置分开。CLI 覆盖模型和设备，但不能突破设备允许的监听地址。

优先级：CLI > 模型配置 > 设备配置 > 默认值。

运行时一次只启动一个带 `ps03.local_llm=true` 标签的容器。不停止无关容器，不删除旧镜像。

## 3. 实际代码目录

```text
configs/devices/rtx4090.toml
configs/devices/rtx5070ti.example.toml
configs/models/deepseek-r1-32b.toml
configs/models/qwen4-35b-a3b.toml
docker/Dockerfile.cuda
docker/Dockerfile.legacy
docker/Dockerfile.nvidia
src/local_llm/
tests/
docs/
scripts/local-llm.sh
scripts/ 与 qwen4-35b-a3b/ 中的 V1 入口
```

没有创建 Jetson AGX 配置。

## 4. 各模块职责

| 模块 | 职责 |
| --- | --- |
| `config.py` | 读取 TOML、校验、按优先级合并 |
| `downloader.py` | 复用已有文件，分段续传，原子状态，有限重试 |
| `builder.py` | 复用旧镜像，或构建独立新镜像 |
| `runtime.py` | 启动前检查、生命周期、日志、停止 |
| `health.py` | `/health` 检查 |
| `chat.py` | 终端多轮对话 |
| `benchmark.py` | 性能和功能测试 |
| `doctor.py` | 环境检查 |
| `cli.py` | 统一命令入口 |

## 5. 新旧接口对照

| V1 | V2 |
| --- | --- |
| `scripts/serve.sh` | `python -m local_llm start --device rtx4090 --model deepseek-r1-32b` |
| `qwen4-35b-a3b/serve.sh` | `python -m local_llm start --device rtx4090 --model qwen4-35b-a3b` |
| `scripts/chat.sh` / `qwen4-35b-a3b/chat.sh` | `python -m local_llm chat --model <id>` |
| `scripts/download_gguf.py` / `qwen4-35b-a3b/download.py` | `python -m local_llm download --model <id>` |
| `docker build -t deepseek-locate/llama.cpp:server-cuda .` | `python -m local_llm build --device rtx4090` |
| 无 | `doctor` `status` `health` `logs` `stop` `benchmark` |

V1 脚本仍然保留。

## 6. Git commit 记录

本分支上的阶段性提交：

| Commit | 说明 |
| --- | --- |
| `aae6c23` | 保存 RTX 4090 V1 基线 |
| `923a5e0` | 设备和模型配置解耦 |
| `4a60c80` | 可续传下载器，复用已有完整模型 |
| `b784b6c` | 保留旧镜像，新增独立 NVIDIA 13.2 构建 |
| `094d751` | 统一 CLI、运行检查、聊天和 benchmark |
| `d8df5df` | 部署文档、回归记录和回滚说明 |
| `faeab3f` | 把阶段性提交写入交付报告 |
| `d24505f` | 纳入被 `models/` 忽略规则挡住的模型配置 |

分支已推送到 `origin/refactor/v2-multi-device-runtime`。没有向 `main` 合并。

## 7. 单元测试结果

```text
PYTHONPATH=src python3 -m unittest discover -s tests -v
Ran 24 tests
OK
```

覆盖配置解析、5070/AGX 拒绝作为已验证设备、下载复用、预分配文件不视为完成、状态恢复、有限重试、哈希失败、运行命令和本机回环发布。

## 8. 实机回归测试结果

三组都在 RTX 4090 上实测，没有用模拟结果代替。

| 组别 | 内容 | 结果 |
| --- | --- | --- |
| 第一组 | 原有镜像 + 原有代码 | 已实测，见 `docs/baseline/rtx4090_v1.md` |
| 第二组 | 原有镜像 + 新代码 | 已实测，两个模型都能加载、对话、停止 |
| 第三组 | 新镜像 + 新代码 | 已实测，新镜像独立标签，旧镜像仍在 |

已有模型没有重新下载。默认端口只绑定 `127.0.0.1`。MyEdge 测完后已恢复到 `127.0.0.1:8000`。`deeplearning-torch` 未停止。

## 9. 新旧性能对比

上午基线和下午回归的机器状态不同。下午用 V1 原命令复测 DeepSeek，decode 为 28.84 token/s。

| 模型 | 上午 V1 decode | 下午第二组 | 下午第三组 | 下午 V1 复测 |
| --- | --- | --- | --- | --- |
| DeepSeek | 31.85 token/s | 29.72 token/s | 28.95 token/s | 28.84 token/s |
| Qwen4 | 139.70 token/s | 127.85 token/s | 127.70 token/s | 未再单独复测 |

第二组和第三组相对上午基线的 decode 下降超过 5%，已调查：上下文、量化、offload 层数和思考参数没有改。同一下午 V1 命令也降到同一区间。

## 10. 显存与内存对比

| 项目 | 上午 V1 | 下午第二组 | 下午第三组 |
| --- | --- | --- | --- |
| DeepSeek 加载后显存 | 31340 MiB | 31794 MiB | 31712 MiB |
| Qwen4 加载后显存 | 28762 MiB | 29149 MiB | 29118 MiB |
| 停止后显存 | 1524–1529 MiB | 1886–1890 MiB | 回到当时桌面占用 |

下午空闲显存升高，与当时更多的图形进程一致。主机内存约 31 GiB，回归期间交换分区仍是满的。

## 11. 已解决问题

- 设备和模型配置解耦。
- 统一 CLI。
- 下载复用、`.partial`、原子状态、有限重试。
- 默认只绑定本机回环地址。
- 启动前检查 Docker、GPU、镜像、分片、端口、已运行服务和显存预算。
- 聊天客户端不再写死 DeepSeek 名称和 16K 说明。
- 统一 benchmark，并区分服务端 timings 与客户端 TTFT。
- 新 Docker 构建使用 NVIDIA 官方 CUDA 13.2.1 devel/runtime 镜像，架构参数为 89。

## 12. 尚未解决问题

- 已部署模型的 SHA256 是本地基线记录，不是上游可信校验值。
- DeepSeek 在当前模板下没有发出工具调用，记为未验证。
- DeepSeek JSON 输出不稳定，一组失败、一组通过。
- 默认日志级别看不到 `offloaded N/N` 行；上午基线用 `-lv 4` 单独记录过 offload。
- 下午速度低于上午基线，原因更像当时机器负载，但仍建议在空闲桌面再测一次。
- RTX 5070 Ti 和 Jetson AGX 未部署。

## 13. 5070 Ti 后续适配建议

1. 在那台机器上实测 GPU 名称、compute capability、驱动和可用 CUDA 版本。
2. 再决定 `cuda_arch` 和镜像标签。当前模板里的 `120` 只是规划值。
3. 用独立镜像标签构建，不要覆盖 4090 已验证镜像。
4. 先复用同一套模型配置，再按那台机器的显存重测上下文和量化。
5. 不要把 x86 CUDA 镜像用到 Jetson AGX。AGX 需要单独的 ARM64 方案。

## 14. 回滚操作说明

1. `python -m local_llm stop`
2. 检出 `db81dde3eb089af75a0b6c5265423e3b1afaa71f`
3. 确认 `deepseek-locate/llama.cpp:server-cuda` 仍在
4. 使用 `scripts/serve.sh` 或 `qwen4-35b-a3b/serve.sh`
5. 不要删除模型文件，不要删除旧镜像

## 15. 状态总表

| 项目 | 已实现 | 已实测通过 | 已实现但未验证 | 测试失败 | 本轮不涉及 |
| --- | --- | --- | --- | --- | --- |
| RTX 4090 配置与运行 | 是 | 是 |  |  |  |
| RTX 5070 Ti 模板 | 是 |  | 是 |  |  |
| Jetson AGX 配置 |  |  |  |  | 是 |
| 统一下载器 | 是 | 单元测试通过；已有模型复用已实测 |  |  |  |
| 复用旧镜像 | 是 | 是 |  |  |  |
| 新 NVIDIA CUDA 镜像 | 是 | 是 |  |  |  |
| 本机回环 API | 是 | 是 |  |  |  |
| 聊天客户端 | 是 | 服务健康检查和错误提示有单测；实机对话能力由 benchmark 覆盖 |  |  |  |
| DeepSeek 工具调用 | 是 |  | 是 |  |  |
| Qwen4 工具调用 | 是 | 是 |  |  |  |
| DeepSeek JSON 输出 | 是 | 第三组通过 |  | 第二组失败 |  |
| 合并到 main |  |  |  |  | 是 |

## 16. RC 整改后的补充

RC 审查后的逐项结果见 `docs/release/v2.0_rc_review.md`，回归见 `docs/release/v2.0_rc_regression.md`。

- 4090 默认镜像改为 `deepseek-locate/llama.cpp:server-cuda13.2-sm89`。
- 启动命令现在显式传入 `-np 4 --kv-unified -ctk f16 -ctv f16`，与该版 llama-server 的 auto 默认行为一致。
- 容器归属只认 Docker labels。
- 同条件 Qwen4 A/B decode 平均分别为 128.13 和 128.71 token/s。
- MyEdge 已恢复到 `127.0.0.1:8000`，AGX 隧道和 Core 调用已复测。
- 发布结论：CONDITIONAL GO。不合并 `main`。
