# 模型管理

每个模型一份 `configs/models/<id>.toml`。文件路径相对设备配置的 `model_root`，4090 上就是仓库根目录，因此可以继续指向 V1 已经放好的位置。

## 配置字段

| 字段 | 归属 | 作用 |
| --- | --- | --- |
| `context` | 服务端 | `-c`，KV 池大小。开启 `kv_unified` 时，每个 slot 可用上下文等于该值 |
| `parallel` | 服务端 | `-np`，slot 数。当前两个模型都是 4，对应这一版 llama-server 的 auto 默认值 |
| `kv_unified` | 服务端 | `--kv-unified`。显式设置 parallel 后必须打开，才能保持 V1 的 unified KV |
| `cache_type_k/v` | 服务端 | `-ctk/-ctv` |
| `chat_template` | 服务端 | `default` 或 `jinja` 表示不覆盖模型自带模板；其他受支持名称传 `--chat-template` |
| `jinja` | 服务端 | Qwen4 传 `--jinja`。DeepSeek 保持 V1，不额外传该旗标 |
| `pass_reasoning` | 客户端 | 是否把 `reasoning_content` 写回后续历史。不是 llama-server 参数 |
| `resources.min_vram_mib` | 启动预检查 | 保守预算，不是实测占用。修改 context、parallel 或 KV 类型后必须同步改预算 |

优先级：CLI > 模型配置 > 设备配置 > 默认值。监听地址受设备 `allowed_bind_hosts` 约束。

当前机器是 Python 3.10，没有 `tomllib`，也不改装系统 Python。配置解析器只支持本仓库用到的 TOML 子集：字符串、数字、布尔值和这些类型的数组。

## 下载工具评估

- 系统 Python 没有 `huggingface_hub`，本机也不能稳定访问 `huggingface.co`。
- 没有安装 `aria2c` 和 Hugging Face CLI。
- `curl` / `wget` 能拉字节，但不管理多分片身份、原子状态和已部署文件复用。

因此保留一个只依赖标准库的下载器，并补上 V1 的完整性问题。

## 下载规则

1. 已有正式文件如果大小符合配置，并且文件头是 `GGUF`，直接复用。缺少新版 `.partial` 状态文件不会触发重新下载。
2. 新下载写入 `*.gguf.partial`，不把预分配到最终大小的文件当成完成。
3. 状态文件用临时文件加替换的方式原子写入，并绑定 URL、大小和 revision。
4. HTTP 206 响应必须带匹配的 `Content-Range`。
5. 每个分块最多重试 8 次，整文件最多 3 轮，然后以失败状态退出。
6. 完成后检查大小和 GGUF 文件头。
7. 配置里如果有可信 SHA256，完成后必须校验。当前两个已部署模型的 SHA256 是 2026-12-31 本地基线测得的，不是上游公布值。
8. 校验通过后，才把 `.partial` 重命名为正式文件。
9. 多分片模型必须全部就绪才能启动。
10. 同一目标文件同时只允许一个下载进程。

下载默认绕过进程代理。需要时可以传 `--proxy`。镜像地址写在模型配置的 `urls` 里，当前使用 `hf-mirror.com`。

## 已部署模型

| ID | 量化 | 上下文 | parallel | 预算 MiB | 文件 |
| --- | --- | --- | --- | --- | --- |
| `deepseek-r1-32b` | Q6_K | 16384 | 4 | 32000 | `models/DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf` |
| `qwen4-35b-a3b` | UD-Q5_K_XL | 32768 | 4 | 30000 | `qwen4-35b-a3b/` 两个分片 |

Qwen4 的 `--jinja`、`--reasoning-effort high`、`top_k` 和 `min_p` 只写在 Qwen4 配置里，不会套到 DeepSeek 上。
