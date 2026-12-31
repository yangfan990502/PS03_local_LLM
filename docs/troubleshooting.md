# 排查

## 健康检查失败

```bash
scripts/local-llm.sh status --model deepseek-r1-32b
scripts/local-llm.sh logs --model deepseek-r1-32b
```

大模型加载大约 20 秒。启动命令会等到 `/health` 返回，超时时间由设备配置的 `start_timeout_s` 决定。

生命周期状态：

- `STOPPED`：没有对应的本工程容器，或容器已正常退出
- `STARTING`：容器已启动，但 `/health` 还没有确认就绪
- `READY`：`/health` 已确认 API 可用
- `STOPPING`：只在 `stop` 执行期间出现，当前没有常驻管理进程持续观察它
- `ERROR`：容器异常退出
- `UNKNOWN`：Docker 不可用，或无法可靠判断容器状态

容器在跑不等于 READY。

## 端口或显存不够

V2 默认使用 `127.0.0.1:8080`。启动前会做显存预检查。预检查失败时，先看是不是其他服务占着 GPU：

```bash
docker ps
nvidia-smi
```

不要停止无关容器。PS03 只管理带 `ps03.local_llm=true` 标签的容器。同名但没有该标签的容器会直接报错，不会被删除。MyEdge 当前使用 `127.0.0.1:8000`，和 8080 不冲突，但它会占用大约 28 GB 显存。两个大模型不能同时装进这块 GPU。

## 下载失败

本机访问 `huggingface.co` 不稳定，配置里的地址使用 `hf-mirror.com`。下载器默认绕过进程代理。失败分块不会无限重试。

已有完整模型不会因为缺少新状态文件而重新下载。

## 显存没有释放

确认 `local-llm-*` 容器已经停止。空闲显存不一定回到 0，其他容器会继续占用一部分显存。

## 回滚

见 `docs/deployment.md` 和 `docs/baseline/rtx4090_v1.md`。
