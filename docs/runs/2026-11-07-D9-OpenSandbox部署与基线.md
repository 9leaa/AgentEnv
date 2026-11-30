# D9：OpenSandbox 部署与 A/B 两组基线

日期：2026-11-07。机器：406-campus（Ubuntu 24.04.3，内核 6.8，Docker 29.1.3，28 核，62 GB，共享机器）。全部是 CPU 上的单机、串行、单次测量，**只能当量级参考，不能当最终结果**。

## 一、部署

| 项 | 值 |
|---|---|
| server | `opensandbox-server` 1.2.0（PyPI），tmux 会话 `agentenv-osb`，日志 `artifacts/osb/server.log` |
| SDK | `opensandbox` 1.2.0，单独 venv `~/AgentEnv/.venv-osb`（Python 3.12.15；docker 7.2.0、fastapi 0.162.0、httpx 0.28.1），没有装进 verl 的 `.venv` |
| 配置 | `~/AgentEnv/configs/osb/server.toml`，由 `opensandbox-server init-config --example docker-zh` 生成后改 6 处 |
| 监听 | `127.0.0.1:18090`（8080 和 18080 都被别人占了：18080 是别人的 nginx，监听在 0.0.0.0） |
| 端口发布 | `[docker] publish_host = "127.0.0.1"`，`port_range 40000–60000`，`network_mode = "bridge"` |
| 镜像 | `opensandbox/execd:v1.1.0`（182 MB）、`opensandbox/egress:v1.1.7`（533 MB）、沙箱镜像 `python:3.12-slim`（180 MB），都走 Docker Hub 镜像源拉取，没用阿里云地址 |
| 认证 | API key 放在 `~/AgentEnv/.env.osb`（权限 600，被 `.env.*` 忽略）。server 读 `OPENSANDBOX_SERVER_API_KEY`，SDK 读 `OPEN_SANDBOX_API_KEY` |
| 存储 | sqlite，`~/AgentEnv/artifacts/osb/opensandbox.db` |
| 沙箱时长上限 | `max_sandbox_timeout_seconds = 3600` |

部署检查：`/health` 返回 200；`ss -ltn` 只看到 `127.0.0.1:18090`；不带 key 访问 `/v1/sandboxes` 返回 401。

**残留怎么查**：server 把容器名写死成 `sandbox-<id>`（`server/.../docker/container_ops.py` 第 479 行），加不了 `agentenv-` 前缀。所以 create 时传 `metadata={"owner": "agentenv"}`，server 会把它写成容器 label。检查命令是 `docker ps -a --filter label=owner=agentenv`。已用 `docker inspect` 确认 label 确实存在，过滤结果为空就说明真的没有残留。要删残留时，走 server 的 API：`DELETE /v1/sandboxes/<id>`，id 从 `{{.Label "opensandbox.io/id"}}` 取。不要直接 `docker rm`，否则 server 记录的状态会对不上。

## 二、A 组：每次直接 `Sandbox.create`

脚本 `daily_test/d8_osb_hello.py`：create（timeout 5 分钟，ready_timeout 60 s）→ `run("python3 -c 'print(1+1)'")` → destroy。先预热 1 次，再串行跑 10 次。

| 阶段 | p50 | max |
|---|---|---|
| create | 3239 ms | 3348 ms |
| run | 1037 ms | 1057 ms |
| destroy | 1453 ms | 1662 ms |

- 10/10 成功。跑完残留为 0。
- 预热那 1 次的 create 是 4147 ms，比后面 10 次慢约 0.9 s。镜像早就拉好了，所以这部分不是下载时间。
- server 日志里，「create sandbox container」这一步约 1.0 s（0.87–1.20 s），其余是复制 execd、启动容器、等端点和健康检查。

## 三、B 组：`SandboxPoolAsync` 预热池

脚本 `daily_test/d9_osb_pool.py`：`max_idle=10`，`InMemoryAsyncPoolStateStore`，`idle_timeout=10 分钟`。等池子填满后，串行 acquire 10 次（policy 用 `FAIL_FAST`，保证每次都是从池里拿的），每次 acquire → run → destroy。

| 项 | 结果 |
|---|---|
| 预热 10 个到满 | 21.9 s（上一次中途失败的那次是 23.7 s） |
| acquire | p50 **183 ms**，max 243 ms |
| run | p50 1027 ms，max 1044 ms |
| destroy | p50 **3263 ms**，max 3861 ms |
| 池空 + `FAIL_FAST` | 抛 `PoolEmptyException` |
| 池空 + `DIRECT_CREATE` | 当场现建：acquire 3497 ms、run 1034 ms、destroy 1574 ms |

- 10/10 成功。收尾释放 9 个 idle，残留为 0。
- **拿到沙箱的时间从 3.2 s 降到 0.18 s**。acquire 里包括取出 idle、connect、健康检查和续期（`renew-expiration`）。
- **destroy 变慢了，从 1.5 s 涨到 3.3 s**：每销毁一个，后台约 1 秒后就补建一个，Docker 的 create 和 kill 在抢资源。server 日志里，补货期间「create sandbox container」从 1.0 s 涨到 2–3 s，kill 和 remove 各要 1–3 s。所以 B 组的数是「后台在补货」时的数，这也是池子平时真实的工作状态。
- 池空时的行为和源码一致（`pool_types.py` 的 `AcquirePolicy`）：要么失败，要么现建，**不排队**。现建的耗时就退回到 A 组的水平。

## 四、run 的 1 秒底数

在同一个沙箱里连续执行：

| 命令 | 耗时 |
|---|---|
| `true` | 1013 ms |
| `echo hi` | 1012 ms |
| `python3 -c 'print(1+1)'` | 1026 ms |
| `sleep 0.3` | 1313 ms |
| `true`（`background=True`） | 6 ms |

命令的真实耗时是叠加在一个约 1 秒的固定底数上的，A、B 两组都一样。后台模式不等输出，6 ms 就返回。推测是 execd v1.1.0 在等输出或等进程结束时有一个约 1 秒的轮询间隔；main 分支上 execd 读输出的间隔是 100 ms（`components/execd/pkg/runtime/command_common.go`），可能已经改了。**原因待查**，可以换一个更新的 execd 镜像对比。

对项目的意义：D6 的子进程方案，一次工具调用 p50 是 12 ms；沙箱方案即使用了预热池，一次调用也要 acquire 0.18 s + run 1.0 s，destroy 还在后面。

## 五、遇到的坑

1. **端口**：8080 和 18080 都被占了，改用 18090。部署前一定要先 `ss -ltn` 看一下。
2. **`RunCommandOpts` 的 import 路径**：它不在 `opensandbox` 顶层，要写 `from opensandbox.models.execd import RunCommandOpts`。
3. **SDK 和 execd 版本不配套**：SDK 1.2.0 收到列表形式的命令时，会放进新字段 `argv` 发出去；execd v1.1.0 只认 `command` 字段，于是返回 400 `INVALID_REQUEST_BODY`。解决办法是命令统一传字符串，并且要注意 shell 引号（第 6 条就是一个例子）。
4. **`release_all_idle` 死循环**：第一版 B 组脚本的收尾是 `resize(0)` → `release_all_idle()`。`release_all_idle` 是「池里有 idle 就拿出来杀，没有了才退出」，而后台预热还在一直补，结果 7 分钟里 create 了 100 次、delete 了 92 次，脚本停不下来。为什么 `resize(0)` 没能让后台停止补货，没有查到直接证据（想用 py-spy 看调用栈，没有权限）。改成**先 `shutdown(graceful=False)` 停掉后台，再 `release_all_idle()`**，并给它套上 `wait_for(…, 60)`。池空测试改为单独建一个 `max_idle=0` 的池。
5. **`shutdown()` 不会销毁 idle 沙箱**，而 idle 默认能活 24 小时。所以一定要自己调 `release_all_idle`，并把 `idle_timeout` 设短一些作兜底。
6. **中文引号**：`'print(1+1)’` 的右引号是中文 `’`，shell 解析失败，10 次全部 `ok=False`，最后 `statistics.median([])` 报错，掩盖了真正的原因。现在失败时会把 stderr 打印出来。
7. **创建请求成了孤儿**：有一次脚本退出时，还有一个预热的 create 请求没完成。server 把沙箱建出来了，但客户端已经不在，没人管它，只能等 `idle_timeout` 到期或者手动删。这是「创建请求不幂等」的真实例子。
8. **输出缓冲**：stdout 接到 `| tee` 时，Python 会把输出攒起来，进程被杀时缓冲里的内容就丢了。长时间运行的脚本要加 `python -u`。

## 六、文件

- 服务器：`~/AgentEnv/configs/osb/server.toml`、`daily_test/d8_osb_hello.py`、`daily_test/d9_osb_pool.py`、`artifacts/osb/`（日志和 db）
- Mac 存档：`artifacts/runs/20261107-d9/`（4 份日志、server.toml、两个脚本）
- 待办：`.gitignore` 里加一行 `.venv-osb/`
