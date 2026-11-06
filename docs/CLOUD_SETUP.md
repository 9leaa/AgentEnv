# 通用云端准备手册

准备日期：2026-10-25。平台尚未选择，以下命令不绑定供应商。所有安装、服务、实验和训练命令均在云端执行。

## 1. 租机条件

下面的容量是小规模起步预算，**不是实测最低配置，也不保证训练一定不 OOM**。先短租验证，跑通后再决定扩容。

| 用途 | 起步预算 | 必须核对 |
| --- | --- | --- |
| 第 1、4 周 GPU 训练 | 单张 NVIDIA GPU，显存 24GB 起；8 vCPU、32GB 内存、100GB 可用磁盘 | Linux；GPU/驱动适配所选依赖；SSH；模型和依赖下载；持久数据盘 |
| 第 2、3 周沙箱开发与压测 | 4–8 vCPU、8–16GB 内存、50GB 可用磁盘，无需 GPU | 可管理宿主机的 Linux VM/独立主机；sudo；Docker Engine；cgroups；允许配置 seccomp、网络与容器运行时 |

优先使用常见 Linux x86_64 环境。仅提供容器终端的 GPU 平台可以尝试训练，但不能据此认为能做宿主机 overlayfs/gVisor 实验。GPU 实例若同时满足宿主机权限，也可复用；CPU 阶段继续租 GPU 是否划算，应以当时价格判断。

不要把 Ray、Redis、数据库或未来的工具执行接口直接开放到公网。调试走 SSH 隧道或私网。当前不需要提前装 Redis/PostgreSQL，它们在会话/租约开发阶段再引入。

## 2. 版本依据

源码固定为 `3c6d9b43b67c74ec343d77874cd8fa6e841523da`。官方仓库现使用 `verl-project/verl`；源码下载与两个依赖文件的 SHA-256 写在 `configs/verl-source.json`。

已检查该提交的 `pyproject.toml`、`uv.lock`、GRPO 示例和工具接口。其 GPU 组合是 Python 3.12 + FSDP + vLLM，依赖包含 torch 2.13.0、vLLM 0.29.0、CUDA 13 构建。**这是源码核对结果，尚未验证依赖安装和 GPU 兼容性。** 以锁文件为准，不混装网上其他教程的 torch/vLLM/flash-attn。

CUDA 13 的驱动兼容性基础线为 R580 系列及以上；这只是初筛，PTX、GPU 架构和算子仍需实际验证。平台只有旧驱动时，应更换兼容镜像/实例，或另选并重新锁定经过检查的 verl 版本，不在租赁容器内盲目升级宿主机驱动。[NVIDIA 官方兼容说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)

依赖安装遵循 [verl 官方 uv 工作流](https://verl.readthedocs.io/en/latest/start/install.html)，使用上游锁文件的 `--frozen --all-packages --extra vllm --extra fsdp`。安装脚本不会自动安装系统驱动、Docker 或修改防火墙。

## 3. 上传工程

租机后先用实际 SSH 地址配置一个 `agentenv-cloud` SSH 别名。下面命令在本地执行，仅上传文件；末尾路径换成云端持久数据盘路径，不要默认系统临时盘可以保留。

```bash
rsync -av --exclude='.git/' --exclude='.ma-relay/' \
  --exclude='third_party/' --exclude='.venv/' --exclude='artifacts/' \
  --exclude='data/' --exclude='models/' --exclude='checkpoints/' \
  --exclude='.env*' --exclude='__pycache__/' \
  ~/Projects/AgentEnv/ agentenv-cloud:~/AgentEnv/
```

不使用 `--delete`，避免误删云端已有实验文件。云端提前准备 `git`、`python3`、`uv`，uv 的安装方式见 [官方说明](https://docs.astral.sh/uv/getting-started/installation/)。记录实际 uv 版本到检查报告。

## 4. 云端 GPU 启动顺序

以下全部在云端项目根目录执行；日志自动保存在 `artifacts/`。每一步成功再继续，任何失败都保留报告。

```bash
cd ~/AgentEnv
python3 scripts/cloud_preflight.py --profile gpu --output artifacts/preflight-gpu.json
python3 scripts/prepare_verl.py
bash scripts/cloud_gpu.sh setup
bash scripts/cloud_gpu.sh probe
bash scripts/cloud_gpu.sh data
bash scripts/cloud_gpu.sh config
bash scripts/cloud_gpu.sh train
```

- `setup`：按上游锁安装 Python 3.12 环境并记录实际包版本。可能下载大量文件。
- `probe`：导入 torch/vLLM/flash-attn，执行一次 GPU BF16 矩阵乘法；这不等于 vLLM/训练已经跑通。
- `data`：使用上游脚本下载并预处理 GSM8K。
- `config`：让 Hydra 解析配置，不开始训练；检查模型、数据、单卡和 GRPO 参数。
- `train`：Qwen2.5-0.5B-Instruct、单卡、batch 16、每题 4 个回答、最多两步训练。通过官方 Qwen3 示例的 `MODEL_PATH` 参数切换模型，并覆盖其多数据集/多卡默认值。

两步冒烟关闭周期评估和保存，只验收 rollout、奖励计算和参数更新是否贯通；不证明奖励提升，也不测 GPU 等待环境时间。可能两步都得不到有效正确回答，这需在后续实验中排查，不能靠修改报告掩盖。要验收 checkpoint，后续增加一次保存/恢复专门运行。

首次下载后，还要记录实际模型与 GSM8K 的 Hugging Face revision，并在正式对比实验中固定它们。当前只固定了训练框架源码和依赖锁；不把尚未下载的模型/数据声称为已完整锁定。

只查看命令可运行 `bash scripts/cloud_gpu.sh train --dry-run`。它不会下载依赖、创建服务或启动训练。`MODEL_PATH` 可指定云端模型路径；`HF_HOME` 可指向持久缓存目录。

## 5. 沙箱云主机

确认平台允许 Docker 和宿主机管理后，按该发行版安装 Docker Engine，再执行：

```bash
python3 scripts/cloud_preflight.py --profile sandbox --output artifacts/preflight-sandbox.json
```

这个检查只确认 Docker daemon 可访问并记录安全选项/cgroup/存储驱动，**不创建容器，也不证明隔离有效**。正式开发时再验证容器启动、资源上限、清理后无残留、网络策略；攻击测试只能在专用实验实例进行。

## 6. 第一周验收顺序

1. 单轮 GRPO：保存 preflight、锁定提交、包版本、解析后配置、两步训练日志；确认实际完成参数更新。
2. 多轮调用：优先用上游 `ToolAgentLoop` + `BaseTool`；从 `create/execute/release` 映射到未来 AgentEnv 会话。只有现成循环不足时才写自定义 `AgentLoopBase.run()`。[官方扩展指南](https://verl.readthedocs.io/en/latest/extend_guide.html)
3. 云端子进程基线：先固定可信代码负载和假 LLM 延迟，按 `MEASUREMENT.md` 保存原始记录，再扩展真实工具调用。子进程基线不是安全沙箱，不能直接接收不可信模型代码。
4. GPU 路线受阻时，转到 CPU 云主机做假 LLM + 子进程基线，保留真实失败日志，训练问题留到第 4 周。

当前还没有目标主机，因此本手册、安装脚本和训练配置均未经过云端执行验收。
