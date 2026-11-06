# AgentEnv

面向 Agentic RL 的高并发沙箱环境服务。五周目标见 [PLAN.md](PLAN.md)。

**当前阶段：云端启动准备。实际服务、压测和训练全部在租用的 Linux 云服务器运行。** 本地只维护代码、阅读源码和做静态检查；还没有服务实现或性能数据。

## 从这里开始

1. 按 [云端准备手册](docs/CLOUD_SETUP.md) 核对租机条件。
2. 上传本项目，在云端执行环境检查、固定版本下载、依赖安装。
3. 先跑两步单卡 GRPO，再做多轮工具调用和子进程基线。

| 文件 | 用途 |
| --- | --- |
| `configs/verl-source.json` | verl 提交、依赖文件校验值；当前只是待云端验收的候选版本 |
| `scripts/cloud_preflight.py` | 只读检查云主机的基本条件，保留失败结果 |
| `scripts/prepare_verl.py` | 下载固定提交，拒绝静默覆盖已有源码 |
| `scripts/cloud_gpu.sh` | setup / probe / data / config / train 五个独立步骤 |
| `docs/MEASUREMENT.md` | 实验口径，避免把工具耗时误称为 GPU 空闲时间 |
| `docs/STATUS.md` | 已完成、未验证和下一步 |

源码下载到 `third_party/verl`，不纳入本仓库；数据、模型、日志分别在 `data/`、`models/`、`artifacts/`，也不纳入 Git。当前仅初始化了本地 Git，尚未创建远程仓库。
