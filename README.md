# AgentEnv

> An environment execution layer between verl and OpenSandbox, plus a study of how environment-failed rollouts bias GRPO advantages (single RTX 4090).

**一句话介绍**：AgentEnv 是夹在 [verl](https://github.com/verl-project/verl) 多轮工具调用和 [OpenSandbox](https://github.com/opensandbox-group/OpenSandbox) 沙箱之间的环境执行层，同时研究「环境失效样本」对 GRPO 训练的影响。所有实验都在一台单卡 RTX 4090 服务器上完成。

## 背景与问题

Agentic RL 训练时，模型每一轮生成的工具调用都要在沙箱里执行。沙箱会过载、超时、建箱失败或崩溃，这些都属于**环境的错**，不是模型的错。核对 verl 源码（锁定提交 `3c6d9b4`，2026-11-28 又对照了上游 `main`），发现两个问题：

1. **工具异常被吞成文本**：`tool_agent_loop.py` 用宽泛的 `except Exception` 把 `create()` / `execute()` 异常变成 `"Error executing tool..."` 文本。会话照常结束，然后像模型自己的错误一样被打分，进不了 verl 自带的失败组丢弃和补采路径。
2. **只做 mask 仍会污染组统计**：`compute_grpo_outcome_advantage` 先对组内**全部**样本算均值和标准差，最后才乘 `response_mask`。失效样本的 0 分仍然拉低组均值。在过程分 / 部分分奖励下，这会把一部分错答翻成正优势。组内只剩 1 条样本时，它令 μ=0、σ=1，原始分直接变成优势。

由此产生两类污染：

- **一阶污染**：被环境截断的轨迹保留梯度，模型正常生成的工具调用被负优势惩罚。
- **二阶污染**：失效样本留在组统计里，让本该 A≤0 的错答获得 A>0。

## 架构

```mermaid
flowchart LR
    subgraph verl["verl 训练"]
        AL["ToolAgentLoop<br/>多轮工具调用"]
        ADV["优势估计器<br/>unmasked / mask_only / exclude_min_k"]
    end
    subgraph layer["AgentEnv 执行层"]
        TOOL["工具<br/>agentenv_tools"]
        TOK["全局并发令牌<br/>Redis ZSET + Lua"]
        BP["背压 / 步级 deadline"]
        RETRY["infra 错误退避重试"]
        CLS["错误分类<br/>infra_error / timeout / code_error / backpressure"]
    end
    subgraph osb["OpenSandbox 1.2.0"]
        SRV["server"]
        EXE["execd（沙箱内执行）"]
    end
    AL --> TOOL --> TOK --> BP --> RETRY --> SRV --> EXE
    EXE --> CLS
    CLS -- "工具结果 + validity" --> AL
    AL -- "轨迹 + validity" --> ADV
```

- **执行层**（`agentenv_layer/`）：令牌用 Redis 有序集合加 Lua 脚本原子地获取、续期、计数，限制全局在飞的建箱 / 执行请求数。拿不到令牌时返回 `backpressure`，不会无限排队。每一步有统一截止时间。只有 `infra_error` 会在退避后重试一次，并且和代码错误、超时分开记录。
- **validity → 优势**（`agentenv_adv/`）：每条轨迹带上「是否被环境破坏」的标记。估计器有三种策略：
  - `unmasked`：原生 verl。
  - `mask_only`：只清零失效轨迹的梯度。
  - `exclude_min_k`：先把失效样本剔出组均值 / 标准差，再清零梯度；组内有效样本少于 `min_k`（默认 2）时整组丢弃。

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `agentenv_layer/` | 执行层：并发令牌（`tokens.py`）、背压、deadline、重试（`layer.py`） |
| `agentenv_tools/` | verl `BaseTool` 实现：OpenSandbox 代码工具、子进程工具、故障注入工具 |
| `agentenv_adv/` | 有效性判定（`validity.py`）、优势估计器（`estimators.py`）、会话级优势、trainer 接入 |
| `agentenv_bench/` | 假 LLM 负载、故障注入（`faults.py`）、A/B/C 执行层对照 |
| `rewards/` | 奖励函数，含三档过程分（`d27_5task_process.py`、`divisor_process.py`） |
| `baselines/` | 子进程执行参考基线 |
| `configs/` | verl 版本锁定、OpenSandbox server 配置、故障场景、工具 YAML、rootless Docker |
| `scripts/` | 数据构造、训练队列、审计与汇总脚本 |
| `tests/` | 单元测试 |
| `docs/` | `docs/runs/` 是实验记录；其余大多是开发过程中的笔记、设计稿和每日记录，不作为对外文档 |

## 主要结果

下面的数字都来自 `docs/runs/` 里的实验记录，原始数据（`artifacts/`）不在仓库里。

| 实验 | 结果 | 口径与限制 |
| --- | --- | --- |
| 过载探测（[D26](docs/runs/2026-11-26-D26-执行层修正与过载探测v2.md)） | 失败率 **89% → 26%**（直连 vs 执行层） | 自建服务，连接上限 8，64 条轨迹 × 2 次调用，**每组只跑一次**。这个「连接数上限」过载模型和真实沙箱过载不同，见原文结论 3–4 |
| 假 LLM 执行层对照（[亮点①](docs/runs/2026-11-21-亮点①假LLM对照结论.md)） | execd 变慢（`slow`）场景，C（令牌 + 退避 + 背压）比 B（预热池）有效吞吐 **+15.1%** | 单机假 LLM 负载，SSD 后端，3 个种子，幅度受 seed 0 影响大；C 的调用 p95 同时高约 9.3%；`burst` 场景 C 反而慢约 12% |
| 污染占比（[D27 正式矩阵](docs/runs/2026-11-28-D27-亮点②五类混合集三策略多随机种子正式结果.md)） | 一阶污染：`unmasked` **25.3%**；二阶净污染：`unmasked` **32.4%**、`mask_only` 仍 **31.3%**、`exclude_min_k` 0%（按构造） | 按 token 统计，二阶为反事实净口径（已扣除 0.5 > 0.0 的正常过程信号）；`exclude_min_k` 的 0 由定义保证，不是实测降幅 |
| 训练效果（D27 正式矩阵） | 训练期注入 35% 不可恢复建箱故障，在无故障测试集上看学习曲线：`exclude_min_k` 比原生 verl 的归一化 AUC 高 **+4.4 个百分点**（3 种子，95% CI **[+2.3, +6.6]**） | Qwen3-1.7B + LoRA，8 题 × 8 条，45 步，三档过程分；n=3、df=2 |
| 公开子集（D27，探索性） | 3 道 Reasoning-Gym 题，步 45 正确率 **78.6% → 90.0%**（`unmasked` → `exclude_min_k`） | 探索性指标，非主指标；评估起点有 1–2 个百分点的采样波动 |
| `exclude_min_k` vs `mask_only`（D27，5 种子） | 总分 AUC **+2.56 [−0.34, +5.46]**，区间跨 0 | 方向一致（4/5），未达显著 |

**适用边界**：方法差异只在**不可恢复故障 + 非二值（过程分 / 部分分）奖励**下出现。在早期的**可恢复故障 + {0,1} 二值奖励**实验（R1，5 种子）里，`exclude_min_k` 比 `unmasked` 的 AUC **低 1.57 个百分点**（[−2.75, −0.38]）。原因是旧判定把 64%–66% 后来自愈的轨迹也剔掉了。详见[亮点②总结](docs/runs/2026-11-28-亮点②环境失效样本处理-问题排查与实验总结.md)。

## 怎么跑

### 环境

- Linux + NVIDIA GPU（实验用单张 RTX 4090），Python 3.12。
- **verl** 锁定提交 `3c6d9b4`（见 `configs/verl-source.json`）。用 `scripts/prepare_verl.py` 下载到 `third_party/verl/`，该目录不纳入仓库。
- **OpenSandbox server 1.2.0**，server 配置见 `configs/osb/`（实验用 `server.rootless-ssd.toml`，端口 18091），rootless Docker 启动示例见 `configs/rootless/`。
- **Redis**：执行层默认连 `redis://127.0.0.1:6390/0`。
- 训练脚本会读取仓库根目录的 `.env.osb`（OpenSandbox 连接配置，不纳入仓库），模型放在 `models/`，数据和产物放在 `artifacts/`。

### 单元测试

```bash
third_party/verl/.venv/bin/python -m pytest -q tests/
```

`tests/` 里共 58 个测试函数。其中 `test_adv_*` 等用合成 batch 检查优势计算，依赖 verl。`test_osb_tool.py`、`test_layer_tokens.py`、`test_layer_deadline.py`、`test_faults.py` 需要本机的 OpenSandbox 和 / 或 Redis。

### 复现 D27 正式实验

```bash
PYTHONPATH=.:scripts:artifacts/d24/r1-full-screen/judge-deps third_party/verl/.venv/bin/python scripts/make_d27_5task_mix.py artifacts/d24/d27-5task-data
```

```bash
bash scripts/run_d27_5task_formal.sh
```

第一步生成五类混合数据集（需要 `reasoning_gym`；脚本自带的用法里还把服务器上的判分依赖目录 `artifacts/d24/r1-full-screen/judge-deps` 加进了 `PYTHONPATH`，这个目录不在仓库里），第二步按三策略 × 多种子队列训练，每个运行内部调用 `scripts/run_d24_policy.sh`。汇总脚本是 `scripts/summarize_d27_5task.py`。这些脚本是在实验服务器上直接使用的，路径和端口都按那台机器写死，换机器需要先改。

## 局限

- **只在单机上验证**：OpenSandbox、Redis、训练都在同一台机器上，最多 8 个工具实例并发，没做多节点。
- **全局并发令牌不是原创**：verl 旧版 `SandboxFusionTool` 用 Ray 具名 actor 做过全局信号量。执行层的贡献在于背压、deadline、错误分类和重试**组合起来**以后，在同一后端、带故障注入时的对照，详见 [选型调研](docs/选型调研.md)。
- **种子数少**：D27 对原生 verl 的显著性只在 n=3（df=2）下成立；`exclude_min_k` 对 `mask_only` 的 5 种子区间跨 0。
- **模型和任务规模小**：Qwen3-1.7B + LoRA，5 类代码工具题，45 步。
- `grpo_validity_mode="unrecovered"`（只剔除故障后没有恢复的样本）只做了离线复算，还没有在可恢复故障下重新训练验证。

## 致谢

- [verl](https://github.com/verl-project/verl)：RL 训练框架与多轮工具调用 agent loop。
- [OpenSandbox](https://github.com/opensandbox-group/OpenSandbox)：沙箱 server、execd 与 Python SDK。
- [Reasoning-Gym](https://github.com/open-thought/reasoning-gym)：D27 中 3 道公开题的生成器与判分（`reasoning_gym` 0.1.21）。
