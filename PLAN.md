# AgentEnv 项目计划（40 天）

> 2026-10-25 经 Claude 与 Codex 在 relay #2–#5 商讨后修订。原"自研沙箱池 + overlayfs + 分级隔离"方案已废弃。

## 定位
方向：Agent Infra 中的 **Agent 训练环境与执行基础设施**。

AgentEnv = **verl 与 OpenSandbox 之间的环境执行层，以及环境失效对 RL 训练效率与数据正确性的实测**。

- 底层沙箱直接复用 OpenSandbox，不自研沙箱池。
- 同类工作已存在：OpenSandbox、SandboxFusion、OpenEnv、ProRL Agent（NVIDIA，已有 rollout 服务、调度、池化与轨迹构建）、kubernetes-sigs/agent-sandbox。"网关/执行层"只是组件名，不是创新点。
- 项目价值来自清晰的工程实现、公平对照和可复现实测；不承诺一定得到新的正向结论。

技术栈：Python / FastAPI / asyncio / Redis / Docker / OpenSandbox / verl（PostgreSQL 报表后置，先用原始 JSONL）。
资源：**所有服务、压测、假 LLM 基线和训练都在云端运行；Mac 仅做代码与配置准备。** 通用云端启动步骤见 `docs/CLOUD_SETUP.md`，实验口径见 `docs/MEASUREMENT.md`。

## 亮点
| 亮点 | 内容 | 证明数据 | 完成 |
|---|---|---|---|
| ① 同后端对照 | 同一 OpenSandbox 后端三组：A 直接接 verl（每次工具调用 create→execute→release）；B = A + OpenSandbox SDK 自带预热池（SandboxPoolAsync，更强的基线）；C = B + AgentEnv 执行层（Redis 跨 worker 全局并发令牌/背压、步级截止时间、错误分类、infra 故障重试一次）。子进程作参照；SandboxFusion 只做文档调研。对照必须带故障注入（沙箱创建失败、execd 变慢、OOM、并发冲高） | rollout 墙钟时间、有效轨迹吞吐（只计可用于训练的样本）、失败/超时率，正常与故障注入场景分开报告；GPU 等待归因作补充 | D16（假 LLM）/ D31（GPU） |
| ② 环境失效样本的语义与处理 | 区分基础设施故障、超时、模型代码错误；对比"仅 mask / 剔除出组统计 + mask / 丢组或补采样"；通过 `register_adv_est` 注册自定义优势估计器 | 合成 batch 单元测试证明污染与修复；GPU 上各策略的奖励曲线、有效样本量、组内统计、成功率、计算预算 | D23（单测）/ D31（GPU） |
| ③ 多后端有状态沙箱调度器（2026-12-08 负责人定为正式亮点） | 问题：沙箱后端挂了，轨迹不白跑。做法：轨迹级会话沙箱 + 会话路由（bounded-load 一致性哈希）+ Streams 任务队列 + 执行日志重放恢复 + epoch 围栏（旧 owner 不能再提交）。代码 `agentenv_sched/` | 会话恢复率、恢复时间、重复执行次数、双提交数 = 0、主从切换时 epoch 不回退；证据：`docs/runs/2026-12-04-调度器单机多后端模拟.md`、`docs/runs/2026-12-08-双节点.md`。、`docs/runs/2026-12-09-调度器补强.md`。12-09 补上 F8：按后端令牌（worker 和恢复重放都拿）；主从切换后冷却期（注入丢失令牌写入的实验里测）；回执丢失按 call_id 从内核取回；备用沙箱池。 | 单机 12-04；双节点（Mac + 406）12-08；补强 12-09 |
| ④ 隔离开销对比（可选，最后再做；原编号 ③） | runc vs gVisor（有 KVM 再加 Firecracker） | 开销百分比；11-28 冒烟已通过：`docs/runs/2026-11-28-亮点3-gVisor冒烟.md`（文件名沿用旧编号） | 12-09 已做容器级 + OSB 级三组对比（runc / systrap / KVM）：syscall、文件 IO 约 2×，CPU 无开销，每沙箱 +50 MiB，建沙箱无差别。`docs/runs/2026-12-09-亮点4-隔离开销.md`。Firecracker 未做 |

亮点 ② 的依据（已核对固定提交 `3c6d9b4` 的 `verl/trainer/ppo/core_algos.py` `compute_grpo_outcome_advantage`）：先按 index 汇总分数计算组均值/标准差，最后才乘 `response_mask`，所以只把失效轨迹 mask 清零，它的分数仍会污染同组其他轨迹的优势值。组内只剩 1 条时 mean=0、std=1，优势值等于原始分数，剔除后必须设最小组大小。基础设施故障默认不给负奖励（会错误惩罚模型），负奖励只作待检验策略；状态型工具重试要考虑重复执行副作用。
已有工作（2026-11-08 核对，详见 `docs/选型调研.md` 第四节）：verl v1 已处理 **session 级失败**（agent loop 抛异常 → 组标 `failure`，默认保留剩余轨迹，可选 `sync_refill_failed_groups` 整组补采样；另有 DAPO `filter_groups`）；ProRL Agent 把出错 rollout 排除出梯度（不区分原因）。但工具内的基础设施故障被 `ToolAgentLoop` 转成文本、session 正常结束，按模型错误打分；verl reward 路径的 SandboxFusion 也把沙箱错误记 0 分。所以 ② 的工作是**细化到工具调用层的错误分类 + 策略定量对比**，不是首创"剔除失效样本"；"丢组或补采样"先评估能否复用 `sync_refill_failed_groups`。做 ② 前要先查清 verl v1 缺失轨迹"下游补齐"后 GRPO 怎么算组统计。

亮点 ① 的依据（2026-11-06 核对 verl `3c6d9b4` 与 OpenSandbox `e489b76`）：verl 工具侧没有并发限制和超时（agent_loop 里没有 wait_for/Semaphore；旧版 SandboxFusionTool 曾用 Ray 全局信号量限流（rate_limit 默认 10），该提交已删除，所以"全局并发令牌"本身不算贡献，简历和面试要主动交代；工具抛出的异常一律变成 "Error executing tool" 文本，不区分原因；`max_parallel_calls` 只限单条轨迹每轮的调用数）。verl reward 路径的 SandboxFusion 另有 `max_concurrent`=64 信号量和 504 重试。OpenSandbox 已有（1.2.0 核对）：Python SDK 客户端预热池（不限总量，池空时直接新建或失败，不排队）、server 连接数上限（limit_concurrency 默认 1024，超出返回 503）、SDK 默认最多重试 3 次（429/502/503 只重试幂等请求，故创建不重试；但请求未发出的连接错误对所有方法都重试，含创建）、execd 单条命令超时。因此预热/复用沙箱不算本项目贡献；执行层的价值预计主要体现在压力和故障下，正常低并发时 C 可能不快于 B，如实报告。

始终保留的工程要求（不算亮点）：基础资源限制、网络限制、沙箱清理验证。

## 验收顺序
单轮训练 → 最小工具闭环 → 直接接入基线 → SDK 预热池基线 → 执行层与指标 → 失效处理策略 → 正式训练对比。每一步通过再进下一步。

## 每日节奏
上午学习 + 开发，下午开发，晚上 1 小时算法题（LeetCode Hot 100），睡前 30 分钟八股复习。
学习占比：前两周约 40%，之后约 20%。
每个学习块结束：把八股用自己的话写成答案（每题 3–5 句）。每个阶段结束：更新简历 + 复述本阶段项目八股。

## 排期

### D1–7｜RL 基础 + verl 冒烟 + 子进程参照
- D1–3 学习块｜LLM 后训练与 RL：PPO/GRPO 直觉、Ray。项目：云端跑通 verl GSM8K 单轮两步 GRPO（0.5B）。
  八股：RLHF 流程；PPO 的四个模型；GRPO 为何不要 critic；KL 惩罚作用；reward hacking；Ray task/actor/placement group。
- D4–6 学习块｜verl 架构与推理引擎：HybridFlow、AgentLoopManager/Worker、ToolAgentLoop、BaseTool、vLLM、chat template。项目：读 ToolAgentLoop/BaseTool；子进程参照（固定可信负载 + 假 LLM 延迟）。
  八股：PagedAttention；continuous batching；训推 colocate 取舍；response_mask；为何不能先解码再编码；工具结果如何拼进上下文。
- D7｜简历 v1（项目框架）；项目八股：为什么做、讲清一个 GRPO step、同类项目各做了什么。
- 检查点：GPU 路线受阻则转 CPU 云主机做假 LLM + 子进程，保留真实失败日志。平台不满足 R580/CUDA 13 时，可换经过验证的较旧 verl + CUDA 12 组合并重新锁定。

### D8–10｜OpenSandbox + 最小工具闭环 + 选型调研
- 学习块｜容器基础与 OpenSandbox：namespace、cgroups、容器 vs VM vs microVM、OpenSandbox 架构与 Python SDK。
- 项目：Docker 运行时部署 OpenSandbox → **最小闭环 verl BaseTool → OpenSandbox → 结果返回** → 选型调研文档（SandboxFusion / OpenSandbox / OpenEnv / ProRL Agent / agent-sandbox 的设计取舍）。
- 八股：namespace 种类；cgroups v1/v2；Firecracker 为何能几十毫秒启动；为什么不直接用 ProRL Agent 或 SandboxFusion。

### D11–16｜亮点 ①：直接接入基线 + 执行层 + 指标链路
- D11–13 学习块｜asyncio + FastAPI + Redis：事件循环、取消、TaskGroup、Semaphore、阻塞检测、Redis 计数/锁/租约。
  八股：GIL；run_in_executor；CancelledError；TaskGroup vs gather；FastAPI async def vs def；Redis 分布式锁与 Redlock 争议。手撕：带超时的并发限流器。
- D14–16 学习块｜背压与长尾：限流算法、背压、超时与重试、长尾延迟。
  项目：直接接入基线（A）与 SDK 预热池基线（B）→ 执行层（C：FastAPI、Redis 全局并发令牌/背压、步级截止时间、错误分类）→ 假 LLM 负载 + 故障注入下的三组同后端对照数据。
  八股：背压与 429；令牌桶/漏桶/滑动窗口；指数退避 + jitter；幂等；The Tail at Scale 与 hedged request；p99 统计口径。
- D16｜简历 v2（加亮点 ① 假 LLM 数据）；项目八股：为何同后端对照、有效轨迹吞吐怎么定义、为什么不能通过丢慢任务刷吞吐。

### D17–23｜亮点 ②：失效样本语义
- 学习块｜GRPO 优势计算细节：组归一化、Dr.GRPO、DAPO 动态采样、损失归一化方式。
- 项目：自定义优势估计器（`register_adv_est`）；合成 batch 单元测试证明"仅 mask"的污染与修复；故障注入（基础设施故障、超时、模型代码错误分别注入）；丢组/补采样策略。
- 八股：GRPO 优势怎么算；为什么 mask=0 不等于剔除；组内只剩 1 条怎么办；基础设施故障为何不该给负奖励；重试的副作用与幂等。
- D23｜简历 v3（加亮点 ② 单测结论），**开始投递**。

### D24–31｜GPU 正式实验
- 学习块｜异步 RL 与实验设计：同步 vs 异步 RL、off-policy、partial rollout、权重同步；公平对比、重复次数、分位数口径。
- 项目：同后端对照（直接接入 vs 执行层）；失效处理策略对比（含奖励曲线、有效样本量、组内统计）。按 `MEASUREMENT.md` 保留原始记录。
- 八股：奖励不涨如何排查；熵坍缩；环境故障是否引入训练偏差；1000 张 GPU 时怎么改。
- D31｜简历 v4（全部填实测值）。

### D32–34｜缓冲
GPU 环境、集成问题的缓冲（不保证够用）。有余力且 D28 前已领先，做可选亮点 ④（gVisor，原编号 ③）。

### D35–37｜成果包装
README（架构图、设计取舍、数据、复现步骤）、实验报告、简历定稿。系统设计题："支撑 1 万并发环境的平台"（K8s 调度、多机池化、跨机租约）。

### D38–40｜面试冲刺
全量八股复习 + 2–3 次模拟面试 + 集中投递。

## 规则
- 进度落后按此顺序削减：可选亮点 ④（gVisor） → PG 报表 → SandboxFusion 文档深度 → 最后才动 GPU 正式实验。
- 简历只写实测数字；"三层筛选判断"等经验只作规划假设，不当事实陈述。
- 失败、超时样本与成功样本并列报告，不只统计成功样本。
