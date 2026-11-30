# D11 asyncio：TaskGroup 与 gather（完整版）

> 环境：406 上的 Python 3.12.15（`.venv-osb`）。
> - **[实测 xx]**：出自 `docs/d11_assets/demo_group.py` 里的对应 case，在 406 上跑过，输出原样贴在文中。运行方式：`.venv-osb/bin/python demo_group.py g1 t1`，不带参数就全部跑一遍。
> - **[源码]**：出自 3.12.15 的 `asyncio/taskgroups.py` 或 `asyncio/tasks.py`。
>
> 前置知识：《asyncio 取消与超时（完整版）》第 3 节，讲取消是怎么传播的。

## 0. 先想清楚要解决什么问题

同时跑 N 个子任务，你需要回答四个问题：

1. 怎么拿到所有子任务的结果？
2. **其中一个失败了，其他的怎么办**：继续跑，还是停下来？
3. 失败的异常怎么交给调用方？如果有好几个失败呢？
4. 调用方自己被取消了，子任务会怎样？

`gather` 和 `TaskGroup` 对这四个问题的回答不一样。下面先分别讲清楚两者，最后放一张对比表。

---

## 1. `asyncio.gather(*aws, return_exceptions=False)`

### 1.1 机制（[源码] `tasks.py` 中 gather 的 docstring 和 `_done_callback`）

- 传进来的协程会先被包成 Task。gather 返回一个外层 Future（`_GatheringFuture`），并给每个子任务挂一个完成回调。
- 结果列表的**顺序和传入的顺序一致**，和完成的先后无关。
- **`return_exceptions=False`（默认）**：只要有一个子任务抛出异常，就立刻把这个异常设到外层 Future 上，调用方马上收到它。**其他子任务既不会被取消，也没有人再等它们**，它们会在后台继续跑。
- **`return_exceptions=True`**：每个子任务都跑到结束，异常对象直接作为结果放进列表里。
- **外层被取消**（调用方 Task 被 cancel，或者直接调用 `gather_future.cancel()`）：所有还没完成的子任务都会被取消。
- **单独某个子任务被取消**：被当作「这个子任务抛出了 `CancelledError`」处理，外层**不会**被取消，也就不会连带取消其他子任务。docstring 的原话是："This is to prevent the cancellation of one child to cause other children to be cancelled."

### 1.2 实测

[实测 g1] 默认模式下，A 在 0.1 s 时失败，B 要跑 0.5 s：
```
[0.10s] A: 抛出 ValueError
[0.10s] 调用方收到 ValueError('A') | B 此时 done = False
[0.50s] B: 完成
[0.70s] B 最后 cancelled = False result = B
```
调用方在 0.1 s 就收到了异常，往下走了；B 没有被取消，在后台一直跑到完成。**如果 B 是一个占着沙箱的 rollout，这就是一个没人管的任务**：它的结果没人要，它出的错也没人看（参见取消篇的关键点 3：Task 抛出的异常没人取回）。

[实测 g2] `return_exceptions=True`：
```
[0.10s] B: 抛出 ValueError
[0.20s] C: 完成
[0.30s] A: 完成
[0.30s] 结果: ['A', ValueError('B'), 'C']
```
三个任务都跑完了，结果按传入顺序排列。调用方要自己用 `isinstance(r, BaseException)` 逐个检查。

[实测 g3] 外层被取消，A、B 两个子任务都在 0.1 s 被取消。

[实测 g4] 单独取消子任务 A：
```
return_exceptions=True 结果: [CancelledError(''), 'B']
return_exceptions=False：调用方收到 CancelledError，B2 done = False   ← B2 之后照样跑完
```
要注意第二行：默认模式下，**调用方收到了 `CancelledError`，但调用方自己并没有被取消**。如果上层代码把这个 `CancelledError` 当成「我被取消了」，就会判断错误。

### 1.3 gather 的问题

- 默认模式下，失败会留下一批没人管的任务，而且只能报告**第一个**异常，其余异常都丢了。
- `return_exceptions=True` 能拿到全部结果，但它把 `CancelledError` 也当成普通结果收进列表。调用方得分清「子任务被取消」和「我自己被取消」是两回事。
- 所有子任务都不会因为别人失败而被**主动取消**。想要「一个失败，全部停下」，只能自己写。

---

## 2. `asyncio.TaskGroup`（3.11+）

### 2.1 用法
```python
async with asyncio.TaskGroup() as tg:
    t1 = tg.create_task(work(1))
    t2 = tg.create_task(work(2))
# 走到这里时，所有子任务一定都已经结束了
print(t1.result(), t2.result())
```
**核心保证：离开 `async with` 时，组里所有的子任务都已经结束。** 不会有任务被落在后台继续跑，这就是所谓的「结构化并发」。

### 2.2 机制（[源码] `taskgroups.py`）

- `create_task` 会给每个子任务挂上 `_on_task_done` 回调（第 172 行起）。
- **某个子任务抛出了异常**（被取消不算），在 `_on_task_done` 里（第 218 行起）：
  1. 把异常记进 `_errors`；
  2. 调用 `_abort()`：取消组里所有还没完成的子任务；
  3. **同时取消父任务**（`self._parent_task.cancel()`），标记 `_parent_cancel_requested = True`。这样可以打断 `async with` 块里正在 `await` 的代码，比如块里还在 `await` 别的东西。
- **退出时**，`_aexit`（第 82 行起）：
  1. 如果块本身抛出了异常（比如 `async with` 里的代码出错），也调用 `_abort()`，取消所有子任务；
  2. **用 while 循环等待，直到 `_tasks` 为空**，也就是所有子任务都真正结束，包括它们 `finally` 里的清理；
  3. 如果第 3 步之前取消过父任务，就调用 `uncancel()` 把计数还回去。如果计数归零，说明这次取消是组内部发起的，不会作为 `CancelledError` 往外抛；
  4. 子任务里出现了 `KeyboardInterrupt` 或 `SystemExit`，就直接抛出这一个异常；
  5. 如果有外部的取消，而且没有任何子任务出错，就往外抛 `CancelledError`；
  6. 否则把所有异常打包成 `BaseExceptionGroup('unhandled errors in a TaskGroup', errors)` 抛出。如果里面全是 `Exception`，它会自动变成 `ExceptionGroup`。

### 2.3 实测

[实测 t1] A 在 0.1 s 时失败，B 被取消后要清理 0.3 s：
```
[0.10s] A: 抛出 ValueError
[0.10s] B: 被取消
[0.10s] C: 被取消
[0.40s] B: 清理完
[0.40s] except* ValueError 收到: (ValueError('A'),)
```
B 和 C 立刻被取消。异常在 **0.4 s** 才交给调用方，因为要等 B 清理完。这正是第 2.2 节第 2 步「一直等到所有子任务结束」。

[实测 t2] 两个子任务同时失败，一个 `ValueError`，一个 `TypeError`：两个异常都在同一个 ExceptionGroup 里，可以用两个 `except*` 分别处理：
```
ValueError 组: (ValueError('A'),)
TypeError 组: (TypeError('T'),)
```

[实测 t3] `async with` 块里的代码自己抛出 `KeyError`：子任务 A 被取消，调用方收到 `(KeyError('块里出错'),)`。注意，**即使出错的是块本身，异常也会被包进 ExceptionGroup**。

[实测 t4] 外部取消了包着 TaskGroup 的那个 Task：A、B 都被取消，向外抛出的是 **`CancelledError`，不是 ExceptionGroup**。取消信号不会被包装起来，上层可以照常识别。

[实测 t5] 某个子任务把取消吞掉了，又睡了 1 s 才返回：
```
[0.10s] A: 抛出 ValueError
[0.10s] stubborn: 吞掉取消，再睡 1s
[1.10s] ExceptionGroup 到这时才抛出
```
TaskGroup 必须等它自己结束才能退出。**一个吞掉取消的子任务，能把整个组拖住。** 这是第 4 节（取消篇）「不能吞 `CancelledError`」在这里的具体后果。

### 2.4 `except*` 与 ExceptionGroup（3.11+）

- 普通的 `except ValueError` **接不住** ExceptionGroup，因为 ExceptionGroup 本身不是 ValueError。要么写 `except* ValueError`，要么写 `except ExceptionGroup as eg`，再自己遍历 `eg.exceptions`。
- `except*` 会把组里匹配的那部分异常拆出来交给这个分支；一个组可以同时触发多个 `except*` 分支（[实测 t2]）。没有被任何分支匹配的剩余异常，会继续往外抛。
- `except*` 里不能写 `return`、`break`、`continue`（语法规定）。

---

## 3. 对比

| 问题 | `gather`（默认） | `gather(return_exceptions=True)` | `TaskGroup` |
|---|---|---|---|
| 一个失败后，其他子任务 | **继续跑，没人等**（g1） | 继续跑到完（g2） | **全部取消**，然后等它们清理完（t1） |
| 调用方拿到什么 | 第一个异常，其余丢失 | 结果列表，异常混在里面 | ExceptionGroup，包含**所有**异常（t2） |
| 调用方什么时候拿到 | 第一个失败的那一刻 | 全部完成后 | 所有子任务结束后（含清理时间） |
| 调用方被取消 | 取消所有子任务（g3） | 同左 | 取消所有子任务，往外抛 `CancelledError`（t4） |
| 单独一个子任务被取消 | 调用方收到 `CancelledError`，但自己没被取消（g4） | 作为结果放进列表（g4） | 不算失败，其他子任务继续 |
| 离开后还有没有后台任务 | **可能有** | 没有 | **保证没有** |
| 动态加任务 | 不行，参数一次传完 | 不行 | 可以，块内随时 `tg.create_task` |

**怎么选**：
- 想要「一个失败，全部停下」，而且必须保证没有残留任务：用 **TaskGroup**。
- 想要「各跑各的，一个失败不影响其他」：也推荐用 TaskGroup，但**每个子任务自己把业务异常兜住，转换成结果对象**（见第 4 节）。这样既不会拖垮整批，又保留了 TaskGroup 的「不留残留任务」保证。
- `gather(return_exceptions=True)` 能达到同样效果，但要小心结果列表里的 `CancelledError`。

---

## 4. 落到项目上

### 4.1 「一个失败不拖垮整批」的写法 [实测 t6]
```python
async def safe(name, ...):
    try:
        return ("ok", await job(name, ...))
    except Exception as e:            # 只兜业务异常；CancelledError 是 BaseException，照常往上传
        return ("error", repr(e))

async with asyncio.TaskGroup() as tg:
    ts = [tg.create_task(safe(...)) for ...]
results = [t.result() for t in ts]    # [('ok','A'), ('error',"ValueError('B')"), ('ok','C')]
```
这就是 D12 假 LLM 负载器、D14 执行层要用的形态：每条轨迹的失败都记成一个状态，整批照常跑完。外部取消（比如 step 超时）仍然能把整批停下来。

### 4.2 verl 自己怎么写的（[源码] `third_party/verl` commit 3c6d9b4）

- `verl/experimental/agent_loop/tool_agent_loop.py:321`：同一轮的多个工具调用用 `asyncio.gather(*tasks)` 并发执行，用的是默认模式。但每个 `_call_tool` 内部（第 489 行起）都写了 `except Exception` → 返回一段错误文本，`finally` 里调用 `tool.release`，也就是 4.1 的写法。所以单个工具出错，不会让 gather 抛出异常。
- `verl/experimental/agent_loop/agent_loop.py:685`：一个 worker 上的所有轨迹用 `asyncio.gather(*tasks)` 并发执行，也是默认模式。按第 1 节的语义：**如果某条轨迹抛出了没被兜住的异常，gather 会立刻把它往上抛，同一批的其他轨迹不会被取消，还会在后台继续跑。** 至于这个异常往上怎么处理，见项目记忆里关于 verl 失败处理的核实结论，这里不展开。

### 4.3 对执行层（C 组）的启示

- 每个工具调用、每条轨迹的失败，都应该在**最近的一层**转换成一个状态（ok / code_error / timeout / infra_error），不要让异常一路漏到 gather。
- 需要「整批一起停」的场景，比如 step 超时，用外层取消来实现，配合 TaskGroup 保证不会留下残留任务。
- 每个子任务的 `finally` 都要保证能释放沙箱。TaskGroup 会等这些清理做完，所以清理慢，整批就慢（t1）；如果有子任务吞掉取消，整批会被它卡住（t5）。

---

## 5. 自查题（附答案）

1. **`gather` 默认模式下，第一个子任务失败后，其他子任务会怎样？**
   不会被取消，会在后台继续运行，但已经没有人等它们的结果了。调用方只能拿到第一个异常（g1）。

2. **怎么让 `gather` 在一个失败后把其他子任务全部停下？**
   gather 本身做不到。你得捕获异常，再手动取消剩下的 Task；或者直接改用 TaskGroup。

3. **`gather(return_exceptions=True)` 的结果列表里出现了 `CancelledError`，说明什么？**
   说明某个子任务被单独取消了，并不代表调用方自己被取消（g4）。调用方要是自己被取消，就不会拿到结果列表，而是直接收到 `CancelledError`（g3）。

4. **TaskGroup 里一个子任务失败，异常什么时候交给调用方？**
   要等其他子任务全部被取消、并且执行完各自 `finally` 里的清理以后（t1 里是 0.4 s，而不是 0.1 s）。

5. **为什么 `except ValueError` 接不住 TaskGroup 里抛出的 ValueError？**
   因为 TaskGroup 抛出的是 ExceptionGroup，ValueError 被包在它里面，组本身不是 ValueError。要用 `except* ValueError`，或者 `except ExceptionGroup`。

6. **TaskGroup 失败时，是怎么打断 `async with` 块里正在 `await` 的代码的？**
   它对父任务调用 `cancel()`，块里正在 `await` 的地方就会收到 `CancelledError`。退出时再用 `uncancel()` 把计数还回去，所以这次取消不会作为 `CancelledError` 漏到外面。

7. **外部取消了一个正在跑 TaskGroup 的 Task，外面收到的是什么？**
   是 `CancelledError`，不是 ExceptionGroup（t4）。

8. **一个子任务吞掉了 `CancelledError`，会对 TaskGroup 造成什么影响？**
   TaskGroup 必须等它自己结束才能退出。如果它一直不结束，整个组就一直卡着（t5）。

9. **项目里希望「一条轨迹失败，不影响同批其他轨迹」，该怎么写？**
   用 TaskGroup，每个子任务内部 `except Exception`，把异常转换成结果对象；`CancelledError` 不要去接，让它照常传播（t6）。
