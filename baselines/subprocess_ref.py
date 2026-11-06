"""子进程参照（D5–6）：固定可信负载 + 假 LLM 延迟，在本机子进程里执行工具调用。

这是亮点 ① 的参照组：没有沙箱、没有网络，只有 fork/exec 一个 Python 解释器的开销，
用来给后续 OpenSandbox 直接接入 / 执行层两组提供"最低开销"的下界。

一条轨迹 = TURNS 轮 [假 LLM 生成 -> 工具调用]。所有轨迹同时发出（与 verl 一次发一个 batch 一致），
假 LLM 受 LLM_SLOTS 个并发槽位限制（模拟 vLLM max_num_seqs），工具受 TOOL_CONCURRENCY 限制。
只用标准库，单进程单调时钟（time.monotonic）。

输出（--out 目录）：
  calls.jsonl        每次工具调用一行：阶段起止、状态、错误类别、是否注入故障
  trajectories.jsonl 每条轨迹一行：总耗时、工具等待、是否可用于训练
  summary.json       汇总：batch_wall_time、分位数（nearest-rank）、失败/超时率、有效轨迹吞吐

用法：python3 -I baselines/subprocess_ref.py --out DIR [--tasks 1000 --turns 3 --tool-concurrency 16
      --llm-slots 64 --timeout 2.0 --fault-rate 0.0 --seed 42]
"""
import argparse, asyncio, json, math, os, platform, random, signal, sys, time, uuid

# ---------- 固定可信负载 ----------
# 三种工具代码，全部由种子决定参数；"loop" 的规模取对数正态，制造自然长尾。
def make_call(rng: random.Random) -> tuple[str, str]:
    kind = rng.choices(['calc', 'loop', 'io'], weights=[5, 4, 1])[0]
    if kind == 'calc':  # 类 GSM8K 的算式
        a, b, c, d = (rng.randint(2, 999) for _ in range(4))
        return kind, f'print(({a}*{b}+{c})//{d})'
    if kind == 'loop':  # CPU 计算，规模 ~1e4..1e6，中位数约 5e4
        k = int(min(2e6, math.exp(rng.gauss(math.log(5e4), 1.0))))
        return kind, f'print(sum(i*i for i in range({k})))'
    ms = rng.randint(5, 50)  # 模拟读文件/等 IO
    return kind, f'import time; time.sleep({ms / 1000}); print("io ok")'

# 注入的故障：按种子精确选出任务和轮次，三类各占三分之一。
FAULT_CODE = {
    'infra': 'import os, signal; os.kill(os.getpid(), signal.SIGKILL)',  # 进程被外部杀掉（如 OOM）
    'timeout': 'import time; time.sleep(60)',                            # 卡死，超过步级截止时间
    'code_error': 'print(1/0)',                                          # 模型写错代码
}
EXPECTED = {'infra': 'infra_error', 'timeout': 'timeout', 'code_error': 'code_error'}

def build_workload(n, turns, fault_rate, seed):
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        calls = [make_call(rng) for _ in range(turns)]
        llm = [min(2.6, math.exp(rng.gauss(math.log(0.5), 0.5))) for _ in range(turns)]  # 秒；上限≈D3 截到 512 token 的最长生成
        tasks.append({'task_id': i, 'calls': calls, 'llm_s': llm, 'fault': None, 'fault_turn': None})
    n_fault = round(n * fault_rate)
    picked = rng.sample(range(n), n_fault)
    kinds = list(FAULT_CODE)
    for j, i in enumerate(picked):
        tasks[i]['fault'] = kinds[j % 3]
        tasks[i]['fault_turn'] = rng.randrange(turns)
    return tasks

# ---------- 执行器 ----------
class SubprocessExecutor:
    """接口对齐 verl BaseTool 的 execute：给代码，返回结果和分类。"""

    def __init__(self, concurrency, timeout):
        self.sem = asyncio.Semaphore(concurrency)
        self.timeout = timeout
        self.live = set()

    async def execute(self, code):
        rec = {'t_submit': time.monotonic()}
        async with self.sem:
            rec['t_start'] = time.monotonic()
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, '-I', '-c', code, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, start_new_session=True)
            except OSError as e:  # fork/exec 失败：基础设施故障
                rec.update(t_end=time.monotonic(), status='infra_error', error=f'spawn: {e}')
                return rec
            self.live.add(proc.pid)
            rec['t_spawned'] = time.monotonic()
            try:
                out, err = await asyncio.wait_for(proc.communicate(), self.timeout)
                rc = proc.returncode
                if rc == 0:
                    rec.update(status='ok', stdout=out.decode()[-200:])
                elif rc < 0:  # 被信号杀死，不是模型的错
                    rec.update(status='infra_error', error=f'signal {-rc}')
                else:
                    rec.update(status='code_error', error=err.decode().strip().splitlines()[-1][:200])
            except asyncio.TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)  # 杀整个进程组，防止孙进程残留
                await proc.wait()
                rec.update(status='timeout', error=f'>{self.timeout}s')
            finally:
                self.live.discard(proc.pid)
            rec['t_end'] = time.monotonic()
            return rec

# ---------- 轨迹 ----------
async def run_trajectory(task, ex, llm_sem, run_id, t0, calls_out):
    tr = {'run_id': run_id, 'task_id': task['task_id'], 'fault': task['fault'], 't_start': time.monotonic() - t0,
          'llm_s': 0.0, 'llm_queue_s': 0.0, 'tool_s': 0.0, 'status': 'ok'}
    for turn, ((kind, code), llm_s) in enumerate(zip(task['calls'], task['llm_s'])):
        q = time.monotonic()
        async with llm_sem:  # 假 LLM：占一个生成槽位并 sleep
            s = time.monotonic()
            await asyncio.sleep(llm_s)
        tr['llm_queue_s'] += s - q
        tr['llm_s'] += time.monotonic() - q
        injected = task['fault_turn'] == turn
        if injected:
            kind, code = 'fault_' + task['fault'], FAULT_CODE[task['fault']]
        r = await ex.execute(code)
        tr['tool_s'] += r['t_end'] - r['t_submit']
        calls_out.append({
            'run_id': run_id, 'request_id': uuid.uuid4().hex[:12], 'task_id': task['task_id'], 'turn': turn,
            'kind': kind, 'injected': injected, 'status': r['status'], 'error': r.get('error'),
            'submit': r['t_submit'] - t0, 'start': r['t_start'] - t0,
            'spawned': r['t_spawned'] - t0 if 't_spawned' in r else None, 'end': r['t_end'] - t0,
            'queue_s': r['t_start'] - r['t_submit'], 'exec_s': r['t_end'] - r['t_start'],
            'spawn_s': r['t_spawned'] - r['t_start'] if 't_spawned' in r else None,
        })
        if r['status'] in ('infra_error', 'timeout'):  # 环境失效：轨迹作废，不再继续
            tr['status'] = r['status']
            break
        if r['status'] == 'code_error':  # 模型错误：报错会作为工具结果返回给模型，轨迹仍有效
            tr['status'] = 'ok_with_code_error'
    tr['t_end'] = time.monotonic() - t0
    tr['wall_s'] = tr['t_end'] - tr['t_start']
    tr['tool_wait_share'] = tr['tool_s'] / tr['wall_s']
    tr['usable'] = tr['status'] in ('ok', 'ok_with_code_error')
    return tr

def children(pid):
    """本进程尚存的子进程（含僵尸），读 /proc，避免为检查再 fork 一个进程。"""
    if not os.path.isdir('/proc'):
        return []
    out = []
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                stat = open(f'/proc/{d}/stat').read()
            except OSError:
                continue
            fields = stat.rsplit(')', 1)[1].split()
            if int(fields[1]) == pid:
                out.append((int(d), fields[0]))
    return out

def pct(xs, p):  # nearest-rank
    xs = sorted(xs)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)] if xs else None

def dist(xs):
    return {'n': len(xs), 'mean': sum(xs) / len(xs) if xs else None,
            **{f'p{p}': pct(xs, p) for p in (50, 90, 99)}, 'max': max(xs) if xs else None}

async def main(a):
    os.makedirs(a.out, exist_ok=True)
    run_id = f'{time.strftime("%Y%m%dT%H%M%S")}-{os.getpid()}'
    tasks = build_workload(a.tasks, a.turns, a.fault_rate, a.seed)
    # 预热：解释器冷启动不计入正式批次
    warm = SubprocessExecutor(1, 10)
    for _ in range(5):
        await warm.execute('print(1)')
    ex = SubprocessExecutor(a.tool_concurrency, a.timeout)
    llm_sem = asyncio.Semaphore(a.llm_slots)
    calls = []
    t0 = time.monotonic()
    trs = await asyncio.gather(*(run_trajectory(t, ex, llm_sem, run_id, t0, calls) for t in tasks))
    wall = time.monotonic() - t0
    # 清理验证：执行器记录的进程都已回收，且没有残留子进程
    leftover = children(os.getpid())
    with open(f'{a.out}/calls.jsonl', 'w') as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + '\n' for c in calls)
    with open(f'{a.out}/trajectories.jsonl', 'w') as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + '\n' for t in trs)
    st = lambda s: sum(c['status'] == s for c in calls)
    usable = [t for t in trs if t['usable']]
    summary = {
        'run_id': run_id, 'config': vars(a), 'python': sys.version.split()[0], 'host': platform.node(),
        'cpu_count': os.cpu_count(), 'percentile_method': 'nearest-rank',
        'batch_wall_time_s': wall,
        'n_trajectories': len(trs), 'n_usable': len(usable),
        'usable_traj_per_s': len(usable) / wall,
        'traj_status': {s: sum(t['status'] == s for t in trs) for s in sorted({t['status'] for t in trs})},
        'n_calls': len(calls), 'call_status': {s: st(s) for s in ('ok', 'code_error', 'timeout', 'infra_error')},
        'injected': {k: sum(c['injected'] and c['kind'] == 'fault_' + k for c in calls) for k in FAULT_CODE},
        'misclassified_injections': sum(c['injected'] and c['status'] != EXPECTED[c['kind'][6:]] for c in calls),
        'fail_rate_traj': 1 - len(usable) / len(trs),
        'timeout_rate_call': st('timeout') / len(calls),
        'traj_wall_s': dist([t['wall_s'] for t in trs]),
        'traj_wall_usable_s': dist([t['wall_s'] for t in usable]),
        'tool_step_s': dist([c['end'] - c['submit'] for c in calls]),
        'tool_step_ok_s': dist([c['end'] - c['submit'] for c in calls if c['status'] == 'ok']),
        'tool_queue_s': dist([c['queue_s'] for c in calls]),
        'tool_exec_s': dist([c['exec_s'] for c in calls]),
        'spawn_s': dist([c['spawn_s'] for c in calls if c['spawn_s'] is not None]),
        'llm_queue_s_per_traj': dist([t['llm_queue_s'] for t in trs]),
        'tool_wait_share': dist([t['tool_wait_share'] for t in trs]),
        'leftover_children': len(leftover), 'live_tracked': len(ex.live),
    }
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in ('batch_wall_time_s', 'n_usable', 'usable_traj_per_s', 'call_status',
                                              'misclassified_injections', 'leftover_children')}))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--tasks', type=int, default=1000)
    p.add_argument('--turns', type=int, default=3)
    p.add_argument('--tool-concurrency', type=int, default=16)
    p.add_argument('--llm-slots', type=int, default=64)
    p.add_argument('--timeout', type=float, default=2.0)
    p.add_argument('--fault-rate', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=42)
    asyncio.run(main(p.parse_args()))
