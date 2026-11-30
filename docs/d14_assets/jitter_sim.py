import random, heapq, statistics
# 模型：N 个客户端在 t=0 同时发请求；服务端每 10ms 一个窗口，每个窗口最多处理 K 个，超出的失败，客户端退避后重试
BASE, CAP, WIN, K = 10.0, 2000.0, 10.0, 5

def none_(a, prev):   return min(CAP, BASE * 2 ** a)
def full(a, prev):    return random.uniform(0, min(CAP, BASE * 2 ** a))
def equal(a, prev):   t = min(CAP, BASE * 2 ** a); return t / 2 + random.uniform(0, t / 2)
def decor(a, prev):   return min(CAP, random.uniform(BASE, prev * 3))

def sim(policy, n, seed):
    random.seed(seed)
    ev = [(0.0, i, 0, BASE) for i in range(n)]      # (时刻, 客户端, 第几次重试, 上次 sleep)
    heapq.heapify(ev); calls = 0; done_t = 0.0; slots = {}
    while ev:
        t, i, a, prev = heapq.heappop(ev); calls += 1
        w = int(t // WIN)
        if slots.get(w, 0) < K:
            slots[w] = slots.get(w, 0) + 1; done_t = max(done_t, t)
        else:
            s = policy(a, prev); heapq.heappush(ev, (t + s, i, a + 1, s))
    return calls, done_t

for n in (50, 200):
    print(f"{n} 个客户端同时到，服务端每 10ms 最多处理 {K} 个（理论最短 {n/K*WIN:.0f}ms）")
    for name, p in [("不加 jitter", none_), ("Full jitter", full), ("Equal jitter", equal), ("Decorrelated", decor)]:
        r = [sim(p, n, s) for s in range(20)]
        print(f"  {name:13s} 总请求数 {statistics.mean(x[0] for x in r):7.0f}   全部完成用时 {statistics.mean(x[1] for x in r):7.0f} ms")
