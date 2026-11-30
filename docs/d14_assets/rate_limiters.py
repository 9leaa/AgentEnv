from collections import deque

class TokenBucket:                      # 存：tokens, last
    def __init__(s, rate, cap): s.rate, s.cap, s.tokens, s.last = rate, cap, cap, 0.0
    def allow(s, t):
        s.tokens = min(s.cap, s.tokens + (t - s.last) * s.rate); s.last = t
        if s.tokens >= 1: s.tokens -= 1; return True
        return False

class LeakyBucket:                      # 存：water, last（当计量器用：超了就拒）
    def __init__(s, rate, cap): s.rate, s.cap, s.water, s.last = rate, cap, 0.0, 0.0
    def allow(s, t):
        s.water = max(0.0, s.water - (t - s.last) * s.rate); s.last = t
        if s.water + 1 <= s.cap: s.water += 1; return True
        return False

class FixedWindow:                      # 存：window_start, count
    def __init__(s, limit, win): s.limit, s.win, s.start, s.n = limit, win, 0.0, 0
    def allow(s, t):
        ws = (t // s.win) * s.win
        if ws != s.start: s.start, s.n = ws, 0
        if s.n < s.limit: s.n += 1; return True
        return False

class SlidingLog:                       # 存：窗口内每个请求的时间戳
    def __init__(s, limit, win): s.limit, s.win, s.q = limit, win, deque()
    def allow(s, t):
        while s.q and s.q[0] <= t - s.win: s.q.popleft()
        if len(s.q) < s.limit: s.q.append(t); return True
        return False

class SlidingCounter:                   # 存：上一窗口计数、本窗口计数（加权近似）
    def __init__(s, limit, win): s.limit, s.win, s.cur_start, s.cur, s.prev = limit, win, 0.0, 0, 0
    def allow(s, t):
        ws = (t // s.win) * s.win
        if ws != s.cur_start:
            s.prev = s.cur if ws - s.cur_start == s.win else 0
            s.cur_start, s.cur = ws, 0
        frac = (t - ws) / s.win
        est = s.prev * (1 - frac) + s.cur
        if est + 1 <= s.limit: s.cur += 1; return True
        return False

def run(name, lim, ts):
    ok = [t for t in ts if lim.allow(t)]
    return ok

mk = lambda: [("令牌桶 rate=5/s cap=5", TokenBucket(5, 5)), ("漏桶 rate=5/s cap=5", LeakyBucket(5, 5)),
              ("固定窗口 5/1s", FixedWindow(5, 1.0)), ("滑动日志 5/1s", SlidingLog(5, 1.0)),
              ("滑动计数 5/1s", SlidingCounter(5, 1.0))]

print("场景1：t=0 一次来 10 个，之后每 0.1s 来 1 个，到 t=2.0")
ts = [0.0]*10 + [round(0.1*i, 2) for i in range(1, 21)]
for name, lim in mk():
    ok = run(name, lim, ts)
    print(f"  {name:22s} 放行 {len(ok):2d}/{len(ts)}，t=0 放行 {sum(1 for t in ok if t==0.0)} 个")

print("场景2：窗口边界：t=0.90~0.98 来 5 个，t=1.00~1.08 来 5 个（0.2s 内 10 个）")
ts = [0.90,0.92,0.94,0.96,0.98,1.00,1.02,1.04,1.06,1.08]
for name, lim in mk():
    ok = run(name, lim, ts)
    print(f"  {name:22s} 放行 {len(ok):2d}/10")
