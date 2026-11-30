class TokenBucket:
    def __init__(self, rate, cap):
        self.rate = rate
        self.cap = cap

        self.tokens = cap
        self.last = 0

    def allow(self, t):

        elapsed = t - self.last

        #补充令牌, 惰性补充
        self.tokens = min(self.cap, elapsed * self.rate)

        #更新时间
        self.last = t

        if self.tokens >= 1:
            self.tokens -= 1
            return True

        return False

class LeakyBucketMeter:
    def __init__(self, rate, cap):
        self.rate = rate
        self.cap = cap

        self.water = 0
        self.last = 0

    def allow(self, t):

        elapsed = t - self.last

        self.water = max(0, self.water - elapsed * self.rate)

        self.last = t

        if self.water + 1 <= self.cap:
            self.water += 1
            return True

        return False

from collections import deque
from fractions import Fraction

class LeakyBucketQueue:
    def __init__(self, rate, capacity):
        #每次输出的时间间隔
        self.interval = Fraction(1,1) / rate

        #等待队列的最大容量
        self.capacity = capacity

        #请求队列,存（请求 ， 到达时间）
        self.queue = deque()

        #下次运行输出的时间
        self.next_output_time = Fraction(0)

        self.accepted = 0
        self.droupped = 0

        #记录已经处理的请求
        self.processed = []

    def _drain(self, now):
        #把已经到达处理时间的请求全部输出
        while (self.queue and self.next_output_time <= now):
            request, arrival_time = self.queue.popleft()

            self.processed.append((request, self.next_output_time))

            self.next_output_time += self.interval

    def submit(self, request, now):

        #处理之前已经入队，现在到达处理时间的请求
        self._drain(now)

        #如果输出端空闲，立即处理(处理刚来的请求)
        if not self.queue and now >= self.next_output_time:
            self.processed.append((request, now))
            self.next_output_time  = now + self.interval

            self.accepted += 1

            return True
        #输出端忙碌，请求进入等待队列
        if len(self.queue) < self.capacity:
            self.queue.append((request, now))
            self.accepted += 1
            return True

        #队列满了
        self.droupped += 1
        return False

class FixedWindow:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window

        self.window_id = None
        self.count = 0

    def allow(self, t):
        current_window = int(t // self.window)

        if current_window != self.window_id:
            self.window_id = current_window
            self.count = 0

        if self.count < self.limit:
            self.count += 1
            return True

        return False

class SlidingWindowCounter:
    def __init__(self, limit, window):
        self.limit = limit
        self.window = window

        self.window_id = None

        self.previous_count = 0
        self.current_count = 0

    def allow(self, t):
        current_window = int(t // self.window)

        #进入新窗口
        if self.window_id is None:
            self.window_id = current_window

        #进入相邻的新窗口则迁移计数，否则前一个的值为0
        elif current_window != self.window_id:
            if current_window == self.window_id + 1:
                self.previous_count = self.current_count
            else:
                self.previous_count = 0

            self.courrent_count = 0
            self.window_id = current_window

        #计算当前窗口以及过去的比例
        #window是秒数
        elapsed = t - current_window * self.window

        ratio = elapsed / self.window

        #估算最近窗口的请求数量
        #其实就是前窗口比例（按时间的比例） + 现在的请求数量。看是否大于limit
        estimated = self.previous_count * (1 - ratio) + self.current_count

        if estimated < self.limit:
            self.current_count += 1
            return True

        return False

import asyncio
import redis.asyncio as redis

#lua 脚本
TOKEN_BUCKET_LUA = """
-- KEYS[1]:令牌桶 redis key
-- ARGV[1]: rate 每秒多少令牌
-- ARGC[2]: capacity,桶最大容量
-- ARGV[3]: cost 本次请求消耗多少令牌

local key = KEYS[1]

local rate = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local cost = tonumber(ARGV[3]) or 1

-- 1.参数校验
if not rate or rate <= 0 then 
    return redis.error_replay("invalid rate")
end

if not capacity or capacity <= 0 then
    return redis.error_replay("invalid capacity")
end

if not cost or cost <= 0 then
    return redis.error_replay("invalid cost")
end

-- 2. 获取redis服务器当前时间ms
local time = redis.call("TIME")

local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)

-- 3. 读取redis中令牌桶状态
local data = redis.call(
    "HMGET", 
    key,
    "tokens",
    "last_ms"
)
local tokens = tonumber(data[1])
local last = tonumber(data[2])

-- 4, 第一次请求，初始化满桶
if tokens == nil then
    tokens = capacity
end

if last == nill then
    last = now
end

-- 放防止时间回拨
if now < last then
    now = last
end

-- 5.  计算距离上次更新时间
local elapsed = now - last

-- 6. 补充令牌
tokens = math.min(
    capacity,
    tokens + elapsed * rate / 1000
)

--7. 判断是否允许请求
local allowed = 0


"""