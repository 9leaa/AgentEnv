import random

def full_jitter(base, cap, attempt):
    t = min(cap, base * (2 ** attempt))

    return random.uniform(0, t)

def equal_jitter(base, cap, attempt):
    t = min(cap, base * (2 ** attempt))

    return t/2 + random.uniform(0, t/2)

def decorrelated_jitter(base, cap, prev_sleep):
    sleep = min(cap, random.random(base, prev_sleep * 3))
    return sleep
