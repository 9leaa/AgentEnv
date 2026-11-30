# stdev 除以 n-1，与 torch.std 一致
# 玩具版 DAPO Dynamic Sampling：只看「组过滤 + 补采样」这一件事
from statistics import mean, stdev

# 题库：每道题用一个固定的结果列表代替「让模型答 4 次」
POOL = {
    "q1": [1, 1, 1, 1],   # 太简单，全对
    "q2": [1, 0, 1, 0],   # 有对有错
    "q3": [0, 0, 0, 0],   # 太难，全错
    "q4": [1, 1, 0, 1],   # 有对有错
    "q5": [1, 1, 1, 1],   # 全对
    "q6": [0, 1, 0, 0],   # 有对有错
}

def advantage(scores):
    m, s = mean(scores), stdev(scores)
    return [round((x - m) / (s + 1e-6), 2) for x in scores]

def useful(scores):          # DAPO 的约束：0 < 答对数 < G
    return 0 < sum(scores) < len(scores)

BATCH = 2                    # 一个 batch 要 2 道「有用」的题

print("== 不补采样：按顺序拿 2 道就训 ==")
for q in ["q1", "q2"]:
    print(q, POOL[q], "adv =", advantage(POOL[q]))

print("\n== DAPO：一直采，直到攒够 2 道有用的 ==")
batch, sampled = [], 0
for q in POOL:                       # 按顺序从题库里拿题
    sampled += 1
    if useful(POOL[q]):
        batch.append(q); print(q, POOL[q], "留下, adv =", advantage(POOL[q]))
    else:
        print(q, POOL[q], "丢掉（全对或全错，adv 全是 0）")
    if len(batch) == BATCH:
        break
print(f"共采了 {sampled} 道题，留下 {len(batch)} 道")
