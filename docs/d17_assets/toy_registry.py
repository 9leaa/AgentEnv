# 玩具版：verl 的「优势估计器注册表」就是一个 dict + 装饰器
REGISTRY = {}

def register_adv_est(name):            # 对应 core_algos.py:116
    def decorator(fn):
        if name in REGISTRY and REGISTRY[name] != fn:
            raise ValueError(f"{name} 已经注册过了")
        REGISTRY[name] = fn             # 把函数存进 dict
        return fn                       # 原函数原样返回
    return decorator

def get_adv_estimator_fn(name):        # 对应 core_algos.py:137
    if name not in REGISTRY:
        raise ValueError(f"Unknown advantage estimator: {name}")
    return REGISTRY[name]

# ---- 我们写的自定义估计器：只要加一行装饰器 ----
@register_adv_est("agentenv_grpo")
def my_adv(token_level_rewards, response_mask, config=None, index=None, **kwargs):
    return f"my_adv 被调用了, 收到参数: {sorted(['token_level_rewards','response_mask','config','index'] + list(kwargs))}"

# ---- verl 那边（ray_trainer.py:250-264）按配置里的名字查表调用 ----
adv_estimator = "agentenv_grpo"        # 来自 algorithm.adv_estimator
fn = get_adv_estimator_fn(adv_estimator)
print(fn(token_level_rewards="R", response_mask="M", config="cfg", index="uid"))
print("注册表里现在有:", list(REGISTRY))
