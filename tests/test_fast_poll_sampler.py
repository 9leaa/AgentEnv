"""FastPollProbeReplayBuffer only changes poll_interval (2026-11-25). CPU only."""
from omegaconf import OmegaConf

from agentenv_tools.tq_probe_sampler import FastPollProbeReplayBuffer, ToolCallProbeReplayBuffer


def kwargs(sampler_kwargs):
    # the same keyword set verl passes to a custom sampler (trainer_base.py:156-163)
    return dict(trainer_mode="sync", trainer_config=OmegaConf.create({}), max_off_policy_threshold=None,
                max_off_policy_strategy="drop", sampler_kwargs=OmegaConf.create(sampler_kwargs), refill_fn=None)


def state(buffer):
    return {k: v for k, v in vars(buffer).items() if k != "poll_interval" and not callable(v)}


def test_only_poll_interval_differs():
    base = ToolCallProbeReplayBuffer(**kwargs({}))
    fast = FastPollProbeReplayBuffer(**kwargs({}))
    assert base.poll_interval == 2.0 and fast.poll_interval == 0.05
    assert repr(state(base)) == repr(state(fast))


def test_interval_from_sampler_kwargs():
    assert FastPollProbeReplayBuffer(**kwargs({"poll_interval": 0.2})).poll_interval == 0.2
