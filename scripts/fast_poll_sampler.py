"""D3 measurement-only sampler: the stock sync ReplayBuffer polls every 2.0 s, which quantizes timing_s/gen.

Loaded via trainer.v1.sampler.custom_sampler (config only, verl source untouched). Custom samplers do not get
train_batch_size/gen_batch_size from the trainer, so they come from sampler_kwargs.
"""

from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer


class FastPollReplayBuffer(ReplayBuffer):
    def __init__(self, sampler_kwargs, **kwargs):
        bs = int(sampler_kwargs["train_batch_size"])
        super().__init__(
            sampler_kwargs=sampler_kwargs,
            poll_interval=float(sampler_kwargs.get("poll_interval", 0.05)),
            train_batch_size=bs,
            gen_batch_size=bs,
            max_inflight_gen_batches=1,
            **kwargs,
        )
