#!/usr/bin/env bash
# Phase-1 follow-up: D3 30-step reward training repeated over seeds, old gen config vs tuned config C.
# base = D3 config (max_num_seqs=16, eager); C = max_num_seqs=64 + enforce_eager=False.
# Both arms use the fast-poll sampler so timing_s/gen is real. Waits for an idle GPU before every run.
# Usage: bash scripts/phase1_reward_seeds.sh ["42 43 44"] [STEPS]
set -uo pipefail
ROOT=~/AgentEnv
SEEDS=${1:-42 43 44}; STEPS=${2:-30}
POLL=(trainer.v1.sampler.custom_sampler.path=$ROOT/scripts/fast_poll_sampler.py
  trainer.v1.sampler.custom_sampler.name=FastPollReplayBuffer
  +trainer.v1.sampler.sampler_kwargs.train_batch_size=16
  +trainer.v1.sampler.sampler_kwargs.poll_interval=0.05)
wait_idle() {
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "$(date '+%T') GPU busy, waiting"; sleep 30; done
}
for SEED in $SEEDS; do
  for G in base C; do
    wait_idle
    echo "=== $G seed $SEED $(date '+%F %T')"
    SEEDARGS=(data.seed=$SEED actor_rollout_ref.rollout.seed=$SEED)
    case $G in
      base) bash $ROOT/scripts/run_d3.sh p1_base_s$SEED $STEPS "${SEEDARGS[@]}" "${POLL[@]}" ;;
      C) bash $ROOT/scripts/run_d3.sh p1_C_s$SEED $STEPS "${SEEDARGS[@]}" "${POLL[@]}" \
           actor_rollout_ref.rollout.max_num_seqs=64 actor_rollout_ref.rollout.enforce_eager=False ;;
    esac
    sleep 10
  done
done
echo "=== ALL DONE $(date '+%F %T')"
