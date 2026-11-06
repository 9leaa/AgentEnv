#!/usr/bin/env bash
# Run baseline + A/B/C/D for each seed; waits for an idle GPU (shared box) before every run.
# Usage: bash scripts/vllm_tune_batch.sh "42 43 44" [groups...]   (groups default: base A B C D)
set -uo pipefail
ROOT=~/AgentEnv
SEEDS=${1:-42}; shift || true
GROUPS_=${*:-base A B C D}
wait_idle() {
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "$(date '+%T') GPU busy, waiting"; sleep 30; done
}
for SEED in $SEEDS; do
  for G in $GROUPS_; do
    wait_idle
    echo "=== $G seed $SEED $(date '+%F %T')"
    case $G in
      base) bash $ROOT/scripts/run_vllm_tune.sh base $SEED ;;
      A) bash $ROOT/scripts/run_vllm_tune.sh A_seqs64 $SEED actor_rollout_ref.rollout.max_num_seqs=64 ;;
      B) bash $ROOT/scripts/run_vllm_tune.sh B_graph $SEED actor_rollout_ref.rollout.enforce_eager=False ;;
      C) bash $ROOT/scripts/run_vllm_tune.sh C_seqs64_graph $SEED actor_rollout_ref.rollout.max_num_seqs=64 actor_rollout_ref.rollout.enforce_eager=False ;;
      D) GPU_MEM=0.5 bash $ROOT/scripts/run_vllm_tune.sh D_C_mem050 $SEED actor_rollout_ref.rollout.max_num_seqs=64 actor_rollout_ref.rollout.enforce_eager=False ;;
    esac
    sleep 10
  done
done
echo "=== ALL DONE $(date '+%F %T')"
