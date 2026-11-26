#!/bin/sh
# Full experimental campaign of the paper: training, evaluation, statistics, and figures.
# Re-runnable: training and evaluation jobs whose output already exists are skipped.
# Approximate cost on an 8-core laptop CPU: ~28 h of training and ~3 h of evaluation.
# All results of the paper were produced with MAPPO_OBS_FAILURES=1 (observable line failures).
set -e
cd "$(dirname "$0")"
export MAPPO_OBS_FAILURES=1
T="--train-dir training_results_v6 --workers 3"
A100="--episodes 100 --scenarios ALERT"
S5="--seeds 42 123 456 789 1024"
BENCH="greedy_fixed rolling_optimizer hindsight_oracle"
q() { grep -v Warning | grep -v "^\[ok\]" || true; }

echo "=== $(date) [1/10] main training (mappo_gnn_pirl, joint_ppo, mlp_mappo; 10 seeds)"
python3 run_v2_campaign.py --preset main --workers 3 --out training_results_v6 2>&1 | q
echo "=== $(date) [2/10] ablation training (no_island_action, no_action_mask, no_physics; 5 seeds)"
python3 run_v2_campaign.py --network 33 --variants no_island_action no_action_mask no_physics $S5 --steps 150000 --workers 3 --out training_results_v6 2>&1 | q

echo "=== $(date) [3/10] evaluation, 33-bus"
python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl joint_ppo mlp_mappo $BENCH $T --out evaluation_results_v6 2>&1 | q
echo "=== $(date) [4/10] evaluation of the ablation"
python3 run_v2_evaluation.py --network 33 --methods no_island_action no_action_mask no_physics $S5 $T --out evaluation_results_v6 2>&1 | q
echo "=== $(date) [5/10] zero-shot transfer, 69-bus"
python3 run_v2_evaluation.py --network 69 --methods zs33_mappo_gnn_pirl zs33_joint_ppo $BENCH $T --out evaluation_results_v6 2>&1 | q

echo "=== $(date) [6/10] Alert with 100 events per seed"
python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl joint_ppo mlp_mappo $BENCH $A100 $T --out evaluation_results_v6_alert100 2>&1 | q
python3 run_v2_evaluation.py --network 33 --methods no_island_action no_action_mask no_physics $S5 $A100 $T --out evaluation_results_v6_alert100 2>&1 | q
python3 run_v2_evaluation.py --network 69 --methods zs33_mappo_gnn_pirl zs33_joint_ppo $BENCH $A100 $T --out evaluation_results_v6_alert100 2>&1 | q

echo "=== $(date) [7/10] intermediate checkpoints"
for k in 30000 60000 90000 120000; do
  python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl --step $k $T --out evaluation_results_v6_ckpt/step$k 2>&1 | q
  python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl --step $k $A100 $T --out evaluation_results_v6_alert100_ckpt/step$k 2>&1 | q
done

echo "=== $(date) [8/10] alternative DG/EMES placements"
for p in midpath swapped random; do
  python3 run_v2_evaluation.py --network 33 --placement $p --methods mappo_gnn_pirl mlp_mappo $BENCH $T --out evaluation_results_v6_placement_$p 2>&1 | q
done

echo "=== $(date) [9/10] load-estimation errors"
mkdir -p evaluation_results_v6_noise/ieee33/raw
cp evaluation_results_v6/ieee33/raw/mappo_gnn_pirl_seed*.json evaluation_results_v6/ieee33/raw/greedy_fixed_seed*.json \
   evaluation_results_v6/ieee33/raw/rolling_optimizer_seed*.json evaluation_results_v6/ieee33/raw/hindsight_oracle_seed*.json \
   evaluation_results_v6_noise/ieee33/raw/
python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl_noise10 mappo_gnn_pirl_noise20 mappo_gnn_pirl_noise30 \
  greedy_fixed_noise10 greedy_fixed_noise20 greedy_fixed_noise30 \
  rolling_optimizer_noise10 rolling_optimizer_noise20 rolling_optimizer_noise30 \
  --train-dir training_results_v6 --workers 1 --out evaluation_results_v6_noise 2>&1 | q

echo "=== $(date) [10/10] statistics and figures"
python3 compute_stats.py
python3 generate_figures.py
echo "=== $(date) CAMPAIGN FINISHED"
