# Physics-informed MARL for distribution system restoration: a controlled evaluation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24559061.svg)](https://doi.org/10.5281/zenodo.24559061)

Code, data, and trained policies for the manuscript

> D. A. Bromberger and V. J. Garcia, *Physics-Informed Multi-Agent Reinforcement Learning for Distribution System Restoration under Extreme Weather: A Controlled Evaluation against Heuristic and Model-Based Benchmarks*, submitted to *Applied Energy* (under revision).

The repository contains:

- the restoration simulator: IEEE 33-bus and 69-bus feeders, pandapower AC power flow, Markov–Weibull weather-driven failures, and DER-supplied islands;
- the learned framework (MAPPO-GNN-PIRL) and the learning baselines (MAPPO-MLP, Joint PPO);
- the non-learning benchmarks: greedy heuristic, causal one-step optimizer, and hindsight oracle;
- the raw evaluation results, the statistics, and the scripts that regenerate every table and figure of the paper.

The trained checkpoints (about 2 GB) are distributed as assets of the GitHub release.

## Main result

Under a common simulator, common failure sequences, and paired statistics over ten training seeds, the learned policy does **not** improve on a well-implemented greedy heuristic.

- The heuristic leaves less energy not supplied in every scenario on both feeders. The difference is significant after Holm correction in the Hurricane scenario on the 33-bus feeder, and in the Storm and Hurricane scenarios on the 69-bus feeder.
- The heuristic decides about forty times faster.
- A causal one-step optimizer leaves less energy not supplied than both, but its advantage over the heuristic is not robust to the AC power-flow check of the islands.
- Counting load at buses below 0.90 pu as unserved reverses the comparison in the Storm scenario on the 33-bus feeder.
- The graph, Transformer, and recurrent encoders bring no measurable gain over a flat MLP encoder.

## Installation

Python 3.14 was used; CPU only. Install the dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

`generate_figures.py` renders text with LaTeX (`text.usetex`), so it needs a LaTeX installation.

All experiments use observable line failures. The analysis scripts set `MAPPO_OBS_FAILURES=1` themselves. For training, evaluation, and the tests, set it in the shell first:

```bash
export MAPPO_OBS_FAILURES=1
```

## Reproducing the paper

There are three levels, from minutes to days.

**1. Statistics and figures from the published raw results (minutes).**

```bash
python3 compute_stats.py      # writes evaluation_results_v6/stats_v6_greedy_fixed.csv
python3 generate_figures.py   # writes figures_v6/fig_v6_*.pdf
```

**2. Re-evaluation of the trained policies (about an hour).**

1. Download the checkpoint archives from the release.
2. Unzip each archive into `training_results_v6/ieee33/<variant>/`.
3. Re-evaluate any subset and compare it with the published files:

```bash
python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl greedy_fixed rolling_optimizer \
    --seeds 42 --out /tmp/repro
python3 tools/check_reproduction.py /tmp/repro/ieee33/raw evaluation_results_v6/ieee33/raw
```

With the package versions of `requirements.txt`, every metric of every episode should be identical. Only decision times differ between machines.

**3. Full campaign (about 31 hours on an 8-core laptop CPU).**

```bash
./run_campaign.sh
```

This runs training, every evaluation, the statistics, and the figures.

**Tests.** `tools/run_tests.sh` runs the ten test suites: 217 checks, plus a 720-step audit of the greedy heuristic on each feeder.

## Where each result of the paper comes from

| Paper | Files | Produced by |
|---|---|---|
| Table 2, Fig. 6 (33-bus results) | `evaluation_results_v6/ieee33/raw/`, `evaluation_results_v6_alert100/` (Alert, 100 events per seed) | `run_v2_evaluation.py` |
| Decision times (Table 2) | `analyses/decision_time.json` | `analyses/decision_time.py` |
| Statistical tests (Sections 4.6–4.8) | `evaluation_results_v6/stats_v6_greedy_fixed.csv` | `compute_stats.py` |
| Non-convergence and undervoltage (Section 4.6) | `analyses/voltage_and_islands.json` | `analyses/voltage_and_islands.py` |
| Table 3, Fig. 7 (ablation) | same folders, variants `no_island_action`, `no_action_mask`, `no_physics` | `run_v2_evaluation.py` |
| Fig. 8 (69-bus transfer, DER placements) | `evaluation_results_v6/ieee69/`, `evaluation_results_v6_placement_*/` | `run_v2_evaluation.py` |
| Figs. 4–5 (checkpoints, KL) | `evaluation_results_v6_ckpt/`, `evaluation_results_v6_alert100_ckpt/`, `training_results_v6/*/seed*_curve.json` | `run_v2_evaluation.py`, `run_v2_campaign.py` |
| Learning plateau (Sections 4.3, 5.2) | `analyses/plateau.json` | `analyses/plateau.py` |
| Load-estimation errors (Section 4.6) | `evaluation_results_v6_noise/` | `run_v2_evaluation.py` |
| Failure cap (Section 4.4), failure independence (Section 2.2) | `analyses/r1_8_failure_cap_ieee*.json` | `analyses/r1_8_failure_cap.py` |
| Re-evaluation with the failure cap raised to 20 or removed (Section 4.4) | `analyses/failure_cap_eval/` | `analyses/failure_cap_eval.py` |
| AC check of islands (Section 4.9, Table 4) | `analyses/r1_3_island_acpf/`, `analyses/voltage_and_islands.json` | `analyses/r1_3_island_acpf.py`, `analyses/voltage_and_islands.py` |
| No-operation availability (Section 2.3) | `analyses/r1_1_noop.json` | `analyses/r1_1_noop.py` |
| Out-of-range actions (Section 3.4.1) | `analyses/r1_7_action_bounds.json` | `analyses/r1_7_action_bounds.py` (from the repository root: `python3 analyses/r1_7_action_bounds.py "$PWD" > analyses/r1_7_action_bounds.json`) |
| Why the learned policies fall short (Section 5.2) | `analyses/s5_2_hypotheses/` | `analyses/s5_2_hypotheses.py` |
| Sensitivity and switching operations (Sections 5.2–5.3) | `analyses/r2_sensitivity/` | `analyses/r2_sensitivity.py` |

## Repository structure

```
mappo_core.py            simulator and MAPPO-GNN-PIRL architecture
core_loader.py           loads mappo_core.py into an isolated module (one per process)
envs/
  env_v2_patch.py        environment (ENS/SAIDI/SAIFI, fragility, islanding, SoC,
                         observable failures) and the greedy heuristic
  agents_v2.py           agent, learning baselines, ablation variants, radiality mask
  optimization_benchmarks.py   causal optimizer and hindsight oracle
  ieee69bus_env.py       IEEE 69-bus data and constructor
  placements.py          alternative DG/EMES placements
  robustness.py          load-estimation errors
run_v2_campaign.py       training
run_v2_evaluation.py     paired evaluation
compute_stats.py         paired statistics with Holm-Bonferroni correction
generate_figures.py      result figures
run_campaign.sh          full campaign
analyses/                post-hoc analyses (scripts and outputs)
tests/                   automated test suites
tools/                   test runner and reproduction check
training_results_v6/     training manifests, logs, and curves (checkpoints in the release)
evaluation_results_v6*/  raw evaluation results
```

Folder and file suffixes (`v2`, `v6`) are internal identifiers of the code and of the experimental campaign.

## Notes

- **The causal optimizer has a perfect model.** It plans on a copy of the environment, so it knows the current line failures and the exact loads, but not future failures. Its decision times are measured with its evaluation cache disabled.
- **`mappo_core.py`** also contains the development pipeline and layer demonstrations. The experiments of the paper use only `run_v2_campaign.py` and `run_v2_evaluation.py`.
- Changes between releases are listed in `CHANGELOG.md`.

## How to cite

If you use this code or data, please cite the archived release:

> D. A. Bromberger and V. J. Garcia, *marl-restoration-controlled-evaluation* (v2.0.0), Zenodo, 2026. https://doi.org/10.5281/zenodo.24559061

and the article, once published (reference above).

## License

MIT (see `LICENSE`).
