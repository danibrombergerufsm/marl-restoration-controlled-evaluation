# Physics-informed MARL for distribution system restoration: a controlled evaluation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24504500.svg)](https://doi.org/10.5281/zenodo.24504500)

Code, data, and trained policies for the manuscript

> D. A. Bromberger and V. J. Garcia, *Physics-Informed Multi-Agent Reinforcement Learning for Distribution System Restoration under Extreme Weather: A Controlled Evaluation against Heuristic and Model-Based Benchmarks*, submitted to *Applied Energy* (under revision).

The repository contains:

- the restoration simulator (IEEE 33-bus and 69-bus feeders, pandapower AC power flow, Markov–Weibull weather-driven failures, DER-supplied islands);
- the learned framework (MAPPO-GNN-PIRL) and the learning baselines (MAPPO-MLP, Joint PPO);
- the non-learning benchmarks (corrected greedy heuristic, causal one-step optimizer, hindsight oracle);
- the raw evaluation results, the statistics, and the scripts that regenerate every table and figure of the paper;
- the post-hoc analyses added in the revision.

The trained checkpoints (about 2 GB) are distributed as assets of the GitHub release.

## Main result

Under a common simulator, common failure sequences, and paired statistics over ten training seeds, the learned policy does **not** improve on a well-implemented greedy heuristic. The heuristic leaves less energy not supplied in every scenario on both feeders (significantly after Holm correction in the Hurricane scenario on the 33-bus feeder and in the Storm and Hurricane scenarios on the 69-bus feeder), and it decides about forty times faster. A causal one-step optimizer is better than both. The graph, Transformer, and recurrent encoders bring no measurable gain over a flat MLP encoder. The paper reports this as a negative result and examines why it occurs.

## Versions

| Release | Manuscript | Internal campaign identifier (folder suffix) |
|---|---|---|
| v2.0.0 | revised manuscript (first revision) | `v6` |
| v1.0.0 | manuscript at the start of the revision | `v5` |

Release v2.0.0 corresponds to the internal campaign identifier `v6`; release v1.0.0 corresponds to `v5`. The `*_v5` folders are kept for reference and are not used by the revised manuscript. The differences between the two campaigns are listed under *Corrections* below.

## Installation

Python 3.14 was used; CPU only. Install the dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

`generate_figures.py` renders text with LaTeX (`text.usetex`), so it needs a LaTeX installation.

**All experiments use observable line failures.** The analysis scripts set `MAPPO_OBS_FAILURES=1` themselves. For training, evaluation, and the tests, set it in the shell first:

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

The statistics file is byte-identical to the one in the repository.

**2. Re-evaluation of the trained policies (about an hour).**

1. Download the checkpoint archives from the release.
2. Unzip each archive into `training_results_v6/ieee33/<variant>/`.
3. Re-evaluate any subset and compare it with the published files. For example:

```bash
python3 run_v2_evaluation.py --network 33 --methods mappo_gnn_pirl greedy_fixed rolling_optimizer \
    --seeds 42 --train-dir training_results_v6 --out /tmp/repro
python3 tools/check_reproduction.py /tmp/repro/ieee33/raw evaluation_results_v6/ieee33/raw
```

With the package versions of `requirements.txt`, every metric of every episode should be identical; only decision times differ between machines. The decision times of Table 2 were measured separately, in a single process on one thread, with `analyses/decision_time.py`. Other versions of PyTorch or pandapower may change results at floating-point level.

**3. Full campaign (about 31 hours on an 8-core laptop CPU).**

```bash
./run_campaign.sh
```

This runs training, every evaluation, the statistics, and the figures. In campaign `v6`, the MAPPO-MLP checkpoints were taken from campaign `v5`, because none of the corrections of `v6` changes its training: the graph-encoder correction does not apply to it, the non-convergence correction changes only the evaluation indices, and the island-charging correction applies only to the absolute DER action form of the `no_island_action` ablation. `run_campaign.sh` retrains it.

**Tests.** `tools/run_tests.sh` runs the ten test suites: 217 checks plus a 720-step audit of the corrected heuristic on each feeder.

## Where each result of the paper comes from

| Paper | Files | Produced by |
|---|---|---|
| Table 2, Fig. 6 (33-bus results) | `evaluation_results_v6/ieee33/raw/`, `evaluation_results_v6_alert100/` (Alert, 100 events per seed) | `run_v2_evaluation.py` |
| Statistical tests (Sections 4.6–4.8) | `evaluation_results_v6/stats_v6_greedy_fixed.csv` | `compute_stats.py` |
| Table 3, Fig. 7 (ablation) | same folders, variants `no_island_action`, `no_action_mask`, `no_physics` | `run_v2_evaluation.py` |
| Fig. 8 (69-bus transfer, DER placements) | `evaluation_results_v6/ieee69/`, `evaluation_results_v6_placement_*/` | `run_v2_evaluation.py` |
| Figs. 4–5 (checkpoints, KL) | `evaluation_results_v6_ckpt/`, `evaluation_results_v6_alert100_ckpt/`, `training_results_v6/*/seed*_curve.json` | `run_v2_evaluation.py`, `run_v2_campaign.py` |
| Load-estimation errors (Section 4.6) | `evaluation_results_v6_noise/` | `run_v2_evaluation.py` |
| Failure cap (Section 4.4), failure independence (Section 2.2) | `analyses/r1_8_failure_cap_ieee*.json` | `analyses/r1_8_failure_cap.py` |
| AC check of islands (Section 4.9, Table 4) | `analyses/r1_3_island_acpf/` | `analyses/r1_3_island_acpf.py` |
| No-operation availability (Section 2.3) | `analyses/r1_1_noop.json` | `analyses/r1_1_noop.py` |
| Out-of-range actions (Section 3.4.1) | `analyses/r1_7_action_bounds.json` | `analyses/r1_7_action_bounds.py` (run from the repository root: `python3 analyses/r1_7_action_bounds.py "$PWD" > analyses/r1_7_action_bounds.json`) |
| Why the learned policies fall short (Section 5.2) | `analyses/s5_2_hypotheses/` | `analyses/s5_2_hypotheses.py` |
| Sensitivity and switching operations (Sections 5.2–5.3) | `analyses/r2_sensitivity/` | `analyses/r2_sensitivity.py` |
| Learning plateau (Sections 4.3, 5.2) | `analyses/plateau.json` | `analyses/plateau.py` |
| Decision times (Table 2) | `analyses/decision_time.json` | `analyses/decision_time.py` |
| Non-convergence and undervoltage (Section 4.6); grid-forming units in islands (Sections 4.9, 5.4) | `analyses/voltage_and_islands.json` | `analyses/voltage_and_islands.py` |

## Repository structure

```
mappo_core.py            simulator, MAPPO-GNN-PIRL architecture, original greedy heuristic
core_loader.py           loads mappo_core.py into an isolated module (one per process)
envs/
  env_v2_patch.py        corrected environment (ENS/SAIDI/SAIFI, fragility, islanding, SoC,
                         observable failures) and the corrected greedy heuristic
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
analyses/                post-hoc analyses of the revision (scripts and outputs)
tests/                   automated test suites
tools/                   test runner and reproduction check
training_results_v6/     training manifests, logs, and curves (checkpoints in the release)
evaluation_results_v6*/  raw evaluation results of the revised manuscript
training_results_v5/, evaluation_results_v5*/   results of release v1.0.0 (reference only)
```

The suffixes are historical. `v2` names the corrected environment and agent code. `v6` names the experimental campaign of the revised manuscript (release v2.0.0), and `v5` that of release v1.0.0.

## Provenance and transparency notes

- **Origin of `mappo_core.py`.** It was extracted verbatim from the development notebook `main.ipynb` (cells 3–39, concatenated in order). The notebook itself is not distributed; the training manifests still list it under its original name.
- **Translation of comments.** For this release, comments, docstrings, and log messages of all files were translated into English; the code was not changed. For every file, the syntax tree without docstrings and string literals was checked to be identical before and after.
- **Manifest hashes.** The training manifests record the SHA-256 hashes of the source files as they were run, so they do not match the translated files. Equivalence was checked by re-running evaluations with this repository: identical results for all metrics and episodes.
- **Corrections found in an audit during the revision.** All results were recomputed with the corrected code.
  1. The action space admitted only action 0 as a no-operation. It now admits opening any already-open tie-line.
  2. The original greedy heuristic repeatedly requested failed tie-lines and used "open tie-line 0" as its no-operation. The corrected version is `GreedyReconfigurationBaselineFixed`; the original is kept as `greedy_v2` for reference.
  3. Line failures were not observable. A damage flag was added to the edge features for all methods that decide from the observation.

  A second audit, before the final runs of the revision (campaign `v6`, release v2.0.0), found three further defects. Each is covered by a test in `tests/`.

  4. When the AC power flow of the substation-connected component did not converge, its load was counted as served. It is now counted as unserved in the evaluation indices (`test_nonconvergence_metric.py`). The observation and the reward are unchanged. This raised mainly the ENS of the greedy heuristic and of MAPPO-MLP.
  5. The graph layer normalization was called without the batch vector, so during the PPO update it normalized over all graphs of a mini-batch. It is now computed per graph (`test_gnn_batch_consistency.py`). All graph-based policies were retrained.
  6. Storage inside an island could charge without a source in the island (absolute DER action form only). Charging is now limited to the surplus of the island's sources (`test_island_storage_charging.py`); the `no_island_action` ablation was retrained.

  Campaign `v6` also records the share of steps with a load bus below 0.90 pu and the ENS when that load is counted as unserved (`ens_mwh_uv090`), reported as a sensitivity analysis.
- **Optimizer and oracle results.** They were recomputed in campaign `v6` and did not change, because the power flow of these two benchmarks always converged and they do not use the graph encoder.
- **Decision time of the optimizer.** The optimizer caches power-flow evaluations within an event. The cache does not change its decisions, but it lowers its decision time; the times of the paper are measured with the cache disabled (`analyses/decision_time.py`).
- **The causal optimizer has a perfect model.** It plans on a copy of the environment, so it knows the current line failures and the exact loads, but not future failures.
- **Legacy pipeline.** `mappo_core.py` also contains the development pipeline (`TrainingManager`, `ExperimentManager`, `run_complete_experiment`) and the layer demonstrations. They are kept because the patched classes are defined alongside them. The experiments of the paper use only `run_v2_campaign.py` and `run_v2_evaluation.py`.

## How to cite

If you use this code or data, please cite the archived release:

> D. A. Bromberger and V. J. Garcia, *marl-restoration-controlled-evaluation* (v2.0.0), Zenodo, 2026. DOI: see the Zenodo record of release v2.0.0.

Release v1.0.0: https://doi.org/10.5281/zenodo.24504500

and the article, once published (reference above).

## License

MIT (see `LICENSE`).
