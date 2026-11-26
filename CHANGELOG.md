# Changelog

## v2.0.1

Adds one analysis cited in the revised manuscript. Code, checkpoints, and the results of v2.0.0 are unchanged.

- Re-evaluation of the heuristic, the optimizer, and the learned policy with the failure cap raised to 20 lines or removed (`analyses/failure_cap_eval.py`). With the cap of ten lines it reproduces the official results exactly.
- README: main-result bullets on the optimizer and on undervoltage accounting.

## v2.0.0 — revised manuscript

Results of the revised manuscript (internal campaign identifier `v6`). All policies affected by the corrections below were retrained, and every evaluation was repeated.

- Non-convergent AC power flows: the load of the substation-connected component is now counted as unserved in the evaluation indices. The observation and the reward are unchanged. Test: `tests/test_nonconvergence_metric.py`.
- Graph encoder: layer normalization is now computed per graph during the PPO update. Test: `tests/test_gnn_batch_consistency.py`.
- Islanded storage: charging is limited to the surplus of the island's own sources. This applies only to the absolute DER action form of the `no_island_action` ablation. Test: `tests/test_island_storage_charging.py`.
- MAPPO-MLP: none of these corrections changes its training, so its checkpoints are those of v1.0.0. `run_campaign.sh` retrains it.
- New analyses:
  - undervoltage sensitivity (`ens_mwh_uv090`);
  - decision times measured in a single process (`analyses/decision_time.py`);
  - grid-forming units in served islands (`analyses/voltage_and_islands.py`).

## v1.0.0

First public release (internal campaign identifier `v5`). Its results are available from the v1.0.0 tag and its Zenodo record.

- Corrections relative to the originally submitted manuscript:
  - the no-operation of the switching agent;
  - the greedy heuristic: no closing of failed tie-lines, and no use of "open tie-line 0" as a no-operation. The original version is kept as `greedy_v2`;
  - observable line failures.
- `mappo_core.py` was extracted verbatim from the development notebook (cells 3–39). Comments, docstrings, and messages were translated into English; the code was not changed, as checked by comparing syntax trees. The training manifests record the hashes of the files as they were run.
