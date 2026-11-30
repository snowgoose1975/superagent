# Final test evaluation

SuperAgent selects the best candidate by the task's declared validation metric. It freezes that model, its fitted preprocessing, and artifact checksums in `submission/<task>/<final-id>/`. The final evaluator opens the sealed test partition after the bundle exists. It scores the frozen predictions, using the original training label mapping, and writes `test_predictions.csv` and `test_evaluation.json` in the session. A task with no labeled test partition can still train, score on validation, and freeze.

The automatic directory runner resolves the test paths in advance but delays array and CSV content reads. A legacy configured task can supply a separate test config with schema version 1.0 and fields `task_id`, `source_root`, `features_path`, `labels_path`, and `n_samples`. Paths resolve inside `source_root`. Test labels must match declared training classes. Scoring uses the task's accuracy, macro F1, or log loss policy.

## Final validation refit

The task launcher enables a final refit after validation selection. A single
selected `xgboost_leaf_neighbours` model refits its encoder, trees, and leaf
index on the declared train and validation rows using the selected plan and
seed. The same row and encoded-width limits apply to the combined fit. The
reported validation score belongs to the original search trial.

```bash
bash run-task.sh /path/to/task
```

Pass `--no-refit-on-validation` when a task requires a train-only fit. Direct
`main.py run` calls enable the step with `--refit-on-validation`.

The step runs in a local worker with a separate deadline, CPU thread limits,
and a 3 GiB address-space cap on Linux. The frozen bundle records
`fit_partition=train+validation` along with the refit input and model
checksums. The final scorer validates the bundle before test materialization.
The session records a skip when the winner is an ensemble, the selected
model lacks refit support, or the combined data exceed the model's limits.
On timeout, resource exhaustion, or a fitting failure, the launcher logs
the error and evaluates the original train-only winner. Failure to verify
refit inputs or provenance leaves the original trial as a partial bundle
and stops before test evaluation.

For a deterministic replay of the registered leaf recipe with the launcher, use
`--planner offline --experimental-c leaf --max-trials 1`.
This runs one predetermined recipe and its final refit. Use automatic
selection to compare the full candidate set. Use the task's prescribed fit
partitions when reporting results.

To evaluate an existing final bundle:

```bash
python main.py evaluate-test --bundle submission/<task>/<final-id>/bundle.json --test-config <test-config.json>
```

This command runs frozen inference and evaluation. A test error is saved separately and leaves the bundle in place. Use an intact bundle, its matching descriptor or test config, and the same encoder revision if it uses local embeddings. Test results are final reporting outputs. Search decisions, profiles, class mappings, and feature fitting use training or validation inputs according to their module contracts.
