# Final test evaluation

SuperAgent selects the best candidate by the task's declared validation metric. It freezes that model, its fitted preprocessing, and artifact checksums in `submission/<task>/<final-id>/`. The final evaluator opens the sealed test partition after the bundle exists. It scores the frozen predictions, using the original training label mapping, and writes `test_predictions.csv` and `test_evaluation.json` in the session. A task with no labeled test partition can still train, score on validation, and freeze.

The automatic directory runner resolves the test paths in advance but delays array and CSV content reads. A legacy configured task can supply a separate test config with schema version 1.0 and fields `task_id`, `source_root`, `features_path`, `labels_path`, and `n_samples`. Paths resolve inside `source_root`. Test labels must match declared training classes. Scoring uses the task's accuracy, macro F1, or log loss policy.

## Final validation refit

The task launcher enables a final refit after validation selection. All
registered table, text and image recipes use the same refit worker with the
locked model, parameters, feature recipe and seed. An ensemble refits each
selected member and retains the original equal-weight probability average.
The reported validation score belongs to the original train-only search trial.

```bash
bash run-task.sh /path/to/task
```

Pass `--no-refit-on-validation` when a task requires a train-only fit. Direct
`main.py run` calls enable the step with `--refit-on-validation`.

The step runs in a separate local worker with CPU thread limits. It does not
impose a new fixed training deadline; existing estimator limits still apply.
Table preprocessing, TF-IDF vocabularies, selectors and classifiers are fitted
again on train+validation. Public pretrained encoders remain frozen; verified
development embeddings can be reused while the classifier and lexical pipeline
are refitted. Image recipes reuse their selected transformation and architecture.
The frozen bundle records
`fit_partition=train+validation` along with the refit input and model
checksums. The final scorer validates the bundle before test materialization.
On a resource or fitting failure, the launcher logs the error and evaluates
the original train-only winner. If any ensemble member cannot be refitted,
all members revert to their original train-only artifacts; mixed fit policies
are not published. Model-specific input limits may reject a combined fit.
Failure to verify
refit inputs or provenance leaves the original trial as a partial bundle
and stops before test evaluation.

For a deterministic replay of the registered leaf recipe with the launcher, use
`--planner offline --experimental-c leaf --max-trials 1`.
This runs one predetermined recipe and its final refit. Use automatic
selection to compare the full candidate set. Use the task's prescribed fit
partitions when reporting results.

To compare final refitting against an existing successful validation selection
without another search, use:

```bash
python scripts/refit_locked_solution.py --summary /path/to/session/summary.json --output-root /new/replay-directory --refit-on-validation --pretrained cache-only
```

The replay keeps the selected members, parameters, preprocessing recipes and
ensemble weights fixed. Its output records that it is a controlled replay,
rather than a new autonomous run. It reuses verified development embeddings and
evaluates test only after freezing the new bundle. Original reports and bundles
are preserved. Omitting the refit flag copies the original train-only solution.

To evaluate an existing final bundle:

```bash
python main.py evaluate-test --bundle submission/<task>/<final-id>/bundle.json --test-config <test-config.json>
```

This command runs frozen inference and evaluation. A test error is saved separately and leaves the bundle in place. Use an intact bundle, its matching descriptor or test config, and the same encoder revision if it uses local embeddings. Test results are final reporting outputs. Search decisions, profiles, class mappings, and feature fitting use training or validation inputs according to their module contracts.
