# Experimental Module C preview

These candidates run through the normal task discovery, training, validation,
bundle freeze, and final test pipeline. The explicit `leaf` and `edits` commands
make the selected candidate the first trial and label it `experimental_c`.
Later trials use the ordinary school planner and fallback rules. Validation
scores decide the final bundle.

Use `bash run-task.sh <task-directory>` from the project root for automatic
selection. The following development commands use a preview checkout next to
the sibling project `../superagent-team-v2`.

```bash
bash run-preview.sh leaf ../task/in_vehicle_coupon_recommendation
bash run-preview.sh edits ../task/Released_Task2-Headlines_CTR
```

Append `--max-trials 4` to either command for a shorter run. That count includes
the first fixed experimental trial. With `--max-trials 1`, only the experimental
candidate is compared and no school planning call is needed in rules-based
discovery. To check the planner continuation as well, use at least two trials.

The wrapper reuses the original project's key, school task ledger, installed
Python environment, and development embedding cache. Sessions, predictions,
and bundles are written in this preview checkout. It uses cache-only Qwen:
no new weights are downloaded, but official test images or text still have
to be transformed after the winner is frozen. A frozen text encoder winner
must encode official test text afresh.

- `leaf`: bounded binary all-categorical native table with at most 512
  one-hot columns from training. Fixed XGBoost with a
  30% probability contribution from the 32 closest training leaf signatures
  (plus distance ties), smoothed toward the training class prior.
- `edits`: documented binary preference over exactly two text fields. Signed
  word and character TF-IDF, a signed Qwen difference and a separate bounded
  signed edit block. Uses fit-only vocabularies with a no-intercept classifier.

Actual C-worker validation reproduced 76.85% for leaf retrieval on Vehicle
and 71.91% for paired edits on Headlines.

For normal automatic candidate selection use `bash run-preview.sh <task-directory>`
without a variant. The launcher offers the experimental candidates only when
they match the input contract. No trial is forced and no fixed trial limit is
applied unless `--max-trials` is supplied. Early stopping, resource guards,
and school budget/call limits still apply.

When the paired edit encoder mode is available, the school planner sees how it
differs from the standard hybrid. If the local fallback reaches the paired
hybrid comparison, it can propose one untried edit recipe before refining
ordinary model settings.
