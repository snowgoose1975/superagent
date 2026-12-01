"""Replay an existing validation-selected solution with an optional final refit.

This is a controlled comparison, not a new autonomous search or tuning run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def main():
    from executor_c.contracts import read_json, write_json
    from executor_c.general_refit import refit_registered
    from evaluation_d.final_test import evaluate_frozen_bundle
    from main import freeze_best

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--refit-on-validation", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--pretrained", choices=("cache-only", "download"), default="cache-only")
    args = parser.parse_args()
    summary_path = args.summary.resolve(strict=True)
    original_root = summary_path.parents[2]
    session = summary_path.parent
    original = read_json(summary_path)
    if original["status"] != "success":
        raise ValueError("Replay requires a successful frozen validation selection")
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "mode": "controlled_locked_solution_replay",
             "source_summary": str(summary_path), "refit_on_validation": args.refit_on_validation,
             "started_at": datetime.now().astimezone().isoformat()}

    def save():
        (output / "status.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        history = [json.loads(line) for line in (original_root / original["history_path"]).read_text().splitlines() if line.strip()]
        trials = {item["experiment_id"]: item for item in history}
        best = trials[original["best_experiment_id"]]
        old_bundle = read_json(original_root / original["bundle_path"])
        best = {**best, "evaluation": {**best["evaluation"], "value": old_bundle["selection"]["value"]}}
        member_ids = original.get("ensemble_members", [])
        members = [trials[key] for key in member_ids] or None
        locked = list(members or [best])
        if best["experiment_id"] not in {item["experiment_id"] for item in locked}:
            locked.append(best)
        prepared_manifest = Path(original["data_manifest_path"])
        if not prepared_manifest.is_absolute():
            prepared_manifest = original_root / prepared_manifest
        prepared = read_json(prepared_manifest.parent / "package_result.json")
        spec = read_json(session / "task.snapshot.json")
        refit_dirs = {}
        state["baseline"] = {"validation": old_bundle["selection"]["value"],
                             "test": original["test_evaluation"]["value"]}
        write_json(output / "locked_plans.json", [item["plan"] for item in locked])
        if args.refit_on_validation:
            state["stage"] = "final_refit"
            for item in locked:
                key = item["experiment_id"]
                trial_dir = (original_root / "runs" / item["result_relpath"]).parent
                runtime = read_json(trial_dir / "encoder_runtime.json") if (trial_dir / "encoder_runtime.json").exists() else {}
                state["current_member"] = key
                save()
                print(f"[Refit] Locked member {key}: {item['plan']['model']}", flush=True)
                refit_dir = output / "refit" / key
                result = refit_registered(prepared, item["plan"], refit_dir,
                                          feature_cache=runtime.get("feature_cache"), pretrained=args.pretrained)
                refit_dirs[key] = refit_dir
                state.setdefault("refit_results", []).append(result)
                save()
        state["stage"] = "freeze"
        save()
        new_id = "replay_" + datetime.now().strftime("%Y%m%dT%H%M%S")
        bundle = freeze_best(spec, prepared, best, original_root, new_id, members=members,
                             refit_dir=refit_dirs.get(best["experiment_id"]), refit_dirs=refit_dirs,
                             destination=output / "submission" / "final_bundle")
        state.update(stage="final_test", bundle_path=str(bundle))
        save()
        print("[Test] Evaluating the frozen replay bundle; no new model selection.", flush=True)
        (output / "test").mkdir()
        result = evaluate_frozen_bundle(bundle, session / "test_input/test_config.json", output / "test",
                                         pretrained=args.pretrained, encoder_timeout=None)
        state.update(status="success", stage="complete", test_evaluation=result,
                     finished_at=datetime.now().astimezone().isoformat())
        save()
        print(json.dumps(result), flush=True)
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__,
                     error_code=getattr(exc, "code", None), error=str(exc),
                     finished_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__ == "__main__":
    main()
