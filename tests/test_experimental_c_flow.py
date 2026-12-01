"""Experimental C routes use ordinary validation, freeze, and final prediction."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import pytest

import main
from agent_a.upstream.llm_planner import _system_message
from agent_a.upstream.planner import Planner
from evaluation_d.school_gateway import SchoolGateway
from executor_c.contracts import sha256_file
from executor_c.model_registry import (
    EDIT_LEXICAL, LEAF_MODEL_ID, MAX_LEAF_ONEHOT_WIDTH, PAIRWISE_MODEL_ID, TEXT_ENCODER_ID,
    runtime_capabilities,
)


def _task(tmp_path, *, text, wide_categories=False, validation_category=False):
    source = tmp_path / "task"
    source.mkdir()
    headers = ["body_a", "body_b"] if text else ["slot", "channel"]
    train_rows = MAX_LEAF_ONEHOT_WIDTH if wide_categories else 40
    for split, count in (("train", train_rows), ("val", 12), ("test", 10)):
        with (source / f"{split}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([*headers, "target"])
            for i in range(count):
                label = i % 2
                if text:
                    good = f"x excellent detailed story for today's local audience {i}"
                    other = f"y ordinary announcement without additional context today {i}"
                    values = (good, other) if label else (other, good)
                else:
                    channel = f"channel_{i}" if wide_categories else ["web", "phone", "store"][i % 3]
                    if validation_category and split == "val":
                        channel = "validation-only-channel"
                    values = ("morning" if label else "night", channel)
                writer.writerow([*values, label])
    description = "The target column is target. Report accuracy. "
    if text:
        description += ("Compare the two text fields `body_a` and `body_b`. "
                        "1 if A wins and 0 if B wins.")
    else:
        description += "Use the categorical features slot and channel."
    (source / "README.md").write_text(description)
    return source


def _gateway(tmp_path, calls):
    config = json.loads((main.PROJECT_ROOT / "configs/school-api.json").read_text())

    def transport(_request, _timeout):
        calls.append(1)
        body = {"choices": [{"message": {"content": json.dumps({
            "model": "random_forest", "params": {"min_samples_leaf": 40},
        })}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}
        return 200, {}, json.dumps(body).encode()

    return SchoolGateway(config, "synthetic", tmp_path, transport=transport, max_calls=1)


@pytest.mark.parametrize("refit_on_validation", [False, True])
def test_leaf_seed_then_school_and_final_test(tmp_path, monkeypatch, refit_on_validation):
    pytest.importorskip("xgboost")
    source = _task(tmp_path, text=False, validation_category=True)
    root = tmp_path / "runs"
    calls = []
    events = []
    original_open = Path.open
    original_freeze = main.freeze_best
    test_file = (source / "test.csv").resolve()

    def freeze(*args, **kwargs):
        bundle_file = original_freeze(*args, **kwargs)
        assert bundle_file.is_file()
        if refit_on_validation:
            manifest = main.read_json(bundle_file)
            assert manifest["hashes"]["refit.json"] == sha256_file(bundle_file.parent / "refit.json")
        events.append("frozen")
        return bundle_file

    def audit_open(path, *args, **kwargs):
        if path.resolve() == test_file:
            assert "frozen" in events
            events.append("test_read")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(main, "freeze_best", freeze)
    monkeypatch.setattr(Path, "open", audit_open)
    summary = main.read_json(main.run_project(
        task_directory=source, output_root=root, planner_mode="school",
        gateway=_gateway(tmp_path / "gateway", calls), experimental_c="leaf",
        performance=True, max_trials=2, refit_on_validation=refit_on_validation,
    ))
    assert summary["status"] == "success", summary
    assert calls == [1]
    history = [json.loads(x) for x in (root / summary["history_path"]).read_text().splitlines()]
    assert history[0]["plan"]["model"] == LEAF_MODEL_ID
    assert history[0]["decision_source"] == "experimental_c"
    assert history[0]["status"] == "success"
    assert history[1]["decision_source"] == "llm"
    assert history[0]["evaluation"]["value"] > history[1]["evaluation"]["value"]
    assert summary["best_experiment_id"] == history[0]["experiment_id"]
    assert summary["best_validation_accuracy"] == history[0]["evaluation"]["value"]
    bundle_path = root / summary["bundle_path"]
    bundle = main.read_json(bundle_path)
    assert bundle["input_representation"] == "native_table"
    assert bundle["selection"]["partition"] == "validation"
    assert bundle["selection"]["value"] == history[0]["evaluation"]["value"]
    assert main.read_json(bundle_path.parent / "plan.json") == history[0]["plan"]
    assert bundle["training_policy"] == {
        "fit_partition": "train+validation" if refit_on_validation else "train",
        "refit_on_validation": refit_on_validation,
    }
    trial_dir = (root / "runs" / history[0]["result_relpath"]).parent
    trial_model_path = trial_dir / "model.joblib"
    final_model_path = bundle_path.parent / bundle["artifacts"]["model_path"]
    trial_model = joblib.load(trial_model_path)
    final_model = joblib.load(final_model_path)
    assert len(trial_model.labels_) == 40
    assert len(final_model.labels_) == (52 if refit_on_validation else 40)
    trial_categories = trial_model.encoder_.categories_[1]
    final_categories = final_model.encoder_.categories_[1]
    assert not any("validation-only-channel" in value for value in trial_categories)
    assert any("validation-only-channel" in value for value in final_categories) is refit_on_validation
    if refit_on_validation:
        assert summary["final_refit"]["status"] == "applied"
        assert summary["final_refit"]["n_fit"] == 52
    else:
        assert "refit.json" not in bundle["hashes"]
        assert sha256_file(final_model_path) == sha256_file(trial_model_path)
    assert events[0] == "frozen"
    assert "test_read" in events
    assert summary["test_evaluation"]["status"] == "success"
    if refit_on_validation:
        session_dir = (root / summary["history_path"]).parent
        independent_predictions = tmp_path / "independent_predictions.csv"
        subprocess.run(
            [
                sys.executable, str(main.PROJECT_ROOT / "predict.py"),
                "--bundle", str(bundle_path),
                "--features", str(session_dir / "test_input" / "X_test.npy"),
                "--output", str(independent_predictions), "--id-prefix", "test",
            ],
            check=True, capture_output=True, text=True,
        )
        recorded_predictions = root / summary["test_evaluation"]["predictions_path"]
        assert independent_predictions.read_bytes() == recorded_predictions.read_bytes()


@pytest.mark.parametrize("code,recoverable", [("FINAL_REFIT_TIMEOUT", True), ("FINAL_REFIT_FAILED", False)])
def test_refit_failure_policy(tmp_path, monkeypatch, code, recoverable):
    from executor_c import final_refit
    from executor_c.contracts import ContractError

    pytest.importorskip("xgboost")
    source = _task(tmp_path, text=False)
    root = tmp_path / "output"

    def failed_refit(*args):
        raise ContractError(code, "Synthetic refit failure")

    def unexpected_test(*args, **kwargs):
        pytest.fail("The test split cannot be evaluated after a refit failure")

    monkeypatch.setattr(final_refit, "refit_leaf", failed_refit)
    if not recoverable:
        monkeypatch.setattr(main, "evaluate_frozen_bundle", unexpected_test)
    summary = main.read_json(main.run_project(
        task_directory=source, output_root=root, performance=True, max_trials=1,
        experimental_c="leaf", refit_on_validation=True,
    ))
    assert summary["final_refit"]["status"] == "failed"
    assert summary["final_refit"]["error"]["code"] == code
    if recoverable:
        assert summary["status"] == "success"
        assert summary["test_evaluation"]["status"] == "success"
        bundle = main.read_json(root / summary["bundle_path"])
    else:
        assert summary["status"] == "failed"
        assert summary["error"]["stage"] == "final_refit"
        bundle = main.read_json(root / summary["partial_bundle_path"])
    assert bundle["training_policy"] == {"fit_partition": "train", "refit_on_validation": False}


def test_edits_seed_freezes_and_predicts_in_child(tmp_path, monkeypatch):
    source = _task(tmp_path, text=True)
    script = tmp_path / "sitecustomize.py"
    script.write_text('''
import numpy as np
from executor_c import text_encoder as e
def prepare(*args, **kwargs):
    return {"weight_cache_hit": True, "asset_bytes": 128, "prepare_seconds": 0.0}
def encode(self, texts):
    vectors = np.zeros((len(texts), e.DIMENSION), dtype=np.float32)
    for index, text in enumerate(texts):
        vectors[index, 0 if text.startswith("x ") else 1] = 1
    return vectors
e.prepare_weights = prepare
e.LocalTextEncoder._encode = encode
''')
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(main.PROJECT_ROOT), str(tmp_path))))
    monkeypatch.setattr(main, "prepare_weights", lambda *_a, **_k: {
        "weight_cache_hit": True, "asset_bytes": 128, "prepare_seconds": 0.0,
    })
    monkeypatch.setattr(main, "encoder_status", lambda *_a, **_k: "cached")
    root = tmp_path / "output"
    summary = main.read_json(main.run_project(
        task_directory=source, output_root=root, performance=True, max_trials=1,
        experimental_c="edits", pretrained="cache-only",
    ))
    assert summary["status"] == "success", summary
    assert summary["test_evaluation"]["status"] == "success"
    assert summary["test_evaluation"]["value"] == 1.0
    history = json.loads((root / summary["history_path"]).read_text())
    assert history["plan"]["pipeline"]["text_encoder"]["params"]["lexical"] == EDIT_LEXICAL
    assert any(root.glob("runs/**/edit_contrast.snapshot.py"))


@pytest.mark.parametrize("refit_on_validation", [False, True])
def test_auto_offers_leaf_without_forcing_first_trial_or_capping(tmp_path, refit_on_validation):
    source = _task(tmp_path, text=False)
    root = tmp_path / "output"

    class Controller:
        def decide(self, context):
            assert context["remaining_trials"] is None
            assert LEAF_MODEL_ID in context["capabilities"]["models"]
            if context["history"]:
                return {"action": "stop", "reason": "test search finished"}
            return {"action": "run", "model": "logistic_regression", "params": {}, "reason": "control"}

    pytest.importorskip("xgboost")
    summary = main.read_json(main.run_project(
        task_directory=source, output_root=root, controller=Controller(),
        performance=True, max_trials=None, refit_on_validation=refit_on_validation,
    ))
    assert summary["stop_reason"] == "test search finished"
    if refit_on_validation:
        assert summary["final_refit"]["status"] == "applied"
        assert summary["final_refit"]["n_fit"] == 52
    bundle = main.read_json(root / summary["bundle_path"])
    assert bundle["training_policy"] == {
        "fit_partition": "train+validation" if refit_on_validation else "train",
        "refit_on_validation": refit_on_validation,
    }
    assert ("refit.json" in bundle["hashes"]) is refit_on_validation
    assert summary["test_evaluation"]["status"] == "success"


def test_wide_categorical_table_excludes_leaf_and_finishes(tmp_path):
    pytest.importorskip("xgboost")
    source = _task(tmp_path, text=False, wide_categories=True)

    class Controller:
        def decide(self, context):
            assert LEAF_MODEL_ID not in context["capabilities"]["models"]
            return {
                "action": "run", "model": "logistic_regression", "params": {},
                "reason": "bounded logistic baseline",
            }

    summary = main.read_json(main.run_project(
        task_directory=source, output_root=tmp_path / "output", controller=Controller(),
        performance=True, require_complete=True, max_trials=1,
    ))
    assert summary["status"] == "success", summary
    assert summary["test_evaluation"]["status"] == "success"


@pytest.mark.parametrize("experimental_c, expect_edits", [("auto", True), (None, False)])
def test_paired_edit_coverage_in_school_prompt_and_local_fallback(experimental_c, expect_edits):
    catalogue = runtime_capabilities(
        "raw_text", min_class_count=12, native_table=False, performance=True,
        pairwise_text=True, n_train=40, n_features=2, n_classes=2, experimental_c=experimental_c,
    )
    context = {
        "task_id": "synthetic", "data_version": "version", "history": [],
        "search_profile": "expanded", "capabilities": catalogue, "search": {"performance": True},
        "data_overview": {"n_features": 2, "representations": ["raw_text"]},
    }
    guidance = f"lexical={EDIT_LEXICAL} adds signed token changes"
    assert guidance not in _system_message(context)
    catalogue["pipeline_components"]["text_encoder"][TEXT_ENCODER_ID]["availability"] = "cached"
    assert (guidance in _system_message(context)) == expect_edits

    fallback = Planner()
    edit_proposals = []
    for index in range(8):
        plan = fallback.next_plan(context)["plan"]
        pipeline = plan["pipeline"]
        if index == 0:
            assert "text_vectorizer" in pipeline
        if pipeline.get("text_encoder", {}).get("params", {}).get("lexical") == EDIT_LEXICAL:
            assert plan["model"] == PAIRWISE_MODEL_ID
            edit_proposals.append(index)
            # A different setting can already have been attempted by the school planner.
            plan["params"]["C"] = 1.2
        context["history"].append({**plan, "status": "error"})
    assert len(edit_proposals) == int(expect_edits)
