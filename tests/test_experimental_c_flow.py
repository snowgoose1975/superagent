"""Experimental C routes use ordinary validation, freeze, and final prediction."""
import csv
import json
import os

import pytest

import main
from agent_a.upstream.llm_planner import _system_message
from agent_a.upstream.planner import Planner
from evaluation_d.school_gateway import SchoolGateway
from executor_c.model_registry import (
    EDIT_LEXICAL, LEAF_MODEL_ID, MAX_LEAF_ONEHOT_WIDTH, PAIRWISE_MODEL_ID, TEXT_ENCODER_ID,
    runtime_capabilities,
)


def _task(tmp_path, *, text, wide_categories=False):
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
            "model": "logistic_regression", "params": {},
        })}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}
        return 200, {}, json.dumps(body).encode()

    return SchoolGateway(config, "synthetic", tmp_path, transport=transport, max_calls=1)


def test_leaf_seed_then_school_and_final_test(tmp_path):
    pytest.importorskip("xgboost")
    source = _task(tmp_path, text=False)
    root = tmp_path / "runs"
    calls = []
    summary = main.read_json(main.run_project(
        task_directory=source, output_root=root, planner_mode="school",
        gateway=_gateway(tmp_path / "gateway", calls), experimental_c="leaf",
        performance=True, max_trials=2,
    ))
    assert summary["status"] == "success", summary
    assert calls == [1]
    history = [json.loads(x) for x in (root / summary["history_path"]).read_text().splitlines()]
    assert history[0]["plan"]["model"] == LEAF_MODEL_ID
    assert history[0]["decision_source"] == "experimental_c"
    assert history[0]["status"] == "success"
    assert history[1]["decision_source"] == "llm"
    bundle = main.read_json(root / summary["bundle_path"])
    assert bundle["input_representation"] == "native_table"
    assert summary["test_evaluation"]["status"] == "success"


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


def test_auto_offers_leaf_without_forcing_first_trial_or_capping(tmp_path):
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
        performance=True, max_trials=None,
    ))
    assert summary["stop_reason"] == "test search finished"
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
