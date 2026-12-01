"""Final refits preserve selected recipes and survive independent inference."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import main
from executor_c.frozen_policy import validate_frozen_training_policy


def _task(root, kind):
    task = root / "task"
    task.mkdir()
    for split, count in (("train", 24), ("val", 8), ("test", 6)):
        if kind == "image":
            labels = np.arange(count) % 2
            X = np.zeros((count, 8, 8, 3), dtype=np.uint8)
            X[labels == 1] = 255
            np.save(task / f"X_{split}.npy", X)
            np.save(task / f"y_{split}.npy", labels)
        else:
            with (task / f"{split}.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["text" if kind == "text" else "category", "target"])
                for index in range(count):
                    label = index % 2
                    value = ("happy sunny positive story" if label else "sad rainy negative story") if kind == "text" else f"class_{label}"
                    if kind == "table" and split == "val" and index == 0:
                        value = "validation_only"
                    writer.writerow([value, label])
    (task / "README.md").write_text('Classification. The target column is `target`. Report test accuracy.', encoding="utf-8")
    return task


class _Controller:
    def decide(self, context):
        return {"action": "run", "model": "logistic_regression",
                "params": {"C": 1.0 if not context["history"] else 0.3}, "reason": "synthetic fixed recipe"}


@pytest.mark.parametrize("kind", ["table", "text", "image"])
def test_one_refit_worker_handles_all_representations(tmp_path, kind):
    root = tmp_path / "output"
    summary = main.read_json(main.run_project(
        task_directory=_task(tmp_path, kind), output_root=root, controller=_Controller(),
        max_trials=1, refit_on_validation=True,
    ))
    assert summary["status"] == "success", summary
    assert summary["final_refit"]["n_fit"] == 32
    bundle_path = root / summary["bundle_path"]
    bundle = main.read_json(bundle_path)
    assert validate_frozen_training_policy(bundle, bundle_path.parent)["refit_on_validation"]
    assert bundle["selection"]["scored_fit_partition"] == "train"
    refit = main.read_json(bundle_path.parent / "refit.json")
    if kind == "table":
        import joblib
        processor = joblib.load(bundle_path.parent / "preprocessor.joblib")
        assert any("validation_only" in name for name in processor.feature_names_)
        assert "preprocessor.joblib" in refit["refitted_artifacts"]
    session = (root / summary["history_path"]).parent
    predictions = tmp_path / "fresh_predictions.csv"
    subprocess.run([sys.executable, str(main.PROJECT_ROOT / "predict.py"),
                    "--bundle", str(bundle_path), "--features", str(session / "test_input/X_test.npy"),
                    "--output", str(predictions), "--id-prefix", "test"],
                   check=True, capture_output=True)
    assert predictions.read_bytes() == (root / summary["test_evaluation"]["predictions_path"]).read_bytes()


def test_refit_ensemble_keeps_members_and_rejects_mixed_policy(tmp_path, monkeypatch):
    import evaluation_d.ensemble

    def choose(history, *_):
        return ([history[0], history[1]], history[0]["evaluation"]), []
    monkeypatch.setattr(evaluation_d.ensemble, "compare_ensembles", choose)
    root = tmp_path / "output"
    summary = main.read_json(main.run_project(
        task_directory=_task(tmp_path, "text"), output_root=root, controller=_Controller(),
        max_trials=2, performance=True, refit_on_validation=True,
    ))
    assert summary["status"] == "success", summary
    bundle_path = root / summary["bundle_path"]
    bundle = main.read_json(bundle_path)
    assert len(bundle["ensemble"]) == 2
    assert all(result["n_fit"] == 32 for result in summary["final_refit"]["members"])
    for relative in bundle["ensemble"]:
        child_path = bundle_path.parent / relative
        child = main.read_json(child_path)
        assert child["training_policy"]["fit_partition"] == "train+validation"
    child_path = bundle_path.parent / bundle["ensemble"][0]
    child = main.read_json(child_path)
    child["training_policy"] = {"fit_partition": "train", "refit_on_validation": False}
    child_path.write_text(json.dumps(child), encoding="utf-8")
    from executor_c.contracts import sha256_file
    bundle["hashes"][bundle["ensemble"][0]] = sha256_file(child_path)
    with pytest.raises(ValueError):
        validate_frozen_training_policy(bundle, bundle_path.parent)


def test_image_cnn_uses_the_same_refit_worker(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import joblib
    from executor_c.model_registry import CNN_MODEL_ID, cnn_pixels_pipeline
    monkeypatch.setenv("SUPERAGENT_IMAGE_DEVICE", "cpu")
    class CnnController:
        def decide(self, context):
            return {"action": "run", "model": CNN_MODEL_ID,
                    "params": {"epochs": 3, "learning_rate": 0.02},
                    "pipeline": cnn_pixels_pipeline(), "reason": "synthetic CNN refit"}
    root = tmp_path / "output"
    summary = main.read_json(main.run_project(
        task_directory=_task(tmp_path, "image"), output_root=root, controller=CnnController(),
        max_trials=1, performance=True, refit_on_validation=True,
    ))
    assert summary["status"] == "success", summary
    bundle_path = root / summary["bundle_path"]
    model = joblib.load(bundle_path.parent / "model.joblib")
    assert model.n_train_ == summary["final_refit"]["n_fit"] == 32
    assert model.device_used_ == "cpu"
    assert all(isinstance(value, np.ndarray) for value in model._weights.values())


@pytest.mark.parametrize("name", ["qwen3_embedding_0_6b", "qwen3_embedding_4b_q5_k_m"])
def test_frozen_encoder_refit_uses_same_contract_and_fresh_prediction(tmp_path, monkeypatch, name):
    fake = tmp_path / "fake_runtime"
    fake.mkdir()
    (fake / "sitecustomize.py").write_text('''
import numpy as np
from executor_c import text_encoder as e, gguf_encoder as g
def prepare(*args, **kwargs):
    return {"weight_cache_hit": True}
def encode(self, texts):
    vectors = np.zeros((len(texts), e.DIMENSION), dtype=np.float32)
    for i, text in enumerate(texts):
        vectors[i, int("positive" in text)] = 1
    return vectors
e.prepare_weights = prepare
e.LocalTextEncoder._encode = encode
g.GGUFTextEncoder._encode = encode
''', encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(main.PROJECT_ROOT), str(fake)]))
    monkeypatch.setattr(main, "encoder_status", lambda *args, **kwargs: "cached")
    monkeypatch.setattr(main, "prepare_weights", lambda *args, **kwargs: {"weight_cache_hit": True})

    class EncoderController:
        def decide(self, context):
            return {"action": "run", "model": "logistic_regression", "params": {}, "reason": "fixed encoder",
                    "pipeline": {"text_encoder": {"name": name, "params": {"field_mode": "shared"}}}}

    root = tmp_path / "output"
    summary = main.read_json(main.run_project(
        task_directory=_task(tmp_path, "text"), output_root=root, controller=EncoderController(),
        max_trials=1, pretrained="cache-only", refit_on_validation=True,
    ))
    assert summary["status"] == "success", summary
    assert summary["final_refit"]["n_fit"] == 32
    assert summary["final_refit"]["encoder_resource"]["name"] == name
    assert all(record["cache_hit"] for record in summary["final_refit"]["encoder_partitions"])
    assert summary["test_evaluation"]["accuracy"] == 1.0
