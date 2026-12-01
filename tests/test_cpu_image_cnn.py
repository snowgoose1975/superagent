"""Focused contracts for the optional CPU image CNN candidate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

from evaluation_d.school_gateway import SchoolGateway
from executor_c import executor
from executor_c import model_registry
from executor_c.contracts import ContractError
from executor_c.model_factory import build_estimator
from executor_c.model_registry import (
    CNN_MODEL_ID,
    cnn_pixels_pipeline,
    cnn_training_supported,
    normalize_params,
    normalize_pipeline,
    runtime_capabilities,
    validate_model_pipeline,
)
from main import run_project
from predict import predict_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cpu_reference_device(monkeypatch):
    monkeypatch.setenv("SUPERAGENT_IMAGE_DEVICE", "cpu")


def _modality(image_shape=(8, 8, 3), value_range=(0, 255)):
    shape = list(image_shape)
    return {
        "kind": "image",
        "image_shape": shape,
        "channel_layout": "HW" if len(shape) == 2 else "HWC",
        "value_range": [float(value_range[0]), float(value_range[1])],
    }


def _catalogue(*, performance=True, representation="image_tensor", image_shape=None, n_train=24):
    return runtime_capabilities(
        representation,
        min_class_count=2,
        native_table=False,
        performance=performance,
        n_train=n_train,
        image_shape=image_shape if image_shape is not None else [8, 8, 3],
    )


def test_catalogue_advertises_cnn_only_for_supported_performance_images(monkeypatch):
    monkeypatch.setattr(model_registry, "cpu_torch_available", lambda: True)
    catalogue = _catalogue()
    assert CNN_MODEL_ID in catalogue["models"]
    assert "cnn_pixels" in catalogue["pipeline_components"]["image_transform"]
    assert CNN_MODEL_ID in runtime_capabilities(
        "image_tensor", min_class_count=2, native_table=False, performance=True,
        n_train=40_000, image_shape=[32, 32, 3],
    )["models"]

    legacy = _catalogue(performance=False)
    assert CNN_MODEL_ID not in legacy["models"]
    assert "cnn_pixels" not in legacy["pipeline_components"]["image_transform"]
    dense = _catalogue(representation="dense_numeric")
    assert CNN_MODEL_ID not in dense["models"]
    assert "cnn_pixels" not in dense["pipeline_components"]["image_transform"]

    for shape, rows in (
        ([7, 7, 3], 24),
        ([65, 8, 3], 24),
        ([8, 8, 2], 24),
        ([8, 8, 4], 24),
        ([8, 8, 3], 60_001),
        ([64, 64, 3], 13_000),
    ):
        assert not cnn_training_supported(rows, shape)
        rejected = _catalogue(image_shape=shape, n_train=rows)
        assert CNN_MODEL_ID not in rejected["models"]
        assert "cnn_pixels" not in rejected["pipeline_components"]["image_transform"]

    assert cnn_training_supported(12_000, [64, 64, 3])
    assert cnn_training_supported(1, [8, 8])
    assert cnn_training_supported(24, [8, 8, 1])
    assert not cnn_training_supported(0, [8, 8, 3])
    assert CNN_MODEL_ID not in runtime_capabilities(
        "image_tensor", min_class_count=2, native_table=False, performance=True,
        n_train=40_000, n_validation=10_000, n_classes=257, image_shape=[32, 32, 3],
    )["models"]

    monkeypatch.setattr(model_registry, "cpu_torch_available", lambda: False)
    unavailable = _catalogue()
    assert CNN_MODEL_ID not in unavailable["models"]
    assert "cnn_pixels" not in unavailable["pipeline_components"]["image_transform"]


def test_cnn_pipeline_is_exclusive_and_parameters_are_bounded():
    pipeline = cnn_pixels_pipeline()
    assert pipeline["feature_selector"] == {"name": "none", "params": {}}
    assert pipeline["image_transform"] == {"name": "cnn_pixels", "params": {}}
    validate_model_pipeline(CNN_MODEL_ID, pipeline)
    with pytest.raises(ValueError):
        validate_model_pipeline("random_forest", pipeline)
    with pytest.raises(ValueError):
        validate_model_pipeline(CNN_MODEL_ID, {
            "feature_selector": {"name": "none", "params": {}},
            "image_transform": {"name": "flatten_scale", "params": {}},
        })
    with pytest.raises(ValueError):
        normalize_pipeline("image_tensor", {
            "image_transform": {"name": "cnn_pixels", "params": {"threshold": 1}},
        })
    with pytest.raises(ValueError, match="no feature selector"):
        normalize_pipeline("image_tensor", {
            "feature_selector": {"name": "variance_threshold", "params": {"threshold": 0.0}},
            "image_transform": {"name": "cnn_pixels", "params": {}},
        })
    assert normalize_params(CNN_MODEL_ID, {}) == {
        "epochs": 12, "learning_rate": 0.0025, "shift_pixels": 0,
    }
    assert normalize_params(CNN_MODEL_ID, {"epochs": 3, "shift_pixels": 2}) == {
        "epochs": 3, "learning_rate": 0.0025, "shift_pixels": 2,
    }
    for bad in (
        {"epochs": 2}, {"epochs": 17}, {"learning_rate": 0.00001},
        {"learning_rate": 0.03}, {"shift_pixels": 1}, {"shift_pixels": True},
    ):
        with pytest.raises(ValueError):
            normalize_params(CNN_MODEL_ID, bad)


def _brightness_images(rows=96, side=8, classes=3, seed=5):
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(classes), rows // classes)
    images = np.empty((len(labels), side, side, 3), dtype=np.uint8)
    levels = np.linspace(5, 250, classes).astype(np.uint8)
    for class_id, level in enumerate(levels):
        mask = labels == class_id
        noise = rng.integers(-6, 7, size=(int(mask.sum()), side, side, 3))
        images[mask] = np.clip(int(level) + noise, 0, 255).astype(np.uint8)
    return images, labels.astype(np.int64)


def test_cnn_learns_and_joblib_roundtrips_numpy_state_only(tmp_path):
    pytest.importorskip("torch")
    images, labels = _brightness_images()
    model = build_estimator(
        CNN_MODEL_ID, {"epochs": 16, "learning_rate": 0.02}, 7,
        representation="image_tensor", pipeline=cnn_pixels_pipeline(),
        modality=_modality(),
    ).fit(images, labels)
    np.testing.assert_array_equal(model.classes_, np.array([0, 1, 2]))
    probabilities = model.predict_proba(images)
    assert probabilities.shape == (len(images), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-15)
    assert float(np.mean(model.predict(images) == labels)) >= 0.66
    assert model._weights is not None
    assert all(isinstance(value, np.ndarray) for value in model._weights.values())

    path = tmp_path / "cnn.joblib"
    joblib.dump(model, path)
    restored = joblib.load(path)
    assert "_module" not in vars(restored)
    np.testing.assert_array_equal(restored.classes_, model.classes_)
    np.testing.assert_array_equal(restored.predict(images), model.predict(images))
    np.testing.assert_allclose(
        restored.predict_proba(images), probabilities, rtol=0.0, atol=0.0,
    )


def test_cnn_predicts_in_a_fresh_process(tmp_path):
    pytest.importorskip("torch")
    images, labels = _brightness_images(rows=24, classes=3, seed=11)
    model = build_estimator(
        CNN_MODEL_ID, {"epochs": 3}, 3,
        representation="image_tensor", pipeline=cnn_pixels_pipeline(),
        modality=_modality(),
    ).fit(images, labels)
    model_path = tmp_path / "fresh.joblib"
    data_path = tmp_path / "fresh.npy"
    joblib.dump(model, model_path)
    np.save(data_path, images[:2], allow_pickle=False)
    expected_pred = model.predict(images[:2])
    expected_prob = model.predict_proba(images[:2])
    script = (
        "import joblib,json,numpy as np,sys; "
        "m=joblib.load(sys.argv[1]); X=np.load(sys.argv[2],allow_pickle=False); "
        "print(json.dumps({'pred':m.predict(X).tolist(),"
        "'proba':m.predict_proba(X).tolist(),'classes':m.classes_.tolist()}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(model_path), str(data_path)],
        capture_output=True, text=True, check=True, timeout=120,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                part for part in (str(PROJECT_ROOT), os.environ.get("PYTHONPATH", "")) if part
            ),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
    )
    fresh = json.loads(completed.stdout)
    assert fresh["classes"] == [0, 1, 2]
    assert fresh["pred"] == expected_pred.tolist()
    np.testing.assert_allclose(fresh["proba"], expected_prob, rtol=0.0, atol=0.0)


def test_cnn_worker_freezes_and_predicts_through_the_executor(tmp_path):
    pytest.importorskip("torch")
    source = tmp_path / "image_source"
    source.mkdir()
    rng = np.random.default_rng(13)
    for split, rows in (("train", 48), ("valid", 12)):
        labels = np.arange(rows) % 2
        images = np.zeros((rows, 8, 8, 3), dtype=np.uint8)
        images[labels == 0, :, :4] = 245
        images[labels == 1, :, 4:] = 245
        images += rng.integers(0, 4, size=images.shape, dtype=np.uint8)
        np.save(source / f"X_{split}.npy", images, allow_pickle=False)
        np.save(source / f"y_{split}.npy", labels, allow_pickle=False)
    config = {
        "schema_version": "2.0",
        "task_id": "synthetic_cnn",
        "data_version": "v1",
        "source_format": "image_array_package",
        "source_root": str(source),
        "modality": _modality(),
        "label_values": [0, 1],
        "label_names": ["left", "right"],
        "primary_metric": {"name": "log_loss", "greater_is_better": False},
        "partitions": {
            "train": {
                "features_path": "X_train.npy", "labels_path": "y_train.npy", "n_samples": 48,
            },
            "validation": {
                "features_path": "X_valid.npy", "labels_path": "y_valid.npy", "n_samples": 12,
            },
        },
        "train_policy": {"max_trials": 1, "random_seed": 9, "timeout_seconds": 120},
    }
    config_path = tmp_path / "task.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    root = tmp_path / "work"
    calls = []

    def transport(request, _timeout):
        calls.append(request)
        body = {
            "choices": [{"message": {"content": json.dumps({
                "model": CNN_MODEL_ID, "params": {"epochs": 3, "learning_rate": 0.02},
            })}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
        return 200, {}, json.dumps(body).encode()

    api_config = json.loads((PROJECT_ROOT / "configs" / "school-api.json").read_text())
    gateway = SchoolGateway(api_config, "synthetic", root / "sessions",
                            max_calls=1, transport=transport)
    summary = json.loads(run_project(
        config_path, root, planner_mode="school", gateway=gateway,
        performance=True, max_trials=1,
    ).read_text())
    assert summary["status"] == "success", summary
    assert len(calls) == 1
    [record] = (root / summary["history_path"]).read_text().splitlines()
    entry = json.loads(record)
    assert entry["decision_source"] == "llm"
    assert entry["plan"]["model"] == CNN_MODEL_ID
    assert entry["plan"]["pipeline"] == cnn_pixels_pipeline()
    assert entry["evaluation"]["metric"] == "log_loss"
    assert any((root / "runs").rglob("cnn_classifier.snapshot.py"))
    bundle = root / summary["bundle_path"]
    output = predict_bundle(bundle, source / "X_valid.npy", tmp_path / "cnn-predictions.csv")
    rows = output.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "sample_id,y_pred,p_0,p_1"
    assert len(rows) == 13


def test_executor_rejects_cnn_before_heavy_work(monkeypatch):
    plan = {
        "schema_version": "2.0",
        "pipeline": {"image_transform": {"name": "cnn_pixels", "params": {}}},
    }
    manifest = {
        "representation": "image_tensor",
        "train": {"n_samples": 24},
        "validation": {"n_samples": 8},
        "classes": [{"id": 0, "name": "left"}, {"id": 1, "name": "right"}],
        "modality": {"image_shape": [8, 8, 3]},
    }
    monkeypatch.setattr(executor, "cpu_torch_available", lambda: False)
    from executor_c import image_runtime
    with monkeypatch.context() as patch:
        def unavailable():
            raise RuntimeError("synthetic missing runtime")
        patch.setattr(image_runtime, "ensure_torch", unavailable)
        with pytest.raises(ContractError):
            executor._check_cnn_plan(plan, manifest)
    monkeypatch.setattr(executor, "cpu_torch_available", lambda: True)
    executor._check_cnn_plan(plan, manifest)
    with pytest.raises(ContractError):
        executor._check_cnn_plan(plan, {**manifest, "representation": "raw_text"})
    with pytest.raises(ContractError):
        executor._check_cnn_plan(plan, {
            **manifest, "train": {"n_samples": 60_001},
        })
    with pytest.raises(ContractError):
        executor._check_cnn_plan(plan, {
            **manifest, "validation": {"n_samples": 100_001},
        })
    with pytest.raises(ContractError):
        executor._check_cnn_plan({"schema_version": "1.0", "pipeline": {}}, manifest)
