"""Image device failures must retain a portable CPU fallback."""
from types import SimpleNamespace
import sys
from unittest import mock

import numpy as np

from executor_c import image_runtime
from executor_c.cnn_classifier import CnnImageClassifier


def test_device_auto_and_explicit_cpu(monkeypatch):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (2 * 1024**3, 8 * 1024**3)))
    monkeypatch.setenv("SUPERAGENT_IMAGE_DEVICE", "auto")
    assert image_runtime.device(torch) == "cuda"
    monkeypatch.setenv("SUPERAGENT_IMAGE_DEVICE", "cpu")
    assert image_runtime.device(torch) == "cpu"


def test_cnn_fit_restarts_on_cpu_after_gpu_failure(monkeypatch):
    import executor_c.cnn_classifier as module
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setattr(module, "_cpu_torch", lambda: torch)
    monkeypatch.setattr(image_runtime, "device", lambda _: "cuda")
    model = object.__new__(CnnImageClassifier)
    calls = []
    def fit(X, y, chosen):
        calls.append(chosen)
        if chosen == "cuda":
            raise RuntimeError("synthetic GPU out of memory")
        return model
    monkeypatch.setattr(model, "_fit_on_device", fit)
    assert model.fit(None, None) is model
    assert calls == ["cuda", "cpu"]


def test_cnn_inference_retries_on_cpu_after_gpu_failure(monkeypatch):
    import executor_c.cnn_classifier as module
    monkeypatch.setattr(module, "_cpu_torch", lambda: SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    monkeypatch.setattr(image_runtime, "device", lambda _: "cuda")
    model = object.__new__(CnnImageClassifier)
    calls = []
    def predict(X, chosen):
        calls.append(chosen)
        if chosen == "cuda":
            raise RuntimeError("synthetic GPU failure")
        return np.array([[0.25, 0.75]])
    monkeypatch.setattr(model, "_predict_on_device", predict)
    np.testing.assert_array_equal(model.predict_proba(None), [[0.25, 0.75]])
    assert calls == ["cuda", "cpu"]


def test_missing_image_runtime_automatically_falls_back_to_cpu_install(monkeypatch, tmp_path):
    from executor_c import text_encoder
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(image_runtime, "RUNTIMES", tmp_path)
    monkeypatch.setattr(image_runtime, "cuda_candidate", lambda: True)
    monkeypatch.setattr(image_runtime.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(image_runtime.importlib, "import_module", lambda _: SimpleNamespace(__version__="synthetic"))
    requirements = []
    def command(staging, path, *args, **kwargs):
        requirements.append(path.name)
        return ["synthetic-installer"]
    monkeypatch.setattr(text_encoder, "_runtime_install_command", command)
    with mock.patch.object(image_runtime.subprocess, "run", side_effect=[
        SimpleNamespace(returncode=1), SimpleNamespace(returncode=0), SimpleNamespace(returncode=0),
    ]):
        torch = image_runtime.ensure_torch()
    assert torch.__version__ == "synthetic"
    assert requirements == ["requirements-image-cnn-cuda.txt", "requirements-cpu-cnn.txt"]
    assert not (image_runtime.paths()[0] / ".ready").exists()
    assert (image_runtime.paths()[1] / ".ready").is_file()
