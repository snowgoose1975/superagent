"""CUDA setup and failures must preserve the portable CPU execution path."""
from types import SimpleNamespace
from unittest import mock

import numpy as np

from executor_c import gguf_encoder, llama_cuda
from executor_c.text_encoder import DIMENSION, EncoderError


def test_cpu_choice_does_not_probe_or_install(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPERAGENT_GGUF_DEVICE", "cpu")
    with mock.patch.object(llama_cuda.subprocess, "run") as call:
        assert llama_cuda.prepare(tmp_path, "download", 20)["available"] is False
    call.assert_not_called()


def test_cache_only_never_installs_cuda(monkeypatch, tmp_path):
    monkeypatch.setattr(llama_cuda, "available", lambda: True)
    monkeypatch.setattr(llama_cuda, "_FAILED", False)
    with mock.patch.object(llama_cuda, "_runtime_install_command") as install:
        assert llama_cuda.prepare(tmp_path, "cache-only", 20)["available"] is False
    install.assert_not_called()


def test_failed_native_cuda_probe_does_not_publish_ready_or_touch_cpu(monkeypatch, tmp_path):
    cpu = tmp_path / "cpu-runtime"
    cpu.mkdir()
    (cpu / "sentinel").write_text("keep")
    monkeypatch.setattr(llama_cuda, "available", lambda: True)
    monkeypatch.setattr(llama_cuda, "_FAILED", False)
    monkeypatch.setattr(llama_cuda, "_runtime_install_command", lambda *a, **k: ["installer"])
    with mock.patch.object(llama_cuda.subprocess, "run", side_effect=[
        SimpleNamespace(returncode=0), SimpleNamespace(returncode=1),
    ]):
        assert llama_cuda.prepare(tmp_path, "download", 20)["available"] is False
    assert not llama_cuda.ready(tmp_path)
    assert (cpu / "sentinel").read_text() == "keep"


def test_gpu_failure_retries_cpu_without_writing_cpu_vectors_to_gpu_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SUPERAGENT_GGUF_DEVICE", "cpu")
    encoder = gguf_encoder.GGUFTextEncoder()
    encoder.device = "cuda"
    encoder.versions = {"gguf_backend": "cu130"}
    monkeypatch.setattr(gguf_encoder, "gguf_versions", lambda: {"gguf_backend": "cpu"})
    def encode(texts):
        if encoder.device == "cuda":
            raise EncoderError("ENCODER_GPU_UNAVAILABLE", "synthetic CUDA crash")
        return np.ones((len(texts), DIMENSION), dtype=np.float32)
    monkeypatch.setattr(encoder, "_encode", encode)
    matrix, stats = encoder.transform(np.array([["example"]], dtype=object), ["text"], "shared",
                                      cache_dir=tmp_path, source_hash="same-content", partition="train")
    assert encoder.device == "cpu" and matrix.shape == (1, DIMENSION)
    assert not stats["cache_hit"]
    assert len(list(tmp_path.glob("*.npy"))) == 1
    _, repeated = encoder.transform(np.array([["example"]], dtype=object), ["text"], "shared",
                                    cache_dir=tmp_path, source_hash="same-content", partition="train")
    assert repeated["cache_hit"]
