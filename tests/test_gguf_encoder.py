"""Regression checks for encoder isolation and frozen GGUF resource selection."""

from __future__ import annotations

import ctypes
import json
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from executor_c import gguf_encoder, text_encoder
from executor_c.model_registry import (
    GGUF_ENCODER_ID,
    TEXT_ENCODER_ID,
    TEXT_ENCODER_IDS,
    capabilities,
    normalize_pipeline,
    validate_model_pipeline,
)


@pytest.fixture(autouse=True)
def cpu_reference_backend(monkeypatch):
    monkeypatch.setenv("SUPERAGENT_GGUF_DEVICE", "cpu")


@pytest.mark.parametrize("name", [TEXT_ENCODER_ID, GGUF_ENCODER_ID])
@pytest.mark.parametrize("lexical", ["none", "char_tfidf", "char_tfidf_edits"])
def test_registered_encoder_preserves_name_and_supports_existing_features(name, lexical):
    plan = normalize_pipeline("raw_text", {
        "text_encoder": {"name": name, "params": {"field_mode": "separate", "lexical": lexical}},
    })
    assert plan["text_encoder"]["name"] == name
    if lexical != "none":
        validate_model_pipeline("paired_logistic_regression", plan)


def test_gguf_cache_is_separate_from_the_original_encoder(tmp_path):
    documents = np.array([["first", "second"], ["third", "fourth"]], dtype=object)
    output = np.ones((2, text_encoder.DIMENSION), dtype=np.float32)
    for encoder in (text_encoder.LocalTextEncoder(), gguf_encoder.GGUFTextEncoder()):
        encoder.device = "cpu"
        encoder.versions = {"mock": "1"}
        with mock.patch.object(encoder, "_encode", return_value=output) as encode:
            first, first_stats = encoder.transform(
                documents, ["a", "b"], "separate", cache_dir=tmp_path,
                source_hash="same-training-content", partition="train",
            )
            second, second_stats = encoder.transform(
                documents, ["a", "b"], "separate", cache_dir=tmp_path,
                source_hash="same-training-content", partition="train",
            )
            assert encode.call_count == 2
            assert not first_stats["cache_hit"] and second_stats["cache_hit"]
            np.testing.assert_array_equal(first, second)
    assert len(list(tmp_path.glob("*.npy"))) == 2


def test_token_batch_retains_eos_after_truncation_and_normalizes():
    encoder = gguf_encoder.GGUFTextEncoder()
    batch = mock.Mock()
    context = mock.Mock()
    encoder._model = SimpleNamespace(
        tokenize=lambda *args, **kwargs: list(range(300)), token_eos=lambda: 999,
        _batch=batch, _ctx=context,
    )
    vector = (ctypes.c_float * 2560)(*([1.0] * 2560))
    backend = SimpleNamespace(llama_get_embeddings_seq=lambda *args: vector)
    with mock.patch.dict(sys.modules, {"llama_cpp": backend}):
        result = encoder._encode(["long input"])
    tokens = batch.add_sequence.call_args.args[0]
    assert len(tokens) == text_encoder.MAX_LENGTH and tokens[-1] == 999
    assert encoder.truncated_fields == 1
    assert result.shape == (1, text_encoder.DIMENSION)
    assert result.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-6)


def test_gguf_load_uses_the_verified_cpu_backend():
    encoder = gguf_encoder.GGUFTextEncoder()
    loader = mock.Mock()
    backend = SimpleNamespace(LLAMA_POOLING_TYPE_LAST=3, Llama=loader)
    with (
        mock.patch.object(gguf_encoder, "prepare_gguf_weights") as prepare,
        mock.patch.dict(sys.modules, {"llama_cpp": backend}),
    ):
        encoder._load()
    prepare.assert_called_once_with("cache-only", timeout=0)
    assert loader.call_args.kwargs["n_gpu_layers"] == 0
    assert loader.call_args.kwargs["embedding"] is True
    assert encoder.device == "cpu"


def test_cache_only_missing_runtime_never_downloads():
    with mock.patch.object(gguf_encoder, "_runtime_ready", return_value=False), \
            mock.patch.object(gguf_encoder, "_download_weights") as download:
        with pytest.raises(text_encoder.EncoderError, match="runtime is missing"):
            text_encoder.prepare_weights("cache-only", name=GGUF_ENCODER_ID)
        download.assert_not_called()


def test_corrupted_weight_rejected_before_inference(tmp_path):
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"invalid")
    with mock.patch.object(gguf_encoder, "_weights_path", return_value=weights), \
            mock.patch.object(gguf_encoder, "GGUF_ROOT", tmp_path), \
            mock.patch.object(gguf_encoder, "_runtime_ready", return_value=True), \
            pytest.raises(text_encoder.EncoderError, match="checksum"):
        text_encoder.prepare_weights("cache-only", name=GGUF_ENCODER_ID)


def test_resource_and_capabilities_are_json_serializable():
    manifest = text_encoder.encoder_manifest(GGUF_ENCODER_ID)
    assert manifest["quantization"] == "Q5_K_M"
    assert manifest["revision"] == gguf_encoder.REVISION
    assert text_encoder.encoder_manifest()["name"] == TEXT_ENCODER_ID
    assert set(capabilities()["pipeline_components"]["text_encoder"]) == set(TEXT_ENCODER_IDS)
    json.dumps(manifest, allow_nan=False)


def test_unregistered_model_fails_without_a_download():
    with pytest.raises(ValueError, match="Unregistered"):
        text_encoder.create_text_encoder("untrusted/model")


def test_no_uv_uses_a_local_pip_bootstrap(tmp_path):
    environment = {}
    with (
        mock.patch.object(text_encoder.shutil, "which", return_value=None),
        mock.patch.object(text_encoder.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as create,
    ):
        command = text_encoder._runtime_install_command(
            tmp_path, tmp_path / "requirements.txt", environment, 30, binary_only=True,
        )
    assert create.call_args.args[0][1:4] == ["-m", "venv", "--copies"]
    assert create.call_args.args[0][-1] == str(tmp_path / ".installer")
    assert command[1:4] == ["-m", "pip", "install"]
    assert command[command.index("--target") + 1] == str(tmp_path)
    assert "--only-binary" in command


def test_missing_uv_does_not_hide_a_downloadable_gguf_candidate(tmp_path):
    with (
        mock.patch.object(gguf_encoder, "GGUF_ROOT", tmp_path),
        mock.patch.object(gguf_encoder, "_runtime_ready", return_value=False),
        mock.patch.object(gguf_encoder.shutil, "which", return_value=None),
        mock.patch.object(gguf_encoder.shutil, "disk_usage", return_value=SimpleNamespace(free=20_000_000_000)),
    ):
        assert gguf_encoder.gguf_status("download", n_rows=20, n_fields=1) == "downloadable"


def test_native_import_failure_does_not_publish_ready_runtime(tmp_path):
    runtime = tmp_path / "runtime"
    with (
        mock.patch.object(gguf_encoder, "GGUF_ROOT", tmp_path),
        mock.patch.object(gguf_encoder, "RUNTIME", runtime),
        mock.patch.object(gguf_encoder, "_runtime_ready", return_value=False),
        mock.patch.object(gguf_encoder, "_runtime_install_command", return_value=["installer"]),
        mock.patch.object(gguf_encoder.subprocess, "run", side_effect=[
            SimpleNamespace(returncode=0), SimpleNamespace(returncode=1),
        ]),
        pytest.raises(text_encoder.EncoderError, match="native library"),
    ):
        gguf_encoder._prepare_runtime(30)
    assert not (runtime / ".ready").exists()
