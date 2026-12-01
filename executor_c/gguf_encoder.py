"""Pinned official Qwen 4B GGUF adapter with optional isolated CUDA inference."""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from executor_c.model_registry import GGUF_ENCODER_ID
from executor_c.text_encoder import (
    DIMENSION,
    MAX_FEATURE_BYTES,
    MAX_LENGTH,
    MODES,
    PROJECT_ROOT,
    WEIGHTS_ROOT,
    EncoderError,
    LocalTextEncoder,
    _public_environment,
    _runtime_install_command,
    _sha,
)

REPOSITORY = "Qwen/Qwen3-Embedding-4B-GGUF"
REVISION = "f4602530db1d980e16da9d7d3a70294cf5c190be"
FILENAME = "Qwen3-Embedding-4B-Q5_K_M.gguf"
WEIGHT_BYTES = 2_888_936_736
WEIGHT_SHA256 = "9fd05563211c2d69d74abb8769fa92983a102d11575b2517a119b0037dff217c"
RUNTIME_VERSION = "0.3.38"
DOWNLOAD_TIMEOUT = 7200
GGUF_ROOT = Path(os.environ.get("SUPERAGENT_GGUF_CACHE", str(WEIGHTS_ROOT / "gguf-4b"))).resolve()
RUNTIME = GGUF_ROOT / f"runtime-cpu-{RUNTIME_VERSION}-v2-{sys.implementation.cache_tag}"
RUNTIME_PACKAGES = ("llama-cpp-python", "diskcache", "filelock", "huggingface-hub")


def gguf_manifest(name: str = GGUF_ENCODER_ID) -> dict:
    if name != GGUF_ENCODER_ID:
        raise ValueError("Unregistered GGUF encoder")
    return {
        "name": name, "repository": REPOSITORY, "revision": REVISION,
        "filename": FILENAME, "weights_sha256": WEIGHT_SHA256,
        "quantization": "Q5_K_M", "max_length": MAX_LENGTH, "dimension": DIMENSION,
        "native_dimension": 2560, "pooling": "last_token_l2", "adapter_version": 1,
    }


def gguf_versions() -> dict[str, str | None]:
    if (RUNTIME / ".ready").is_file() and str(RUNTIME) not in sys.path:
        sys.path.append(str(RUNTIME))
    versions = {}
    for package in RUNTIME_PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _runtime_ready() -> bool:
    versions = gguf_versions()
    return versions["llama-cpp-python"] == RUNTIME_VERSION and all(versions.values())


def _weights_path() -> Path:
    return GGUF_ROOT / REVISION / FILENAME


def gguf_status(mode: str, *, n_rows: int, n_fields: int, name: str = GGUF_ENCODER_ID) -> str:
    gguf_manifest(name)
    if mode == "disabled":
        return "disabled"
    if n_rows * n_fields * DIMENSION * 4 > MAX_FEATURE_BYTES:
        return "feature_limit"
    ready = _runtime_ready()
    if ready and _weights_path().is_file() and _weights_path().stat().st_size == WEIGHT_BYTES:
        return "cached"
    if mode == "cache-only":
        return "cache_missing" if ready else "missing_dependencies"
    parent = next(path for path in (GGUF_ROOT, *GGUF_ROOT.parents) if path.is_dir())
    required = 2_000_000_000 if _weights_path().is_file() else WEIGHT_BYTES + 2_000_000_000
    return "downloadable" if shutil.disk_usage(parent).free >= required else "disk_limit"


def _prepare_runtime(timeout: float) -> bool:
    if _runtime_ready():
        return False
    GGUF_ROOT.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".runtime-", dir=GGUF_ROOT))
    if staging.resolve().parent != GGUF_ROOT.resolve():
        raise EncoderError("ENCODER_DEPENDENCIES", "Runtime staging must stay inside the encoder cache")
    environment = _public_environment()
    environment.setdefault("UV_CACHE_DIR", str(GGUF_ROOT / "install-cache"))
    for key in ("TEMP", "TMP", "TMPDIR"):
        environment[key] = str(staging)
    environment.setdefault("UV_LINK_MODE", "copy")
    print("[C] Preparing the selected GGUF encoder's CPU dependencies.", flush=True)
    try:
        command = _runtime_install_command(
            staging, PROJECT_ROOT / "requirements-encoder-gguf.txt", environment, timeout,
            binary_only=True,
        )
        result = subprocess.run(
            command,
            env=environment, timeout=timeout, check=False,
        )
        if result.returncode:
            raise EncoderError("ENCODER_DEPENDENCIES", "The isolated GGUF CPU runtime installation failed")
        probe_environment = {**environment, "PYTHONPATH": str(staging)}
        probe = subprocess.run(
            [sys.executable, "-c", "from llama_cpp import Llama, LLAMA_POOLING_TYPE_LAST, llama_get_embeddings_seq; import diskcache, filelock, huggingface_hub"],
            env=probe_environment, timeout=min(timeout, 120), check=False,
        )
        if probe.returncode:
            raise EncoderError("ENCODER_DEPENDENCIES", "Installed GGUF runtime could not import its native library")
        bootstrap = staging / ".installer"
        if bootstrap.is_dir():
            if not bootstrap.resolve().is_relative_to(staging.resolve()):
                raise EncoderError("ENCODER_DEPENDENCIES", "Installer staging escaped the runtime cache")
            shutil.rmtree(bootstrap)
        (staging / ".ready").touch()
        try:
            staging.rename(RUNTIME)
        except OSError:
            if not (RUNTIME / ".ready").is_file():
                raise
    except subprocess.TimeoutExpired as exc:
        raise EncoderError("ENCODER_DEPENDENCIES", "GGUF CPU dependency preparation timed out") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    if not _runtime_ready():
        raise EncoderError("ENCODER_DEPENDENCIES", "The GGUF runtime version does not match the pinned version")
    return True


def _fetch_weights() -> None:
    from huggingface_hub import hf_hub_download

    target = _weights_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    incomplete = GGUF_ROOT / "hub" / ("models--" + REPOSITORY.replace("/", "--")) / "blobs" / (WEIGHT_SHA256 + ".incomplete")
    previous = target.with_suffix(".gguf.incomplete")
    if previous.is_file() and not incomplete.exists():
        incomplete.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous, incomplete)
    failures = 0
    while True:
        previous_size = incomplete.stat().st_size if incomplete.is_file() else 0
        try:
            source = Path(hf_hub_download(
                repo_id=REPOSITORY, filename=FILENAME, revision=REVISION,
                token=False, endpoint="https://huggingface.co", cache_dir=GGUF_ROOT / "hub",
            )).resolve(strict=True)
            break
        except (OSError, RuntimeError):
            size = incomplete.stat().st_size if incomplete.is_file() else 0
            failures = 0 if size > previous_size else failures + 1
            if failures >= 3:
                raise
            print("[C] Resuming the incomplete 4B weight transfer.", flush=True)
            time.sleep(2)
    if source.stat().st_size != WEIGHT_BYTES or _sha(source) != WEIGHT_SHA256:
        raise EncoderError("ENCODER_CACHE_INVALID", "The 4B weight size or checksum does not match")
    # Publish only a completely verified file on the same filesystem.
    staging = target.with_suffix(".verified")
    try:
        os.link(source, staging)
    except OSError:
        shutil.copyfile(source, staging)
    os.replace(staging, target)


def _download_weights(deadline: float) -> None:
    environment = _public_environment()
    environment["SUPERAGENT_GGUF_CACHE"] = str(GGUF_ROOT)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(PROJECT_ROOT), str(RUNTIME), environment.get("PYTHONPATH"),
    )))
    environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
    environment["HF_HUB_DISABLE_XET"] = "1"
    with subprocess.Popen(
        [sys.executable, "-m", "executor_c.gguf_encoder", "--download"],
        env=environment,
    ) as download:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EncoderError("ENCODER_DOWNLOAD_TIMEOUT", "The 4B weight download timed out; partial data was retained")
                try:
                    code = download.wait(timeout=min(20, remaining))
                    break
                except subprocess.TimeoutExpired:
                    blobs = GGUF_ROOT / "hub" / ("models--" + REPOSITORY.replace("/", "--")) / "blobs"
                    partial = blobs / (WEIGHT_SHA256 + ".incomplete")
                    size = partial.stat().st_size if partial.is_file() else 0
                    print(f"[C] 4B weights: {size / 1e6:.0f} / {WEIGHT_BYTES / 1e6:.0f} MB", flush=True)
        finally:
            if download.poll() is None:
                download.kill()
                download.wait()
    if code or not _weights_path().is_file():
        raise EncoderError("ENCODER_DOWNLOAD_FAILED", "The Hugging Face 4B download failed; cached partial data was retained")


def prepare_gguf_weights(mode: str, *, timeout: float, name: str = GGUF_ENCODER_ID) -> dict:
    gguf_manifest(name)
    if mode not in MODES or mode == "disabled":
        raise EncoderError("ENCODER_DISABLED", "The GGUF encoder is disabled")
    started = time.monotonic()
    installed = _prepare_runtime(timeout) if mode == "download" else False
    if not _runtime_ready():
        raise EncoderError("ENCODER_DEPENDENCIES", "The pinned GGUF CPU runtime is missing")
    from executor_c.llama_cuda import prepare as prepare_cuda
    cuda_runtime = prepare_cuda(GGUF_ROOT, mode, max(0, timeout - (time.monotonic() - started)))
    from filelock import FileLock

    GGUF_ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(GGUF_ROOT / (REVISION + ".lock")), timeout=max(timeout, 1)):
        cached = _weights_path().is_file()
        if not cached:
            if mode != "download":
                raise EncoderError("ENCODER_CACHE_MISSING", "The 4B GGUF weights are missing; enable downloads")
            _download_weights(started + timeout)
        if _weights_path().stat().st_size != WEIGHT_BYTES or _sha(_weights_path()) != WEIGHT_SHA256:
            raise EncoderError("ENCODER_CACHE_INVALID", "The cached 4B GGUF checksum does not match")
    return {
        "weight_cache_hit": cached, "runtime_installed": installed,
        "asset_bytes": WEIGHT_BYTES, "prepare_seconds": round(time.monotonic() - started, 3),
        "cuda_runtime": cuda_runtime,
    }


class GGUFTextEncoder(LocalTextEncoder):
    """Use a verified CUDA worker when available, retaining the CPU fallback."""

    def __init__(self, name: str = GGUF_ENCODER_ID) -> None:
        gguf_manifest(name)
        self.name = name
        self.device = "cpu"
        self.versions = gguf_versions()
        from executor_c.llama_cuda import CUDA_VERSION, selected
        if selected(GGUF_ROOT):
            self.device = "cuda"
            self.versions = {**self.versions, "llama-cpp-python": CUDA_VERSION, "gguf_backend": "cu130"}
        self.truncated_fields = 0
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        prepare_gguf_weights("cache-only", timeout=0)
        from llama_cpp import LLAMA_POOLING_TYPE_LAST, Llama

        self._model = Llama(
            model_path=str(_weights_path()), embedding=True, pooling_type=LLAMA_POOLING_TYPE_LAST,
            n_ctx=MAX_LENGTH, n_batch=MAX_LENGTH, n_ubatch=MAX_LENGTH,
            n_gpu_layers=0, n_threads=min(8, os.cpu_count() or 1), verbose=False,
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.device == "cuda":
            from executor_c.llama_cuda import encode
            prepare_gguf_weights("cache-only", timeout=0)
            vectors, truncated = encode(GGUF_ROOT, _weights_path(), texts)
            self.truncated_fields += truncated
            return vectors
        return self._encode_local(texts)

    def transform(self, *args, **kwargs):
        try:
            return super().transform(*args, **kwargs)
        except EncoderError as exc:
            if self.device != "cuda" or exc.code not in {"ENCODER_GPU_UNAVAILABLE", "ENCODER_OUTPUT_INVALID"}:
                raise
            self.device = "cpu"
            self.versions = gguf_versions()
            self._model = None
            print("[C] GGUF GPU inference failed; retrying the partition on CPU.", flush=True)
            # Retry before publishing a CUDA cache entry. CPU and CUDA caches
            # retain distinct device and runtime identities.
            return super().transform(*args, **kwargs)

    def _encode_local(self, texts: list[str]) -> np.ndarray:
        self._load()
        from llama_cpp import llama_get_embeddings_seq

        output = []
        next_report = time.monotonic() + 20
        for index, text in enumerate(texts):
            tokens = self._model.tokenize(text.encode("utf-8"), add_bos=False, special=False)
            if len(tokens) >= MAX_LENGTH:
                self.truncated_fields += 1
            tokens = tokens[:MAX_LENGTH - 1] + [self._model.token_eos()]
            # Use the pinned runtime's token-batch interface to keep EOS after truncation.
            self._model._ctx.kv_cache_clear()
            self._model._batch.reset()
            self._model._batch.add_sequence(tokens, 0, True)
            self._model._ctx.decode(self._model._batch)
            pointer = llama_get_embeddings_seq(self._model._ctx.ctx, 0)
            if not pointer:
                raise EncoderError("ENCODER_OUTPUT_INVALID", "The 4B backend returned no pooled embedding")
            vector = np.asarray(pointer[:2560], dtype=np.float32)
            if vector.shape != (2560,) or not np.isfinite(vector).all():
                raise EncoderError("ENCODER_OUTPUT_INVALID", "The 4B backend returned an invalid vector")
            vector = vector[:DIMENSION]
            norm = np.linalg.norm(vector)
            if norm == 0:
                raise EncoderError("ENCODER_OUTPUT_INVALID", "The 4B backend returned a zero vector")
            output.append(vector / norm)
            if time.monotonic() >= next_report:
                print(f"[Encoder] Encoded {index + 1}/{len(texts)} texts (4B Q5_K_M {self.device.upper()})", flush=True)
                next_report = time.monotonic() + 20
        return np.asarray(output, dtype=np.float32).reshape(len(texts), DIMENSION)


if __name__ == "__main__":
    if sys.argv[1:] != ["--download"]:
        raise SystemExit("Use --download to prepare the pinned official GGUF weights")
    try:
        _fetch_weights()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[C] GGUF download failed ({type(exc).__name__}).", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
