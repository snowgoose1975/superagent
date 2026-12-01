"""Optional, isolated CUDA runtime for the selected GGUF encoder."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from executor_c.text_encoder import EncoderError, PROJECT_ROOT, _public_environment, _runtime_install_command

CUDA_VERSION = "0.3.37"
WHEELS = {
    "win32": ("win_amd64", "f69bfa0cc23bcdf7ff1f3381c4b92d91667cb1b546a5312d939241426c150522"),
    "linux": ("manylinux_2_35_x86_64", "04dd342691e03dec2d4f9f666e750f7e3168e2946998204756b7624fac3504a6"),
}
_FAILED = False


def runtime_path(root):
    return Path(root) / f"runtime-cuda-cu130-{CUDA_VERSION}-{sys.implementation.cache_tag}"


def ready(root):
    path = runtime_path(root)
    try:
        marker = json.loads((path / ".ready").read_text())
        return marker == {"version": CUDA_VERSION, "backend": "cu130", "gpu_offload": True}
    except (OSError, ValueError):
        return False


def available():
    """Detect usable NVIDIA memory without requiring Torch or installing drivers."""
    requested = os.environ.get("SUPERAGENT_GGUF_DEVICE", "auto")
    if requested not in {"auto", "cpu", "cuda"}:
        raise EncoderError("ENCODER_CONFIG", "SUPERAGENT_GGUF_DEVICE must be auto, cpu, or cuda")
    if requested == "cpu" or platform.machine().lower() not in {"amd64", "x86_64"}:
        return False
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return False
    try:
        result = subprocess.run([executable, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=False)
        # GPU 0 is the default device used by the runtime.
        return result.returncode == 0 and int(result.stdout.splitlines()[0].strip()) >= 4096
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return False


def selected(root):
    return not _FAILED and ready(root) and available()


def prepare(root, mode, timeout):
    """Install a pinned public CUDA wheel only when an encoder is selected."""
    global _FAILED
    if not available() or _FAILED:
        return {"available": False, "installed": False}
    if ready(root):
        return {"available": True, "installed": False, "version": CUDA_VERSION}
    if mode != "download":
        return {"available": False, "installed": False}
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    staging = None
    try:
        if sys.platform not in WHEELS:
            raise EncoderError("ENCODER_GPU_UNAVAILABLE", "No pinned CUDA wheel for this platform")
        tag, digest = WHEELS[sys.platform]
        wheel = (f"https://github.com/abetlen/llama-cpp-python/releases/download/v{CUDA_VERSION}-cu130/"
                 f"llama_cpp_python-{CUDA_VERSION}-py3-none-{tag}.whl#sha256={digest}")
        from filelock import FileLock
        with FileLock(str(root / "cuda-runtime.lock"), timeout=max(timeout, 1)):
            if ready(root):
                return {"available": True, "installed": False, "version": CUDA_VERSION}
            staging = Path(tempfile.mkdtemp(prefix=".cuda-runtime-", dir=root))
            if staging.resolve().parent != root:
                raise EncoderError("ENCODER_GPU_UNAVAILABLE", "CUDA staging escaped the encoder cache")
            environment = _public_environment()
            for key in ("TEMP", "TMP", "TMPDIR"):
                environment[key] = str(staging)
            environment.setdefault("UV_CACHE_DIR", str(root / "install-cache"))
            environment.setdefault("UV_LINK_MODE", "copy")
            command = _runtime_install_command(staging, PROJECT_ROOT / "requirements-encoder-gguf-cuda.txt",
                                               environment, max(timeout, 1), binary_only=True)
            command.append(wheel)
            print("[C] Preparing the selected GGUF encoder's optional CUDA runtime.", flush=True)
            result = subprocess.run(command, env=environment, timeout=max(timeout, 1), check=False)
            if result.returncode:
                raise EncoderError("ENCODER_GPU_UNAVAILABLE", "CUDA wheel installation failed")
            probe = subprocess.run(
                [sys.executable, "-c", "from llama_cpp import Llama, LLAMA_POOLING_TYPE_LAST, llama_get_embeddings_seq, llama_supports_gpu_offload; assert llama_supports_gpu_offload()"],
                env={**environment, "PYTHONPATH": str(staging)}, timeout=min(max(timeout, 1), 120), check=False,
            )
            if probe.returncode:
                raise EncoderError("ENCODER_GPU_UNAVAILABLE", "CUDA native-library probe failed")
            bootstrap = staging / ".installer"
            if bootstrap.exists():
                if not bootstrap.resolve().is_relative_to(staging.resolve()):
                    raise EncoderError("ENCODER_GPU_UNAVAILABLE", "CUDA bootstrap escaped staging")
                shutil.rmtree(bootstrap)
            (staging / ".ready").write_text(json.dumps({"version": CUDA_VERSION, "backend": "cu130", "gpu_offload": True}))
            staging.rename(runtime_path(root))
        return {"available": True, "installed": True, "version": CUDA_VERSION}
    except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
        _FAILED = True
        print(f"[C] CUDA preparation unavailable ({type(exc).__name__}); using the CPU runtime.", flush=True)
        return {"available": False, "installed": False, "fallback": type(exc).__name__}
    finally:
        if staging is not None and staging.exists() and staging.resolve().parent == root:
            shutil.rmtree(staging)


def encode(root, weights, texts):
    """Isolate native CUDA errors from the parent and CPU fallback runtime."""
    root = Path(root).resolve()
    with tempfile.TemporaryDirectory(prefix=".cuda-inference-", dir=root) as temporary:
        folder = Path(temporary)
        request = folder / "request.json"
        request.write_text(json.dumps({"weights": str(weights), "texts": texts}, ensure_ascii=False), encoding="utf-8")
        env = _public_environment()
        env["PYTHONPATH"] = os.pathsep.join([str(runtime_path(root)), str(PROJECT_ROOT)])
        env["PYTHONUTF8"] = "1"
        result = subprocess.run([sys.executable, "-u", "-m", "executor_c.llama_cuda", str(request)],
                                env=env, check=False)
        if result.returncode:
            raise EncoderError("ENCODER_GPU_UNAVAILABLE", "CUDA inference worker failed")
        try:
            matrix = np.load(folder / "vectors.npy", allow_pickle=False)
            stats = json.loads((folder / "stats.json").read_text())
            return matrix, stats["truncated_fields"]
        except (OSError, ValueError, KeyError) as exc:
            raise EncoderError("ENCODER_GPU_UNAVAILABLE", "CUDA inference worker returned invalid artifacts") from exc


if __name__ == "__main__":
    from llama_cpp import LLAMA_POOLING_TYPE_LAST, Llama
    from executor_c.gguf_encoder import GGUFTextEncoder
    from executor_c.text_encoder import MAX_LENGTH

    request_file = Path(sys.argv[1]).resolve(strict=True)
    payload = json.loads(request_file.read_text(encoding="utf-8"))
    encoder = GGUFTextEncoder.__new__(GGUFTextEncoder)
    encoder.device = "cuda"
    encoder.truncated_fields = 0
    encoder._model = Llama(model_path=payload["weights"], embedding=True, pooling_type=LLAMA_POOLING_TYPE_LAST,
                           n_ctx=MAX_LENGTH, n_batch=MAX_LENGTH, n_ubatch=MAX_LENGTH,
                           n_gpu_layers=-1, n_threads=min(8, os.cpu_count() or 1), verbose=False)
    vectors = encoder._encode_local(payload["texts"])
    np.save(request_file.parent / "vectors.npy", vectors, allow_pickle=False)
    (request_file.parent / "stats.json").write_text(json.dumps({"truncated_fields": encoder.truncated_fields}))
