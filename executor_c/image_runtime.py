"""On-demand project-local Torch installation and image device selection."""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIMES = ROOT / ".cache/image-runtime"


def cuda_candidate():
    policy = os.environ.get("SUPERAGENT_IMAGE_DEVICE", "auto")
    if policy not in {"auto", "cpu", "cuda"}:
        raise ValueError("SUPERAGENT_IMAGE_DEVICE must be auto, cpu, or cuda")
    if policy == "cpu" or shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5, check=False)
        return result.returncode == 0 and int(result.stdout.splitlines()[0].strip()) >= 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return False


def paths():
    return [RUNTIMES / f"{backend}-{sys.implementation.cache_tag}" for backend in ("cu128", "cpu")]


def activate_cached():
    candidates = paths() if cuda_candidate() else list(reversed(paths()))
    for path in candidates:
        if (path / ".ready").is_file():
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
            return True
    return False


def available():
    return importlib.util.find_spec("torch") is not None or activate_cached()


def ensure_torch():
    if sys.modules.get("torch") is not None:
        return sys.modules["torch"]
    failed_runtime = False
    if importlib.util.find_spec("torch") is not None:
        # Reuse a caller's installation without replacing or downgrading it.
        try:
            return importlib.import_module("torch")
        except (ImportError, OSError, RuntimeError):
            failed_runtime = True
            for name in list(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name, None)
            print("[C] Existing Torch could not load; preparing an isolated CPU fallback.", flush=True)
    if not failed_runtime and activate_cached():
        try:
            return importlib.import_module("torch")
        except (ImportError, OSError, RuntimeError):
            failed_runtime = True
            for path in paths():
                if str(path) in sys.path:
                    sys.path.remove(str(path))
            for name in list(sys.modules):
                if name == "torch" or name.startswith("torch."):
                    sys.modules.pop(name, None)
    from executor_c.text_encoder import _public_environment, _runtime_install_command
    from run_task import setup_lock
    RUNTIMES.mkdir(parents=True, exist_ok=True)
    backends = ("cu128", "cpu") if cuda_candidate() and not failed_runtime else ("cpu",)
    with setup_lock(RUNTIMES / "install.lock"):
        if not failed_runtime and activate_cached():
            return importlib.import_module("torch")
        for backend in backends:
            destination = RUNTIMES / f"{backend}-{sys.implementation.cache_tag}"
            staging = Path(tempfile.mkdtemp(prefix=".install-", dir=RUNTIMES))
            try:
                env = _public_environment()
                for key in ("TEMP", "TMP", "TMPDIR"):
                    env[key] = str(staging)
                requirements = ROOT / ("requirements-image-cnn-cuda.txt" if backend == "cu128" else "requirements-cpu-cnn.txt")
                command = _runtime_install_command(staging, requirements, env, 1800, binary_only=True)
                print(f"[C] Preparing the selected image CNN's {backend} Torch dependencies.", flush=True)
                installed = subprocess.run(command, env=env, timeout=1800, check=False)
                if installed.returncode:
                    raise RuntimeError("Image Torch installation failed")
                probe = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"],
                                       env={**env, "PYTHONPATH": str(staging)}, timeout=120, check=False)
                if probe.returncode:
                    raise RuntimeError("Image Torch import probe failed")
                bootstrap = staging / ".installer"
                if bootstrap.exists():
                    if not bootstrap.resolve().is_relative_to(staging.resolve()):
                        raise RuntimeError("Image installer escaped staging")
                    shutil.rmtree(bootstrap)
                (staging / ".ready").write_text(json.dumps({"backend": backend, "torch": "2.11.0"}))
                staging.rename(destination)
                sys.path.insert(0, str(destination))
                return importlib.import_module("torch")
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                print(f"[C] Image {backend} runtime unavailable ({type(exc).__name__}).", flush=True)
            finally:
                if staging.exists() and staging.resolve().parent == RUNTIMES.resolve():
                    shutil.rmtree(staging)
    raise RuntimeError("Could not prepare an image Torch runtime")


def device(torch):
    if os.environ.get("SUPERAGENT_IMAGE_DEVICE", "auto") == "cpu":
        return "cpu"
    try:
        return "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 1024**3 else "cpu"
    except (RuntimeError, AssertionError):
        return "cpu"


def has_cuda_runtime():
    try:
        return "+cu" in importlib.metadata.version("torch") or (paths()[0] / ".ready").is_file()
    except importlib.metadata.PackageNotFoundError:
        return (paths()[0] / ".ready").is_file()
