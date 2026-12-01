"""Portable submission entry point: bootstrap dependencies, then run main.py."""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@contextmanager
def setup_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + 1800
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Timed out waiting for the project dependency installer") from None
                    time.sleep(1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def environment():
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env.update(PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false")
    for key, default in {"UV_CONCURRENT_DOWNLOADS": "2", "UV_CONCURRENT_INSTALLS": "1",
                         "UV_CONCURRENT_BUILDS": "1", "UV_NO_PROGRESS": "1",
                         "SUPERAGENT_ENCODER_BATCH_SIZE": "4"}.items():
        env.setdefault(key, default)
    bypass = env.get("NO_PROXY", env.get("no_proxy", ""))
    bypass = ",".join(filter(None, (bypass, "aigc-api.hkust-gz.edu.cn")))
    env["NO_PROXY"] = env["no_proxy"] = bypass
    cnn = ROOT / ".cache/cpu-cnn-runtime"
    if cnn.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (env.get("PYTHONPATH"), str(cnn))))
    return env


def prepare_python(cache, env):
    cache = Path(cache).resolve()
    temporary = cache / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR"):
        env[name] = str(temporary)
    env.setdefault("UV_PYTHON_INSTALL_DIR", str(cache / "python"))
    with setup_lock(cache / "install.lock"):
        uv = shutil.which("uv.exe") or shutil.which("uv")
        if uv and Path(uv).suffix.lower() in {".cmd", ".bat"}:
            uv = None
        if uv is None:
            bootstrap = cache / "bootstrap"
            bootstrap_python = bootstrap / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            uv_path = bootstrap_python.with_name("uv.exe" if os.name == "nt" else "uv")
            if not uv_path.exists():
                subprocess.run([sys.executable, "-m", "venv", "--copies", str(bootstrap)], check=True, env=env)
                subprocess.run([str(bootstrap_python), "-m", "pip", "install", "uv"], check=True, env=env)
            uv = str(uv_path)
        venv = cache / "quality-venv"
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            selected_python = sys.executable if sys.version_info[:2] == (3, 12) else "3.12"
            command = [uv, "--no-config", "venv", "--python", selected_python]
            if venv.exists():
                command.append("--allow-existing")
            subprocess.run([*command, str(venv)], check=True, env=env)
        requirements = [ROOT / "requirements.txt", ROOT / "requirements-quality.txt"]
        fingerprint = hashlib.sha256(b"".join(path.read_bytes() for path in requirements)).hexdigest()
        marker = venv / ".requirements"
        if not marker.exists() or marker.read_text().strip() != fingerprint:
            env.setdefault("UV_CACHE_DIR", str(cache / "uv"))
            subprocess.run([uv, "--no-config", "pip", "install", "--python", str(python),
                            "-r", str(ROOT / "requirements-quality.txt")], check=True, cwd=ROOT, env=env)
            marker.write_text(fingerprint + "\n", encoding="utf-8")
        return python


def build_command(python, args, extra):
    command = [str(python), "-u", str(ROOT / "main.py"), "run", "--task", str(args.task.resolve()),
               "--planner", args.planner, "--b-analysis", args.b_analysis]
    for option in ("performance", "require_complete", "refit_on_validation"):
        command.append("--" + ("" if getattr(args, option) else "no-") + option.replace("_", "-"))
    # main.py only has negative options for final refit. The other two positive
    # switches are omitted when disabled rather than forwarded as unknown flags.
    command = [item for item in command if item not in {"--no-performance", "--no-require-complete"}]
    return command + extra


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, nargs="?", help="Complete task directory")
    parser.add_argument("--planner", choices=("school", "offline"), default="school")
    parser.add_argument("--b-analysis", choices=("auto", "llm", "rules"), default="auto")
    parser.add_argument("--performance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-complete", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--refit-on-validation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--setup-cache", type=Path,
                        default=Path(os.environ.get("SUPERAGENT_SETUP_CACHE", str(ROOT / ".cache/setup"))) / os.name)
    parser.add_argument("--bootstrap", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check", action="store_true", help="Check environment only; no task data or API requests")
    args, extra = parser.parse_known_args(argv)
    if not args.check and (args.task is None or not args.task.is_dir()):
        parser.error("provide an existing task directory")
    try:
        env = environment()
        python = prepare_python(args.setup_cache, env) if args.bootstrap else Path(sys.executable)
        if args.check:
            return subprocess.run([str(python), "-c", "import sys,numpy,pandas,sklearn,joblib,PIL; assert sys.version_info[:2] == (3,12); print('SuperAgent environment ready (Python 3.12).')"],
                                  cwd=ROOT, env=env).returncode
        return subprocess.run(build_command(python, args, extra), cwd=ROOT, env=env).returncode
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Launcher failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
