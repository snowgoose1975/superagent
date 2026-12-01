"""Build a source-only submission archive from tracked project files."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", ".cache", ".venv", "__pycache__", "sessions", "runs", "submission", "node_modules", "dist"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("use a new output archive path")
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    files = {}
    for name in filter(None, names):
        path = Path(name)
        if (set(path.parts) & EXCLUDED or path.suffix.lower() in {".log", ".gguf", ".safetensors", ".joblib", ".pyc"}
                or name == "SHA256SUMS.txt" or (path.name.startswith(".env") and path.name != ".env.example")):
            continue
        files[name] = (ROOT / path).read_bytes()
    required = {"main.py", "run_task.py", "run-task.sh", "run-task.ps1", "predict.py", "README.md", "requirements.txt"}
    if not required <= files.keys():
        raise RuntimeError("Source archive is missing a required entry point")
    hashes = {name: hashlib.sha256(payload).hexdigest() for name, payload in sorted(files.items())}
    manifest = {"kind": "SuperAgent source-only submission", "files": hashes,
                "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "content_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}
    files["SOURCE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    hashes["SOURCE_MANIFEST.json"] = hashlib.sha256(files["SOURCE_MANIFEST.json"]).hexdigest()
    files["SHA256SUMS.txt"] = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in sorted(files.items()):
            archive.writestr(name, payload)
    with zipfile.ZipFile(output) as archive:
        for name, digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise RuntimeError("Archive verification failed")
    print(json.dumps({"archive": str(output), "source_files": len(hashes), "bytes": output.stat().st_size,
                      "content_sha256": manifest["content_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
