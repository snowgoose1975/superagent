"""Run a fixed Module C plan and score development validation only."""
import argparse
import json
from pathlib import Path

from evaluation_d.evaluate import evaluate
from executor_c.executor import execute
from executor_c.model_registry import CNN_MODEL_ID, cnn_pixels_pipeline


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_manifest", type=Path)
    p.add_argument("output", type=Path, help="New directory for C artifact and D score")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shift-pixels", type=int, choices=(0, 2), default=0)
    p.add_argument("--timeout-seconds", type=int, default=600)
    a = p.parse_args()
    manifest_path = a.data_manifest.resolve(strict=True)
    m = json.loads(manifest_path.read_text())
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema_version": "2.0",
        "task_id": m["task_id"], "data_version": m["data_version"],
        "experiment_id": "cpu_cnn_development",
        "representation": "image_tensor", "pipeline": cnn_pixels_pipeline(),
        "model": CNN_MODEL_ID,
        "params": {"epochs": a.epochs, "learning_rate": 0.0025, "shift_pixels": a.shift_pixels},
        "random_seed": a.seed, "timeout_seconds": a.timeout_seconds,
    }
    path = root / execute(plan, manifest_path, root)
    result = json.loads(path.read_text())
    print("C artifact status:", result["status"], flush=True)
    if result["status"] != "success":
        print(result["error"], flush=True)
        raise SystemExit(1)
    score = evaluate(path, manifest_path.with_name("evaluation_manifest.json"),
                     root / "validation.json", runs_root=root)
    print(json.dumps(score), flush=True)


if __name__ == "__main__":
    main()
