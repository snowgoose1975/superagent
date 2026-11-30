"""Refit a locked leaf-neighbour plan in a bounded local worker."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any

from executor_c.contracts import (
    ContractError,
    publish_json,
    read_json,
    read_sample_ids,
    resolve_data_path,
    sha256_file,
    validate_manifest,
    validate_plan,
    write_json,
)
from executor_c.model_registry import (
    LEAF_MODEL_ID,
    MAX_LEAF_COLUMNS,
    MAX_LEAF_ONEHOT_WIDTH,
    MAX_LEAF_ROWS,
    MAX_TIMEOUT_SECONDS,
)

_MIB = 1024 * 1024
RECOVERABLE_REFIT_ERRORS = frozenset({"FINAL_REFIT_TIMEOUT", "FINAL_REFIT_RESOURCE", "FINAL_REFIT_EXECUTION"})
_INPUT_LIMITS = {
    "data_manifest.json": _MIB,
    "evaluation_manifest.json": _MIB,
    "metadata/profile.json": _MIB,
    "native_train.json": 128 * _MIB,
    "native_validation.json": 128 * _MIB,
    "y_train.npy": _MIB,
    "valid_ids.csv": 8 * _MIB,
    "validation_labels.csv": 8 * _MIB,
    "label_mapping.json": _MIB,
}


def _verify_input(directory: Path, name: str, expected: dict[str, str]) -> None:
    path = resolve_data_path(directory, name)
    if sha256_file(path, max_bytes=_INPUT_LIMITS[name]) != expected.get(name):
        raise ContractError("FINAL_REFIT_FAILED", f"The prepared refit input changed: {name}")


def _fit(request: dict[str, Any], output: Path) -> dict[str, Any]:
    import joblib
    import numpy as np
    import pandas as pd

    from data_b.npy_reader import read_npy_array
    from evaluation_d.evaluate import read_validation_labels
    from executor_c.model_factory import build_estimator
    from executor_c.native_table import load_native_tables

    plan = validate_plan(request["plan"])
    if plan["model"] != LEAF_MODEL_ID:
        raise ContractError("FINAL_REFIT_FAILED", "The refit request must use the locked leaf-neighbour plan")
    directory = Path(request["prepared_dir"]).resolve(strict=True)
    expected = request["artifact_sha256"]
    if set(expected) != set(_INPUT_LIMITS):
        raise ContractError("FINAL_REFIT_FAILED", "The prepared refit artifact proofs are incomplete")
    _verify_input(directory, "data_manifest.json", expected)
    manifest = validate_manifest(directory / "data_manifest.json", plan)
    if manifest["schema_version"] != "1.0":
        raise ContractError("FINAL_REFIT_FAILED", "The refit requires a native tabular package")
    n_train = manifest["train"]["n_samples"]
    n_validation = manifest["validation"]["n_samples"]
    n_fit = n_train + n_validation
    if n_fit > MAX_LEAF_ROWS:
        return {"status": "skipped", "reason": "combined_row_limit"}
    for name in ("native_train.json", "native_validation.json"):
        if resolve_data_path(directory, name).stat().st_size > _INPUT_LIMITS[name]:
            return {"status": "skipped", "reason": "native_input_size_limit"}
    for name in _INPUT_LIMITS:
        _verify_input(directory, name, expected)

    evaluation = read_json(directory / "evaluation_manifest.json", max_bytes=_MIB)
    identity = {key: plan[key] for key in ("task_id", "data_version", "experiment_id", "model", "random_seed")}
    if (
        evaluation.get("schema_version") != "1.0"
        or evaluation.get("task_id") != plan["task_id"]
        or evaluation.get("data_version") != plan["data_version"]
        or evaluation.get("data_manifest_path") != "data_manifest.json"
        or evaluation.get("labels_path") != "validation_labels.csv"
        or manifest["train"]["labels_path"] != "y_train.npy"
        or manifest["validation"]["sample_ids_path"] != "valid_ids.csv"
        or [item["id"] for item in manifest["classes"]] != [0, 1]
    ):
        raise ContractError("FINAL_REFIT_FAILED", "The prepared refit labels or classes do not match the locked plan")

    train, validation, categorical = load_native_tables(directory, n_train, n_validation)
    if list(train.columns) != categorical or not 1 <= len(categorical) <= MAX_LEAF_COLUMNS:
        raise ContractError("FINAL_REFIT_FAILED", "The locked leaf-neighbour plan requires categorical columns")
    combined = pd.concat([train, validation], ignore_index=True)
    if sum(combined[column].nunique(dropna=False) for column in categorical) > MAX_LEAF_ONEHOT_WIDTH:
        return {"status": "skipped", "reason": "combined_onehot_width_limit"}

    train_y = read_npy_array(
        directory / "y_train.npy", expected_shape=(n_train,), allowed_dtype_kinds="i", allowed_item_sizes=(4, 8),
    )
    if not np.array_equal(np.unique(train_y), [0, 1]):
        raise ContractError("FINAL_REFIT_FAILED", "The original training labels must cover classes 0 and 1")
    ids = read_sample_ids(directory / "valid_ids.csv", n_validation)
    labels = read_validation_labels(directory / "validation_labels.csv", [0, 1])
    if set(ids) != set(labels):
        raise ContractError("FINAL_REFIT_FAILED", "The prepared validation sample IDs and labels do not align")
    y = np.concatenate([train_y, np.array([labels[sample_id] for sample_id in ids], dtype=train_y.dtype)])
    model = build_estimator(plan["model"], plan["params"], plan["random_seed"])
    model.set_params(cat_features=categorical)
    print(f"Refitting {plan['model']} on {n_train} training and {n_validation} validation rows.", flush=True)
    model_path = output / "model.joblib"
    try:
        model.fit(combined, y)
        with model_path.open("xb") as stream:
            joblib.dump(model, stream, compress=3)
    except MemoryError:
        raise
    except Exception as exc:
        raise ContractError("FINAL_REFIT_EXECUTION", "The final refit could not fit or save the estimator") from exc

    # A change during data loading, fitting, or serialization invalidates the refit.
    for name in _INPUT_LIMITS:
        _verify_input(directory, name, expected)
    return {
        "schema_version": "1.0", "status": "applied", **identity,
        "n_train": n_train, "n_validation": n_validation, "n_fit": n_fit,
        "model_sha256": sha256_file(model_path), "input_hashes": expected,
    }


def refit_leaf(prepared: dict[str, Any], plan: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Refit the locked winner using only B's prepared data and D's development labels."""
    plan = validate_plan(plan)
    if plan["model"] != LEAF_MODEL_ID:
        return {"status": "skipped", "reason": "unsupported_model"}
    manifest = Path(prepared["data_manifest_path"]).resolve(strict=True)
    evaluation = Path(prepared["evaluation_manifest_path"]).resolve(strict=True)
    if manifest.name != "data_manifest.json" or evaluation != manifest.with_name("evaluation_manifest.json"):
        raise ContractError("FINAL_REFIT_FAILED", "The refit requires B and D manifests from the same prepared package")
    expected = prepared.get("artifact_sha256", {})
    if not isinstance(expected, dict) or not set(_INPUT_LIMITS) <= expected.keys():
        raise ContractError("FINAL_REFIT_FAILED", "The prepared refit artifact proofs are incomplete")
    hashes = {name: expected[name] for name in _INPUT_LIMITS}
    if any(not isinstance(value, str) or len(value) != 64 for value in hashes.values()):
        raise ContractError("FINAL_REFIT_FAILED", "A prepared refit artifact proof is invalid")

    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    request_path = output / "request.json"
    write_json(request_path, {
        "plan": plan, "prepared_dir": str(manifest.parent), "artifact_sha256": hashes,
    })
    env = os.environ.copy()
    env.pop("SCHOOL_API_KEY", None)
    project_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(path for path in (project_root, env.get("PYTHONPATH")) if path)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("MALLOC_ARENA_MAX", "2")
    timeout = min(MAX_TIMEOUT_SECONDS, plan["timeout_seconds"] + 120)
    with (output / "stdout.log").open("x", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                [sys.executable, "-u", "-m", "executor_c.final_refit", str(request_path)],
                cwd=output, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ContractError("FINAL_REFIT_TIMEOUT", "The final refit exceeded its time limit") from exc
    if proc.returncode == -getattr(signal, "SIGKILL", 9):
        raise ContractError("FINAL_REFIT_RESOURCE", "The operating system stopped the final refit worker")
    if proc.returncode and not (output / "refit.json").is_file():
        raise ContractError("FINAL_REFIT_FAILED", "The refit worker failed. See the refit stdout.log.")
    result = read_json(output / "refit.json", error_code="FINAL_REFIT_FAILED", max_bytes=_MIB)
    if proc.returncode:
        error_code = result.get("error_code")
        if result.get("status") == "failed" and error_code in RECOVERABLE_REFIT_ERRORS:
            raise ContractError(error_code, "The refit worker could not finish. See the refit stdout.log.")
        raise ContractError("FINAL_REFIT_FAILED", "The refit worker failed. See the refit stdout.log.")
    if result.get("status") == "skipped" and result.get("reason") in {
        "combined_row_limit", "combined_onehot_width_limit", "native_input_size_limit",
    }:
        return result
    if (
        result.get("schema_version") != "1.0"
        or result.get("status") != "applied"
        or any(result.get(key) != plan[key] for key in ("task_id", "data_version", "experiment_id", "model", "random_seed"))
        or result.get("input_hashes") != hashes
        or result.get("model_sha256") != sha256_file(output / "model.joblib")
    ):
        raise ContractError("FINAL_REFIT_FAILED", "The refit result or model failed verification")
    return result


if __name__ == "__main__":
    request_file = Path(sys.argv[1]).resolve(strict=True)
    if sys.platform == "linux":
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min(value for value in (soft, hard, 3 * 1024 * _MIB) if value != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    result_path = request_file.parent / "refit.json"
    try:
        publish_json(result_path, _fit(read_json(request_file, max_bytes=_MIB), request_file.parent))
    except (MemoryError, ContractError) as exc:
        error_code = "FINAL_REFIT_RESOURCE" if isinstance(exc, MemoryError) else exc.code
        publish_json(result_path, {"status": "failed", "error_code": error_code})
        raise
