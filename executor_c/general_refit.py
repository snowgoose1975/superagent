"""Refit any locked registered recipe on the two development partitions."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from executor_c.contracts import (
    ContractError, load_prepared_data, publish_json, read_json, resolve_data_path,
    sha256_file, validate_manifest, validate_plan, write_json,
)
from executor_c.model_registry import LEAF_MODEL_ID, MAX_LEAF_ROWS, MAX_TIMEOUT_SECONDS


def _proofs(directory, manifest):
    names = {"data_manifest.json", "evaluation_manifest.json", "label_mapping.json",
             "validation_labels.csv", "metadata/profile.json",
             manifest["train"]["features_path"], manifest["train"]["labels_path"],
             manifest["validation"]["features_path"], manifest["validation"]["sample_ids_path"]}
    if manifest["schema_version"] == "1.0":
        names.update({"native_train.json", "native_validation.json", manifest["preprocessor_path"]})
    return {name: sha256_file(resolve_data_path(directory, name)) for name in sorted(names)}


def _fit(request, output):
    import copy
    import joblib
    import numpy as np
    import pandas as pd

    from evaluation_d.evaluate import read_validation_labels
    from executor_c.model_factory import build_estimator, pack_encoder_features
    from executor_c.model_registry import HYBRID_LEXICAL, NATIVE_TABLE_MODELS

    started = time.monotonic()
    plan = validate_plan(request["plan"])
    directory = Path(request["prepared_dir"]).resolve(strict=True)
    manifest = validate_manifest(directory / "data_manifest.json", plan)
    expected = request["input_hashes"]
    if _proofs(directory, manifest) != expected:
        raise ContractError("FINAL_REFIT_FAILED", "Development inputs changed before final refit")
    data = load_prepared_data(directory / "data_manifest.json", plan)
    evaluation = read_json(directory / "evaluation_manifest.json")
    if (evaluation.get("task_id") != plan["task_id"]
            or evaluation.get("data_version") != plan["data_version"]
            or evaluation.get("labels_path") != "validation_labels.csv"
            or evaluation.get("data_manifest_path") != "data_manifest.json"):
        raise ContractError("FINAL_REFIT_FAILED", "Refit evaluation contract differs from the selected task")
    labels = read_validation_labels(directory / "validation_labels.csv", data.class_ids)
    if set(labels) != set(data.sample_ids):
        raise ContractError("FINAL_REFIT_FAILED", "Validation labels and sample IDs differ")
    y_valid = np.asarray([labels[sample] for sample in data.sample_ids], dtype=data.y_train.dtype)
    y = np.concatenate([data.y_train, y_valid])
    representation = manifest.get("representation", "dense_numeric")
    model = build_estimator(plan["model"], plan["params"], plan["random_seed"],
                            representation=representation, pipeline=plan.get("pipeline"),
                            modality=manifest.get("modality"))
    artifacts = {}
    encoder_resource = None
    encoder_stats = []
    if manifest["schema_version"] == "1.0":
        profile = read_json(directory / "metadata/profile.json")
        columns = profile["feature_columns"]
        frames = []
        for split in ("train", "validation"):
            payload = read_json(directory / f"native_{split}.json", max_bytes=512 * 1024**2)
            if payload["columns"] != columns or len(payload["data"]) != manifest[split]["n_samples"]:
                raise ContractError("FINAL_REFIT_FAILED", "Native table differs from the prepared schema")
            frames.append(pd.DataFrame(payload["data"], columns=columns))
        raw = pd.concat(frames, ignore_index=True)
        if plan["model"] in NATIVE_TABLE_MODELS:
            from executor_c.native_table import native_features
            X = native_features(raw, profile["feature_types"],
                                missing_values=profile.get("preprocessing", {}).get("missing_values", {}))
            model.set_params(cat_features=[c for c in columns if profile["feature_types"][c] == "categorical"])
        else:
            original = joblib.load(resolve_data_path(directory, manifest["preprocessor_path"]))
            preprocessor = copy.deepcopy(original)
            X = preprocessor.fit_transform(raw)
            with (output / "preprocessor.joblib").open("xb") as stream:
                joblib.dump(preprocessor, stream, compress=3)
            artifacts["preprocessor.joblib"] = sha256_file(output / "preprocessor.joblib")
    elif representation == "raw_text" and "text_encoder" in plan.get("pipeline", {}):
        from executor_c.text_encoder import create_text_encoder, encoder_manifest, prepare_weights
        config = plan["pipeline"]["text_encoder"]
        weights = prepare_weights(request["pretrained"], name=config["name"])
        encoder = create_text_encoder(config["name"])
        encoder_resource = encoder_manifest(config["name"])
        matrices = []
        for split, text in (("train", data.X_train), ("validation", data.X_valid)):
            vectors, stats = encoder.transform(
                text, manifest["modality"]["text_columns"], config["params"]["field_mode"],
                cache_dir=Path(request["feature_cache"]) if request.get("feature_cache") else None,
                source_hash=data.input_hashes[f"{split}_features"], partition=split,
            )
            matrices.append(pack_encoder_features(text, vectors)
                            if config["params"].get("lexical") in HYBRID_LEXICAL else vectors)
            encoder_stats.append(stats)
        X = np.concatenate(matrices, axis=0)
        write_json(output / "encoder.json", {"resource": encoder_resource, "packages": encoder.versions,
                                              "device": encoder.device, "partitions": encoder_stats, "weights": weights})
        artifacts["encoder.json"] = sha256_file(output / "encoder.json")
    else:
        X = np.concatenate([data.X_train, data.X_valid], axis=0)
        if representation == "raw_text" and plan["pipeline"]["text_vectorizer"]["params"]["field_mode"] != "separate":
            from data_b.modality_readers import combine_text_columns
            X = combine_text_columns(X, manifest["modality"]["text_columns"])
    print(f"Refitting {plan['model']} on {len(data.y_train)} train + {len(y_valid)} validation rows.", flush=True)
    model.fit(X, y)
    with (output / "model.joblib").open("xb") as stream:
        joblib.dump(model, stream, compress=3)
    artifacts["model.joblib"] = sha256_file(output / "model.joblib")
    probe = X[:min(3, len(X))]
    reference = model.predict(probe)
    restored = joblib.load(output / "model.joblib")
    if not np.array_equal(reference, restored.predict(probe)):
        raise ContractError("FINAL_REFIT_FAILED", "The refitted model did not survive serialization")
    if _proofs(directory, manifest) != expected:
        raise ContractError("FINAL_REFIT_FAILED", "Development inputs changed during final refit")
    return {"schema_version": "1.0", "status": "applied", "refit_kind": "registered",
            **{key: plan[key] for key in ("task_id", "data_version", "experiment_id", "model", "random_seed")},
            "selected_plan": plan, "representation": representation,
            "n_train": len(data.y_train), "n_validation": len(y_valid), "n_fit": len(y),
            "model_sha256": artifacts["model.joblib"], "refitted_artifacts": artifacts,
            "input_hashes": expected, "encoder_resource": encoder_resource,
            "encoder_partitions": encoder_stats, "training_device": getattr(model, "device_used_", None),
            "seconds": time.monotonic() - started}


def refit_registered(prepared, plan, output_dir, *, feature_cache=None, pretrained="cache-only"):
    """Run the same final-only fitting worker for table, text and image recipes."""
    plan = validate_plan(plan)
    directory = Path(prepared["data_manifest_path"]).resolve(strict=True).parent
    manifest = validate_manifest(directory / "data_manifest.json", plan)
    is_leaf = plan["model"] == LEAF_MODEL_ID
    if is_leaf:
        if manifest["train"]["n_samples"] + manifest["validation"]["n_samples"] > MAX_LEAF_ROWS:
            return {"status": "skipped", "reason": "combined_row_limit"}
        if any(resolve_data_path(directory, f"native_{split}.json").stat().st_size > 128 * 1024**2
               for split in ("train", "validation")):
            return {"status": "skipped", "reason": "native_input_size_limit"}
    proofs = _proofs(directory, manifest)
    package_proofs = prepared["artifact_sha256"]
    if any(package_proofs.get(name) != digest for name, digest in proofs.items()):
        raise ContractError("FINAL_REFIT_FAILED", "Refit inputs differ from the prepared package")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    request = output / "request.json"
    write_json(request, {"plan": plan, "prepared_dir": str(directory), "input_hashes": proofs,
                         "feature_cache": str(feature_cache) if feature_cache else None, "pretrained": pretrained})
    env = os.environ.copy()
    env.pop("SCHOOL_API_KEY", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH"))))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONUTF8"] = "1"
    timeout = min(MAX_TIMEOUT_SECONDS, plan["timeout_seconds"] + 120) if is_leaf else None
    with (output / "stdout.log").open("xb") as log:
        try:
            process = subprocess.run(
                [sys.executable, "-u", "-m", "executor_c.general_refit", str(request)],
                cwd=output, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ContractError("FINAL_REFIT_TIMEOUT", "The refit worker exceeded its time limit") from exc
    if process.returncode == -getattr(signal, "SIGKILL", 9):
        raise ContractError("FINAL_REFIT_RESOURCE", "The operating system stopped the refit worker")
    if process.returncode:
        result = read_json(output / "refit.json") if (output / "refit.json").exists() else {}
        raise ContractError(result.get("error_code", "FINAL_REFIT_EXECUTION"), "Final refit failed; see its stdout.log")
    result = read_json(output / "refit.json")
    if (result.get("input_hashes") != proofs or result.get("selected_plan") != plan
            or result.get("model_sha256") != sha256_file(output / "model.joblib")):
        raise ContractError("FINAL_REFIT_FAILED", "Refit output differs from the locked recipe")
    return result


if __name__ == "__main__":
    request_file = Path(sys.argv[1]).resolve(strict=True)
    try:
        request = read_json(request_file)
        if sys.platform == "linux" and request["plan"]["model"] == LEAF_MODEL_ID:
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            cap = min(limit for limit in (soft, hard, 3 * 1024**3) if limit != resource.RLIM_INFINITY)
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        publish_json(request_file.parent / "refit.json", _fit(request, request_file.parent))
    except Exception as exc:
        publish_json(request_file.parent / "refit.json", {
            "status": "failed", "error_code": (
                "FINAL_REFIT_RESOURCE" if isinstance(exc, MemoryError)
                else getattr(exc, "code", "FINAL_REFIT_EXECUTION")
            ),
        })
        raise
