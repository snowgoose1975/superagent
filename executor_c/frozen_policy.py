"""Validate the fit policy and provenance of a frozen classification bundle."""

import re
from pathlib import Path
from typing import Any

from executor_c.contracts import read_json, resolve_data_path, sha256_file, validate_plan
from executor_c.model_registry import LEAF_MODEL_ID, MAX_LEAF_ROWS

REFIT_METADATA_NAME = "refit.json"
REFIT_POLICY = {"fit_partition": "train+validation", "refit_on_validation": True}
_REFIT_INPUTS = {
    "data_manifest.json",
    "evaluation_manifest.json",
    "label_mapping.json",
    "metadata/profile.json",
    "native_train.json",
    "native_validation.json",
    "valid_ids.csv",
    "validation_labels.csv",
    "y_train.npy",
}
_REFIT_IDENTIFIERS = ("task_id", "data_version", "experiment_id")
_MIB = 1024 * 1024


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _verified_artifact(directory: Path, hashes: dict, name: str, limit: int) -> Path:
    expected = hashes.get(name)
    if not _is_digest(expected):
        raise ValueError(f"The final refit bundle requires a checksum for {name}")
    path = resolve_data_path(directory, name)
    if sha256_file(path, max_bytes=limit) != expected:
        raise ValueError(f"A frozen refit artifact checksum does not match: {name}")
    return path


def validate_frozen_training_policy(bundle: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Accept conventional train-only bundles and attest supported final refits."""
    policy = bundle.get("training_policy")
    hashes = bundle.get("hashes")
    if (
        isinstance(policy, dict)
        and policy.get("refit_on_validation") is False
        and policy.get("fit_partition", "train") == "train"
    ):
        if isinstance(hashes, dict) and REFIT_METADATA_NAME in hashes:
            raise ValueError("Final refit provenance requires a train+validation training policy")
        return policy
    if policy == REFIT_POLICY and isinstance(hashes, dict) and REFIT_METADATA_NAME in hashes:
        metadata = read_json(_verified_artifact(directory, hashes, REFIT_METADATA_NAME, _MIB))
        if metadata.get("refit_kind") == "registered":
            return _validate_registered_refit(bundle, directory, metadata)
    if (
        not isinstance(policy, dict)
        or policy.get("refit_on_validation") is not True
        or policy != REFIT_POLICY
        or bundle.get("schema_version") != "1.0"
        or bundle.get("input_representation") != "native_table"
        or "ensemble" in bundle
    ):
        raise ValueError("Unsupported frozen bundle training policy")
    artifacts = bundle.get("artifacts")
    classes = bundle.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) != 2
        or any(not isinstance(item, dict) or type(item.get("id")) is not int for item in classes)
        or [item["id"] for item in classes] != [0, 1]
    ):
        raise ValueError("Final refit requires two frozen classes with IDs 0 and 1")
    if (
        not isinstance(artifacts, dict)
        or artifacts.get("model_path") != "model.joblib"
        or artifacts.get("label_mapping_path") != "label_mapping.json"
        or not isinstance(hashes, dict)
        or "encoder.json" in hashes
    ):
        raise ValueError("Invalid final refit artifact paths")
    refit_path = _verified_artifact(directory, hashes, REFIT_METADATA_NAME, _MIB)
    plan_path = _verified_artifact(directory, hashes, "plan.json", _MIB)
    metadata = read_json(refit_path, "FINAL_BUNDLE_INVALID", max_bytes=_MIB)
    plan = validate_plan(read_json(plan_path, "FINAL_BUNDLE_INVALID", max_bytes=_MIB))
    if (
        metadata.get("schema_version") != "1.0"
        or metadata.get("status") != "applied"
        or plan["schema_version"] != "1.0"
        or any(metadata.get(key) != plan[key] or bundle.get(key) != plan[key] for key in _REFIT_IDENTIFIERS)
        or not (metadata.get("model") == plan["model"] == LEAF_MODEL_ID)
        or type(metadata.get("random_seed")) is not int
        or metadata["random_seed"] != plan["random_seed"]
        or metadata.get("model_sha256") != hashes.get("model.joblib")
    ):
        raise ValueError("The final refit metadata does not match its selected plan or model")
    n_train, n_validation, n_fit = (metadata.get(k) for k in ("n_train", "n_validation", "n_fit"))
    if (
        any(type(n) is not int or n < 1 for n in (n_train, n_validation, n_fit))
        or n_fit != n_train + n_validation
        or n_fit > MAX_LEAF_ROWS
    ):
        raise ValueError("Invalid final refit row counts")
    input_hashes = metadata.get("input_hashes")
    if (
        not isinstance(input_hashes, dict)
        or not _REFIT_INPUTS <= input_hashes.keys()
        or not all(_is_digest(value) for value in input_hashes.values())
        or input_hashes["label_mapping.json"] != hashes.get("label_mapping.json")
    ):
        raise ValueError("Invalid final refit input checksums")
    _verified_artifact(directory, hashes, "label_mapping.json", _MIB)
    _verified_artifact(directory, hashes, "model.joblib", 1024 * _MIB)
    return policy


def _validate_registered_refit(bundle, directory, metadata):
    """Attest one common refit contract across data representations and ensembles."""
    hashes = bundle["hashes"]
    plan = validate_plan(read_json(_verified_artifact(directory, hashes, "plan.json", _MIB)))
    if (bundle.get("schema_version") != plan["schema_version"]
            or metadata.get("schema_version") != "1.0" or metadata.get("status") != "applied"
            or metadata.get("selected_plan") != plan
            or any(bundle.get(key) != plan[key] or metadata.get(key) != plan[key] for key in _REFIT_IDENTIFIERS)
            or metadata.get("model") != plan["model"] or metadata.get("random_seed") != plan["random_seed"]
            or metadata.get("model_sha256") != hashes.get("model.joblib")
            or metadata.get("representation") != bundle.get("representation", "dense_numeric")):
        raise ValueError("The registered final refit differs from its locked recipe")
    counts = [metadata.get(key) for key in ("n_train", "n_validation", "n_fit")]
    if any(type(n) is not int or n < 1 for n in counts) or counts[0] + counts[1] != counts[2]:
        raise ValueError("Invalid registered refit row counts")
    proofs = metadata.get("input_hashes")
    if (not isinstance(proofs, dict)
            or not {"data_manifest.json", "evaluation_manifest.json", "label_mapping.json", "validation_labels.csv"} <= proofs.keys()
            or not all(_is_digest(value) for value in proofs.values())
            or proofs["label_mapping.json"] != hashes.get("label_mapping.json")):
        raise ValueError("Invalid registered refit input checksums")
    artifacts = metadata.get("refitted_artifacts")
    if not isinstance(artifacts, dict) or artifacts.get("model.joblib") != hashes.get("model.joblib"):
        raise ValueError("Missing refitted model proof")
    for name, digest in artifacts.items():
        if name not in {"model.joblib", "preprocessor.joblib", "encoder.json"} or hashes.get(name) != digest:
            raise ValueError("Refitted artifacts differ from frozen artifacts")
        _verified_artifact(directory, hashes, name, 1024 * _MIB)
    if plan["schema_version"] == "1.0" and bundle.get("input_representation") != "native_table":
        if "preprocessor.joblib" not in artifacts:
            raise ValueError("A dense table refit requires its refitted B preprocessor")
    config = plan.get("pipeline", {}).get("text_encoder")
    if config:
        from executor_c.text_encoder import encoder_manifest
        descriptor = read_json(_verified_artifact(directory, hashes, "encoder.json", _MIB))
        if not (metadata.get("encoder_resource") == descriptor.get("resource") == encoder_manifest(config["name"])):
            raise ValueError("The frozen encoder differs from the refit encoder")
    elif metadata.get("encoder_resource") is not None:
        raise ValueError("Unexpected refit encoder")
    for relative in bundle.get("ensemble", []):
        if not isinstance(relative, str) or "/" not in relative:
            raise ValueError("Invalid refitted ensemble member")
        member_path = _verified_artifact(directory, hashes, relative, _MIB)
        member = read_json(member_path)
        if member.get("ensemble") or member.get("classes") != bundle.get("classes"):
            raise ValueError("Invalid refitted ensemble member classes")
        if validate_frozen_training_policy(member, member_path.parent) != REFIT_POLICY:
            raise ValueError("An ensemble cannot mix train-only and refitted members")
        member_metadata = read_json(member_path.parent / REFIT_METADATA_NAME)
        if [member_metadata.get(key) for key in ("n_train", "n_validation", "n_fit")] != counts:
            raise ValueError("Ensemble members used different development partitions")
        if member_metadata.get("input_hashes") != proofs:
            raise ValueError("Ensemble members used different development inputs")
    _verified_artifact(directory, hashes, "label_mapping.json", _MIB)
    return REFIT_POLICY
