"""Single source of truth for the deliberately limited classifier catalogue.

Safe to import in the planner: no I/O, secrets, or estimator imports.
"""
from __future__ import annotations

import copy
import math
from importlib.util import find_spec
from dataclasses import dataclass
from typing import Any

CAPABILITY_SCHEMA_VERSION = "2.0"
REGISTRY_VERSION = "2.0"
GGUF_ENCODER_ID = "qwen3_embedding_4b_q5_k_m"
TEXT_ENCODER_ID = "qwen3_embedding_0_6b"
TEXT_ENCODER_IDS = (TEXT_ENCODER_ID, GGUF_ENCODER_ID)
PAIRWISE_MODEL_ID = "paired_logistic_regression"
LEAF_MODEL_ID = "xgboost_leaf_neighbours"
EDIT_LEXICAL = "char_tfidf_edits"
HYBRID_LEXICAL = ("char_tfidf", EDIT_LEXICAL)
NATIVE_TABLE_MODELS = ("catboost", LEAF_MODEL_ID)
MAX_LEAF_ROWS = 12_000
MAX_LEAF_COLUMNS = 32
MAX_LEAF_ONEHOT_WIDTH = 512
MAX_EDIT_ROWS = 20_000
CNN_MODEL_ID = "cpu_image_cnn"
CNN_IMAGE_TRANSFORM = "cnn_pixels"
MAX_RBF_TRAIN_ROWS = 12_000
MAX_RBF_TRAIN_ELEMENTS = 2_000_000
MAX_TIMEOUT_SECONDS = 600
# The optional CPU image CNN is deliberately bounded: the optional Torch
# dependency is discovered, never imported, by the planner-facing registry.
CNN_MIN_IMAGE_DIMENSION = 8
CNN_MAX_IMAGE_DIMENSION = 64
CNN_MAX_TRAIN_ROWS = 60_000
CNN_MAX_TRAIN_ELEMENTS = 150_000_000
CNN_MAX_CLASSES = 256
CNN_MAX_INFERENCE_ROWS = 100_000
CNN_MAX_PROBABILITY_ELEMENTS = 16_000_000


@dataclass(frozen=True)
class Parameter:
    kind: str
    default: Any
    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[Any, ...] = ()
    nullable: bool = False
    exclusive_minimum: bool = False

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.kind, "default": self.default}
        if self.minimum is not None:
            result["minimum"] = self.minimum
        if self.maximum is not None:
            result["maximum"] = self.maximum
        if self.choices:
            result["choices"] = list(self.choices)
        if self.nullable:
            result["nullable"] = True
        if self.exclusive_minimum:
            result["exclusive_minimum"] = True
        return result


@dataclass(frozen=True)
class Model:
    model_id: str
    builder_id: str
    parameters: dict[str, Parameter]
    fixed_settings: dict[str, Any]
    representations: tuple[str, ...] = ("dense_numeric",)
    profiles: tuple[str, ...] = ("expanded",)
    legacy_candidates: tuple[dict[str, Any], ...] = ()
    candidates: tuple[dict[str, Any], ...] = ()


def _forest_parameters() -> dict[str, Parameter]:
    return {
        "n_estimators": Parameter("integer", 100, 1, 500),
        "max_depth": Parameter("integer", None, 1, 50, nullable=True),
        "min_samples_leaf": Parameter("integer", 1, 1, 100),
        "min_samples_split": Parameter("integer", 2, 2, 100),
        "max_features": Parameter(
            "ratio_or_feature_token", "sqrt", 0.0, 1.0,
            ("sqrt", "log2", None), exclusive_minimum=True,
        ),
        "criterion": Parameter("enum", "gini", choices=("gini", "entropy")),
        "class_weight": Parameter("optional_enum", None, choices=(None, "balanced")),
    }


MODELS: dict[str, Model] = {
    "random_forest": Model(
        "random_forest", "random_forest", _forest_parameters(),
        {"bootstrap": True, "n_jobs": 1},
        representations=("dense_numeric", "image_tensor"),
        profiles=("legacy", "expanded"),
        legacy_candidates=(
            {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1},
            {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 1},
            {"n_estimators": 100, "max_depth": 30, "min_samples_leaf": 1},
            {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5},
            {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5},
            {"n_estimators": 100, "max_depth": 30, "min_samples_leaf": 5},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 5},
            {"n_estimators": 300, "max_depth": 30, "min_samples_leaf": 1},
        ),
        candidates=(
            {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1},
            {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 400, "max_depth": 16, "min_samples_leaf": 2},
        ),
    ),
    "logistic_regression": Model(
        "logistic_regression", "logistic_regression",
        {
            "C": Parameter("number", 1.0, 0.0, 100.0, exclusive_minimum=True),
            "max_iter": Parameter("integer", 1000, 1, 2000),
            "class_weight": Parameter("optional_enum", None, choices=(None, "balanced")),
        },
        {"solver": "lbfgs", "scaler": "StandardScaler", "n_jobs": 1},
        representations=("dense_numeric", "raw_text", "image_tensor"),
        profiles=("legacy", "expanded"),
        legacy_candidates=(
            {"C": 1.0, "max_iter": 1000}, {"C": 0.1, "max_iter": 1000},
            {"C": 10.0, "max_iter": 1000}, {"C": 0.3, "max_iter": 1500},
            {"C": 3.0, "max_iter": 1500},
        ),
        candidates=(
            {"C": 1.0, "max_iter": 1000}, {"C": 0.1, "max_iter": 1000},
            {"C": 10.0, "max_iter": 1000}, {"C": 0.3, "max_iter": 1500},
            {"C": 3.0, "max_iter": 1500},
        ),
    ),
    PAIRWISE_MODEL_ID: Model(
        PAIRWISE_MODEL_ID, PAIRWISE_MODEL_ID,
        {
            "C": Parameter("number", 1.0, 0.001, 100.0),
            "max_iter": Parameter("integer", 1000, 100, 2000),
        },
        {"solver": "lbfgs", "fit_intercept": False},
        representations=("raw_text",),
        candidates=({}, {"C": 0.3}, {"C": 3.0}),
    ),
    "rbf_svc": Model(
        "rbf_svc", "rbf_svc",
        {
            "C": Parameter("number", 10.0, 0.001, 100.0),
            "gamma": Parameter("number", 0.01, 0.000001, 10.0),
            "class_weight": Parameter("optional_enum", None, choices=(None, "balanced")),
        },
        {"calibration": "sigmoid", "cv": 3, "cache_size_mb": 96},
        representations=("dense_numeric", "image_tensor"),
        candidates=({}, {"C": 1.0}, {"gamma": 0.001}, {"gamma": 0.1}),
    ),
    "multinomial_nb": Model(
        "multinomial_nb",
        "multinomial_nb",
        {"alpha": Parameter("number", 1.0, 0.0, 100.0, exclusive_minimum=True)},
        {"fit_prior": True},
        representations=("raw_text",),
        candidates=(
            {"alpha": 0.1},
            {"alpha": 1.0},
            {"alpha": 10.0},
        ),
    ),
    "complement_nb": Model(
        "complement_nb",
        "complement_nb",
        {"alpha": Parameter("number", 1.0, 0.0, 100.0, exclusive_minimum=True)},
        {"fit_prior": True},
        representations=("raw_text",),
        candidates=(
            {"alpha": 0.1},
            {"alpha": 1.0},
            {"alpha": 10.0},
        ),
    ),
    "extra_trees": Model(
        "extra_trees", "extra_trees", _forest_parameters(),
        {"bootstrap": False, "n_jobs": 1},
        representations=("dense_numeric", "image_tensor"),
        candidates=(
            {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 1},
            {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 2},
            {"n_estimators": 400, "max_depth": 16, "min_samples_leaf": 2},
        ),
    ),
    "sgd_logistic": Model(
        "sgd_logistic", "sgd_logistic",
        {
            "alpha": Parameter("number", 0.0001, 0.000001, 0.1),
            "class_weight": Parameter("optional_enum", None, choices=(None, "balanced")),
        },
        {"loss": "log_loss", "max_iter": 2000},
        representations=("raw_text",),
        candidates=({}, {"alpha": 0.00001}, {"alpha": 0.001}, {"class_weight": "balanced"}),
    ),
    "linear_svc": Model(
        "linear_svc", "linear_svc",
        {
            "C": Parameter("number", 1.0, 0.001, 100.0),
            "class_weight": Parameter("optional_enum", None, choices=(None, "balanced")),
        },
        {"calibration": "sigmoid", "cv": 3},
        representations=("raw_text", "dense_numeric"),
        candidates=({"C": 1.0}, {"C": 0.1}, {"C": 5.0}, {"C": 1.0, "class_weight": "balanced"}),
    ),
    "xgboost": Model(
        "xgboost", "xgboost",
        {
            "n_estimators": Parameter("integer", 400, 25, 2000),
            "max_depth": Parameter("integer", 5, 1, 12),
            "learning_rate": Parameter("number", 0.05, 0.01, 0.5),
            "subsample": Parameter("number", 0.85, 0.3, 1.0),
            "colsample_bytree": Parameter("number", 0.85, 0.3, 1.0),
            "reg_lambda": Parameter("number", 1.0, 0.0, 100.0),
        },
        {"tree_method": "hist", "device": "cpu", "n_jobs": 1},
        candidates=({}, {"max_depth": 3}, {"max_depth": 7},
                    {"n_estimators": 800, "learning_rate": 0.03}),
    ),
    "catboost": Model(
        "catboost", "catboost",
        {
            "iterations": Parameter("integer", 500, 25, 2500),
            "depth": Parameter("integer", 6, 2, 10),
            "learning_rate": Parameter("number", 0.05, 0.01, 0.5),
            "l2_leaf_reg": Parameter("number", 3.0, 0.0, 100.0),
        },
        {"task_type": "CPU", "thread_count": 1, "allow_writing_files": False},
        candidates=({}, {"depth": 4}, {"depth": 8},
                    {"iterations": 1000, "learning_rate": 0.03}),
    ),
    LEAF_MODEL_ID: Model(
        LEAF_MODEL_ID, LEAF_MODEL_ID, {},
        {"n_estimators": 400, "max_depth": 7, "leaf_neighbours": 32,
         "neighbour_weight": 0.3, "n_jobs": 1},
        candidates=({},),
    ),
    "hist_gradient_boosting": Model(
        "hist_gradient_boosting", "hist_gradient_boosting",
        {
            "learning_rate": Parameter("number", 0.1, 0.001, 1.0),
            "max_iter": Parameter("integer", 100, 1, 500),
            "max_leaf_nodes": Parameter("integer", 31, 2, 127),
            "max_depth": Parameter("integer", None, 1, 50, nullable=True),
            "min_samples_leaf": Parameter("integer", 20, 1, 100),
            "l2_regularization": Parameter("number", 0.0, 0.0, 100.0),
        },
        {"categorical_features": None, "early_stopping": False},
        representations=("dense_numeric", "image_tensor"),
        candidates=(
            {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31},
            {"learning_rate": 0.03, "max_iter": 200, "max_leaf_nodes": 31},
            {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 15},
            {"learning_rate": 0.2, "max_iter": 400, "max_leaf_nodes": 31},
        ),
    ),
    CNN_MODEL_ID: Model(
        CNN_MODEL_ID, CNN_MODEL_ID,
        {
            "epochs": Parameter("integer", 12, 3, 16),
            "learning_rate": Parameter("number", 0.0025, 0.0001, 0.02),
            "shift_pixels": Parameter("integer", 0, 0, 2, choices=(0, 2)),
        },
        {"batch_size": 64, "threads": 2, "state_version": "1.0"},
        representations=("image_tensor",),
        profiles=("expanded",),
        candidates=({}, {"epochs": 8}),
    ),
}


def cpu_torch_available() -> bool:
    """Discover the optional CPU Torch runtime without importing it."""
    from executor_c.image_runtime import available
    return available()


def cnn_image_shape_supported(image_shape: Any) -> bool:
    """Accept only small HW/HWC images with one or three channels."""
    if not isinstance(image_shape, (list, tuple)) or len(image_shape) not in (2, 3):
        return False
    if any(type(size) is not int for size in image_shape):
        return False
    height, width = image_shape[0], image_shape[1]
    channels = 1 if len(image_shape) == 2 else image_shape[2]
    return (
        CNN_MIN_IMAGE_DIMENSION <= height <= CNN_MAX_IMAGE_DIMENSION
        and CNN_MIN_IMAGE_DIMENSION <= width <= CNN_MAX_IMAGE_DIMENSION
        and channels in (1, 3)
    )


def cnn_training_supported(n_train: Any, image_shape: Any) -> bool:
    """Bound the optional CNN by training rows and raw pixel elements."""
    if not cnn_image_shape_supported(image_shape):
        return False
    if type(n_train) is not int or not 1 <= n_train <= CNN_MAX_TRAIN_ROWS:
        return False
    return n_train * math.prod(image_shape) <= CNN_MAX_TRAIN_ELEMENTS


def cnn_class_count_supported(n_classes: Any) -> bool:
    return type(n_classes) is int and 2 <= n_classes <= CNN_MAX_CLASSES


def cnn_inference_supported(n_rows: Any, image_shape: Any, n_classes: Any) -> bool:
    return (
        cnn_image_shape_supported(image_shape)
        and cnn_class_count_supported(n_classes)
        and type(n_rows) is int
        and 1 <= n_rows <= CNN_MAX_INFERENCE_ROWS
        and n_rows * math.prod(image_shape) <= CNN_MAX_TRAIN_ELEMENTS
        and n_rows * n_classes <= CNN_MAX_PROBABILITY_ELEMENTS
    )


def cnn_manifest_supported(manifest: dict[str, Any]) -> bool:
    """Check both prepared partitions before the worker loads their pixels."""
    shape = manifest.get("modality", {}).get("image_shape")
    return (
        manifest.get("representation") == "image_tensor"
        and cnn_training_supported(manifest["train"]["n_samples"], shape)
        and cnn_inference_supported(
            manifest["validation"]["n_samples"], shape, len(manifest["classes"]),
        )
    )


def normalize_params(model_id: str, params: Any) -> dict[str, Any]:
    """Validate an untrusted proposal and return defaults in stable types."""
    model = MODELS.get(model_id)
    if model is None:
        raise ValueError("model is not in the supported classifier registry")
    if not isinstance(params, dict):
        raise ValueError("params must be an object")
    if set(params) - set(model.parameters):
        raise ValueError("params contains unsupported fields")
    normalized: dict[str, Any] = {}
    for name, spec in model.parameters.items():
        value = params.get(name, spec.default)
        if value is None:
            if spec.nullable or spec.kind == "optional_enum" or None in spec.choices:
                normalized[name] = None
                continue
            raise ValueError(f"parameter {name} cannot be null")
        if spec.kind == "integer":
            valid = type(value) is int
        elif spec.kind == "number":
            valid = type(value) in (int, float) and math.isfinite(value)
            if valid:
                value = float(value)
        elif spec.kind in ("enum", "optional_enum"):
            valid = type(value) is str
        elif spec.kind == "ratio_or_feature_token":
            valid = (
                type(value) is str
                or type(value) in (int, float) and math.isfinite(value)
            )
            if valid and type(value) in (int, float):
                value = float(value)
        else:
            raise RuntimeError(f"unknown internal parameter type: {spec.kind}")
        if not valid:
            raise ValueError(f"parameter {name} has an invalid type")
        if spec.choices and value not in spec.choices:
            raise ValueError(f"parameter {name} is outside the allowed choices")
        if spec.kind in ("integer", "number"):
            lower_ok = value > spec.minimum if spec.exclusive_minimum else value >= spec.minimum
            if not lower_ok or value > spec.maximum:
                raise ValueError(f"parameter {name} is outside the allowed range")
        elif spec.kind == "ratio_or_feature_token" and type(value) is float:
            if not 0.0 < value <= 1.0:
                raise ValueError(f"parameter {name} must be a fraction in (0, 1]")
        normalized[name] = value
    return normalized


def model_capability(model_id: str) -> dict[str, Any]:
    model = MODELS[model_id]
    return {
        "builder_id": model.builder_id,
        "parameters": {name: spec.as_dict() for name, spec in model.parameters.items()},
        "representations": list(model.representations),
        "supports_binary": True,
        "supports_multiclass": model_id not in {PAIRWISE_MODEL_ID, LEAF_MODEL_ID},
        "predict_proba": True,
        "fixed_settings": copy.deepcopy(model.fixed_settings),
        "profiles": list(model.profiles),
        "legacy_candidates": [copy.deepcopy(item) for item in model.legacy_candidates],
        "candidates": [copy.deepcopy(item) for item in model.candidates],
    }


def capabilities() -> dict[str, Any]:
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "registry_version": REGISTRY_VERSION,
        "problem_type": "classification",
        "models": {model_id: model_capability(model_id) for model_id in MODELS},
        "pipeline_components": {
            "feature_selector": {
                "none": {},
                "variance_threshold": {
                    "parameters": {
                        "threshold": {
                            "type": "number",
                            "default": 0.0,
                            "minimum": 0.0,
                            "maximum": 1.0,
                        }
                    }
                },
            },
            "text_vectorizer": {
                "hashing": {
                    "parameters": {
                        "field_mode": {"type": "enum", "choices": ["shared", "separate"]},
                        "analyzer": {"type": "enum", "choices": ["word", "char"]},
                        "n_features": {"type": "enum", "choices": [16384, 65536, 262144]},
                    },
                },
                "tfidf": {
                    "candidate_strategies": [
                        {"field_mode": "shared", "analyzer": "word", "ngram_min": 1, "ngram_max": 1},
                        {"field_mode": "separate", "analyzer": "word", "ngram_min": 1, "ngram_max": 1},
                        {"field_mode": "shared", "analyzer": "char", "ngram_min": 2, "ngram_max": 5},
                        {"field_mode": "separate", "analyzer": "char", "ngram_min": 2, "ngram_max": 5},
                    ],
                    "parameters": {
                        "field_mode": {"type": "enum", "choices": ["shared", "separate"]},
                        "analyzer": {"type": "enum", "choices": ["word", "char", "word_char"]},
                        "ngram_min": {"type": "integer", "minimum": 1, "maximum": 5},
                        "ngram_max": {"type": "integer", "minimum": 1, "maximum": 5},
                        "max_features": {"type": "integer", "minimum": 100, "maximum": 100000},
                        "min_df": {"type": "integer", "minimum": 1, "maximum": 20},
                    }
                }
            },
            "text_encoder": {
                TEXT_ENCODER_ID: {
                    "model": "logistic_regression",
                    "supported_models": ["logistic_regression", PAIRWISE_MODEL_ID],
                    "parameters": {
                        "field_mode": {"type": "enum", "choices": ["shared", "separate"]},
                        "lexical": {"type": "enum", "choices": ["none", *HYBRID_LEXICAL]},
                    },
                    "weights_mb": 1190,
                    "device": "cpu or cuda",
                },
                GGUF_ENCODER_ID: {
                    "model": "logistic_regression",
                    "supported_models": ["logistic_regression", PAIRWISE_MODEL_ID],
                    "parameters": {
                        "field_mode": {"type": "enum", "choices": ["shared", "separate"]},
                        "lexical": {"type": "enum", "choices": ["none", *HYBRID_LEXICAL]},
                    },
                    "weights_mb": 2889,
                    "device": "cpu or cuda (automatic CPU fallback)",
                    "quantization": "Q5_K_M",
                },
            },
            "image_transform": {
                "flatten_scale": {}, "gradient_cells": {}, "spatial_pyramid": {},
                CNN_IMAGE_TRANSFORM: {},
            },
        },
        "max_timeout_seconds": MAX_TIMEOUT_SECONDS,
        "representations": ["dense_numeric", "raw_text", "image_tensor"],
    }


def default_pipeline(representation: str) -> dict[str, Any]:
    if not isinstance(representation, str):
        raise ValueError("representation is not supported by the pipeline registry")
    pipeline: dict[str, Any] = {
        "feature_selector": {"name": "none", "params": {}},
    }
    if representation == "raw_text":
        pipeline["text_vectorizer"] = {
            "name": "tfidf",
            "params": {
                "field_mode": "shared",
                "analyzer": "word",
                "ngram_min": 1,
                "ngram_max": 1,
                "max_features": 20_000,
                "min_df": 1,
            },
        }
    elif representation == "image_tensor":
        pipeline["image_transform"] = {"name": "flatten_scale", "params": {}}
    elif representation != "dense_numeric":
        raise ValueError("representation is not supported by the pipeline registry")
    return pipeline


def cnn_pixels_pipeline() -> dict[str, Any]:
    """The only registered pipeline for the optional raw-pixel image CNN."""
    return normalize_pipeline("image_tensor", {
        "feature_selector": {"name": "none", "params": {}},
        "image_transform": {"name": CNN_IMAGE_TRANSFORM, "params": {}},
    })


def text_pipeline_candidates(n_features: int) -> list[dict[str, Any]]:
    """Return a small, representation-diverse starting portfolio for raw text."""
    if type(n_features) is not int or n_features < 1:
        raise ValueError("n_features must be a positive integer")
    modes = ("shared", "separate") if n_features > 1 else ("shared",)
    candidates = []
    for analyzer, ngram_min, ngram_max in (("word", 1, 1), ("char", 2, 5)):
        for field_mode in modes:
            pipeline = default_pipeline("raw_text")
            params = pipeline["text_vectorizer"]["params"]
            params.update(
                field_mode=field_mode,
                analyzer=analyzer,
                ngram_min=ngram_min,
                ngram_max=ngram_max,
            )
            candidates.append(pipeline)
    return candidates


def normalize_pipeline(representation: str, pipeline: Any) -> dict[str, Any]:
    """Validate the finite Plan 2.0 component vocabulary and fill defaults."""
    if not isinstance(representation, str) or not isinstance(pipeline, dict):
        raise ValueError("pipeline must be an object")
    allowed = {"feature_selector"}
    if representation == "raw_text":
        allowed.update({"text_vectorizer", "text_encoder"})
    elif representation == "image_tensor":
        allowed.add("image_transform")
    elif representation != "dense_numeric":
        raise ValueError("pipeline representation is not supported")
    if set(pipeline) - allowed:
        raise ValueError("pipeline contains an unsupported component")
    normalized = default_pipeline(representation)
    feature = pipeline.get("feature_selector", normalized["feature_selector"])
    if not isinstance(feature, dict) or set(feature) != {"name", "params"}:
        raise ValueError("feature_selector must have name and params")
    if feature["name"] == "none":
        if feature["params"] != {}:
            raise ValueError("none feature_selector takes no parameters")
        normalized["feature_selector"] = {"name": "none", "params": {}}
    elif feature["name"] == "variance_threshold":
        params = feature["params"]
        if not isinstance(params, dict) or set(params) - {"threshold"}:
            raise ValueError("variance_threshold parameters are invalid")
        threshold = params.get("threshold", 0.0)
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("variance threshold must be finite and in [0, 1]")
        normalized["feature_selector"] = {
            "name": "variance_threshold",
            "params": {"threshold": float(threshold)},
        }
    else:
        raise ValueError("feature_selector name is not supported")

    if representation == "raw_text" and "text_encoder" in pipeline:
        encoder = pipeline["text_encoder"]
        if (
            "text_vectorizer" in pipeline
            or not isinstance(encoder, dict)
            or set(encoder) != {"name", "params"}
            or encoder["name"] not in TEXT_ENCODER_IDS
            or not isinstance(encoder["params"], dict)
            or set(encoder["params"]) - {"field_mode", "lexical"}
        ):
            raise ValueError("invalid text encoder pipeline")
        mode = encoder["params"].get("field_mode", "separate")
        if mode not in ("shared", "separate"):
            raise ValueError("text encoder field_mode must be shared or separate")
        normalized.pop("text_vectorizer")
        lexical = encoder["params"].get("lexical", "none")
        if lexical not in ("none", *HYBRID_LEXICAL):
            raise ValueError("unsupported text encoder lexical mode")
        params = {"field_mode": mode}
        if lexical != "none":
            params["lexical"] = lexical
        normalized["text_encoder"] = {"name": encoder["name"], "params": params}
    elif representation == "raw_text":
        text = pipeline.get("text_vectorizer", normalized["text_vectorizer"])
        if (
            not isinstance(text, dict)
            or set(text) != {"name", "params"}
            or text["name"] not in ("tfidf", "hashing")
        ):
            raise ValueError("raw_text requires a registered text vectorizer")
        params = text["params"]
        if text["name"] == "hashing":
            if not isinstance(params, dict) or set(params) - {"field_mode", "analyzer", "n_features"}:
                raise ValueError("unsupported hashing parameters")
            values = {"field_mode": "shared", "analyzer": "word", "n_features": 65536, **params}
            if (
                values["field_mode"] not in ("shared", "separate")
                or values["analyzer"] not in ("word", "char")
                or type(values["n_features"]) is not int
                or values["n_features"] not in (16384, 65536, 262144)
            ):
                raise ValueError("unsupported hashing field mode, analyzer or dimensionality")
            normalized["text_vectorizer"] = {"name": "hashing", "params": values}
            return normalized
        keys = {
            "field_mode", "analyzer", "ngram_min", "ngram_max", "max_features", "min_df"
        }
        if not isinstance(params, dict) or set(params) - keys:
            raise ValueError("tfidf parameters contain unsupported fields")
        defaults = normalized["text_vectorizer"]["params"]
        values = {name: params.get(name, default) for name, default in defaults.items()}
        if not isinstance(values["field_mode"], str) or values["field_mode"] not in {
            "shared", "separate"
        }:
            raise ValueError("tfidf field_mode must be shared or separate")
        if not isinstance(values["analyzer"], str) or values["analyzer"] not in {"word", "char", "word_char"}:
            raise ValueError("tfidf analyzer must be word, char or word_char")
        for field, low, high in (
            ("ngram_min", 1, 5),
            ("ngram_max", 1, 5),
            ("max_features", 100, 100_000),
            ("min_df", 1, 20),
        ):
            if type(values[field]) is not int or not low <= values[field] <= high:
                raise ValueError(f"tfidf {field} is outside the supported integer range")
        if values["ngram_min"] > values["ngram_max"]:
            raise ValueError("tfidf ngram_min cannot exceed ngram_max")
        if values["analyzer"] == "word_char":
            values.update(ngram_min=1, ngram_max=5)
        normalized["text_vectorizer"] = {"name": "tfidf", "params": values}
    elif representation == "image_tensor":
        image = pipeline.get("image_transform", normalized["image_transform"])
        if (
            not isinstance(image, dict)
            or set(image) != {"name", "params"}
            or image["name"] not in (
                "flatten_scale", "gradient_cells", "spatial_pyramid", CNN_IMAGE_TRANSFORM,
            )
            or image["params"] != {}
        ):
            raise ValueError("unsupported image transform")
        if (
            image["name"] == CNN_IMAGE_TRANSFORM
            and normalized["feature_selector"]["name"] != "none"
        ):
            raise ValueError("cnn_pixels accepts the raw tensor and no feature selector")
        normalized["image_transform"] = copy.deepcopy(image)
    return normalized


def available_text_encoders(catalogue: dict[str, Any]) -> dict[str, Any]:
    models = catalogue.get("pipeline_components", {}).get("text_encoder", {})
    return {
        name: metadata for name, metadata in models.items()
        if isinstance(metadata, dict) and metadata.get("availability") in {"cached", "downloadable"}
    }


def encoder_offers_edits(metadata: dict[str, Any]) -> bool:
    return EDIT_LEXICAL in metadata.get("parameters", {}).get("lexical", {}).get("choices", ())


def encoder_pipeline(n_features: int, name: str = TEXT_ENCODER_ID) -> dict[str, Any]:
    return normalize_pipeline("raw_text", {
        "text_encoder": {
            "name": name,
            "params": {"field_mode": "separate" if n_features > 1 else "shared"},
        }
    })


def paired_text_pipeline() -> dict[str, Any]:
    """Use the same vocabulary in both columns of a binary preference pair."""
    pipeline = default_pipeline("raw_text")
    pipeline["text_vectorizer"]["params"].update(
        field_mode="separate", analyzer="word_char", min_df=2, max_features=40_000,
    )
    return normalize_pipeline("raw_text", pipeline)


def validate_model_pipeline(model_id: str, pipeline: dict[str, Any]) -> None:
    image_transform = pipeline.get("image_transform", {})
    if model_id == CNN_MODEL_ID:
        if image_transform.get("name") != CNN_IMAGE_TRANSFORM:
            raise ValueError("cpu_image_cnn requires the dedicated cnn_pixels image transform")
        if pipeline.get("feature_selector", {}).get("name") != "none":
            raise ValueError("cpu_image_cnn does not support a feature selector")
        return
    if image_transform.get("name") == CNN_IMAGE_TRANSFORM:
        raise ValueError("cnn_pixels is reserved for cpu_image_cnn")
    encoder = pipeline.get("text_encoder")
    if model_id == PAIRWISE_MODEL_ID:
        if encoder is not None:
            if (encoder["params"]["field_mode"] != "separate"
                    or encoder["params"].get("lexical") not in HYBRID_LEXICAL):
                raise ValueError("paired_logistic_regression requires separate Qwen plus character TF-IDF")
        else:
            vectorizer = pipeline.get("text_vectorizer", {})
            if vectorizer.get("name") != "tfidf" or vectorizer["params"]["field_mode"] != "separate":
                raise ValueError("paired_logistic_regression requires TF-IDF with separate input fields")
    elif encoder is not None and model_id != "logistic_regression":
        raise ValueError("text_encoder requires logistic_regression or paired_logistic_regression")
    elif encoder is not None and encoder["params"].get("lexical") == EDIT_LEXICAL:
        raise ValueError("edit features require paired_logistic_regression")
    if model_id == "rbf_svc" and pipeline.get("image_transform", {}).get("name") == "flatten_scale":
        raise ValueError("rbf_svc requires an image feature transform with bounded output width")


def runtime_capabilities(
    representation: str, *,
    min_class_count: int,
    native_table: bool,
    performance: bool,
    pairwise_text: bool = False,
    n_train: int | None = None,
    n_features: int | None = None,
    image_shape: list[int] | None = None,
    n_validation: int | None = None,
    n_classes: int | None = None,
    experimental_c: str | None = None,
    all_categorical: bool = False,
    native_columns: int | None = None,
    native_onehot_width: int | None = None,
    allow_cnn_install: bool = False,
) -> dict[str, Any]:
    result = capabilities()
    optional_modules = {"catboost": "catboost", "xgboost": "xgboost", LEAF_MODEL_ID: "xgboost"}
    rbf_width = n_features
    cnn_supported = (
        performance
        and representation == "image_tensor"
        and cnn_training_supported(n_train, image_shape)
        and (n_classes is None or cnn_class_count_supported(n_classes))
        and (n_validation is None or cnn_inference_supported(
            n_validation, image_shape, n_classes,
        ))
        and (cpu_torch_available() or allow_cnn_install)
    )
    if representation == "image_tensor" and image_shape:
        height, width = image_shape[:2]
        channels = image_shape[2] if len(image_shape) == 3 else 1
        scales = {(min(height, scale), min(width, scale)) for scale in (1, 2, 4, 8)}
        rbf_width = max(
            min(height, 4) * min(width, 4) * (9 + 2 * channels),
            sum(rows * cols for rows, cols in scales) * (2 * channels + 2),
        )
    rbf_size_supported = (
        n_train is not None and 1 <= n_train <= MAX_RBF_TRAIN_ROWS
        and rbf_width is not None and 1 <= n_train * rbf_width <= MAX_RBF_TRAIN_ELEMENTS
    )
    result["models"] = {
        model_id: spec for model_id, spec in result["models"].items()
        if representation in MODELS[model_id].representations
        and (
            performance or model_id not in {
                "catboost", "xgboost", "linear_svc", "rbf_svc", "sgd_logistic", PAIRWISE_MODEL_ID,
            }
        )
        and (model_id not in optional_modules or find_spec(optional_modules[model_id]) is not None)
        and (model_id != "catboost" or native_table)
        and (model_id not in {"linear_svc", "rbf_svc"} or min_class_count >= 3)
        and (model_id != "rbf_svc" or rbf_size_supported)
        and (model_id != PAIRWISE_MODEL_ID or pairwise_text)
        and (model_id != CNN_MODEL_ID or cnn_supported)
        and (model_id != LEAF_MODEL_ID or (
            experimental_c in {"leaf", "auto"} and performance and native_table and all_categorical
            and n_classes == 2 and n_train is not None and 1 <= n_train <= MAX_LEAF_ROWS
            and native_columns is not None and 1 <= native_columns <= MAX_LEAF_COLUMNS
            and native_onehot_width is not None and 1 <= native_onehot_width <= MAX_LEAF_ONEHOT_WIDTH
        ))
    }
    if not (experimental_c in {"edits", "auto"} and pairwise_text and performance
            and n_train is not None and 1 <= n_train <= MAX_EDIT_ROWS):
        for metadata in result["pipeline_components"]["text_encoder"].values():
            metadata["parameters"]["lexical"]["choices"].remove(EDIT_LEXICAL)
    if CNN_MODEL_ID not in result["models"]:
        result["pipeline_components"]["image_transform"].pop(CNN_IMAGE_TRANSFORM, None)
    if PAIRWISE_MODEL_ID not in result["models"]:
        for metadata in result["pipeline_components"]["text_encoder"].values():
            metadata["supported_models"].remove(PAIRWISE_MODEL_ID)
    if not performance:
        result["pipeline_components"]["image_transform"].pop("spatial_pyramid", None)
        result["pipeline_components"]["text_vectorizer"].pop("hashing", None)
        result["pipeline_components"]["image_transform"].pop("gradient_cells", None)
    return result


def models_for_profile(profile: str, representations: list[str] | None = None) -> list[str]:
    allowed = set(representations or ["dense_numeric"])
    return [
        model_id for model_id, model in MODELS.items()
        if profile in model.profiles and allowed.intersection(model.representations)
        and model_id not in {
            "catboost", "xgboost", "linear_svc", "rbf_svc", "sgd_logistic",
            PAIRWISE_MODEL_ID, CNN_MODEL_ID, LEAF_MODEL_ID,
        }
    ]


def candidates_for_profile(model_id: str, profile: str) -> list[dict[str, Any]]:
    model = MODELS[model_id]
    if profile not in model.profiles:
        return []
    candidates = model.legacy_candidates if profile == "legacy" else model.candidates
    return [normalize_params(model_id, item) for item in candidates]
