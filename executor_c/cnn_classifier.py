"""Optional image CNN with automatic device choice and NumPy-only state.

The module deliberately imports NumPy only. Torch is imported inside ``fit``
and ``predict_*`` so that importing the classifier, the model factory, the
registry, or an untouched joblib artifact never requires the optional
dependency. A fitted artifact stores plain NumPy arrays, a state schema
version, input metadata, and sorted encoded class IDs; it never stores a
pickled ``torch.nn.Module`` and never retains the training tensor.

Architecture (fixed): Conv3x3(padding=1, bias=False) + BatchNorm2d + ReLU with
widths 24, 48, 80, 96; 2x2 max pooling after the 24, 48, and 96 stages;
AdaptiveAvgPool2d((2, 2)), flatten, Dropout(0.15), Linear(4 * 96, K).
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from .model_registry import (
    CNN_MAX_IMAGE_DIMENSION,
    CNN_MIN_IMAGE_DIMENSION,
    cnn_class_count_supported,
    cnn_image_shape_supported,
    cnn_inference_supported,
    cnn_training_supported,
)

STATE_VERSION = "1.0"
BATCH_SIZE = 64
INFERENCE_BATCH_SIZE = 256
THREADS = 2
WEIGHT_DECAY = 0.015
DROPOUT = 0.15
WIDTHS = (24, 48, 80, 96)
_PERSISTED_FIELDS = (
    "params", "modality", "seed", "input_shape_", "height_", "width_",
    "channels_", "value_range_", "state_version_", "classes_", "n_classes_",
    "n_train_", "n_iter_", "torch_version_", "device_used_", "_weights",
)


def _cpu_torch() -> Any:
    from executor_c.image_runtime import ensure_torch
    return ensure_torch()


def _configure_threads(torch: Any) -> None:
    """Keep the optional CNN on at most two intra-op CPU threads."""
    available = os.cpu_count() or 1
    torch.set_num_threads(max(1, min(THREADS, available)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _build_module(channels: int, n_classes: int) -> Any:
    """Build the fixed architecture from the network-independent description."""
    from torch import nn

    def block(channels_in: int, channels_out: int) -> Any:
        return nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
        )

    return nn.Sequential(
        block(channels, WIDTHS[0]), nn.MaxPool2d(2),
        block(WIDTHS[0], WIDTHS[1]), nn.MaxPool2d(2),
        block(WIDTHS[1], WIDTHS[2]),
        block(WIDTHS[2], WIDTHS[3]), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),
        nn.Dropout(DROPOUT),
        nn.Linear(4 * WIDTHS[3], n_classes),
    )


def _reflect_shift(batch: np.ndarray, shift_y: int, shift_x: int) -> np.ndarray:
    """Shift one batch by a shared offset with reflected borders."""
    pad_y, pad_x = abs(shift_y), abs(shift_x)
    if batch.ndim == 3:
        padded = np.pad(
            batch, ((0, 0), (pad_y, pad_y), (pad_x, pad_x)), mode="reflect",
        )
    else:
        padded = np.pad(
            batch,
            ((0, 0), (pad_y, pad_y), (pad_x, pad_x), (0, 0)),
            mode="reflect",
        )
    start_y = pad_y - shift_y
    start_x = pad_x - shift_x
    return padded[
        :,
        start_y:start_y + batch.shape[1],
        start_x:start_x + batch.shape[2],
        ...,
    ]


def _channels_last_tensor(batch: np.ndarray, value_min: float, value_max: float) -> Any:
    """Scale one source batch to [-1, 1] and convert it to channels-last NCHW."""
    import torch

    # Check source values in bounded batches, before float32 conversion can
    # round an out-of-range source value into the interval.
    low, high = batch.min(), batch.max()
    if not np.isfinite(low) or not np.isfinite(high) or low < value_min or high > value_max:
        raise ValueError("image pixels are nonfinite or outside the declared range")
    # Always copy: in-place scaling must never mutate the caller's prepared data.
    scaled = np.array(batch, dtype=np.float32, copy=True)
    scaled -= np.float32(value_min)
    scaled *= np.float32(2.0 / (value_max - value_min))
    scaled -= np.float32(1.0)
    if not np.isfinite(scaled).all():
        raise ValueError("image pixels must be finite before CNN scaling")
    if scaled.ndim == 3:
        scaled = scaled[..., None]
    tensor = torch.from_numpy(np.ascontiguousarray(scaled)).permute(0, 3, 1, 2)
    return tensor.contiguous(memory_format=torch.channels_last)


class CnnImageClassifier:
    """Small CPU CNN consuming a validated HW/HWC tensor in its declared range."""

    def __init__(self, *, params: dict[str, Any], modality: dict[str, Any], seed: int) -> None:
        if not isinstance(modality, dict) or set(modality) != {
            "kind", "image_shape", "channel_layout", "value_range"
        }:
            raise ValueError("cpu_image_cnn requires a validated image modality manifest")
        if modality.get("kind") != "image":
            raise ValueError("cpu_image_cnn requires an image modality")
        shape = list(modality["image_shape"])
        if not cnn_image_shape_supported(shape):
            raise ValueError(
                "cpu_image_cnn accepts HW or HWC images with 1 or 3 channels and "
                f"sides from {CNN_MIN_IMAGE_DIMENSION} to {CNN_MAX_IMAGE_DIMENSION}"
            )
        expected_layout = "HW" if len(shape) == 2 else "HWC"
        if modality.get("channel_layout") != expected_layout:
            raise ValueError("the image channel layout does not match its shape")
        value_range = modality.get("value_range")
        if (
            not isinstance(value_range, (list, tuple))
            or len(value_range) != 2
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value_range)
            or value_range[0] >= value_range[1]
        ):
            raise ValueError("the image value range is invalid")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("random seed is outside the supported range")
        if not isinstance(params, dict):
            raise ValueError("cpu_image_cnn parameters must be an object")
        allowed = {"epochs", "learning_rate", "shift_pixels"}
        if set(params) - allowed:
            raise ValueError("cpu_image_cnn parameters contain unsupported fields")
        self.params = dict(params)
        self.modality = {
            "kind": "image",
            "image_shape": shape,
            "channel_layout": expected_layout,
            "value_range": [float(value_range[0]), float(value_range[1])],
        }
        self.seed = seed
        self.input_shape_ = tuple(shape)
        self.height_, self.width_ = shape[0], shape[1]
        self.channels_ = 1 if len(shape) == 2 else shape[2]
        self.value_range_ = (float(value_range[0]), float(value_range[1]))
        self.state_version_ = STATE_VERSION
        self._weights: dict[str, np.ndarray] | None = None

    def _require_fitted(self) -> None:
        if self._weights is None or not hasattr(self, "classes_"):
            raise RuntimeError("the cpu_image_cnn estimator is not fitted")
        if self.state_version_ != STATE_VERSION:
            raise RuntimeError("the persisted cpu_image_cnn state version is unsupported")
        if not cnn_class_count_supported(self.n_classes_) or not np.array_equal(
            self.classes_, np.arange(self.n_classes_, dtype=np.int64),
        ):
            raise RuntimeError("the persisted cpu_image_cnn classes are invalid")

    def _validate_matrix(self, X: Any, *, training: bool) -> np.ndarray:
        values = np.asarray(X)
        if (
            values.ndim != len(self.input_shape_) + 1
            or tuple(values.shape[1:]) != self.input_shape_
        ):
            raise ValueError("image tensor shape does not match the fitted modality")
        rows = values.shape[0]
        if rows < 1:
            raise ValueError("at least one image row is required")
        if values.dtype.kind not in "fiu":
            raise ValueError("image pixels must be finite integers or floating point values")
        if training and not cnn_training_supported(rows, self.input_shape_):
            raise ValueError("cpu_image_cnn training rows or input elements exceed the supported limit")
        if not training and not cnn_inference_supported(
            rows, self.input_shape_, self.n_classes_,
        ):
            raise ValueError("cpu_image_cnn inference rows, pixels, or probabilities exceed the limit")
        return values

    def fit(self, X: Any, y: Any) -> "CnnImageClassifier":
        from executor_c.image_runtime import device
        torch = _cpu_torch()
        chosen = device(torch)
        try:
            return self._fit_on_device(X, y, chosen)
        except RuntimeError:
            if chosen != "cuda":
                raise
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
            print("[C] Image CNN GPU fit failed; restarting the locked recipe on CPU.", flush=True)
            return self._fit_on_device(X, y, "cpu")

    def _fit_on_device(self, X: Any, y: Any, chosen: str) -> "CnnImageClassifier":
        values = self._validate_matrix(X, training=True)
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(values) or labels.dtype.kind not in "iu":
            raise ValueError("cpu_image_cnn labels must be one integer per image")
        classes = np.unique(labels.astype(np.int64, copy=False))
        if not cnn_class_count_supported(len(classes)):
            raise ValueError("cpu_image_cnn requires 2 to 256 classes")
        if not np.array_equal(classes, np.arange(len(classes), dtype=np.int64)):
            raise ValueError("cpu_image_cnn requires sorted encoded class IDs 0..K-1")
        self.classes_ = classes
        self.n_classes_ = int(len(classes))
        self.n_train_ = int(len(values))
        epochs = int(self.params.get("epochs", 12))
        learning_rate = float(self.params.get("learning_rate", 0.0025))
        shift_pixels = int(self.params.get("shift_pixels", 0))
        if not 3 <= epochs <= 16:
            raise ValueError("epochs is outside the supported range")
        if not 0.0001 <= learning_rate <= 0.02:
            raise ValueError("learning_rate is outside the supported range")
        if shift_pixels not in (0, 2):
            raise ValueError("shift_pixels must be 0 or 2")
        value_min, value_max = self.value_range_

        torch = _cpu_torch()
        self.torch_version_ = str(torch.__version__)
        self.device_used_ = chosen
        print(f"[C] cpu_image_cnn {chosen.upper()} runtime: PyTorch {self.torch_version_}", flush=True)
        _configure_threads(torch)
        torch.random.default_generator.manual_seed(self.seed)
        if chosen == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)
        module = _build_module(self.channels_, self.n_classes_)
        module = module.to(device=chosen, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(
            module.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY,
        )
        steps_per_epoch = max(1, math.ceil(len(values) / BATCH_SIZE))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            total_steps=epochs * steps_per_epoch,
            cycle_momentum=False,
        )
        criterion = torch.nn.CrossEntropyLoss()
        target = labels.astype(np.int64, copy=False)
        module.train()
        for epoch in range(epochs):
            permutation = rng.permutation(len(values))
            for start in range(0, len(values), BATCH_SIZE):
                index = permutation[start:start + BATCH_SIZE]
                if len(index) == 1:
                    # BatchNorm2d needs at least two values for its running variance.
                    index = np.concatenate([index, index])
                batch = values[index]
                if shift_pixels:
                    shift_y, shift_x = (
                        int(offset)
                        for offset in rng.integers(-shift_pixels, shift_pixels + 1, size=2)
                    )
                    if shift_y or shift_x:
                        batch = _reflect_shift(batch, shift_y, shift_x)
                tensor = _channels_last_tensor(batch, value_min, value_max).to(chosen)
                batch_target = torch.from_numpy(target[index]).to(chosen)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(module(tensor), batch_target)
                if not torch.isfinite(loss):
                    raise RuntimeError("cpu_image_cnn produced a non-finite training loss")
                loss.backward()
                optimizer.step()
                scheduler.step()
            print(f"[C] cpu_image_cnn epoch {epoch + 1}/{epochs} complete", flush=True)
        module.eval()
        state: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for name, value in module.state_dict().items():
                state[name] = np.array(
                    value.detach().cpu().numpy(), copy=True, order="C",
                )
        self._weights = state
        self.n_iter_ = epochs
        del module
        return self

    def _rebuild_module(self) -> Any:
        import torch

        self._require_fitted()
        with torch.random.fork_rng(devices=[]):
            module = _build_module(self.channels_, self.n_classes_)
        expected = module.state_dict()
        if self._weights is None or set(self._weights) != set(expected):
            raise RuntimeError("the persisted cpu_image_cnn state keys do not match this version")
        loaded: dict[str, Any] = {}
        for name, reference in expected.items():
            array = np.asarray(self._weights[name])
            if tuple(array.shape) != tuple(reference.shape):
                raise RuntimeError("the persisted cpu_image_cnn state has an invalid tensor shape")
            if not np.isfinite(array).all():
                raise RuntimeError("the persisted cpu_image_cnn state has nonfinite values")
            # Unlike ascontiguousarray, this preserves scalar BatchNorm counters.
            tensor = torch.from_numpy(array.copy(order="C"))
            if tensor.dtype != reference.dtype:
                raise RuntimeError("the persisted cpu_image_cnn state has an invalid dtype")
            loaded[name] = tensor
        module.load_state_dict(loaded, strict=True)
        module.eval()
        return module.to(memory_format=torch.channels_last)

    def predict_proba(self, X: Any) -> np.ndarray:
        from executor_c.image_runtime import device
        torch = _cpu_torch()
        chosen = device(torch)
        try:
            return self._predict_on_device(X, chosen)
        except RuntimeError:
            if chosen != "cuda":
                raise
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass
            print("[C] Image CNN GPU inference failed; retrying on CPU.", flush=True)
            return self._predict_on_device(X, "cpu")

    def _predict_on_device(self, X: Any, chosen: str) -> np.ndarray:
        self._require_fitted()
        values = self._validate_matrix(X, training=False)
        torch = _cpu_torch()
        _configure_threads(torch)
        module = self._rebuild_module().to(chosen)
        value_min, value_max = self.value_range_
        probabilities = np.empty((len(values), self.n_classes_), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(values), INFERENCE_BATCH_SIZE):
                batch = values[start:start + INFERENCE_BATCH_SIZE]
                tensor = _channels_last_tensor(batch, value_min, value_max).to(chosen)
                logits = module(tensor)
                chunk = torch.softmax(logits, dim=1).detach().cpu().numpy()
                probabilities[start:start + len(batch)] = chunk
        row_sums = probabilities.sum(axis=1, keepdims=True)
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0.0).any()
            or (probabilities > 1.0).any()
            or not np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-6)
        ):
            raise RuntimeError("cpu_image_cnn emitted invalid probabilities")
        # Convert the near-unit float32 softmax rows to unit float64 rows for
        # downstream probability metrics such as log loss.
        probabilities /= row_sums
        return probabilities

    def predict(self, X: Any) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def __getstate__(self) -> dict[str, Any]:
        """Persist only plain metadata and NumPy arrays, never a Torch module."""
        return {key: self.__dict__[key] for key in _PERSISTED_FIELDS if key in self.__dict__}
