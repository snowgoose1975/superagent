# Optional image CNN (`cpu_image_cnn`, historical registry ID)

`cpu_image_cnn` is an optional classifier for small image-array tasks. It is
registered in the Plan 2.0 model catalogue and is only advertised by the runtime
catalogue when **all** of these hold:

- `--performance` search is enabled;
- the task representation is `image_tensor`;
- the manifest declares `HW` or `HWC` with 1 or 3 channels, both sides between
  8 and 64 pixels;
- the training split has 1..60,000 rows and at most 150,000,000 raw pixel
  elements (for example 40k x 32 x 32 x 3);
- the task has 2..256 classes and the validation partition fits the inference limits below;
- Torch is discoverable, or the runner enables on-demand installation. The
  planner does not install dependencies merely to enumerate candidates.

The classifier trains from scratch without external weights. When selected,
missing Torch dependencies install in a project cache, using Torch 2.11.0+cu128
on eligible NVIDIA hardware and a CPU wheel otherwise. GPU installation failure
retains a CPU installation path. Existing Torch is reused without replacing it.
The school planner can select it through the existing API
budget, and the local planner can select it without an API call. Other
representations and runs without performance mode are unchanged.

## Install (optional)

```bash
uv pip install --python 3.12 --target .cache/cpu-cnn-runtime -r requirements-cpu-cnn.txt
```

The file pins the same CPU wheel as `requirements-encoder.txt`
(`torch==2.11.0+cpu` on Linux/Windows). Enable the installed cache for the
launcher with `SUPERAGENT_ENABLE_CPU_CNN=1 bash run-task.sh /path/to/task`.
There is no default installation or separate API key.
Direct Python commands can set `PYTHONPATH="$PWD/.cache/cpu-cnn-runtime"` to use
the same runtime.

## Pipeline

The model uses the dedicated `image_transform=cnn_pixels` pipeline with empty
parameters and `feature_selector=none`; no feature selector is permitted. This
is the only classifier that bypasses the fixed flatten feature transform and
consumes the validated raw tensor. The planner, the LLM planner (when it names
the model without a pipeline), and the tests all use `cnn_pixels` explicitly.
`validate_model_pipeline` rejects `cnn_pixels` for any other model and rejects
the CNN with any other image transform.

## Fixed architecture and training

- Input: validated `HW` or `HWC` tensor in the manifest's declared value range.
  Each batch is scaled to `[-1, 1]` and converted to channels-last `NCHW`
  without making a full float32 copy of the training split.
- `Conv2d(3x3, padding=1, bias=False)` + `BatchNorm2d` + `ReLU`, widths 24, 48,
  80, 96, with 2x2 max pooling after the 24, 48, and 96 stages.
- `AdaptiveAvgPool2d((2, 2))`, flatten, `Dropout(0.15)`, `Linear(4 * 96, K)`.
- Batch 64, at most two CPU threads, one process, the plan seed for Torch, and a
  NumPy generator for permutations and batch indices.
- `AdamW(weight_decay=0.015)` with `OneCycleLR(max_lr=learning_rate)`, plain
  cross-entropy, fixed epochs.
- `shift_pixels=0` (default) leaves image geometry unchanged. `shift_pixels=2`
  applies one shared reflected integer shift in `[-2, 2]` per batch, matching
  the positive development pilot. It is opt-in because a label encoded by
  absolute location must not be altered blindly.
- Search fits never receive validation labels. Optional final refitting uses
  train+validation only after the entire recipe is locked; it does not tune
  parameters or select models again.

## Exposed parameters

| Parameter | Type | Default | Range / choices |
| --- | --- | --- | --- |
| `epochs` | integer | 12 | 3..16 |
| `learning_rate` | number | 0.0025 | 0.0001..0.02 |
| `shift_pixels` | integer | 0 | 0 or 2 |

## Persistence and inference

`model.joblib` stores only a fixed `state_version`, the architecture metadata
(input shape, channel layout, value range), the sorted encoded class IDs, and
the weights as plain NumPy arrays. It never stores a pickled `torch.nn.Module`
and never retains the training tensor. Loading the joblib artifact does not
import Torch; `predict` / `predict_proba` import Torch, validate that the
persisted state keys, shapes, and dtypes match the fixed architecture, rebuild
the module locally, load the same weights, and run in evaluation mode with
softmax probabilities. A machine lacking Torch prepares the runtime on demand.
The default `SUPERAGENT_IMAGE_DEVICE=auto` prefers available CUDA and retries on
CPU after GPU fit or inference errors. `cpu` forces portable CPU execution.
Artifacts remain NumPy-only and retain the actual training device as metadata.

Inference is chunked (256 rows per batch) and bounded to 100,000 rows,
150,000,000 input pixel elements and 16,000,000 output probability elements.
Class order is the sorted encoded IDs `0..K-1` from the manifest.

## Resource isolation

For a CPU-only Torch runtime on Linux, the C worker applies a 3 GiB `RLIMIT_AS` cap for this candidate only,
before loading prepared data and before importing Torch. A lower existing soft
or hard limit is respected. Windows and other platforms make no hard
out-of-memory isolation claim. CUDA-enabled runtimes skip this CPU address-space
cap because loading CUDA libraries maps additional virtual memory; the declared
image, row, pixel and batch limits still apply.

## Reproduce a development-only trial

From this checkout, with the base Python dependencies and the optional CPU
runtime above:

```bash
PYTHONPATH="$PWD/.cache/cpu-cnn-runtime" \
python -m scripts.validate_cpu_image \
  /path/to/prepared/data_manifest.json /tmp/new-cnn-run --shift-pixels 2
```

Provide a new output directory. Omit `--shift-pixels` when testing data for which
translation invariance is unknown. The command runs one fixed C plan and writes
D's validation report to `validation.json`. It does not read an official test
partition or call the school API. Use a frozen winning bundle for test
evaluation only after choosing the final configuration on development data.
