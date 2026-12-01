# Local pretrained text encoders

## Supported portfolio

Ordinary text runs offer exactly two registered encoders:

| Encoder ID | Official resource | Backend | Download |
| --- | --- | --- | --- |
| `qwen3_embedding_0_6b` | Qwen3-Embedding-0.6B | PyTorch/Transformers, CPU or an available CUDA GPU | About 1.19 GB |
| `qwen3_embedding_4b_q5_k_m` | Qwen3-Embedding-4B-GGUF Q5_K_M | CPU or isolated CUDA llama.cpp | About 2.89 GB |

GGUF is pinned to revision `f4602530db1d980e16da9d7d3a70294cf5c190be` and
SHA-256 `9fd05563211c2d69d74abb8769fa92983a102d11575b2517a119b0037dff217c`.
The Q5_K_M file is already quantized when downloaded. Its CPU runtime explicitly
uses `n_gpu_layers=0`, so it needs no CUDA, PyTorch, Transformers, quantization
libraries, or local C++ compiler. The original 0.6B model and GPU selection remain.
The other experimental embedding backends have been removed from supported code.
Historical experiment artifacts and local model caches are preserved.

The default device policy is `SUPERAGENT_GGUF_DEVICE=auto`. On supported NVIDIA
hardware with available memory, selection prepares a separate official CUDA 13.0
wheel (`llama-cpp-python==0.3.37`) and verifies its published SHA-256 and native
GPU-offload support. The portable CPU wheel remains `0.3.38`. CUDA inference runs
in a child process with full layer offload; installation, loading or native GPU
failure retries the partition on CPU before publishing a cache entry. A CPU
result is never stored under a CUDA cache identity. Set the device policy to
`cpu` for CPU-only reproduction. Package versions and devices are recorded;
different runtime/backend combinations need not produce bit-identical vectors.
`cache-only` never installs the optional runtime. No driver installation or
global Torch replacement occurs. [Official CUDA installation](https://github.com/abetlen/llama-cpp-python#installation-configuration)

## Autonomous preparation

Start the unified entry point as usual:

```bash
bash run-task.sh <task-directory>
```

A selects compatible candidates from training data and task information. Only
after A selects an encoder does C prepare its dependencies and weights.
Task-directory runs default to `--pretrained download`.

Missing dependencies install into a staged, cache-local directory. The installer
uses uv when available. Without uv it creates a temporary local virtual
environment with pip and installs the runtime into the same staged directory.
The host environment is not upgraded. GGUF uses `requirements-encoder-gguf.txt`
and binary-only CPU wheels from the official wheel index. A subprocess imports
the native llama.cpp bindings before publishing the runtime's ready marker.
No manual model preload is needed. A supported Python 3.12 installation and
network access to the package/model hosts are required; the shell launcher
prepares the base dependencies.

Downloads are anonymous, revision-pinned, and resumable. Inference requires the
expected file size and SHA-256. Preparation failures are logged and allow other
available candidates to continue. A failed selected trial can still produce
degraded status under `--require-complete` and must not be reported as a fully
successful run.

- `SUPERAGENT_ENCODER_CACHE`: 0.6B cache and parent directory for default GGUF storage.
- `SUPERAGENT_GGUF_CACHE`: optional explicit GGUF cache directory.
- `--pretrained cache-only`: never install dependencies or download weights.
- `--pretrained disabled`: use the classical text portfolio only.
- `--exclude-text-encoder <encoder-id>`: omit a registered encoder from this run.

## Feature and prediction contract

Both adapters retain a 256-token limit, last-token pooling, 512-dimensional
L2-normalized output, and shared/separate text fields. GGUF retains EOS after
truncation. Existing TF-IDF and paired-edit combinations remain available.

```json
{
  "model": "paired_logistic_regression",
  "params": {"C": 0.3, "max_iter": 1000},
  "pipeline": {
    "text_encoder": {
      "name": "qwen3_embedding_4b_q5_k_m",
      "params": {"field_mode": "separate", "lexical": "char_tfidf_edits"}
    }
  }
}
```

During search, vocabularies, transforms, and classifiers fit training data only.
Validation selects the solution. Optional final refitting then fits the locked
lexical/classifier recipe on train+validation without updating pretrained weights.
Test data is processed only after freezing.
`encoder.json` records the resource, versions, actual device, encoding times,
and cache hits. Frozen prediction verifies the same descriptor and weights.

Feature caches are keyed by resource, data checksum, field order, field mode,
partition, package versions, and device. Test inference does not populate
development caches. Matching existing GGUF caches and bundles remain usable.

[Official GGUF weights](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF)
[CPU runtime wheels](https://abetlen.github.io/llama-cpp-python/whl/cpu)
[Original 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
