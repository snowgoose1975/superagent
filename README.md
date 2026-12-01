# SuperAgent Team v2

SuperAgent searches registered classifiers for a supplied classification task. A proposes model and feature recipes, B prepares training and validation data, C fits models and produces predictions, and D scores and freezes the selected model. Final test evaluation starts after the validation winner is frozen.

## Unified execution entry point (Windows and Linux)

Unpack the submitted source archive and open a terminal in its root directory.
`run_task.py` is the common entry point on every supported platform; the shell
and PowerShell launchers delegate to it. Copy `.env.example` to `.env` if no
local `.env` exists, then set `SCHOOL_API_KEY` with the authorized course key.
Start the launcher with Python 3.10 or newer; it prepares Python 3.12 for the task.

```powershell
# Windows: no WSL required.
py -3 run_task.py C:\path\to\task
```

```bash
# Linux (the bash wrapper uses exactly the same defaults).
python3 run_task.py /path/to/task
# equivalent: bash run-task.sh /path/to/task
```

The entry point prepares a project-local Python 3.12 environment and installs
`requirements-quality.txt`. Defaults are school planning, performance search,
complete-run checking, B `auto`, and final train+validation refitting. It uses
the same implementation for every task. Model and optional runtime downloads
happen only when their methods are selected. A running experiment is never
modified by subsequent source edits.

```bash
python run_task.py --check                 # setup/import check; no task or API calls
python run_task.py /path/to/task --planner offline
python run_task.py /path/to/task --b-analysis llm
python run_task.py /path/to/task --no-refit-on-validation
```

`--no-bootstrap` reuses an already prepared Python 3.12 interpreter. The optional
`run-task.ps1` wrapper calls this same entry point natively on Windows. Existing
task ledgers and credentials can be reused with `--resource-root`; choosing a
different output directory never authorizes resetting task spending.

### B analysis policy

- `auto` (submission launcher default): accept a successfully validated rule
  layout; if rules cannot identify the input, ask the LLM for a reader plan and
  review training statistics. An explicit `--task-doc` also requests LLM analysis.
- `llm`: always request LLM layout and preprocessing analysis, retaining the
  existing bounded correction and validated-default fallback behavior.
- `rules`: use local readers and documented-layout rules only.

School mode requires credentials. For a layout that rules cannot recognize,
provide a stable `--task-budget-id` before the first billed discovery request;
reuse it for subsequent runs. For example,
`python run_task.py /path/to/task --task-budget-id course-unseen-task`.
This identity is used for accounting, never to choose a task-specific model.
Unknown provider usage stops paid requests and retains its reservation.

### Source checkout alternative

Clone the repository from a Linux or WSL terminal:

```bash
git clone https://github.com/snowgoose1975/superagent.git
cd superagent
test -e .env || cp .env.example .env
mkdir -p ../task
```

Open `.env` in a local editor and set `SCHOOL_API_KEY` to your authorized key. Obtain the complete task directory through the course channel and place it under the sibling `task/` directory. From the cloned repository, run:

```bash
bash run-task.sh ../task/Released_Task2-Headlines_CTR
```

Replace the task directory name for a different task. Keep each task's instructions, data files, and original subdirectory structure together.

The launcher creates an isolated Python 3.12 environment, installs the CPU classifier dependencies, adds the school gateway to the proxy bypass list, and enables performance search with the school planner. Set `SCHOOL_API_KEY` in the project `.env` using `.env.example` as the template. Keep the key local. Pass `--planner offline` to use local planning, or append other `main.py run` options. The launcher marks runs with failed selected experiments as `degraded` and exits with code 1 while preserving completed artifacts.

The launcher synchronizes its CPU environment with the pinned package versions in `requirements-quality.txt`, ignores inherited Python package paths, and fixes the Python hash seed. Exact validation ties use a stable ordering of the selected recipes. School planning can still propose different experiments. Compare results across machines using the same source revision, task files, and platform, and check each experiment's `environment.json` for the Python and package versions.

Rule-based B discovers established CSV, NPY, and TSV layouts. It also reads declared layouts for line-based text, class directories, image indexes, and flat records. Supported formats also include sharded splits. Add `--b-analysis llm` to use the school gateway for layout discovery, quality review, and declarative preprocessing:

```bash
bash run-task.sh ../task/Released_Task2-Headlines_CTR --b-analysis llm
```

A recognizable layout uses the automatically identified task ledger. An unrecognized layout needs a stable `--task-budget-id` before the gateway sends a request. Use `--task-doc` for a supported document that automatic discovery would miss. B and A share the configured request limit. [Task directory contract](docs/task-directory.md) · [B analysis](docs/b-llm-upgrades.md) · [Input readers](docs/b-readers-and-conversion.md)

## School planning and budget

The planner receives a compact training profile, validation feedback, and the compatible capability registry. It submits structured plans with registered model names and bounded parameters. The school API gateway reserves and settles each billed request, including B requests when enabled. Task ledgers persist in `sessions/task-budgets/` across runs. The automatic default is 20 school requests and a 20 RMB task budget at the configured reference prices. After the paid limit, local rules can continue until the search stops. Set `--max-trials` to impose a fixed experiment limit. Adjust the API limits with `--llm-max-calls`, `--llm-budget-rmb`, and `--task-budget-rmb`.

Performance search resumes school planning on the next round after a single settled empty reply. A second consecutive empty reply switches the remaining search to local rules. Unknown provider usage stops the session and retains the reservation. Summary and event records include the actual decision source. [School API](docs/school-api.md) · [Task budget](docs/task-budget.md)

## Models and data

Table tasks support numeric and categorical features with linear, tree, and boosting classifiers. CPU XGBoost and native categorical CatBoost are available with the performance dependencies. Text supports field-level word, character, and hybrid TF-IDF, hashing, linear and naive Bayes classifiers, and local Qwen embeddings. Image-array tasks support pixel, color, and gradient features. The runtime catalog filters choices by input representation and installed resources.

For an eligible text task, the launcher can prepare the public Qwen3-Embedding-0.6B model after the planner selects it. On first use this downloads CPU dependencies and about 1.19 GB of pinned weights. The checksum is verified before loading. Later runs with the same output root can reuse the weights and matching development embeddings. Reuse checks the data digest, partition, field order, encoder version, and runtime. `--pretrained cache-only` uses existing resources. `--pretrained disabled` disables encoder choices. [Multimodal tasks](docs/multimodal-tasks.md)

The default text portfolio also offers the official **Qwen3-Embedding-4B-GGUF
Q5_K_M** encoder (`qwen3_embedding_4b_q5_k_m`). A chooses it from the same feature
catalogue as 0.6B; C automatically prepares a portable llama.cpp runtime and about
2.89 GB of pinned, checksum-verified weights only when selected. It supports the
existing TF-IDF and paired-edit combinations, records resource and cache metadata,
and works with frozen prediction bundles. Set `SUPERAGENT_GGUF_CACHE` to choose
its cache directory. Ordinary task runs enable both **0.6B and GGUF**; these are
the complete supported embedding portfolio. Dependencies install into local
caches, using uv when available or an automatically bootstrapped local pip
installer otherwise. GGUF uses a CPU runtime on every supported machine and
prepares an optional CUDA runtime when an NVIDIA GPU is detected. It needs no
PyTorch, Transformers, or local C++ compiler. A native-library import check
must pass before a newly installed GGUF runtime becomes available. Failed
preparation is logged, and other available candidates can continue.
[Encoder resources and setup](docs/c-pretrained-encoder-plan.md)

### Public pretrained models and submission

Public pretrained weights are not included in the submission. The following pinned resources are downloaded anonymously and verified before loading:

| Model | Version | Download address | Loading method |
| --- | --- | --- | --- |
| Qwen3-Embedding-0.6B | Revision `ec126d058217e4e4af3695967f270934586127ef` | [Pinned model files](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/ec126d058217e4e4af3695967f270934586127ef) | `executor_c/text_encoder.py`: Transformers `AutoTokenizer` and `Qwen3Model.from_pretrained` load the verified local snapshot. |
| Qwen3-Embedding-4B-GGUF, Q5_K_M | Revision `f4602530db1d980e16da9d7d3a70294cf5c190be`; file `Qwen3-Embedding-4B-Q5_K_M.gguf` | [Pinned GGUF weight file](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/resolve/f4602530db1d980e16da9d7d3a70294cf5c190be/Qwen3-Embedding-4B-Q5_K_M.gguf) | `executor_c/gguf_encoder.py`: `Llama`, CPU `0.3.38` or an isolated official CUDA 13.0 `0.3.37` wheel; automatic CPU fallback. |

Both encoders remain frozen: the project extracts embeddings and trains a separate classifier; it does not fine-tune these pretrained weights. The adapters use a maximum of 256 tokens, last-token pooling, and normalized 512-dimensional embeddings. Model identifiers, revisions and weight checksums are retained in the frozen bundle's `encoder.json` when an encoder is selected.

To reproduce autonomous training, use the normal entry point; dependencies and public weights are prepared on demand only if the planner selects that encoder:

```bash
python run_task.py /path/to/task --pretrained download
```

`executor_c/train.py` is the classifier training script. Its saved `plan.json` and B's `data_manifest.json` describe the selected recipe and prepared development inputs; `executor_c/final_refit.py` handles supported final refits. Retain the frozen classifier, preprocessing artifacts and bundle manifests, or provide the corresponding training scripts and configuration to reproduce trained parameters. Public weight caches and virtual environments can be omitted from the upload. A resource manifest alone does not contain the fitted classifier.

For standalone inference on B-prepared NPY features, supply the complete frozen bundle and allow missing public resources to download:

```bash
python predict.py --bundle /path/to/bundle.json --features /path/to/X_new.npy --output /path/to/new_predictions.csv --pretrained download
```

Prediction restores the encoder named by the frozen plan and uses the saved classifier and preprocessing; it does not run a new search. The output path must not already exist. For raw inputs, use the frozen-reader options described below.

Performance mode offers a signed pairwise text pipeline for documented two-field binary preferences. It can compare word/character TF-IDF, Qwen embedding differences, and signed token edit features. Small binary all-categorical tables within the encoding limits can also use the XGBoost leaf-neighbour candidate. Calibrated RBF classifiers can compete on bounded table and image representations. Image tasks can also use the spatial pyramid.

An optional image CNN (historical registry ID `cpu_image_cnn`) joins the image performance portfolio when small HW/HWC tasks meet the shape and size limits. It uses `cnn_pixels`, installs missing Torch dependencies only when selected, prefers an available GPU, and retries on CPU after GPU failures. Saved state contains NumPy weights and can be loaded on a CPU machine. [Image CNN](docs/cpu-image-cnn.md)

`SUPERAGENT_GGUF_DEVICE` and `SUPERAGENT_IMAGE_DEVICE` accept `auto` (default),
`cpu`, or `cuda`. CUDA dependencies install in separate project caches using
pinned public wheels; the installer does not change the machine's NVIDIA driver
or replace a caller's existing Torch. Missing drivers, insufficient GPU memory,
or a failed GPU operation retain the CPU path. The GGUF GPU backend runs in an
isolated process so a native CUDA failure cannot load incompatible libraries
into the CPU process. CPU/CUDA versions and devices are recorded separately;
numerical results need not be bit-identical. Hardware detection alone does not
establish a speedup, especially for short batches.

The local planner prioritizes promising validation recipes, and both planners use the same validated candidate catalogue.

## Direct Python entry points

Install the base requirements in a virtual environment. Add `requirements-quality.txt` for optional CPU classifiers and `requirements-dev.txt` for local verification. Run `main.py` with that interpreter.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py run --task ../task/in_vehicle_coupon_recommendation --planner offline
```

For PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe`. Legacy tasks can supply `--config configs/coupon.json` and an explicit `--test-config`. Standalone frozen evaluation uses `main.py evaluate-test --bundle <bundle.json> --test-config <test.json>`. Use `predict.py` for standalone frozen inference. [Final test](docs/final-test.md)

Bundles with frozen B reader rules also support standalone `predict.py --raw-input --source-root` on new data in the training format. [Frozen raw input](docs/b-readers-and-conversion.md#frozen-raw-input)

## Outputs

- `data/prepared/` holds immutable, reusable prepared data versions.
- `sessions/` holds session summaries, trial history, event logs, and API usage records.
- `runs/` holds model training artifacts and worker logs.
- `submission/` holds the frozen bundles. Bundle manifests include artifact checksums.

The evaluation module keeps validation labels outside planning and training. Test features and labels stay outside search and are read after the final bundle is frozen. Session reports distinguish actual school requests from mock or offline runs. Validation measurements use the supplied partitions and are development evidence. [Interfaces](docs/interfaces.md) · [Reading order](docs/reading-order.md) · [Validation](docs/VALIDATION.md)

The final evaluation scores every row of a labeled test partition. A supported feature-only test partition produces predictions with original sample IDs when provided, and no metric. If input filtering would remove official test rows, the test stage fails and the frozen bundle remains available. [Test coverage and outputs](docs/b-readers-and-conversion.md#test-coverage-and-outputs)

The launcher refits the locked registered winner, or every locked ensemble
member, once on both development partitions before freezing. Table, text and
image models share the same refit worker. Learned preprocessing is fitted
again; public pretrained encoders remain frozen. The test report and bundle
record the fit policy. Pass `--no-refit-on-validation` for a train-only fit.
[Final refit](docs/final-test.md#final-validation-refit)
