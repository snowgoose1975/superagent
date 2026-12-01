# Source provenance and integration

## Team contributions

- B, C, and D validation scoring were brought forward from the original v1 integration with changes for the v2 interfaces. The data reader in `data_b/npy_reader.py` came from the original Windows project at `superagent/src/superagent/adapters/npy_reader.py`.
- A uses selected planner, decision, and LLM planner pieces from the team A package `a-agent-v1(1).zip`. Source records live in `agent_a/upstream/`. The v2 adapter's main runner controls experiment IDs, seeds, timeouts, and artifact layout.
- B's merged GitHub contribution (PR #1, merge commit `815ed7c8cd70f4076b6f65c825f9c70002c35271`) adds task layout resolution, quality findings, declarative preprocessing, and sample provenance. Local integration retains the school budget, worker contracts, native categories and sealed test behavior. [B change notes](b-llm-upgrades.md)
- The school gateway, persistent Decimal task ledger, frozen final scoring, session events, modality contracts, performance search, and local encoder were implemented within v2. A's original alternate runner and budget modules were outside this integration.

## D handoff reviews

The November 14 D archive proposed replacement score, evaluation, budget, and logging modules. Its legacy manifest and frozen-bundle assumptions were incompatible with current text, image, and NPY evaluation. Its float ledger lacked reservation locking and unknown-usage handling. The integration retained the existing implementations and added a best-effort append-only session event log. The November 19 D pricing recommendation informed the move to the archived off-peak reference tier. Existing reservations and settlements remain intact. [Task budget](task-budget.md)

## Model dependencies

The performance portfolio uses the public classifier APIs of scikit-learn, CPU XGBoost, and CatBoost. Local image transforms use NumPy. An optional `cpu_image_cnn` candidate reuses the same pinned CPU Torch wheel as the local encoder; it is not required by the default install and publishes no external weights. [CPU image CNN](cpu-image-cnn.md) The optional local encoder uses Apache-2.0 Qwen3-Embedding-0.6B weights. The adapter pins the release, verifies the files, pools the final active token, and reuses local embeddings for registered classifiers. The weights are fetched anonymously when needed. [Model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Pinned version](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/ec126d058217e4e4af3695967f270934586127ef)

## Local GGUF integration (2026-12-01)

The local integration is based on team commit `cb6b45c` and preserves its final-refit and frozen-training-policy interfaces. It adds the official Qwen3-Embedding-4B-GGUF Q5_K_M encoder alongside the existing Qwen3-Embedding-0.6B encoder, with independent resource/cache identities, on-demand CPU runtime installation, pinned anonymous weight downloads, and frozen-bundle prediction support. The GGUF source is [Qwen/Qwen3-Embedding-4B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF/tree/f4602530db1d980e16da9d7d3a70294cf5c190be), revision `f4602530db1d980e16da9d7d3a70294cf5c190be`; the adapter verifies the file size and SHA-256 before inference. This integration does not change B's metadata validation, task inputs, or test-based selection boundaries. Experimental NF4, INT8, and raw 4B/8B PyTorch candidates are not included.

## Shared final refit (2026-12-01)

The December 1 local extension replaces the leaf-specific fitting worker with
`executor_c/general_refit.py`, shared by all registered representations and
ensemble members. `executor_c/final_refit.py` retains the previous leaf function
as a compatibility wrapper. Final recipe selection and ensemble weights remain
locked before refitting; generic frozen-policy checks attest refitted
preprocessing, encoder identity, and consistent ensemble fit partitions.

## Portable entry and optional GPU runtimes (2026-12-01)

`run_task.py` is the shared Windows/Linux launcher; the shell and PowerShell
wrappers delegate to it. It prepares dependencies in a project-local Python
3.12 environment and defaults B analysis to validated rules with LLM fallback.
The GGUF CUDA adapter uses the official pinned, SHA-256-verified `0.3.37-cu130`
wheels, separately from the existing CPU `0.3.38` runtime. Native CUDA work is
isolated in a child process, with CPU retry and separate development cache keys.
The optional image CNN accepts CUDA-enabled Torch, installs missing dependencies
on selection, retries GPU failures on CPU, and retains NumPy-only model state.
Its historical registry ID and saved-state schema remain compatible.
The Windows budget lock now acquires the sidecar byte before any read or write;
the prior initialization raced with another holder. Only locking changed;
historical charges, reservations and tariff bindings are preserved.

## Course data

Task files come from user-provided course distributions. Their original documents are preserved. Test evaluation happens only after freeze. Historical evidence and generated artifacts represent their own execution versions. Validation and pricing evidence do not establish school model identity or final course results. [Validation records](VALIDATION.md)
