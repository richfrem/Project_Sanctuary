---
name: forging-sovereign-models
description: "Forges Project Sanctuary models: builds the instruction dataset from the repo corpus, fine-tunes a LoRA adapter with Unsloth (WSL2/CUDA or Colab via colab-gpu-offload), merges and exports GGUF, evaluates base vs. LoRA on held-out prompts with vLLM, and generates the Ollama Modelfile. Use when preparing training data, choosing a base model, running or smoke-testing a fine-tune, evaluating a forged model, or publishing it via managing-huggingface-assets."
allowed-tools: Bash, Read, Write, Glob, Grep
---

# Forging Sovereign Models (`forging-sovereign-models`)

Owns the Sanctuary **forge recipe**: dataset, one config, one training script, held-out evaluation
prompts, and the Modelfile. Compute and Hub plumbing are delegated, never duplicated.

## Contents
- [Constraints](#constraints) • [Separation of Concerns](#separation-of-concerns) • [Quick Start](#quick-start) • [Workflow](#workflow) • [Verification](#verification) • [References](#references)

## Constraints

1. **Human Gate**: Fine-tuning runs, CCU spend and Hub uploads require an explicit "Proceed" / "Go" / "Execute".
2. **Slow steps, one at a time**: GPU allocation, installs, training and first vLLM boot take minutes. Run each step, wait for it to finish, report, then start the next. Never re-request a GPU rapidly.
3. **Credential hygiene**: Never put tokens in files or args you print; `HF_TOKEN` comes from the environment (`managing-huggingface-assets` validates it).
4. **Volatile cloud disk**: Push adapters/GGUF to the Hub (or download them) before stopping a Colab session.
5. **Base model is a choice**: Pick it per run in `forge_config.yaml` using [choosing-a-base-model.md](references/choosing-a-base-model.md); the deploy target (16 GB M1) caps practical size at ~8B.

## Separation of Concerns

| Concern | Owner |
|---|---|
| Dataset, `forge_config.yaml`, `train.py`, eval prompts, Modelfile | **this skill** |
| Colab GPU allocation, `colab exec`/`install`/`upload`, vLLM serving (`--lora`), teardown, CCU | **`colab-gpu-offload`** (`colab_infer_cli.py`) |
| Hub download/upload, token validation | **`managing-huggingface-assets`** |

## Quick Start

```bash
python3 scripts/verify_ml_environment.py                                   # where can this machine train/infer?
python3 scripts/forge_dataset_builder.py --output forge/data/train.jsonl --limit 300
python3 scripts/train.py --profile colab-l4 --dry-run                     # resolved config, no GPU
python3 scripts/build_eval_payloads.py --out-dir forge/eval/payloads
python3 scripts/generate_modelfile.py --gguf forge/out/gguf/<file>.gguf --output forge/Modelfile
```

## Workflow

1. **Choose base model & profile** in `assets/configs/forge_config.yaml` ([choosing-a-base-model.md](references/choosing-a-base-model.md)).
2. **Build dataset** with `forge_dataset_builder.py` (chat-format JSONL).
3. **Train** with `train.py` (`smoke` first, then `colab-l4` / `colab-a100` / `wsl-a2000`): on Colab via `colab-gpu-offload` (`allocate` -> `install` -> `upload` -> `exec` -> `stop`), or locally on WSL2/CUDA ([training-runbook.md](references/training-runbook.md)).
4. **Merge & export** in the same script (`--stage merge|gguf|all`); Unsloth writes 16-bit safetensors and Q4_K_M GGUF (no sibling `llama.cpp` build).
5. **Evaluate** base vs. LoRA on held-out prompts with vLLM (`colab_infer_cli.py serve --lora sanctuary=<repo>` then `query`, ~6s/query on L4).
6. **Deploy & publish**: `generate_modelfile.py` -> `ollama create`; upload via `managing-huggingface-assets` ([huggingface-integration.md](references/huggingface-integration.md)).

## Verification

```bash
python3 scripts/verify_ml_environment.py
uv run --no-project --with pyyaml python scripts/train.py --profile smoke --dry-run
python3 scripts/build_eval_payloads.py --out-dir /tmp/forge-eval && python3 scripts/generate_modelfile.py --output /tmp/Modelfile
```

Check [acceptance-criteria.md](references/acceptance-criteria.md) before declaring a forge complete.

## References

- [training-runbook.md](references/training-runbook.md) — Colab (headless, step-by-step) and WSL2 training, vLLM base-vs-LoRA evaluation, deploy.
- [choosing-a-base-model.md](references/choosing-a-base-model.md) — Size/licence/template checklist and current candidates.
- [windows-wsl-cuda-setup.md](references/windows-wsl-cuda-setup.md) — Local WSL2 + CUDA environment for `train.py`.
- [model-specifications.md](references/model-specifications.md) — Chat template, Sanctuary system prompts, inference parameters, v1.0 coordinates.
- [huggingface-integration.md](references/huggingface-integration.md) — Hub transfers via `managing-huggingface-assets`.
- [acceptance-criteria.md](references/acceptance-criteria.md) — Verification gates.
- History: v1.0 (Qwen2-7B, Oct 2025) playbook, workflow and configs are in `ARCHIVE/forge/whole_genome_crucible/`.
