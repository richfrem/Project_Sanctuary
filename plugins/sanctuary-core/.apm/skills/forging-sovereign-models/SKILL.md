---
name: forging-sovereign-models
description: "Forges Project Sanctuary models: builds the instruction dataset from the repo corpus and applies Sanctuary's persona, profiles, held-out prompts and lineage to the globally installed fine-tuning-language-models trainer. Use when preparing Sanctuary training data, training, evaluating or publishing a Sanctuary model. Not for fine-tuning other projects' models or CUDA setup (fine-tuning-language-models)."
allowed-tools: Bash, Read, Write, Glob, Grep
---

# Forging Sovereign Models (`forging-sovereign-models`)

Holds what is specific to Sanctuary: corpus, persona, profiles, evaluation prompts and lineage. The training code is in the shared skill `fine-tuning-language-models`, installed globally by APM. `scripts/forge.py` finds it, checks its version and passes Sanctuary's settings.

## Contents
- [Prerequisites](#prerequisites) • [Constraints](#constraints) • [Separation of Concerns](#separation-of-concerns) • [Quick Start](#quick-start) • [Workflow](#workflow) • [Verification](#verification) • [References](#references)

## Prerequisites

This skill does not work on its own. It needs the `dev-utils` plugin (2.1.0 or later) from the companion repository [`richfrem/agent-plugins-skills`](https://github.com/richfrem/agent-plugins-skills), installed **globally** with APM. That plugin provides `fine-tuning-language-models`, `colab-gpu-offload` and `managing-huggingface-assets`.

```bash
apm install --global richfrem/agent-plugins-skills/plugins/dev-utils   # with a local clone: use its plugins/dev-utils folder
apm deps list --global | grep dev-utils                                # check the version
python3 plugins/sanctuary-core/.apm/skills/forging-sovereign-models/scripts/forge.py path   # which copy is used
```

Do not install it into this project or declare it in `apm.yml`: a project copy would shadow the global one. Update and rollback steps are in `INSTALL.md` section 6.

## Constraints

1. **Human Gate**: Fine-tuning runs, CCU spend and Hub uploads each require an explicit "Proceed" / "Go" / "Execute".
2. **No training code here**: Fix trainer problems in the companion repository (Protocol 133), never with a local copy.
3. **Uploads need `--push`** and a `data.classification` set by a person. A token and repository name alone no longer upload anything.
4. **Slow steps, one at a time**: Finish and report each GPU step before starting the next.
5. **Credential hygiene**: `HF_TOKEN` comes from the environment; never put tokens in files or args you print.
6. **Deploy target**: The 16 GB M1 caps practical size at ~8B.

## Separation of Concerns

| Concern | Owner |
|---|---|
| Corpus builder, persona, `forge_config.yaml`, held-out prompts, lineage | **this skill** |
| Validation, training, merge, GGUF, payloads, Modelfile, CUDA setup, model choice | **`fine-tuning-language-models`** (global) |
| Colab sessions, vLLM serving, teardown, CCU | **`colab-gpu-offload`** (global) |
| Hub download/upload, token validation | **`managing-huggingface-assets`** (global) |

## Quick Start

From the repository root (`forge/` is gitignored):

```bash
F=plugins/sanctuary-core/.apm/skills/forging-sovereign-models/scripts
python3 $F/forge.py environment
python3 $F/forge_dataset_builder.py --output forge/data/train.jsonl --limit 300
python3 $F/forge.py validate forge/data/train.jsonl
python3 $F/forge.py train --profile colab-l4 --dry-run      # needs PyYAML, no GPU
python3 $F/forge.py eval-payloads
python3 $F/forge.py modelfile --gguf forge/out/gguf/<file>.gguf
```

Exit code 3 means the shared skill is missing or incompatible; the message gives the install command.

## Workflow

1. **Choose base model & profile** in `assets/configs/forge_config.yaml`, using the shared skill's `choosing-a-base-model.md`.
2. **Build and validate the dataset.**
3. **Train** with `smoke` first, then the full profile ([training-runbook.md](references/training-runbook.md)).
4. **Merge & export** with `--stage merge|gguf|all`.
5. **Evaluate** base vs. LoRA on the held-out prompts.
6. **Deploy & publish**: Modelfile, `ollama create`, then [huggingface-integration.md](references/huggingface-integration.md).

## Verification

```bash
python3 -m pytest plugins/sanctuary-core/.apm/skills/forging-sovereign-models/tests -q
```

Check [acceptance-criteria.md](references/acceptance-criteria.md) before declaring a forge complete.

## References

- [training-runbook.md](references/training-runbook.md): Sanctuary commands for Colab and WSL2, evaluation, deployment.
- [model-specifications.md](references/model-specifications.md): chat template, system prompts, inference parameters, v1.0 coordinates.
- [huggingface-integration.md](references/huggingface-integration.md): Hub transfers.
- [acceptance-criteria.md](references/acceptance-criteria.md): verification gates.
- History: v1.0 (Qwen2-7B, Oct 2025), with its model cards and Modelfile, is in `ARCHIVE/forge/whole_genome_crucible/`.
