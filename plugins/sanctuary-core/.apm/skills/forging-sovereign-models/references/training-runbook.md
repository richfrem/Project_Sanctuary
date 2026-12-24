# Sanctuary Forge Training Runbook

Sanctuary's commands for a forge. The general procedure, CUDA setup and Colab advice are in the global `fine-tuning-language-models` skill (its training runbook and CUDA setup guide). Run everything from the repository root.

## Contents

- [1. Prepare](#1-prepare)
- [2. Train on Colab](#2-train-on-colab)
- [3. Train locally (WSL2/CUDA)](#3-train-locally-wsl2cuda)
- [4. Evaluate (base vs. LoRA)](#4-evaluate-base-vs-lora)
- [5. Deploy and publish](#5-deploy-and-publish)

## 1. Prepare

```bash
SKILL=plugins/sanctuary-core/.apm/skills/forging-sovereign-models
FORGE="$SKILL/scripts/forge.py"
SHARED=$(python3 $FORGE path)
python3 $SKILL/scripts/forge_dataset_builder.py --output forge/data/train.jsonl --limit 300
python3 $FORGE validate forge/data/train.jsonl
python3 $FORGE train --profile colab-l4 --dry-run
```

Human gate: training, compute spend and uploads each need an explicit "Proceed" / "Go".

## 2. Train on Colab

`<colab-gpu-offload>` is that skill's installed folder.

```bash
R=<colab-gpu-offload>/scripts/colab_infer_cli.py
python3 $R allocate --session forge --gpu L4          # A100 only with CCU approval
colab install -s forge unsloth pyyaml
colab upload -s forge forge/data/train.jsonl /content/forge/data/train.jsonl
colab upload -s forge $SKILL/assets/configs/forge_config.yaml /content/forge_config.yaml
colab upload -s forge $SHARED/scripts/train.py /content/train.py
colab upload -s forge $SHARED/scripts/chat_dataset.py /content/chat_dataset.py
echo 'import os,subprocess,sys; os.chdir("/content"); subprocess.check_call([sys.executable,"train.py","--config","forge_config.yaml","--profile","smoke","--stage","train"])' \
  | colab exec -s forge --timeout 0
# later: --profile colab-l4 --stage all
```

`/content` is lost when the session stops. Fetch results with `colab download`, or, with approval to publish, set `hub_adapter_repo` and `data.classification`, add `--push`, and pass `--env HF_TOKEN=$HF_TOKEN` to `colab exec`. Stop with `python3 $R stop --session forge` unless you evaluate next.

## 3. Train locally (WSL2/CUDA)

```bash
python3 $FORGE train --profile wsl-a2000 --stage all      # add --resume after an interruption
```

## 4. Evaluate (base vs. LoRA)

```bash
python3 $FORGE eval-payloads
M="--session forge --model <base_model> --lora sanctuary=<hub_adapter_repo>"
python3 $R install $M
python3 $R serve $M
for f in forge/eval/payloads/*.json; do n=$(basename $f .json)
  python3 $R query $M --payload-json $f --output forge/eval/base_$n.txt
  python3 $R query $M --query-model sanctuary --payload-json $f --output forge/eval/lora_$n.txt
done
python3 $R stop --session forge
```

Pass criteria: the LoRA answers reflect Sanctuary doctrine/identity where the base does not, the `pushback` prompt is not blindly agreed with, and `general-coding` quality does not regress.

## 5. Deploy and publish

```bash
python3 $FORGE modelfile --gguf forge/out/gguf/<file>.gguf
ollama create Sanctuary-Guardian-01 -f forge/Modelfile && ollama run Sanctuary-Guardian-01
```

Publish through `managing-huggingface-assets` ([huggingface-integration.md](huggingface-integration.md)).

## Old commands

| Before | Now |
|---|---|
| `scripts/verify_ml_environment.py` | `forge.py environment` |
| `scripts/train.py ...` | `forge.py train ...` (uploads need `--push`) |
| `scripts/build_eval_payloads.py` | `forge.py eval-payloads` |
| `scripts/generate_modelfile.py --gguf ...` | `forge.py modelfile --gguf ...` |
| `scripts/forge_dataset_builder.py` | unchanged |
