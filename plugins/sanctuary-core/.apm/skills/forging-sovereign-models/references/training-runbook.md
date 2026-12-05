# Sanctuary Forge Training Runbook

How to run the forge (dataset -> LoRA -> merge -> GGUF -> eval). This skill owns the **recipe**
(`scripts/train.py`, `assets/configs/forge_config.yaml`, held-out prompts). It does not own compute
or Hub plumbing:

| Concern | Owner |
|---|---|
| Colab GPU allocation, `colab exec`, vLLM serving, teardown, CCU | `colab-gpu-offload` (`colab_infer_cli.py`) |
| Hub download/upload, token validation | `managing-huggingface-assets` |
| Local CUDA environment | [windows-wsl-cuda-setup.md](windows-wsl-cuda-setup.md) |

## Contents

- [1. Prepare](#1-prepare)
- [2. Train on Colab (headless, one step at a time)](#2-train-on-colab-headless-one-step-at-a-time)
- [3. Train locally (WSL2/CUDA)](#3-train-locally-wsl2cuda)
- [4. Evaluate with vLLM (base vs. LoRA)](#4-evaluate-with-vllm-base-vs-lora)
- [5. Deploy and publish](#5-deploy-and-publish)

## 1. Prepare

```bash
SKILL=plugins/sanctuary-core/.apm/skills/forging-sovereign-models
python3 $SKILL/scripts/forge_dataset_builder.py --output forge/data/train.jsonl --limit 300
# choose base_model / profile in $SKILL/assets/configs/forge_config.yaml (see choosing-a-base-model.md)
python3 $SKILL/scripts/train.py --profile colab-l4 --dry-run      # resolved config, no GPU
```

Human gate: fine-tuning and uploads need an explicit "Proceed" / "Go".

## 2. Train on Colab (headless, one step at a time)

Each step can take minutes. Run it, wait for it to finish, report, then start the next. Never
re-request allocation rapidly; on HTTP 503 let `allocate` wait (see `colab-gpu-offload`).

```bash
R=<colab-gpu-offload>/scripts/colab_infer_cli.py
python3 $R allocate --session forge --gpu L4          # A100 only with CCU approval (~5-7 CCU/hr vs L4 ~2.7)
colab install -s forge unsloth pyyaml               # minutes
colab upload -s forge forge/data/train.jsonl /content/forge/data/train.jsonl
colab upload -s forge $SKILL/assets/configs/forge_config.yaml /content/forge_config.yaml
colab upload -s forge $SKILL/scripts/train.py /content/train.py
echo 'import os,subprocess,sys; os.chdir("/content"); subprocess.check_call([sys.executable,"train.py","--config","forge_config.yaml","--profile","smoke","--stage","train"])' \
  | colab exec -s forge --timeout 0 --env HF_TOKEN=$HF_TOKEN        # smoke: minutes; full: longer
# -> later: --profile colab-l4 --stage all  (adapter + merged + GGUF)
```

`/content` is volatile: set `export.hub_adapter_repo` (and `hub_gguf_repo`) so outputs are pushed
to the Hub (preferred), or fetch single files with `colab download -s forge /content/forge/out/gguf/<file>.gguf ./forge/out/` before stopping (`download` copies one file, not a folder).
Keep the session for step 4 if you will evaluate now; otherwise `python3 $R stop --session forge`.

Profiles: `smoke` (30 steps, 100 rows, minutes), `colab-t4` (fp16), `colab-l4` (bf16), `colab-a100`
(16-bit LoRA, long context), `wsl-a2000` (8 GB card). bf16 is chosen from compute capability at run time.

## 3. Train locally (WSL2/CUDA)

```bash
pip install unsloth pyyaml      # inside the env from windows-wsl-cuda-setup.md
python3 $SKILL/scripts/train.py --profile wsl-a2000 --stage all
```

Unsloth merges and exports GGUF itself: no sibling `llama.cpp` build and no 20-24 GB CPU-merge swap.

## 4. Evaluate with vLLM (base vs. LoRA)

Proven Colab L4 path (Dec 2026): vLLM installs in ~30s, first boot ~4.5 min, ~6s per query.
Serve the base model with the adapter attached and send the same held-out prompts to both.

```bash
python3 $SKILL/scripts/build_eval_payloads.py --out-dir forge/eval/payloads
M="--session forge --model <base_model> --lora sanctuary=<hub_adapter_repo>"
python3 $R install $M
python3 $R serve $M
for f in forge/eval/payloads/*.json; do n=$(basename $f .json)
  python3 $R query $M --payload-json $f --output forge/eval/base_$n.txt
  python3 $R query $M --query-model sanctuary --payload-json $f --output forge/eval/lora_$n.txt
done
python3 $R stop --session forge
```

Pass criteria: the LoRA answers reflect Sanctuary doctrine/identity where the base does not, the
`pushback` prompt is not blindly agreed with, and `general-coding` quality does not regress.

## 5. Deploy and publish

```bash
python3 $SKILL/scripts/generate_modelfile.py --gguf forge/out/gguf/<file>.gguf --output forge/Modelfile
ollama create Sanctuary-Guardian-01 -f forge/Modelfile && ollama run Sanctuary-Guardian-01
```

Publish adapter and GGUF through `managing-huggingface-assets` ([huggingface-integration.md](huggingface-integration.md)).
