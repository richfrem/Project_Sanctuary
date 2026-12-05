# Choosing a Base Model

The base model is a run-time choice in `assets/configs/forge_config.yaml` (`base_model`), not a
fixed part of the skill. Re-check this list each time you forge: model families move quickly.

## Checklist

1. **Fits the deploy target after Q4_K_M**: the local runtime is a 16 GB Apple M1 (MLX/Ollama).
   ~8B (~5 GB GGUF) is comfortable; ~14B (~9 GB) is tight; 30B+ needs GPU hosting.
2. **Fits the training GPU** (QLoRA 4-bit): T4 up to ~8B, L4 (24 GB) up to ~14B, A100 up to ~32B
   dense. A larger GPU buys context length, batch size, or 16-bit LoRA (`colab-a100` profile).
3. **Unsloth-supported** (an `unsloth/...` checkpoint exists), so `train.py` can merge and export GGUF.
4. **Permissive licence** (Apache-2.0 / MIT preferred) for publishing the derived weights.
5. **Safetensors only**; no `trust_remote_code`.
6. **Chat template**: ChatML (`<|im_start|>`) matches `generate_modelfile.py`; other templates need
   the Modelfile `TEMPLATE` updated.

## Candidates (as of mid-2026 knowledge; verify on the Hub)

| Model | Train on | Runs on M1 16 GB | Notes |
|---|---|---|---|
| `unsloth/Qwen3-8B` (default) | T4 / L4 | Yes | Apache-2.0, ChatML |
| `unsloth/Qwen3-14B` | L4 / A100 | Tight | Stronger reasoning |
| Gemma 3 12B, Llama 3.1 8B, Phi-4 14B | L4 / A100 | 8B yes, 12-14B tight | Licence and template differ |
| MoE (e.g. Qwen3-30B-A3B), 32B dense | A100 | No | Only with GPU inference |

v1.0 lineage (`Qwen/Qwen2-7B-Instruct`, Oct 2025) is retired; see
`ARCHIVE/forge/whole_genome_crucible/`.
