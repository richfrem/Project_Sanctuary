# Acceptance Criteria: `forging-sovereign-models`

## Verification Gates

1. **Environment**: `verify_ml_environment.py` prints a JSON profile (CUDA, VRAM, `unsloth_installed`, recommended role).
2. **Dataset**: `forge_dataset_builder.py` writes JSONL whose rows have a non-empty `messages` list.
3. **Config**: `train.py --profile <p> --dry-run` resolves every profile in `forge_config.yaml` without error.
4. **Smoke training** (GPU, human-approved): `train.py --profile smoke --stage train` saves `forge/out/adapter`.
5. **Export**: `--stage all` produces `merged/` safetensors and a `gguf/` Q4_K_M file.
6. **Evaluation**: base and LoRA answers captured for every held-out prompt via vLLM; LoRA shows Sanctuary identity/doctrine, does not blindly agree on `pushback`, and does not regress `general-coding`.
7. **Teardown**: `colab sessions` shows no active session after a Colab run.
8. **Delegation**: Colab and Hub operations reference `colab-gpu-offload` / `managing-huggingface-assets` by name, with no copied plumbing.
9. **Authoring standard**: `audit_skill.py` passes with 0 errors.
