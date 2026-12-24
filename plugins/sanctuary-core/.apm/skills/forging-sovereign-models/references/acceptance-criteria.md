# Acceptance Criteria: `forging-sovereign-models`

1. **Shared skill**: `forge.py path` prints a global install, not a folder in this repository.
2. **Environment**: `forge.py environment` prints a JSON profile.
3. **Dataset**: `forge.py validate` exits 0 for the output of `forge_dataset_builder.py`.
4. **Config**: `forge.py train --profile <p> --dry-run` resolves every profile in `forge_config.yaml`.
5. **Smoke training** (GPU, human-approved): `forge.py train --profile smoke` saves `forge/out/adapter`.
6. **Export**: `--stage all` produces `merged/` safetensors and a Q4_K_M GGUF file.
7. **Evaluation**: base and LoRA answers captured for every held-out prompt; LoRA shows Sanctuary identity/doctrine, does not blindly agree on `pushback`, and does not regress `general-coding`.
8. **Teardown**: `colab sessions` shows no active session after a Colab run.
9. **Delegation**: no training, Colab or Hub code is copied into this skill.
