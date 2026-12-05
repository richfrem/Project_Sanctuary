# Windows WSL2 & CUDA ML Environment Setup

> **Canonical learning from Project Sanctuary's sovereign fine-tuning runs on consumer NVIDIA hardware.**

## 1. System Prerequisites

1. **WSL2 & Ubuntu**: Ensure Windows 11 with WSL2 (`Ubuntu 22.04` or `24.04`) is installed.
2. **NVIDIA Driver Pass-Through**: Install the latest Windows NVIDIA Game Ready or Studio driver. **Never** install Linux display drivers inside WSL2.
3. **GPU Verification**: Inside WSL2 terminal:
   ```bash
   nvidia-smi
   ```
   Must display NVIDIA GPU, driver version, and CUDA version (e.g., CUDA 12.6+).

## 2. Python CUDA Installation

Standard `pip install` often pulls CPU-only wheels or causes binary ABI mismatches. Follow this deterministic installation order:

```bash
# 1. Create dedicated isolated environment
python3.11 -m venv ~/ml_env
source ~/ml_env/bin/activate
pip install --upgrade pip setuptools wheel

# 2. Install PyTorch with CUDA 12.6 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# 3. Verify PyTorch CUDA binding
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print(f'CUDA OK: {torch.cuda.get_device_name(0)}')"

# 4. Install Surgical CUDA Binaries in order
pip install triton==3.5.0
pip install bitsandbytes==0.48.2
pip install xformers --index-url https://download.pytorch.org/whl/cu126

# 5. Install the training stack used by scripts/train.py
pip install unsloth pyyaml
```

Pinned `triton`/`bitsandbytes` versions above are from the v1.0 run; if `pip install unsloth` resolves newer compatible versions, prefer those.

## 3. Merge & GGUF Export

`train.py --stage merge|gguf` merges and quantizes via Unsloth, so the v1.0 sibling `llama.cpp` build and the 20-24 GB CPU-merge swap file are no longer required (v1.0 notes: `ARCHIVE/forge/whole_genome_crucible/CUDA-ML-ENV-SETUP.md`).
