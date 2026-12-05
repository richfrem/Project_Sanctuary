#!/usr/bin/env python3
"""train.py - Sanctuary forge: LoRA fine-tune -> merge -> GGUF export (Unsloth).

Purpose: One script for every GPU (WSL2/CUDA locally, or Colab via `colab exec`), driven by
         assets/configs/forge_config.yaml and a hardware profile. Replaces the archived
         fine_tune.py / merge_adapter.py / convert_to_gguf.py and the sibling llama.cpp build.
Layer: sanctuary-core / forging-sovereign-models.
Usage:
    python3 train.py --config forge_config.yaml --profile smoke --stage train
    python3 train.py --config forge_config.yaml --profile colab-l4 --stage all
Stages: train (adapter), merge (16-bit safetensors), gguf (quantized), all.
Notes: Requires a CUDA GPU with `unsloth` installed. Compute provisioning (Colab allocate/stop)
       belongs to colab-gpu-offload; Hub auth/uploads belong to managing-huggingface-assets
       (HF_TOKEN in the environment enables push_to_hub).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_config(path: Path, profile: str) -> dict:
    """Load forge_config.yaml and overlay the chosen profile onto training settings."""
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    prof = dict(cfg["profiles"][profile])
    cfg["runtime"] = {k: prof.pop(k) for k in ("load_in_4bit", "max_seq_length", "max_steps", "max_rows") if k in prof}
    cfg["training"].update(prof)
    return cfg


def precision() -> tuple[bool, str]:
    """Return (use_bf16, label) from hardware compute capability (sm_80+ = native bf16)."""
    import torch

    assert torch.cuda.is_available(), "CUDA unavailable: run on WSL2/CUDA or a Colab GPU"
    major, minor = torch.cuda.get_device_capability(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    label = f"{torch.cuda.get_device_name(0)} | {mem:.1f} GB | sm_{major}{minor}"
    return major >= 8, label


def load_rows(train_file: Path, max_rows: int | None) -> list[dict]:
    """Read chat-format JSONL rows ({"messages": [...]})."""
    rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:max_rows] if max_rows else rows


def train(cfg: dict, out: Path, use_bf16: bool):
    """Fine-tune a LoRA adapter and save (and optionally push) it."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    rt, tr, lora, exp = cfg["runtime"], cfg["training"], cfg["lora"], cfg["export"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"], max_seq_length=rt["max_seq_length"],
        load_in_4bit=rt["load_in_4bit"], dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=lora["r"], lora_alpha=lora["lora_alpha"], lora_dropout=lora["lora_dropout"],
        target_modules=lora["target_modules"], bias="none",
        use_gradient_checkpointing="unsloth", random_state=tr["seed"],
    )
    rows = load_rows(Path(cfg["data"]["train_file"]), rt.get("max_rows"))
    texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False) for r in rows]
    dataset = Dataset.from_dict({"text": texts})
    print(f"Training on {len(texts)} rows")

    push = bool(exp.get("hub_adapter_repo")) and bool(os.environ.get("HF_TOKEN"))
    import dataclasses

    fields = {f.name for f in dataclasses.fields(SFTConfig)}
    seq_key = "max_length" if "max_length" in fields else "max_seq_length"  # TRL renamed it
    kwargs = dict(
        output_dir=str(out / "checkpoints"), dataset_text_field="text", packing=True,
        bf16=use_bf16, fp16=not use_bf16, report_to="none", max_steps=rt.get("max_steps", -1),
        save_strategy="steps", hub_strategy="every_save",
        push_to_hub=push, hub_model_id=exp.get("hub_adapter_repo") or None,
        **{seq_key: rt["max_seq_length"]}, **tr,
    )
    if dropped := sorted(k for k in kwargs if k not in fields):
        print(f"Ignoring SFTConfig fields unknown to this TRL version: {dropped}")
    args = SFTConfig(**{k: v for k, v in kwargs.items() if k in fields})
    SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=args).train()

    adapter_dir = out / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    if push:
        model.push_to_hub(exp["hub_adapter_repo"])
        tokenizer.push_to_hub(exp["hub_adapter_repo"])
    print(f"ADAPTER saved to {adapter_dir}" + (f" and pushed to {exp['hub_adapter_repo']}" if push else ""))
    return model, tokenizer


def export(cfg: dict, out: Path, model, tokenizer, stages: set[str]) -> None:
    """Merge to 16-bit safetensors and/or export quantized GGUF via Unsloth."""
    exp = cfg["export"]
    if "merge" in stages:
        model.save_pretrained_merged(str(out / "merged"), tokenizer, save_method="merged_16bit")
        print(f"MERGED saved to {out / 'merged'}")
    if "gguf" in stages:
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer, quantization_method=exp["gguf_quantization"])
        print(f"GGUF saved to {out / 'gguf'}")
        if exp.get("hub_gguf_repo") and os.environ.get("HF_TOKEN"):
            model.push_to_hub_gguf(exp["hub_gguf_repo"], tokenizer, quantization_method=exp["gguf_quantization"])


def main() -> int:
    here = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=here / "assets/configs/forge_config.yaml")
    p.add_argument("--profile", default="smoke")
    p.add_argument("--stage", default="train", choices=["train", "merge", "gguf", "all"])
    p.add_argument("--dry-run", action="store_true", help="Print the resolved config and exit (no GPU needed).")
    a = p.parse_args()

    cfg = load_config(a.config, a.profile)
    if a.dry_run:
        print(json.dumps(cfg, indent=2, default=str))
        return 0
    use_bf16, label = precision()
    print(f"GPU: {label} | bf16={use_bf16} | base={cfg['base_model']} | profile={a.profile}")
    out = Path(cfg["export"]["output_dir"])
    stages = {"train", "merge", "gguf"} if a.stage == "all" else {a.stage}

    if "train" in stages:
        model, tokenizer = train(cfg, out, use_bf16)
    else:  # reload saved adapter for merge/gguf-only runs
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(out / "adapter"), max_seq_length=cfg["runtime"]["max_seq_length"],
            load_in_4bit=cfg["runtime"]["load_in_4bit"],
        )
    export(cfg, out, model, tokenizer, stages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
