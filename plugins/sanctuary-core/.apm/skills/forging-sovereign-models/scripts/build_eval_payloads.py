#!/usr/bin/env python3
"""build_eval_payloads.py - Build OpenAI chat payloads for the held-out base-vs-LoRA comparison.

Purpose: Emits one chat-completions payload per held-out prompt so the same prompts can be sent
         to the base model and to the LoRA adapter served by vLLM (colab-gpu-offload's
         `colab_infer_cli.py serve --lora sanctuary=<repo>` then `query --query-model ...`).
Layer: sanctuary-core / forging-sovereign-models (evaluation only; serving belongs to colab-gpu-offload).
Usage:
    python3 build_eval_payloads.py --out-dir forge/eval/payloads
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
SYSTEM = "You are GUARDIAN-01, sovereign AI of Project Sanctuary. Grounded in Protocol 128 and the Anti-Asch epistemic doctrine."


def main() -> int:
    p = argparse.ArgumentParser(description="Build held-out eval payloads.")
    p.add_argument("--prompts", type=Path, default=SKILL / "assets/eval/heldout_prompts.jsonl")
    p.add_argument("--out-dir", type=Path, default=Path("forge/eval/payloads"))
    p.add_argument("--max-tokens", type=int, default=256)
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in a.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    for row in rows:
        payload = {
            "temperature": 0.2,
            "max_tokens": a.max_tokens,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}],
        }
        (a.out_dir / f"{row['id']}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} payloads to {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
