#!/usr/bin/env python3
"""forge.py - Sanctuary adapter for the globally installed `fine-tuning-language-models` skill.
Purpose: Finds the shared trainer, checks its version and runs it with Sanctuary's config, prompts and paths.
Layer: sanctuary-core / forging-sovereign-models. Holds no training code.
Key Inputs: the global APM install of dev-utils (>= 2.1.0), assets/configs/forge_config.yaml, assets/prompts/, assets/eval/.
Usage (from the repository root; extra arguments go to the shared script and win over the defaults):
    python3 forge.py path                                  # installed skill folder
    python3 forge.py environment
    python3 forge.py validate forge/data/train.jsonl
    python3 forge.py train --profile smoke --dry-run
    python3 forge.py eval-payloads
    python3 forge.py modelfile --gguf forge/out/gguf/<file>.gguf
Exit codes: those of the shared script; 3 when the shared skill is missing or incompatible.
Key Functions: find_skill(), check_version(), command_for(), main().
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
SHARED = "fine-tuning-language-models"
OVERRIDE = "FINE_TUNING_SKILL_PATH"
CONTRACT_VERSION = 1
MIN_VERSION = (1, 0, 0)
EXIT_UNAVAILABLE = 3
# Global harness folders only: a project-local copy must never shadow the global install.
GLOBAL_ROOTS = (".claude/skills", ".agents/skills", ".gemini/config/skills", ".gemini/antigravity-cli/skills", ".codex/skills", ".copilot/skills")
SETUP = (
    "Install or update it with:\n"
    "  apm install --global richfrem/agent-plugins-skills/plugins/dev-utils\n"
    f"It needs dev-utils 2.1.0 or later. To use another folder, set {OVERRIDE}. See INSTALL.md section 6."
)
COMMANDS = {
    "environment": ("verify_ml_environment.py", ()),
    "validate": ("chat_dataset.py", ()),
    "train": ("train.py", ("--config", SKILL / "assets/configs/forge_config.yaml")),
    "eval-payloads": ("build_eval_payloads.py", ("--prompts", SKILL / "assets/eval/heldout_prompts.jsonl",
                                                 "--out-dir", "forge/eval/payloads",
                                                 "--system-file", SKILL / "assets/prompts/training-system.txt")),
    "modelfile": ("generate_modelfile.py", ("--output", "forge/Modelfile",
                                            "--system-file", SKILL / "assets/prompts/modelfile-system.txt")),
}


class SharedSkillError(Exception):
    """The shared skill is missing or incompatible."""


def find_skill(home: Path | None = None) -> Path:
    """Return the shared skill folder: the override if set, else the first global install."""
    override = os.environ.get(OVERRIDE)
    home = home or Path.home()
    candidates = [Path(override)] if override else [home / root / SHARED for root in GLOBAL_ROOTS]
    for folder in candidates:
        if (folder / "scripts" / "train.py").is_file():
            return folder
    where = f"at {override}" if override else "in any global skills folder"
    raise SharedSkillError(f"The shared skill `{SHARED}` was not found {where}.")


def check_version(folder: Path) -> str:
    """Return the shared skill version; raise when this adapter cannot use it."""
    result = subprocess.run([sys.executable, str(folder / "scripts/train.py"), "--version"], capture_output=True, text=True, timeout=30)
    try:
        info = json.loads(result.stdout)
        version, contract = info["skill_version"], info["contract_version"]
        usable = contract == CONTRACT_VERSION and tuple(int(n) for n in version.split(".")) >= MIN_VERSION
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SharedSkillError(f"`{SHARED}` at {folder} did not report a version.") from None
    if not usable:
        raise SharedSkillError(f"`{SHARED}` {version} (data contract {contract}) at {folder} is not compatible.")
    return version


def command_for(name: str, folder: Path, extra: list[str]) -> list[str]:
    """Return the shared command with Sanctuary defaults, minus any default the caller replaces."""
    script, defaults = COMMANDS[name]
    given = {arg.split("=", 1)[0] for arg in extra}
    replaces = {"--system-file": {"--system", "-s"}, "--output": {"-o"}}
    kept: list[str] = []
    for option, value in zip(defaults[::2], defaults[1::2]):
        if not given & {option, *replaces.get(option, ())}:
            kept += [option, str(value)]
    return [sys.executable, str(folder / "scripts" / script), *kept, *extra]


def main(argv: list[str] | None = None) -> int:
    """Run one forge command and return its exit code."""
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] not in {*COMMANDS, "path"}:
        print(__doc__, file=sys.stderr)
        return 0 if args and args[0] in ("-h", "--help") else 2
    try:
        folder = find_skill()
        check_version(folder)
    except SharedSkillError as exc:
        print(f"ERROR: {exc}\n{SETUP}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    if args[0] == "path":
        print(folder)
        return 0
    return subprocess.run(command_for(args[0], folder, args[1:])).returncode


if __name__ == "__main__":
    raise SystemExit(main())
