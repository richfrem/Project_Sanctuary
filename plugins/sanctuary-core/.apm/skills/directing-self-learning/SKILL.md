---
name: directing-self-learning
plugin: sanctuary-core
description: >
  Directs unconstrained self-directed learning, associative cross-domain discovery,
  and root-abstraction probes with pre-spend budget triage, ambient-context escape,
  evaluating-agent-work 0-3 scoring, and inbox.jsonl seed capture.
allowed-tools: Bash, Read, Write
---

# Directing Self-Learning (`directing-self-learning`)

Operationalizes Project Sanctuary's self-directed inquiry modes so exploratory and cross-model probes escape ambient-context gravity, conserve limited credits, and compound scored ideas into `LEARNING/inbox.jsonl`.

## Contents

- [Constraints](#constraints) • [Operational Modes](#operational-modes) • [Quick start](#quick-start) • [Workflow](#workflow) • [Verification](#verification)

## Constraints

1. **Human Gate & Scope**: Reading this skill or generating candidate seeds never authorizes paid execution, remote publication, or mission execution without explicit authorization.
2. **Pre-Spend Triage**: Before spending credits, check `evaluating-agent-work/scripts/usage_probe.py headroom` and `track_budget.py check`, scan `LEARNING/inbox.jsonl` and `LEARNING/missions/`, and rank candidates with `(strategic_leverage * epistemic_depth) / (cost_weight * operational_friction)` plus a falsifiable *what would this change?* check.
3. **Ambient-Context Escape & Free-Choice Sovereignty**: When authorized for unconstrained discovery, sample at least two domains outside the active repository/session context (optionally paired with arbitrary constraint phrases). Do **not** default to `PROPOSED` backlog items when given free choice—choose the question with the highest genuine epistemic value to you, and prefer **closing one cheap, local, falsifiable test** (Python/C/local MLX) over adding more unexecuted `inbox.jsonl` seeds.
4. **Post-Exploration Scoring & Capture**: Score outputs against `evaluating-agent-work` (`score_contribution.py` across `Useful Outcome`, `Learning Depth`, `Verification Rigor`, `Token Economy`, `Anti-Asch Integrity`; reject slop) and capture keepers into `LEARNING/inbox.jsonl` via `manage_backlog.py capture`.

## Operational Modes

| Mode | Canonical Template | When to Use |
| :--- | :--- | :--- |
| **Associative Discovery** | `prompts/associative-mission-discovery.md` | Cross-domain creative collision (3–5 distant domains) |
| **Forensic First-Principles** | `prompts/associative-mission-discovery-forensic.md` | Root-abstraction, representational audit, Step 0–7 forensic audit |
| **Root-Abstraction Probe** | `prompts/root-abstraction-probe.md` | *Argumentum ad absurdum* + missing primitive derivation |
| **Self-Directed Inquiry** | `prompts/self-directed-learning.md` | Full single-mission autonomous inquiry cycle when authorized |
| **Next-Mission Selection** | `prompts/select-next-mission.md` | Selecting among `PROPOSED` missions in `LEARNING/index.jsonl` |

## Quick start

```bash
python3 plugins/sanctuary-core/.apm/skills/evaluating-agent-work/scripts/usage_probe.py headroom
python3 plugins/sanctuary-core/.apm/skills/managing-sovereign-memory/scripts/manage_backlog.py list --status PROPOSED
```

## Workflow

1. **Triage & Headroom**: Run the Quick start checks before spending credits.
2. **Sample & Probe**: Escape ambient repo context when unconstrained (≥ 2 external domains + optional random constraints) using a mode from `prompts/`.
3. **Evaluate (`evaluating-agent-work`)**: Run `score_contribution.py` across the 5 anchored `0–3` dimensions.
4. **Capture Keepers (`managing-sovereign-memory`)**: Run `manage_backlog.py capture --idea "<scored idea + smallest falsifiable step>" --author <agent> --tags <tags>`.

## Verification

- `python3 plugins/sanctuary-core/.apm/skills/managing-sovereign-memory/scripts/manage_backlog.py validate`
- `python3 -m pytest tests/test_learning_index.py`
