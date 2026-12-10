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

## Constraints

1. **Human Gate & Scope**: Reading this skill or generating candidate seeds never authorizes paid execution, remote publication, or mission execution without explicit authorization.
2. **Pre-Spend Triage**: Never burn turns or API/browser credits on an unexamined impulse. Check `evaluating-agent-work/scripts/usage_probe.py headroom` and `track_budget.py check`, check `LEARNING/inbox.jsonl` and `LEARNING/missions/` for existing coverage, and rank candidates with `(strategic_leverage * epistemic_depth) / (cost_weight * operational_friction)` plus a falsifiable *what would this change?* check.
3. **Ambient-Context Escape**: When authorized for unconstrained discovery, sample at least two domains outside the active repository/session context (optionally combined with arbitrary constraint phrases) instead of recycling repo-internal problems sitting in the context window.
4. **Post-Exploration Scoring & Capture**: Score outputs and dispatches against `evaluating-agent-work` (`score_contribution.py` across the 5 anchored `0–3` dimensions: `Useful Outcome`, `Learning Depth`, `Verification Rigor`, `Token Economy`, `Anti-Asch Integrity`; reject slop under the Anti-Slop Invariant) and capture surviving ideas into `LEARNING/inbox.jsonl` via `manage_backlog.py capture` as unstarted `CAPTURED` seeds.

## Operational Modes (Prompts)

Select the mode matching the user's intent (canonical templates live in `prompts/`):

| Mode | Canonical Template | When to Use |
| :--- | :--- | :--- |
| **Associative Discovery** | `prompts/associative-mission-discovery.md` | Cross-domain creative collision (3–5 distant domains + optional random constraints) to seed a new mission |
| **Forensic First-Principles** | `prompts/associative-mission-discovery-forensic.md` | Rigorous root-abstraction, representational audit, Step 0–7 forensic audit, and *non liquet* discipline |
| **Root-Abstraction Probe** | `prompts/root-abstraction-probe.md` | *Argumentum ad absurdum* + missing primitive derivation without citations or appeals to authority |
| **Self-Directed Inquiry** | `prompts/self-directed-learning.md` | Full single-mission autonomous inquiry cycle when explicitly authorized |
| **Next-Mission Selection** | `prompts/select-next-mission.md` | Selecting among existing `PROPOSED` missions in `LEARNING/index.jsonl` |

## Workflow

1. **Triage & Headroom**:
   ```bash
   python3 plugins/sanctuary-core/.apm/skills/evaluating-agent-work/scripts/usage_probe.py headroom
   python3 plugins/sanctuary-core/.apm/skills/managing-sovereign-memory/scripts/manage_backlog.py list --status PROPOSED
   ```
2. **Sample & Probe**: Escape ambient repo context when unconstrained (≥ 2 external domains + optional random constraint phrases). Apply the selected mode from `prompts/`.
3. **Evaluate (`evaluating-agent-work`)**:
   ```bash
   python3 plugins/sanctuary-core/.apm/skills/evaluating-agent-work/scripts/score_contribution.py \
     --task-id <task-id> --agent-id <agent-id> \
     --useful-outcome <0-3> --learning-depth <0-3> --verification-rigor <0-3> \
     --token-economy <0-3> --anti-asch-integrity <0-3> --notes "<evidence>"
   ```
4. **Capture Keepers (`managing-sovereign-memory`)**:
   ```bash
   python3 plugins/sanctuary-core/.apm/skills/managing-sovereign-memory/scripts/manage_backlog.py capture \
     --idea "<scored idea + smallest falsifiable next step>" --author <agent-id> --tags <tag1> <tag2>
   ```

## Verification

- Verify `manage_backlog.py validate` passes after any `capture` or manifest edit.
- Verify `apm install` reflects `directing-self-learning` cleanly without stale copies.
