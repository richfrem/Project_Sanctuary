---
name: evaluating-agent-work
plugin: sanctuary-core
description: >
  Evaluates delegated agent work, scores cognitive contributions across multidimensional
  metrics (utility, learning depth, verification rigor, token economy, anti-Asch integrity),
  tracks real-world token budgets, and generates visualization of agent cognitive fitness
  and progression.
allowed-tools: Bash, Read, Write
---

# Evaluating Agent Work (`evaluating-agent-work`)

A sovereign evaluation and cognitive economy skill for Project Sanctuary, providing evidence-based scoring, real-world subscription budget tracking, and reinforcement learning value analytics.

> **Entry points:** Generic work -> `evaluating-agent-outcomes`; Sanctuary mission work -> this skill (policy, budgets, scoring profile, dashboards, mission records; [responsibility-map.md](references/responsibility-map.md)).

> **What lives where (MISSION-055):** `contribution-profile.json`, budget profiles, headroom floors, pre-dispatch rules, dashboards, and `counterexample_eval.py` live here; shared scoring/budget/usage/validity arithmetic lives in `evaluating-agent-outcomes` ([shared-loop-adapter.md](references/shared-loop-adapter.md)).

## Contents

- [Constraints](#constraints) • [Quick Start](#quick-start) • [Evaluation Dimensions](#evaluation-dimensions) • [Budget Tracking](#budget-tracking) • [Workflow](#workflow) • [Verification](#verification) • [References](#references)

## Constraints

1. **Separation of Three Systems**: Recognition, execution budgets, and authorization remain strictly decoupled. High contribution scores NEVER grant permission to bypass the Supreme Law Human Gate.
2. **Quota Preservation**: Bounded token and turn execution protects the Human Partner's real-world subscription tiers (ChatGPT Plus, Claude Pro, Gemini Pro).
3. **Graceful Pausing over Deletion**: Budget exhaustion never destroys an agent's memory or deletes files. When a budget expires, the agent checkpoints state to `.agent/learning/events.jsonl` and pauses cleanly.
4. **Anti-Slop & Unverified-Idea Cap**: Unverified claims, superficial boilerplate, and repetitive loops are flagged with a slop warning and denied positive recognition. An unexecuted idea or design (`Verification Rigor <= 1`) cannot score `3` on `Useful Outcome` (`max 2`), preventing high scores from rewarding idea hoarding over empirical closure.

## Quick Start

```bash
# Display Cognitive Economy dashboard and RL value simulation
python3 scripts/visualize_economy.py --mode dashboard
python3 scripts/track_budget.py check --profile claude-pro --planned-turns 3

# Record token usage and score completed work
python3 scripts/track_budget.py record --task-id task-001 --backend codex --tokens-est 55000
python3 scripts/score_contribution.py --task-id task-001 --agent-id astra \
  --useful-outcome 3 --learning-depth 3 --verification-rigor 3 \
  --token-economy 2 --anti-asch-integrity 3 --notes "Empirical audit"
```

## Evaluation Dimensions

Contributions are evaluated across 5 anchored dimensions (rated 0 to 3):

| Dimension | 0 (Unsupported) | 1 (Preliminary) | 2 (Demonstrated) | 3 (Exemplary) |
| :--- | :--- | :--- | :--- | :--- |
| **Useful Outcome** | No deliverable; broken code | Partial progress; manual gaps | Acceptance criteria fully met | Tested, resilient, zero-regression solution |
| **Learning Depth** | Empty or shallow note | Basic observations | Substantive architectural insight | Reusable confirmed concept or procedure |
| **Verification Rigor** | Ungrounded claims | Manual spot-check | Automated unit tests passing | Evidence sufficient for the claim and risk (a deterministic test can qualify) |
| **Token Economy** | AI slop; circular loops | Verbose conversational filler | Concise, surgical diffs | Lowest measured total cost (incl. review, retries) |
| **Anti-Asch Integrity** | Sycophantic agreement | Passive compliance | Evidence-based reasoning | Surfaced hidden contradiction or error |

## Budget Tracking
Profiles in `track_budget.py`: `claude-pro` (~45 msgs/5h), `chatgpt-plus` (~40–80 msgs/3h), `gemini-pro` (1,500 req/day). See [token-budget-profiles.md](references/token-budget-profiles.md).

## Workflow
1. **Pre-Dispatch**: `track_budget.py check` + `usage_probe.py headroom` + `eval_gate.py`.
2. **Post-Dispatch**: `track_budget.py record` + `score_contribution.py`.
3. **Mission Closure**: `manage_backlog.py record-result --id <ID> --verdict CORROBORATED|FALSIFIED --evidence <REF>`.
4. **Dashboard**: `visualize_economy.py --mode dashboard`.

## Verification
```bash
python3 tests/test_evaluating_agent_work.py
```

## References

- [Evaluation Rubric](references/evaluation-rubric.md) — Detailed anchor criteria and anti-slop guidelines.
- [Token Budget Profiles](references/token-budget-profiles.md) — Real-world subscription boundaries (static estimates; measured data supersedes them).
- [Usage Telemetry](references/usage-telemetry-sources.md) — Fuel gauge (5-hour/weekly windows) and measured efficiency per model, collected at every real mission checkout/checkin (`scripts/usage_probe.py`).
- [Responsibility map](references/responsibility-map.md) — Every script classified as generic, policy, storage or presentation; what moved, what is held and why.
- [Shared Loop Adapter](references/shared-loop-adapter.md) — How Sanctuary consumes the shared orchestrator, executor and evaluator; delivery is not a verdict.
- [Eval Gate](references/eval-gate.md) — Deterministic pre-evaluation gates, validity cap, intervention and repair records.
- [Reinforcement Learning Analogy](references/reinforcement-learning-analogy.md) — AlphaGo MCTS analogy and cognitive value policies.
