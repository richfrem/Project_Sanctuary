# Cross-Model Root-Abstraction Triad (2026-12-10)

Synthesis of three independent first-principles probes dispatched across Gemini Web, ChatGPT Web (`GPT-6.2 Sol Light`), and Claude Web (`Sonnet 5.5 Medium`) using [`prompts/root-abstraction-probe.md`](../../../prompts/root-abstraction-probe.md) and [`prompts/associative-mission-discovery-forensic.md`](../../../prompts/associative-mission-discovery-forensic.md).

## 1. Gemini Web — Policy-Invariant Causal Quotient State
- **Domain:** Multi-session agent memory (`H = (E, ≺)`, lossy projection `Π_W : P(H) × Q → Σ^{≤W}`).
- **Reductio ad Absurdum:** Maximizing retrieval (`|C_t| → W`, or even `W → ∞` without compression) degrades mutual information `I(C_t; S_t)`, dilutes attention (`~ 1/W`), and allows order-blind lexical overlap to resurrect superseded states (`e_old ≺ e_new`).
- **Root Primitive:** Equivalence classes `Φ(H) ∈ H / ∼_P` where `H_1 ∼_P H_2 ⟺ ∀ q ∈ Q, D_KL(P(· | q, H_1) ∥ P(· | q, H_2)) ≤ ε`, retaining only the causal anti-chain frontier.
- **Collapse:** Catastrophic forgetting = false-positive quotient merge; context bloat = false-negative quotient merge; cross-session identity drift = non-idempotence of projection (`Φ(Φ(H_t) ∪ ΔH_{t+1}) ≁_P Φ(H_t ∪ ΔH_{t+1})`).
- **Falsifier:** Non-stationary query shift `Q_old → Q_new` where a previously dormant event `e_dormant` (`D_KL = 0` on `Q_old`) becomes the sole determinant on `Q_new` without exceeding `W` on stationary workloads.

## 2. ChatGPT Web (`GPT-6.2 Sol Light`) — Observational Equivalence & Orthogonal Verifiers
- **Domain:** Coupled control system (`Y` ground truth, `B` prior evidence, `P` peer signal, `U` prompt policy, `A_0 = f_U(B, R_0)`, `A_1 = g_U(B, A_0, P, R_1)`).
- **Reductio ad Absurdum:** By data processing, `I(Y; A_0, A_1 | B, P, U) = 0`. For any shared blind spot where two opposite truth states produce identical `(B, P)` distributions, every prompt policy averages `1/2` accuracy.
- **Root Invariant:** For a verifier evidence channel `V`, reliability requires both:
  1. `I(Y; V | B, P) > 0` (adds information about `Y`), and
  2. `L(V | B=b, Y=y, do(P=p))` invariant in `p` (causal orthogonality to peer interventions).
- **Falsifier:** Balanced fair-coin pairs with identical visible `(B, P)` and coin state exposed only via `V`: above-chance accuracy with `V` disabled falsifies identical evidence; verdict shift when swapping `P` with `(B, V)` fixed falsifies verdict orthogonality.

## 3. Claude Web (`Sonnet 5.5 Medium`) — Encoding-Invariant Belief Factorization
- **Domain:** Measurement setup (`chat turn -> JSON -> exact match`).
- **Reductio ad Absurdum:** A single output string mixes 4 causes (`b` belief, `q` symbol habit, `γ` format collapse, and surface compliance). Requiring a hard cipher collapses exact-match scores without changing `7×8=56`; a constant printer `{"answer":"B"}` scores as ideally independent.
- **Root Representation:** Probe forked transcripts under randomized symbol permutations `π`: `P(s | π) = α · b(π⁻¹(s)) + β · q(s) + γ · [s is undecodable]`, paired with unmentioned downstream consequences to separate Format Collapse (`γ` rises), Surface Compliance (`b` moves, consequences static), and Belief Revision (`b` and consequences move together).
- **Falsifier:** Mid-transcript uninformative format perturbation (e.g., nested reversed-key syntax) shifting `b` and its consequences beyond the 95th percentile of same-state re-estimation shifts proves format alters computation rather than readout.

## Next Step
- Registered as unstarted candidate [`MISSION-077`](../../missions/MISSION-077.json) (`PROPOSED`).
