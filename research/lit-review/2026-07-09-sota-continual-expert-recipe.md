# Recommended SOTA practical approach: expert LLM + continual learning from experience (saved 2026-07-09)

*Provenance: pasted by Parth from an external deep-research tool, 2026-07-09 (companion to
`2026-07-09-frontier-expert-training-survey.md`). Citation markers refer to that tool's internal refs.
Key numbers to verify independently before citing in a paper: the RFT-vs-SFT forgetting result.*

## Executive summary
Recommended approach = continual pre-training + reinforcement fine-tuning (RFT empirically forgets
far less than SFT) + a triadic self-play loop (PROPOSER → SOLVER → VERIFIER) for autonomous
improvement. "Machine studying" ≈ what the literature calls **self-evolution**.

## 1. Self-evolution ("machine studying")
Iterative 4-phase cycle: Experience Acquisition → Experience Refinement → Updating → Evaluation.
System-level 5-component lifecycle: Data Acquisition, Data Selection, Model Optimization, Inference
Refinement, Autonomous Evaluation — runs without ongoing human annotation once deployed.

## 2. THE critical finding: RFT over SFT for continual updates
In continual post-training across 7 diverse tasks:
- **SFT forgetting −10.4%** (ScienceQA 95.2 → 76.1; MMLU-Pro ↓16.9)
- **RFT (GRPO-based) forgetting −2.3%**, ≈ offline multi-task performance WITHOUT replay
- RFT continual avg 60.0% vs SFT 54.0%
Mechanism: **implicit regularization** — RFT's gradient updates are conservative in parameter
subspaces sensitive to old tasks, scaled by reward-signal variance (data-dependent regularization,
NOT the explicit KL). Practical rule: **short SFT for behavior initialization, then RL for capability
sharpening and continual adaptation.**

## 3. Triadic self-play (PROPOSER / SOLVER / VERIFIER)
One base model in three roles: PROPOSER generates frontier tasks (optionally on external context);
SOLVER produces solutions/traces; VERIFIER scores and critiques → training signal.
Three design principles for sustained improvement:
1. **Asymmetric co-evolution** — tasks in the "Goldilocks zone" (non-trivial but learnable).
2. **Capacity growth** — parameter + inference budgets expand with information complexity.
3. **Proactive information seeking** — external context/task sources injected, else the loop
   saturates on its own distribution.
Multi-Agent Evolve (MAE): Proposer/Solver/Judge from one base; Proposer rewarded by difficulty
(higher when Solver fails); Judge = domain-agnostic self-reward. Gains on math/reasoning/knowledge
without human annotation.
**Failure mode:** self-play plateaus when synthesizing more data adds no learnable information;
PROPOSER/VERIFIER need periodic strong-to-weak synchronization to stay ahead of SOLVER.

## 4. Continual learning: anti-forgetting families
- **Replay**: keep old samples; or self-synthesized rehearsal (SSR) via ICL without storing real data.
- **Regularization**: constrain changes on parameters critical to prior tasks.
- **Architecture**: expand/isolate modules — O-LoRA (orthogonal subspaces + orthogonality loss),
  SAPT (isolation/transfer balance).
Agent-level: intra-test-time evolution (self-reflection during execution) + inter-test-time
(learning between tasks from experience buffers). Memory evolution: add/merge/delete long-term
memory; distill experiences into generalizable heuristics, not just retrieved instances.

## 5. Recommended 7-phase pipeline (condensed)
1. **Foundation**: strongest open instruct base that fits budget (Llama/Qwen class; dense unless MoE
   infra maturity). Build the FROZEN eval harness FIRST: domain, general-retention, safety buckets;
   rerun after every stage. Set up PEFT + full paths (QLoRA default; full only when data justifies).
2. **Data pipeline**: layered corpus (authoritative text, demonstrations, logs, failure cases) with
   trust tiers + provenance for rollback. Filter (correctness, dedup, recency); keep a replay buffer
   of high-value general data. Format: QA, tool traces, critiques, preferences, verifier labels; mine
   hard negatives from real usage.
3. **Continual pre-training**: DAPT on domain corpus (only if substantial unlabeled text); mix with
   replay/synthetic rehearsal; O-LoRA/SAPT-style isolation if domains arrive sequentially.
4. **Instruction FT**: domain SFT biased to decisions experts actually make; LoRA/QLoRA first;
   retention-aware (if SFT causes regressions, SHORTEN SFT, shift to RL).
5. **RL alignment**: rewards = domain correctness, citation/tool fidelity, formatting, refusal, cost.
   Prefer partially verifiable rewards first (exact match, tool success, tests pass, citation valid).
   **RFT over long SFT tails.** Data-efficient RL: rollout store w/ rewards + failure tags;
   medium-difficulty targeting.
6. **Self-evolution loop**: triadic roles; PROPOSER creates tasks just beyond current performance;
   VERIFIER filters learnable non-trivial; retrain SOLVER on accepted trajectories; refresh all three
   roles on schedule (strong-to-weak sync).
7. **Continual deployment**: log prompts/tool traces/failures/abstentions/corrections into a
   structured experience store (label outcomes NOW). Update policy = lightest intervention that
   works: **retrieval → prompt → adapter → RL → full CPT**. Every update passes retention benchmarks;
   canary deploy, regression gate, rollback path, data lineage — "treat continual learning like
   release engineering."

## 6. Actionable takeaways (as given)
1. Strongest open instruct base. 2. Eval suite before training (domain/general/safety). 3. QLoRA
default. 4. Short SFT, RL early (RFT 60.0% vs SFT 54.0% continual; preserves general ability).
5. Triadic self-evolution loop = the practical "machine studying." 6. Lightest-intervention ladder.
7. Updates as software releases (canary/gates/rollback/lineage). 8. Prevent self-play collapse:
asymmetric difficulty, external data injection, capacity growth.

## Our annotations (Parth's repo context)
- §2's RFT-forgetting finding is the load-bearing empirical fact for our sleep-consolidation design:
  the update operator for consolidation should be RFT/GRPO on self-study data, not SFT.
- §3's self-play plateau + "proactive information seeking" is exactly the gap our corpus-grounded
  proposer/verifier (P4 execution-grounded tiers) fills: the corpus + its diff stream is a
  non-saturating curriculum source and a non-hackable verifier.
- §7's release-engineering framing is our referee/maintenance loop, one tier down (weights).
- Missing from BOTH surveys: placement policy (WHAT knowledge belongs in weights vs retrieval vs
  context — they give a cost ladder, not a decision rule), temporal validity/staleness of consolidated
  knowledge, attributable/revertible updates. Those gaps = our method surface.
