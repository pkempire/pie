# Evidence audit — what remains after the pivots

**Scope.** Read the first-party docs, active source, result summaries, paper drafts, and
content assets across the repository.  Excludes `visual-memory/`, sales-oriented material,
generated caches/virtual environments, and vendored `external/` implementations except as
references.  This is an audit of mechanisms and evidence, not a restatement of prior claims.

**Legend:** **keep** = useful working asset; **research bet** = plausible but unproven;
**reference only** = useful comparison or demo; **archive** = historical/narrative material
that must not drive a public claim.

## The short answer

The repo's valuable idea is not a new generic memory architecture.  It is a **project-context
runtime with evidence, revision, and evaluation**:

```text
immutable files / commits / runs
  -> addressable evidence spans
  -> explicitly proposed, versioned project states
  -> task-specific context pack with citations
  -> outcome / correction log
  -> diff-scoped invalidation and regression test
```

That is a credible product substrate.  The temporal store, provenance model, repo ingestion,
and context compiler are the useful parts.  Typed KG extraction, generic write-RL, and most
small prompt-evolution results should not be positioned as research findings.

The literature makes the distinction important:

- **[Auto-Dreamer](https://arxiv.org/abs/2605.20616)** already establishes learned offline
  consolidation trained with GRPO.  "We learned a memory consolidator" is not a differentiator.
- **[Memory-R2](https://arxiv.org/abs/2605.21768)** directly addresses unfair credit assignment
  in long-horizon memory RL with local rerollouts.  Per-operation counterfactual credit is a
  useful diagnostic label, not a paper-sized novelty on its own.
- **[STALE](https://arxiv.org/abs/2605.06527)** and the July preprint
  **[A-TMA](https://arxiv.org/abs/2607.01935)** make stale-state resolution, resistance to false
  premises, and downstream policy adaptation the current hard problem.  A timestamped graph is
  insufficient; the system must adjudicate and propagate a change.
- **[Evaluating AGENTS.md](https://arxiv.org/abs/2602.11988)** supplies a sharp product opening:
  unmeasured repository context often hurts coding agents and raises cost.  It does *not* prove
  that compiled packs help; that must be evaluated on repeated tasks over the same corpus.

## What the evidence actually says

| Observation | Evidence quality | Interpretation |
|---|---:|---|
| Flat retrieval beat the old PIE cached backend on LoCoMo (58.6% vs 46.2% across 1,491 rows). | Useful negative, but harness/model-specific. | Lossy extraction/entity resolution is the bottleneck; do not lead with a generic KG. |
| Timeline synthesis was 71.7% in an older balanced LongMemEval-S run; a newer small comparison tied it with a much costlier continuity teacher at 73.3%. | Directional, LLM-judged; not an official leaderboard result. | Read-time reconstruction is worth retaining as a strong baseline/teacher, not yet a contribution. |
| GEPA consolidation improved 0.6 to 0.8. | Invalid as a finding: 5 questions, train=validation, one chunk, ~29.5h of calls. | Archive as a harness smoke, not a result. |
| `ctxpack` hybrid scored 60% vs lexical RAG 56.7% on 30 LongMemEval rows. | Directional only; triple judge but one seed. | The **amortization claim is invalid here**: all 500 benchmark questions have distinct haystacks, so no pack is reused. |
| `mempol` core/temporal/ledger tests pass. | Real engineering evidence: 30 unit tests. | The data/provenance substrate is the most mature asset; it is not proof of agent improvement. |
| Write-RL smokes had zero group variance. | Real negative evidence. | The current environment lacks persistent prior state and the trained-reader path is stubbed; it is not continual-memory RL. |

## Folder cards

| Folder | What is actually there | Verdict / next use |
|---|---|---|
| `mempol/core/` | SQLite `Artifact`, `Span`, `MemoryState`, `TraceEvent`; provenance and lexical retrieval. | **Keep.** The cleanest, tested base for an evidence-first product. |
| `mempol/temporal/` | Valid-time states, supersession, active processes, a deterministic context compiler, and worldline/date utilities. | **Keep, narrow.** Good implementation primitives; no extraction/reconciliation policy has demonstrated end-to-end benefit. |
| `mempol/ledger/` | Repo/Git ingestion, project/thread memberships, day reports, source-linked context packs. It ingested this repo (541 artifacts, 3,124 spans in saved runs). | **Highest product value.** Make it a user-correctable project-recovery tool before trying to learn from it. |
| `mempol/policies/` | Heuristic retrieval/timeline/continuity teachers. `rlm_temporal` is prompted timeline synthesis, not an RLM. | **Keep as baselines/trace generators.** Do not call them trained policies. |
| `mempol/recipes/memory_rl/` and `mempol/eval/counterfactual.py` | A reasonably clear operation replay and leave-one-out evaluator. `make_tinker_r_runner()` is `NotImplemented`; write episodes create fresh memory per focal turn. | **Reference / diagnostic tool.** Use sampled counterfactuals to label a critic only after building a genuine multi-session environment. |
| `mempol/backends/gitmem.py` | Interesting in-memory atomic commit/branch/merge substrate for contradictory project states. | **Research bet.** The strongest untested mechanism in the repo: atomic evidence bundles and branch/merge/rollback, not “git for memory” branding. Needs persistence, conflict semantics, and an eval. |
| `pie/` | Real typed graph prototype: extraction, entity resolution, temporal helpers, UI/MCP. Thresholds are heuristic; extraction/resolution dominates error. | **Reference only.** Retain for a temporal-view baseline and demo; do not spend the next quarter making it a universal memory backend. |
| `memory_providers/` | Thin adapters around memory systems. | **Keep only as integration shims.** No product/evaluation signal. |
| `benchmarks/` | Useful local LoCoMo/LongMemEval runners and adapters. Several older baselines are not exact official reproductions. | **Keep; harden.** Freeze configs, baseline protocol, seeds, source commits, costs, and raw answers before any new result. |
| `ctxpack/` | A real map/reduce pack compiler, fixed-budget RAG comparison, evolution harness, traces/dashboard. | **Keep the harness, kill the economics headline.** Build a many-tasks-per-repo evaluation before claiming compile-once value. |
| `experiments/` | Design explorations: GEPA, temporal gaps, prompt evolution, “HNet” chunking. The OpenEvolve temporal run is 95.8% on 48 training examples and has no held-out result. | **Archive results; retain reusable harness fragments.** |
| `demos/` | The stale-memory and temporal demos are clear, small educational artifacts. | **Keep for content.** Label them synthetic mechanisms, never benchmark evidence. |
| `research/papers/` and `research/wiki/` | 32 indexed notes plus ingestion/validation scripts. Strict validation currently fails all 32, chiefly because source abstracts/snapshots are absent. | **Keep the tooling; rebuild the corpus provenance.** Notes are hypotheses/indexes, not citeable literature records. |
| `research/content/` | Several strong scripts, but much of the temporal material overstates novelty and says “no smarter model fixes this.” | **Selective keep.** Reframe around conflict resolution and evidence, not "time is the missing state variable." |
| `research/videos/memory_strategy_cards/` | A coherent 5–7 minute script, sources manifest, generated voiceover, Manim render, thumbnails/frame reviews. | **Ship first.** It is the most complete public artifact and explains mechanisms instead of promising an unproven system. |
| `paper/` | `main.tex` is a polished proposal around per-op RL but has headline/result tables marked `TBD`; the handoff correctly disowns much of it. `ctxpack/DRAFT.md` is candid about non-novel parts. | **Archive `main.tex` as a proposal.** Start a new paper only after a frozen evaluation table exists. |
| `legacy/` | Useful archaeological record: it documents pivots, known missing features, and prior self-critique; many documents contradict current code. | **Archive/index.** Never use it as current status or evidence. |
| `architect/` | Planner/freshness/mining scaffolding and seeded SQLite data. Database has 58 components, 67 tags, and **zero** mined architectures/relationships. | **Defer.** It is a separate product with no data flywheel yet. |
| `scripts/`, `tools/`, `remotion/` | Useful operational scripts and older demo/product scaffolding. | **Keep only tools referenced by an active experiment/content shipment; otherwise index.** |

## The useful research bet

Do **not** test “does a temporal graph beat RAG?”  That is too broad, crowded, and likely to
fail for extractive reasons.  Test this instead:

> **Can evidence-linked state reconciliation detect an implicit change, identify the affected
> downstream claims, invalidate/branch them, and answer or abstain with a traceable state view?**

The proposed mechanism is a small, deterministic kernel around a model-proposed update:

1. extract a typed candidate claim and supporting spans;
2. locate prior claims with the same state key and *derived* downstream claims;
3. choose **supersede**, **branch as unresolved**, or **keep both**;
4. compile a query-specific evidence packet containing current/historical/transition roles;
5. require an answer citation or abstention.

The differentiator would be **provenance-constrained propagation and rollback** across project
state, not timestamps, generic KG retrieval, or a novel RL objective.  `temporal/store.py`,
`ledger/`, and the untested `gitmem.py` are raw material for this.

### Required proof before a paper

1. Reproduce strong plain-RAG/full-context baselines under one frozen harness.
2. Evaluate state resolution, false-premise rejection, and downstream policy adaptation on
   STALE; add MemConflict/LTP or an equivalent transparent conflict suite.
3. Report extraction, state-key matching, propagation, retrieval, and answering separately.
   Final answer accuracy alone hides the failure mode.
4. Include an ablation that removes propagation but retains timestamps; that distinguishes the
   actual claim from generic temporal metadata.
5. Manually audit a fixed sample of citations and conflicts.  LLM judging can be secondary,
   never the only correctness signal.

## Product worth building

**Project Continuity Ledger** — a local-first tool for a code/research repository:

- import files, Git history, run outputs, and agent traces;
- show *current working theory*, *failed attempts*, *active processes*, and exact evidence;
- produce a small, task-specific context pack that users can inspect/correct;
- invalidate affected pack sections after a diff and rerun a task suite;
- keep historical/branching hypotheses rather than silently overwriting them.

The initial product is not an autonomous assistant and does not need RL.  A good MVP answers:
“What changed since this experiment?”, “What is the strongest evidence for the current plan?”,
“Which previous attempt invalidates this?”, and “Give the next agent the minimum cited context.”

Its evaluation should be **repeated tasks over the same real repo history**, with no-context,
human `AGENTS.md`, RAG, full-context, and compiled-pack conditions.  Measure task completion,
unsupported/stale claims, user corrections, token/cost, and reuse.  This supplies the missing
amortization setting that LongMemEval does not.

## Content plan

1. **Ship `memory_strategy_cards` first.** Title: *Nine ways agents remember: a systems map.*
   Keep the card taxonomy; source-check each numerical claim; say each card solves a different
   failure mode.
2. Follow with **“A retrieved memory can be correct and still unsafe.”** Use the stale-memory
   demo, then explain state resolution, false premises, and propagation with STALE.  This is
   better than a broad “time is missing” claim.
3. Do not publish the sleep-consolidation/GEPA build video as a success story.  It can become a
   postmortem about why n=5 prompt optimization is not evidence.

## Concrete engineering issues found

- Fixed locally: `mempol/backends/pie_kg.py` used `Path` without importing it; the focused tests
  and full 30-test suite pass after the import.
- `benchmarks/locomo/baselines.py` currently calls `json.loads` without importing `json`
  (Ruff `F821`).  Fix before running its decomposition route.
- The current PIE speaker guard prevents one merge but still performs name-only lookup.  It can
  create a new duplicate entity for each later mention of a same-named second speaker.  Make
  entity identity a composite key (at least normalized name + speaker/owner) and add a regression
  test before treating the recent n=12 smoke as a benchmark result.
- The write-RL environment resets to a fresh backend for each focal turn and has an empty
  `existing_entities_summary` path.  It cannot learn retention, update, or deduplication over a
  lived history.  Build persistent multi-session episodes before another training run.
- Do not interpret `ctxpack` cache files as amortized compilation in LongMemEval-S: the cache key
  is effectively unique per question/history.

## Stop / start list

**Stop:** new memory names, generic KG upgrades, per-turn write-RL experiments, tiny prompt
evolution, ranking systems by one LLM judge, and any claim based on legacy docs.

**Start:** a result registry; a real repeated-repo task suite; deterministic state/conflict
diagnostics; user-visible provenance/correction; one full end-to-end ledger demo; and a
multi-seed, paired evaluation before an architecture pivot.

## Verification performed in this audit

- `python3 -m pytest tests -q` — **30 passed**.
- `python3 -m compileall -q mempol pie ctxpack benchmarks architect scripts tools memory_providers` — passed.
- `python3 research/scripts/validate.py --strict` — **32 notes, 37 hard failures**, so the wiki's
  current provenance claim is not accepted here.
- Inspected stored result summaries and the implementations that produce the key figures; result
  numbers above are classified by the actual split, sample size, and protocol rather than their
  folder name.
