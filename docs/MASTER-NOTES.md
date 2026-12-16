# Master running notes — the substance of this repo

*Living synthesis, started 2026-07-06. Built from reading the actual CODE across every subfolder
(4 parallel ingestion passes), not the docs. Grouped: methods · problems · literature · applications
· experiment ideas. Grounded in file paths + real mechanisms. Update this as work continues; supersede
lines, don't append duplicates.*

## The through-line (what the code is actually building)
Across PIE, mempol, and the temporal/ledger layer, the code implements one thing: **learned,
temporally-aware memory with cheap credit assignment.** Three real, working mechanisms carry it — a
learned clock for staleness (PIE survival functions), a learned write policy graded by a per-op
counterfactual made affordable by an amortized critic (mempol), and a validity-native store that
reconstructs "what was true at T" as a query, not a snapshot (temporal). The rest is substrate,
baselines, and products around those.

---

## A. METHODS (the real mechanisms, with novelty vs. the frontier)

**A1. Survival-function staleness clock** — `pie/core/temporal.py`. *The buried standout.*
`survival(entity, t) = P(no state transition yet)`, built from **empirical survival tables**
(no Weibull/exponential assumption) normalized to *entity-relative* time `k = silence/mean_interval`,
with a 3-tier fallback (entity → type → global "universal curve"). Everything derives: `alive()`,
`expected_next()` (median remaining life via binary search), `anomaly()` (timing surprise),
`classify()` (active/dormant/fading/dead). **Novelty:** survival analysis applied to knowledge-entity
staleness is not in any 2026 memory system I've reviewed; it is *literally the agent clock* (temporal
awareness) the field says is missing — computed from learned rhythms, not a prompt timestamp.

**A2. Per-op counterfactual write reward + amortized critic** — `mempol/eval/counterfactual.py`,
`scripts/critic_counterfactual_smoke.py`. For each mutating write op, `_replay()` faithfully
reconstructs the trajectory from `ops_log` minus op_i and diffs the judge score → per-op credit.
Cost is `(K_mut+1)×Q`; the **critic** trains on ~8 exact deltas over *free* features (query-op sim,
retrieval uniqueness, evidence membership, supersession depth) to predict the rest (r≈0.71),
breaking the barrier. **Novelty:** per-op counterfactual itself got published (HiMPO/Memory-R2/Rosetta,
mid-2026) — but all pay replay cost; **the amortized critic is verified-open.** [[project-assets]]

**A3. Temporal validity as a query predicate** — `mempol/temporal/store.py`. `current_states(at=T)`
answers "what was true at T" via SQL range predicates (`valid_from ≤ T < valid_until AND status=active`);
`apply_transition()` marks superseded states and chains `supersedes_state_ids`. **The database is the
timeline** — time-travel without pre-computed snapshots. Read-side twin: `policies/rlm_temporal.py`
reconstructs a dated timeline before answering. **Novelty:** bi-temporal stores exist (Zep); the
*supersession-chain + as-of-T-as-query* framing is clean and underused.

**A4. Write decisions as learnable actions** — `mempol/recipes/memory_rl/write_tools.py`. Ops =
{create/update/merge/add_relation/mark_contradiction/forget}; the policy **must** `lookup_entity`
before `create` — there is **no hardcoded dedup resolver**, so the similarity threshold + when-to-merge
is learned end-to-end by GRPO, graded by downstream QA. **Novelty:** contrast Mem0's fixed
ADD/UPDATE/DELETE LLM-judge and PIE's 3-tier resolver — here resolution is *learned*.

**A5. Hard budget as structure, not cost** — `reader_overlap.py:56-88`. `k_max=12` eviction by
importance *before* scoring makes "store everything" impossible; converts memory into a budgeted-OS
optimization the policy can't brute-force around.

**A6. Learned consolidation via GEPA** — `mempol/dspy_consolidator/` + `scripts/run_gepa_consolidator.py`.
A one-call DSPy `ConsolidateSignature`; GEPA rewrites its docstring/prompt against a metric =
*retrieval-QA success under the consolidated memories* (not generation quality). **Novelty:** GEPA×memory
is verified-open. Current result is n=5 overfit — unproven. [[project-assets]]

**A7. Action selection (the clock → behavior)** — `mempol/temporal/context.py` `_choose_action()`:
interrupt (deadline passed) / replan (expected passed) / refresh (no evidence) / answer. Heuristic
defaults, **GEPA-learnable**. This is where A1's staleness clock would drive proactivity.

**A8. Supporting substrate** — `mempol/core/` (domain-light Artifact/Span/MemoryState/TraceEvent +
lexical-first retrieval, no embeddings required); PIE hybrid retrieval (BM25+dense+RRF+temporal-boost+
1-hop graph, broad-mode query decomposition into 12 sub-queries); dynamics model
(`pie/core/dynamics.py`, Dreamer/MuZero-style next-transition prediction); procedural memory
(`pie/analysis/procedural_memory.py`, n-grams of transition types = behavioral patterns).

---

## B. PROBLEMS (what these methods attack)

- **The agent has no clock** (temporal awareness) → A1 survival staleness, A3 validity, A7 action. Core.
- **Credit assignment for what to remember** → A2 counterfactual + critic, A4 learnable ops.
- **Memory calcifies / can't revise when the world changes** (continual-learning revision) → A3
  supersession chains + A1 staleness are the pieces; the *revision policy* is unbuilt. [[project-thesis]]
- **Extraction is lossy / merges distinct entities** → A4 learned dedup; PIE strict speaker attribution
  (Caroline's ≠ Melanie's, `benchmarks/locomo/baselines.py`) prevents the peer-conversation merge failure.
- **Consolidation is hand-coded** → A6 GEPA-learned.
- **Recall ≠ competence** (studying) → GEPA consolidation + the Cartridges direction. [[memory-field-map]]
- **Benchmarks are broken/expensive** → shared-world-model 200× speedup (`benchmarks/parallel_runner.py`);
  deterministic metrics preferred (TicToc, our `demos/`).

## C. LITERATURE (map methods ↔ papers; full wiki in `research/papers/`)
- Credit/RL: Memory-R1, Mem-α, HiMPO 2606.16285, Memory-R2 2605.21768, Rosetta, DeltaMem; GRPO 2402.03300; COMA (per-op lineage). ↔ A2/A4.
- Temporal: TicToc 2510.23853, Real-Time Deadlines 2601.13206, Zep 2501.13956, Peike Li "three clocks", Tan-Tan-Soatto "Can LLMs Perceive Time?". ↔ A1/A3/A7.
- Consolidation/studying: GEPA 2507.19457, Auto-Dreamer, Cartridges 2506.06266, on-policy distillation (TML), Machine Studying (Jacob Li). ↔ A6, experiments.
- Read-side: RLM 2512.24601, Search-R1 2503.09516, GraphRAG 2404.16130, Generative Agents 2304.03442, MemGPT 2310.08560, A-Mem 2502.12110. ↔ A8, the map.
- Eval: LoCoMo (audited, discredited), LongMemEval (gamed), STALE (vendors 5–8%), HaluMem, BEAM, StudyBench, MemoryAgentBench. Avoid LoCoMo/LongMemEval as primary.

## D. APPLICATIONS / PRODUCTS / CONTENT
- **Architect** (`architect/`) — live component KG + **MCP-Zero active discovery** (wish→retrieve→live-search→ingest→re-retrieve; unmatched wishes = product signal), **two-stage critic** (cheap prompt $0.001 / deep tool-using $0.05), planner loop, freshness decay (`importance·e^(−Δt/30d)`), pattern mining (algorithm ready, awaits data). Genuinely working; the discovery+critic ideas are under-documented.
- **Footnote** (`scripts/footnote/`) — 10-stage GEPA-optimizable video-overlay pipeline; orchestrator + typed artifacts done, stages partly stub.
- **Sales** (`sales/`) — Markov process-mining + what-if deal simulation, Flask MVP. Standalone.
- **BigBrother** (`visual-memory/`) — hackathon: semantic-then-spatial 4D video understanding. Standalone.
- **Content/artifacts** — field map (grid `memory-map.html` + scatter `memory-map-scatter.html` + systems `memory-map-companies.html`), blog "The Shape of Memory", operator buyer's guide, demos 01 (stale-memory) / 02 (TicToc time-as-state). Voice = Distill/researcher. [[project-current-bet]]

## E. EXPERIMENT IDEAS (grounded in what exists; ranked)
1. **Resurrect the survival clock as the temporal-awareness method.** A1 already computes learned
   staleness; wire it as the freshness signal for the TicToc decision (demo 02) — a *learned* clock vs
   raw timestamps. Directly tests "information ≠ awareness" with our own novel primitive. Cheapest, most
   differentiated, on the active bet.
2. **Amortized critic at scale (A2) on Qwen3 via Tinker.** Verified-open; r=0.71 seed exists; warm-start
   from `runs/sft_warmup.jsonl`. Position vs HiMPO/Memory-R2 ("we make per-op credit affordable").
3. **Revisable consolidation** — combine A3 supersession + A6 GEPA + Cartridges: a consolidated artifact
   that can be *superseded* when facts change. The continual-learning revision gap. [[project-thesis]]
4. **Survival-gated consolidation** — use A1 to decide *what to consolidate/forget* (staleness as the
   selection signal) — ties A1↔A6↔A5.
5. **StudyBench / self-study on our own ledger** — A6 + Cartridges on `mempol/ledger/` repo data.
Benchmarks to target: TicToc, STALE (5–8% headroom), StudyBench, HaluMem. Not LoCoMo/LongMemEval as primary.

## F. Asset reality (pointer)
Real-and-ran vs dead is in [[project-assets]]. Newly surfaced as *real and undervalued*: the survival-
function clock (A1), the learnable-dedup ops (A4), temporal-as-query (A3), architect discovery+critic.
Newly confirmed *dead/overfit*: write-RL smokes (zero signal), GEPA 0.6→0.8 (n=5), PIE-KG as SOTA backend.

## G. Update 2026-07-09 (P1 lands · self-improvement loops falsified · survey-table intake)
- **Ceiling row landed (P1.1):** full-context oracle **73.3%** on the paired 30 (LME-S, 4k, gpt-5-mini, triple-judge). Ladder: Mastra-replica 26.7% (prompts-transplant) / 30% (full-pipeline, full-credit) < pack 40.0 < RAG 56.7 < hybrid 60.0 < oracle 73.3 → RAG = 77% of ceiling, hybrid = 82%, pack = 55%. Pack's 0% on temporal-reasoning + assistant-side is the clock thesis showing up inside our own compiler (map/reduce loses time-ordering).
- **Both self-improvement loop styles falsified at n=12/12, single seed** (`ctxpack/results/lme_writer`, `lme_rules`): whole-prompt writer mutation → held-out 66.7→25→0→33→25, never beats iter 0; gated rule accretion → train +25pp at iter 1 (admits R1-R2 atomicity/no-inference, rejects all 7 later proposals) while held-out decays 58.3→50→41.7 monotonically. Gated admission prevents collapse but nothing generalizes at this n. Confirms C4: below ~n=100 paired, "self-evolution" is noise-fitting. Statistical admission (McNemar on paired samples) before any evolution headline.
- **Survey-table intake (2026-07-09):** a 7-hypothesis "breakthrough" list (unified loops / MoE experts / self-evolving RL / sleep consolidation / cross-trajectory abstraction / latent memory / multi-agent memory) mapped onto the program, not pivoted to. Rows 1/3/4/5 = P1–P4 with our receipts; row 6 (cache tier) = real white space → Cartridges-on-ledger queued after P4 v0; row 2 → P4's per-corpus adapters are the deployable MoE simplification (routing free; novelty-triggered growth = continual chapter; adapter composition = CONTRACT property 7); row 7 deferred (multi-writer provenance harvested as ledger constraint). The table's blind spots = the referee and the clock — the two moats. Spec of "learns from experience" = `docs/CONTRACT.md`.
- Verify item: `mempol/ledger/` shows schema but no populated .db in the 07-09 checkout — the "541 artifacts ingested" state may be cleaned or elsewhere; re-ingest before relying on it.

## I. Update 2026-08-04 — frontier sync, content v2, memory-lab demo
- **The field shipped our theses**: OpenAI "Dreaming" (June 2026) = background consolidation with
  time-aware memory rewriting as the headline feature. No lab ships weight-level per-user learning
  (verified by absence). Google Nested Learning/Hope (NeurIPS 2025) = the architecture-level CL bet.
  Differentiators sharpen to: learned consolidation, learned clock, per-op credit. Full sync +
  Rosetta table (our terms ↔ canonical CL/CoALA/survey vocabulary):
  `research/lit-review/2026-08-04-frontier-sync-and-grounding.md`.
- **Anchor paper found**: arXiv:2607.07847 "When Does Continual Learning Require Learning?" — one
  protocol over GEPA/ACE/SFT/SDFT/GRPO/SDPO/Cartridges/TTT; conclusion = different change types
  need different tiers = our placement law with independent receipts. Build against it.
- **Eval-honesty is now literature**: MemDelta 2606.29914 (embedder swap = 6.2pp), Veracium
  2607.21962 (ranking inverts with horizon), InMind 2607.24368 (implicit-association blind spot,
  84%→≤14.4%), MEMPROBE 2606.24595 (memoryless floor saturates tasks), Manufactured Confidence
  2606.29279 (extraction upgrades hedges to facts). Our house rules are now citable.
- **New demo 03 (memory-lab)**: `demos/03-memory-lab/memory_lab.ipynb` — 6 approaches × 14
  questions × 6 types, one corpus, deterministic scorer, token ledger, accuracy-vs-cost chart;
  ran end-to-end (~$0.05). Extraction 0/4 on as-of-past *in principle*; timeline replay 4/4;
  studied cheatsheet competes on all types at max read cost. Illustrative n=14, says so.
- **Content v2**: `research/content/video-v2-blueprint.md` — 35–45-min memory+CL cut, 4 acts,
  L0–L9 concept ladder, 12 paper-on-screen segments, verified OSS run-it-yourself table
  (via GitHub API), buyer's-guide value implicit per-method. FILMING.md points to it; v1 script
  remains the 20-min fallback.

## H. Reclassification 2026-07-09 — the two big "negative results" were broken setups
- **PIE 46.2% was an invalid test.** Code-read found: `pie_provider.py` ingested every entity with `timestamp=0` (temporal machinery unplugged), `hybrid_retriever.py:210` called nonexistent `gpt-5.4` (silent fallback killed decomposition), extraction merged entities across speakers, `now` never reached retrieval/context. Fixed: session-date parsing, model name, speaker guard + speaker preservation. Post-fix smoke (n=12, fresh ingest, `--cache-dir none`): 8/12 overall, 5/7 temporal; both failures are duration-arithmetic = the still-unwired `now`. Next: wire `now` through `_retrieve_entities_for_question` + `_compile_temporal_context`, add graph expansion to pie_temporal, then n=100.
- **write-RL zero-signal was a starved env, not idea death.** Policy saw no prior turns, `existing_entities_summary=""` hardcoded (write_env.py:384 — dedup impossible → noop optimal), battery hidden; cost 0.001/op swamped judge-quantized deltas; cf guards failed silently. Fixed: cost→0.0001, noop-only→−0.02 (env pre-filters to write-demanding turns), loud guard warnings. The real build: populate entity summaries + prior turns in datum construction. Signal bar: std_reward>0.01, ≥3/5 datums with group variance.
