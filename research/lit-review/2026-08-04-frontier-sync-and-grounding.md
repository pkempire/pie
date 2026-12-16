# Frontier sync & vocabulary grounding — 2026-08-04

*Purpose: (1) ground our program's home-grown vocabulary in the field's canonical/industry
definitions so all public content can speak both languages; (2) sync the frontier as of Aug 2026 —
new papers (Jun–Aug), shipped products, benchmark landscape; (3) feed the video-v2 blueprint
(`research/content/video-v2-blueprint.md`) and the memory-lab notebook (`demos/03-memory-lab/`).
Verification: [V] = fetched/verified this session, [R] = reported by secondary sources only,
[K] = settled canonical citation. Sourced via two parallel web-research agents + direct arXiv sweep.*

---

## 1. The Rosetta table — our terms ↔ the field's terms

| Our term (map/essay/repo) | Canonical term(s) | Canonical source to cite |
|---|---|---|
| "Where knowledge lives: tokens / cache / weights" | **token-level vs latent vs parametric memory** — the mega-survey's taxonomy matches our side axis almost exactly | "Memory in the Age of AI Agents: A Survey," arXiv:2512.13564 [V] |
| "Write-time vs read-time organization" | No single canonical term; closest is LangChain's **write/select/compress/isolate** context-engineering verbs, and the survey's "when memory operations execute." Our economics framing (amortization vs reconstruction) is our contribution — keep it, but introduce it via the write/select vocabulary | Anthropic "Effective context engineering" (Sept 2025) [V]; LangChain context-engineering post [V] |
| "The studying pass / sleep-time consolidation" | **systems consolidation** + **sleep-dependent consolidation** (neuroscience); **sleep-time compute** (Letta, arXiv:2504.13171); OpenAI ships it as **"Dreaming"** | McClelland/McNaughton/O'Reilly CLS, *Psych Review* 1995 [K]; Diekelmann & Born 2010 [K]; Letta paper [V] |
| "Experience log → expertise artifact" | **episodic memory → semantic/procedural memory** in the CoALA frame; "experiential memory" in the 2512.13564 functional taxonomy | CoALA, arXiv:2309.02427 [K] |
| "The missing clock / temporal blindness" | **memory invalidation / staleness**; benchmarked as STALE's "State Resolution / Premise Resistance / Implicit Policy Adaptation" | STALE, arXiv:2605.06527 [V] |
| "Recall ≠ competence" | The TTT-evaluation literature calls this the gap between **proxy improvement and deployment behavior**; the CL literature calls the goal **forward transfer**, not retention | arXiv:2607.00368 (behavioral evidence ladder) [V]; Machine Studying blog [K] |
| "Agents that turn experience into expertise" | **continual learning / lifelong learning** — but say it precisely: the classic CL literature means *parametric* learning without catastrophic forgetting; agent-memory CL means *system-level* competence growth. arXiv:2607.07847 explicitly reframes CL as "increasing competence as the world changes," across **space** (new domains) and **time** (drift) | Wang et al. survey, arXiv:2302.00487 [K]; "When Does Continual Learning Require Learning," arXiv:2607.07847 [V] |
| "Learned write policy / write ops as actions" | **memory management policy learning** (RL over ADD/UPDATE/DELETE/NOOP) | Memory-R1, arXiv:2508.19828 [K]; RoMeRL, arXiv:2608.02508 [V] |
| "Supersession chains / as-of-T as query" | **bi-temporal modeling** (event time vs ingestion time — Graphiti's edge-invalidation); **validity intervals** | Zep, arXiv:2501.13956 [K]; Veracium, arXiv:2607.21962 [V] |
| "Cache tier as memory" | **KV-cache artifacts / cartridges via self-study**; "activation memory" (MemOS's term) | Cartridges, arXiv:2506.06266 [K] |

**Classic CL vocabulary we should use on camera** [K]: catastrophic forgetting (McCloskey & Cohen
1989), stability–plasticity dilemma (Grossberg), the three-family method taxonomy —
**rehearsal/replay** (iCaRL, GEM, generative replay), **regularization** (EWC arXiv:1612.00796,
SI, LwF), **parameter isolation/expansion** (Progressive Nets, PackNet) — and van de Ven & Tolias's
three scenarios (task- / domain- / class-incremental, arXiv:1904.07734, *Nat. Mach. Intell.* 2022).
The bridge sentence for content: *the agent-memory field is unknowingly re-deriving the CL taxonomy
one tier up — RAG stores are rehearsal, frozen prompts are parameter isolation, and nobody has an
EWC for text yet (what does "protect the important weights" mean for a cheatsheet?).*

**CLS theory is the deep anchor** [K]: fast hippocampal episodic learner + slow cortical statistical
learner, integrated by replay — the 1995 paper's *reason* for two systems is exactly catastrophic
interference. Kumaran/Hassabis/McClelland (TiCS 2016) is the explicit CLS→AI bridge. Our
log→studying→artifact loop is CLS with the cortex swapped for a text artifact.

---

## 2. What shipped (frontier products, verified Aug 2026)

- **OpenAI "Dreaming"** [V product, R numbers]: rolled out from June 4, 2026 (Plus/Pro US).
  Asynchronous background consolidation over conversation history while the account is idle;
  memories are **rewritten to stay time-aware** ("you're going to Singapore in July" → "you went to
  Singapore in July 2026"); readable memory summary page. Reported (not primary-confirmed — OpenAI
  blocks fetchers): time-sensitive memory accuracy 9.4%→75.1%, factual recall 41.5%→82.8% vs the
  2024 system. Say "reported" on camera. Criticism: reduced audit trail. **This is the field
  validating both our theses at once — consolidation is the product, and its headline feature is
  the clock.** Avoid "Dreaming V3" (press coinage); say "OpenAI's Dreaming memory update."
- **Anthropic Claude memory** [V]: synthesized, human-readable, *editable* memory artifact
  (not transcript storage); project-scoped; import tool for ChatGPT/Gemini exports; free-tier
  rollout announced Mar 2, 2026. Differentiator = transparency/editability.
- **Google Gemini** [V]: "Personal context" (compressed profile from chat history) + opt-in
  "Personal Intelligence" beta (Gmail/Photos/Search/YouTube as live memory). Differentiator =
  memory as your existing data graph.
- **No lab ships per-user weight-level learning** [V by absence, checked]. Everything shipped is
  harness-level. The weights row of our map is still empty of products — say so explicitly.
- **Google Research "Nested Learning" / Hope is real** [V]: NeurIPS 2025 (Behrouz et al.);
  model-as-nested-optimizers at different update frequencies; **Continuum Memory System** = memory
  as a spectrum of modules each with its own update rate; Hope = self-modifying Titans variant.
  The strongest frontier-lab architecture-level CL bet. (Titans arXiv:2501.00663; no official code —
  only lucidrains' unofficial reimplementation. Flag on camera.)
- Context: "Pacing the Frontier" (July 28, 2026) [V] — 1,200+ frontier-lab employees on pacing
  *automated AI R&D*; about the research pipeline, not per-user learning; don't conflate.

## 3. New papers that materially update our program (Jun–Aug 2026 sweep)

**The anchor comparison paper — use everywhere:**
- **"When Does Continual Learning Require Learning?"** (arXiv:2607.07847, Harrington et al., incl.
  Darrell/Malik/Bai; code github.com/anneharrington/studying-cl) [V]. One mechanism-agnostic
  protocol over GEPA, ACE, SFT, SDFT, GRPO, SDPO, **Cartridges, in-place TTT**. Findings: prompt
  methods fit fast but degrade forward; distillation accumulates stably but can't update stale
  facts; cache compression saves cost without adding learning; online RL updates knowledge best but
  is reward-noise-sensitive. Conclusion = *different change types need different tiers* — this is
  our placement-law thesis with independent receipts, and the closest published protocol to our
  memory-lab notebook.

**Temporal / revision (our lane):**
- **ChronoMem** (arXiv:2607.27773) — version control + semantic rollback for agent memory, in
  Google ADK; "counterfactual after rollback" eval. Our supersession chains are halfway to this.
- **MemTxn** (arXiv:2607.27834) — transaction boundaries, source-supported updates, temporal
  resolver. The systems/DB community arriving at validity-native memory.
- **TiMem** (arXiv:2601.02845) — temporal-hierarchical consolidation, SOTA-claiming with 52% less
  recalled context. Direct neighbor of the temporal-consolidation bet; read closely.

**Evaluation honesty (receipts for our house rules):**
- **MemDelta** (arXiv:2606.29914) — vary one component at a time on LongMemEval-S: swapping only
  the embedder moves accuracy 6.2pp; verbatim RAG statistically ties full-context GPT-4o-mini;
  agent self-memory (42%) *underperforms* basic retrieval (47%). Confirms our controlled-cells
  matrix design was right.
- **Veracium** (arXiv:2607.21962) — ground-truth-first benchmark generation (facts with validity
  intervals *before* any text is rendered); finds **ranking inversion with horizon length**
  (curated-map memory wins at 3 weeks, provenance-typed graph wins at 9). Short-horizon leaderboards
  are structurally misleading.
- **InMind** (arXiv:2607.24368) — the **implicit-association blind spot**: decisive memory in
  context → 84%; same memory behind retrieval → ≤14.4% across six systems. Not an embedding-size
  problem. Names *routing* (what must stay visible) as the open problem. Now demonstrated live in
  our memory-lab notebook (macaron/allergy question).
- **MEMPROBE** (arXiv:2606.24595) — task completion nearly saturates *without* memory; audit the
  memory artifact itself (hidden user-state recovery ~0.6). "Your eval must beat the memoryless
  floor."
- **TTT evidence ladder** (arXiv:2607.00368) — one-step LoRA updates lower loss while free-form
  recall stays at **zero**. The parametric version of recall ≠ competence.

**Security/epistemics of consolidation (new beat for content):**
- **"Manufactured Confidence"** (arXiv:2606.29279) — extraction pipelines upgrade hedged remarks
  into confident dated facts that agents then obey; "unverified" tags ignored; fix is store-side
  (keep the hedge). Memory contagion (arXiv:2606.23195) and provenance-capped belief updating
  (arXiv:2606.22030) round out the subfield.

**Memory-RL (P4-adjacent):**
- **RoMeRL** (arXiv:2608.02508) — names the **memory-reward trap** (co-retrieved memories get
  jointly credited → contamination); fixed-dimensional utility states to concentrate feedback.
  This is the same credit-assignment problem our per-op counterfactual + amortized critic (A2)
  attacks; position against it. Also: LRE (arXiv:2606.20954, few-KB learned eviction — cheap-critic
  kin), MemRefine (arXiv:2606.13177, budgeted consolidation ≈ our A5).
- **GitOfThoughts** (arXiv:2606.14470) — honest negative: across five memory stores, memory only
  helps when the new problem is near-identical (cos > ~0.8) to a stored one; "finding the answer,
  not learning the method." Pre-registered, replicated. Use as the skeptic's exhibit.

**Surveys to cite instead of hand-rolling taxonomy** [V]: arXiv:2512.13564 (the ~48-author
mega-survey; token/parametric/latent × factual/experiential/working), arXiv:2602.06052,
arXiv:2605.06716, arXiv:2606.30306 (always-on agents: persistence + governance). ICLR 2026 has a
MemAgents workshop — the field is institutionalized.

## 4. Benchmark landscape (what to trust, Aug 2026)

| Benchmark | Status | Notes |
|---|---|---|
| LoCoMo | **Discredited as primary** [V] | Penfield audit: 6.4% answer key wrong, judge accepts up to 63% of wrong answers; repo stale since 2024; even Mem0 now calls it "a baseline, not a bar." LoCoMo_refined exists |
| LongMemEval(-S) | Respected decomposition, gameable | ~115K tok/question → brute-forceable by context windows; **LongMemEval-V2** (github.com/xiaowu0162/LongMemEval-V2, HF dataset + leaderboard) is the successor — evaluate for our next matrix target |
| STALE | **Credible frontier** [V] | 400 expert-validated invalidation scenarios; best system 55.2%; closest benchmark to the clock thesis |
| Veracium / InMind / MEMPROBE / ForgetEval (arXiv:2606.15903) / MemDelta | New 2026 wave | Ground-truth-first, blind-spot, artifact-audit, forgetting-ops, confound-control respectively — the "eval honesty" cohort our house rules predicted |
| BEAM | [R] unverified | 10M-token conversations, deliberately unsaturated; pull the arXiv ID before citing |

Meta-finding [V]: **no neutral, maintained, multi-system harness exists** — vendor-run numbers
dominate (one audited "100% on LoCoMo" case used top_k=50 ≈ retrieve everything). Raw material:
Mem0's `/evaluation` dir, letta-evals + letta-leaderboard (their "filesystem agents rival memory
layers" post is a great contrarian beat), lhl/agentic-memory (independent, 210★), Mastra's
workshop-longmemeval. Our memory-lab notebook + mempol matrix sit squarely in this gap.

## 5. OSS run-it-yourself inventory (verified via GitHub API 2026-08-03/04)

Full report in the video blueprint §OSS. Headlines: Mem0 62.4k★ (pip, minutes) · Letta 24.1k★
(MemGPT lineage, Docker) · Graphiti 29.5k★ (bi-temporal KG; note **Zep OSS server deprecated** —
Graphiti is the runnable piece) · Cognee 29.7k★ · Supermemory 28.8k★ (engine now MIT/self-hostable;
benchmark-identical? unverified) · Hindsight 19.1k★ (arXiv:2512.12818; retain/recall/reflect;
claims independent reproduction by VT + WaPo) · Honcho 6.4k★ (theory-of-mind deriver, AGPL) ·
A-MEM ~1k★ · LangMem 1.6k★ · Generative Agents 21.9k★ (archived-in-practice) · Letta
sleep-time-compute paper repo 137★. Cache tier (open weights required): Cartridges 306★,
EM-LLM 280★, MemoRAG 2.3k★, NVIDIA kvpress 1.2k★ (cleanest on-camera KV mechanics). Weights/RL
tier: TTT official 1.4k★, titans-pytorch 2.0k★ (unofficial — Google released no code),
MemoryLLM/M+ 319★, DSPy 36.6k★, GEPA 6.0k★, Memory-R1 118★, MemAgent 1.1k★ (ByteDance, ships
RL-trained 7B/14B checkpoints), MEM1 326★ (MIT). Watch flags: Memobase dormant since Jan 2026;
Mastra license NOASSERTION — verify before calling it open source on camera.

**The Mem0-vs-Zep dispute is the single best on-camera case study of vendor benchmarking** [V]:
Mem0 paper scores Zep 58.44% on LoCoMo → Zep rebuttal ("Lies, damn lies…") reruns at 75.14%
claiming misconfiguration → counter-dispute in getzep/zep-papers issue #5. Both contested; the
benchmark itself has a 6.4%-wrong answer key. Nobody needs to be a villain for the numbers to be
meaningless.

## 6. Program deltas (what this changes for us)

1. **The field converged on our two theses in product form** — consolidation-as-product (Dreaming)
   and time-awareness as its headline feature. Our differentiators sharpen to: *learned* (not
   hand-coded) consolidation, the *learned* clock (survival functions vs. rewrite-on-schedule),
   and honest per-op credit assignment. Update positioning accordingly.
2. **arXiv:2607.07847 is the paper to build against** — its protocol is our notebook's thesis at
   research scale; its "different change types need different tiers" is our placement law. Ingest
   into `research/papers/`, cite in all content.
3. **Eval-honesty is now a published subfield** (MemDelta/Veracium/InMind/MEMPROBE/ForgetEval) —
   our house rules went from contrarian to citable. The buyer's-guide §7 should cite these.
4. **New do-not-say entries**: don't call Dreaming's 75.1% confirmed (reported only); don't call
   Titans runnable-official; don't cite Supermemory/Mastra/Honcho self-reported SOTA numbers
   without the "vendor-run" label; don't say "Dreaming V3."
5. **Queue for `research/papers/` ingestion**: 2607.07847, 2605.06527 (STALE), 2607.24368 (InMind),
   2606.29914 (MemDelta), 2607.21962 (Veracium), 2606.29279 (Manufactured Confidence), 2601.02845
   (TiMem), 2608.02508 (RoMeRL), 2512.13564 (mega-survey), 2607.00368 (TTT evidence ladder).
