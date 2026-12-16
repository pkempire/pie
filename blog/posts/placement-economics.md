---
title: "The Placement Law"
dek: "Where should a fact live — context, cache, or weights? The field argues ideology; the question wants an inequality. Here's the derivation, the crossover numbers, and the two terms nobody logs."
date: 2026-08-11
read: "14 min · technical"
---

Every argument about AI memory — RAG versus fine-tuning, "memory should live in context" versus
"real skill lives in weights," buy-a-memory-product versus shove-it-in-the-prompt — is secretly
the same argument, and it has the shape of a problem computer architects solved decades ago:
**which storage tier does this value belong in?** Registers, cache, RAM, disk. Nobody debates
whether your grocery list should be muscle memory. Frequency, stability, and cost decide it —
per item, not per ideology.

The claim of this post: the same is true for agent knowledge, the crossover conditions are
derivable from prices you can look up today, and the two quantities that make the routing
decision hard — **staleness rate** and **verification level** — are exactly the ones no system
currently measures. That's not an accident, and it points at what to build.

## Setup: three tiers, four numbers

A piece of knowledge <em>k</em> (a fact, a document, a corpus, a skill) can live in three places, per
the [map](https://github.com/pkempire/pie): **context** (re-read tokens), **cache** (precomputed
attention state), **weights** (parameters). Each placement is characterized by four numbers:

| | write cost <em>W</em> | marginal read cost <em>r</em> | update cost <em>U</em> | who can write |
|---|---|---|---|---|
| context | ~0 | <em>c·n</em> per query | ~0 (edit the text) | anyone |
| context, cached | one prefill | ≈0.1 <em>c·n</em> | one re-prefill | anyone |
| cache (trained, i.e. cartridge) | one self-study run | ~0 | re-train or patch | open weights |
| weights (LoRA/RFT) | training + **regression suite** | ~0 | re-train + unlearning risk | open weights |

where <em>c</em> is the per-token price and <em>n</em> the token size of <em>k</em>. Two entries deserve a highlight
before the algebra. The regression suite in the weights row is not optional bookkeeping — a
weight write can damage *unrelated* knowledge (catastrophic forgetting), so its true write cost
includes verifying you didn't. And the cached-context row is the sleeper: on current APIs a
cached prefix reads at roughly a tenth of the price, which quietly makes "everything in context,
cached" the strongest practical baseline for mid-sized corpora — a fact with no vendor, hence no
marketing.

## The law

Let <em>f</em> be the read frequency of <em>k</em> (uses per month) and <em>λ</em> its **staleness rate**
(expected invalidating changes per month). Moving <em>k</em> from tier <em>A</em> down to tier <em>B</em> pays off
when the read savings outrun the write investment *within the knowledge's lifetime*:

<p style="text-align:center;font-size:1.15em"><em>f</em> · (<em>r</em><sub>A</sub> − <em>r</em><sub>B</sub>) · (1/<em>λ</em>) &nbsp;&gt;&nbsp; <em>W</em><sub>B</sub> + <em>U</em><sub>B</sub> · E[updates]</p>

Define the **amortization count** <em>k</em>* = <em>W</em><sub>B</sub> / (<em>r</em><sub>A</sub> − <em>r</em><sub>B</sub>) — the number of reads that pays off
the write. Then the law compresses to one sentence:

> **Push knowledge down a tier when its expected reads-between-changes exceeds that tier's
> amortization count:** <em>f</em> / <em>λ</em> &gt; <em>k</em>*.

That's the whole thing. Everything contentious about memory-system design is hiding inside the
three variables:

- <em>f</em> — nobody logs per-fact read frequency. Retrieval systems log queries, not which stored
  items earned their keep. (The eviction literature is starting to: learned-relevance eviction
  scorers are a few KB and CPU-only — arXiv:2606.20954.)
- <em>λ</em> — nobody estimates staleness. It's knowable! Facts have empirical lifetimes: a
  deploy target changes weekly, an API convention yearly, a birthday never. Our research program
  builds exactly this estimator (survival functions over fact-transition histories — a learned
  clock instead of a timestamp).
- <em>r</em><sub>A</sub> − <em>r</em><sub>B</sub> — the only term everyone already knows, which is why the public debate is entirely
  about prices and never about lifetimes.

## Worked example: one corpus, five homes

Take a 100k-token corpus (a mid-sized codebase's docs, a research wiki) at illustrative prices —
$0.25/M input tokens, 10× cheaper cached reads, ~$20 of GPU for a cartridge self-study run, ~$60
for a LoRA including its regression suite:

<!--figure: assets/placement-economics/breakeven.svg | Cumulative cost vs. lifetime queries. Every line is the same knowledge in a different home. The crossovers are the placement law, drawn. -->

Read the crossovers, because they're the actual decision procedure:

- Below ~10 lifetime queries, nothing beats **paste it in the prompt**. Write cost of zero is
  unbeatable at low <em>f</em>/<em>λ</em>. This is why "just use long context" keeps winning evals to
  everyone's annoyance.
- From ~10 to ~10k queries, **cached context and RAG** trade the lead depending on hit quality
  (RAG reads 50× fewer tokens but pays in the failure modes the retrieval literature is busy
  cataloguing: implicit-association misses, temporal confusion).
- Past ~9k queries, the **cartridge** — a trained KV artifact — wins on pure economics, and past
  ~40k it's not close. This is the empty middle tier of the map, priced. The reason it's empty is
  access (closed APIs), not economics — the economics are a landslide at scale.
- The **LoRA** line only wins at the far right — *and only for knowledge with* <em>λ</em> ≈ 0. One invalidating change forces a retrain-plus-regression cycle that resets the entire
  amortization. Weights are for the stable core, never the volatile edge.

Now re-read the industry through the chart. Memory vendors sell the RAG line. Labs sell the
cached-context line. Nobody sells the cartridge line yet (the door's locked). And the fine-tuning
debate is people pointing at different x-positions and shouting.

## The term the algebra hides: verification

There's a constraint the cost model doesn't capture, and it's the one that makes placement a
*safety* property and not just an economy. Tiers differ in **auditability**: context you can
read and diff; a cartridge you can only probe; weights you can neither read nor reliably unlearn.
So the placement law needs a guard clause:

> **Knowledge may only move down a tier if its verification level survives the move.** An
> unverified claim in context is a hedge you can still see; the same claim distilled into weights
> is a confident fact with no provenance. (The consolidation literature already documents the
> text-tier version: extraction pipelines upgrade "reportedly moving to Berlin" into flat dated
> facts that downstream agents obey — arXiv:2606.29279.)

This is why the empirical protocol result of the year — arXiv:2607.07847, which ran prompt
evolution, SFT, distillation, RL, cartridges, and test-time training under one harness — found
exactly the pattern the law predicts: prompt methods dominate under drift (high <em>λ</em>),
distillation dominates for stable accumulation (low <em>λ</em>, high <em>f</em>), RL updates knowledge
best *when the reward is clean* (verification), and cache compression saves cost without adding
learning (it moves <em>r</em>, not competence). Different change regimes, different tiers. The paper
frames it as an open finding. It's the placement law, observed.

<!--paper: 2607.07847 | When Does Continual Learning Require Learning | Eight update mechanisms, one protocol: prompt methods adapt fast and rot; distillation is stable but stale; RL updates best and is fragile. The placement law, observed empirically. -->

## What a router would actually need

Three instruments nobody ships, all buildable:

1. **A read ledger** — per stored item: how often retrieved, how often it changed the output
   (not the same thing — the InMind result shows retrieval and *use* dissociate).
2. **A staleness estimator** — survival curves per fact-type from observed transition history.
   This yields <em>λ</em> and, as a bonus, proactivity: an item whose expected lifetime has
   elapsed is a *question the agent should ask*, not just a risk.
3. **A verification tagger** — provenance levels that gate downward moves, with the hedge
   preserved in the artifact.

Wire those into the inequality and placement stops being ideology: each fact migrates down as it
proves stable, popular, and verified — text → cached → cartridge → weights — and migrates *up*
(gets re-verbalized, with its uncertainty restored) when the world starts contradicting it. In
compiler terms: promotion and spilling. In the terms of the 1995 complementary-learning-systems
paper this whole field keeps rediscovering: consolidation with a clock.

That system doesn't exist. The equation says it's worth more than the next five memory products
combined — because it's not a product in one cell of the map; it's the routing layer over all
nine.

---

*Numbers in the chart are illustrative list prices as of Aug 2026 — the crossover **structure**,
not the exact x-positions, is the claim. Code for the chart and the memory-lab notebook the
retrieval failure-rates come from: [github.com/pkempire/pie](https://github.com/pkempire/pie).
Related: the [field map](https://github.com/pkempire/pie) this post routes over, and
arXiv:2606.20954 (learned eviction), arXiv:2607.24368 (retrieval-use dissociation),
arXiv:2606.29279 (confidence laundering).*
