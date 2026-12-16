# Adversarial audit: does the three-tier taxonomy hold? — 2026-08-11

*An agent was tasked to BREAK the video's claim ("exactly three places an LLM keeps what it
learns: context / KV cache / weights"). Verdict: **survives with two amendments.** As literally
stated it's falsified by three real research lines; restated as "attended content / inference-time
state / parameters" it absorbs everything, with one honest continuum and one scoping caveat.
Full sources at bottom. Feeds: video narration caveats, memory-map.html (updated same day).*

## Verdicts by candidate

| Candidate | Verdict | The point |
|---|---|---|
| Mamba/RWKV/linear-attention recurrent state | (b) breaks the *letter* | No KV cache exists in a large fraction of 2026 production models (Jamba, RWKV-7, Falcon/Codestral Mamba). Fix: tier 2 = "state" (KV = transformer instantiation; recurrent state = SSM instantiation). Honest cost: KV is lossless+growing, recurrent state is lossy+fixed — same *place*, different properties |
| **TTT / Titans / TTT-E2E / Nested Learning-Hope** | **(b) — the strongest attack** | Hidden state IS a small network updated by gradient descent during inference (TTT 2407.04620; Titans 2501.00663; TTT-E2E 2512.23675 "compresses the context it reads into its weights"). Hope's Continuum Memory System (2512.24695, NeurIPS 2025) is a published rebuttal of "exactly three, cleanly separated": tiers 2/3 are one continuum indexed by update frequency; attention is just the fastest-updating memory. State-vs-weights secretly rests on update rule + lifetime, and this line erases both on purpose. Also: 2606.25342 argues lifelong ICL *requires* replacing KV with an online-trained parametric net — the field is actively merging tiers 2+3 |
| Cartridges / prefix tuning | (b) | Lives in cache slots, produced by gradient descent — weights wearing a cache costume. Also LMCache/CacheBlend (2405.16444): KV is already a durable, shareable, cross-session store in 2026 serving stacks, not a per-call scratchpad |
| Soft prompts / memory tokens (ICAE 2307.06945, 500xCompressor 2408.03094, Latent Personal Memory 2606.20911) | (b) | Context positions holding learned continuous vectors, not text. Falsifies "context = text"; survives as "content the model attends to, discrete or continuous" |
| Memory layers (Meta 2412.09764), **DeepSeek Engram** (2601.07372, github.com/deepseek-ai/Engram — reportedly the V4 blueprint), MoE growth, ROME/MEMIT edits | (c) | Marketing says "memory"; mechanically parameters with sparse addressing. Tier 3. "Grow the model" is a write-policy for tier 3, not a new tier |
| **kNN-LM / RETRO / Larimar (2403.11901) / Memory³ (2407.01178)** | **(a)-adjacent — honest near-counterexample** | Persistent stores of activation-derived vectors (never tokens, not the model's parameters) injected mid-forward. Larimar's episodic matrix is at-rest none of the three named things. Rescue: tier 2 = "inference-time state *including externally loaded state*." Memory³ literally asserts the video's taxonomy in its own framing (explicit memory as third form after parameters + working-memory KV) |
| Skill libraries (Voyager 2305.16291, LatentSkill 2606.06087), KGs, case banks (Memento 2508.16153, MemRL), multi-agent shared memory (2603.10062, 2606.24535) | (c) with scoping asterisk | All re-enter as tokens at read time — tier-1 write policies, model-centrically. **Asterisk: executed skills act via the interpreter without re-entering the model — a real fourth substrate for the agent SYSTEM, not for the model.** Sleep-time compute = a scheduling policy over tiers, not a substrate |
| Activation steering vectors (RepE; MLLMEraser 2510.04217) | (b) minor | Stored directions added to activations — small-capacity continuous-vector storage outside all three named tiers |
| Hypernetworks (Sakana Text-to-LoRA 2506.06105) | (c) with a twist | Output lands in tier 3; the *write pathway* is novel (one network writes another's parameters, no gradient descent) |
| Neuromorphic/Hebbian/spiking; diffusion/energy LLMs | (c) / vaporware at LLM scale | Hebbian = tier 3 with a different learning rule; no production-relevant counterexample found |

## The defensible phrasing (use this if ever challenged)

> "At the moment a model produces a token, everything it knows is carried in exactly three kinds
> of numbers: the **content it attends to** (tokens — or learned vectors — fed in), the **state
> it carries** (KV cache in a transformer; a compressed recurrent state in Mamba-style models;
> possibly loaded from disk), and its **parameters**. Every memory system ever proposed is a
> policy for what gets written into which of these, and when."

## Narrator caveats (top 3, even if unspoken)

1. Say **"state," not "KV cache,"** or a Mamba/RWKV/TTT viewer falsifies it in one sentence. The
   state/weights boundary = update rule + lifetime, not kind of number; the tiers are three
   conventional operating points on a frequency spectrum (Hope/CMS) — arguably the *more*
   interesting story.
2. **"Context = text" is false at the frontier** (soft prompts, memory tokens, RETRO fusion,
   Larimar, steering vectors). Robust phrasing: "content the model attends to." And the KV/state
   tier is already persistent and shareable in serving stacks.
3. **The taxonomy is model-centric; agent memory is system-centric.** KGs, databases, case banks,
   other agents' contexts = schemes for deciding what *enters* the tiers. One genuine outside
   channel: knowledge exercised by tools/interpreters rather than by the model.

## Key sources
Titans 2501.00663 · TTT 2407.04620 · TTT-E2E 2512.23675 · Nested Learning/Hope 2512.24695 +
research.google blog · Mamba 2312.00752 · Cartridges 2506.06266 · Memory Layers 2412.09764 ·
DeepSeek Engram 2601.07372 · RETRO 2112.04426 · Larimar 2403.11901 · Memory³ 2407.01178 ·
ICAE 2307.06945 · Latent Personal Memory 2606.20911 · SEAL 2506.10943 · Text-to-LoRA 2506.06105 ·
Voyager 2305.16291 · adaptation survey 2512.16301 · LatentSkill 2606.06087 · Memento 2508.16153 ·
multi-agent memory 2603.10062 / 2606.24535 · CacheBlend 2405.16444 + LMCache · lifelong-ICL
position 2606.25342 · sleep-time 2504.13171 · MoE-CL theory 2406.16437 · Infini-attention 2404.07143
