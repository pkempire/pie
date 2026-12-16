# Training Expert Frontier LLMs on Large Corpora — survey (saved 2026-07-09)

*Provenance: pasted by Parth from an external deep-research tool, 2026-07-09. Citation markers
(1.1, 2.1, …) refer to that tool's internal reference list, NOT our wiki. Treat numbers as
table-extracted until independently verified. Companion doc: `2026-07-09-sota-continual-expert-recipe.md`.*

## 1. Pre-training frontier LLMs at scale

**1.1 Distributed training infrastructure.** Dominant paradigm = 3D parallelism: tensor parallelism
(layer weights partitioned across GPUs within a node, NVLink), pipeline parallelism (layers across
nodes, overlapped micro-batches), data parallelism (incl. sharded/FSDP; optionally optimizer states
and gradients). Production receipts: MegaScale 55.2% MFU training 175B on 12,288 GPUs (1.34× over
Megatron-LM); Frontier supercomputer 38.38/36.14/31.96% GPU throughput for 22B/175B/1T, 100% weak
scaling, 89/87% strong scaling. Frameworks: DeepSpeed (ZeRO, checkpointing, offload), Megatron-LM
(TP, mixed precision, FlashAttention), Colossal-AI. Stability: MegaScale auto fault detection/recovery
handles >90% of faults, >90% effective-training-time at 10k+ GPUs.

**1.2 Scaling laws and data.** Chinchilla compute-optimality; data quality/diversity critical — high
data "density" (redundancy) → sub-scaling. Up to ~4 epochs of repeated data ≈ negligible loss change
vs unique data; beyond that, marginal compute value decays to zero. Batch size + LR schedules modulate
scaling.

**1.3 Mixture of Experts.** Dense FFN → multiple experts + router with sparse top-k selection. Noisy
top-k routing (exploration, prevents collapse); auxiliary load-balancing losses; expert specialization
via modular independence + hard routing. Mixtral 8×7B: 2-of-8 experts/layer, faster inference than
equivalent dense despite 78B total. DeepSeekMoE: shared experts (general features) + routed experts
(specialized). ~10× fewer activated params/token at comparable performance.

## 2. SOTA post-training and alignment

**2.1 RLHF.** SFT → reward model on preference pairs → PPO w/ KL vs reference. InstructGPT preferred
85% over GPT-3. Gemini: iterative RM refinement; LLaMA: SFT + RLHF with separate reward models per
quality dimension.

**2.2 DPO.** Alignment as supervised contrastive learning on preference pairs — no explicit RM, no
online RL. Cheaper/simpler; but tuned PPO can surpass DPO across benchmarks, esp. code generation.

**2.3 Constitutional AI / RLAIF.** Anthropic: constitution-guided self-critique + revision (SFT
phase), then preference models on self-corrected data (RLAIF phase). Cuts human annotation.

**2.4 GRPO and DeepSeek-R1.** R1 pipeline: (1) cold-start CoT SFT, (2) reasoning RL w/ GRPO,
(3) at convergence, rejection sampling → new SFT data + broad-domain supervised data, (4) final RL
across all scenarios. GRPO removes PPO's critic via group-normalized baselines. Rewards: rule-based
(math/code verification via compilers) + model-based (helpfulness/safety, ~106k prompts).
R1-Zero AIME 2024: 15.6% → 71.0% pass@1; emergent self-reflection/strategy adaptation.
Distillation from R1 into 1.5B–70B dense students (Qwen/Llama) beat applying RL directly to small models.

**2.5 Post-training + test-time compute scaling.** Post-training ≈ <1% of total training compute.
TTC: parallel (sample+aggregate), sequential (extended CoT refinement), hybrid (ToT, beam). Optimal
TTS strategy depends on model, difficulty, budget — no universal winner.

## 3. Can open-source compete? What open weights unlock

**3.1 Competitive performance.** LoRA Land: 310 models, 10 bases, 31 tasks — 4-bit LoRA fine-tunes
beat base by +34 pts and GPT-4 by +10 pts on task-specific benchmarks. Guanaco (QLoRA): 99.3% of
ChatGPT on Vicuna bench, 24h on one GPU. LLaMA-13B > GPT-3-175B on most benchmarks; LLaMA-65B ≈
Chinchilla-70B/PaLM-540B. Fine-tuned LLaMA > GPT-4 on legal classification; Mistral-7b-openorca ≈
GPT-3.5 on MRC. BUT frontier closed models keep the edge on broad general-purpose + hardest reasoning
without task-specific tuning.

**3.2 Methods unlocked by open weights.**
- **LoRA**: low-rank adapters in linear layers, <1% params, ≈full-FT performance, no latency overhead,
  swappable per task.
- **QLoRA**: 4-bit NF4 (information-theoretically optimal for normal weights) + double quantization
  (0.5 → 0.127 bits/param overhead) + LoRA. 65B fine-tune on one 48GB GPU, replicates 16-bit
  performance 125M–65B.
- **Full FT**: max flexibility; compute/storage/forgetting costs.
- **Alignment/RL**: RLHF, DPO, GRPO, custom reward models, full RL loops — impossible via closed APIs.
- **Distillation**: teacher CoT traces → small students (R1 pattern).
- **Continual pre-training / DAPT**: domain corpora with tuned general/domain mixture ratios.
- **Architectural mods**: MoE conversion, attention changes, layer-specific adapters, custom routing.

## 4. Technique comparison table (condensed)

| Technique | Category | Mechanism | Compute | Needs open weights? |
|---|---|---|---|---|
| 3D parallelism | Pre-train | TP+PP+DP to fit 100B–1T+ | Extreme (10k+ GPUs) | No |
| Chinchilla scaling | Pre-train | Optimal size/tokens per compute | Planning-level | No |
| RLHF/PPO | Post-train | SFT→RM→PPO+KL | High | No |
| DPO | Post-train | Contrastive on preference pairs | Medium | No |
| GRPO | Post-train | Group-normalized baselines, no critic | High but < PPO | No |
| CAI/RLAIF | Post-train | Constitution-guided AI feedback | Medium-high | No |
| RLVR | Post-train | Verifiable rewards (math/code/theorem) | Medium-high | No |
| LoRA | PEFT | Low-rank adapters | Low-medium | Yes |
| QLoRA | PEFT | NF4 quantized base + LoRA | Very low | Yes |
| Full FT | PEFT-adjacent | All params | High-very high | Yes |
| MoE | Pre-train | Sparse expert routing | High complexity | No |
| Distillation | Post-train | Student on teacher traces | Medium | Usually |
| TTC scaling | Inference | More compute at answer time | Inference-side | No |

## 5. Lab pipeline comparison (condensed)

- **OpenAI**: dense frontier pre-train; canonical RLHF; o1-class = post-training scaling + TTC as
  first-class. Closed.
- **Anthropic**: frontier pre-train; Constitutional AI/RLAIF two-phase; harmlessness/helpfulness
  decomposition. Closed.
- **Google**: frontier pre-train; RLHF w/ iterative RM refinement; amplified oversight/critiques. Closed.
- **Meta**: efficient open-weight dense (LLaMA 2/3), LLaMA 4 sparse MoE; SFT + RLHF w/ separate RMs;
  the PEFT ecosystem lives on their bases. Open-weight.
- **DeepSeek**: strong base pre-train; R1 multi-stage (cold-start CoT → GRPO RL → rejection sampling
  → broad RL → distill). GRPO + verifiable rewards. Open-weight.
- **Mistral**: efficient open-weight; Mixtral sparse MoE top-k routing; downstream specialization via
  open-weight FT ecosystem. Partly open.

## 6. Conclusions (as given)

Frontier expert training = 3D parallelism + scaling-law discipline + data quality at pre-train; RLHF/
CAI/GRPO at alignment; post-training + TTC as the newest frontier. Open models compete and sometimes
win **when task-specific fine-tuning is applied**; QLoRA democratized this (single GPU, 65B, 99.3% of
ChatGPT on target benches). Open weights unlock the full adaptation spectrum closed APIs cannot offer.
The open-closed gap narrows via better open bases + maturing FT tooling.
