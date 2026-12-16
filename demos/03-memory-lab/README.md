# Demo 03 — The Memory Lab: every cell of the map, on one corpus, with one scorer

**The claim.** "Which memory system is best?" is not one question. Run six memory approaches on
the same corpus with the same deterministic scorer and an honest token ledger, and the headline
number dissolves into a per-question-type profile: extraction pipelines ace current-fact questions
and score **zero in principle** on as-of-the-past questions (the write-time compressor destroyed
the old value); vector RAG can't surface a stored fact whose relevance is implicit (the
allergy-vs-macarons question — the InMind blind spot, arXiv:2607.24368); timeline replay recovers
temporal questions structurally; a studied cheatsheet is the only write-time artifact that
competes across all types — at the highest read cost.

**What runs** (~$0.05, `gpt-5-mini` + `text-embedding-3-small`, `OPENAI_API_KEY` in env or repo
`.env`): no-memory floor · full context · vector RAG · extracted facts (last-write-wins) ·
timeline replay · studied cheatsheet. Fourteen questions across six types (current, as-of-past,
negation, implicit-association, aggregation, synthesis). Deterministic regex scoring — no LLM
judge (they flip verdicts between identical runs; LoCoMo's judge accepts up to 63% of wrong
answers, github.com/dial481/locomo-audit). Per-approach token ledger separates read cost per
question from amortized write cost; the final chart is accuracy vs. tokens-read-per-question.

```bash
jupyter notebook demos/03-memory-lab/memory_lab.ipynb   # or run cells in VS Code
```

Committed artifacts from a real run: `results.json`, `memory_lab_map.png`.

**Status: illustrative demo, not a result.** n=14, single seed, synthetic corpus, one model.
The point is the *shape* (which approach fails which type, and why — each failure is structural
and predicted in advance), not the percentages. The scaled version of this comparison is the eval
matrix (`mempol/scripts/longmemeval_matrix.py`, n=240/1491). The research-scale version of the
same thesis is "When Does Continual Learning Require Learning?" (arXiv:2607.07847): different
kinds of change need different memory tiers.

Caveat we keep on purpose: deterministic scoring has its own failure mode — a reject-regex can
fire on a correct answer that mentions the superseded value. Unlike a judge's flips, that error is
visible, auditable, and fixable in the open. That asymmetry is the argument.
