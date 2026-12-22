# Future work

Written 4 November 2026. Companion to `DATA_REVIEW.md`, which defines what the saved data
does and does not support. Nothing here is a result. Every item is an experiment that has
**not** been run, with what it would settle and what it would still leave open.

Ordered by (value to the open questions) ÷ (cost to run).

---

## Where the project actually stands

From `DATA_REVIEW.md`, three claims are supported by saved data:

1. No tested K improved median throughput. Best tested K=2: 0.92× en, 0.85× hi, 0.71× ur.
2. Urdu had lower pooled tokens-per-target-pass than Hindi on 10/10 questions at every tested K.
   Hindi and English were descriptively similar on that metric.
3. Exact speculative/baseline output matches were 194/240 (80.8%) in the final run.

Four things block stronger claims:

| Gap | Why it blocks a claim |
|---|---|
| K=1 and odd K never measured | "No tested K wins" is supported; "no K can win" is not |
| No profiler trace | `c = 0.668` is measured, but *what* the cost consists of is inferred |
| Speculative token IDs not saved in the sweep | 46/240 mismatches cannot be individually diagnosed |
| 10 curated questions, one model pair, one GPU | Scope, not a population estimate |

---

## 1. Prompt-lookup (n-gram) drafting — highest value, nearly free

**The idea.** `PromptLookupCandidateGenerator` is already in the installed transformers 4.57.6.
It drafts by searching the existing token sequence for a matching n-gram and copying what
followed — a `tensor.unfold` and a comparison. **No model forward pass.**

**Why it matters here.** Our binding constraint is `c = 0.668`: break-even needs
`tau > 1 + K·c` ≈ 2.34 at K=2. With no draft model, draft cost per round is near zero, so
break-even moves toward `tau > 1`. It attacks the exact term the benchmark identified.

```python
target.generate(**inputs, prompt_lookup_num_tokens=K, max_matching_ngram_size=3, ...)
```

No second model, no download, no VRAM pressure. Runs on the existing 8 GB laptop setup.

**Honest expectation: this will probably not win on our task.** Prompt lookup only helps when
the output repeats text already in the context — summarisation, code editing, RAG. Our prompts
are one-line open questions ("Explain how rain forms."), so n-gram hits should be rare and tau
should sit near 1. That is still worth measuring, for two reasons:

- It is a **direct test of the cost model.** If `c` really is the binding term, a near-zero-cost
  drafter should move the speedup toward 1.0 even at low acceptance. If it does not, the cost
  model is incomplete and `DATA_REVIEW.md`'s 8.3% approximation error is hiding something.
- [Paudel et al. 2026](https://arxiv.org/abs/2605.30580) (v3, nine low-resource and four
  high-resource languages) report **moderate** speed-ups from weaker n-gram drafters, because
  drafting is so cheap. Their n-gram models are not the same method as prompt lookup, so this is a
  hypothesis to test, not a result to cite as ours.

**Settles:** whether draft cost or draft quality is the dominant term on this hardware.
**Does not settle:** anything about the Urdu result — prompt lookup has no language model in it.

---

## 2. K=1 and odd K — closes a stated gap, ~15 min

Only K ∈ {2,4,6,8} was measured. K=1 is the cheapest possible speculation and the most likely
to win under a high `c`: the approximate break-even is `tau > 1 + c = 1.668`. Pooled tau at K=2 was
2.157 (en) / 2.159 (hi) / 1.756 (ur), but those are K=2 values. K=1 tau is unmeasured, cannot exceed
2, and should be lower than at K=2, so these numbers do not show that K=1 would win.

```bash
python benchmark.py --k 1 2 3 --repeats 3
```

**Settles:** replaces "no tested K wins" with a claim covering the full plausible range.
Urdu's K=2 tau (1.756) is *above* 1.668 but well below the K=2 break-even of 2.336. Only a K=1 run can
say which side of 1.668 its K=1 tau falls on.
**Does not settle:** causality, correctness, or scope.

---

## 3. Profiler trace — converts an inference into a measurement, ~30 min

`DATA_REVIEW.md` is explicit: "Python/launch overhead, memory bandwidth, cache work and
verification cost are possible contributors. No profiler trace separates them."

```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True) as prof:
    generate(inputs, 128, k=2)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
```

Compare CPU time vs CUDA time vs gaps for one baseline and one speculative run.

**Settles:** whether the cost is launch overhead, kernel time or host-side bookkeeping. This is
the single change that would let the talk say *why* instead of *consistent with*.
**Does not settle:** whether a different framework would behave differently.

---

## 4. Save speculative IDs and first divergences — makes correctness diagnosable

The sweep saved only canonical baseline text, so 46/240 mismatches cannot be examined. The
targeted probe in `analysis/correctness_probe.json` diagnosed **one** case (en question 5, K=4,
divergence at generated token 13, score gap 0.0298 baseline vs 0.0000 speculative).

Change the sweep to record, per trial: full generated IDs, first divergence index, and the
top-2 scores at that index.

**Settles:** whether all mismatches are near-ties, or whether some are a real bug. Right now
`DATA_REVIEW.md` can only say "the cause of all historical mismatches has not been established."
**Does not settle:** semantic equivalence of whole answers — that needs human or LLM judging.

One cheap addition: rerun a handful of mismatching cases in FP32. If divergences vanish, the
precision explanation is supported by a controlled comparison rather than by one probe.

---

## 5. Bigger target — blocked within Qwen2.5, documented here so it is not retried blindly

Lowering `c` by making the target more expensive is the obvious lever. It does not work with
this model family:

| Model | `config.vocab_size` |
|---|---|
| Qwen2.5-0.5B / 1.5B / 3B | 151936 |
| Qwen2.5-7B / 14B / 32B / 72B | **152064** |

Transformers gates assisted decoding on `config.vocab_size` equality
(`_validate_generation_mode`), so the 0.5B drafter pairs with the 3B but **not** the 7B, even
though both use the same 151665-token tokenizer — the larger checkpoints pad the embedding
matrix. Pairing them forces Universal Assisted Decoding, which re-tokenizes between models and
is a different algorithm, not comparable to these numbers.

The vocabulary sizes were read from each `Qwen2.5-*-Instruct` `config.json` on Hugging Face on
22 December 2026. The mismatch error was seen on Kaggle, and the equality check was read in the
installed transformers source.

**If pursued:** needs a family where a small and a large checkpoint share `vocab_size`, and
enough VRAM to hold the target whole on one device. Splitting a target across two GPUs adds
inter-device transfer inside every forward pass, which lowers `c` for the wrong reason and would
produce a misleading win.

---

## 6. Cross-hardware replication — currently absent

`DATA_REVIEW.md` records that both Kaggle notebooks have **no saved executions**, so there is no
verified second hardware configuration in this repository. Any cross-hardware claim needs a run
whose outputs are committed here.

`benchmark_kaggle.ipynb` (3B, single GPU) is the one to use. `benchmark_kaggle_7b.ipynb` is kept
only as a record of the vocab-size blocker in §5 and is not expected to run.

**Settles:** whether `c ≈ 0.67` is specific to this laptop or general to batch-size-1 HF
inference. That distinction is load-bearing for every speed claim.

---

## 7. Scope: more questions, more repeats

- Two repeats means the median equals the mean of two values; one slow trial still moves it.
  Three repeats is the new default in the corrected workflow.
- Ten curated questions are not a sample of a language. The bootstrap intervals in
  `analysis/audit.json` (en [0.767, 0.963], hi [0.814, 0.884], ur [0.653, 0.752]) describe this
  question set, not Hindi or Urdu generally.
- One Hindi question already exceeds 1.0× at K=2. The claim is about the median.

Widening to a public multilingual set (FLORES-200, IndicGenBench) would make the language
comparison defensible beyond these ten items. It would not fix the single-model-pair limitation.

---

## 8. Methods that remove the draft model entirely — out of scope, named for completeness

If the goal were speed rather than measurement, the current direction is self-drafting:

- **Medusa** adds lightweight prediction heads to the target, reusing its features and avoiding a
  second KV cache.
- **EAGLE-3** drafts at the feature level from the target's top-layer hidden states;
  [the paper](https://arxiv.org/html/2503.01840v3) reports speedups well above a draft-model pair.

Both need **training** per target model, so neither fits a benchmark whose premise is an
off-the-shelf drafter on a laptop. Worth naming in Q&A as the reason the draft-model approach is
no longer the state of the art, not worth attempting here.

---

## What would actually change the conclusions

| Finding today | What would overturn it |
|---|---|
| No tested K wins | §1 or §2 producing a median above 1.0× |
| Urdu tau below Hindi, 10/10 | §7 — a broader question set reversing or flattening the gap |
| Cost model consistent with observations | §3 showing the cost is not where the model assumes |
| Mismatches look like near-ties | §4 finding a mismatch that is not a near-tie |

Cheapest meaningful next step: **§1 and §2 together** — one script run, no downloads, no new
hardware, and between them they close the largest stated gap in `DATA_REVIEW.md`.

---

## References

- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023 —
  [paper](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf). Their walltime
  experiment used batch size 1 on one TPU-v4 with T5-XXL; model pair, task and hardware differ
  from ours.
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023.
- Paudel, Ginn, De Nardi, Palmer, *Speculative Decoding and the Curse of Multilinguality*, 2026 —
  [arXiv:2605.30580](https://arxiv.org/abs/2605.30580) (v3; v1 was titled *Speculative Decoding
  Across Languages*). Nine low-resource and four high-resource languages, including Hindi; moderate
  evidence of weaker drafting in low-resource languages; tests distillation and n-gram drafters.
- Yi et al., *Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized
  Drafters*, EMNLP 2024.
- Li et al., *EAGLE-3*, 2025 — [arXiv:2503.01840](https://arxiv.org/html/2503.01840v3).
