"""Does script alone change draft-target agreement? (pilot)

Each sentence is written with the same words in Devanagari and Perso-Arabic.
Both models read the same reference tokens; at every position we ask whether
their top-1 next-token predictions agree. No text is generated, so weak answers
cannot confound the result. This is a proxy for live acceptance, not tau.

Fixed before any pilot result was seen:
  primary metric  per-sentence top-1 agreement, Devanagari minus Perso-Arabic
  primary test    two-sided exact paired sign-flip test over sentences
  interval        95% bootstrap over sentences
  target effect   5 percentage points
  key secondary   the same test on 'shared' everyday sentences only, which read
                  naturally in both scripts (added after the naturalness scores,
                  before any model result)
The Qwen2.5 pair is primary; other model pairs are replications.
Vocabulary groups and the unfamiliarity measure (target bits per character)
are descriptive. Refuses to run until a bilingual reader has filled in the CSV.
"""
import argparse
import csv
import gc
import json
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = ("devanagari", "perso_arabic")


def sign_flip_p(d):
    """Exact two-sided paired sign-flip p-value on the mean (n <= 22), else Monte Carlo."""
    d = np.asarray(d, float)
    obs = abs(d.sum()) - 1e-12
    if len(d) <= 22:
        sums = np.zeros(1)
        for x in d:
            sums = np.concatenate([sums + x, sums - x])
        return float((np.abs(sums) >= obs).mean())
    signs = np.random.default_rng(0).choice([-1, 1], size=(100_000, len(d)))
    return float(((np.abs(signs @ d) >= obs).sum() + 1) / 100_001)


def boot_ci(d, n=10_000):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return [float(x) for x in np.percentile(m, [2.5, 97.5])]


def load_sheet(path):
    """Approved rows only. Refuses a sheet with any unreviewed sentence."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    answer = [r["same_words_yes_no"].strip().lower() for r in rows]
    todo = [r["id"] for r, a in zip(rows, answer) if a not in ("yes", "no")]
    if todo:
        raise SystemExit(f"not reviewed yet: sentences {', '.join(todo)}")
    kept = [r for r, a in zip(rows, answer) if a == "yes"]
    if len(kept) < 2:
        raise SystemExit("need at least two approved sentences")
    for r in kept:
        for s in SCRIPTS:
            r[s] = unicodedata.normalize("NFC", r[s].strip())
    return kept


def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to("cuda").eval()


def score(model_name, texts):
    """Per text: top-1 id at each position, and total bits for tokens 1..T-1."""
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = load_model(model_name)
    out = []
    with torch.inference_mode():
        for t in texts:
            ids = tok(t, return_tensors="pt").input_ids.to("cuda")
            logits = model(ids).logits[0, :-1].float()
            if not torch.isfinite(logits).all():
                raise SystemExit(f"{model_name}: non-finite logits in FP16")
            nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum")
            out.append(dict(ids=ids[0].tolist(), top1=logits.argmax(-1).tolist(),
                            bits=float(nll) / np.log(2)))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "pilot_sentences.csv"))
    ap.add_argument("--target", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default=str(HERE / "pilot_results.json"))
    a = ap.parse_args()
    if Path(a.out).exists():
        ap.error("output exists; choose a new --out")
    kept = load_sheet(a.data)
    texts = [r[s] for r in kept for s in SCRIPTS]
    big, small = score(a.target, texts), score(a.draft, texts)
    assert all(b["ids"] == s["ids"] for b, s in zip(big, small)), "tokenizers differ"

    items = []
    for i, r in enumerate(kept):
        item = dict(id=r["id"], vocab=r["vocab"])
        for j, s in enumerate(SCRIPTS):
            b, d, text = big[2 * i + j], small[2 * i + j], texts[2 * i + j]
            item[s] = dict(agreement=float(np.mean(np.equal(b["top1"], d["top1"]))),
                           tokens=len(b["ids"]),
                           target_bits_per_char=b["bits"] / len(text),
                           token_ids=b["ids"], target_top1=b["top1"], draft_top1=d["top1"])
        items.append(item)

    def diff(sub):
        return [x["devanagari"]["agreement"] - x["perso_arabic"]["agreement"] for x in sub]

    d = diff(items)
    summary = dict(n=len(items), target=a.target, draft=a.draft, mean_difference=float(np.mean(d)),
                   ci95=boot_ci(d), p_sign_flip=sign_flip_p(d),
                   devanagari_higher=int(np.sum(np.array(d) > 0)), ties=int(np.sum(np.array(d) == 0)))
    for s in SCRIPTS:
        summary[s] = {k: float(np.mean([x[s][k] for x in items]))
                      for k in ("agreement", "tokens", "target_bits_per_char")}
    summary["difference_by_vocab"] = {v: float(np.mean(diff([x for x in items if x["vocab"] == v])))
                                      for v in sorted({x["vocab"] for x in items})}
    shared = diff([x for x in items if x["vocab"] == "shared"])
    if len(shared) >= 2:
        summary["shared_only"] = dict(n=len(shared), mean_difference=float(np.mean(shared)),
                                      ci95=boot_ci(shared), p_sign_flip=sign_flip_p(shared))
    Path(a.out).write_text(json.dumps(dict(summary=summary, items=items), indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
