"""Live check: does script change real speculative decoding (tau and speed)?

Each approved sentence, in each script, is the prompt; the target continues it
with plain greedy decoding and with K=2 speculation. No chat template, so all
model pairs get the same input. Order is shuffled in every repeat.

tau = generated tokens / target forward passes (includes the target's own token).
Outputs differ between scripts, so this is an applied outcome, not the
controlled test; agreement.py is the controlled test.
"""
import argparse
import json
import random
import statistics as st
import time
from pathlib import Path

import numpy as np

from agreement import SCRIPTS, boot_ci, load_model, load_sheet, sign_flip_p

K = 2
RANGES = dict(devanagari=("\u0900", "\u097f"), perso_arabic=("\u0600", "\u06ff"))


def script_share(text, script):
    letters = [c for c in text if c.isalpha()]
    lo, hi = RANGES[script]
    return sum(lo <= c <= hi for c in letters) / len(letters) if letters else 0.0


def main():
    import torch
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    if Path(a.out).exists():
        ap.error("output exists; choose a new --out")
    kept = load_sheet(a.data)
    tok = AutoTokenizer.from_pretrained(a.target)
    target, draft = load_model(a.target), load_model(a.draft)
    passes = [0]

    def count(*_):
        passes[0] += 1

    target.register_forward_hook(count)

    @torch.inference_mode()
    def run(text, spec):
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        kw = dict(attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new, do_sample=False,
                  temperature=None, top_p=None, top_k=None, repetition_penalty=1.05,
                  pad_token_id=tok.eos_token_id)
        if spec:   # re-pin every call: transformers rewrites the threshold in place
            gc = draft.generation_config
            gc.num_assistant_tokens = K
            gc.num_assistant_tokens_schedule = "constant"
            gc.assistant_confidence_threshold = 0.0
            kw["assistant_model"] = draft
        passes[0] = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = target.generate(ids, **kw)
        torch.cuda.synchronize()
        return out[0, ids.shape[1]:].tolist(), time.perf_counter() - t0, passes[0]

    for spec in (False, True, False, True):   # warm-up, not recorded
        run(kept[0]["devanagari"], spec)
    trials, rng, start = [], random.Random(0), time.perf_counter()
    for rep in range(a.repeats):
        order = [(i, s, spec) for i in range(len(kept)) for s in SCRIPTS for spec in (False, True)]
        rng.shuffle(order)
        for i, s, spec in order:
            ids, sec, n = run(kept[i][s], spec)
            trials.append(dict(repeat=rep, id=kept[i]["id"], script=s, speculative=spec, sec=sec,
                               target_passes=n, tokens=len(ids), token_ids=ids,
                               script_share=script_share(tok.decode(ids, skip_special_tokens=True), s)))
    elapsed = time.perf_counter() - start

    def pick(i, s, spec):
        return [t for t in trials if t["id"] == kept[i]["id"] and t["script"] == s and t["speculative"] == spec]

    tau, speed, match, share = ({s: [] for s in SCRIPTS} for _ in range(4))
    for i in range(len(kept)):
        for s in SCRIPTS:
            base, spec = pick(i, s, False), pick(i, s, True)
            tau[s].append(sum(t["tokens"] for t in spec) / sum(t["target_passes"] for t in spec))
            speed[s].append(st.median(t["tokens"] / t["sec"] for t in spec)
                            / st.median(t["tokens"] / t["sec"] for t in base))
            match[s].append(np.mean([t["token_ids"] == base[0]["token_ids"] for t in spec]))
            share[s].append(base[0]["script_share"])
    d = [x - y for x, y in zip(tau["devanagari"], tau["perso_arabic"])]
    summary = dict(n=len(kept), target=a.target, draft=a.draft, k=K, max_new=a.max_new, repeats=a.repeats,
                   gpu=torch.cuda.get_device_name(0), seconds_per_sentence=elapsed / len(kept),
                   tau_difference=float(np.mean(d)), ci95=boot_ci(d), p_sign_flip=sign_flip_p(d))
    for s in SCRIPTS:
        summary[s] = dict(tau=float(np.mean(tau[s])), median_speedup=float(np.median(speed[s])),
                          exact_match=float(np.mean(match[s])), output_in_script=float(np.mean(share[s])))
    Path(a.out).write_text(json.dumps(dict(summary=summary, trials=trials), indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
