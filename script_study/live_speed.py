"""Live check: does script change real speculative decoding (tau and speed)?

Each approved sentence, in each script, is the prompt; the target continues it
with plain greedy decoding and with K=2 speculation. No chat template, so all
model pairs get the same input. Order is shuffled in every repeat.

Changed after the pilot, before the 180-sentence run: in the pilot many outputs
left the prompt's script or stopped early. Now target and draft may only pick
tokens that keep the text in the prompt's script (plus spaces, digits and ASCII
punctuation), and end-of-text is blocked, so every output has --max-new tokens.
This is constrained decoding: tau and speed here are not comparable with the
pilot's, and the token filter adds a small cost to every step.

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


def token_bytes(tok):
    """Raw bytes of every token; None for special tokens. Byte-level BPE only (Qwen, BLOOM)."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in keep}
    table.update({chr(256 + n): b for n, b in enumerate(b for b in range(256) if b not in keep)})
    special = set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    out = []
    for i, t in enumerate(tok.convert_ids_to_tokens(range(len(tok)))):
        ok = t and i not in special and all(c in table for c in t)
        out.append(bytes(table[c] for c in t) if ok else None)
    return out


def char_prefixes(script):
    """(complete characters, unfinished characters) allowed in this script, as UTF-8 bytes."""
    lo, hi = (ord(c) for c in RANGES[script])
    full = {chr(c).encode() for c in range(lo, hi + 1)}
    full |= {bytes([c]) for c in range(32, 127) if not chr(c).isalpha()}
    return full, {c[:n] for c in full for n in range(1, len(c))}


def advance(pending, piece, full, partial):
    """Unfinished bytes left after adding piece, or None if the text would leave the script."""
    for b in piece:
        pending += bytes([b])
        if pending in full:
            pending = b""
        elif pending not in partial:
            return None
    return pending


class StayInScript:
    """Logits processor for target and draft. Reads only the generated tokens, so rollback is safe."""

    def __init__(self, pieces, script, device):
        import torch
        self.pieces, self.device = pieces, device
        self.full, self.partial = char_prefixes(script)
        self.start, self.allowed = 0, {}
        for pending in (b"", *self.partial):
            ok = [p is not None and advance(pending, p, self.full, self.partial) is not None for p in pieces]
            assert any(ok), f"no {script} token can follow {pending!r}"
            self.allowed[pending] = torch.tensor(ok, device=device)

    def __call__(self, input_ids, scores):
        # tokens are never empty, and a character has at most 3 bytes: 3 tokens are enough
        tail = b"".join(self.pieces[t] for t in input_ids[0, max(self.start, input_ids.shape[1] - 3):].tolist())
        cut = next(n for n in range(min(2, len(tail)), -1, -1) if n == 0 or tail[-n:] in self.partial)
        ok = self.allowed[tail[len(tail) - cut:]]
        scores = scores.clone()
        scores[:, :len(ok)].masked_fill_(~ok, float("-inf"))
        scores[:, len(ok):] = float("-inf")
        return scores


def main():
    import torch
    from transformers import AutoTokenizer, LogitsProcessorList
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
    pieces = token_bytes(tok)
    for r in kept:   # the byte table must reproduce the sentences exactly
        for s in SCRIPTS:
            assert b"".join(pieces[t] for t in tok(r[s]).input_ids).decode() == r[s], "tokenizer not supported"
    stay = {s: StayInScript(pieces, s, "cuda") for s in SCRIPTS}
    passes = [0]

    def count(*_):
        passes[0] += 1

    target.register_forward_hook(count)

    @torch.inference_mode()
    def run(text, script, spec):
        ids = tok(text, return_tensors="pt").input_ids.to("cuda")
        stay[script].start = ids.shape[1]
        kw = dict(logits_processor=LogitsProcessorList([stay[script]]),
                  attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new, do_sample=False,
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
        run(kept[0]["devanagari"], "devanagari", spec)
    trials, rng, start = [], random.Random(0), time.perf_counter()
    for rep in range(a.repeats):
        order = [(i, s, spec) for i in range(len(kept)) for s in SCRIPTS for spec in (False, True)]
        rng.shuffle(order)
        for i, s, spec in order:
            ids, sec, n = run(kept[i][s], s, spec)
            text = tok.decode(ids, skip_special_tokens=True)
            assert len(ids) == a.max_new, "output stopped early"
            assert script_share(text, s) == 1 or not any(c.isalpha() for c in text), "output left the script"
            trials.append(dict(repeat=rep, id=kept[i]["id"], script=s, speculative=spec, sec=sec,
                               target_passes=n, tokens=len(ids), token_ids=ids,
                               distinct_tokens=len(set(ids)) / len(ids),
                               script_share=script_share(text, s)))
    elapsed = time.perf_counter() - start

    def pick(i, s, spec):
        return [t for t in trials if t["id"] == kept[i]["id"] and t["script"] == s and t["speculative"] == spec]

    tau, speed, match, share, distinct = ({s: [] for s in SCRIPTS} for _ in range(5))
    for i in range(len(kept)):
        for s in SCRIPTS:
            base, spec = pick(i, s, False), pick(i, s, True)
            tau[s].append(sum(t["tokens"] for t in spec) / sum(t["target_passes"] for t in spec))
            speed[s].append(st.median(t["tokens"] / t["sec"] for t in spec)
                            / st.median(t["tokens"] / t["sec"] for t in base))
            match[s].append(np.mean([t["token_ids"] == base[0]["token_ids"] for t in spec]))
            share[s].append(base[0]["script_share"])
            distinct[s].append(base[0]["distinct_tokens"])
    d = [x - y for x, y in zip(tau["devanagari"], tau["perso_arabic"])]
    summary = dict(n=len(kept), target=a.target, draft=a.draft, k=K, max_new=a.max_new, repeats=a.repeats,
                   constrained_to_script=True,
                   gpu=torch.cuda.get_device_name(0), seconds_per_sentence=elapsed / len(kept),
                   tau_difference=float(np.mean(d)), ci95=boot_ci(d), p_sign_flip=sign_flip_p(d))
    for s in SCRIPTS:
        summary[s] = dict(tau=float(np.mean(tau[s])), median_speedup=float(np.median(speed[s])),
                          exact_match=float(np.mean(match[s])), output_in_script=float(np.mean(share[s])),
                          distinct_tokens=float(np.mean(distinct[s])))
    Path(a.out).write_text(json.dumps(dict(summary=summary, trials=trials), indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
