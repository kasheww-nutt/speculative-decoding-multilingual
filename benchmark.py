"""
Speculative decoding benchmark: English vs Hindi vs Urdu on a consumer GPU.

Draft : Qwen/Qwen2.5-0.5B-Instruct
Target: Qwen/Qwen2.5-3B-Instruct    (both fp16, greedy)

What it measures
----------------
  c        cost of one draft forward pass / one target forward pass (batch 1)
  tau      generated tokens / target forward passes (normal decoding = 1.0)
  speedup  speculative tok/s / normal tok/s
           theory:  speedup ~= tau / (1 + K*c)

Why the draft strategy is re-pinned before EVERY generate() call
---------------------------------------------------------------
The transformers 4.57 defaults are NOT a dynamic draft-length heuristic:
  num_assistant_tokens           = 20
  num_assistant_tokens_schedule  = "constant"
  assistant_confidence_threshold = 0.4
So K is a constant 20, cut short early by a confidence stopping criterion.
That threshold is not static either: when scikit-learn is installed,
AssistedCandidateGenerator.update_candidate_strategy fits an ROC curve and
writes the new threshold back onto draft.generation_config, where it SURVIVES
into the next generate() call. Left alone, the effective draft length drifts
across prompts, so language gets confounded with run order.

set_draft_strategy() rewrites all three before every call and pins the
threshold to 0, which disables the early exit (gated on `> 0` in
_get_stopping_criteria) and the ROC write-back (gated on truthiness).

Other methodology notes
-----------------------
  * repetition_penalty is explicitly pinned (--rep-penalty, default 1.05).
    HF reuses target settings/processors for assisted generation. A different
    standalone draft default does not prove different assisted penalties.
    1.0 removes this penalty; changing it shifts text trajectories and tau.
  * Condition order is shuffled with a fixed seed, so thermal drift is spread
    across conditions instead of always landing on whatever ran last.
  * Conditions are repeated and aggregated by median. With only two repeats,
    the median equals their mean and is still sensitive to a slow trial.
  * tau is reported pooled (total tokens / total passes) and as a prompt median.
    It includes target correction/bonus tokens; it is not acceptance percentage.

Usage:
  python benchmark.py --limit 2 --repeats 1          # quick smoke test
  python benchmark.py                                # full K sweep
  python benchmark.py --k 4                          # one K only
  python benchmark.py --target Qwen/Qwen2.5-1.5B-Instruct
"""
import argparse
import csv
import json
import random
import statistics as st
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
LANG_NAMES = {"en": "English", "hi": "Hindi", "ur": "Urdu"}
SYSTEM = "Answer in the same language as the question."

# Unicode script screen; this does not establish language, fluency or quality.
SCRIPTS = {
    "en": [(0x0041, 0x005A), (0x0061, 0x007A)],                      # Latin
    "hi": [(0x0900, 0x097F)],                                        # Devanagari
    "ur": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],  # Arabic script
}
LANG_OK_THRESHOLD = 0.7


def script_ratio(text, lang):
    """Share of letters in the output that belong to the expected script."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    hit = sum(any(a <= ord(c) <= b for a, b in SCRIPTS[lang]) for c in letters)
    return hit / len(letters)


def text_metrics(tok, ids, lang):
    text = tok.decode(ids, skip_special_tokens=True)
    sr = script_ratio(text, lang)
    return text, dict(lang_ok=sr >= LANG_OK_THRESHOLD, script_ratio=sr,
                      tokens_per_word=len(ids) / max(len(text.split()), 1),
                      chars_per_token=len(text) / max(len(ids), 1),
                      language_screen="unicode_script_only")


def finalise_rows(rows, ids_by_row, canonical, tok):
    """Screen each actual output and retain evidence for every divergence."""
    evidence = []
    for r, ids in zip(rows, ids_by_row):
        reference = canonical[(r["lang"], r["prompt_id"])]
        r["matches_baseline"] = ids == reference
        text, meta = text_metrics(tok, ids, r["lang"])
        r.update(meta)
        first = next((i for i, (a, b) in enumerate(zip(ids, reference)) if a != b), None)
        if first is None and len(ids) != len(reference):
            first = min(len(ids), len(reference))
        evidence.append(dict(repeat=r["repeat"], lang=r["lang"], prompt_id=r["prompt_id"],
                             k=r["k"], token_ids=ids, output=text,
                             matches_baseline=r["matches_baseline"],
                             first_divergence_token_0based=first, **meta))
    return evidence


class PassCounter:
    """Counts forward passes of a model (one per decoding step / verification)."""

    def __init__(self, model):
        self.n = 0
        model.register_forward_hook(self._hook)

    def _hook(self, *_):
        self.n += 1


def load(name):
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="cuda")
    model.eval()
    return model


def gpu_clock_mhz():
    """Current SM clock. Sampled OUTSIDE every timed region, so it cannot affect
    a measurement. Recorded per run because an ASUS power-profile change once
    dropped this box from 2580 to 930 MHz mid-sweep and silently ruined the
    wall-clock timings (tau was unaffected - it is a pure count ratio)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        return int(out)
    except Exception:
        return None


def set_draft_strategy(draft, k):
    """Pin the speculation strategy. Must run before EVERY assisted generate():
    transformers mutates assistant_confidence_threshold in place and the change
    persists on draft.generation_config across calls."""
    gc = draft.generation_config
    gc.num_assistant_tokens = int(k)
    gc.num_assistant_tokens_schedule = "constant"
    gc.assistant_confidence_threshold = 0.0   # disables early exit + ROC write-back


def encode(tok, prompt):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt").to("cuda")


# Qwen ships repetition_penalty 1.05 (3B) and 1.1 (0.5B) in generation_config.
# Set explicitly for target decoding. HF also reuses target generation settings
# and logits processors for the assistant; the draft's standalone default is
# not evidence that different penalties were used inside assisted generation.
#   1.0  = true argmax, but the 3B loops badly in Urdu ("yahan yahan yahan...")
#   1.05 = Qwen's intended setting for the target; readable output
# Changing it shifts the token distribution, so it can move tau as well as text
# quality. --rep-penalty makes that an explicit, reproducible choice.
GREEDY = dict(do_sample=False, temperature=None, top_p=None, top_k=None)


@torch.inference_mode()
def generate(target, tok, inputs, max_new, counter, draft=None, k=None, rep_penalty=1.05,
             prompt_lookup=False, max_ngram=3):
    """k=0/None -> plain decoding. k>0 -> speculation, by one of two drafters:
      draft model      : a second network proposes k tokens (assistant_model)
      prompt lookup    : an n-gram search over the current sequence proposes k
                         tokens with no model forward at all, so the per-round
                         draft cost is near zero rather than c times a target pass.
    Both are verified by the same target forward, so tau stays comparable."""
    kwargs = dict(max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
                  repetition_penalty=rep_penalty, **GREEDY)
    if prompt_lookup and k:
        kwargs["prompt_lookup_num_tokens"] = int(k)
        kwargs["max_matching_ngram_size"] = int(max_ngram)
    elif draft is not None:
        set_draft_strategy(draft, k)
        kwargs["assistant_model"] = draft
    counter.n = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = target.generate(**inputs, **kwargs)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new_ids = out[0, inputs["input_ids"].shape[1]:]
    return new_ids.tolist(), dt, counter.n


@torch.inference_mode()
def calibrate_pass_cost(target, draft, tok, counter, n=64, rep_penalty=1.05, samples=None):
    """End-to-end sec/token proxy, including prefill/bookkeeping, both resident.
    This is not an isolated kernel cost or a causal overhead measurement.
    Three interleaved repeats reduce sensitivity to one calibration transient.
    """
    inputs = encode(tok, "Explain how rain forms.")
    out = {"target": [], "draft": []}
    for name, model in (("target", target), ("draft", draft)):
        for _ in range(2):   # warm up this model's kernels
            model.generate(**inputs, max_new_tokens=8, min_new_tokens=8,
                           pad_token_id=tok.eos_token_id,
                           repetition_penalty=rep_penalty, **GREEDY)
    for rep in range(3):
        models = (("target", target), ("draft", draft))
        for name, model in (models if rep % 2 == 0 else models[::-1]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.generate(**inputs, max_new_tokens=n, min_new_tokens=n,
                           pad_token_id=tok.eos_token_id,
                           repetition_penalty=rep_penalty, **GREEDY)
            torch.cuda.synchronize()
            out[name].append((time.perf_counter() - t0) / n)
    counter.n = 0
    if samples is not None:
        samples.update(out)
    target_cost, draft_cost = st.median(out["target"]), st.median(out["draft"])
    return target_cost, draft_cost, draft_cost / target_cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--langs", nargs="+", default=["en", "hi", "ur"])
    ap.add_argument("--limit", type=int, default=None, help="prompts per language (default: all)")
    ap.add_argument("--k", nargs="+", type=int, default=[1, 2, 4, 6, 8],
                    help="maximum draft lengths to sweep; default HF K=20 has a confidence gate")
    ap.add_argument("--repeats", type=int, default=3, help="trials per condition; median reported")
    ap.add_argument("--seed", type=int, default=0, help="seed for condition shuffling")
    ap.add_argument("--rep-penalty", type=float, default=1.05,
                    help="repetition_penalty for target/assisted decoding. 1.0 removes the penalty but the 3B "
                         "loops in Urdu; 1.05 = Qwen's own setting for the target (default)")
    ap.add_argument("--drafter", choices=["model", "prompt-lookup"], default="model",
                    help="model: a 0.5B draft network. prompt-lookup: n-gram search over the "
                         "sequence, no draft forward, so draft cost per round is ~0")
    ap.add_argument("--max-ngram", type=int, default=3,
                    help="max n-gram length for --drafter prompt-lookup")
    ap.add_argument("--out", default="results_new")
    args = ap.parse_args()
    if args.repeats < 1 or args.max_new < 1 or (args.limit is not None and args.limit < 1):
        ap.error("repeats, max-new and limit must be positive")
    if any(k < 1 for k in args.k) or len(set(args.k)) != len(args.k):
        ap.error("k values must be positive and distinct")
    if any(lang not in LANG_NAMES for lang in args.langs) or len(set(args.langs)) != len(args.langs):
        ap.error("langs must be distinct values from en, hi, ur")
    if args.max_ngram < 1:
        ap.error("max-ngram must be positive")
    use_lookup = args.drafter == "prompt-lookup"
    out_dir = HERE / args.out
    if (out_dir / "raw.csv").exists():
        ap.error("Output already contains measurements; choose a new --out folder")

    assert torch.cuda.is_available(), "CUDA not available - check the venv's torch build."
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}")

    tok = AutoTokenizer.from_pretrained(args.target)
    print(f"Loading target {args.target} ...")
    target = load(args.target)
    if use_lookup:
        draft = None
        print("Drafter: prompt-lookup (n-gram). No draft model is loaded.")
    else:
        print(f"Loading draft  {args.draft} ...")
        draft = load(args.draft)

    used = torch.cuda.memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"VRAM after loading: {used:.1f} / {total:.1f} GB")
    if used > 0.85 * total:
        print("WARNING: VRAM nearly full. On Windows the driver silently spills into shared RAM and"
              " timings become meaningless. Re-run with --target Qwen/Qwen2.5-1.5B-Instruct.")

    counter = PassCounter(target)
    prompts = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))

    # Warm-up (CUDA kernels, caches) - not measured.
    warm = encode(tok, "Hello, how are you?")
    generate(target, tok, warm, 32, counter, rep_penalty=args.rep_penalty)
    generate(target, tok, warm, 32, counter, draft, k=args.k[0], rep_penalty=args.rep_penalty,
             prompt_lookup=use_lookup, max_ngram=args.max_ngram)

    print("\nCalibrating end-to-end generation cost per token (batch 1) ...")
    calibration_samples = {}
    if use_lookup:
        # No draft network exists, so there is no draft forward to calibrate. c is
        # set to 0 to mean "no draft model pass per round", NOT "drafting is free":
        # the n-gram search still costs host time, which lands in the measured
        # speculative throughput rather than in c.
        t_pass, _d, _c = calibrate_pass_cost(target, target, tok, counter,
                                             rep_penalty=args.rep_penalty,
                                             samples=calibration_samples)
        d_pass, c = 0.0, 0.0
    else:
        t_pass, d_pass, c = calibrate_pass_cost(target, draft, tok, counter,
                                         rep_penalty=args.rep_penalty, samples=calibration_samples)
    k0 = args.k[0]
    print(f"  target {t_pass * 1e3:.1f} ms/pass | draft {d_pass * 1e3:.1f} ms/pass | c = {c:.2f}")
    print(f"  a win needs tau > 1 + K*c, i.e. tau > {1 + k0 * c:.1f} at K={k0}")

    # Build the full condition list, then shuffle per repeat so thermal drift is
    # spread across conditions instead of always hitting whatever runs last.
    conditions = []
    for lang in args.langs:
        for i in range(len(prompts[lang][: args.limit])):
            conditions.append((lang, i, 0))                 # k=0 -> baseline
            for k in args.k:
                conditions.append((lang, i, k))

    out_dir.mkdir(parents=True, exist_ok=True)
    import platform
    import transformers
    manifest = dict(target=args.target, draft=args.draft, gpu=gpu,
                    python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, cuda=torch.version.cuda,
                    args=vars(args), target_revision=getattr(target.config, "_commit_hash", None),
                    draft_revision=getattr(draft.config, "_commit_hash", None) if draft is not None else None,
                    target_generation_config=target.generation_config.to_dict(),
                    draft_generation_config=draft.generation_config.to_dict() if draft is not None else None,
                    calibration="median of three 64-token generations per model; includes prefill",
                    calibration_seconds_per_token=calibration_samples,
                    measurement="synchronized end-to-end generation, tokenization excluded")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    rows, canonical, ids_by_row = [], {}, []
    rng = random.Random(args.seed)
    total_runs = len(conditions) * args.repeats
    done = 0
    t_start = time.perf_counter()

    for rep in range(args.repeats):
        order = conditions[:]
        rng.shuffle(order)
        for lang, i, k in order:
            inputs = encode(tok, prompts[lang][i])
            ids, dt, passes = generate(target, tok, inputs, args.max_new, counter,
                                       draft=(draft if (k and not use_lookup) else None),
                                       k=(k or None), rep_penalty=args.rep_penalty,
                                       prompt_lookup=(use_lookup and bool(k)),
                                       max_ngram=args.max_ngram)
            key = (lang, i)
            if k == 0 and key not in canonical:
                canonical[key] = ids
            done += 1
            tau = len(ids) / max(passes, 1)
            ids_by_row.append(ids)
            rows.append(dict(
                repeat=rep, lang=lang, prompt_id=i, k=k,
                drafter=("none" if k == 0 else args.drafter),
                mode=("baseline" if k == 0 else f"spec_k{k}"),
                tokens=len(ids), sec=dt, tps=len(ids) / dt,
                passes=passes, tau=tau,
                matches_baseline=None,   # resolved after the loop, see below
                sm_mhz=gpu_clock_mhz(),  # sampled outside the timed region
                wall=round(time.perf_counter() - t_start, 1),
            ))
            label = "baseline" if k == 0 else f"K={k}"
            print(f"  [{done:3d}/{total_runs}] {lang} p{i} {label:>9s}"
                  f" | {len(ids) / dt:6.1f} tok/s | {passes:4d} passes | tau {tau:.2f}")

    # Resolve identical-output checks only now. The run order is shuffled, so a
    # speculative run can happen before that prompt's first baseline; comparing
    # inside the loop would score those as "not identical".
    evidence = finalise_rows(rows, ids_by_row, canonical, tok)
    (out_dir / "run_outputs.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")

    # Texts + language check, from the canonical baseline output of each prompt.
    samples, meta = [], {}
    for (lang, i), ids in canonical.items():
        text, meta[(lang, i)] = text_metrics(tok, ids, lang)
        samples.append(dict(lang=lang, prompt_id=i, prompt=prompts[lang][i],
                            output=text, **meta[(lang, i)]))
    samples.sort(key=lambda s: (args.langs.index(s["lang"]), s["prompt_id"]))

    with open(out_dir / "raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out_dir / "outputs.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = summarise(rows, args, gpu, t_pass, d_pass, c)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report(summary, args)
    plot(summary, args, out_dir)
    print(f"\nSaved: {out_dir}")


def med(xs):
    return round(st.median(xs), 3)


def summarise(rows, args, gpu, t_pass, d_pass, c):
    """Median over repeats per (lang, prompt, k), then median over prompts."""
    ok = [r for r in rows if r["lang_ok"]]
    summary = dict(
        gpu=gpu, target=args.target, draft=args.draft, max_new=args.max_new,
        repeats=args.repeats, seed=args.seed, k_sweep=args.k,
        rep_penalty=args.rep_penalty,
        drafter=getattr(args, "drafter", "model"),
        max_ngram=(getattr(args, "max_ngram", None)
                   if getattr(args, "drafter", "model") == "prompt-lookup" else None),
        target_ms_per_pass=round(t_pass * 1e3, 2),
        draft_ms_per_pass=round(d_pass * 1e3, 2),
        c=round(c, 3),
        langs={},
    )
    for lang in args.langs:
        lr = [r for r in ok if r["lang"] == lang]
        all_lang = [r for r in rows if r["lang"] == lang]
        if not lr or not all_lang:
            continue
        pids = sorted({r["prompt_id"] for r in lr})
        base = {}
        for p in pids:
            b = [r["tps"] for r in lr if r["prompt_id"] == p and r["k"] == 0]
            if b:
                base[p] = st.median(b)
        if not base:
            continue
        drift = [r["tps"] for r in all_lang if r["k"] == 0]
        clocks = [r["sm_mhz"] for r in all_lang if r.get("sm_mhz")]
        entry = dict(
            n_prompts=len(base),
            sm_mhz_min=min(clocks) if clocks else None,
            sm_mhz_max=max(clocks) if clocks else None,
            sm_mhz_median=round(st.median(clocks)) if clocks else None,
            lang_ok_rate=round(len(lr) / len(all_lang), 3),
            base_tps=round(st.median(base.values()), 2),
            baseline_tps_min=round(min(drift), 2),
            baseline_tps_max=round(max(drift), 2),
            tokens_per_word=med([r["tokens_per_word"] for r in lr if r["k"] == 0]),
            chars_per_token=med([r["chars_per_token"] for r in lr if r["k"] == 0]),
            by_k={},
        )
        for k in args.k:
            kr = [r for r in lr if r["k"] == k and r["prompt_id"] in base]
            if not kr:
                continue
            speedups, taus = [], []
            for p in base:
                pr = [r for r in kr if r["prompt_id"] == p]
                if not pr:
                    continue
                speedups.append(st.median([r["tps"] for r in pr]) / base[p])
                taus.append(st.median([r["tau"] for r in pr]))
            if not speedups:
                continue
            tau_pooled = sum(r["tokens"] for r in kr) / max(sum(r["passes"] for r in kr), 1)
            entry["by_k"][str(k)] = dict(
                spec_tps=round(st.median(r["tps"] for r in kr), 2),
                speedup=med(speedups),
                speedup_mean=round(st.mean(speedups), 3),
                speedup_sd=round(st.pstdev(speedups), 3) if len(speedups) > 1 else 0.0,
                tau=med(taus),
                tau_pooled=round(tau_pooled, 3),
                predicted_speedup=round(tau_pooled / (1 + k * c), 3),
                identical_rate=round(sum(bool(r["matches_baseline"]) for r in kr) / len(kr), 2),
                n_runs=len(kr), n_prompts=len(speedups),
            )
        if entry["by_k"]:
            best = max(entry["by_k"], key=lambda k: entry["by_k"][k]["speedup"])
            entry["best_k"] = int(best)
            entry["best_speedup"] = entry["by_k"][best]["speedup"]
        summary["langs"][lang] = entry
    return summary


def report(summary, args):
    print("\n=== End-to-end generation cost proxy (batch 1) ===")
    print(f"target {summary['target_ms_per_pass']:.1f} ms/pass | "
          f"draft {summary['draft_ms_per_pass']:.1f} ms/pass | c = {summary['c']:.2f}")
    print(f"\n=== Per language (median over prompts, {summary['repeats']} repeats each) ===")
    for lang, s in summary["langs"].items():
        print(f"\n{LANG_NAMES[lang]}  (n={s['n_prompts']} prompts,"
              f" script-screen run pass rate {s['lang_ok_rate']:.0%})")
        print(f"  normal {s['base_tps']:.1f} tok/s"
              f"  (baseline spread {s['baseline_tps_min']:.1f}-{s['baseline_tps_max']:.1f} tok/s)")
        if s.get("sm_mhz_median"):
            warn = "   <-- GPU DOWNCLOCKED MID-RUN, timings unreliable" \
                if s["sm_mhz_min"] < 0.7 * s["sm_mhz_max"] else ""
            print(f"  GPU clock {s['sm_mhz_min']}-{s['sm_mhz_max']} MHz"
                  f" (median {s['sm_mhz_median']}){warn}")
        print(f"  tokens/word {s['tokens_per_word']:.2f} | chars/token {s['chars_per_token']:.2f}")
        print(f"  {'K':>3s} {'spec tok/s':>11s} {'speedup':>8s} {'tau':>6s} {'tau pooled':>11s}"
              f" {'predicted':>10s} {'identical':>10s}")
        for k, d in s["by_k"].items():
            print(f"  {k:>3s} {d['spec_tps']:>11.1f} {d['speedup']:>7.2f}x {d['tau']:>6.2f}"
                  f" {d['tau_pooled']:>11.2f} {d['predicted_speedup']:>9.2f}x"
                  f" {d['identical_rate']:>9.0%}")
        if "best_k" in s:
            tail = "" if s["best_speedup"] > 1 else "   (still slower than normal decoding)"
            print(f"  best: K={s['best_k']} at {s['best_speedup']:.2f}x{tail}")
    wins = [s["best_speedup"] for s in summary["langs"].values() if "best_speedup" in s]
    if wins and max(wins) <= 1:
        print(f"\nNo tested K beat median baseline throughput (best {max(wins):.2f}x). With c = {summary['c']:.2f},"
              f" a win needs tau > 1 + K*c, and the measured tau never gets there."
              f"\nThis cost model is approximate; overhead sources were not profiled."
              f" Language comparisons describe this model pair and these prompts.")


def plot(summary, args, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    langs = [l for l in args.langs if l in summary["langs"]]
    if not langs:
        return
    colors = {"en": "#4C6EF5", "hi": "#F59F00", "ur": "#E8590C"}

    # --- main slide chart: speedup vs K, and tau vs K -----------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=200)
    for l in langs:
        by_k = summary["langs"][l]["by_k"]
        ks = sorted(int(k) for k in by_k)
        if not ks:
            continue
        ax1.plot(ks, [by_k[str(k)]["speedup"] for k in ks], "o-",
                 color=colors.get(l), label=LANG_NAMES[l])
        ax2.plot(ks, [by_k[str(k)]["tau_pooled"] for k in ks], "o-",
                 color=colors.get(l), label=LANG_NAMES[l])
    ax1.axhline(1.0, color="#868E96", lw=1, ls="--")
    ax1.text(0.02, 1.01, "no speedup", transform=ax1.get_yaxis_transform(),
             fontsize=8, color="#868E96", va="bottom")
    ax1.set_xlabel("K (draft tokens per round)")
    ax1.set_ylabel("Speedup vs normal decoding")
    ax1.set_title("Speedup", fontsize=10)
    ax2.set_xlabel("K (draft tokens per round)")
    ax2.set_ylabel("tau (tokens per target pass)")
    ax2.set_title("Tokens per target pass (includes bonus token)", fontsize=10)
    for ax in (ax1, ax2):
        ax.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"{args.draft.split('/')[-1]} -> {args.target.split('/')[-1]}"
                 f" on {summary['gpu']}   (c = {summary['c']:.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "sweep.png")
    plt.close(fig)

    # --- best-K bar chart, for the README -----------------------------------
    have = [l for l in langs if "best_k" in summary["langs"][l]]
    if not have:
        return
    vals = [summary["langs"][l]["best_speedup"] for l in have]
    bks = [summary["langs"][l]["best_k"] for l in have]
    sds = [summary["langs"][l]["by_k"][str(b)]["speedup_sd"] for l, b in zip(have, bks)]
    taus = [summary["langs"][l]["by_k"][str(b)]["tau_pooled"] for l, b in zip(have, bks)]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    bars = ax.bar([LANG_NAMES[l] for l in have], vals, yerr=sds, capsize=4,
                  color=[colors.get(l, "#4C6EF5") for l in have], edgecolor="none", width=0.55)
    ax.axhline(1.0, color="#868E96", lw=1, ls="--")
    ax.text(len(have) - 0.5, 1.0, " no speedup", va="bottom", ha="right",
            fontsize=8, color="#868E96")
    for b, v, t, bk, sd in zip(bars, vals, taus, bks, sds):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.04,
                f"{v:.2f}x\nK={bk}, tau {t:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Speedup vs normal decoding (best K)")
    ax.set_ylim(0, max(max(vals) * 1.45 + 0.2, 1.15))
    ax.set_title(f"Speculative decoding by language, best K per language\n"
                 f"{args.draft.split('/')[-1]} -> {args.target.split('/')[-1]}, {summary['gpu']}",
                 fontsize=9)
    fig.text(0.5, 0.01, "Error bars: SD across prompt speedup ratios; not a confidence interval", ha="center", fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "speedup.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
