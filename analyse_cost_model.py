"""Residual analysis of the approximate cost model, from saved data only.

DATA_REVIEW.md records that `speedup ~= tau / (1 + K*c)` reaches 8.3% relative
error against the final medians. That is a single worst case. This script asks a
different question: is the remaining error random, or does it have structure?

Structure matters for interpretation. Random scatter means the model is simply
imprecise. A systematic sign that varies with K or with tau means the model is
missing a term, and the shape of the miss says something about what the term is.

CPU only. Reads saved summaries; runs no models and makes no GPU measurement.
Writes analysis/cost_model_residuals.json.

    python analyse_cost_model.py              # results_rp105 (final run)
    python analyse_cost_model.py results      # earlier run
"""
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = ("en", "hi", "ur")


def pearson(xs, ys):
    """Pearson r. Returns None when either series has no spread."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sxx * syy) ** 0.5


def collect(summary):
    """One record per (language, K) cell present in the summary."""
    c = summary["c"]
    out = []
    for lang in LANGS:
        entry = summary["langs"].get(lang)
        if not entry:
            continue
        for k_str, d in entry["by_k"].items():
            k = int(k_str)
            tau = d["tau_pooled"]
            observed = d["speedup"]
            if observed <= 0 or tau <= 0:
                continue
            predicted = tau / (1 + k * c)
            out.append(dict(
                lang=lang, k=k, tau_pooled=tau,
                predicted=predicted, observed=observed,
                abs_error=predicted - observed,
                rel_error=(predicted - observed) / observed,
                rounds_per_token=1.0 / tau,
            ))
    return c, out


def analyse(name):
    summary = json.loads((HERE / name / "summary.json").read_text(encoding="utf-8"))
    c, rec = collect(summary)
    rel = [r["rel_error"] for r in rec]

    by_k, by_lang = {}, {}
    for k in sorted({r["k"] for r in rec}):
        e = [r["rel_error"] for r in rec if r["k"] == k]
        by_k[str(k)] = dict(mean=st.mean(e), min=min(e), max=max(e), n=len(e))
    for lang in LANGS:
        e = [r["rel_error"] for r in rec if r["lang"] == lang]
        if e:
            by_lang[lang] = dict(mean=st.mean(e), min=min(e), max=max(e), n=len(e))

    # Competing descriptions of the same residuals.
    r_rounds = pearson([r["rounds_per_token"] for r in rec], rel)
    r_k = pearson([float(r["k"]) for r in rec], rel)

    return dict(
        dataset=name,
        c=c,
        drafter=summary.get("drafter", "model"),
        rep_penalty=summary.get("rep_penalty"),
        n_cells=len(rec),
        signed_mean_rel_error=st.mean(rel),
        mean_abs_rel_error=st.mean(abs(x) for x in rel),
        max_abs_rel_error=max(abs(x) for x in rel),
        cells_over_predicted=sum(1 for x in rel if x > 0),
        by_k=by_k,
        by_lang=by_lang,
        corr_rel_error_vs_rounds_per_token=r_rounds,
        corr_rel_error_vs_k=r_k,
        cells=rec,
    )


def report(a):
    print(f"\n=== {a['dataset']}  (c = {a['c']:.3f}, drafter = {a['drafter']}) ===")
    print(f"{'lang':<5}{'K':>3}{'tau_pooled':>12}{'predicted':>11}{'observed':>10}{'rel.err':>10}")
    for r in a["cells"]:
        print(f"{r['lang']:<5}{r['k']:>3}{r['tau_pooled']:>12.3f}"
              f"{r['predicted']:>11.3f}{r['observed']:>10.3f}{r['rel_error'] * 100:>9.1f}%")

    print(f"\nover-predicted in {a['cells_over_predicted']}/{a['n_cells']} cells; "
          f"signed mean {a['signed_mean_rel_error'] * 100:+.2f}%, "
          f"mean |error| {a['mean_abs_rel_error'] * 100:.2f}%, "
          f"max |error| {a['max_abs_rel_error'] * 100:.2f}%")

    print("\nby K:    ", "  ".join(f"K={k} {v['mean'] * 100:+.1f}%" for k, v in a["by_k"].items()))
    print("by lang: ", "  ".join(f"{l} {v['mean'] * 100:+.1f}%" for l, v in a["by_lang"].items()))

    rr, rk = a["corr_rel_error_vs_rounds_per_token"], a["corr_rel_error_vs_k"]
    if rr is not None and rk is not None:
        print(f"\nresidual vs rounds-per-token (1/tau): r = {rr:+.3f}  (r^2 = {rr * rr:.3f})")
        print(f"residual vs K                       : r = {rk:+.3f}  (r^2 = {rk * rk:.3f})")

    print("""
Reading this:
  A positive residual means the model predicted more speedup than was measured.
  The model charges K draft passes plus one target pass per round. Any cost that
  is paid once per round regardless of K - candidate assembly, cache rollback,
  verification bookkeeping - is absent from it. Such a cost would be spread over
  fewer tokens when tau is low, so it would show up as a positive residual that
  grows as rounds-per-token grows.

Limits:
  One cell per (language, K), so very few points, and the same ten questions are
  reused across every K, so the cells are not independent. These correlations are
  descriptive of this dataset. They are consistent with a missing per-round term;
  they do not establish one, and they do not identify what it is. A profiler trace
  (FUTURE_WORK.md section 3) is what would settle it.""")


def compare(results):
    """Does the residual structure replicate across runs? If it does not, the
    structure is a property of one dataset and must not be read as mechanism."""
    print()
    print("=== cross-run replication ===")
    print(f"{'dataset':<16}{'c':>7}{'signed mean':>14}{'r(1/tau)':>11}{'r(K)':>9}")
    for a in results:
        rr = a["corr_rel_error_vs_rounds_per_token"]
        rk = a["corr_rel_error_vs_k"]
        print(f"{a['dataset']:<16}{a['c']:>7.3f}{a['signed_mean_rel_error'] * 100:>13.2f}%"
              f"{rr:>11.3f}{rk:>9.3f}")

    signs = {a["signed_mean_rel_error"] > 0 for a in results}
    corrs = {a["corr_rel_error_vs_rounds_per_token"] > 0 for a in results}
    agree_sign = len(signs) == 1
    agree_corr = len(corrs) == 1

    print()
    if agree_sign and agree_corr:
        print("Residual sign and the rounds-per-token correlation agree across runs.")
        print("Still descriptive, but at least it is not an artefact of a single dataset.")
    else:
        print("DOES NOT REPLICATE.")
        if not agree_sign:
            print("  The mean residual changes sign between runs: the model over-predicts")
            print("  in one and under-predicts in the other.")
        if not agree_corr:
            print("  The rounds-per-token correlation changes sign between runs, so the")
            print("  'missing fixed per-round cost' reading is not supported once tested")
            print("  on the second dataset.")
        print("  Conclusion: the residual is not stable enough to carry an interpretation.")
        print("  This supports DATA_REVIEW.md's existing caution that agreement between")
        print("  tau/(1+K*c) and the measurements does not demonstrate the mechanism.")
        print("  The runs also differ in c and in clock stability, so they are not a")
        print("  controlled comparison of the residual either.")


def main():
    names = sys.argv[1:] or ["results_rp105"]
    results = []
    for name in names:
        if not (HERE / name / "summary.json").exists():
            raise SystemExit(f"no summary.json in {name}/")
        a = analyse(name)
        report(a)
        results.append(a)

    if len(results) > 1:
        compare(results)

    out = HERE / "analysis" / "cost_model_residuals.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out.relative_to(HERE)}. No models or GPU measurements were used.")


if __name__ == "__main__":
    main()
