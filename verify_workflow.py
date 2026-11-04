"""Focused CPU checks of the changed benchmark and notebook workflow."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import torch

from audit_data import load_rows
from benchmark import finalise_rows, generate, plot, summarise

HERE = Path(__file__).resolve().parent


def main():
    for name in ("benchmark.py", "audit_data.py", "refresh_notebooks.py", "probe_correctness.py"):
        ast.parse((HERE / name).read_text(encoding="utf-8"))
    for name in ("benchmark.ipynb", "benchmark_kaggle.ipynb", "benchmark_kaggle_7b.ipynb"):
        nb = json.loads((HERE / name).read_text(encoding="utf-8"))
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                # Compile notebook shell magics as pass; do not install anything.
                src = "".join(cell["source"])
                src = "\n".join("pass" if s.lstrip().startswith("!") else s for s in src.splitlines())
                compile(src, f"{name}:cell{i}", "exec")
                assert cell["execution_count"] is None and not cell["outputs"]
    # Independent saved-data audit already verifies summary arithmetic. Here
    # verify the production aggregator on real rows and documented precision.
    for name in ("results", "results_rp105"):
        saved = json.loads((HERE / name / "summary.json").read_text(encoding="utf-8"))
        args = SimpleNamespace(target=saved["target"], draft=saved["draft"], max_new=saved["max_new"],
                               repeats=saved["repeats"], seed=saved["seed"], k=saved["k_sweep"],
                               rep_penalty=saved.get("rep_penalty", 1.0), langs=["en", "hi", "ur"])
        rows = load_rows(HERE / name / "raw.csv")
        actual = summarise(rows, args, saved["gpu"], saved["target_ms_per_pass"] / 1000,
                           saved["draft_ms_per_pass"] / 1000, saved["c"])
        for lang in args.langs:
            for k in args.k:
                a, b = actual["langs"][lang]["by_k"][str(k)], saved["langs"][lang]["by_k"][str(k)]
                for metric in ("speedup", "tau", "tau_pooled", "identical_rate"):
                    assert abs(a[metric] - b[metric]) <= 0.00101, (name, lang, k, metric, a[metric], b[metric])
        if name == "results_rp105":
            # Draw derived charts; the historical result artifacts are unchanged.
            plot(saved, args, HERE / "analysis")
    # Regression: baseline-script metadata must never be copied over a divergent
    # speculative output. Record token substitutions and prefix length changes.
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "بارش" if ids == [1, 2] else "English"
    rows = [dict(lang="ur", prompt_id=0, repeat=0, k=0),
            dict(lang="ur", prompt_id=0, repeat=0, k=2),
            dict(lang="ur", prompt_id=0, repeat=1, k=2)]
    evidence = finalise_rows(rows, [[1, 2], [1, 3], [1, 2, 4]], {("ur", 0): [1, 2]}, Tokenizer())
    assert rows[0]["lang_ok"] and not rows[1]["lang_ok"]
    assert [r["matches_baseline"] for r in rows] == [True, False, False]
    assert [r["first_divergence_token_0based"] for r in evidence] == [None, 1, 2]
    assert evidence[1]["token_ids"] == [1, 3]
    # Drafter selection: verify which kwargs reach target.generate() for each
    # mode, without a GPU. prompt-lookup must pass prompt_lookup_num_tokens and
    # never assistant_model; the draft-model path must do the opposite.
    class FakeOut:
        def __getitem__(self, idx):
            return SimpleNamespace(tolist=lambda: [7, 8, 9])

    class FakeTarget:
        def __init__(self):
            self.seen = None

        def generate(self, **kwargs):
            self.seen = kwargs
            return FakeOut()

    class FakeDraft:
        def __init__(self):
            self.generation_config = SimpleNamespace()

    fake_tok = SimpleNamespace(eos_token_id=0)
    fake_inputs = {"input_ids": SimpleNamespace(shape=(1, 5))}
    counter = SimpleNamespace(n=0)
    # generate() synchronises around the timed region. This check is about which
    # kwargs are built, not about timing, and must run on a machine with no GPU,
    # so stub the sync here rather than weakening the measurement path.
    real_sync = torch.cuda.synchronize
    torch.cuda.synchronize = lambda *a, **k: None
    try:

        tgt = FakeTarget()
        generate(tgt, fake_tok, fake_inputs, 16, counter, draft=None, k=4,
                 prompt_lookup=True, max_ngram=3)
        assert tgt.seen["prompt_lookup_num_tokens"] == 4, tgt.seen
        assert tgt.seen["max_matching_ngram_size"] == 3, tgt.seen
        assert "assistant_model" not in tgt.seen, "prompt-lookup must not load a draft model"

        tgt, drf = FakeTarget(), FakeDraft()
        generate(tgt, fake_tok, fake_inputs, 16, counter, draft=drf, k=4, prompt_lookup=False)
        assert tgt.seen["assistant_model"] is drf, tgt.seen
        assert "prompt_lookup_num_tokens" not in tgt.seen, tgt.seen
        # the draft strategy must still be pinned on every call
        assert drf.generation_config.num_assistant_tokens == 4
        assert drf.generation_config.assistant_confidence_threshold == 0.0

        tgt = FakeTarget()
        generate(tgt, fake_tok, fake_inputs, 16, counter, draft=None, k=0, prompt_lookup=True)
        assert "prompt_lookup_num_tokens" not in tgt.seen, "k=0 must stay a plain baseline"
        assert "assistant_model" not in tgt.seen, tgt.seen
    finally:
        torch.cuda.synchronize = real_sync

    probe_path = HERE / "analysis" / "correctness_probe.json"
    if probe_path.exists():
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        tensors = torch.load(HERE / "analysis" / "correctness_probe_logits.pt", map_location="cpu", weights_only=True)
        scores = probe["scores"]
        assert int(tensors["baseline_processed"].argmax()) == scores["baseline_selected_id"]
        assert int(tensors["speculative_processed"].argmax()) == scores["speculative_selected_id"]
        assert probe["baseline_repeat_matches"] and probe["speculative_repeat_matches"]
        assert scores["argmax_reconstruction_matches"] and probe["same_cache_shape_control"]["rank_changed"]
    print("PASS: compilation, real-data aggregation, per-output screening, "
          "divergence evidence and drafter-mode kwargs.")
    print("Derived charts saved to analysis/. No models or GPU experiments were run.")


if __name__ == "__main__":
    main()
