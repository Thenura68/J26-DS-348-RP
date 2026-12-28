"""C3 Milestone 3: ToyBackbone vs STDPFallbackBackbone on the five Milestone 2 seed pairs.

Same synthetic data, same subject-wise split, same PersonalSNNAdapter, same training config: only
the backbone changes (run_toy_experiment is shared with scripts/c3_toy_train.py). The fallback is
re-fitted for every data seed, on that seed's TRAINING subjects only. Synthetic data only.

Run from the repo root (about 3–4 minutes on an M1 CPU):
    python scripts/c3_compare_backbones.py [--epochs 25]
Prints one Markdown table per run and a summary, ready to paste into the report.
"""

from __future__ import annotations

import argparse
import statistics

from snn_depression.c3_adapter import run_toy_experiment
from snn_depression.c3_adapter.experiment import BACKBONES
from snn_depression.common.config import load_config

# (training seed, data seed): exactly the robustness runs of Milestone 2 (PROGRESS.md §4.5).
SEED_PAIRS = ((42, 0), (1, 0), (42, 1), (7, 2), (3, 3))


def _mean_sd(values: list[float]) -> str:
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="c3_adapter")
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    rows: list[dict] = []
    for train_seed, data_seed in SEED_PAIRS:
        for kind in BACKBONES:
            r = run_toy_experiment(cfg, kind, data_seed=data_seed, train_seed=train_seed)
            h = r["history"]
            rows.append({
                "train_seed": train_seed, "data_seed": data_seed, "backbone": kind,
                "train_acc": h["train"][-1]["accuracy"],
                "test_acc": h["test"][-1]["accuracy"],
                "test_f1": h["test"][-1]["macro_f1"],
                "silent": h["n_silent_test"], "n_test": h["test"][-1]["n"],
                "probe_acc": r["probe"]["accuracy"],
                "subject_acc": r["subject_probe"]["accuracy"],
                "fit_s": r["fit_seconds"], "train_s": r["train_seconds"],
            })
            print(f"  done: train seed {train_seed}, data seed {data_seed}, {kind:<8} "
                  f"test acc {rows[-1]['test_acc']:.3f}  "
                  f"({r['fit_seconds'] + r['train_seconds']:.0f} s)",
                  flush=True)

    print("\n| train seed | data seed | backbone | train acc | test acc | test F1 "
          "| silent test windows "
          "| probe acc (features) | STDP fit (s) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        print(f"| {x['train_seed']} | {x['data_seed']} | {x['backbone']} | {x['train_acc']:.3f} | "
              f"{x['test_acc']:.3f} | {x['test_f1']:.3f} | {x['silent']} / {x['n_test']} | "
              f"{x['probe_acc']:.3f} | {x['fit_s']:.1f} |")

    print("\nSummary over the 5 seed pairs (mean ± sample std)")
    print("| backbone | test acc | test F1 | silent test windows (total) | probe acc "
          "| subject probe |")
    print("|---|---|---|---|---|---|")
    by = {k: [x for x in rows if x["backbone"] == k] for k in BACKBONES}
    for kind, xs in by.items():
        print(f"| {kind} | {_mean_sd([x['test_acc'] for x in xs])} | "
              f"{_mean_sd([x['test_f1'] for x in xs])} | {sum(x['silent'] for x in xs)} | "
              f"{_mean_sd([x['probe_acc'] for x in xs])} | "
              f"{_mean_sd([x['subject_acc'] for x in xs])} |")

    diffs = [f["test_acc"] - t["test_acc"] for t, f in zip(by["toy"], by["fallback"])]
    better = sum(d > 0 for d in diffs)
    print(f"\nPaired difference fallback − toy in test accuracy: "
          f"mean {statistics.mean(diffs):+.3f} "
          f"(per pair: {', '.join(f'{d:+.3f}' for d in diffs)}); fallback better in {better} of "
          f"{len(diffs)} pairs. Five pairs with 6 test subjects each are too few for a "
          f"significance claim.")


if __name__ == "__main__":
    main()
