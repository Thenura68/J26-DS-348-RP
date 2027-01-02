from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from snn_depression.c2_global_snn.trainer import (
    ABLATION_MODES,
    TrainingConfig,
    load_binary_spike_dataset,
    run_kfold_experiment,
)
from snn_depression.common.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Component 2 GlobalSNNBackbone (2-class HC vs MDD)."
    )
    parser.add_argument(
        "--dataset",
        default="mumtaz",
        choices=["mumtaz", "tdbrain", "modma", "synthetic"],
        help="Dataset profile to train and evaluate on (2 classes: HC vs MDD).",
    )
    parser.add_argument(
        "--ablation",
        default="full_engine",
        choices=[*ABLATION_MODES, "all"],
        help="SNN ablation mode or 'all' to benchmark all 4 configurations.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override supervised epochs per fold.")
    parser.add_argument("--stdp-epochs", type=int, default=None, help="Override STDP pre-training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override mini-batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override Adam learning rate.")
    parser.add_argument("--reservoir-size", type=int, default=None, help="Override reservoir neuron count.")
    parser.add_argument(
        "--loss",
        default=None,
        choices=["mse_rate", "ce_count"],
        help="SNN classification loss ('mse_rate' avoids readout saturation).",
    )
    parser.add_argument("--n-splits", type=int, default=None, help="Number of subject-wise stratified CV folds.")
    parser.add_argument("--rate-reg", type=float, default=None, help="Override firing-rate regularization weight.")
    parser.add_argument("--no-class-weight", action="store_true", help="Disable inverse-frequency class weighting.")
    parser.add_argument("--no-cache", action="store_true", help="Disable saving encoded dataset cache.")
    parser.add_argument("--max-subjects", type=int, default=None, help="Cap number of subjects loaded.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Optional override for dataset root.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Writable directory for encoded .pt spike caches.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional override for output directory.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing completed/epoch checkpoints.")
    parser.add_argument(
        "--folds",
        default="all",
        help="Comma/space-separated 1-based fold indices to run (e.g. '1,2'), or 'all'.",
    )
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda.")
    return parser.parse_args()


def _parse_folds_arg(raw: str) -> list[int] | None:
    text = raw.strip().lower()
    if not text or text == "all":
        return None
    parts = [p for chunk in text.split(",") for p in chunk.split() if p]
    return [int(p) for p in parts]


def main() -> None:
    args = parse_args()
    raw_cfg = load_config("c2_global_snn")
    base_cfg = TrainingConfig.from_config(raw_cfg)

    overrides = {}
    if args.epochs is not None:
        overrides["max_epochs"] = args.epochs
    if args.stdp_epochs is not None:
        overrides["stdp_pretrain_epochs"] = args.stdp_epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.reservoir_size is not None:
        overrides["reservoir_size"] = args.reservoir_size
    if args.loss is not None:
        overrides["loss_type"] = args.loss
    if args.n_splits is not None:
        overrides["n_splits"] = args.n_splits
    if args.rate_reg is not None:
        overrides["rate_reg_weight"] = args.rate_reg
    if args.no_class_weight:
        overrides["class_weighted"] = False

    if overrides:
        base_cfg = replace(base_cfg, **overrides)

    print(f"[C2] Loading dataset: {args.dataset} (2-class HC vs MDD)...")
    dataset = load_binary_spike_dataset(
        args.dataset,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        max_subjects=args.max_subjects,
        cache=not args.no_cache,
        seed=base_cfg.seed,
    )
    sample_sid = dataset["subjects"][0]
    sample_dtype = dataset["all_spikes"][sample_sid].dtype
    rss_msg = ""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
                rss_msg = f" | rss={rss_kb / 1024:.0f} MB"
                break
    except OSError:
        pass
    print(
        f"[C2] Loaded {len(dataset['subjects'])} subjects | "
        f"spike_channels={dataset.get('spike_channels')} | dtype={sample_dtype}{rss_msg} | loss={base_cfg.loss_type}"
    )

    folds_to_run = _parse_folds_arg(args.folds)
    modes = list(ABLATION_MODES) if args.ablation == "all" else [args.ablation]
    for mode in modes:
        mode_cfg = replace(base_cfg, ablation_mode=mode)
        print(f"\n[C2] Running {mode_cfg.n_splits}-fold CV for mode='{mode}' (folds={args.folds})...")
        report = run_kfold_experiment(
            dataset,
            mode_cfg,
            dataset_name=args.dataset,
            output_dir=args.output_dir,
            resume=not args.no_resume,
            folds_to_run=folds_to_run,
            device=args.device,
        )
        agg = report["aggregate"]
        acc = agg.get("acc", {})
        f1 = agg.get("f1", {})
        sp = agg.get("sparsity", {})
        subj_acc = agg.get("subject_acc", {})
        lat = agg.get("latency_ms", {})
        eng = agg.get("energy_savings_vs_ann", {})
        print(
            f"[C2] {mode} DONE -> "
            f"Win Acc: {acc.get('mean', 0.0)*100:.2f}% ± {acc.get('std', 0.0)*100:.2f}% | "
            f"Macro-F1: {f1.get('mean', 0.0):.3f} ± {f1.get('std', 0.0):.3f} | "
            f"Subj Acc: {subj_acc.get('mean', 0.0)*100:.2f}% | "
            f"Sparsity: {sp.get('mean', 0.0)*100:.1f}% | "
            f"CPU: {lat.get('mean', 0.0):.1f} ms | "
            f"Energy: {eng.get('mean', 0.0):.1f}x vs ANN"
        )
        print(f"[C2] Best checkpoint: {report['best_checkpoint']}")


if __name__ == "__main__":
    main()
