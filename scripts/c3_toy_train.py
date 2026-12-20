"""C3 Milestones 2–3: toy end-to-end run on SYNTHETIC data.

synthetic spike trains → frozen backbone → PersonalSNNAdapter → training loop → shared metrics.
  --backbone toy       fixed random LIF reservoir (ToyBackbone), never trained — the Milestone 2 run
  --backbone fallback  C3's own STDP backbone (STDPFallbackBackbone), fitted WITHOUT labels on the
                       training subjects' windows only, then frozen
Shows that the training machinery works; says nothing about real EEG accuracy.

Run from the repo root:
    python scripts/c3_toy_train.py [--backbone toy|fallback] [--data-seed 0] [--seed 42]
                                   [--epochs 25]
The defaults (toy backbone, both seeds from the config) reproduce the Milestone 2 result.
"""

from __future__ import annotations

import argparse

from snn_depression.c3_adapter import run_toy_experiment
from snn_depression.c3_adapter.experiment import BACKBONES
from snn_depression.common.config import load_config
from snn_depression.common.contracts import CLASS_NAMES, FEATURE_DIM
from snn_depression.evaluation.profiling import count_parameters, trainable_ratio


def _print_backbone_report(r: dict) -> None:
    """STDP fit summary, feature health (no labels) and the probes (labels only to evaluate)."""
    n_train = len(r["train"])
    if r["backbone_kind"] == "toy":
        print("Backbone: ToyBackbone (fixed random LIF reservoir, never trained)")
    else:
        fit = r["fit_history"]
        print(f"Backbone: STDPFallbackBackbone (unsupervised STDP, no labels), fitted on the "
              f"{n_train} TRAINING windows only")
        print(f"  STDP fit: {len(fit)} epochs in {r['fit_seconds']:.1f} s")
        print(f"  {'epoch':>5}  {'weight change':>13}  {'silent':>6}  {'max rate':>8}  "
              f"{'V_th range':>11}")
        for h in fit:
            print(f"  {h['epoch']:>5}  {h['weight_change']:>13.3f}  "
                  f"{100 * h['silent_fraction']:>5.1f}%  "
                  f"{h['rate_max']:>8.3f}  {h['threshold_min']:>5.2f}–{h['threshold_max']:<5.2f}")

    tr, te = r["health_train"], r["health_test"]
    print("\nFeature health (no labels)                  train windows      test windows")

    def row(name: str, fmt) -> None:
        print(f"  {name:<40}  {fmt(tr):>15}  {fmt(te):>15}")

    row("silent neurons", lambda h: f"{100 * h['silent_fraction']:.1f}%")
    row("firing rate per step: mean", lambda h: f"{h['rate_mean']:.3f}")
    row("                      min – max", lambda h: f"{h['rate_min']:.3f} – {h['rate_max']:.3f}")
    row("active features per step", lambda h: f"{h['spikes_per_step']:.1f}")
    row("neurons that vary between windows", lambda h: f"{100 * h['varying_fraction']:.1f}%")
    row("window variation (std of rate)", lambda h: f"{h['window_variation']:.4f}")
    row("neuron offset (std of mean rates)", lambda h: f"{h['neuron_offset']:.4f}")
    row("near-duplicate neurons (r > 0.95)", lambda h: f"{100 * h['duplicate_fraction']:.1f}%")
    row("highest correlation between 2 neurons", lambda h: f"{h['corr_max']:.3f}")

    pi, pf = r["probe_input"], r["probe"]
    print("\nLinear probe: labels used ONLY to evaluate; fitted on training windows, scored on the "
          "held-out subjects")
    print(f"  raw input spikes [B, T, {r['train'].spikes.shape[2]}]   test accuracy "
          f"{pi['accuracy']:.3f}   macro-F1 {pi['macro_f1']:.3f}")
    print(f"  backbone features [B, T', {FEATURE_DIM}]  test accuracy "
          f"{pf['accuracy']:.3f}   macro-F1 {pf['macro_f1']:.3f}")
    si, sf = r["subject_probe_input"], r["subject_probe"]
    print(f"Subject-identity probe (which training subject? chance {sf['chance']:.3f}): "
          f"raw input {si['accuracy']:.3f}, backbone features {sf['accuracy']:.3f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="c3_adapter")
    parser.add_argument("--backbone", choices=BACKBONES, default="toy",
                        help="toy = Milestone 2 ToyBackbone; fallback = STDPFallbackBackbone (M3)")
    parser.add_argument("--data-seed", type=int, default=None,
                        help="data seed: subjects, held-out split, backbone weights "
                             "(default: config)")
    parser.add_argument("--seed", type=int, default=None, help="training seed (default: config)")
    parser.add_argument("--epochs", type=int, default=None, help="override training.epochs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    train_cfg = cfg["training"]
    syn = cfg["synthetic"]
    seed = train_cfg["seed"] if args.seed is None else args.seed
    data_seed = syn["seed"] if args.data_seed is None else args.data_seed

    print("C3 toy training on SYNTHETIC data (no claim about real EEG)")
    print(f"  backbone {args.backbone}   data seed {data_seed}   training seed {seed}   "
          "(running…)\n")
    # Data and backbone come from the data seed; the adapter's initial weights from the training
    # seed (set inside run_toy_experiment just before the adapter is built), so a run is fully
    # reproducible from the two seeds.
    r = run_toy_experiment(cfg, args.backbone, data_seed=data_seed, train_seed=seed)
    train, test, history, adapter, backbone = (
        r["train"], r["test"], r["history"], r["adapter"], r["backbone"]
    )

    n_train_subj = len(train.subject_ids.unique())
    n_test_subj = len(test.subject_ids.unique())
    print(f"  windows: {len(train)} train / {len(test)} test   subjects: {n_train_subj} train / "
          f"{n_test_subj} test (no overlap)")
    print(f"  spike train [B, T, C_spk] = [B, {syn['n_steps']}, {syn['n_channels']}]   "
          f"features [B, T', 256] = [B, {syn['n_steps']}, 256]")
    print(f"  loss {train_cfg['loss']} (correct {train_cfg['correct_rate']}, incorrect "
          f"{train_cfg['incorrect_rate']})   epochs {train_cfg['epochs']}   lr {train_cfg['lr']}   "
          f"batch {train_cfg['batch_size']}   seed {seed}\n")
    _print_backbone_report(r)

    print(f"{'epoch':>5}  {'loss':>8}  {'train acc':>9}  {'test acc':>8}  {'test F1':>7}  "
          f"{'min V_th':>8}")
    print(f"{0:>5}  {history['loss'][0]:>8.3f}  {'(before training)':>27}")
    for epoch, (loss, tr, te, vth) in enumerate(
        zip(history["loss"][1:], history["train"], history["test"], history["min_threshold"]), 1
    ):
        print(f"{epoch:>5}  {loss:>8.3f}  {tr['accuracy']:>9.3f}  {te['accuracy']:>8.3f}  "
              f"{te['macro_f1']:>7.3f}  {vth:>8.3f}")

    final = history["test"][-1]
    counts = test.labels.bincount(minlength=len(CLASS_NAMES))
    majority = counts.max().item() / len(test)
    print("\nFinal test results (held-out subjects)")
    print(f"  accuracy  {final['accuracy']:.3f}   (chance {history['chance']:.3f}, "
          f"majority-class baseline {majority:.3f})")
    print(f"  macro-F1  {final['macro_f1']:.3f}")
    print("  confusion matrix (rows = true, columns = predicted)")
    width = max(len(name) for name in CLASS_NAMES) + 2
    print(" " * (width + 1) + "".join(f"{name:>{width}}" for name in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, final["confusion_matrix"]):
        print(f"{name:>{width}} " + "".join(f"{v:>{width}}" for v in row))
    n_silent = history["n_silent_test"]
    print(f"  silent test windows: {n_silent} of {final['n']} ({100 * n_silent / final['n']:.1f}%)")
    print(f"  lowest V_th during training: {min(history['min_threshold']):.3f} "
          f"(floor {adapter.threshold_min})")

    n_adapter, n_backbone = count_parameters(adapter), count_parameters(backbone)
    print(f"  trainable_ratio: {trainable_ratio(adapter, backbone):.3f} (adapter {n_adapter:,} / "
          f"backbone {n_backbone:,} params)")
    if args.backbone == "toy":
        print("    note: the toy backbone is tiny, so this ratio is NOT the real < 5% target; "
              "that is measured against the C2 / fallback backbone.")
    else:
        # Honest explanation instead of inflating the backbone to pass the target.
        max_ratio = cfg["calibration"]["max_trainable_ratio"]
        needed = n_adapter * (1 / max_ratio - 1)
        n_ch = syn["n_channels"]
        print(f"    note: one STDP layer has {n_ch} × 256 weights + 256 thresholds = "
              f"{n_backbone:,} learned values with {n_ch} synthetic channels. A ratio below "
              f"{max_ratio:.0%} needs a "
              f"backbone above {needed:,.0f} parameters (≥ {int(needed // 256):,} input channels "
              f"for this one-layer design), so the target is NOT met here; the backbone was not "
              f"inflated to pass it.")
    print(f"  training time: {r['train_seconds']:.1f} s on CPU")


if __name__ == "__main__":
    main()
