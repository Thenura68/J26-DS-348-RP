"""C1 → C3 integration smoke test on REAL data: C1's exported MODMA spikes through C3's fallback
backbone and an untrained adapter. Proves the pieces connect; it is NOT an experiment.

    1. pick 3 subjects, one per class, by a fixed rule (folds.json repeat 1 fold 1, sorted IDs)
    2. load and check each one with C1's loader (shape, float32, 0/1, calibration boundary)
    3. fit the fallback STDP backbone on the 2 TRAINING subjects (1 epoch, no labels), freeze it
    4. features for the held-out TEST subject's calibration + evaluation windows: [N, 500, 256]
       and feature health (silent ≤ 5%, near-duplicates ≤ 10%, max rate ≤ 0.5), PASS/FAIL
    5. an UNTRAINED adapter on those features: spike_counts [N, 3]
    6. time and peak memory per step
plus ONE pre-set diagnostic fit with the weight sum fixed at the M3 synthetic value (decision d).
No adapter training, no labels used for anything, no accuracy numbers.

Run from the repo root (needs C1's exports; paths come from SNN_DATA_ROOT / SNN_OUTPUT_ROOT):
    python scripts/c3_real_smoke.py [--no-diagnostic]
Writes outputs/c3/real_smoke/summary.json (git-ignored).
"""

from __future__ import annotations

import argparse
import json

from snn_depression.c3_adapter import RealSpikeData, run_real_smoke
from snn_depression.common.config import load_config
from snn_depression.common.paths import component_output_dir
from snn_depression.common.seed import set_seed

HEALTH_ROWS = (
    ("silent neurons", lambda h: f"{100 * h['silent_fraction']:.1f}%"),
    ("firing rate per step: mean", lambda h: f"{h['rate_mean']:.3f}"),
    ("                      min – max", lambda h: f"{h['rate_min']:.3f} – {h['rate_max']:.3f}"),
    ("active features per step", lambda h: f"{h['spikes_per_step']:.1f}"),
    ("neurons that vary between windows", lambda h: f"{100 * h['varying_fraction']:.1f}%"),
    ("window variation / neuron offset",
     lambda h: f"{h['window_variation']:.3f} / {h['neuron_offset']:.3f}"),
    ("near-duplicate neurons (r > 0.95)", lambda h: f"{100 * h['duplicate_fraction']:.1f}%"),
    ("highest correlation between 2 neurons", lambda h: f"{h['corr_max']:.3f}"),
)
PARTS = (("seen", "fit subjects"), ("held_out_calibration", "held-out cal"),
         ("held_out_evaluation", "held-out eval"))


def _print_fit(fit: dict, title: str) -> None:
    print(f"\n{title}: {fit['n_windows']} windows of {fit['subjects']}, weight sum per neuron "
          f"{fit['weight_sum']:.2f} (weight_mean {fit['weight_mean']:.5f}); "
          f"fit {fit['fit_seconds']:.1f} s")
    print(f"  {'epoch':>5}  {'weight change':>13}  {'silent':>6}  {'max rate':>8}  "
          f"{'V_th range':>12}")
    for h in fit["fit_history"]:
        print(f"  {h['epoch']:>5}  {h['weight_change']:>13.3f}  "
              f"{100 * h['silent_fraction']:>5.1f}%  {h['rate_max']:>8.3f}  "
              f"{h['threshold_min']:>5.2f}–{h['threshold_max']:<6.2f}")


def _print_health(features: dict, title: str) -> None:
    print(f"\n{title}" + "".join(f"{label:>17}" for _, label in PARTS))
    print(f"  {'shape':<40}" + "".join(
        f"{'×'.join(map(str, features[p]['shape'])):>17}" for p, _ in PARTS))
    for name, fmt in HEALTH_ROWS:
        print(f"  {name:<40}" + "".join(f"{fmt(features[p]['health']):>17}" for p, _ in PARTS))
    for check, label in (("silent_fraction", "silent ≤"), ("duplicate_fraction", "near-dup ≤"),
                         ("rate_max", "max rate ≤")):
        limit = features["seen"]["checks"][check]["limit"]
        cells = "".join(
            f"{'PASS' if features[p]['checks'][check]['pass'] else 'FAIL':>17}" for p, _ in PARTS)
        print(f"  {'limit: ' + label + ' ' + format(limit, 'g'):<40}{cells}")
    print(f"  {'ALL LIMITS':<40}" + "".join(
        f"{'PASS' if features[p]['pass'] else 'FAIL':>17}" for p, _ in PARTS))


def _print_summary(s: dict) -> None:
    d, rule, ref = s["data"], s["rule"], s["reference_m3_synthetic"]
    print(f"\nData: {d['n_subjects']} subjects, classes {d['class_counts']}, T = {d['n_steps']}, "
          f"C_spk = {d['n_channels']}, encoder {d['encoder']}, {d['n_folds']} folds "
          f"({d['fold_strategy']})")
    print(f"Rule (decision c): repeat {rule['repeat']} fold {rule['fold']}; fit = first training "
          f"subject of classes {rule['fit_classes']}, held out = first test subject of class "
          f"{rule['held_out_class']}")

    print(f"\n{'subject':<10} {'role':<38} {'shape':>14} {'dtype':>8} {'0/1':>4} {'cal':>4} "
          f"{'eval':>5} {'encoder':>13} {'k':>4} {'inputs/step':>12}")
    for x in s["subjects"]:
        print(f"{x['subject_id']:<10} {x['role']:<38} {'×'.join(map(str, x['shape'])):>14} "
              f"{x['dtype']:>8} {'yes' if x['binary'] else 'NO':>4} "
              f"{x['n_calibration_windows']:>4} {x['n_evaluation_windows']:>5} "
              f"{x['encoder']:>13} {x['k']:>4.1f} "
              f"{x['input_spikes_per_step']:>12.1f}")

    _print_fit(s["fit"], "STDP fit (default config, M3 design, no labels, training subjects only)")
    _print_health(s["features"], "Feature health, default backbone")
    cur = s["mean_input_current"]
    print(f"  mean input current per neuron and step (held-out eval): "
          f"{cur['held_out_evaluation']:.2f} vs mean V_th {cur['threshold_mean']:.2f}")

    print("\nUntrained adapter (shape check only, no labels, no accuracy)")
    for part, a in s["adapter"].items():
        print(f"  held-out {part:<12} spike_counts {a['spike_counts_shape']}  silent windows "
              f"{a['silent_windows']}  mean output spikes/window "
              f"{a['mean_output_spikes_per_window']:.1f}")

    diag = s["diagnostic"]
    if diag:
        print(f"\n=== {diag['label']} ===")
        _print_fit(diag["fit"], f"Diagnostic STDP fit, weight sum {diag['weight_sum']}")
        _print_health(diag["features"], "Feature health, DIAGNOSTIC backbone")
        dc = diag["mean_input_current"]
        print(f"  mean input current per neuron and step (held-out eval): "
              f"{dc['held_out_evaluation']:.2f} vs mean V_th {dc['threshold_mean']:.2f}")

    print("\nReal data vs Milestone 3 synthetic (default backbone)")
    fit, seen = s["fit"], s["features"]["seen"]["health"]
    inputs = sum(x["input_spikes_per_step"] for x in s["subjects"]) / len(s["subjects"])
    print(f"  input spikes per step        real {inputs:6.1f} of {d['n_channels']}    synthetic "
          f"{ref['input_spikes_per_step']} of {ref['input_channels']}")
    print(f"  backbone spikes per step     real {seen['spikes_per_step']:6.1f}           synthetic "
          f"{ref['backbone_spikes_per_step']}")
    lo, hi = fit["threshold_range"]
    r1, r3 = ref["threshold_range_after_epoch_1"], ref["threshold_range_after_epoch_3"]
    print(f"  V_th range after fit         real {lo:.2f}–{hi:.2f} "
          f"({len(fit['fit_history'])} epoch)   "
          f"synthetic {r1[0]}–{r1[1]} (1 epoch), {r3[0]}–{r3[1]} (3 epochs)")
    rr = ref["rate_range_after_epoch_3"]
    print(f"  rate range (fit subjects)    real {seen['rate_min']:.3f}–{seen['rate_max']:.3f}"
          f"      synthetic {rr[0]}–{rr[1]} (3 epochs)")

    print(f"\n{'step':<45} {'seconds':>8} {'peak RSS MB':>12}")
    for step in s["steps"]:
        print(f"{step['step']:<45} {step['seconds']:>8.1f} {step['peak_rss_mb']:>12.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-diagnostic", action="store_true",
                        help="skip the pre-set diagnostic fit (decision d)")
    args = parser.parse_args()

    cfg = load_config("c3_adapter")
    set_seed(cfg["training"]["seed"])
    data = RealSpikeData(label_key=cfg["real_data"]["label_key"])
    print(f"C1 exports: {data.spike_dir}\nManifest + folds: {data.preprocessed_dir}")
    summary = run_real_smoke(cfg, data, diagnostic=not args.no_diagnostic, log=print)
    _print_summary(summary)

    out_dir = component_output_dir("c3") / cfg["real_data"]["smoke_test"]["output_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    print(f"\nSummary saved to {path} (git-ignored). No accuracy is computed in this smoke test.")


if __name__ == "__main__":
    main()
