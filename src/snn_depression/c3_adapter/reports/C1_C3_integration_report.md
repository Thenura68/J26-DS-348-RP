# Component 3 — C1 → C3 integration report

**Project:** J26-DS-348 (SLIIT IT4010): patient-adaptive EEG depression severity classification
with Spiking Neural Networks (SNN)
**Component 3:** Personalized SNN Adapter Layer + fallback STDP backbone,
Jayarathna P.D.T.M (IT23241596), branch `Personalized-Adaptive-Layer`
**Date:** 31 December 2026
**Scope:** connect Component 1's real MODMA spike exports to C3's fallback backbone and adapter,
then run a 3-subject smoke test. This is **not** Milestone 4 (calibration) and **not** Milestone 7
(full experiment). **No adapter was trained on real labels, and no accuracy is reported.**

---

## 1. Summary

| Question | Answer |
|---|---|
| Do C1's real spikes load into C3? | **Yes.** All 53 subjects pass the checks (shape, 0/1, boundary, labels, folds) |
| Does the fallback STDP backbone run on them? | **Yes.** It fits on 280 windows in 2.7 s and gives features `[N, 500, 256]` that pass every contract check |
| Does the adapter accept those features? | **Yes.** `spike_counts [N, 3]` and `spike_record [N, 500, 3]` pass `check_adapter_output` |
| Is leakage impossible by construction? | **Yes.** Test labels cannot be reached through the API. A spy test shows the fit only sees training subjects |
| Do the features meet the agreed health limits? | **No, one limit fails:** 18–23% near-duplicate neurons (limit ≤ 10%). Silent neurons and the maximum rate pass |
| Does it fit in memory on an 8 GB laptop? | **Yes.** Peak 672 MB for the smoke test. One full fold is estimated at ≈ 2 GB (uint8 store) |
| Did Milestone 2 and 3 results change? | **No.** All 85 old tests pass, and the M3 scripts give exactly the M3 numbers |
| Tests | `pytest tests/c3`: **108 passed** in 10.5 s (85 old + 23 new) |

The pieces connect. The one open problem is the near-duplicate neurons on real EEG. It was
reported and **not** tuned (decision d). It must be solved on training subjects only, before
Milestone 4 uses these features (§9).

---

## 2. What was connected

```
C1 (Rathnayake, PR #21)                          C3 (this work)
outputs/c1/spikes/<id>.npz ──► load_exported_spikes(id) ──► RealSpikeData.load(id)   (checks)
data/interim/modma_preprocessed/manifest.json ─────────────► labels, window counts, boundary
data/interim/modma_preprocessed/folds.json ────────────────► Fold (25 shared folds)
                                                                  │
            Fold.training_spikes(ids) ─► SpikeWindowStore (uint8) ─► STDPFallbackBackbone.stdp_fit_store
                                                                  │      (no labels) → freeze()
            Fold.held_out(id) ─► HeldOutSubject(calibration, evaluation)   (no label attribute)
                                                                  │
                                         extract_features ─► features [N, 500, 256] (uint8, 0/1)
                                                                  │
                                         PersonalSNNAdapter (UNTRAINED) ─► spike_counts [N, 3]
```

C3 never reads the `.npz` files itself. It only calls C1's own loader
`c1_encoding.handover.load_exported_spikes`. Paths come from C1's `SPIKE_DIR` and
`PREPROCESSED_DIR`, which are built from `common.paths` (`SNN_OUTPUT_ROOT` / `SNN_DATA_ROOT`).
Nothing is hard-coded.

### Files (all C3-owned; no shared, C1, C2 or C4 file was changed)

| File | Change |
|---|---|
| `c3_adapter/real_data.py` | **New.** `RealSpikeData`, `Fold`, `HeldOutSubject`, `SpikeWindowStore` |
| `c3_adapter/fallback_backbone.py` | The `stdp_fit` loop moved into `_fit_loop` (behaviour unchanged); **new** `stdp_fit_store(store, epochs, batch_size)`, with no labels argument |
| `c3_adapter/experiment.py` | **New** `extract_features`, `fit_fallback_on_store`, `select_smoke_subjects`, `check_health`, `run_real_smoke` (toy functions unchanged) |
| `c3_adapter/__init__.py` | Exports the new names |
| `configs/c3_adapter.yaml` | **New** `real_data:` section (existing keys unchanged; no paths) |
| `scripts/c3_real_smoke.py` | **New** thin CLI. Prints the tables below and writes `outputs/c3/real_smoke/summary.json` (git-ignored) |
| `tests/c3/test_real_data.py` | **23 new tests** on fake exports in a temporary folder, plus 1 real-data test that is skipped when the data is absent |

---

## 3. Pre-flight checks (read-only, before any code)

| Check | Result |
|---|---|
| Branch and git | `Personalized-Adaptive-Layer`, clean. PR #21 is in (`92e1f4f`, `75e5783`, 30 Dec). No C3 file changed after M3 (`965853f`) |
| Files found through `common.paths` | 53 `.npz` (79.6 MB) + `spikes_manifest.json`; `manifest.json`; `folds.json`. No EEG `.npy` and no C1 profiles (not needed) |
| Format | Stored as uint8, loaded as float32 `[N, 500, 256]`, values 0/1. Encoder `step_forward` (adaptive Step-Forward), k = 2.0 for every subject. Channels 0–127 = UP, 128–255 = DOWN |
| Windows per subject | 106–164 (mean 142.5, total 7,555) |
| Calibration boundary | `n_calibration_windows` 26–33, the same in both manifests and in every `.npz`. As a share of windows: **18.5–26.4%** (question for C1, §10) |
| Input density | 0.046–0.145 per channel and step (mean 0.112), i.e. **11.9–37.0 active inputs per step** (mean 28.7). Synthetic M3 data: 2.78 of 24 (density 0.116) |
| Labels | `severity_target` is the same in both manifests. Classes **29 / 16 / 8** (non_depressed / moderate / severe) |
| Folds | Stratified 5-fold × 5 repeats = 25 folds, seed 42. No subject is in train and test of the same fold, and each subject is tested once per repeat. Train 42–43 and test 10–11 subjects. `folds.json` = the output of shared `data/splits.py` |
| Memory (estimated) | 1 subject: 54–84 MB float32. Training subjects of 1 fold: **3.05–3.16 GB float32**, or 0.76–0.79 GB as uint8. Laptop RAM: 8 GB |
| Signal-integrity score | Not in the exports or `spikes_manifest.json`. It is written by `scripts/c1_fidelity_report.py` to `outputs/c1/fidelity/`, which is not on this machine (question for C1, §10) |

**Key finding of the pre-flight.** Per channel, real EEG spikes are about as dense as the synthetic
data (0.112 vs 0.116). The input current is still about 10× stronger, for a different reason: M3
normalises each neuron's weights to sum to 0.2 × C_spk, and C_spk is 256 instead of 24. The
diagnostic run in decision (d) tests exactly this point.

---

## 4. Decisions (chosen by the owner; one row each in `docs/decision_log.md`)

| | Decision | Why |
|---|---|---|
| (a) | **uint8 window store + batched fit.** The training spikes are kept as uint8. The new `stdp_fit_store()` turns one batch at a time into float32 | float32 for a whole fold is 3.1 GB on an 8 GB laptop. uint8 is lossless for 0/1 spikes and 4× smaller. Same shuffle and loop as `stdp_fit`, so the results are **bit-identical** (tested) |
| (b) | **Features computed per batch, kept as uint8 when binary** (else float32) | The fallback emits 0/1 spikes, so uint8 is lossless (tested against `compute_features`). C2 features (rates, floats) stay float32 |
| (c) | **Fixed, fold-consistent subject rule.** In `folds.json` repeat 1 fold 1: the backbone is fitted on the first sorted-ID training subject of class 0 and of class 1. The held-out subject is the first sorted-ID test subject of class 2 | Uses only `folds.json` and the manifest, never any result, so the choice cannot be biased by the data. The held-out subject is a real test subject of that fold |
| (d) | **Report limits as PASS/FAIL, do not tune, plus one pre-set diagnostic**: the same fit with each neuron's weight sum fixed at 4.8 (= 0.2 × 24, the synthetic value), i.e. `weight_mean` = 0.01875 | Tuning the backbone until a held-out subject looks healthy would be tuning on test data. The diagnostic was fixed in advance to test the "10× current" explanation |
| (e) | **Names:** `real_data.py` (`RealSpikeData`, `Fold`, `HeldOutSubject`, `SpikeWindowStore`), `stdp_fit_store`, config section `real_data:`, `scripts/c3_real_smoke.py`, output `outputs/c3/real_smoke/` | Follow the existing C3 names. The API makes leakage impossible by construction (§7) |

---

## 5. Smoke test on real data

Command: `python scripts/c3_real_smoke.py` (15.4 s in total, CPU, Apple M1). The full printout and
`summary.json` are in `outputs/c3/real_smoke/` (git-ignored).

### 5.1 Subjects (decision c) and loading checks

| Subject | Role (repeat 1 fold 1) | Shape | dtype | 0/1 | Calibration / evaluation windows | Encoder, k | Active inputs per step |
|---|---|---|---|---|---|---|---|
| 02020008 | fit: training subject, class 0 | 144 × 500 × 256 | float32 | yes | 30 / 114 | step_forward, 2.0 | 27.6 |
| 02010005 | fit: training subject, class 1 | 136 × 500 × 256 | float32 | yes | 29 / 107 | step_forward, 2.0 | 33.3 |
| 02010002 | held out: test subject, class 2 | 139 × 500 × 256 | float32 | yes | 28 / 111 | step_forward, 2.0 | 21.3 |

Loading one subject with C1's loader and checking it takes 0.07–0.11 s.

### 5.2 STDP fit (default M3 configuration, 1 epoch, no labels, training subjects only)

| Run | Windows | Weight sum per neuron | Fit time | Weight change | Silent | Max rate | V_th range after fit |
|---|---|---|---|---|---|---|---|
| Default (`weight_mean` 0.2) | 280 | 51.2 | 2.7 s | 0.914 | 0% | 0.220 | 0.45 – 2.41 |
| Diagnostic (weight sum 4.8) | 280 | 4.8 | 2.7 s | 1.805 | 0% | 0.082 | 0.87 – 1.18 |
| *M3 synthetic, for reference* | 360 | 4.8 | 1.3 s (3 epochs) | 0.263 (epoch 1) | 0% | | 0.87 – 1.24 (1 epoch) |

The smoke test uses 1 fit epoch to stay quick. M3's default is 3 epochs. So the health numbers
below come from a less settled backbone than the M3 synthetic ones, and they are fitted on only 2
subjects (a real fold has 42–43).

### 5.3 Feature health (agreed limits: silent ≤ 5%, near-duplicates ≤ 10%, max rate ≤ 0.5)

"Seen" = the 2 fit subjects' own windows. "Cal" and "eval" = the held-out test subject's first 20%
and last 80%. No labels are used for any of these numbers.

| Measure | Default: seen | Default: cal | Default: eval | Diagnostic: seen | Diagnostic: cal | Diagnostic: eval |
|---|---|---|---|---|---|---|
| Shape | 280×500×256 | 28×500×256 | 111×500×256 | 280×500×256 | 28×500×256 | 111×500×256 |
| Silent neurons | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| Firing rate: mean (min – max) | 0.062 (0.000 – 0.209) | 0.062 (0.000 – 0.205) | 0.062 (0.003 – 0.211) | 0.062 (0.050 – 0.103) | 0.062 (0.045 – 0.117) | 0.062 (0.049 – 0.083) |
| Active features per step | 16.0 | 16.0 | 15.9 | 15.9 | 15.9 | 15.8 |
| Neurons that vary between windows | 100% | 100% | 100% | 100% | 100% | 100% |
| Window variation / neuron offset | 0.024 / 0.075 | 0.020 / 0.078 | 0.023 / 0.062 | 0.018 / 0.009 | 0.017 / 0.016 | 0.013 / 0.007 |
| Near-duplicates (r > 0.95) | **19.1%** | **22.7%** | **18.4%** | **91.0%** | **93.8%** | **91.0%** |
| Highest r between 2 neurons | 0.993 | 0.995 | 0.995 | 0.996 | 0.998 | 0.995 |
| Limit: silent ≤ 5% | PASS | PASS | PASS | PASS | PASS | PASS |
| Limit: near-duplicates ≤ 10% | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** |
| Limit: max rate ≤ 0.5 | PASS | PASS | PASS | PASS | PASS | PASS |
| Mean input current per step (held-out eval) vs mean V_th | | | 3.59 vs 1.00 | | | 0.34 vs 1.00 |

M3 synthetic, for comparison (3 epochs, training windows): 0% near-duplicates, highest r 0.775,
window variation / neuron offset 0.037 / 0.002, rates 0.056 – 0.071.

### 5.4 Untrained adapter (shape check only)

| Part | `spike_counts` | Silent windows | Mean output spikes per window |
|---|---|---|---|
| Held-out calibration | [28, 3] | 28 of 28 | 0.0 |
| Held-out evaluation | [111, 3] | 111 of 111 | 0.0 |

The untrained adapter gives no output spikes. This is **expected before training**, not a
real-data problem: the same untrained adapter is silent on the synthetic M3 features too (120 of
120 windows with both the toy and the fallback backbone). In M2, training brought silent test
windows down to 0.

### 5.5 Real data vs M3 synthetic data (default backbone)

| Measure | Real (this run) | M3 synthetic |
|---|---|---|
| Input spikes per step | 27.4 of 256 | 2.78 of 24 |
| Backbone spikes per step | 16.0 | 16.0 |
| V_th range after fit | 0.45 – 2.41 (1 epoch) | 0.87 – 1.24 (1 epoch), 0.77 – 1.44 (3 epochs) |
| Rate range (fit subjects) | 0.000 – 0.209 | 0.056 – 0.071 (3 epochs) |
| Near-duplicates | 19.1% | 0% |

---

## 6. Time and memory

| Step | Time | Peak memory (RSS) |
|---|---|---|
| 1. Select subjects | 0.0 s | 316 MB |
| 2. Load + check 3 subjects | 0.3 s | 521 MB |
| 3 + 4. STDP fit + freeze + features + health | 5.6 s | 672 MB |
| 5. Untrained adapter | 0.6 s | 672 MB |
| Diagnostic fit + features + health | 5.1 s | 672 MB |
| **Whole script** | **15.4 s** | **672 MB** |

**Estimates for a full fold (not measured; linear scaling from this run):**
- STDP fit: ≈ 0.01 s per window and epoch. About 6,000 training windows × 3 epochs ≈ 3 min per
  fold, ≈ 75 min for all 25 folds.
- Features: ≈ 0.006 s per window, so ≈ 45 s for all 7,555 windows.
- Memory: uint8 store ≈ 0.77 GB + uint8 features ≈ 0.77 GB (training) + ≈ 0.2 GB (test) ≈ 2 GB,
  which fits in 8 GB. As float32 it would have been ≈ 7 GB.

---

## 7. Leakage: impossible by construction

| Rule | How the code enforces it | Test |
|---|---|---|
| The backbone fit sees training subjects only | `Fold.training_spikes(ids)` raises for any id that is not a training subject of the fold. `stdp_fit_store` has no labels argument | Spy on `stdp_fit_store` inside `run_real_smoke` (fake data): the default and the diagnostic fit both saw exactly the windows of the 2 fit subjects, never the held-out subject |
| No test label can be returned | `Fold` is built with the labels of its training subjects only. `training_labels` raises for a test id. `HeldOutSubject` has only `subject_id`, `calibration` and `evaluation`. The store holds no labels | `test_nothing_used_for_training_can_return_a_test_subject_or_its_label` |
| A test subject's first 20% only without labels; last 80% only for scoring | `HeldOutSubject.calibration` = windows `[:n]`, `.evaluation` = windows `[n:]`, exactly C1's boundary | `test_load_gives_contract_spikes_and_the_exact_calibration_boundary` |
| Train and test are disjoint | `Fold` raises if a subject is in both | `test_a_fold_with_a_subject_in_train_and_test_raises` |

`RealSpikeData.subjects_of_class` uses the labels of all subjects, but only for **fixed selection
rules** (study design, like the class-stratified folds). Its result never goes into a fit.

---

## 8. Tests and regression checks

| Check | Result |
|---|---|
| `pytest tests/c3` | **108 passed** in 10.5 s (85 old + 23 new). The real-data test ran because the exports are on this machine |
| `pytest --continue-on-collection-errors` (whole repo) | 265 passed, 1 collection error in `tests/c4/test_baseline.py` (needs `shap`, which is not in requirements.txt; a C4 file, not touched) |
| `python scripts/c3_toy_train.py` | 0.792 / 0.787, the same as M2/M3 |
| `python scripts/c3_toy_train.py --backbone fallback` | 0.783 / 0.779, the same as M3 |
| `python scripts/c3_compare_backbones.py` | toy 0.692 ± 0.098, fallback 0.705 ± 0.075, the same as the M3 table |

The 23 new tests use small fake exports written with C1's own `save_recording_spikes` (C1's exact
`.npz` format) plus fake manifests and folds (6 subjects, T = 20, C = 8; no real data, no network).
They cover:
- labels from the manifest, and manifest mismatches;
- the exact calibration / evaluation boundary;
- folds read from the file; train and test disjoint;
- the leakage rules (§7);
- the uint8 store;
- `stdp_fit_store` bit-identical to `stdp_fit` (2 epochs, a ragged last batch);
- `extract_features` (uint8 for spikes, float32 otherwise; equal to `compute_features`);
- the spy;
- the whole smoke pipeline on fake data;
- clear errors: missing files, a wrong number of channels or steps, a wrong boundary.

---

## 9. Problems found and what they mean

1. **Near-duplicate neurons on real EEG (FAIL: 18–23%, limit 10%).**
   - On real data, after 1 epoch, fixed differences between neurons dominate. The neuron offset is
     0.075, against 0.002 on synthetic data after 3 epochs, and the window-to-window variation is
     a third of it.
   - V_th has not settled: it ranges from 0.45 to 2.41, against 0.87 to 1.24 on synthetic data
     after 1 epoch.
   - The drive is strong: the input current is about 3.6 × V_th, so many neurons are above
     threshold on most steps and the k-WTA decides who fires.
   - Groups of neurons then follow the same window-level signal (highest r ≈ 0.99).
2. **The diagnostic does not fix it, it makes it worse (91–94% near-duplicates).**
   - With the synthetic weight sum (4.8), the current falls to 0.34 × V_th. The rates become even
     (0.05 – 0.10) and V_th looks like the synthetic run (0.87 – 1.18).
   - But almost all neurons then rise and fall together with the window's overall activity.
   - So the "10× stronger current" explains the uneven rates and thresholds, **not** the
     duplicates.
   - The M3 default (weight sum 0.2 × C_spk) stays. The diagnostic value is **not** a candidate
     setting.
3. **The untrained adapter is silent.** This is expected (see §5.4); training fixes it.
4. **The smoke test is small by design**: 2 fit subjects, 1 epoch, 1 held-out subject. The health
   numbers show that a problem exists; they are not a final verdict on the backbone.

Options for later (**not tried**). They must be judged on **training subjects only**, e.g. on
an inner split of a fold's training subjects, never on test subjects:
- fit on all 42–43 training subjects of a fold, for 3 epochs (the M3 default) or more;
- a larger `ip_rate`, so V_th settles faster;
- a start threshold closer to the real drive (`threshold_init`), or a fixed weight sum that does
  not grow with C_spk, but chosen together with the threshold;
- more competition (smaller k), or weight-dependent STDP;
- check whether the duplicates carry class information at all (linear probe on training subjects).

---

## 10. Open questions for C1 (Rathnayake, branch `Encoding`)

1. **Signal-integrity score:** it is computed by `c1_encoding.fidelity.signal_integrity` and saved
   by `scripts/c1_fidelity_report.py` to `outputs/c1/fidelity/per_subject_fidelity.csv` and
   `fidelity_summary.json`. Neither file is on this machine, and the score is not in the `.npz` or
   `spikes_manifest.json`. Can you share the files, or add the score per subject to
   `spikes_manifest.json`?
2. **Calibration share:** `n_calibration_windows` is 18.5–26.4% of each subject's windows, not
   exactly 20%. Is the 20% taken over recording time before artifact rejection? Please confirm that
   windows `[:n]` are the chronologically first 20% of the recording.
3. **Window length:** is T = 500 (2 s at 250 Hz) final? C3 reads T from the manifest, so no C3 code
   changes if it changes, but the smoke test would need to be re-run.

Also noticed (reported only, nothing changed):
- `START_NEW_SESSION_PROMPT.md` was committed to the repo root in `965853f`.
- `docs/decision_log.md` already lists three 2026-10-09 rows twice.
- `tests/c4/test_baseline.py` needs `shap` (C4).

---

## 11. Next steps

1. **Before Milestone 4:** fix the near-duplicate problem using training subjects only (§9), and
   agree the number of STDP fit epochs.
2. **Milestone 4: population training + label-free calibration.**
   - Train the adapter on one fold's training subjects. Labels come only from
     `Fold.training_labels`.
   - Calibrate without labels on each held-out subject's `HeldOutSubject.calibration`.
   - Score on `.evaluation`, pre- vs post-calibration.
   - The API built here already keeps the test labels out of reach.
3. **Milestone 7:** all 25 shared folds with C2's backbone and the fallback (≈ 75 min of STDP
   fitting estimated), baselines and statistics.
