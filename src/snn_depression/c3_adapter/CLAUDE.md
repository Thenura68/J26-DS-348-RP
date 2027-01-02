# Component 3 — Personalized SNN Adapter Layer + Fallback Backbone

Owner: Jayarathna P.D.T.M (IT23241596) · Branch: `Personalized-Adaptive-Layer`
Supervisor: Dr. Mahima Weerasinghe · Co-supervisor: Ms. Adya Dissanayake
Project: J26-DS-348 (SLIIT IT4010), specialisation Data Science. Always say "SNN", never "SCNN".
Proposal title: "Personalized SNN Adapter Layer — Patient-Adaptive Classification for
Depression Severity Staging".

**Read `PROGRESS.md` in this folder at the start of every session.** It is the full memory of
what has been built, decided and measured so far (Milestones 1–3, PP1, frontend, open items).
Detailed reports are in `reports/` (Milestone 1 report, Milestone 1 manual testing guide,
Milestone 2 report, Milestone 3 report, C1 → C3 integration report).

## Where I may work
Only inside this folder, `tests/c3/`, `notebooks/c3/`, `configs/c3_adapter.yaml`,
`scripts/c3_*.py` and `Frontend/components/c3_adapter/`. Shared code (`common/`, `data/`,
`evaluation/`, `configs/common.yaml`, `docs/interface_contract.md`, `Frontend/app.py`,
`Frontend/shared/`) is read-only for this component — if a change there is needed, STOP and tell
me instead of editing it. Never commit data, checkpoints, patient profiles or keys.

## What this component does
A lightweight, trainable SNN classification head on a FROZEN feature backbone. It turns backbone
features into a depression severity class (non_depressed / moderate / severe: shared contract since
20 Oct 2026; PHQ-9 0–9 / 10–19 / 20–27) and will adapt to each new patient from ~2 minutes of their
EEG without retraining or overwriting the backbone.

```
spikes [B,T,C_spk] ─► backbone (frozen) ─► features [B,T',256] ─► PersonalSNNAdapter ─► spike_counts [B,3]
                      primary:  C2 GlobalSNNBackbone                                    spike_record [B,T',3] (→ C4)
                      fallback: C3 STDPFallbackBackbone (Milestone 3, done)            predict() → (class, silent flag)
                      toy:      ToyBackbone (synthetic.py, fixed random LIF reservoir; M2 reference)
```

The fallback backbone is NOT a runtime switch: it removes the dependency on C2 (panel comment
"get rid of dependency"). Every backbone subclasses `common.contracts.FeatureBackbone` and returns
`[B, T', 256]`, so the adapter never changes.

## Status (see PROGRESS.md for details and numbers)
| # | Milestone | Status |
|---|---|---|
| 1 | `PersonalSNNAdapter` + 27 tests | ✅ Done (commit 13cbe6b) |
| 2 | Toy training on synthetic data + 27 tests + script + decisions (a)(b)(c) | ✅ Done |
| — | Streamlit frontend page for C3 (used at PP1, 23 Oct 2026) | ✅ Done (on `main`; toy backbone only) |
| 3 | `STDPFallbackBackbone` (unsupervised STDP + LIF) + feature health + backbone comparison + 31 tests | ✅ Done (20 Dec 2026) |
| — | C1 → C3 integration: real C1 spikes → fallback → untrained adapter (smoke test) + 23 tests | ✅ Done (31 Dec 2026); near-duplicate features on real EEG still to fix |
| 4 | Population training + **label-free** patient calibration (`calibration.py`) | ⏳ Next |
| 5 | Encrypted float16 profile export/import (`profile_io.py`) | ⏳ |
| 6 | Profiling script (`scripts/c3_profile.py`): latency, size, trainable ratio | ⏳ |
| 7 | MODMA experiments on the shared subject-wise folds (stratified 5-fold × 5; was LOSO — to agree), baselines, statistics | ⏳ |

## Files (current)
| File | Contents | State |
|---|---|---|
| `adapter.py` | `PersonalSNNAdapter` (fc1 256→64 → LIF(64) → fc2 64→3 → LIF(3)), `from_config`, `forward`, `predict`, `_simulate`, `constrain_parameters`; module function `decide` | Done |
| `synthetic.py` | `SyntheticDataset`, `make_synthetic_dataset`, `subject_train_test_split`, `ToyBackbone` | Done |
| `training.py` | `make_loss`, `build_optimizer`, `check_optimizer_excludes`, `min_threshold`, `compute_features`, `evaluate`, `train_adapter` | Done |
| `fallback_backbone.py` | `STDPFallbackBackbone`: `from_config`, `stdp_fit` (no labels), `stdp_fit_store` (same loop on a uint8 store), `_fit_loop`, `extract`, `_simulate`, `_k_winners`, `_normalise_weights`, `_intrinsic_plasticity` | Done (M3 + integration) |
| `feature_health.py` | `feature_health` (no labels), `linear_probe`, `subject_probe` (labels/IDs only to evaluate) | Done (M3) |
| `real_data.py` | Over C1's `load_exported_spikes`: `RealSpikeData` (manifests, folds, checks, `load`), `Fold` (training labels only; `training_spikes`, `training_labels`, `held_out`), `HeldOutSubject` (no label), `SpikeWindowStore` (uint8) | Done (integration) |
| `experiment.py` | `make_toy_split`, `build_backbone` (fits on training spikes only, freezes), `run_toy_experiment`; real data: `extract_features`, `fit_fallback_on_store`, `select_smoke_subjects`, `check_health`, `run_real_smoke` | Done (M3 + integration) |
| `calibration.py` | `calibrate` | Stub (M4) |
| `profile_io.py` | `save_profile`, `load_profile` | Stub (M5) |
| `../../scripts/c3_toy_train.py` | CLI toy run, `--backbone {toy,fallback}`, `--data-seed` | Done |
| `../../scripts/c3_compare_backbones.py` | Toy vs fallback on the 5 M2 seed pairs | Done (M3) |
| `../../scripts/c3_real_smoke.py` | Real C1 spikes: 3 subjects → fallback → untrained adapter; health PASS/FAIL, time, memory | Done (integration) |
| `tests/c3/` | conftest + test_adapter (27) + test_synthetic (8) + test_decision (8) + test_training (11) + test_fallback_backbone (31) + test_real_data (23) | 108 pass |

## Fixed design decisions (do not change without asking me)
- Per-neuron learnable β (init 0.9) and V_th (init 1.0); snnTorch `Leaky`, atan surrogate,
  subtract reset. U[t] (membrane) is STATE, never saved, reset to zero for every window.
- Boundaries batch-first `[B, T, …]`; time-first only inside `_simulate`.
- Loss: snnTorch `mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)` on time-first spikes.
- After EVERY parameter update call `adapter.constrain_parameters()`: β clamped to [0, 1],
  V_th clamped to ≥ `threshold_min` (0.1). No upper limit on V_th.
- Decision rule `decide()`: most output spikes wins; ties (incl. all-zero) go to the highest max
  output membrane among the tied classes; remaining exact tie → lowest index. `silent` = no output
  spikes. `forward()` return is unchanged and contract-valid.
- Optimiser holds ONLY adapter parameters (`check_optimizer_excludes`); backbone `.freeze()`d and
  run under `torch.no_grad()`; features computed once with `compute_features`.
- Splits are always by subject (one label per subject, as in MODMA), never by window.
- Fallback backbone (M3 decisions a–e): hard k-WTA (k = 16) in fit and extract; additive pair STDP,
  hard bounds [0, 1] + L1 normalisation; intrinsic plasticity to 16/256 (floor 0.1), frozen after
  fit; binary output spikes, T' = T; dt 4 ms, τ_pre/post 20 ms, τ_mem 40 ms, 3 fit epochs.
- The fallback is fitted ONLY on training subjects' spikes (`experiment.build_backbone`), then frozen.
- Real data (integration decisions a–e): C3 reads C1's exports only through
  `handover.load_exported_spikes` (via `real_data.RealSpikeData`). Training spikes in a uint8
  `SpikeWindowStore`; fit with `stdp_fit_store`. Test subjects only as `HeldOutSubject`
  (calibration = first 20%, label-free; evaluation = last 80%, scoring); a `Fold` never holds a test
  label. Health limits are reported, not tuned on held-out data.

## Calibration (Milestone 4) — methodological rule
MODMA has one PHQ-9 label per subject, so supervised fine-tuning on a patient's first 20% and
testing on their last 80% leaks the label. Therefore:
1. Population stage (supervised, training subjects only) = the pre-personalisation model.
2. Patient calibration on the held-out patient's first 20% of windows — **no labels**: adjust only
   V_th / β (and optionally per-feature input scale/shift) so hidden/output firing rates match the
   population targets (0.8 / 0.2 output targets), reusing `constrain_parameters()`.
3. Evaluate on the remaining 80%: pre- vs post-calibration macro-F1 per subject.
Status: "Pending supervisor confirmation" in `docs/decision_log.md`.

## Fallback STDP backbone (Milestone 3) — as built
Plain PyTorch under `torch.no_grad()` (no BindsNET). Spikes `[B,T,C_spk]` → 256 excitatory LIF
neurons (subtract reset) with trace-based pair STDP (tau_pre/tau_post 20 ms, a_plus 0.01,
a_minus 0.012), hard k-WTA (16 of 256 per step), L1 weight normalisation, intrinsic plasticity.
`stdp_fit(spikes, epochs, batch_size)` has no labels argument; after `freeze()` it refuses to run
and `extract()` returns binary `[B,T,256]` without changing anything. Lesson from M2, now measured
for every backbone by `feature_health`: features must vary between windows; check silent neurons,
duplicates and a linear probe. Result (synthetic): about the same as ToyBackbone (5-seed mean
0.705 vs 0.692), so the adapter no longer depends on C2. Trainable ratio < 5% is NOT met (0.72;
≈ 0.20 on MODMA) and the backbone is deliberately not inflated (see reports/M3_report.md).

## Commands
```bash
source .venv/bin/activate
pytest tests/c3                                     # 108 passed (~10.5 s)
pytest                                              # stops: 1 collection error (C4 needs shap)
pytest --continue-on-collection-errors              # 265 passed, 1 error (31 Dec 2026)
python scripts/c3_toy_train.py                      # toy backbone: 0.792 / 0.787 (~17 s on M1)
python scripts/c3_toy_train.py --backbone fallback  # STDP fallback: 0.783 / 0.779
python scripts/c3_compare_backbones.py              # 5 seed pairs × 2 backbones (~3 min)
python scripts/c3_real_smoke.py                     # real C1 spikes, 3 subjects (~15 s)
```

## Working style
- Small steps; each ends with passing tests in `tests/c3/` (keep the C3 suite fast, < ~15 s).
- Synthetic tensors (or fake C1-format exports in `tmp_path`) in tests; a test that needs real
  data is skipped when it is absent. C1's spike exports + manifest + folds are on the owner's Mac
  since 30 Dec (repo `outputs/` and `data/`, git-ignored; `SNN_DATA_ROOT` unset → repo defaults).
- Docstrings state tensor shapes; hyper-parameters come from `configs/c3_adapter.yaml`.
- Explain non-obvious design choices in comments — I must defend this code in the viva.
- Before coding a milestone: show a plan and surface design decisions as options with pros/cons
  and a recommendation, then wait for my choice.
- After each step: suggest a commit message prefixed `c3:` and update PROGRESS.md.
- Explain things to me in simple English.
