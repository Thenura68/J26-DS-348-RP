# Component 3 — Personalized SNN Adapter Layer + Fallback Backbone

Owner: Jayarathna P.D.T.M (IT23241596) · Branch: `Personalized-Adaptive-Layer`
Supervisor: Dr. Mahima Weerasinghe · Co-supervisor: Ms. Adya Dissanayake
Project: J26-DS-348 (SLIIT IT4010), specialisation Data Science. Always say "SNN", never "SCNN".
Proposal title: "Personalized SNN Adapter Layer — Patient-Adaptive Classification for
Depression Severity Staging".

**Read `PROGRESS.md` in this folder at the start of every session.** It is the full memory of
what has been built, decided and measured so far (Milestones 1–2, PP1, frontend, open items).
Detailed reports are in `reports/` (Milestone 1 report, Milestone 1 manual testing guide,
Milestone 2 report).

## Where I may work
Only inside this folder, `tests/c3/`, `notebooks/c3/`, `configs/c3_adapter.yaml`,
`scripts/c3_*.py` and `Frontend/components/c3_adapter/`. Shared code (`common/`, `data/`,
`evaluation/`, `configs/common.yaml`, `docs/interface_contract.md`, `Frontend/app.py`,
`Frontend/shared/`) is read-only for this component — if a change there is needed, STOP and tell
me instead of editing it. Never commit data, checkpoints, patient profiles or keys.

## What this component does
A lightweight, trainable SNN classification head on a FROZEN feature backbone. It turns backbone
features into a depression severity class (mild / moderate / severe) and will adapt to each new
patient from ~2 minutes of their EEG without retraining or overwriting the backbone.

```
spikes [B,T,C_spk] ─► backbone (frozen) ─► features [B,T',256] ─► PersonalSNNAdapter ─► spike_counts [B,3]
                      primary:  C2 GlobalSNNBackbone                                    spike_record [B,T',3] (→ C4)
                      fallback: C3 STDPFallbackBackbone (Milestone 3)                  predict() → (class, silent flag)
                      today:    ToyBackbone (synthetic.py, fixed random LIF reservoir)
```

The fallback backbone is NOT a runtime switch: it removes the dependency on C2 (panel comment
"get rid of dependency"). Every backbone subclasses `common.contracts.FeatureBackbone` and returns
`[B, T', 256]`, so the adapter never changes.

## Status (see PROGRESS.md for details and numbers)
| # | Milestone | Status |
|---|---|---|
| 1 | `PersonalSNNAdapter` + 27 tests | ✅ Done (commit bddd684) |
| 2 | Toy training on synthetic data + 27 tests + script + decisions (a)(b)(c) | ✅ Done |
| — | Streamlit frontend page for C3 (used at PP1, 23 Oct 2026) | ✅ Done (verify in repo) |
| 3 | `STDPFallbackBackbone` (unsupervised STDP + LIF) + tests | ⏳ Next |
| 4 | Population training + **label-free** patient calibration (`calibration.py`) | ⏳ |
| 5 | Encrypted float16 profile export/import (`profile_io.py`) | ⏳ |
| 6 | Profiling script (`scripts/c3_profile.py`): latency, size, trainable ratio | ⏳ |
| 7 | MODMA experiments, leave-one-subject-out, baselines, statistics | ⏳ |

## Files (current)
| File | Contents | State |
|---|---|---|
| `adapter.py` | `PersonalSNNAdapter` (fc1 256→64 → LIF(64) → fc2 64→3 → LIF(3)), `from_config`, `forward`, `predict`, `_simulate`, `constrain_parameters`; module function `decide` | Done |
| `synthetic.py` | `SyntheticDataset`, `make_synthetic_dataset`, `subject_train_test_split`, `ToyBackbone` | Done |
| `training.py` | `make_loss`, `build_optimizer`, `check_optimizer_excludes`, `min_threshold`, `compute_features`, `evaluate`, `train_adapter` | Done |
| `fallback_backbone.py` | `STDPFallbackBackbone` | Stub (M3) |
| `calibration.py` | `calibrate` | Stub (M4) |
| `profile_io.py` | `save_profile`, `load_profile` | Stub (M5) |
| `../../scripts/c3_toy_train.py` | CLI toy run | Done |
| `tests/c3/` | conftest + test_adapter (27) + test_synthetic (8) + test_decision (8) + test_training (11) | 54 pass |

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

## Calibration (Milestone 4) — methodological rule
MODMA has one PHQ-9 label per subject, so supervised fine-tuning on a patient's first 20% and
testing on their last 80% leaks the label. Therefore:
1. Population stage (supervised, training subjects only) = the pre-personalisation model.
2. Patient calibration on the held-out patient's first 20% of windows — **no labels**: adjust only
   V_th / β (and optionally per-feature input scale/shift) so hidden/output firing rates match the
   population targets (0.8 / 0.2 output targets), reusing `constrain_parameters()`.
3. Evaluate on the remaining 80%: pre- vs post-calibration macro-F1 per subject.
Status: "Pending supervisor confirmation" in `docs/decision_log.md`.

## Fallback STDP backbone (Milestone 3) — target
Plain PyTorch under `torch.no_grad()` (no BindsNET). Spikes `[B,T,C_spk]` → 256 excitatory LIF
neurons with trace-based pair STDP (tau_pre/tau_post 20 ms, a_plus 0.01, a_minus 0.012 from
config), lateral inhibition / winner-take-all, weight normalisation, adaptive thresholds.
`stdp_fit(spikes)` uses no labels; afterwards weights are frozen and `extract()` returns
`[B,T',256]`. Lesson from M2: features must vary between windows — dense, flat features near a
constant are not learnable by the adapter, so check feature variance and silent neurons.

## Commands
```bash
source .venv/bin/activate
pytest tests/c3                 # 54 passed
pytest                          # 69 passed
python scripts/c3_toy_train.py  # synthetic toy run (~13–15 s on M1)
```

## Working style
- Small steps; each ends with passing tests in `tests/c3/` (keep the C3 suite fast, < ~15 s).
- Synthetic tensors in tests; real MODMA data is not available yet.
- Docstrings state tensor shapes; hyper-parameters come from `configs/c3_adapter.yaml`.
- Explain non-obvious design choices in comments — I must defend this code in the viva.
- Before coding a milestone: show a plan and surface design decisions as options with pros/cons
  and a recommendation, then wait for my choice.
- After each step: suggest a commit message prefixed `c3:` and update PROGRESS.md.
- Explain things to me in simple English.
