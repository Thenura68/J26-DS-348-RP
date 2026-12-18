# Component 3 — Progress memory (read at the start of every session)

Last updated: 18 December 2026. This file replaces the lost Claude Code chat history. It records
what was built, decided and measured. Full details: `reports/M1_report.md`,
`reports/M1_manual_testing_guide.md`, `reports/M2_report.md`. If anything here disagrees with
the code, the code wins: tell the owner and fix this file.

---

## 1. Project context
- **Project:** J26-DS-348, SLIIT IT4010 Research Project 2026, AIMS research group, Data Science.
  "Patient-Adaptive Depression Prediction Using Online Learning in Spiking Neural Networks for EEG
  Signals". Wearable, on-device, 3-class severity (mild / moderate / severe).
- **Team and branches** (repo https://github.com/Thenura68/J26-DS-348-RP, public):
  | Component | Owner | Branch |
  |---|---|---|
  | C1 EEG-to-spike encoding (patient-adaptive thresholds + reconstruction check) | Rathnayake M.N.M (IT23354692) | `Encoding` |
  | C2 Global SNN backbone (LIF reservoir, STDP, intrinsic plasticity, surrogate gradients) | Wickramaarachchi W.A.R.J (IT23244498) | `Global-Model` |
  | **C3 Personalized SNN adapter + fallback backbone** | **Jayarathna P.D.T.M (IT23241596)** | `Personalized-Adaptive-Layer` |
  | C4 Temporal Spike Attribution (XAI), scalp maps | Edirisinghe M.R (IT23170698) | `Explainable-AI` |
- **Interface contract** (`docs/interface_contract.md`, `common/contracts.py`): spikes
  `[B,T,C_spk]` in {0,1}; backbone features `[B,T',256]` float32 (`FEATURE_DIM=256`); adapter
  output `spike_counts [B,3]` + `spike_record [B,T',3]`; `CLASS_NAMES=("mild","moderate","severe")`.
  PHQ-9 bins: 5–9 mild, 10–14 moderate, ≥15 severe (`common/labels.py`); below 5 → open decision.
- **Dataset:** MODMA (Lanzhou University), needs a usage agreement — NOT available yet. C2 also
  plans MUMTAZ and TDBRAIN.
- **Environment (owner's Mac):** Apple M1, macOS 26, repo at `~/Documents/J26-DS-348-RP`,
  `.venv` with Python 3.10.11, PyTorch 2.14.1 (CPU), snnTorch 1.0.0, NumPy 2.2.6, pytest 9.1.1.
  Code edited in VS Code with Claude Code; heavy runs may use Google Colab.

## 2. Timeline
| Date (2026) | Event |
|---|---|
| 8 Oct | Shared repo skeleton on `main` (common/, data/, evaluation/, per-member folders, configs, docs, Colab template, tests) |
| 8 Oct | **Milestone 1** done: `PersonalSNNAdapter` + 27 tests (commit `bddd684`) |
| 9 Oct | **Milestone 2** done: synthetic data, training loop, decisions (a)(b)(c), 27 more tests |
| 12 Oct | Milestone 1 manual testing guide written (19 hand checks + 3 deliberate-bug checks) |
| 22 Oct | Streamlit demo for C3 (`scripts/c3_demo_app.py`), then ported to the team frontend page `Frontend/components/c3_adapter/page.py` |
| 23 Oct | **PP1** (Progress Presentation 1): Gamma deck (C3 = slides 9–11) + live demo |
| 11 Nov | Supervisor meeting on PP1 feedback — **comments not yet recorded here (add them)** |

## 3. Milestone 1 — the adapter (`adapter.py`)
**Architecture** (all sizes from `configs/c3_adapter.yaml → adapter`):
| Layer | Operation | Params |
|---|---|---|
| fc1 | Linear 256 → 64 (feature compression) | 16,448 |
| lif1 | snnTorch `Leaky`, 64 neurons, per-neuron β and V_th | 128 |
| fc2 | Linear 64 → 3 | 195 |
| lif2 | `Leaky`, 3 neurons = mild / moderate / severe | 6 |
| **Total** | | **16,777** (16,643 with β/V_th learning off) |

**Forward pass:** `check_features` → reject T' = 0 → fc1 on the whole sequence in one matmul →
transpose to time-first → membranes start at zero → loop over time (lif1 → fc2 → lif2) → stack
to batch-first `spike_record [B,T',3]` → `spike_counts = record.sum(1)` → `check_adapter_output`.

**LIF update (subtract reset, reset_delay=True):** `U[t] = β·U[t−1] + I[t] − S[t−1]·V_th`,
`S[t] = Θ(U[t] − V_th)`; atan surrogate for the gradient (snnTorch α = 2).

**Design choices and reasons:**
- Per-neuron β/V_th (+134 params, ~270 bytes fp16): one knob per neuron for M4 calibration.
- Membrane reset to zero each call: each window independent, no leakage between windows/subjects.
- Membrane not in `state_dict` (snnTorch non-persistent buffer): profile holds learned values only.
- fc1 before the time loop: one matmul instead of T' (helps the < 200 ms target).
- Subtract reset: charge above threshold is kept, so firing rate grows with input.
- Constructor rejects `in_features ≠ 256`, `n_classes ≠ 3`, unknown surrogate (ValueError).
- `from_config(load_config("c3_adapter"))` builds it from YAML; neuron must be `lif`.

**Results:** 27/27 C3 tests, 42/42 project tests (0.92 s). Size 65.5 KB fp32 → **32.8 KB fp16**
(target ~48 KB). Trainable ratio 0.048 (< 0.05) with a 330,496-param backbone; needs a backbone
> ~318,763 params. Gradient check passed on 20 seeds (0–19).

**Issues carried into M2 (all resolved there):** V_th could go ≤ 0; silent output → argmax
always "mild"; no real training loss yet.

## 4. Milestone 2 — toy end-to-end training
**Files (11):** new `synthetic.py`, `training.py`, `scripts/c3_toy_train.py`,
`tests/c3/test_synthetic.py` (8), `test_decision.py` (8), `test_training.py` (11); modified
`adapter.py` (decide, constrain_parameters, predict, _simulate, threshold_min), `__init__.py`,
`configs/c3_adapter.yaml` (threshold_min; `training`, `synthetic`, `toy_backbone` sections),
`tests/c3/conftest.py` (`toy_config` fixture), `docs/decision_log.md` (4 rows).

### 4.1 Synthetic data (`make_synthetic_dataset`)
Behaves like MODMA: one label per subject, many chronological windows per subject, subject-to-
subject variability, small noisy class differences.
- Channels split into 3 groups, window into 3 time segments: class k fires faster in channel
  group k during segment k (mild = early, moderate = middle, severe = late).
- `rate = base_rate·channel_gain + effect·signal_gain·template + window_noise`, spikes = Bernoulli.
- Overlap: per-subject log-normal channel gain and signal strength (jitter 0.3), per-window noise.
| Setting | Script | Tests (`toy_config`) |
|---|---|---|
| subjects per class | 8 (24 total) | 8 |
| windows per subject | 20 (480 total) | 10 |
| held-out subjects per class | 2 (6 test subjects) | 2 |
| n_steps × n_channels | 100 × 24 | 60 × 24 |
| base_rate / effect | 0.10 / 0.08 | 0.10 / 0.10 |
| subject_jitter / window_noise | 0.3 / 0.02 | same |
| data seed | 0 | 0 |
- `subject_train_test_split`: stratified by class, by SUBJECT, raises if a subject has 2 labels.
- `ToyBackbone`: fixed random LIF reservoir (Linear C_spk→256, gain 2/√C, bias −0.1, β 0.9,
  V_th 1.0, subtract reset), 6,400 params, never trained. Stand-in for C2 / fallback.

### 4.2 Training loop (`train_adapter`)
set_seed → `backbone.freeze()` → Adam over adapter params only (`check_optimizer_excludes`) →
features computed once under no_grad → per batch: forward → loss on time-first record → backward
→ step → `constrain_parameters()` → per epoch: `evaluate` (shared `classification_metrics`,
decide rule, loss, silent count). Returns history: loss[epochs+1], train/test metrics,
min_threshold, n_silent_test, seed, chance.
Config: epochs 25 (tests 12), lr 0.01, batch 32 (eval 256), seed 42, loss mse_count, 0.8/0.2.

### 4.3 Decisions (in `docs/decision_log.md`)
| | Choice | Why / evidence |
|---|---|---|
| (a) Loss | `mse_count_loss`, correct 0.8 / incorrect 0.2 | Targets are fractions of T' (any window length); keeps output neurons mid-range → fewer silent windows; same rate targets reused for M4. Rejected: CE on counts (= ce_count_loss; over-confident, pushes wrong neurons to 0), ce_rate_loss (weak per-step signal) |
| (b) V_th positive | Clamp after every update: V_th ≥ 0.1, β ∈ [0,1] | Keeps stored == used values (snnTorch clamps β only in forward; stored 1.3 would get zero gradient), profile readable, M4 can edit V_th directly. Evidence: without clamp min V_th −0.097 and 1 neuron ≤ 0 (fires every step); accuracy similar (0.800 vs 0.792) |
| (c) Silent output | Tie-break by max output membrane + silent flag; `predict()` returns (pred, silent) | Plain argmax called every silent window "mild" (bias). Contract kept. C4 should treat silent windows as "no spike evidence". Contract wording change = proposed, needs a shared PR |

### 4.4 Development record (why things are the way they are)
1. First toy backbone (random projection + sigmoid): test 0.333, everything "severe".
2. Data learnable? Linear probe 0.88 on raw counts → yes; problem was the adapter's input.
3. Cause: features ≈ 0.5 with spread 0.05; window-to-window input variation (std 0.028) ~10×
   smaller than fixed offsets between neurons (0.264); 31/64 hidden neurons never fired.
4. Fix: LIF reservoir backbone → train 0.95–1.00, test 0.53–0.59.
5. More subjects: no gain (reverted). 6. Effect 0.05 → 0.08: test 0.78 (adopted).
7. Weight decay 0.01: no gain (removed). 8. Speed 36 s → 13 s (features once, batch 32).
9. Test config: T=60, 10 windows, 12 epochs, effect 0.10 → ~2 s.
**Finding:** the adapter is sensitive to feature scaling — check C2's real features; per-feature
input scale/shift stays an M4 option.

### 4.5 Results (synthetic data only — no claim about real EEG)
Default run (data seed 0, training seed 42), 360 train windows / 18 subjects, 120 test windows /
6 unseen subjects:
| Measure | Value |
|---|---|
| Loss | 24.000 → 0.897 |
| Train accuracy | 0.986 |
| **Test accuracy** | **0.792** (chance 0.333) |
| **Test macro-F1** | **0.787** |
| Confusion (rows true m/mod/sev) | mild 38/2/0 · moderate 5/26/9 · severe 3/6/31 |
| Silent test windows | 0 / 120 |
| Lowest V_th | 0.100 (at the floor from epoch 19) |
| Time | 13–15 s on M1 CPU |
| trainable_ratio vs toy backbone | 0.724 (meaningless: toy backbone is tiny) |

Robustness (5 runs):
| train seed | data seed | train acc | test acc | test F1 |
|---|---|---|---|---|
| 42 | 0 | 0.986 | 0.792 | 0.787 |
| 1 | 0 | 0.992 | 0.725 | 0.715 |
| 42 | 1 | 0.961 | 0.542 | 0.505 |
| 7 | 2 | 0.997 | 0.750 | 0.742 |
| 3 | 3 | 0.958 | 0.650 | 0.653 |
| **mean** | | | **0.692** | **0.680** |
Honest headline = mean 0.692. Gap seen vs unseen subjects (0.96–1.00 vs 0.54–0.79) is what M4
calibration targets. Tests: 54/54 C3 (3.6–3.8 s), 69/69 project.

## 5. Frontend (after M2)
- `scripts/c3_demo_app.py`: standalone Streamlit demo (calls only real C3 functions). Tabs:
  Patient view (severity badge, per-window strip, input raster, output membrane vs V_th, output
  spikes, all held-out patients table), Training (before/after accuracy ≈ 0.26 → ~0.78, loss,
  accuracy per epoch, lowest V_th vs floor, confusion matrix), Frozen backbone & efficiency
  (SHA-256 bit-identical, 0 backbone trainable params, 16,777 adapter params, 32.8 KB fp16,
  ~40 ms/window preliminary), How it works. Honest banner: synthetic data; M4 not shown.
- Ported to the team frontend `Frontend/components/c3_adapter/page.py` (verify current state).
  Settings (data seed, training seed, epochs, Train button) on the page, keys prefixed `c3_`,
  `@st.cache_resource` on the experiment.
- Streamlit/Altair gotchas fixed: top legends eat small chart heights (use legend=None); never put
  `[ ]` in Altair field names (`"membrane U[t]"` broke the chart; brackets only in titles);
  use `width="stretch"` not `use_container_width`.
- Seeds: data seed = which synthetic patients exist and which 6 are held out; training seed =
  adapter's starting weights and batch order. Learning rate (0.01) is separate, in the config.

## 6. PP1 (23 Oct 2026)
Gamma deck (J26-DS-348 PP1 image version, Stratos dark-navy theme): C3 slides = intro (ID strip,
DS specialisation), content 1 (sub-problem, solution, requirements table, design excellence),
content 2 (prototype results, feedback, milestone timeline). Sub-problem framing: (1) one global
model doesn't fit every patient; (2) full retraining is too heavy for wearables and causes
forgetting; (3) depending only on C2's backbone is a risk. Requirements status at PP1: FR-01,
FR-02/04, FR-03, NFR-05 ✅; NFR-03 (M4), NFR-02 (M5), NFR-01 (M6) pending.

## 7. Viva / panel answers prepared
- **Why β ∈ [0,1]:** fraction of membrane kept per step; > 1 explodes, < 0 oscillates.
- **Why V_th ≥ 0.1, no upper limit:** ≤ 0 fires every step (no information; seen in M2 at
  −0.097); high V_th just fires less and training can lower it. Start 1.0 (snnTorch default);
  with β 0.9 steady membrane = 10·I, so input > 0.1 reaches it. Check starting value by firing
  rates (not 0%, not 100%); training learns each neuron's V_th (hidden 0.32–1.30 in the demo).
- **"0.69 on synthetic — what about real data?"** Synthetic proves the machinery (learns,
  generalises to unseen subjects, no leakage); real accuracy is unknown until MODMA. Plan:
  preprocessing (0.5–45 Hz, ICA for EOG/EMG), strong pretrained backbone, M4 calibration, class
  weighting + macro-F1, tuning on training subjects only, early stopping/augmentation,
  patient-level decision; evaluate LOSO with mean ± spread, baselines (uncalibrated adapter,
  full fine-tuning, simple classical model, published MODMA), paired t-test + Wilcoxon.
  Don't promise the proposal's ≥ 0.88 macro-F1 (3-class, subject-wise is harder).
- **Prior work (to cite, "to my knowledge" for novelty):** Garg et al. 2026 (personalised SNN
  for EEG, fine-tunes last FC layers ~9.5%, motor imagery, needs labels; +1.77 pts);
  Klein et al. 2025 (subject-specific low-rank adapters, CNN/Transformer, motor imagery, needs
  labels); Rest-Tuning (NeurIPS 2026, adapts EEG foundation models via resting-state EEG — read
  it); Sahu et al. 2025 IEEE Access (LIF SNN depression ~98%, no personalisation); Shah, Kasabov
  et al. 2019 NeuCube (STDP, depression, group-level). Method papers: Neftci 2019 (surrogate
  gradients), Eshraghian 2023 (snnTorch), Fang 2021 (learnable time constant), Houlsby 2019
  (adapters), Kirkpatrick 2017 (catastrophic forgetting), Diehl & Cook 2015 (STDP).
  Novel combination: spiking adapter on frozen backbone + label-free per-neuron V_th/β calibration
  + fallback STDP backbone, for depression severity on wearables.

## 8. Limitations (current)
Synthetic only; M4 not built; seen/unseen gap; results vary with held-out subjects (2 per class);
toy backbone (ratio not measurable); fallback not built (still depends on C2); adapter sensitive to
feature scaling; profile not saved/encrypted (32.8 KB is computed); latency only a laptop check;
3 classes only (healthy/minimal excluded); features cached in memory; calibration protocol and
contract wording not yet confirmed.

## 9. Open items / to do
- [ ] Record the supervisor's PP1 comments (11 Nov meeting) here and turn them into actions.
- [ ] Supervisor confirmation of the label-free calibration protocol → update decision log.
- [ ] Shared PR: Boundary 4 wording for `predict()` / silent flag (C4 + UI).
- [ ] Decide healthy / "minimal" class handling (PHQ-9 < 5).
- [ ] Confirm MODMA access request status.
- [ ] Make sure M1 + M2 + frontend are committed and pushed on `Personalized-Adaptive-Layer`.
- [ ] Proposal inconsistencies to fix in the final report: accuracy target 85% vs 88%; adaptation
  < 30 s vs < 2 min; NFR-04 written "=< 88%" (should be ≥); "Member 1" should be Component 2;
  SCNN → SNN; leftover "Skillaro" text; Raspberry Pi/Jetson vs "no hardware" budget.
- [ ] Next coding milestone: **M3 STDPFallbackBackbone** (see CLAUDE.md target).
- [ ] Project evidence to keep up: weekly logbook, recorded Teams meetings + minutes, Planner,
  regular commits, decision log, milestone reports.
