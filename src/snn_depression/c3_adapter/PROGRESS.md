# Component 3 — Progress memory (read at the start of every session)

Last updated: 20 December 2026 (Milestone 3 done; out-of-date points from the 18 Dec state check
fixed). This file replaces the lost Claude Code chat history. It records what was built, decided
and measured. Full details: `reports/M1_report.md`, `reports/M1_manual_testing_guide.md`,
`reports/M2_report.md`, `reports/M3_report.md` (+ `M3_report.pdf`). If anything here disagrees
with the code, the code
wins: tell the owner and fix this file.

---

## 1. Project context
- **Project:** J26-DS-348, SLIIT IT4010 Research Project 2026, AIMS research group, Data Science.
  "Patient-Adaptive Depression Prediction Using Online Learning in Spiking Neural Networks for EEG
  Signals". Wearable, on-device, 3-class severity.
- **Team and branches** (repo https://github.com/Thenura68/J26-DS-348-RP, public):
  | Component | Owner | Branch |
  |---|---|---|
  | C1 EEG-to-spike encoding (patient-adaptive thresholds + reconstruction check) | Rathnayake M.N.M (IT23354692) | `Encoding` |
  | C2 Global SNN backbone (LIF reservoir, STDP, intrinsic plasticity, surrogate gradients) | Wickramaarachchi W.A.R.J (IT23244498) | `Global-Model` |
  | **C3 Personalized SNN adapter + fallback backbone** | **Jayarathna P.D.T.M (IT23241596)** | `Personalized-Adaptive-Layer` |
  | C4 Temporal Spike Attribution (XAI), scalp maps | Edirisinghe M.R (IT23170698) | `Explainable-AI` |
- **Interface contract** (`docs/interface_contract.md` v0.1, `common/contracts.py`): spikes
  `[B,T,C_spk]` in {0,1}; backbone features `[B,T',256]` float32 (`FEATURE_DIM=256`); adapter
  output `spike_counts [B,3]` + `spike_record [B,T',3]`.
- **Classes (changed by the team on 20 Oct 2026, commit `e94c0ea`, C1):**
  - `CLASS_NAMES=("non_depressed","moderate","severe")`.
  - PHQ-9 bins 0–9 / 10–19 / 20–27 (cut-offs 10 and 20, Kroenke 2001; `common/labels.py`).
  - Healthy controls form `non_depressed`. On MODMA this gives 29 / 16 / 8 subjects and matches the
    psychiatrist groups (decision log 20 Oct, "Pending" supervisor sign-off).
  - Before that the classes were mild / moderate / severe (5–9 / 10–14 / ≥15). The M1/M2 reports
    and old notes say "mild" for index 0.
  - Consequence: class 0 is now "healthy". A silent window wrongly sent to class 0 would miss a
    depressed patient, which makes decision (c) of M2 more important.
- **Validation (shared, 20 Oct, "Pending" supervisor):**
  - subject-wise stratified 5-fold, repeated 5 times (seed 42), one shared `folds.json`
    (`configs/common.yaml → split`, `data/splits.py`);
  - in each fold the test subject's first 20% is calibration (label-free) and the last 80% is
    evaluation;
  - C3's earlier plan said leave-one-subject-out. **Align M4/M7 with the shared 5-fold** (to agree).
- **Dataset:** MODMA (Lanzhou University). The team has it: C1 has MODMA preprocessing, the
  contract quotes real subject counts, and there is a shared `folds.json`. It is **not on the
  owner's Mac yet** (`data/` holds only README.md; `SNN_DATA_ROOT` not set), so ask C1 for a local
  copy and the path. C2 also uses MUMTAZ and TDBRAIN.
- **C2's real backbone exists:** `c2_global_snn/backbone.py → GlobalSNNBackbone(FeatureBackbone)`,
  returns `[B,T',256]`.
  - C2's test `tests/c2/test_backbone.py::test_c3_adapter_integration` mounts our adapter on it,
    and it passes.
  - Size with C2's config (reservoir 128): 67,590 params (6 spike inputs) to 99,590 (256 inputs).
    The trainable ratio would be 0.14–0.20, not < 5% (see §5.6).
- **Environment (owner's Mac):** Apple M1, macOS 26, repo at `~/Documents/J26-DS-348-RP`.
  - `.venv`: Python 3.10.11, PyTorch 2.14.1 (CPU), snnTorch 1.0.0, NumPy 2.2.6, scikit-learn
    1.7.2, pytest 9.1.1.
  - Code edited in VS Code with Claude Code; heavy runs may use Google Colab.

## 2. Timeline (dates and commits checked against git on 18 Dec)
| Date (2026) | Event |
|---|---|
| 8 Oct | Shared repo skeleton on `main` (common/, data/, evaluation/, per-member folders, configs, docs, Colab template, tests) |
| 9 Oct | **Milestone 1**: `PersonalSNNAdapter` + 27 tests, commit `13cbe6b` (an earlier hash `bddd684` exists locally but is on no branch, probably amended) |
| 9 Oct | **Milestone 2** built: synthetic data, training loop, decisions (a)(b)(c), 27 more tests |
| 12 Oct | Milestone 1 manual testing guide written (19 hand checks + 3 deliberate-bug checks) |
| 15 Oct | M1 + M2 committed together (`d7c79b9`); merged into `main` on 18 Oct (`508df1d`) |
| 20 Oct | Team change (C1, `e94c0ea`): classes → non_depressed / moderate / severe; validation → stratified 5-fold × 5 |
| 22–23 Oct | C3 frontend page `Frontend/components/c3_adapter/page.py` (C1 made the skeleton `175eec7`; C3 page `41d1694`), merged into `main` 23 Oct |
| 23 Oct | **PP1** (Progress Presentation 1): Gamma deck (C3 = slides 9–11) + live demo |
| 11 Nov | Supervisor meeting on PP1 feedback — **comments not yet recorded here (add them)** |
| 3 Dec | C2 commit `5b85467` adds `tests/c2/test_trainer.py`, which imports a module that is not in the repo → full `pytest` stops at collection (not C3) |
| 18 Dec | PROGRESS.md + M1/M2 reports committed (`8716500`); read-only state check |
| 20 Dec | **Milestone 3** done: `STDPFallbackBackbone` + feature health + backbone comparison + 31 tests |

## 3. Milestone 1 — the adapter (`adapter.py`)
**Architecture** (all sizes from `configs/c3_adapter.yaml → adapter`):
| Layer | Operation | Params |
|---|---|---|
| fc1 | Linear 256 → 64 (feature compression) | 16,448 |
| lif1 | snnTorch `Leaky`, 64 neurons, per-neuron β and V_th | 128 |
| fc2 | Linear 64 → 3 | 195 |
| lif2 | `Leaky`, 3 neurons = non_depressed / moderate / severe | 6 |
| **Total** | | **16,777** (16,643 with β/V_th learning off) |

**Forward pass:**
1. `check_features`, and reject T' = 0.
2. fc1 on the whole sequence in one matmul.
3. Transpose to time-first; membranes start at zero.
4. Loop over time: lif1 → fc2 → lif2.
5. Stack back to batch-first `spike_record [B,T',3]`; `spike_counts = record.sum(1)`.
6. `check_adapter_output`.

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

**Results at the time:**
- Tests: 27/27 C3, 42/42 project (0.92 s).
- Size: 65.5 KB fp32 → **32.8 KB fp16** (target ~48 KB).
- Trainable ratio 0.048 (< 0.05) with a 330,496-param dummy backbone; needs a backbone of more
  than ~318,763 params.
- Gradient check passed on 20 seeds (0–19).

Note: `adapter.py`'s docstrings still say "[mild, moderate, severe]" and "mild" (old class names;
the code uses `CLASS_NAMES`, so behaviour is right). Fix the wording when adapter.py is next touched.

## 4. Milestone 2 — toy end-to-end training
**Files (11):**
- New: `synthetic.py`, `training.py`, `scripts/c3_toy_train.py`, `tests/c3/test_synthetic.py`
  (8), `test_decision.py` (8), `test_training.py` (11).
- Modified:
  - `adapter.py` (decide, constrain_parameters, predict, _simulate, threshold_min);
  - `__init__.py`;
  - `configs/c3_adapter.yaml` (threshold_min; `training`, `synthetic`, `toy_backbone` sections);
  - `tests/c3/conftest.py` (`toy_config` fixture);
  - `docs/decision_log.md` (4 rows).

### 4.1 Synthetic data (`make_synthetic_dataset`)
Behaves like MODMA: one label per subject, many chronological windows per subject, subject-to-
subject variability, small noisy class differences.
- Channels split into 3 groups, window into 3 time segments: class k fires faster in channel
  group k during segment k (class 0 = early, class 1 = middle, class 2 = late).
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
| STDP fit epochs (M3) | 3 | 1 |

- `subject_train_test_split`: stratified by class, by SUBJECT, raises if a subject has 2 labels.
- `ToyBackbone`: fixed random LIF reservoir, never trained, 6,400 params; the stand-in for C2 /
  the fallback.
  - Linear C_spk→256, gain 2/√C, bias −0.1.
  - β 0.9, V_th 1.0, subtract reset.

### 4.2 Training loop (`train_adapter`)
Steps:
1. `set_seed`, then `backbone.freeze()`.
2. Adam over adapter params only (`check_optimizer_excludes`).
3. Features computed once under no_grad.
4. Per batch: forward → loss on the time-first record → backward → step → `constrain_parameters()`.
5. Per epoch: `evaluate` (shared `classification_metrics`, decide rule, loss, silent count).

It returns a history: loss[epochs+1], train/test metrics, min_threshold, n_silent_test, seed,
chance.

Config: epochs 25 (tests 12), lr 0.01, batch 32 (eval 256), seed 42, loss mse_count, 0.8/0.2.

### 4.3 Decisions (in `docs/decision_log.md`)
| | Choice | Why / evidence |
|---|---|---|
| (a) Loss | `mse_count_loss`, correct 0.8 / incorrect 0.2 | Targets are fractions of T' (any window length); keeps output neurons mid-range → fewer silent windows; same rate targets reused for M4. Rejected: CE on counts (= ce_count_loss; over-confident, pushes wrong neurons to 0), ce_rate_loss (weak per-step signal) |
| (b) V_th positive | Clamp after every update: V_th ≥ 0.1, β ∈ [0,1] | Keeps stored == used values (snnTorch clamps β only in forward; stored 1.3 would get zero gradient), profile readable, M4 can edit V_th directly. Evidence: without clamp min V_th −0.097 and 1 neuron ≤ 0 (fires every step); accuracy similar (0.800 vs 0.792) |
| (c) Silent output | Tie-break by max output membrane + silent flag; `predict()` returns (pred, silent) | Plain argmax called every silent window class 0 (bias; class 0 is now non_depressed). Contract kept. C4 should treat silent windows as "no spike evidence". Contract wording change = proposed, needs a shared PR |

### 4.4 Development record (why things are the way they are)
1. First toy backbone (random projection + sigmoid): test 0.333, everything "severe".
2. Data learnable? Linear probe 0.88 on raw counts → yes; problem was the adapter's input.
3. Cause: features ≈ 0.5 with spread 0.05; window-to-window input variation (std 0.028) ~10×
   smaller than fixed offsets between neurons (0.264); 31/64 hidden neurons never fired.
4. Fix: LIF reservoir backbone → train 0.95–1.00, test 0.53–0.59.
5. More subjects: no gain (reverted).
6. Effect 0.05 → 0.08: test 0.78 (adopted).
7. Weight decay 0.01: no gain (removed).
8. Speed 36 s → 13 s (features once, batch 32).
9. Test config: T=60, 10 windows, 12 epochs, effect 0.10 → ~2 s.

**Finding:** the adapter is sensitive to feature scaling. Check C2's real features; per-feature
input scale/shift stays an M4 option.

### 4.5 Results (synthetic data only — no claim about real EEG)
Default run (data seed 0, training seed 42), 360 train windows / 18 subjects, 120 test windows /
6 unseen subjects. Re-run on 18 and 20 Dec: identical.

| Measure | Value |
|---|---|
| Loss | 24.000 → 0.897 |
| Train accuracy | 0.986 |
| **Test accuracy** | **0.792** (chance 0.333) |
| **Test macro-F1** | **0.787** |
| Confusion (rows true non_depressed/moderate/severe) | 38/2/0 · 5/26/9 · 3/6/31 |
| Silent test windows | 0 / 120 |
| Lowest V_th | 0.100 (at the floor from epoch 19) |
| Time | 13–17 s on M1 CPU |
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

- The honest headline is the mean, 0.692.
- The gap between seen and unseen subjects (0.96–1.00 vs 0.54–0.79) is what M4 calibration
  targets.
- Tests at the time: 54/54 C3 (3.6–3.8 s), 69/69 project.

## 5. Milestone 3 — fallback STDP backbone (20 Dec 2026)
Full report: `reports/M3_report.md`; PDF version for supervisors/team: `reports/M3_report.pdf`
(16 pages, A4; same content plus two figures in Section 9: per-seed toy vs fallback test accuracy,
STDP weight change per epoch; built with reportlab outside the repo from the .md). The panel
comment was "get rid of dependency" on C2. Answer:
C3's own unsupervised backbone behind the same `FeatureBackbone` contract. The adapter, training
loop, ToyBackbone and the M2 config sections are **unchanged**.

### 5.1 Files
| File | Status | Contents |
|---|---|---|
| `fallback_backbone.py` | Rewritten (was a stub) | `STDPFallbackBackbone`: `from_config`, `stdp_fit` (no labels arg), `extract`, shared `_simulate`, `_k_winners`, `_normalise_weights`, `_intrinsic_plasticity`; `fit_history` |
| `feature_health.py` | New | `feature_health` (no labels), `linear_probe` (labels only to evaluate), `subject_probe` |
| `experiment.py` | New | `make_toy_split`, `build_backbone` (gets ONLY training spikes, fits, freezes), `run_toy_experiment` (shared by scripts + tests) |
| `__init__.py` | Modified | exports |
| `configs/c3_adapter.yaml` | Modified | new keys under `fallback_backbone` (stdp.w_max, stdp.weight_mean, neuron, inhibition, homeostasis, fit, seed); existing keys unchanged |
| `scripts/c3_toy_train.py` | Modified | `--backbone {toy,fallback}` (default toy), `--data-seed`; backbone + health report; aligned confusion matrix |
| `scripts/c3_compare_backbones.py` | New | toy vs fallback on the 5 M2 seed pairs (≈ 3 min) |
| `tests/c3/conftest.py` | Modified | `toy_config`: 1 STDP fit epoch |
| `tests/c3/test_fallback_backbone.py` | New | 31 tests |
| `docs/decision_log.md` | Modified | 6 rows: (a)–(e) + fit-on-training-subjects rule |

### 5.2 How it works
- **Network:** spikes `[B,T,C_spk]` → W (256 × C_spk, weights in [0, 1]) → 256 LIF neurons
  (β = exp(−4/40) = 0.905, subtract reset, membrane reset to 0 per window) → hard k-WTA → binary
  spikes `[B,T,256]`.
- **k-WTA:** of the neurons above V_th, only the 16 with the largest U − V_th spike; ties go to the
  lowest index.
- **STDP (trace-based pair rule):**
  - pre and post traces decay by 0.819 per step (τ 20 ms at dt 4 ms);
  - ΔW = a_plus·Sᵀx̄ − a_minus·ȳᵀx (0.01 / 0.012), averaged over the batch;
  - then clip to [0, 1] and L1-normalise each neuron's weights to sum 0.2·C_spk.
- **Intrinsic plasticity:** after each fit batch V_th += 1.0·(rate − 0.0625), floor 0.1.
- **Freezing and determinism:**
  - Weights and thresholds are `nn.Parameter(requires_grad=False)`: learned values, counted by
    `count_parameters`, never touched by gradients.
  - `stdp_fit` refuses to run after `freeze()`.
  - `extract()` has no learning path and is deterministic.
  - The backbone's own generator is seeded with the data seed in the scripts (like ToyBackbone).
- **Leakage rule:** STDP is unsupervised, but it is still fitted on the TRAINING subjects only
  (`build_backbone` never receives test spikes). Test subjects only pass through the frozen
  `extract()`.

### 5.3 Decisions (chosen by the owner on 20 Dec; rows in `docs/decision_log.md`)
| | Choice | Rejected | Evidence |
|---|---|---|---|
| (a) Inhibition | Hard k-WTA, k = 16, same in fit and extract | 1-WTA (too sparse), soft lateral inhibition (hard to tune/defend) | Highest neuron correlation 0.775 vs 0.904 without; adapter < 0.40 on the short test fit without it |
| (b) STDP rule | Additive pair STDP, hard bounds [0, 1], L1 normalisation | Multiplicative (neurons more alike), Diehl & Cook post-only | 0 near-duplicates; all neurons vary between windows |
| (c) Homeostasis | Intrinsic plasticity to 16/256, floor 0.1, frozen after fit | Adaptive θ, both | Rates 0.056–0.071 vs 0.036–0.119 without IP; mirrors M4 rate-matching |
| (d) Output | Binary spikes, T' = T | Traces, time-binned counts | Like-for-like with ToyBackbone; event-driven |
| (e) Time | dt 4 ms, τ_pre/post 20 ms, τ_mem 40 ms; 3 fit epochs (tests 1) | dt 1 ms, unitless steps | Real 250 Hz units (same as C2); fit 1.3 s |

No value was tuned on test results; `ip_rate` 1.0 was set before the first run and kept.

### 5.4 Results (synthetic only)
- **Default run (42, 0), fallback:** STDP fit 3 epochs in 1.3 s.
  - Test accuracy **0.783**, macro-F1 **0.779**; toy gives 0.792 / 0.787.
  - Confusion 38/2/0 · 2/31/7 · 4/11/25; 0 silent windows.
  - The adapter's lowest V_th is 0.404 (it never reaches the floor, because the fallback always
    gives ~16 spikes per step).
- **Feature health (training windows):**
  - 0 silent neurons; rates 0.056–0.071 (test windows 0.037–0.100); 16.0 spikes per step;
  - 100% of neurons vary between windows; window variation 0.037 vs neuron offset 0.002 (the
    opposite of the M2 failure);
  - 0 near-duplicates; highest r 0.775 (toy 0.856).
- **Linear probe** on held-out subjects: raw input 0.800, toy 0.767, fallback 0.758. No backbone
  adds class information beyond the input.
- **Subject probe** (18 training subjects, chance 0.056): raw 0.894, toy 0.878, fallback 0.872.
  STDP does not add subject identity beyond the input.
- **5-seed comparison** (same data, adapter and config):

  | train seed | data seed | toy test acc / F1 | fallback test acc / F1 |
  |---|---|---|---|
  | 42 | 0 | 0.792 / 0.787 | 0.783 / 0.779 |
  | 1 | 0 | 0.725 / 0.715 | 0.717 / 0.701 |
  | 42 | 1 | 0.542 / 0.505 | 0.650 / 0.629 |
  | 7 | 2 | 0.750 / 0.742 | 0.767 / 0.767 |
  | 3 | 3 | 0.650 / 0.653 | 0.608 / 0.615 |
  | **mean ± sd** | | **0.692 ± 0.098 / 0.680 ± 0.109** | **0.705 ± 0.075 / 0.698 ± 0.076** |

  - 0 silent windows in all 10 runs.
  - The fallback is better in 2 of 5 pairs; mean difference +0.013, too few runs for any claim.
  - **Honest reading:** about the same as the random reservoir, but owned by C3, label-free and
    fitted in ~1.3 s → **the adapter no longer depends on C2**.
- **Convergence:** relative weight change per epoch 0.263 / 0.200 / 0.165, and still 0.064 at
  epoch 10, so it is **not fully settled after 3 epochs**. Choose the epoch count later on
  training subjects only.
- **Trainable ratio:** 0.724 here (6,400 learned values).
  - On real MODMA (256 inputs) it would be ≈ 0.20, and on a 3-channel wearable ≈ 0.90.
  - < 5% needs a backbone of more than 318,763 params (≥ 1,245 input channels for one layer).
  - **Not met, and the backbone was not inflated.** C2 has the same problem; the target needs
    discussion.

### 5.5 Tests and checks
- 31 new tests: contract, no-labels signature, bounds and normalisation, IP floor, determinism,
  freeze, health limits, probes on planted signals, a spy on `stdp_fit` (training windows only),
  M2 equivalence of the shared pipeline, the same adapter on both backbones, and end-to-end ≥ 0.40.
- **Agreed limits:** silent ≤ 5%, max rate ≤ 0.5, near-duplicates ≤ 10%, ≥ 90% varying,
  accuracy ≥ 0.40.
- **Deliberate-bug checks** (planted in memory): all 5 caught.
  - extract learns;
  - no k-WTA;
  - no normalisation;
  - no IP (caught only by the threshold test: 1 epoch is too short for neurons to die);
  - fit on train + test.
- **Results:** `pytest tests/c3` → 85 passed in ~9–10 s.

## 6. Frontend (after M2)
- `Frontend/components/c3_adapter/page.py` is committed and merged into `main` (23 Oct).
  - It reproduces the toy script at its defaults (data seed 0, training seed 42, 25 epochs).
  - Settings are on the page; keys are prefixed `c3_`; `@st.cache_resource` on the experiment.
  - It uses `CLASS_NAMES`, so it already shows non_depressed / moderate / severe.
  - It is imported fine by `tests/test_frontend.py`.
- **Tabs** (the team's `STANDARD_SECTIONS`):
  - Sub-problem and approach: How it works.
  - Prototype and results: Patient view + Training.
  - User requirements met: Frozen backbone & efficiency (live latency, bit-identical check with
    `torch.equal`).
  - Design contribution.
- **`scripts/c3_demo_app.py` (the standalone demo) was never committed and is not in the repo.**
  Some features listed for it before are not on the team page: input raster, before/after accuracy
  0.26 → 0.78, SHA-256 check, "~40 ms".
- **Not changed in M3:** the page does not show the fallback backbone yet. Adding a backbone
  selector is a possible later step.
- Streamlit/Altair gotchas fixed:
  - top legends eat small chart heights (use legend=None);
  - never put `[ ]` in Altair field names (`"membrane U[t]"` broke the chart; brackets only in
    titles);
  - use `width="stretch"`, not `use_container_width`.
- Seeds:
  - data seed = which synthetic patients exist, which 6 are held out, and (M3) the backbone's
    weights;
  - training seed = the adapter's starting weights and batch order;
  - learning rate (0.01) is separate, in the config.

## 7. PP1 (23 Oct 2026)
- **Deck:** Gamma, "J26-DS-348 PP1 image version", Stratos dark-navy theme.
- **C3 slides:**
  - intro (ID strip, DS specialisation);
  - content 1 (sub-problem, solution, requirements table, design excellence);
  - content 2 (prototype results, feedback, milestone timeline).
- **Sub-problem framing:**
  1. One global model doesn't fit every patient.
  2. Full retraining is too heavy for wearables and causes forgetting.
  3. Depending only on C2's backbone is a risk. M3 has now removed this one.
- **Requirements status at PP1:** FR-01, FR-02/04, FR-03, NFR-05 ✅; NFR-03 (M4), NFR-02 (M5),
  NFR-01 (M6) pending.

## 8. Viva / panel answers prepared
- **Why β ∈ [0,1]:** fraction of membrane kept per step; > 1 explodes, < 0 oscillates.
- **Why V_th ≥ 0.1, no upper limit:**
  - V_th ≤ 0 fires on every step, which carries no information (seen in M2 at −0.097).
  - A high V_th just fires less, and training can lower it.
  - Start at 1.0 (snnTorch default). With β 0.9 the steady membrane is 10·I, so any input > 0.1
    reaches it.
  - Check the starting value by firing rates (not 0%, not 100%). Training learns each neuron's
    V_th (hidden 0.32–1.30 in the demo).
- **"0.69 on synthetic — what about real data?"**
  - Synthetic data proves the machinery: it learns, generalises to unseen subjects, and has no
    leakage. Real accuracy is unknown until MODMA.
  - Plan:
    - preprocessing (0.5–45 Hz, ICA for EOG/EMG), a strong pretrained backbone, M4 calibration;
    - class weighting + macro-F1, tuning on training subjects only, early stopping/augmentation,
      a patient-level decision;
    - evaluate on the shared subject-wise folds with mean ± spread;
    - baselines: uncalibrated adapter, full fine-tuning, a simple classical model, published MODMA;
    - statistics: paired t-test + Wilcoxon.
  - Don't promise the proposal's ≥ 0.88 macro-F1 (3 classes, subject-wise is harder).
- **(M3) Why does STDP need inhibition?** Without competition, Hebbian learning drives every neuron
  to the same strongest input pattern. k-WTA lets only the best-matching 16 neurons spike and learn,
  so neurons specialise. Evidence: highest neuron correlation 0.775 with vs 0.904 without.
- **(M3) Why is the IP target 16/256?** It is each neuron's fair share of the k spikes. It keeps
  the cap binding on almost every step, so the competition stays strong, and IP equalises who wins.
- **(M3) Why fit STDP only on training subjects if it uses no labels?** The features would adapt
  to the test subjects' data. That is leakage of their distribution even without labels.
- **(M3) It isn't better than the random toy backbone — so why build it?** Its purpose is
  independence from C2 (panel comment), not accuracy.
  - A one-layer backbone can only re-express its input (raw-input probe 0.800 ≥ every backbone).
  - It matches the reservoir (0.705 vs 0.692) while being C3's own, label-free and fitted in ~1 s.
- **(M3) Why not meet < 5% by making it bigger?** Extra parameters would add no information, and
  would cost memory and energy on a wearable. Report it honestly and discuss the target (C2 has the
  same issue).
- **(M3) Did STDP converge?** Not fully after 3 epochs (weight change 0.165 at epoch 3, 0.064 at
  epoch 10). The features are already healthy. The epoch count will be chosen on training subjects
  only.
- **Prior work (to cite, "to my knowledge" for novelty):**
  - Garg et al. 2026: personalised SNN for EEG; fine-tunes the last FC layers (~9.5%); motor
    imagery; needs labels; +1.77 pts.
  - Klein et al. 2025: subject-specific low-rank adapters on CNN/Transformer; motor imagery; needs
    labels.
  - Rest-Tuning (NeurIPS 2026): adapts EEG foundation models via resting-state EEG — read it.
  - Sahu et al. 2025, IEEE Access: LIF SNN for depression, ~98%, no personalisation.
  - Shah, Kasabov et al. 2019, NeuCube: STDP, depression, group-level.
  - Method papers: Neftci 2019 (surrogate gradients), Eshraghian 2023 (snnTorch), Fang 2021
    (learnable time constant), Houlsby 2019 (adapters), Kirkpatrick 2017 (catastrophic
    forgetting), Diehl & Cook 2015 (STDP + WTA + adaptive thresholds; the M3 reference).
  - Novel combination: a spiking adapter on a frozen backbone + label-free per-neuron V_th/β
    calibration + a fallback STDP backbone, for depression severity on wearables.

## 9. Limitations (current)
- Synthetic data only; M4 not built.
- Seen/unseen subject gap; results vary with which subjects are held out (2 per class).
- Trainable ratio < 5% not met by the fallback (0.72 synthetic, ≈ 0.20 on MODMA) or by C2.
- STDP not fully settled after 3 epochs.
- The one-layer fallback adds no class information beyond its input.
- Strong subject identity in all features.
- The adapter is sensitive to feature scaling.
- Profile not saved/encrypted (32.8 KB is computed); latency is only a laptop check.
- Features cached in memory.
- Calibration protocol, class scheme and contract wording not yet confirmed by the supervisor.
- The frontend does not show the fallback.

## 10. Open items / to do
- [ ] Record the supervisor's PP1 comments (11 Nov meeting) here and turn them into actions.
- [ ] Supervisor confirmation of the label-free calibration protocol → update decision log.
- [ ] Supervisor sign-off on the team's class scheme (non_depressed / moderate / severe) and the
  shared 5-fold validation; align C3's M4/M7 plan (was leave-one-subject-out).
- [ ] Raise the trainable-ratio problem (§5.4) with the supervisor and team: resize, or redefine
  the < 5% target.
- [ ] Shared PR: Boundary 4 wording for `predict()` / silent flag (C4 + UI).
- [ ] Get MODMA locally from C1 (set `SNN_DATA_ROOT`); then run the fallback on real C1 spikes.
- [ ] Tell C2 (Wickramaarachchi) and C4 (Edirisinghe): full `pytest` stops at collection.
  - `tests/c2/test_trainer.py` imports the missing `c2_global_snn.trainer`;
  - `tests/c4/test_baseline.py` needs `shap` (not in requirements.txt).
  - Not C3 files — don't edit them.
- [ ] Decide the number of STDP fit epochs with a training-subjects-only criterion.
- [ ] Fix old class wording in `adapter.py` docstrings ("mild") and in the root CLAUDE.md
  (shared file → via the team).
- [ ] `START_NEW_SESSION_PROMPT.md` (untracked, repo root): don't commit it there.
- [ ] Proposal inconsistencies to fix in the final report:
  - accuracy target 85% vs 88%;
  - adaptation < 30 s vs < 2 min;
  - NFR-04 written "=< 88%" (should be ≥);
  - "Member 1" should be Component 2;
  - SCNN → SNN;
  - leftover "Skillaro" text;
  - Raspberry Pi/Jetson vs "no hardware" budget;
  - class names now non_depressed / moderate / severe;
  - validation now shared 5-fold.
- [x] M1 + M2 + frontend committed and pushed (checked 18 Dec; M1/M2/frontend are on `main`).
- [x] Healthy / "minimal" class handling: decided by the team on 20 Oct (healthy controls =
  non_depressed), pending supervisor (see above).
- [x] M3 STDPFallbackBackbone (20 Dec).
- [ ] Next coding milestone: **M4 population training + label-free patient calibration**.
- [ ] Project evidence to keep up: weekly logbook, recorded Teams meetings + minutes, Planner,
  regular commits, decision log, milestone reports.

## 11. Commands and current state
```bash
source .venv/bin/activate
pytest tests/c3                                     # 85 passed (~9–10 s)
pytest                                              # stops: 2 collection errors in C2/C4 test files
pytest --continue-on-collection-errors              # 236 passed, 2 errors (20 Dec)
python scripts/c3_toy_train.py                      # toy: 0.792 / 0.787 (M2 run, unchanged)
python scripts/c3_toy_train.py --backbone fallback  # fallback: 0.783 / 0.779
python scripts/c3_compare_backbones.py              # 5 seed pairs × 2 backbones (~3 min)
```
