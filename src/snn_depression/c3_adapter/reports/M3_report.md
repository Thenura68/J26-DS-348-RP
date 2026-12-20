J26-DS-348 · SLIIT IT4010 Research Project

**Personalized SNN Adapter Layer**

Milestone 3 Report

*Fallback STDP backbone: Component 3's own unsupervised spiking feature extractor*

Component 3 — Patient-Adaptive Classification for Depression Severity Staging

| **Item**         | **Details**                                                                                                  |
|------------------|--------------------------------------------------------------------------------------------------------------|
| Author           | Jayarathna P.D.T.M (IT23241596)                                                                              |
| Supervisor       | Dr. Mahima Weerasinghe                                                                                       |
| Co-supervisor    | Ms. Adya Dissanayake                                                                                         |
| Branch           | Personalized-Adaptive-Layer                                                                                  |
| Repository       | https://github.com/Thenura68/J26-DS-348-RP                                                                   |
| Milestone status | Complete — 85 of 85 Component 3 tests pass (31 new); whole project 236 passed, 2 collection errors in C2/C4 test files (Section 8.4) |
| Headline result  | Synthetic data only: over the 5 Milestone 2 seed pairs the adapter reaches test accuracy 0.705 ± 0.075 on the fallback backbone vs 0.692 ± 0.098 on ToyBackbone (chance 0.333): about the same, without depending on C2 |
| Report date      | 20 December 2026                                                                                             |

**Contents**

[1. Introduction](#1-introduction)

[2. What was built](#2-what-was-built)

[3. The fallback backbone](#3-the-fallback-backbone)

[4. Feature health and probes](#4-feature-health-and-probes)

[5. Design decisions](#5-design-decisions)

[6. Command-line scripts](#6-command-line-scripts)

[7. Development record](#7-development-record)

[8. Testing and verification](#8-testing-and-verification)

[9. Results](#9-results)

[10. Acceptance criteria and evidence](#10-acceptance-criteria-and-evidence)

[11. Limitations](#11-limitations)

[12. Next steps](#12-next-steps)

[13. How to reproduce](#13-how-to-reproduce)

# 1. Introduction

## 1.1 Purpose of this report

This report documents Milestone 3 of Component 3 (C3). Until now the adapter could only run on a
backbone it did not own: Component 2's GlobalSNNBackbone, or the fixed random ToyBackbone used for
testing. At the topic assessment the panel asked C3 to "get rid of dependency" on C2. Milestone 3
answers that comment with **STDPFallbackBackbone**: C3's own spiking feature extractor that learns
**without labels** (spike-timing-dependent plasticity, STDP) and implements the same
`FeatureBackbone` contract as C2. The unchanged PersonalSNNAdapter runs on it.

The report records what was built, the five design decisions and their evidence, the tests
(including deliberate-bug checks), the results, a comparison with ToyBackbone on the five
Milestone 2 seed pairs, and the limitations. It is written for the supervisors and the project
team, and as viva preparation.

**All data in this milestone is synthetic.** The results show that the machinery works. They say
nothing about classification accuracy on real EEG.

**Class names.** Since the shared contract change of 20 October 2026, the three classes are
`non_depressed / moderate / severe` (PHQ-9 0–9 / 10–19 / 20–27; `common/contracts.py`). The
Milestone 2 report called class 0 "mild"; it is the same index.

## 1.2 Scope

### In scope

- STDPFallbackBackbone: LIF neurons, k-winners-take-all, trace-based pair STDP, weight
  normalisation, intrinsic plasticity; `stdp_fit` (no labels) and `extract` (fallback_backbone.py).
- Feature health measures and two probes (feature_health.py).
- One shared pipeline function used by the scripts and the tests (experiment.py), which fits the
  backbone on the training subjects only.
- `--backbone {toy,fallback}` and `--data-seed` on scripts/c3_toy_train.py; a new comparison script
  scripts/c3_compare_backbones.py.
- 31 new tests (tests/c3/test_fallback_backbone.py) and six decision-log rows.

### Out of scope

- Real EEG data (MODMA), patient calibration (Milestone 4), profile export (Milestone 5), latency
  profiling (Milestone 6).
- Changes to shared code and the frontend. `common/`, `data/`, `evaluation/`,
  `configs/common.yaml`, `docs/interface_contract.md` and `Frontend/` were not modified.
- Changes to the adapter, the training loop and ToyBackbone. `adapter.py`, `training.py` and
  `synthetic.py` are unchanged, and so are the `adapter`, `training`, `synthetic` and
  `toy_backbone` config sections.

## 1.3 Acceptance criteria

Milestone 3 is complete when tests show that:

- the backbone returns `[B, T, 256]` float32 binary features for any B and T and passes the
  contract checks;
- `stdp_fit` changes the weights, has no labels argument and keeps the weights bounded and
  normalised;
- the same seed gives identical weights and features, and a different seed gives different ones;
- after fitting and freezing nothing is trainable and `extract()` changes no value;
- firing is healthy and the features vary between windows and between neurons;
- the pipeline fits the backbone only on training subjects;
- an adapter trained on its features beats chance, and the same adapter class runs on both
  backbones;
- the Milestone 2 result is unchanged;
- all 54 earlier tests still pass.

Section 10 maps each criterion to its evidence.

# 2. What was built

## 2.1 The pipeline with the fallback backbone

| **Stage**                                                   | **Code**                                  | **Output shape (script run)**                      |
|-------------------------------------------------------------|-------------------------------------------|----------------------------------------------------|
| 1\. Synthetic spike trains, one label per subject            | make_synthetic_dataset                    | spikes \[480, 100, 24\]                            |
| 2\. Subject-wise split (6 of 24 subjects held out)           | make_toy_split → subject_train_test_split | 360 train / 120 test windows                       |
| 3\. Unsupervised STDP fit on the **training** windows only   | build_backbone → STDPFallbackBackbone.stdp_fit | weights \[256, 24\], thresholds \[256\]       |
| 4\. Freeze                                                   | FeatureBackbone.freeze                    | no trainable parameters, eval mode                 |
| 5\. Feature health and probes (labels only to evaluate)      | feature_health, linear_probe, subject_probe | numbers only                                     |
| 6\. Trainable adapter, trained exactly as in Milestone 2     | PersonalSNNAdapter, train_adapter         | spike_counts \[B, 3\], spike_record \[B, 100, 3\] |

## 2.2 Files changed

| **File**                                              | **Status** | **Contents**                                                                                   |
|-------------------------------------------------------|------------|------------------------------------------------------------------------------------------------|
| src/snn_depression/c3_adapter/fallback_backbone.py    | Rewritten (was a stub) | STDPFallbackBackbone: from_config, stdp_fit, extract, \_simulate, \_k_winners, \_normalise_weights, \_intrinsic_plasticity |
| src/snn_depression/c3_adapter/feature_health.py       | New        | feature_health, linear_probe, subject_probe                                                    |
| src/snn_depression/c3_adapter/experiment.py           | New        | make_toy_split, build_backbone, run_toy_experiment (shared by scripts and tests)               |
| src/snn_depression/c3_adapter/\_\_init\_\_.py         | Modified   | Exports the new classes and functions                                                          |
| configs/c3_adapter.yaml                               | Modified   | New keys under fallback_backbone (stdp.w_max, stdp.weight_mean, neuron, inhibition, homeostasis, fit, seed); existing keys unchanged |
| scripts/c3_toy_train.py                               | Modified   | --backbone {toy,fallback}, --data-seed; backbone report; aligned confusion matrix              |
| scripts/c3_compare_backbones.py                       | New        | Toy vs fallback on the 5 Milestone 2 seed pairs                                                |
| tests/c3/conftest.py                                  | Modified   | toy_config: 1 STDP fit epoch                                                                   |
| tests/c3/test_fallback_backbone.py                    | New        | 31 tests                                                                                       |
| docs/decision_log.md                                  | Modified   | 6 rows: decisions (a)–(e) and the fit-on-training-subjects rule                                |

# 3. The fallback backbone

## 3.1 Architecture

```
spikes [B, T, C_spk]
  → W (256 × C_spk, every weight in [0, w_max])      input current I[t] = W x[t]
  → 256 excitatory LIF neurons, one threshold V_th per neuron
  → hard k-winners-take-all: at most k = 16 neurons spike per step
  → output spikes [B, T, 256] in {0, 1}               (T' = T)
```

Plain PyTorch, no BindsNET; all learning runs under `torch.no_grad()`. The input weights and the
thresholds are the only learned values. Both are stored as `nn.Parameter(requires_grad=False)`:
they are learned by STDP and intrinsic plasticity, never by gradients, and `count_parameters`
counts them honestly (6,400 values with 24 channels).

## 3.2 Neuron dynamics and k-winners-take-all

Per time step (subtract reset, as in ToyBackbone and the adapter):

    U[t] = β · U[t−1] + I[t]
    S[t] = kWTA(U[t] − V_th)
    U[t] ← U[t] − S[t] · V_th

How kWTA works:

- Only neurons above threshold (margin U − V_th > 0) can spike.
- Of those, only the k = 16 with the largest margin do.
- A stable sort sends ties to the lowest index, the same convention as `decide()` in the adapter.

The membrane U is a state. It is reset to zero for every window, so there is no memory between
windows, batches or subjects.

With the agreed weight scale, every neuron is pushed above threshold within a few steps, so the
16-spike cap binds on almost every step. The layer therefore always emits about 16 spikes per step
(15.95 measured). The information is in **which** neurons win, not in how many fire.

## 3.3 Learning rule: trace-based pair STDP with weight normalisation

    pre trace   x̄[t] = λ_pre · x̄[t−1] + x[t]           λ_pre  = exp(−4/20) = 0.819
    post trace  ȳ[t] = λ_post · ȳ[t−1] + S[t]          λ_post = exp(−4/20) = 0.819
    ΔW = a_plus · S[t]ᵀ x̄[t] − a_minus · ȳ[t]ᵀ x[t]   (averaged over the windows of a batch)

The two terms:

- **LTP (pre-before-post):** when a neuron spikes, the weights from its recently active inputs grow.
- **LTD (post-before-pre):** when an input spikes, its weights to recently active neurons shrink.

After every update the weights are clipped to [0, w_max = 1]. Then each neuron's weights are
rescaled to sum to 0.2 × C_spk (L1 normalisation). The rescaling is followed by a final clip, which
only binds when one weight would exceed w_max.

*Why it learns useful features.* With rate-coded input, the average change of a weight is
proportional to:

    the neuron's rate × (a_plus × the input's rate while the neuron fires − a_minus × the input's average rate)

An input that is more active when the neuron fires grows. Others shrink, because a_minus > a_plus.

The normalisation does two jobs:

- It turns growth on some inputs into a relative loss on the others (competition between synapses).
- It gives every neuron the same total input, so a neuron can only win the k-WTA by matching the
  input pattern, not by having bigger weights.

Only the k winners spike, so only they get LTP. Two neurons therefore cannot keep learning the same
pattern.

## 3.4 Homeostasis: intrinsic plasticity

After every fit batch:

    V_th ← max(V_th + 1.0 × (rate − 0.0625), 0.1)

where `rate` is the neuron's spikes per step in that batch.

- A neuron above the target gets a higher threshold and wins less.
- A neuron below the target wins more.

The target is 16 / 256 = 6.25%, each neuron's fair share of the k-WTA spikes. This stops a neuron
from dying (never winning) or dominating (winning every step). The 0.1 floor has the same reason as
the adapter's: V_th ≤ 0 would make a neuron fire on every step.

This is the same idea as the Milestone 4 calibration: move thresholds until firing rates match
targets, without labels.

## 3.5 Fitting, freezing and leakage

- **No labels.** `stdp_fit(spikes, epochs, batch_size)` has no labels argument at all, and a test
  checks the signature.
- **Order of the data.** Windows are shuffled with the backbone's own `torch.Generator` (seeded
  like ToyBackbone), so the global RNG that seeds the adapter is never touched.
- **Training subjects only.** STDP is unsupervised, but fitting it on test subjects would still let
  the features adapt to them, which is a form of leakage. `experiment.build_backbone` receives the
  training windows' spikes and nothing else, then freezes the backbone. A spy test confirms that
  `stdp_fit` saw exactly the training windows.
- **No fitting after freeze.** `stdp_fit` refuses to run in eval mode, and `freeze()` sets eval
  mode, so "fit, then freeze" is the only possible order.
- **Read-only extraction.** `extract()` has no learning path. It is deterministic and never changes
  a weight or threshold. Fitting and extraction share one simulation loop, so the adapter sees
  exactly the dynamics that were learned.

## 3.6 Parameters (configs/c3_adapter.yaml → fallback_backbone)

| **Key**                         | **Value** | **Meaning**                                                         |
|---------------------------------|-----------|---------------------------------------------------------------------|
| out_features                    | 256       | Fixed by the interface contract                                     |
| stdp.tau_pre_ms / tau_post_ms   | 20 / 20   | Trace time constants (unchanged from the original config)           |
| stdp.a_plus / a_minus           | 0.01 / 0.012 | LTP / LTD step sizes (unchanged)                                 |
| stdp.w_max                      | 1.0       | Hard upper bound (lower bound 0)                                    |
| stdp.weight_mean                | 0.2       | Each neuron's weights sum to 0.2 × C_spk                            |
| neuron.dt_ms                    | 4.0       | One step = one EEG sample at 250 Hz (same as C2)                    |
| neuron.tau_mem_ms               | 40.0      | β = 0.905, close to ToyBackbone's 0.9                               |
| neuron.threshold_init / threshold_min | 1.0 / 0.1 | Initial V_th and its floor                                    |
| inhibition.k_winners            | 16        | At most 16 of 256 neurons spike per step                            |
| homeostasis.target_rate / ip_rate | 0.0625 / 1.0 | Intrinsic plasticity target and step                           |
| fit.epochs / batch_size         | 3 / 32    | Unsupervised passes over the training windows                       |
| seed                            | 0         | Default; the scripts pass the data seed, as for ToyBackbone         |

No value was tuned on test results. The design was agreed before any code ran. `ip_rate` was the
only free value: it was set to 1.0 before the first run and kept, because the first run's training
windows were already healthy.

# 4. Feature health and probes

Milestone 2 showed that the adapter cannot learn from flat features. Its first toy backbone produced
values near 0.5 whose window-to-window variation was about 10× smaller than the fixed offsets
between neurons. Milestone 3 therefore measures every backbone's features before the adapter is
trained, with the same code for the raw input, ToyBackbone and the fallback.

| **Measure**                       | **Definition**                                                                                 | **Uses labels?** |
|-----------------------------------|------------------------------------------------------------------------------------------------|------------------|
| Silent neurons                    | Neurons with rate 0 on the given windows                                                       | No               |
| Firing rate mean / min / max      | Spikes per step per neuron, averaged over windows                                              | No               |
| Active features per step          | Mean number of spikes per step across the 256 neurons                                          | No               |
| Neurons that vary between windows | Neurons whose per-window rate is not the same in every window                                  | No               |
| Window variation / neuron offset  | Mean between-window std of the rate / std of the neurons' mean rates (the M2 diagnosis)        | No               |
| Near-duplicate neurons            | Neurons whose per-window rates correlate > 0.95 with another neuron; also the highest correlation | No            |
| Linear probe                      | Logistic regression on per-window spike counts; fitted on training windows, scored on held-out subjects | Only to evaluate |
| Subject-identity probe            | Same model predicting the training subject; each subject's first half of windows to fit, second half to score | Subject IDs only |

The probes are yardsticks, not models. They show whether a weak adapter result is the backbone's
fault (no information in the features) or the adapter's (it cannot use the information). Labels
are never passed to `stdp_fit`.

# 5. Design decisions

All five were proposed with options before any code was written, and chosen by the component
owner. Each is recorded in docs/decision_log.md with its evidence.

| | **Choice** | **Rejected alternatives** | **Reason / evidence** |
|---|---|---|---|
| (a) Inhibition | Hard k-WTA, k = 16, same rule in fit and extract | 1-WTA (≤ 100 spikes per window: too sparse); soft lateral inhibition (strength hard to tune and to defend) | Only winners learn, so neurons specialise. Ablation: highest neuron-to-neuron correlation 0.775 with vs 0.904 without; adapter fell below 0.40 on the short test fit without it |
| (b) STDP rule | Additive pair STDP, hard bounds [0, 1], L1 normalisation per neuron | Multiplicative (neurons become graded copies of the mean input → more alike); Diehl & Cook post-only rule (not pair STDP) | Textbook rule from the proposal; config values used directly; selective weights vary strongly between windows. 0 near-duplicates |
| (c) Homeostasis | Intrinsic plasticity to 16/256, floor 0.1, frozen after fit | Adaptive θ (no explicit target); both (more knobs) | Directly enforces "no silent, no dominating" and mirrors M4 calibration. Rates 0.056–0.071 vs 0.036–0.119 without |
| (d) Output | Binary spikes [B, T, 256], T' = T | Filtered traces; time-binned counts | Event-driven, like-for-like with ToyBackbone, so the comparison changes only the backbone |
| (e) Time | dt 4 ms, traces 20 ms, membrane 40 ms; 3 fit epochs (1 in tests) | dt 1 ms; unitless steps | Same units as real 250 Hz EEG and C2; fit takes 1.3 s. Not fully settled after 3 epochs (Section 9.4) |

# 6. Command-line scripts

    python scripts/c3_toy_train.py                       # toy backbone: the Milestone 2 run, unchanged
    python scripts/c3_toy_train.py --backbone fallback   # fallback backbone
    python scripts/c3_toy_train.py --backbone fallback --data-seed 1 --seed 42
    python scripts/c3_compare_backbones.py               # 5 seed pairs × 2 backbones (≈ 3–4 min)

Both scripts call `run_toy_experiment`, so a comparison really changes only the backbone. The
training script prints, in order:

- the STDP fit summary (fit time; weight change, silent neurons, highest rate and V_th range per
  epoch);
- the feature-health table for training and test windows;
- the linear probe on the raw input and on the features, and the subject-identity probe;
- the Milestone 2 training table and final results;
- an honest note on the trainable ratio.

Excerpt from the fallback run (default seeds):

    Backbone: STDPFallbackBackbone (unsupervised STDP, no labels), fitted on the 360 TRAINING windows only
      STDP fit: 3 epochs in 1.3 s
      epoch  weight change  silent  max rate   V_th range
          1          0.263    0.0%     0.082   0.87–1.24
          2          0.200    0.0%     0.072   0.80–1.37
          3          0.165    0.0%     0.071   0.77–1.44

# 7. Development record

| **Step** | **Observation** | **Change** |
|---|---|---|
| 1\. First run with the agreed design (no tuning) | Fit 1.3 s; 0 silent neurons; rates 0.056–0.071 on training windows; ≈ 16 spikes per step; 0 near-duplicates; probe 0.758 (toy 0.767, raw input 0.800) | Kept: no value tuned |
| 2\. Convergence check (10 epochs, observation only) | Weight change per epoch falls steadily (0.263 → 0.165 at epoch 3 → 0.064 at epoch 10): STDP is still slowly reorganising after 3 epochs | Kept the agreed 3 epochs; reported as a limitation |
| 3\. "Features describe the subject" risk | Added a subject-identity probe to measure it instead of only naming it (Section 9.7) | New `subject_probe` |
| 4\. First test run | 1 failure, in the test, not the code: planted subject-specific features of the test subjects never fired in training, and standardising their rare noise swamped the class signal | Split into two clean planted-signal tests (class probe, subject probe) |
| 5\. Deliberate-bug checks | All 5 planted bugs caught (Section 8.3). Removing intrinsic plasticity is caught only by the threshold test: 1 fit epoch is too short for neurons to die without it | Measured IP's effect on the full 3-epoch run instead (Section 9.5) |
| 6\. Code style | 34 lines over the project's 100-character limit | Wrapped; formatting only |

# 8. Testing and verification

## 8.1 Strategy

- **Synthetic data only**, from the same generator as the scripts, with the small `toy_config`
  (T = 60, 10 windows per subject) and 1 STDP fit epoch, so the whole C3 suite stays fast.
- **Fit once per module.** A module-scoped fixture fits the backbone once (≈ 0.2 s). Tests that
  freeze it work on a deep copy.
- **Exact checks.** Determinism, freezing and the Milestone 2 equivalence are checked with exact
  equality, not tolerances.
- **The rule, not only the outcome.** The no-labels rule is checked on the method signature, and
  the training-subjects-only rule with a spy on `stdp_fit` inside the real pipeline.
- **Agreed health limits:**
  - silent neurons ≤ 5%;
  - no neuron firing on more than 50% of steps;
  - near-duplicates ≤ 10%;
  - at least 90% of neurons varying between windows;
  - adapter test accuracy ≥ 0.40 (chance 0.333).

## 8.2 New test cases (tests/c3/test_fallback_backbone.py)

| **Test** | **What it verifies** | **Result** |
|---|---|---|
| test_output_shape_dtype_and_binary_for_any_batch_and_length \[3 cases\] | \[B, T, 256\], float32, binary, contract-valid for (1,1), (3,17), (4,60) | PASSED |
| test_at_most_k_neurons_spike_per_step | ≤ 16 spikes per step; the cap is binding, not an empty layer | PASSED |
| test_bad_input_raises_contract_error \[3 cases\] | Wrong channel count, non-binary input, T = 0 → ContractError | PASSED |
| test_constructor_rejects_invalid_settings \[4 cases\] | out_features ≠ 256, k = 0, V_th floor 0, weight_mean > w_max → ValueError | PASSED |
| test_stdp_fit_has_no_labels_argument | Signature is exactly (self, spikes, epochs, batch_size) | PASSED |
| test_stdp_fit_changes_weights_and_keeps_them_bounded_and_normalised | Weights changed; all in [0, w_max]; unsaturated rows sum exactly to 0.2 × C_spk | PASSED |
| test_thresholds_adapt_and_stay_above_the_floor | Intrinsic plasticity changed V_th; all ≥ 0.1 | PASSED |
| test_fit_history_has_one_entry_per_epoch | One summary per fit epoch | PASSED |
| test_same_seed_gives_identical_weights_and_features_different_seed_does_not | Exact reproducibility; seed dependence | PASSED |
| test_after_fit_and_freeze_nothing_trains_and_extract_changes_nothing | 0 trainable parameters; extract deterministic; every tensor bit-identical | PASSED |
| test_stdp_fit_refuses_to_run_after_freeze | RuntimeError after freeze() | PASSED |
| test_learned_values_count_as_backbone_parameters | 24 × 256 + 256 = 6,400 counted | PASSED |
| test_firing_is_healthy_on_the_fit_data | Silent ≤ 5%, max rate ≤ 0.5 | PASSED |
| test_features_differ_between_windows_and_between_neurons | ≥ 90% varying, ≤ 10% near-duplicates | PASSED |
| test_feature_health_detects_silent_saturated_constant_and_duplicate_neurons | The health measures are right on a hand-built case | PASSED |
| test_linear_probe_reads_a_planted_class_signal_across_subjects | Probe finds a planted class signal on unseen subjects | PASSED |
| test_subject_probe_reads_a_planted_subject_signal_and_reports_chance | Subject probe finds a planted subject signal; chance reported | PASSED |
| test_pipeline_fits_the_backbone_only_on_training_subjects | Spy: `stdp_fit` saw exactly the training windows, once | PASSED |
| test_build_backbone_returns_a_frozen_backbone \[toy, fallback\] | Both kinds frozen, eval mode, fit info returned | PASSED |
| test_build_backbone_rejects_unknown_kind | Unknown backbone name → ValueError | PASSED |
| test_run_toy_experiment_reproduces_the_milestone_2_steps | The shared pipeline gives exactly the Milestone 2 history | PASSED |
| test_same_adapter_class_runs_unchanged_on_both_backbones | Same PersonalSNNAdapter, contract-valid output, predict() works on both | PASSED |
| test_adapter_trained_on_fallback_features_beats_chance | Held-out-subject accuracy ≥ 0.40 on toy_config | PASSED |

## 8.3 Deliberate-bug checks

Each bug was planted in memory (no file changed), and the 31 new tests were run against it:

| **Planted bug** | **Failing tests** |
|---|---|
| `extract()` learns (STDP on during extraction) | test_after_fit_and_freeze_nothing_trains_and_extract_changes_nothing |
| No k-WTA (every neuron above threshold spikes) | test_at_most_k_neurons_spike_per_step, test_adapter_trained_on_fallback_features_beats_chance |
| No L1 normalisation, loose upper bound | test_stdp_fit_changes_weights_and_keeps_them_bounded_and_normalised |
| No intrinsic plasticity | test_thresholds_adapt_and_stay_above_the_floor |
| Pipeline fits on training + test spikes | test_pipeline_fits_the_backbone_only_on_training_subjects |

## 8.4 Results

- **Component 3:** 85 of 85 pass (54 from Milestones 1–2, unchanged, plus 31 new) in 9.3–10.2 s
  on CPU, within the ~15 s budget. The slowest new test (adapter end to end on the fallback) takes
  about 2.7 s.

- **Whole project:** `pytest` is still interrupted by two collection errors in other components'
  test files. Both were already present before this milestone, and neither file was touched:
  - `tests/c2/test_trainer.py` imports `snn_depression.c2_global_snn.trainer`, which is not in the
    repository;
  - `tests/c4/test_baseline.py` needs `shap`, which is not installed and not in `requirements.txt`.

  With `pytest --continue-on-collection-errors`: 236 passed, 2 errors (205 before this milestone
  plus the 31 new tests).

- **Code style:** all new and changed lines are within the project's 100-character limit (checked by
  character count).

# 9. Results

## 9.1 Script run (default configuration: data seed 0, training seed 42)

| **Measure** | **ToyBackbone (Milestone 2)** | **STDPFallbackBackbone** |
|---|---|---|
| Backbone fit | none (fixed random weights) | 3 STDP epochs on 360 training windows, 1.3 s |
| Training loss | 24.000 → 0.897 | 24.000 → 1.326 |
| Training accuracy (epoch 25) | 0.986 | 0.975 |
| Test accuracy | **0.792** | **0.783** |
| Test macro-F1 | **0.787** | **0.779** |
| Confusion matrix (rows true: non_depressed, moderate, severe) | 38/2/0 · 5/26/9 · 3/6/31 | 38/2/0 · 2/31/7 · 4/11/25 |
| Silent test windows | 0 of 120 | 0 of 120 |
| Lowest adapter V_th | 0.100 (at the floor) | 0.404 (never reached the floor) |
| Adapter training time | 17.0 s | 17.3 s |

Both backbones give almost the same result on this split. The fallback recognises moderate better
(31 vs 26 of 40) and severe worse (25 vs 31 of 40).

The adapter's thresholds stay higher on the fallback (lowest 0.404 instead of the 0.1 floor). The
fallback always delivers about 16 input spikes per step, so the adapter has no need to lower V_th
to make its neurons fire.

## 9.2 Feature health (default data)

| **Measure** | **Toy, train** | **Toy, test** | **Fallback, train** | **Fallback, test** |
|---|---|---|---|---|
| Silent neurons | 0.4% | 4.3% | 0.0% | 0.0% |
| Firing rate mean (min – max) | 0.072 (0.000 – 0.494) | 0.073 (0.000 – 0.513) | 0.062 (0.056 – 0.071) | 0.062 (0.037 – 0.100) |
| Active features per step | 18.4 | 18.6 | 16.0 | 16.0 |
| Neurons varying between windows | 99.6% | 95.7% | 100% | 100% |
| Window variation / neuron offset | 0.038 / 0.098 | 0.037 / 0.100 | 0.037 / 0.002 | 0.036 / 0.012 |
| Near-duplicates (r > 0.95) / highest r | 0% / 0.856 | 0% / 0.842 | 0% / 0.775 | 0% / 0.874 |
| Linear probe, test accuracy (macro-F1) | 0.767 (0.763) | | 0.758 (0.756) | |
| Linear probe on raw input spikes | 0.800 (0.798) | | 0.800 (0.798) | |

The fallback's features are "healthy" by every agreed measure:

- No neuron is silent.
- Rates are tightly equalised by intrinsic plasticity.
- Window-to-window variation is the same size as the toy backbone's (0.037).
- Neurons are less alike than in the random reservoir (highest correlation 0.775 vs 0.856).

The fixed offsets between neurons are almost removed (0.002), which is the opposite of the M2
failure.

On test windows the spread of rates widens (0.037–0.100). The thresholds were equalised on the
training subjects, and the unseen subjects activate the neurons differently. This is the same
seen/unseen gap that Milestone 4 calibration targets.

Neither backbone adds class information that is not in the raw input: the probe on raw spike counts
(0.800) is the highest. A one-layer backbone can only re-express its input. Its purpose here is
independence from C2, not better accuracy.

## 9.3 Cross-backbone comparison (5 Milestone 2 seed pairs)

Same synthetic data, subject-wise split, adapter and training config. Only the backbone changes,
and the fallback is re-fitted on each data seed's training subjects. The probe columns depend only
on the data seed, so the first two pairs share them.

| **Training seed** | **Data seed** | **Backbone** | **Train acc** | **Test acc** | **Test macro-F1** | **Silent test windows** | **Linear probe** |
|---|---|---|---|---|---|---|---|
| 42 | 0 | toy | 0.986 | 0.792 | 0.787 | 0 / 120 | 0.767 |
| 42 | 0 | fallback | 0.975 | 0.783 | 0.779 | 0 / 120 | 0.758 |
| 1 | 0 | toy | 0.992 | 0.725 | 0.715 | 0 / 120 | 0.767 |
| 1 | 0 | fallback | 0.967 | 0.717 | 0.701 | 0 / 120 | 0.758 |
| 42 | 1 | toy | 0.961 | 0.542 | 0.505 | 0 / 120 | 0.525 |
| 42 | 1 | fallback | 0.958 | 0.650 | 0.629 | 0 / 120 | 0.550 |
| 7 | 2 | toy | 0.997 | 0.750 | 0.742 | 0 / 120 | 0.808 |
| 7 | 2 | fallback | 0.967 | 0.767 | 0.767 | 0 / 120 | 0.758 |
| 3 | 3 | toy | 0.958 | 0.650 | 0.653 | 0 / 120 | 0.683 |
| 3 | 3 | fallback | 0.947 | 0.608 | 0.615 | 0 / 120 | 0.683 |

| **Backbone** | **Test accuracy (mean ± sd)** | **Test macro-F1** | **Silent test windows (total)** | **Linear probe** | **Subject probe** |
|---|---|---|---|---|---|
| ToyBackbone | 0.692 ± 0.098 | 0.680 ± 0.109 | 0 of 600 | 0.710 ± 0.113 | 0.882 ± 0.011 |
| STDPFallbackBackbone | **0.705 ± 0.075** | **0.698 ± 0.076** | 0 of 600 | 0.702 ± 0.091 | 0.876 ± 0.039 |

The toy rows reproduce the Milestone 2 robustness table exactly.

**Paired difference** in test accuracy (fallback − toy) per seed pair: −0.008, −0.008, +0.108,
+0.017, −0.042. The mean is +0.013, and the fallback is better in 2 of the 5 pairs.

**Honest reading:**
- The two backbones perform about the same. The small mean advantage and the smaller spread of the
  fallback are not evidence that it is better: five pairs with six test subjects each are far too
  few for a significance claim.
- The training-vs-test gap is the same for both (train 0.95–1.00, test 0.54–0.79). It comes from
  the subjects, not from the backbone.
- What Milestone 3 does show is narrower. A backbone that C3 owns, learns without labels and fits
  in about 1.3 s supports the adapter as well as a reservoir of the same size. So the adapter no
  longer depends on C2.

## 9.4 STDP convergence

| **Fit epoch** | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Relative weight change | 0.263 | 0.200 | 0.165 | 0.144 | 0.124 | 0.108 | 0.097 | 0.085 | 0.074 | 0.064 |

The weight change falls steadily but is still 6% per epoch at epoch 10, so STDP has **not fully
settled** after the agreed 3 epochs. The features are already healthy after 1–3 epochs.

More epochs might help or hurt; that is an open question. It must be decided on training data only
(for example a subject-grouped probe within the training subjects), never on the test subjects. The
10-epoch run above was only observed, not used to choose anything.

## 9.5 Ablations: what k-WTA and intrinsic plasticity contribute

Default data, 3 fit epochs, measured on the training windows (probe on held-out subjects):

| **Variant** | **Silent** | **Rate min – max** | **Spikes per step** | **Highest r** | **Linear probe** |
|---|---|---|---|---|---|
| Agreed design | 0% | 0.056 – 0.071 | 16.0 | 0.775 | 0.758 |
| No intrinsic plasticity (ip_rate 0) | 0% | 0.036 – 0.119 | 15.9 | 0.784 | 0.742 |
| No k-WTA (k = 256) | 0% | 0.083 – 0.089 | 21.7 | 0.904 | 0.742 |

What each component does:

- **Intrinsic plasticity** keeps the rates within a narrow band. Without it the band is 3× wider.
- **k-WTA** keeps the neurons different. Without it the highest correlation rises to 0.904, close
  to the 0.95 duplicate limit.

On this easy synthetic data, neither changes the class probe by more than 0.016, which is within
seed noise. The evidence for the two choices is therefore about feature health, not accuracy.

The deliberate-bug check (Section 8.3) adds one more point. With a short fit, features without
k-WTA were not learnable by the adapter (below 0.40).

## 9.6 Trainable ratio (honest report)

| **Backbone** | **Learned values** | **Trainable ratio (adapter 16,777)** |
|---|---|---|
| Fallback, 24 synthetic channels | 24 × 256 + 256 = 6,400 | 0.724 |
| Fallback, real MODMA (128 channels × 2 polarities = 256 inputs) | 65,792 | ≈ 0.20 |
| Fallback, 3-channel wearable (6 inputs) | 1,792 | ≈ 0.90 |
| C2 GlobalSNNBackbone as configured (reservoir 128), 6–256 inputs | 67,590 – 99,590 | 0.14 – 0.20 |

The < 5% target needs a backbone of more than 16,777 × 19 = 318,763 parameters. For this one-layer
design that means at least 1,245 input channels.

The target is **not met**, and the backbone was **not inflated** to meet it. A bigger backbone
would add parameters without adding information, and it would cost memory and energy on a
wearable.

The same problem exists for C2's backbone. The target, or how it is defined (for example
adapter / backbone instead of adapter / total, or a smaller adapter hidden layer), needs to be
discussed with the supervisor and the team.

## 9.7 Do the features describe the subject or the class?

The subject-identity probe asks which of the 18 training subjects a window comes from (chance
0.056):

| **Representation** | **Subject probe** | **Class probe (held-out subjects)** |
|---|---|---|
| Raw input spikes | 0.894 | 0.800 |
| ToyBackbone features | 0.878 | 0.767 |
| STDPFallbackBackbone features | 0.872 | 0.758 |

All three carry a lot of subject identity, because every synthetic subject has its own channel
gains. The STDP backbone does **not** add subject information beyond what is already in the input
(0.872 vs 0.894). Within this synthetic setting, the risk that "unsupervised STDP learns the
subject instead of the class" did not occur.

It remains the main risk on real EEG, where between-subject differences are larger than the
severity signal. It is also one more reason for the per-patient calibration of Milestone 4.

# 10. Acceptance criteria and evidence

| **Criterion** | **Evidence** | **Result** |
|---|---|---|
| \[B, T, 256\] float32 binary features for any B, T; contract checks pass | test_output_shape_dtype_and_binary_for_any_batch_and_length, test_bad_input_raises_contract_error | Met |
| stdp_fit changes the weights, has no labels argument, keeps weights bounded and normalised | test_stdp_fit_has_no_labels_argument, test_stdp_fit_changes_weights_and_keeps_them_bounded_and_normalised | Met |
| Same seed → identical weights and features; different seed → different | test_same_seed_gives_identical_weights_and_features_different_seed_does_not | Met |
| After fit + freeze: nothing trainable; extract changes nothing | test_after_fit_and_freeze_nothing_trains_and_extract_changes_nothing, test_stdp_fit_refuses_to_run_after_freeze | Met |
| Healthy firing; features vary between windows and neurons | test_firing_is_healthy_on_the_fit_data, test_features_differ_between_windows_and_between_neurons; Section 9.2 | Met |
| Fitted on training subjects only | test_pipeline_fits_the_backbone_only_on_training_subjects (spy) | Met |
| Adapter on the fallback beats chance | test_adapter_trained_on_fallback_features_beats_chance; script 0.783; Section 9.3 | Met |
| Same adapter class on both backbones, unchanged | test_same_adapter_class_runs_unchanged_on_both_backbones; adapter.py not modified | Met |
| Milestone 2 result unchanged | test_run_toy_experiment_reproduces_the_milestone_2_steps; default script run identical epoch by epoch (0.792 / 0.787) | Met |
| All 54 earlier tests pass | 54 of 54, unchanged | Met |
| C3 suite fast (≈ 15 s or less) | Section 8.4 | Met |
| Trainable ratio < 5% | Section 9.6 | **Not met** (explained, not inflated) |

# 11. Limitations

| **Limitation** | **Why it matters** | **Planned handling** |
|---|---|---|
| Synthetic data only | Shows the machinery works, not how well STDP features describe real EEG | Milestone 7 on MODMA (shared 5-fold subject-wise folds) |
| STDP not fully settled after 3 epochs | Features may still change with more fitting (Section 9.4) | Choose the number of epochs on training subjects only (grouped probe), never on test subjects |
| One layer can only re-express the input | The fallback adds no class information beyond the raw spikes (probe 0.758 vs 0.800) | Accept for the fallback's purpose (independence from C2); a second layer or pooling only if real data needs it |
| Trainable ratio target not met (0.72 here, ≈ 0.20 on MODMA) | The < 5% requirement cannot be met by a one-layer backbone without inflating it | Discuss the target and its definition with the supervisor and the team; same issue for C2 |
| Subject identity is strong in the features | On real EEG the features may follow the person more than the severity | Milestone 4 label-free calibration; report per-subject results |
| Threshold equalisation is done on training subjects | Unseen subjects spread wider (test rates 0.037–0.100) | The same rate-matching idea at patient level is Milestone 4 |
| k-WTA fixes the number of spikes per step | Overall input intensity is not encoded, only which neurons win | Acceptable for rate patterns; revisit if real data needs intensity (e.g. soft inhibition) |
| Sequential time loop in Python | Fit ≈ 0.4 s per epoch here; MODMA (256 inputs, 500-step windows, many windows) will be slower | Measure in Milestone 6; vectorise or fit on Colab if needed |
| Not compared with C2 on real features | The comparison here is fallback vs ToyBackbone | Compare with C2's GlobalSNNBackbone once both run on the shared MODMA folds |

# 12. Next steps

1. Record the supervisor's PP1 comments and confirm the label-free calibration protocol.
2. Raise the trainable-ratio issue (Section 9.6) with the supervisor and the team.
3. Milestone 4:
   - population training on a frozen backbone (toy, fallback or C2);
   - then label-free patient calibration that moves the adapter's V_th and β towards the
     population firing-rate targets, reusing `constrain_parameters()`;
   - evaluate on each patient's last 80%.
4. Decide the number of STDP fit epochs with a training-subjects-only criterion.
5. When MODMA is available locally (`SNN_DATA_ROOT`), run the fallback on real C1 spikes. The config
   already uses real units (dt = 4 ms).

# 13. How to reproduce

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt && pip install -e .
    pytest tests/c3                                       # 85 passed
    python scripts/c3_toy_train.py                        # toy: test accuracy 0.792, macro-F1 0.787
    python scripts/c3_toy_train.py --backbone fallback    # fallback: 0.783, macro-F1 0.779
    python scripts/c3_compare_backbones.py                # Section 9.3

Versions: Python 3.10.11, PyTorch 2.14.1, snnTorch 1.0.0, NumPy 2.2.6, scikit-learn 1.7.2, Apple
M1 CPU.

Suggested commit message:

    c3: STDP fallback backbone (k-WTA, pair STDP, intrinsic plasticity) + feature health, backbone comparison, tests
