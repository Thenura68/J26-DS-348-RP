J26-DS-348 · SLIIT IT4010 Research Project

**Personalized SNN Adapter Layer**

Milestone 2 Report

*Toy end-to-end training on synthetic data*

Component 3 — Patient-Adaptive Classification for Depression Severity Staging

| **Item**         | **Details**                                                                                    |
|------------------|------------------------------------------------------------------------------------------------|
| Author           | Jayarathna P.D.T.M (IT23241596)                                                                |
| Supervisor       | Dr. Mahima Weerasinghe                                                                         |
| Co-supervisor    | Ms. Adya Dissanayake                                                                           |
| Branch           | Personalized-Adaptive-Layer                                                                    |
| Repository       | https://github.com/Thenura68/J26-DS-348-RP                                                     |
| Milestone status | Complete — 54 of 54 Component 3 tests pass (27 new); 69 of 69 project tests pass               |
| Headline result  | Synthetic data only: test accuracy 0.792, macro-F1 0.787 on 6 held-out subjects (chance 0.333) |
| Report date      | 9 October 2026                                                                                 |

**Contents**

[1. Introduction](#introduction)

> [1.1 Purpose of this report](#purpose-of-this-report)
>
> [1.2 Scope](#scope)
>
> [1.3 Acceptance criteria](#acceptance-criteria)

[2. What was built](#what-was-built)

> [2.1 The toy pipeline](#the-toy-pipeline)
>
> [2.2 Files changed](#files-changed)

[3. Synthetic dataset](#synthetic-dataset)

> [3.1 Design goals](#design-goals)
>
> [3.2 How the class signal is built](#how-the-class-signal-is-built)
>
> [3.3 Sources of overlap](#sources-of-overlap)
>
> [3.4 Parameters](#parameters)
>
> [3.5 Subject-wise split](#subject-wise-split)
>
> [3.6 Toy backbone](#toy-backbone)

[4. Training loop](#training-loop)

> [4.1 Training configuration](#training-configuration)

[5. Design decisions](#design-decisions)

> [5.1 Decision (a): loss function](#decision-a-loss-function)
>
> [5.2 Decision (b): keeping V_th positive](#decision-b-keeping-v_th-positive)
>
> [5.3 Decision (c): silent output](#decision-c-silent-output)

[6. Command-line script](#command-line-script)

[7. Development and tuning record](#development-and-tuning-record)

[8. Testing and verification](#testing-and-verification)

> [8.1 Strategy](#strategy)
>
> [8.2 New test cases](#new-test-cases)
>
> [8.3 Results](#results)

[9. Results](#results-1)

> [9.1 Script run (default configuration)](#script-run-default-configuration)
>
> [9.2 Robustness across seeds](#robustness-across-seeds)

[10. Acceptance criteria and evidence](#acceptance-criteria-and-evidence)

[11. Limitations](#limitations)

[12. Next steps](#next-steps)

[13. How to reproduce](#how-to-reproduce)

[Appendix A. Source code: synthetic data and toy backbone](#appendix-a.-source-code-synthetic-data-and-toy-backbone)

[Appendix B. Source code: training loop](#appendix-b.-source-code-training-loop)

[Appendix C. Source code: adapter (with Milestone 2 additions)](#appendix-c.-source-code-adapter-with-milestone-2-additions)

[Appendix D. Source code: command-line script](#appendix-d.-source-code-command-line-script)

[Appendix E. Configuration](#appendix-e.-configuration)

[Appendix F. Tests: synthetic data](#appendix-f.-tests-synthetic-data)

[Appendix G. Tests: silent-output rule](#appendix-g.-tests-silent-output-rule)

[Appendix H. Tests: training loop](#appendix-h.-tests-training-loop)

[Appendix I. Test fixtures](#appendix-i.-test-fixtures)

*If the contents list is empty, right-click it in Word and choose Update Field.*

# 1. Introduction

## 1.1 Purpose of this report

This report documents Milestone 2 of Component 3 (C3). Milestone 1 built PersonalSNNAdapter but never trained it. Milestone 2 shows that the adapter can **learn** when it is mounted on a frozen backbone, using a complete toy pipeline: synthetic spike trains → frozen toy backbone → adapter → training loop → shared metrics.

It also resolves the three issues carried forward from Milestone 1: the choice of training loss, keeping the threshold V_th positive, and what to predict when the output layer is silent. The report records what was built, the decisions and their evidence, the tests, the results, and the limitations. It is written for the supervisors and the project team, and as viva preparation.

**All data in this milestone is synthetic.** The results show that the training machinery works. They say nothing about classification accuracy on real EEG.

## 1.2 Scope

### In scope

- A reusable synthetic 3-class dataset with one label per subject and a subject-wise train/test split (synthetic.py).

- A frozen toy backbone standing in for C2 or the fallback backbone (ToyBackbone).

- A training loop that trains only the adapter and evaluates with the shared metrics (training.py).

- Three design decisions: loss function, V_th positivity, silent-output rule (Section 5).

- A command-line script (scripts/c3_toy_train.py) and tests (tests/c3/).

- Decision-log rows, including the label-free calibration plan for Milestone 4.

### Out of scope

- Real EEG data (MODMA), the fallback STDP backbone (Milestone 3), patient calibration (Milestone 4), profile export (Milestone 5) and latency profiling (Milestone 6).

- Changes to shared code. common/, data/, evaluation/, configs/common.yaml and docs/interface_contract.md were not modified.

## 1.3 Acceptance criteria

Milestone 2 is complete when tests show that: the synthetic data has the right shapes, balanced classes and no subject in both train and test; the loss falls clearly during training; test accuracy is clearly above chance; the backbone is bit-identical after training and stays in evaluation mode; the optimiser holds only adapter parameters; V_th stays positive throughout training; the silent-output rule is deterministic and behaves as chosen; the same seed reproduces the same result; and all 27 Milestone 1 tests still pass. Section 10 maps each criterion to its tests.

# 2. What was built

## 2.1 The toy pipeline

| **Stage**                                            | **Code**                       | **Output shape (script run)**                                |
|------------------------------------------------------|--------------------------------|--------------------------------------------------------------|
| 1\. Synthetic spike trains, one label per subject    | make_synthetic_dataset         | spikes \[480, 100, 24\], labels \[480\], subject_ids \[480\] |
| 2\. Subject-wise split (6 of 24 subjects held out)   | subject_train_test_split       | 360 train / 120 test windows                                 |
| 3\. Frozen toy backbone (fixed random LIF reservoir) | ToyBackbone                    | features \[B, 100, 256\] (spikes)                            |
| 4\. Trainable adapter                                | PersonalSNNAdapter             | spike_counts \[B, 3\], spike_record \[B, 100, 3\]            |
| 5\. Training loop: loss, optimiser, V_th clamp       | train_adapter                  | history: loss and metrics per epoch                          |
| 6\. Decision rule and shared metrics                 | decide, classification_metrics | accuracy, macro-F1, confusion matrix, silent count           |

## 2.2 Files changed

Eleven files changed, all inside Component 3's area plus the project decision log.

| **File**                                      | **Status** | **Contents**                                                                                                     |
|-----------------------------------------------|------------|------------------------------------------------------------------------------------------------------------------|
| src/snn_depression/c3_adapter/synthetic.py    | New        | SyntheticDataset, make_synthetic_dataset, subject_train_test_split, ToyBackbone                                  |
| src/snn_depression/c3_adapter/training.py     | New        | make_loss, build_optimizer, check_optimizer_excludes, compute_features, evaluate, train_adapter                  |
| src/snn_depression/c3_adapter/adapter.py      | Modified   | decide(), constrain_parameters(), predict(), shared \_simulate() loop, threshold_min; forward() return unchanged |
| src/snn_depression/c3_adapter/\_\_init\_\_.py | Modified   | Exports the new functions and classes                                                                            |
| configs/c3_adapter.yaml                       | Modified   | adapter.threshold_min; new training, synthetic and toy_backbone sections                                         |
| scripts/c3_toy_train.py                       | New        | Command-line toy run                                                                                             |
| tests/c3/conftest.py                          | Modified   | New toy_config fixture (small, fast configuration)                                                               |
| tests/c3/test_synthetic.py                    | New        | 8 tests: dataset, split, toy backbone                                                                            |
| tests/c3/test_decision.py                     | New        | 8 tests: silent-output rule                                                                                      |
| tests/c3/test_training.py                     | New        | 11 tests: training loop                                                                                          |
| docs/decision_log.md                          | Modified   | 4 rows: calibration plan + decisions (a), (b), (c)                                                               |

Milestone 1 was committed on its own first (commit bddd684), so the Milestone 2 changes can be reviewed separately.

# 3. Synthetic dataset

## 3.1 Design goals

The dataset imitates MODMA in the ways that matter for evaluation, so the training and evaluation code built now will carry over to real data:

- **One label per subject.** Every window of a subject has the same severity label, as with one PHQ-9 score per MODMA subject.

- **Many windows per subject, in recording order.** This keeps the data ready for the chronological 20% / 80% calibration split in Milestone 4.

- **Subject-to-subject variability.** A model must generalise to people it has never seen.

- **Real but small class differences.** The task must be learnable, but not trivially separable.

## 3.2 How the class signal is built

The 24 spike channels are split into 3 groups of 8, and each window into 3 time segments (first, middle and last third). Class *k* fires faster in channel group *k* during time segment *k*. Mild raises group 0 early in the window, moderate raises group 1 in the middle, and severe raises group 2 at the end. Each class therefore has both a channel signature and a temporal one, which gives C4's temporal attribution something meaningful to find later.

For subject *s* with label *k*, the spike probability at time step *t* and channel *c* is:

> rate\[s, w, t, c\] = base_rate × gain\[s, c\] + effect × strength\[s\] × template_k\[t, c\] + noise\[s, w, c\]
>
> spike ~ Bernoulli( clip(rate, 0, 1) )

Here template_k\[t, c\] is 1 inside class *k*'s (segment, group) cell and 0 elsewhere, and *w* is the window index.

## 3.3 Sources of overlap

| **Source**                  | **Parameter**                     | **Effect**                                                                                                                                                                                                                       |
|-----------------------------|-----------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Per-subject channel gain    | subject_jitter = 0.3 (log-normal) | Each subject has a different baseline rate per channel. A subject with naturally high rates in group *j* can resemble class *j*. This inter-subject variability is exactly the problem the personal adapter is meant to address. |
| Per-subject signal strength | same log-normal spread            | Some subjects express their class weakly, others strongly.                                                                                                                                                                       |
| Per-window noise            | window_noise = 0.02               | Extra rate noise per channel, constant within a window.                                                                                                                                                                          |
| Bernoulli sampling          | —                                 | Spike counts are noisy even at a fixed rate.                                                                                                                                                                                     |

## 3.4 Parameters

| **Parameter (synthetic.)** | **Script value** | **Test value** | **Meaning**                                                     |
|----------------------------|------------------|----------------|-----------------------------------------------------------------|
| n_subjects_per_class       | 8                | 8              | Subjects per class (24 in total)                                |
| windows_per_subject        | 20               | 10             | Windows per subject                                             |
| test_subjects_per_class    | 2                | 2              | Subjects per class held out for testing                         |
| n_steps                    | 100              | 60             | Time steps T per window                                         |
| n_channels                 | 24               | 24             | Spike channels C_spk                                            |
| base_rate                  | 0.10             | 0.10           | Baseline spike probability per step                             |
| effect                     | 0.08             | 0.10           | Extra rate in the class's channel group and time segment        |
| subject_jitter             | 0.3              | 0.3            | Log-normal spread of per-subject gain and signal strength       |
| window_noise               | 0.02             | 0.02           | Per-window rate noise per channel                               |
| seed                       | 0                | 0              | Data seed (own random generator, independent of the global one) |

The test configuration is smaller so one training run takes about 2 seconds. Its windows are shorter (60 steps instead of 100) and so carry less evidence, so the effect is raised from 0.08 to 0.10 to stay learnable in 12 epochs (Section 7).

## 3.5 Subject-wise split

subject_train_test_split holds out test_subjects_per_class whole subjects per class. Splitting by window instead would put windows from the same person in both training and testing, so a model could recognise the **person** rather than the severity. The function raises an error if any subject has more than one label, and asserts that no subject lands in both sets. It returns sorted indices, so each subject's windows stay in chronological order. A similar helper could later move into the shared data/splits.py through a shared pull request; it was not changed here.

## 3.6 Toy backbone

ToyBackbone is a fixed random LIF reservoir. A random projection from 24 channels to 256 features drives 256 LIF neurons (β = 0.9, threshold 1.0, subtract reset), and their spikes are the features \[B, T, 256\]. It is spiking because both real backbones are: C2 is a LIF reservoir, and the fallback backbone is a layer of STDP-trained LIF neurons. It is never trained; the training loop freezes it exactly as it will freeze a real backbone. With the script data, none of the 256 feature neurons is silent; with the shorter test windows, 7 of 256 are. Section 7 explains why an earlier, non-spiking version was replaced.

# 4. Training loop

train_adapter(backbone, adapter, train_data, test_data, cfg, seed) trains the adapter with the backbone frozen and evaluates after every epoch:

1.  **Seed and freeze.** set_seed(seed), then backbone.freeze(), which sets requires_grad = False on every backbone parameter and puts the backbone in evaluation mode.

2.  **Optimiser over adapter parameters only.** build_optimizer creates Adam over adapter.parameters(), and check_optimizer_excludes raises if any backbone parameter is present.

3.  **Backbone features, computed once without gradients** (torch.no_grad()). The backbone is frozen and deterministic, so its features never change during training. Computing them once gives exactly the same result as re-running the backbone on every batch, without building any autograd graph.

4.  **For each batch:** adapter forward pass → loss on the time-first spike record \[T', B, 3\] (snnTorch's convention; the boundary itself stays batch-first) → backward → optimiser step → adapter.constrain_parameters().

5.  **After each epoch:** evaluate on the training and test windows with evaluate, which uses the shared classification_metrics and the adapter's decision rule, and also reports mean loss and the number of silent windows.

Shuffling uses its own seeded random generator, so the same seed gives the same batches. The function returns a history dictionary:

| **Key**       | **Length** | **Contents**                                                                         |
|---------------|------------|--------------------------------------------------------------------------------------|
| loss          | epochs + 1 | Index 0 = training loss before any update; then the mean training loss of each epoch |
| train, test   | epochs     | Metrics after each epoch: accuracy, macro-F1, confusion matrix, n, loss, n_silent    |
| min_threshold | epochs     | Smallest V_th seen after any update in that epoch                                    |
| n_silent_test | —          | Silent test windows after the last epoch                                             |
| seed, chance  | —          | Seed used; chance level 1/3                                                          |

## 4.1 Training configuration

| **Key (training.)**           | **Value**      | **Meaning**                                                                      |
|-------------------------------|----------------|----------------------------------------------------------------------------------|
| epochs                        | 25 (tests: 12) | Passes over the training windows                                                 |
| lr                            | 0.01           | Adam learning rate                                                               |
| batch_size                    | 32             | Windows per update (evaluation uses batches of 256)                              |
| seed                          | 42             | Training seed: batch order, and adapter initialisation when built after set_seed |
| loss                          | mse_count      | Decision (a)                                                                     |
| correct_rate / incorrect_rate | 0.8 / 0.2      | Target firing rates for the true class and for each other class                  |

# 5. Design decisions

Three decisions were presented with two or three options each, and chosen before any training code was written. Each is recorded in docs/decision_log.md.

## 5.1 Decision (a): loss function

| **Option**                                                          | **Pros**                                                                                                                                                                                                                                                                                                                 | **Cons**                                                                                                                                                                                                                                |
|---------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **snnTorch mse_count_loss (0.8 / 0.2) — chosen**                    | Targets are fractions of T′, so they mean the same for 2 s or 10 s windows. A non-zero incorrect rate keeps every output neuron mid-range: neither silent nor saturated, with fewer spikes than "fire as much as possible". The target rates double as the firing-rate targets for Milestone 4's label-free calibration. | Two rates to justify. The loss value grows with T′ (Adam's per-parameter scaling largely absorbs this). Does not optimise argmax directly.                                                                                              |
| Cross-entropy on spike counts (identical to snnTorch ce_count_loss) | Standard; directly targets the decision; no extra hyper-parameters.                                                                                                                                                                                                                                                      | Counts act as logits, so their scale grows with T′ and the softmax becomes over-confident on long windows. It pushes the correct neuron to saturate and the others to zero, which means more silent windows when the network is unsure. |
| snnTorch ce_rate_loss                                               | Independent of T′; rewards early, consistent firing.                                                                                                                                                                                                                                                                     | Per-step logits are only 0 or 1, so the softmax cannot exceed 0.58 and the loss never approaches 0, giving a weak learning signal. Slowest option.                                                                                      |

**Evidence:** with this loss the toy run reaches 0.792 test accuracy, and no test window was silent.

## 5.2 Decision (b): keeping V_th positive

| **Option**                                      | **Effect on the saved profile**                                                                                                       | **Effect on Milestone 4 calibration**                                                                                                                        |
|-------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Clamp after every update — chosen**           | Stores the real V_th and β, readable without conversion. No change to snnTorch Leaky, to state_dict keys, or to any Milestone 1 test. | Calibration can adjust V_th directly (for example, raise a threshold if a neuron fires too often) and then call the same constrain_parameters().             |
| Softplus reparameterisation, V_th = softplus(ρ) | Stores ρ, not V_th. Reading or editing a threshold needs the inverse softplus, which is imprecise near 0 in float16.                  | Calibration must work in ρ-space, converting every step. snnTorch's Leaky owns its threshold parameter, so this needs a subclass or a per-forward overwrite. |

constrain_parameters() clamps V_th to at least threshold_min (0.1, i.e. 10% of the initial 1.0) and clips β to \[0, 1\] on both LIF layers. The β clip matters too: snnTorch clips β only inside its forward pass, so a stored β of 1.3 would act as 1.0, receive no gradient, and never return. Clamping keeps the stored value equal to the value actually used.

**Evidence — the clamp was needed.** In the script run the lowest V_th reached the 0.1 floor from epoch 19. The same run repeated without the V_th clamp (β still clipped) gave:

| **Run**                 | **Lowest V_th during training** | **Final lowest hidden V_th** | **Hidden neurons with V_th ≤ 0 at the end** | **Test accuracy** |
|-------------------------|---------------------------------|------------------------------|---------------------------------------------|-------------------|
| With clamp (as shipped) | 0.100 (held at the floor)       | 0.142                        | 0                                           | 0.792             |
| Without V_th clamp      | −0.097                          | −0.030                       | 1                                           | 0.800             |

Without the clamp one hidden neuron ends with a negative threshold, so it fires on every step and carries no information. Accuracy is essentially the same, so the clamp's value is a valid, interpretable profile rather than accuracy.

## 5.3 Decision (c): silent output

| **Option**                                    | **Pros**                                                                                                                                               | **Cons**                                                                                                                                         |
|-----------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| **Membrane tie-break + silent flag — chosen** | forward() and the contract check are unchanged. The prediction is always a valid class 0–2, so metrics stay comparable. Silent windows remain visible. | The contract's wording ("argmax") should be updated through a shared pull request.                                                               |
| Membrane tie-break only                       | Simplest; always a class.                                                                                                                              | Hides a failure mode: a network that is often silent could still score well from sub-threshold membrane alone, and the UI and C4 could not tell. |
| Abstain (prediction = −1)                     | Most honest: never says "mild" without spike evidence.                                                                                                 | The shared metrics expect classes 0–2, so results would not be comparable; the contract, UI and C4 would all need an "uncertain" output.         |

### The rule, as implemented in decide()

- The class with the most output spikes wins.

- If several classes share the top count, including the silent case where all counts are 0, the class whose output membrane came closest to firing (the highest maximum over time) wins.

- Only top-count classes are compared on membrane, so the prediction equals argmax(spike_counts) whenever the maximum is unique. Plain argmax always returned index 0 ("mild") for silent windows, a systematic bias.

- Any remaining exact tie goes to the lowest index, so the rule is deterministic.

- silent is True when a window has no output spikes at all.

PersonalSNNAdapter.predict(features) returns (pred, silent). forward() still returns (spike_counts, spike_record), so check_adapter_output and all Milestone 1 tests are unaffected. The time loop now lives in a private \_simulate() that both methods call, so prediction and training always see identical dynamics.

### Effect on C4 and the interface contract

C4 receives spike_record exactly as before. For a silent window it is all zeros, so C4 should treat flagged windows as "no spike evidence" rather than attributing a decision to spikes that did not happen. Proposed wording for Boundary 4 of docs/interface_contract.md, to be submitted as a shared pull request and not edited here:

> \| Prediction \| argmax(spike_counts); ties (including all-zero counts) go to the class with the
>
> \| \| highest max-over-time output membrane. Implemented by PersonalSNNAdapter.predict(),
>
> \| \| which also returns a per-window \`silent\` flag (no output spikes). \|
>
> \| Silent \| spike_record is all zeros; UI and C4 treat the window as 'no spike evidence'. \|

# 6. Command-line script

scripts/c3_toy_train.py runs the whole pipeline from the configuration file and prints the per-epoch loss, the final accuracy, macro-F1 and confusion matrix next to the chance level and the majority-class baseline, the trainable ratio, and the number of silent test windows.

> python scripts/c3_toy_train.py \[--config c3_adapter\] \[--seed 42\] \[--epochs 25\]

Complete output of the run used for this report:

> C3 Milestone 2: toy training on SYNTHETIC data (no claim about real EEG)
>
> windows: 360 train / 120 test subjects: 18 train / 6 test (no overlap)
>
> spike train \[B, T, C_spk\] = \[B, 100, 24\] features \[B, T', 256\] = \[B, 100, 256\]
>
> loss mse_count (correct 0.8, incorrect 0.2) epochs 25 lr 0.01 batch 32 seed 42
>
> epoch loss train acc test acc test F1 min V_th
>
> 0 24.000 (before training)
>
> 1 11.777 0.461 0.425 0.313 0.969
>
> 2 7.090 0.783 0.642 0.612 0.962
>
> 3 5.733 0.786 0.642 0.641 0.927
>
> 4 4.762 0.819 0.650 0.646 0.912
>
> 5 3.497 0.769 0.625 0.628 0.886
>
> 6 3.558 0.908 0.650 0.627 0.835
>
> 7 2.799 0.892 0.600 0.573 0.785
>
> 8 2.664 0.861 0.633 0.576 0.768
>
> 9 2.641 0.919 0.717 0.703 0.744
>
> 10 2.378 0.942 0.658 0.638 0.725
>
> 11 1.927 0.947 0.717 0.704 0.709
>
> 12 2.046 0.931 0.650 0.597 0.690
>
> 13 2.383 0.961 0.717 0.707 0.668
>
> 14 1.911 0.969 0.717 0.704 0.650
>
> 15 1.613 0.972 0.667 0.649 0.629
>
> 16 1.505 0.983 0.733 0.716 0.500
>
> 17 1.446 0.975 0.725 0.709 0.344
>
> 18 1.468 0.975 0.750 0.738 0.197
>
> 19 1.206 0.978 0.742 0.727 0.100
>
> 20 1.141 0.986 0.758 0.747 0.100
>
> 21 1.180 0.989 0.708 0.683 0.100
>
> 22 1.150 0.997 0.742 0.734 0.100
>
> 23 0.997 0.994 0.767 0.760 0.100
>
> 24 0.916 0.994 0.700 0.672 0.100
>
> 25 0.897 0.986 0.792 0.787 0.141
>
> Final test results (held-out subjects)
>
> accuracy 0.792 (chance 0.333, majority-class baseline 0.333)
>
> macro-F1 0.787
>
> confusion matrix (rows = true, columns = predicted)
>
> mild moderate severe
>
> mild 38 2 0
>
> moderate 5 26 9
>
> severe 3 6 31
>
> silent test windows: 0 of 120 (0.0%)
>
> lowest V_th during training: 0.100 (floor 0.1)
>
> trainable_ratio: 0.724 (adapter 16,777 / backbone 6,400 params)
>
> note: the toy backbone is tiny, so this ratio is NOT the real \< 5% target; that is measured against the C2 / fallback backbone.
>
> training time: 13.1 s on CPU

The trainable ratio of 0.724 is **not** the real \< 5% target. The toy backbone has only 6,400 parameters; the target is measured against the C2 or fallback backbone (Milestones 3 and 6).

# 7. Development and tuning record

The first working version did not learn. This section records what was tried, what was found and what changed, because the findings matter beyond the toy problem.

| **Step**                                        | **Observation**                                                                                                                                                                                                                                                                                                                          | **Change**                                                                                                          |
|-------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| 1\. First backbone: random projection + sigmoid | Test accuracy 0.333: every test window predicted "severe". Training accuracy stayed at or below 0.56. Higher learning rate (0.02) and 40 epochs did not help.                                                                                                                                                                            | Diagnose before tuning.                                                                                             |
| 2\. Is the data learnable?                      | A linear probe reached 0.88 test accuracy on raw spike counts per (segment, channel group), and 0.78 on the backbone's features.                                                                                                                                                                                                         | Yes, so the problem was adapter training, not the data.                                                             |
| 3\. Why the adapter could not learn             | Features sat near 0.5 (mean 0.504, spread about 0.05 across windows). At initialisation the window-to-window variation in each hidden neuron's input (std 0.028) was about 10× smaller than the fixed offsets between neurons (std 0.264). 31 of 64 hidden neurons never fired; the rest fired at almost the same rate for every window. | Replace the toy backbone with a fixed random LIF reservoir (spiking features, like both real backbones).            |
| 4\. LIF reservoir backbone                      | The adapter learned: training accuracy 0.95–1.00, test accuracy about 0.53–0.59.                                                                                                                                                                                                                                                         | Address overfitting to training subjects.                                                                           |
| 5\. More subjects (16 per class × 10 windows)   | No improvement: test accuracy 0.42–0.50.                                                                                                                                                                                                                                                                                                 | Reverted.                                                                                                           |
| 6\. Class effect 0.05 → 0.08                    | Test accuracy 0.78 at the same seeds.                                                                                                                                                                                                                                                                                                    | Adopted.                                                                                                            |
| 7\. Weight decay 0.01 (linear weights only)     | Test accuracy 0.72: no improvement.                                                                                                                                                                                                                                                                                                      | Removed, to keep the code lean.                                                                                     |
| 8\. Speed                                       | One run took about 36 s: the frozen backbone ran on every batch, and training and evaluation used batches of 16.                                                                                                                                                                                                                         | Compute the features once (about 28 s), then batches of 32 for training and 256 for evaluation: about 13 s per run. |
| 9\. Test configuration                          | T = 60, 10 windows per subject and 12 epochs at effect 0.08 gave 0.50–0.67; at effect 0.10 it gave 0.58–0.78, in about 2 s.                                                                                                                                                                                                              | Tests use effect 0.10 at T = 60.                                                                                    |

**Finding for later milestones:** the adapter is sensitive to how its input features are scaled. Dense, rate-like features with small variation around a large constant were not learnable from a fresh initialisation. This supports keeping per-feature input scale/shift as a Milestone 4 option, and should be checked when C2's real features arrive.

# 8. Testing and verification

## 8.1 Strategy

- **Synthetic data only**, from the same generator the script uses, with a smaller configuration (toy_config fixture) so the whole Component 3 suite stays fast.

- **Train once per module.** A module-scoped fixture trains the adapter once (about 2 s) and several tests check that single run. The reproducibility test runs two extra 2-epoch trainings.

- **Exact checks.** The backbone is compared bit-for-bit, and reproducibility is checked with exact equality of the history and the weights.

- **Hand-built cases for the decision rule**, so each branch of the rule is tested directly, plus an adapter that cannot fire at all.

## 8.2 New test cases

| **Test (tests/c3/)**                                                                      | **What it verifies**                                                                                  | **Result** |
|-------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|------------|
| test_decision.py::test_unique_max_count_is_plain_argmax                                   | With a unique maximum count the prediction equals argmax; membrane ignored                            | PASSED     |
| test_decision.py::test_silent_window_is_flagged_and_decided_by_membrane                   | All-zero counts: flagged silent; the class with the highest membrane wins (not "mild")                | PASSED     |
| test_decision.py::test_tie_break_only_considers_classes_with_the_top_count                | A lower-count class cannot win on membrane                                                            | PASSED     |
| test_decision.py::test_exact_tie_goes_to_the_lowest_index                                 | Fully tied windows resolve to index 0, deterministically                                              | PASSED     |
| test_decision.py::test_silent_flag_only_when_no_output_spikes                             | One output spike is enough to clear the silent flag                                                   | PASSED     |
| test_decision.py::test_rule_is_deterministic                                              | Same inputs give identical predictions and flags                                                      | PASSED     |
| test_decision.py::test_all_silent_adapter_flags_every_window_and_stays_contract_valid     | An adapter that cannot fire still passes the contract; every window silent; valid classes; repeatable | PASSED     |
| test_decision.py::test_predict_agrees_with_forward_counts                                 | predict() matches forward() counts where the maximum is unique; silent flag matches zero counts       | PASSED     |
| test_synthetic.py::test_shapes_dtypes_and_binary_spikes                                   | Shapes and dtypes; spikes pass check_spike_train                                                      | PASSED     |
| test_synthetic.py::test_classes_are_balanced_in_windows_and_subjects                      | Equal windows and subjects per class                                                                  | PASSED     |
| test_synthetic.py::test_every_subject_has_exactly_one_label                               | One label per subject, as in MODMA                                                                    | PASSED     |
| test_synthetic.py::test_split_is_by_subject_stratified_and_complete                       | No subject in both sets; every window used once; 2 held-out subjects per class                        | PASSED     |
| test_synthetic.py::test_split_rejects_a_subject_with_two_labels                           | A subject with two labels raises an error                                                             | PASSED     |
| test_synthetic.py::test_generator_is_deterministic_and_seed_dependent                     | Same seed → identical data; different seed → different data                                           | PASSED     |
| test_synthetic.py::test_each_class_fires_faster_in_its_own_channel_group_and_segment      | The classes really differ in their designed signature                                                 | PASSED     |
| test_synthetic.py::test_toy_backbone_returns_contract_features_deterministically          | Backbone output \[B, T, 256\], binary, deterministic, at least 95% of features active                 | PASSED     |
| test_training.py::test_history_has_one_entry_per_epoch                                    | History lengths match the number of epochs                                                            | PASSED     |
| test_training.py::test_loss_after_training_is_clearly_lower_than_at_start                 | Final evaluation loss \< 25% of the initial loss; running loss also fell                              | PASSED     |
| test_training.py::test_test_accuracy_is_clearly_above_chance                              | Held-out-subject accuracy ≥ 0.50 and macro-F1 ≥ 0.45 (chance 0.333)                                   | PASSED     |
| test_training.py::test_backbone_is_bit_identical_and_in_eval_mode_after_training          | Every backbone tensor bit-identical after full training; eval mode; no trainable parameters           | PASSED     |
| test_training.py::test_optimizer_contains_only_adapter_parameters                         | Optimiser parameters are exactly the adapter's, none of the backbone's                                | PASSED     |
| test_training.py::test_optimizer_check_rejects_backbone_parameters                        | The defensive check raises if backbone parameters are added                                           | PASSED     |
| test_training.py::test_threshold_never_drops_below_the_floor                              | Lowest V_th in every epoch ≥ 0.1 \> 0; final β in \[0, 1\]                                            | PASSED     |
| test_training.py::test_constrain_parameters_clamps_only_out_of_range_values               | Out-of-range V_th and β are clamped; valid values untouched                                           | PASSED     |
| test_training.py::test_threshold_min_must_be_positive_and_not_above_the_initial_threshold | Invalid floors are rejected                                                                           | PASSED     |
| test_training.py::test_silent_test_windows_are_counted                                    | Silent test windows are reported and within range                                                     | PASSED     |
| test_training.py::test_same_seed_gives_the_same_result                                    | Two runs with the same seed: identical history and adapter weights                                    | PASSED     |

## 8.3 Results

- **Component 3:** 54 of 54 pass (27 from Milestone 1, unchanged, plus 27 new) in 3.6–3.8 s on CPU, well within the ~15 s budget.

- **Whole project:** 69 of 69 pass.

- **Code style:** all lines are within the project's 100-character limit (checked by character count).

# 9. Results

## 9.1 Script run (default configuration)

| **Measure**                                                             | **Value**                                                                        |
|-------------------------------------------------------------------------|----------------------------------------------------------------------------------|
| Data                                                                    | 360 training windows from 18 subjects; 120 test windows from 6 held-out subjects |
| Training loss                                                           | 24.000 before training → 0.897 (mean of epoch 25)                                |
| Training accuracy (epoch 25)                                            | 0.986                                                                            |
| Test accuracy                                                           | **0.792** (chance 0.333; majority-class baseline 0.333)                          |
| Test macro-F1                                                           | **0.787**                                                                        |
| Confusion matrix (rows true, columns predicted: mild, moderate, severe) | mild 38 / 2 / 0; moderate 5 / 26 / 9; severe 3 / 6 / 31                          |
| Silent test windows                                                     | 0 of 120                                                                         |
| Lowest V_th during training                                             | 0.100 (at the floor from epoch 19)                                               |
| Training time                                                           | 13–15 s on an Apple M1 CPU                                                       |

Moderate is the hardest class: 9 of its 40 test windows were predicted severe. Mild is recognised best (38 of 40).

## 9.2 Robustness across seeds

The same pipeline was run with five combinations of training seed and data seed. The data seed changes the subjects, and so which subjects are held out.

| **Training seed** | **Data seed** | **Train accuracy** | **Test accuracy** | **Test macro-F1** | **Silent** | **Lowest V_th** |
|-------------------|---------------|--------------------|-------------------|-------------------|------------|-----------------|
| 42                | 0             | 0.986              | 0.792             | 0.787             | 0          | 0.100           |
| 1                 | 0             | 0.992              | 0.725             | 0.715             | 0          | 0.416           |
| 42                | 1             | 0.961              | 0.542             | 0.505             | 0          | 0.421           |
| 7                 | 2             | 0.997              | 0.750             | 0.742             | 0          | 0.197           |
| 3                 | 3             | 0.958              | 0.650             | 0.653             | 0          | 0.391           |

Test accuracy ranges from 0.542 to 0.792 (mean 0.692; macro-F1 mean 0.680). It is always clearly above chance, but it depends noticeably on which subjects are held out. The 0.792 of the default run is the best of the five, so the mean is the fairer summary. Training accuracy is 0.96–1.00 in every run, so there is a real gap between seen and unseen subjects.

# 10. Acceptance criteria and evidence

| **Criterion**                                                                     | **Evidence**                                                                                      | **Result** |
|-----------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|------------|
| Synthetic data: right shapes, balanced classes, no subject in both train and test | test_synthetic.py: shapes, balance, one label per subject, split                                  | Met        |
| Loss after training clearly lower than at the start                               | test_loss_after_training_is_clearly_lower_than_at_start; script: 24.000 → 0.897                   | Met        |
| Test accuracy clearly above chance                                                | test_test_accuracy_is_clearly_above_chance; script 0.792; seeds 0.542–0.792                       | Met        |
| Backbone bit-identical after full training and in eval mode                       | test_backbone_is_bit_identical_and_in_eval_mode_after_training                                    | Met        |
| Optimiser contains only adapter parameters                                        | test_optimizer_contains_only_adapter_parameters, test_optimizer_check_rejects_backbone_parameters | Met        |
| V_th stays \> 0 throughout training                                               | test_threshold_never_drops_below_the_floor; clamp evidence in Section 5.2                         | Met        |
| Silent-output rule behaves as chosen and is deterministic                         | test_decision.py (8 tests)                                                                        | Met        |
| Same seed gives the same result                                                   | test_same_seed_gives_the_same_result; two script runs gave identical results                      | Met        |
| All 27 Milestone 1 tests still pass                                               | test_adapter.py: 27 of 27, unchanged                                                              | Met        |
| Whole Component 3 suite under ~15 s                                               | 3.6–3.8 s                                                                                         | Met        |

# 11. Limitations

| **Limitation**                                              | **Why it matters**                                                                                                     | **Planned handling**                                                                                                            |
|-------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|
| Synthetic data only                                         | The results show that the machinery works, not how well the adapter classifies real EEG.                               | Milestone 7: MODMA with leave-one-subject-out validation.                                                                       |
| Gap between training and held-out subjects                  | Training accuracy 0.96–1.00 versus test 0.54–0.79: the adapter partly fits the training subjects' individual patterns. | This is the problem patient calibration targets (Milestone 4). Regularisation and early stopping can be revisited on real data. |
| Results vary with which subjects are held out               | Only 2 test subjects per class.                                                                                        | Leave-one-subject-out over all subjects on real data, with per-subject statistics (paired t-test, Wilcoxon).                    |
| Toy backbone is not a real backbone                         | Its 6,400 parameters make the trainable ratio meaningless (0.724), and its features differ from C2's.                  | Milestone 3 (fallback backbone) and the C2 hand-over; ratio measured in Milestone 6.                                            |
| Feature caching assumes the features fit in memory          | Fine for the toy data; real recordings may be too large.                                                               | Per-batch backbone computation under torch.no_grad() for real data (Milestone 7).                                               |
| Adapter is sensitive to feature scaling                     | Dense, low-variation features were not learnable (Section 7).                                                          | Check C2's real features; per-feature input scale/shift remains a Milestone 4 option.                                           |
| Contract wording and calibration protocol not yet confirmed | The prediction rule and the label-free calibration plan affect other components and the evaluation.                    | Shared pull request for the contract; calibration plan marked "Pending supervisor confirmation" in the decision log.            |

# 12. Next steps

1.  Confirm the label-free calibration protocol with the supervisor and update its decision-log row.

2.  Open a shared pull request with the proposed Boundary 4 wording for the prediction rule and the silent flag, so C4 and the UI handle silent windows consistently.

3.  Milestone 3: implement STDPFallbackBackbone (unsupervised STDP + LIF, plain PyTorch) and swap it in for ToyBackbone, with tests that STDP changes weights without labels and that firing rates stay sane.

4.  Milestone 4: population training with train_adapter, then label-free patient calibration that adjusts V_th and β towards the training firing-rate targets, reusing constrain_parameters().

# 13. How to reproduce

> python3 -m venv .venv && source .venv/bin/activate
>
> pip install -r requirements.txt && pip install -e .
>
> pytest tests/c3 \# 54 passed
>
> pytest \# 69 passed
>
> python scripts/c3_toy_train.py \# test accuracy 0.792, macro-F1 0.787

Versions: Python 3.10.11, PyTorch 2.14.1, snnTorch 1.0.0, Apple M1 CPU. Suggested commit message:

> c3: toy end-to-end training on synthetic data (mse_count loss, V_th clamp, silent-output rule) + tests

