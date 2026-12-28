J26-DS-348 · SLIIT IT4010 Research Project

**Personalized SNN Adapter Layer**

Milestone 1 Report

*Implementation and verification of PersonalSNNAdapter*

Component 3 — Patient-Adaptive Classification for Depression Severity Staging

| **Item**         | **Details**                                                                     |
|------------------|---------------------------------------------------------------------------------|
| Author           | Jayarathna P.D.T.M (IT23241596)                                                 |
| Supervisor       | Dr. Mahima Weerasinghe                                                          |
| Co-supervisor    | Ms. Adya Dissanayake                                                            |
| Component        | C3 — Personalized SNN adapter classification layer + fallback STDP+SNN backbone |
| Branch           | Personalized-Adaptive-Layer                                                     |
| Repository       | https://github.com/Thenura68/J26-DS-348-RP                                      |
| Milestone status | Complete — 27 of 27 Component 3 tests pass; 42 of 42 project tests pass         |
| Report date      | 8 October 2026                                                                  |

**Contents**

[1. Introduction](#introduction)

> [1.1 Purpose of this report](#purpose-of-this-report)
>
> [1.2 Component 3 within the project](#component-3-within-the-project)
>
> [1.3 Milestone plan](#milestone-plan)
>
> [1.4 Scope of Milestone 1](#scope-of-milestone-1)

[2. Background](#background)

> [2.1 Spiking neural networks](#spiking-neural-networks)
>
> [2.2 The leaky integrate-and-fire (LIF) neuron](#the-leaky-integrate-and-fire-lif-neuron)
>
> [2.3 Surrogate gradients](#surrogate-gradients)
>
> [2.4 Rate decoding](#rate-decoding)
>
> [2.5 Why a small adapter on a frozen backbone](#why-a-small-adapter-on-a-frozen-backbone)

[3. Interface contract and where the adapter fits](#interface-contract-and-where-the-adapter-fits)

> [3.1 Input boundary: backbone features](#input-boundary-backbone-features)
>
> [3.2 Output boundary: adapter output](#output-boundary-adapter-output)
>
> [3.3 Contract enforcement](#contract-enforcement)

[4. Design of PersonalSNNAdapter](#design-of-personalsnnadapter)

> [4.1 Architecture](#architecture)
>
> [4.2 Learned parameters versus state](#learned-parameters-versus-state)
>
> [4.3 Parameter budget and size](#parameter-budget-and-size)
>
> [4.4 Configuration](#configuration)

[5. Implementation](#implementation)

> [5.1 Software environment](#software-environment)
>
> [5.2 Files changed](#files-changed)
>
> [5.3 Constructor](#constructor)
>
> [5.4 Building from the configuration file](#building-from-the-configuration-file)
>
> [5.5 Forward pass](#forward-pass)
>
> [5.6 Design decisions and rationale](#design-decisions-and-rationale)
>
> [5.7 Package export](#package-export)

[6. Testing and verification](#testing-and-verification)

> [6.1 Test strategy](#test-strategy)
>
> [6.2 Test fixtures](#test-fixtures)
>
> [6.3 Test catalogue](#test-catalogue)
>
> [6.4 Results](#results)
>
> [6.5 Additional verification](#additional-verification)

[7. Acceptance criteria and evidence](#acceptance-criteria-and-evidence)

[8. Limitations and issues carried forward](#limitations-and-issues-carried-forward)

[9. Next steps: Milestone 2](#next-steps-milestone-2)

[10. How to reproduce](#how-to-reproduce)

[References](#references)

[Appendix A. Source code: adapter.py](#appendix-a.-source-code-adapter.py)

[Appendix B. Source code: package export](#appendix-b.-source-code-package-export)

[Appendix C. Source code: test fixtures](#appendix-c.-source-code-test-fixtures)

[Appendix D. Source code: tests](#appendix-d.-source-code-tests)

*If the contents list is empty, right-click it in Word and choose Update Field.*

# 1. Introduction

## 1.1 Purpose of this report

This report documents Milestone 1 of Component 3 (C3): the implementation and verification of PersonalSNNAdapter, the trainable spiking neural network (SNN) classification layer at the centre of the component. It records what was built, why each design choice was made, how the code was tested, and which open issues carry forward to Milestone 2.

The report is written for the supervisors and the project team. It is also intended as preparation for the viva, so design decisions are explained together with the reasoning behind them.

## 1.2 Component 3 within the project

Project J26-DS-348 builds a patient-adaptive EEG depression severity classifier (mild / moderate / severe) using SNNs, designed for low-power wearable edge devices. The work is split into four components, each owned by one member:

| **Component** | **Responsibility**                                                                         | **Owner**        | **Branch**                  |
|---------------|--------------------------------------------------------------------------------------------|------------------|-----------------------------|
| C1            | EEG-to-spike encoding with patient-adaptive thresholds and a reconstruction fidelity check | Rathnayake       | Encoding                    |
| C2            | Global SNN backbone (LIF reservoir, STDP, intrinsic plasticity, surrogate gradients)       | Wickramaarachchi | Global-Model                |
| C3            | Personal SNN adapter classification layer + fallback STDP+SNN backbone                     | Jayarathna       | Personalized-Adaptive-Layer |
| C4            | Temporal Spike Attribution (XAI) and scalp maps                                            | Edirisinghe      | Explainable-AI              |

C3 is a lightweight, trainable SNN classification head mounted on a **frozen** feature backbone. It turns backbone features into a severity class and adapts to each new patient from about two minutes of their EEG, without retraining or overwriting the backbone. C3 also provides its own fallback STDP+SNN backbone. This removes the component's dependency on C2, as requested by the topic assessment panel: if C2's output cannot be connected, the adapter runs on the fallback backbone without any change.

## 1.3 Milestone plan

Component 3 is delivered in seven milestones. Each ends with passing tests in tests/c3/.

| **\#** | **Milestone**                                                                                                     | **Status**                 |
|--------|-------------------------------------------------------------------------------------------------------------------|----------------------------|
| 1      | PersonalSNNAdapter + tests (shapes, contract, gradients reach only adapter parameters, frozen backbone untouched) | **Complete (this report)** |
| 2      | Toy end-to-end run on synthetic data: frozen dummy backbone → adapter → training loop → metrics                   | Next                       |
| 3      | STDPFallbackBackbone + tests (contract, STDP changes weights without labels, sane firing rates)                   | Planned                    |
| 4      | Population training + label-free patient calibration (calibration.py) + tests                                     | Planned                    |
| 5      | Encrypted float16 profile export/import (profile_io.py) + size test                                               | Planned                    |
| 6      | Profiling script (scripts/c3_profile.py): latency, size, trainable ratio                                          | Planned                    |
| 7      | MODMA experiments with leave-one-subject-out validation, once the shared data loader exists                       | Planned                    |

## 1.4 Scope of Milestone 1

### In scope

- The PersonalSNNAdapter class in src/snn_depression/c3_adapter/adapter.py: constructor, configuration loader and forward pass.

- Validation of every input and output against the shared tensor contract.

- Unit tests in tests/c3/test_adapter.py and shared test fixtures in tests/c3/conftest.py, using synthetic tensors only.

- Exporting the class from the snn_depression.c3_adapter package.

### Out of scope (later milestones)

- The training loop, loss function and classification metrics (Milestone 2).

- The fallback STDP backbone (Milestone 3), patient calibration (Milestone 4), profile export (Milestone 5) and latency profiling (Milestone 6).

- Any experiment on real EEG data. MODMA data is not yet available, so this milestone makes **no claims about classification accuracy**.

### Acceptance criteria

The component plan defines Milestone 1 as complete when tests show that (1) output shapes are correct, (2) outputs satisfy the interface contract, (3) gradients reach only adapter parameters, and (4) the frozen backbone is left untouched. Section 7 maps each criterion to the tests that demonstrate it.

# 2. Background

## 2.1 Spiking neural networks

In an SNN, neurons communicate with binary spikes over discrete time steps rather than with continuous activations. A neuron only produces output when its internal state crosses a threshold, so computation is sparse and event-driven. On neuromorphic or low-power hardware this translates into lower energy use, which is why the project targets SNNs for a wearable EEG device.

## 2.2 The leaky integrate-and-fire (LIF) neuron

The adapter uses the leaky integrate-and-fire (LIF) neuron, as implemented by snnTorch's Leaky class \[3\]. Each neuron has a membrane potential *U* that integrates its input current *I*, leaks towards zero by a decay factor β at each step, and emits a spike *S* = 1 when it rises above the threshold V_th. After a spike, the threshold value is subtracted from the membrane ("subtract" reset). With snnTorch's default reset_delay=True, the update at time step *t* is:

U\[t\] = β · U\[t−1\] + I\[t\] − S\[t−1\] · V<sub>th</sub>

S\[t\] = Θ( U\[t\] − V<sub>th</sub> )

Here Θ is the Heaviside step function (Θ(x) = 1 for x \> 0, otherwise 0). snnTorch clamps β to the range \[0, 1\] inside its forward pass, so the membrane can never grow without bound through its own feedback.

## 2.3 Surrogate gradients

The derivative of the Heaviside step is zero everywhere except at the threshold, where it is undefined, so ordinary backpropagation cannot train a spiking layer. Surrogate gradient learning \[2\] keeps the exact step function in the forward pass but replaces its derivative with a smooth function in the backward pass. The adapter uses the arctangent (atan) surrogate introduced by Fang et al. \[1\]. In snnTorch 1.0.0 its backward pass is, with x = U − V_th and the default α = 2:

∂S/∂x ≈ (α/2) / ( 1 + (π · α · x / 2)<sup>2</sup> ) = 1 / ( 1 + (π · x)<sup>2</sup> )

This gradient is largest when the membrane is near the threshold and is non-zero everywhere. As a result, weights, β and V_th all receive a learning signal even when a neuron did not spike in a particular step. snnTorch treats the reset signal S\[t−1\] as a constant in the backward pass (it is detached), which is its standard behaviour.

## 2.4 Rate decoding

The output layer has one neuron per class: mild, moderate and severe. The adapter counts each output neuron's spikes over the whole input window, and the predicted class is the neuron with the highest count. This is rate decoding, and it is the decision rule fixed by the project's interface contract.

## 2.5 Why a small adapter on a frozen backbone

Training a full model per patient is too slow and memory-hungry for an edge device, and it risks overwriting the population-level knowledge in the backbone. Instead, the backbone is trained once and then frozen, and only a small adapter is trained or calibrated. Three of the component's targets follow from this:

- **Trainable ratio \< 5%:** adapter parameters / (adapter + backbone parameters).

- **Profile size ≈ 48 KB:** only the adapter's parameters are stored per patient.

- **Calibration ≤ 2 minutes on CPU:** few parameters to adapt.

# 3. Interface contract and where the adapter fits

Figure 1 shows the adapter's place in the pipeline. The backbone, either C2's global SNN or C3's fallback STDP+SNN, is frozen, and the adapter is the only part with trainable parameters. Its two outputs feed the severity prediction and C4's explanation module.

[figure]

*Figure 1. Component 3 pipeline. Only the highlighted adapter is trainable; either backbone can fill the middle box because both return \[B, T′, 256\].*

## 3.1 Input boundary: backbone features

The adapter's input is Boundary 3 of docs/interface_contract.md (contract version 0.1):

| **Property** | **Requirement**                                                                                             |
|--------------|-------------------------------------------------------------------------------------------------------------|
| Shape        | \[B, T', 256\]: batch, time steps, features. FEATURE_DIM = 256 is fixed.                                    |
| Type         | float32, finite (no NaN or Inf)                                                                             |
| Values       | May be spikes (0/1), spike rates, or membrane values. The adapter must accept all three.                    |
| Time length  | T′ may differ from the spike train's T (a backbone may downsample). The adapter must not assume a fixed T′. |
| Producer     | Any subclass of common.contracts.FeatureBackbone, whose forward validates its own input and output          |

## 3.2 Output boundary: adapter output

The adapter's output is Boundary 4 of the contract:

| **Output**   | **Shape**    | **Meaning**                             | **Consumer**                                                                 |
|--------------|--------------|-----------------------------------------|------------------------------------------------------------------------------|
| spike_counts | \[B, 3\]     | Output spikes per class, summed over T′ | Prediction: argmax → index into CLASS_NAMES = ("mild", "moderate", "severe") |
| spike_record | \[B, T', 3\] | Output spikes at every time step        | C4 Temporal Spike Attribution                                                |

## 3.3 Contract enforcement

All tensors at component boundaries are **batch-first**, \[B, T, …\]. snnTorch works time-first, \[T, B, …\], so the conversion happens only inside the adapter's forward method and never at a boundary. The adapter uses two shared validation functions from src/snn_depression/common/contracts.py:

- check_features(x) on the input: 3 dimensions, float32, finite, last dimension 256. Raises ContractError otherwise.

- check_adapter_output(spike_counts, spike_record) on the output: correct ranks, float32, finite, 3 classes, matching batch sizes.

Calling these at the boundary means a shape or type mismatch fails loudly where it happens, instead of surfacing later as a silent drop in accuracy.

# 4. Design of PersonalSNNAdapter

## 4.1 Architecture

The adapter is two fully connected layers, each followed by a layer of LIF neurons. The first pair compresses the 256 backbone features to 64 hidden neurons; the second maps them to the 3 output neurons.

| **Layer** | **Operation**                           | **Output per time step** | **Parameters** |
|-----------|-----------------------------------------|--------------------------|----------------|
| fc1       | Linear 256 → 64 (feature compression)   | current \[B, 64\]        | 16,448         |
| lif1      | LIF, 64 neurons, per-neuron β and V_th  | spikes \[B, 64\]         | 128            |
| fc2       | Linear 64 → 3                           | current \[B, 3\]         | 195            |
| lif2      | LIF, 3 neurons = mild, moderate, severe | spikes \[B, 3\]          | 6              |
| **Total** |                                         |                          | **16,777**     |

## 4.2 Learned parameters versus state

A key distinction for this component is between what is **learned** and what is **state**. The membrane potential U\[t\] changes at every time step and is reset for every input window, so it is state. What training (and later calibration) changes are the weights, β and V_th. The table below lists every entry in the adapter's saved weights (state_dict).

| **Entry**                      | **Shape**           | **Kind**                   | **Learned?**           |
|--------------------------------|---------------------|----------------------------|------------------------|
| fc1.weight                     | (64, 256)           | Parameter                  | Yes                    |
| fc1.bias                       | (64,)               | Parameter                  | Yes                    |
| lif1.beta                      | (64,)               | Parameter                  | Yes (per-neuron decay) |
| lif1.threshold                 | (64,)               | Parameter                  | Yes (per-neuron V_th)  |
| fc2.weight                     | (3, 64)             | Parameter                  | Yes                    |
| fc2.bias                       | (3,)                | Parameter                  | Yes                    |
| lif2.beta                      | (3,)                | Parameter                  | Yes (per-neuron decay) |
| lif2.threshold                 | (3,)                | Parameter                  | Yes (per-neuron V_th)  |
| lif1/lif2.graded_spikes_factor | scalar              | Buffer (snnTorch internal) | No                     |
| lif1/lif2.reset_mechanism_val  | scalar              | Buffer (snnTorch internal) | No                     |
| Membrane potentials mem1, mem2 | \[B, 64\], \[B, 3\] | State, not saved           | No                     |

*Contents of the adapter's saved weights. The membrane potential is held in a non-persistent buffer, so it never appears in a saved profile.*

## 4.3 Parameter budget and size

| **Quantity**                                      | **Value**              | **Target**               | **Status**                                   |
|---------------------------------------------------|------------------------|--------------------------|----------------------------------------------|
| Trainable parameters                              | 16,777                 | ≈ 16.6k (component plan) | +134 for per-neuron β and V_th (Section 5.5) |
| Size in float32                                   | 67,108 bytes (65.5 KB) | —                        | For reference                                |
| Size in float16                                   | 33,554 bytes (32.8 KB) | ≈ 48 KB profile          | Within target before encryption overhead     |
| Trainable ratio with a 330,496-parameter backbone | 0.048                  | \< 0.05                  | Met (tested)                                 |
| Smallest backbone that meets \< 5%                | \> 318,763 parameters  | —                        | 16,777 / 0.05 − 16,777                       |

The trainable ratio depends on the backbone, so the \< 5% target can only be confirmed for real once C2's backbone or the fallback backbone exists. Milestone 1 shows that the adapter itself is small enough to meet it with a backbone of about 320k parameters or more.

## 4.4 Configuration

All hyper-parameters are read from configs/c3_adapter.yaml, which is loaded on top of configs/common.yaml by load_config("c3_adapter"). The adapter section maps one-to-one onto constructor arguments:

| **YAML key (adapter.)** | **Value** | **Constructor argument**                      |
|-------------------------|-----------|-----------------------------------------------|
| in_features             | 256       | in_features (must equal the contract's 256)   |
| hidden_features         | 64        | hidden_features                               |
| n_classes               | 3         | n_classes (must equal the contract's 3)       |
| neuron                  | lif       | Checked: only lif is supported                |
| beta_init               | 0.9       | beta_init: initial β for every neuron         |
| threshold_init          | 1.0       | threshold_init: initial V_th for every neuron |
| learn_beta              | true      | learn_beta                                    |
| learn_threshold         | true      | learn_threshold                               |
| surrogate               | atan      | surrogate_name                                |

The linear layers use PyTorch's default initialisation (Kaiming-uniform weights). Every β starts at 0.9 and every V_th at 1.0, as set in the configuration.

# 5. Implementation

## 5.1 Software environment

| **Item** | **Version / detail**                |
|----------|-------------------------------------|
| Python   | 3.10.11 (virtual environment .venv) |
| PyTorch  | 2.14.1 (CPU)                        |
| snnTorch | 1.0.0                               |
| NumPy    | 2.2.6                               |
| pytest   | 9.1.1                               |
| Machine  | Apple M1, macOS 26.0                |

## 5.2 Files changed

Four files were changed, all inside Component 3's own area. No shared code (common/, data/, evaluation/, configs/common.yaml, docs/interface_contract.md) was modified.

| **File**                                      | **Status**            | **Lines** | **Contents**                                          |
|-----------------------------------------------|-----------------------|-----------|-------------------------------------------------------|
| src/snn_depression/c3_adapter/adapter.py      | Modified (was a stub) | 149       | PersonalSNNAdapter: constructor, from_config, forward |
| src/snn_depression/c3_adapter/\_\_init\_\_.py | Modified              | +4        | Exports PersonalSNNAdapter                            |
| tests/c3/conftest.py                          | New                   | 49        | Shared test fixtures                                  |
| tests/c3/test_adapter.py                      | New                   | 216       | 17 test functions, 27 test cases                      |

## 5.3 Constructor

The constructor takes the configuration values as arguments, with defaults that match configs/c3_adapter.yaml. Before building any layer it checks three things and raises ValueError if any fails:

- in_features must be 256 and n_classes must be 3, because the interface contract fixes both ends of the adapter. Failing in the constructor gives a clearer message than a ContractError on the first forward pass.

- surrogate_name must be a supported surrogate (currently only atan).

It then builds the four layers. β and V_th are passed to snnTorch as vectors, so snnTorch creates one learnable value per neuron:

> self.fc1 = nn.Linear(in_features, hidden_features)
>
> \# β and V_th are passed as vectors, so snnTorch learns one value per neuron instead of one
>
> \# per layer. This gives Milestone 4's label-free calibration a separate knob per neuron
>
> \# for pulling each firing rate back to its population target. Cost: 2 × (64 + 3) = 134
>
> \# extra parameters. snnTorch clamps β to \[0, 1\] in its forward pass but does not clamp
>
> \# V_th. If training pushes V_th ≤ 0, that neuron fires on every step (to handle in
>
> \# Milestone 2).
>
> self.lif1 = snn.Leaky(
>
> beta=torch.full((hidden_features,), beta_init),
>
> threshold=torch.full((hidden_features,), threshold_init),
>
> spike_grad=spike_grad,
>
> learn_beta=learn_beta,
>
> learn_threshold=learn_threshold,
>
> reset_mechanism="subtract",
>
> )

## 5.4 Building from the configuration file

PersonalSNNAdapter.from_config(config) reads the adapter section of a loaded configuration and passes each value to the constructor. It raises ValueError if neuron is anything other than lif. Usage:

> from snn_depression.common.config import load_config
>
> from snn_depression.c3_adapter import PersonalSNNAdapter
>
> adapter = PersonalSNNAdapter.from_config(load_config("c3_adapter"))
>
> spike_counts, spike_record = adapter(features) \# features: \[B, T', 256\] float32
>
> prediction = spike_counts.argmax(dim=1) \# 0 = mild, 1 = moderate, 2 = severe

## 5.5 Forward pass

forward(features) runs one EEG window (or a batch of windows) through the adapter in six steps:

1.  **Validate the input** with check_features, and reject inputs with zero time steps (T′ = 0) with a ContractError. The shared check does not cover this case, and the time loop needs at least one step.

2.  **Apply fc1 to the whole sequence** in one matrix multiply, giving \[B, T', 64\], then transpose to time-first \[T', B, 64\].

3.  **Initialise both membrane potentials to zero:** mem1 of shape \[B, 64\] and mem2 of shape \[B, 3\].

4.  **Step through time.** For each t: lif1 turns the hidden current into hidden spikes, fc2 maps them to output current, and lif2 turns that into output spikes.

5.  **Assemble the outputs.** Stack the output spikes along dimension 1 to get batch-first spike_record \[B, T', 3\], then sum over time to get spike_counts \[B, 3\].

6.  **Validate the output** with check_adapter_output and return (spike_counts, spike_record).

The complete method:

> def forward(self, features: Tensor) -\> tuple\[Tensor, Tensor\]:
>
> """features \[B, T', 256\] → (spike_counts \[B, 3\], spike_record \[B, T', 3\])."""
>
> check_features(features)
>
> batch, n_steps, \_ = features.shape
>
> if n_steps == 0:
>
> raise ContractError("features: need at least one time step (T' ≥ 1)")
>
> \# fc1 acts on each time step independently, so apply it to the whole sequence in one
>
> \# matmul before the loop (cheaper on CPU, which helps the \< 200 ms latency target). Then go
>
> \# time-first \[T', B, H\] for the snnTorch loop. Boundaries stay batch-first.
>
> cur1 = self.fc1(features).transpose(0, 1)
>
> \# Membranes start at zero for every call, so each EEG window is classified on its own,
>
> \# with no state carried over from the previous window, batch or subject.
>
> mem1 = features.new_zeros(batch, self.hidden_features)
>
> mem2 = features.new_zeros(batch, self.n_classes)
>
> out_spikes = \[\]
>
> for t in range(n_steps):
>
> spk1, mem1 = self.lif1(cur1\[t\], mem1)
>
> spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
>
> out_spikes.append(spk2)
>
> \# Stacking on dim=1 turns the time-first loop back into the batch-first \[B, T', 3\] boundary.
>
> spike_record = torch.stack(out_spikes, dim=1)
>
> \# Rate decoding: the class whose output neuron fires most over the window wins.
>
> spike_counts = spike_record.sum(dim=1)
>
> check_adapter_output(spike_counts, spike_record)
>
> return spike_counts, spike_record

## 5.6 Design decisions and rationale

Each decision below is also explained in a comment in adapter.py.

| **Decision**                 | **Choice**                                                                                        | **Rationale**                                                                                                                                                                                                                                   |
|------------------------------|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Granularity of β and V_th    | One value per neuron (64 hidden + 3 output)                                                       | Milestone 4's label-free calibration pulls each neuron's firing rate towards its population target. A separate β and V_th per neuron gives far finer control than one shared value per layer. Cost: 134 parameters, about 270 bytes in float16. |
| Membrane initialisation      | Reset to zero on every call                                                                       | Each EEG window is classified on its own. No state is carried over from the previous window, batch or subject, which keeps subject-wise evaluation clean and gives C4 an independent spike record per window.                                   |
| Membrane in saved weights    | Not saved                                                                                         | U\[t\] is state, not a learned value. snnTorch keeps it in a non-persistent buffer, so it stays out of an exported patient profile (Milestone 5). A test guards this.                                                                           |
| Where fc1 runs               | Once over the whole sequence, before the time loop                                                | fc1 acts on each step independently, so one matrix multiply replaces T′ small ones. This is cheaper on CPU and helps the \< 200 ms per-window latency target.                                                                                   |
| Tensor layout                | Batch-first at the boundaries; time-first only inside forward                                     | Required by the interface contract. snnTorch steps through time-first tensors.                                                                                                                                                                  |
| Reset mechanism              | Subtract V_th after a spike                                                                       | The charge above threshold is kept rather than discarded, so a strongly driven neuron's firing rate keeps increasing with its input.                                                                                                            |
| Decision rule                | Class with the highest output spike count                                                         | Rate decoding, as specified in the component design and the interface contract.                                                                                                                                                                 |
| Input and output checks      | Shared contract checks at both ends; T′ = 0 rejected; constructor rejects contract-breaking sizes | Errors appear where they happen rather than as a silent accuracy drop.                                                                                                                                                                          |
| Input scale/shift parameters | Not included in Milestone 1                                                                       | Keeps Milestone 1 to the documented design. They will be added in Milestone 4 only if β and V_th alone cannot stabilise firing rates during calibration.                                                                                        |

## 5.7 Package export

src/snn_depression/c3_adapter/\_\_init\_\_.py now imports and re-exports the class, so other code and notebooks can use from snn_depression.c3_adapter import PersonalSNNAdapter.

# 6. Testing and verification

## 6.1 Test strategy

Real MODMA data is not yet available, so every test uses **synthetic tensors**: random spike trains, random rates and random membrane-like values. This is enough for Milestone 1, whose criteria are about structure and behaviour (shapes, contract, gradient flow, isolation of the backbone), not accuracy.

- **Determinism:** a fixture calls the shared set_seed(42) before every test, so every run uses the same random tensors.

- **Stand-in backbone:** a small DummyBackbone that subclasses the real FeatureBackbone, so the tests exercise the same contract checks and freeze() method that C2 and the fallback backbone will use.

- **Exact checks where possible:** spikes are compared with exact equality (torch.equal) rather than tolerances, and the backbone is checked bit-for-bit.

- **Parametrisation:** one test function covers several cases (for example, four batch/time combinations), which is why 17 functions run as 27 test cases.

## 6.2 Test fixtures

tests/c3/conftest.py provides fixtures shared by all Component 3 tests. They are designed to be reused in Milestone 2.

| **Fixture**           | **Provides**                                                                                               |
|-----------------------|------------------------------------------------------------------------------------------------------------|
| DummyBackbone (class) | A FeatureBackbone: Linear(C_spk → 256) followed by a sigmoid, so features look like firing rates in (0, 1) |
| \_seed (automatic)    | Calls set_seed(42) before every test                                                                       |
| adapter               | A fresh PersonalSNNAdapter with default settings                                                           |
| make_backbone         | Factory: make_backbone(n_input_channels) returns a new, not-yet-frozen DummyBackbone                       |
| random_spikes         | Factory: random_spikes(B, T, C, rate) returns a binary spike train \[B, T, C\], float32                    |

## 6.3 Test catalogue

| **\#** | **Test function**                                                      | **Cases** | **What it verifies**                                                                                                                                                                              | **Area**         |
|--------|------------------------------------------------------------------------|-----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------|
| 1      | test_output_shapes_for_any_time_length                                 | 4         | Output shapes are \[B, 3\] and \[B, T', 3\] for (B, T′) = (1, 1), (4, 7), (8, 50), (2, 200). No fixed T′ is assumed.                                                                              | Shapes           |
| 2      | test_output_satisfies_contract                                         | 1         | Outputs pass check_adapter_output and are float32.                                                                                                                                                | Contract         |
| 3      | test_record_is_binary_and_counts_are_its_time_sum                      | 1         | spike_record contains only 0 and 1; spike_counts equals the record summed over time; 0 ≤ counts ≤ T′.                                                                                             | Shapes, contract |
| 4      | test_accepts_spikes_rates_and_membrane_values                          | 3         | Accepts binary spikes, rates in \[0, 1\], and signed membrane-like values (randn × 5).                                                                                                            | Contract         |
| 5      | test_bad_input_raises_contract_error                                   | 4         | Feature dimension 128, a 2-D tensor, T′ = 0 and float64 input each raise ContractError.                                                                                                           | Contract         |
| 6      | test_nan_input_raises_contract_error                                   | 1         | A single NaN in the input raises ContractError.                                                                                                                                                   | Contract         |
| 7      | test_constructor_rejects_contract_breaking_sizes                       | 3         | in_features = 128, n_classes = 2 or an unknown surrogate raise ValueError.                                                                                                                        | Contract         |
| 8      | test_parameter_count_with_per_neuron_beta_and_threshold                | 1         | Exactly 16,777 parameters; β and V_th have shapes (64,) and (3,).                                                                                                                                 | Design           |
| 9      | test_beta_and_threshold_are_buffers_when_not_learnable                 | 1         | With learning switched off: 16,643 parameters, and β and V_th are still saved as buffers.                                                                                                         | Design           |
| 10     | test_membrane_state_is_not_saved_in_state_dict                         | 1         | After a forward pass, no membrane entry appears in the saved weights.                                                                                                                             | Design           |
| 11     | test_gradients_reach_every_adapter_parameter_and_no_backbone_parameter | 1         | Through a frozen dummy backbone: every adapter parameter receives a non-zero gradient; every backbone parameter has requires_grad = False and no gradient.                                        | Gradients        |
| 12     | test_optimiser_step_changes_adapter_but_not_frozen_backbone            | 1         | Adam is deliberately given the backbone's parameters too. After one step the backbone is bit-identical and in eval mode, while fc1.weight, fc2.weight, lif1.beta and lif1.threshold have changed. | Frozen backbone  |
| 13     | test_repeated_calls_give_identical_output                              | 1         | The same input gives exactly the same output twice, so no state leaks between calls.                                                                                                              | Design           |
| 14     | test_samples_in_a_batch_do_not_affect_each_other                       | 1         | One sample's output is unchanged when the other samples in the same batch change.                                                                                                                 | Design           |
| 15     | test_from_config_reads_yaml_values                                     | 1         | from_config applies the YAML's hidden size, β and V_th; parameter count is 16,777.                                                                                                                | Config           |
| 16     | test_from_config_rejects_unsupported_neuron                            | 1         | A neuron type other than lif raises ValueError.                                                                                                                                                   | Config           |
| 17     | test_trainable_ratio_below_target_with_large_enough_backbone           | 1         | With a 330,496-parameter backbone, the trainable ratio is below the configured 0.05.                                                                                                              | Trainable ratio  |

## 6.4 Results

All 27 Component 3 test cases pass, in 0.92 seconds on the machine in Section 5.1. The slowest case is the optimiser-step test at 0.54 seconds. The full project suite, which includes the shared contract, configuration and data-utility tests, also passes: **42 of 42**.

| **Test case (tests/c3/test_adapter.py::)**                             | **Result** |
|------------------------------------------------------------------------|------------|
| test_output_shapes_for_any_time_length\[1-1\]                          | PASSED     |
| test_output_shapes_for_any_time_length\[4-7\]                          | PASSED     |
| test_output_shapes_for_any_time_length\[8-50\]                         | PASSED     |
| test_output_shapes_for_any_time_length\[2-200\]                        | PASSED     |
| test_output_satisfies_contract                                         | PASSED     |
| test_record_is_binary_and_counts_are_its_time_sum                      | PASSED     |
| test_accepts_spikes_rates_and_membrane_values\[spikes\]                | PASSED     |
| test_accepts_spikes_rates_and_membrane_values\[rates\]                 | PASSED     |
| test_accepts_spikes_rates_and_membrane_values\[membrane\]              | PASSED     |
| test_bad_input_raises_contract_error\[dim128\]                         | PASSED     |
| test_bad_input_raises_contract_error\[2d\]                             | PASSED     |
| test_bad_input_raises_contract_error\[empty_time\]                     | PASSED     |
| test_bad_input_raises_contract_error\[float64\]                        | PASSED     |
| test_nan_input_raises_contract_error                                   | PASSED     |
| test_constructor_rejects_contract_breaking_sizes\[kwargs0\]            | PASSED     |
| test_constructor_rejects_contract_breaking_sizes\[kwargs1\]            | PASSED     |
| test_constructor_rejects_contract_breaking_sizes\[kwargs2\]            | PASSED     |
| test_parameter_count_with_per_neuron_beta_and_threshold                | PASSED     |
| test_beta_and_threshold_are_buffers_when_not_learnable                 | PASSED     |
| test_membrane_state_is_not_saved_in_state_dict                         | PASSED     |
| test_gradients_reach_every_adapter_parameter_and_no_backbone_parameter | PASSED     |
| test_optimiser_step_changes_adapter_but_not_frozen_backbone            | PASSED     |
| test_repeated_calls_give_identical_output                              | PASSED     |
| test_samples_in_a_batch_do_not_affect_each_other                       | PASSED     |
| test_from_config_reads_yaml_values                                     | PASSED     |
| test_from_config_rejects_unsupported_neuron                            | PASSED     |
| test_trainable_ratio_below_target_with_large_enough_backbone           | PASSED     |

Command and summary line:

> \$ pytest tests/c3
>
> ........................... \[100%\]
>
> 27 passed in 0.92s

## 6.5 Additional verification

Four further checks were run outside the test suite:

- **Gradient robustness across seeds.** Some gradients, fc2.weight in particular, are non-zero only if hidden neurons actually spike. The gradient check was repeated under 20 different seeds (0–19). In all 20 runs every adapter parameter received a non-zero gradient, so test 11 does not depend on seed 42.

- **snnTorch internals.** The snnTorch 1.0.0 source was inspected to confirm three behaviours the design relies on: the membrane is a non-persistent buffer, β is clamped to \[0, 1\], and the reset signal is detached.

- **Code style.** All new lines respect the project's 100-character limit from pyproject.toml. This was checked by hand because the ruff linter is not installed in the environment.

- **No shared code touched.** git status shows changes only in Component 3's folders.

# 7. Acceptance criteria and evidence

Every Milestone 1 criterion from the component plan is met. The table also lists two further properties the design depends on.

| **Criterion**                                                     | **Evidence (test \#)** | **Result**                             |
|-------------------------------------------------------------------|------------------------|----------------------------------------|
| Correct output shapes for any T′                                  | 1, 3                   | Met                                    |
| Outputs satisfy the interface contract; bad inputs fail loudly    | 2, 3, 4, 5, 6, 7       | Met                                    |
| Gradients reach only adapter parameters                           | 11                     | Met                                    |
| Frozen backbone untouched by training                             | 12                     | Met                                    |
| Hyper-parameters read from configs/c3_adapter.yaml                | 15, 16                 | Met                                    |
| Each window classified independently (no state leaks)             | 13, 14                 | Met                                    |
| Saved weights hold learned values only (ready for profile export) | 8, 9, 10               | Met                                    |
| Adapter small enough for the \< 5% trainable-ratio target         | 17                     | Met (with a ≥ 320k-parameter backbone) |

# 8. Limitations and issues carried forward

None of the items below affect Milestone 1's results, but each needs attention once real training starts.

| **Issue**                                 | **Effect**                                                                                                                                            | **Planned handling**                                                                                                                                                                                     |
|-------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| V_th is not constrained                   | snnTorch clamps β to \[0, 1\] but not V_th. If training pushes a threshold to 0 or below, that neuron fires on every step and carries no information. | Milestone 2: keep V_th positive, either by clamping it after each optimiser step or by learning it through a function that is always positive (for example softplus). To be decided with the supervisor. |
| Ties when the output layer is silent      | If no output neuron fires during a window, all counts are 0 and argmax returns index 0, so the prediction defaults to "mild".                         | Milestone 2: detect silent windows and choose a tie-break, for example by using the output membrane potentials.                                                                                          |
| No training loss yet                      | Tests use cross-entropy on raw spike counts only to produce a gradient. This is not the training objective.                                           | Milestone 2: choose and justify the loss. snnTorch provides candidates such as ce_count_loss, ce_rate_loss and mse_count_loss.                                                                           |
| Synthetic data only                       | The tests show correct structure and behaviour, not classification performance.                                                                       | Milestones 2 and 7: metrics on synthetic data, then MODMA with leave-one-subject-out validation.                                                                                                         |
| Parameter count above the plan's estimate | 16,777 instead of about 16,600, because of per-neuron β and V_th.                                                                                     | Accepted: the float16 size of 32.8 KB stays within the ≈ 48 KB profile target.                                                                                                                           |

# 9. Next steps: Milestone 2

Milestone 2 is a toy end-to-end run on synthetic data: frozen dummy backbone → adapter → training loop → metrics. The planned steps are:

1.  Generate a synthetic three-class dataset whose classes differ in spike statistics, so a working adapter can be shown to learn.

2.  Write a training loop that optimises only the adapter's parameters, using the backbone and fixtures from Milestone 1.

3.  Choose the loss function and resolve the V_th constraint and the silent-output tie-break (Section 8).

4.  Report macro-F1 and accuracy through the shared evaluation.metrics.classification_metrics function.

5.  Add tests showing that the loss decreases and that the backbone stays frozen throughout training.

The label-free calibration protocol for Milestone 4 should also be confirmed with the supervisor and recorded in docs/decision_log.md.

# 10. How to reproduce

From the repository root, on the Personalized-Adaptive-Layer branch:

> python3 -m venv .venv
>
> source .venv/bin/activate
>
> pip install -r requirements.txt
>
> pip install -e .
>
> pytest tests/c3 \# Component 3 only: 27 passed
>
> pytest \# whole project: 42 passed

Suggested commit message for this milestone:

> c3: implement PersonalSNNAdapter (snnTorch LIF head, per-neuron β/V_th) + tests

# References

\[1\] W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang and Y. Tian, "Incorporating learnable membrane time constant to enhance learning of spiking neural networks," in *Proc. IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021, pp. 2661–2671.

\[2\] E. O. Neftci, H. Mostafa and F. Zenke, "Surrogate gradient learning in spiking neural networks," *IEEE Signal Processing Magazine*, vol. 36, no. 6, pp. 51–63, 2019.

\[3\] J. K. Eshraghian, M. Ward, E. O. Neftci, X. Wang, G. Lenz, G. Dwivedi, M. Bennamoun, D. S. Jeong and W. D. Lu, "Training spiking neural networks using lessons from deep learning," *Proceedings of the IEEE*, vol. 111, no. 9, pp. 1016–1054, 2023.

\[4\] H. Cai et al., "A multi-modal open dataset for mental-disorder analysis," *Scientific Data*, vol. 9, art. 178, 2022.

