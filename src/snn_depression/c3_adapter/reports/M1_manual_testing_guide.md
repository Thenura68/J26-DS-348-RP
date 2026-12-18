J26-DS-348 · SLIIT IT4010 Research Project

**Personalized SNN Adapter Layer**

Milestone 1 — Manual Testing Guide

*Step-by-step procedure to re-test PersonalSNNAdapter by hand*

| **Test record**                                   | **Fill in**                                           |
|---------------------------------------------------|-------------------------------------------------------|
| Tester                                            |                                                       |
| Date                                              |                                                       |
| Machine / OS                                      |                                                       |
| Python / PyTorch / snnTorch versions (from MT-01) |                                                       |
| Commit tested (git rev-parse --short HEAD)        |                                                       |
| Overall result                                    | ☐ All checks passed ☐ Some checks failed (see Part D) |

Author of the guide: Jayarathna P.D.T.M (IT23241596) · Component 3 · Branch Personalized-Adaptive-Layer · 12 October 2026

**Contents**

[1. About this guide](#about-this-guide)

> [1.1 What you will test](#what-you-will-test)
>
> [1.2 How the guide is organised](#how-the-guide-is-organised)
>
> [1.3 Which values must match exactly](#which-values-must-match-exactly)
>
> [1.4 Code under test](#code-under-test)

[2. Before you start](#before-you-start)

[3. Part A — Running the automated tests by hand](#part-a-running-the-automated-tests-by-hand)

> [A1. Run the Milestone 1 test file](#a1.-run-the-milestone-1-test-file)
>
> [A2. See the name of every test](#a2.-see-the-name-of-every-test)
>
> [A3. Run a single test](#a3.-run-a-single-test)
>
> [A4. Run tests by keyword](#a4.-run-tests-by-keyword)
>
> [A5. Run the whole component and the whole project](#a5.-run-the-whole-component-and-the-whole-project)
>
> [A6. Useful options when something fails](#a6.-useful-options-when-something-fails)

[4. Part B — Hand checks in the Python prompt](#part-b-hand-checks-in-the-python-prompt)

> [4.1 How to run the checks](#how-to-run-the-checks)
>
> [MT-00 Session setup (imports)](#mt-00-session-setup-imports)
>
> [MT-01 Environment versions](#mt-01-environment-versions)
>
> [MT-02 Build the adapter and inspect its layers](#mt-02-build-the-adapter-and-inspect-its-layers)
>
> [MT-03 Output shapes for any batch size and time length](#mt-03-output-shapes-for-any-batch-size-and-time-length)
>
> [MT-04 Outputs satisfy the interface contract](#mt-04-outputs-satisfy-the-interface-contract)
>
> [MT-05 Spike record is binary and counts are its time sum](#mt-05-spike-record-is-binary-and-counts-are-its-time-sum)
>
> [MT-06 Accepts spikes, rates and membrane-like values](#mt-06-accepts-spikes-rates-and-membrane-like-values)
>
> [MT-07 Bad inputs are rejected with ContractError](#mt-07-bad-inputs-are-rejected-with-contracterror)
>
> [MT-08 Constructor rejects contract-breaking settings](#mt-08-constructor-rejects-contract-breaking-settings)
>
> [MT-09 Parameter count and per-neuron beta / V_th](#mt-09-parameter-count-and-per-neuron-beta-v_th)
>
> [MT-10 Beta and V_th become fixed buffers when learning is off](#mt-10-beta-and-v_th-become-fixed-buffers-when-learning-is-off)
>
> [MT-11 Membrane potential is not saved in the weights](#mt-11-membrane-potential-is-not-saved-in-the-weights)
>
> [MT-12 Gradients reach every adapter parameter and no backbone parameter](#mt-12-gradients-reach-every-adapter-parameter-and-no-backbone-parameter)
>
> [MT-13 An optimiser step changes the adapter but not the frozen backbone](#mt-13-an-optimiser-step-changes-the-adapter-but-not-the-frozen-backbone)
>
> [MT-14 The same input gives the same output twice](#mt-14-the-same-input-gives-the-same-output-twice)
>
> [MT-15 Samples in a batch do not affect each other](#mt-15-samples-in-a-batch-do-not-affect-each-other)
>
> [MT-16 Building from configs/c3_adapter.yaml](#mt-16-building-from-configsc3_adapter.yaml)
>
> [MT-17 Trainable ratio below 5% with a large enough backbone](#mt-17-trainable-ratio-below-5-with-a-large-enough-backbone)
>
> [MT-18 Extra: gradient check repeated over 20 seeds](#mt-18-extra-gradient-check-repeated-over-20-seeds)

[5. Part C — Deliberate-bug checks](#part-c-deliberate-bug-checks)

> [5.1 Safety first: back up adapter.py](#safety-first-back-up-adapter.py)
>
> [Bug 1: remove the input check](#bug-1-remove-the-input-check)
>
> [Bug 2: return time-first output](#bug-2-return-time-first-output)
>
> [Bug 3: one β per layer instead of per neuron](#bug-3-one-β-per-layer-instead-of-per-neuron)

[6. Part D — Test record sheet](#part-d-test-record-sheet)

[7. Troubleshooting](#troubleshooting)

*If the contents list is empty, right-click it in Word and choose Update Field.*

# 1. About this guide

This guide lets you repeat the Milestone 1 testing of PersonalSNNAdapter yourself, step by step, and record the result of every check. Every command and every expected output in it was run and copied from a real session, so what you see should match what you get.

## 1.1 What you will test

Milestone 1 is complete when four things hold. Every check in this guide supports at least one of them:

| **\#** | **Acceptance criterion**                                                                              | **Checked by**                                  |
|--------|-------------------------------------------------------------------------------------------------------|-------------------------------------------------|
| 1      | Output shapes are correct for any batch size B and any number of time steps T′                        | MT-03, MT-05                                    |
| 2      | Inputs and outputs satisfy the interface contract; bad inputs fail loudly                             | MT-04, MT-06, MT-07, MT-08                      |
| 3      | Gradients reach only the adapter's parameters                                                         | MT-12, MT-18                                    |
| 4      | The frozen backbone is left untouched by training                                                     | MT-13                                           |
| \+     | Supporting properties: parameter count, saved weights, no state leaks, configuration, trainable ratio | MT-09, MT-10, MT-11, MT-14, MT-15, MT-16, MT-17 |

## 1.2 How the guide is organised

| **Part** | **What you do**                                                                               | **Time (approx.)** |
|----------|-----------------------------------------------------------------------------------------------|--------------------|
| Part A   | Run the automated test suite by hand and read its output                                      | 10 min             |
| Part B   | Run 19 hand checks (MT-00 to MT-18) in the Python prompt and compare with the expected output | 30–40 min          |
| Part C   | Plant three deliberate bugs and confirm the tests catch each one                              | 15 min             |
| Part D   | Fill in the record sheet                                                                      | 5 min              |

## 1.3 Which values must match exactly

- **Must match exactly:** shapes, True/False results, the parameter counts (16,777 and 16,643), the error messages, the list of saved entries, the trainable ratio (0.0483), and "0 of 20" in MT-18.

- **May differ slightly on another machine or library version:** individual spike counts (MT-05), gradient magnitudes (MT-12) and the membrane-like input range (MT-06). These depend on the exact random numbers and floating-point arithmetic. A check still passes if its pass criteria hold.

## 1.4 Code under test

Milestone 1 was committed as bddd684. Since then the working copy has gained Milestone 2 additions (decide(), predict(), constrain_parameters() and a threshold_min setting). These do not change any Milestone 1 behaviour, and tests/c3/test_adapter.py is unchanged since that commit, so this guide tests the current code. One visible difference: MT-16 prints a threshold_min entry in the configuration, which was added in Milestone 2.

# 2. Before you start

Open the **Terminal** app (or the terminal inside VS Code) and run these steps once.

1.  **Go to the project folder.**

> cd ~/Documents/J26-DS-348-RP

2.  **Activate the virtual environment.** Your prompt should then start with (.venv).

> source .venv/bin/activate

3.  **Check you are on the Component 3 branch.** Expected output: Personalized-Adaptive-Layer.

> git branch --show-current

4.  **Only if this is a fresh copy of the project**, install the dependencies and the package. Skip this if you have already done it.

> pip install -r requirements.txt
>
> pip install -e .

5.  **Confirm the package imports.** Expected output: ok.

> python -c "import snn_depression.c3_adapter; print('ok')"

# 3. Part A — Running the automated tests by hand

The 27 Milestone 1 tests live in tests/c3/test_adapter.py. Run every command from the project folder with the virtual environment active.

## A1. Run the Milestone 1 test file

> pytest tests/c3/test_adapter.py

**Expected:** one dot per test, then the summary line. The time may differ.

> ........................... \[100%\]
>
> 27 passed in 1.07s

**Pass if** the summary says 27 passed and nothing failed. A failure prints F instead of a dot and a FAILED line at the end.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## A2. See the name of every test

The project's pyproject.toml already adds -q (quiet) to every run, so -v alone only cancels it and you still see dots. Use -vv:

> pytest tests/c3/test_adapter.py -vv

**Expected:** 27 lines ending in PASSED, for example:

> tests/c3/test_adapter.py::test_output_shapes_for_any_time_length\[1-1\] PASSED \[ 3%\]
>
> tests/c3/test_adapter.py::test_output_shapes_for_any_time_length\[4-7\] PASSED \[ 7%\]
>
> ...
>
> tests/c3/test_adapter.py::test_trainable_ratio_below_target_with_large_enough_backbone PASSED \[100%\]
>
> ============================== 27 passed in 0.92s ==============================

Text in square brackets is a parameter ID: one test function run with different inputs. That is why 17 test functions give 27 test cases.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## A3. Run a single test

Give the file, :: and the test name. Put it in quotes so the terminal does not misread the square brackets.

> pytest "tests/c3/test_adapter.py::test_output_satisfies_contract" -vv
>
> pytest "tests/c3/test_adapter.py::test_output_shapes_for_any_time_length\[4-7\]" -vv

**Expected:** 1 passed for each.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## A4. Run tests by keyword

-k selects tests whose names contain the words given. For the two gradient and frozen-backbone tests:

> pytest tests/c3/test_adapter.py -k "gradient or frozen" -vv

**Expected:** 2 passed, 25 deselected.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## A5. Run the whole component and the whole project

> pytest tests/c3
>
> pytest

**Expected:** 54 passed for tests/c3 and 69 passed for the whole project. These totals include the Milestone 2 tests and the shared tests, so they are larger than 27.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## A6. Useful options when something fails

| **Option**    | **What it does**                                       |
|---------------|--------------------------------------------------------|
| -x            | Stop at the first failure                              |
| --tb=short    | Shorter error reports                                  |
| -l            | Show the values of local variables in the error report |
| --durations=5 | List the 5 slowest tests                               |
| --lf          | Re-run only the tests that failed last time            |

A failure report shows the failing assert line and the values involved. For example, if the adapter returned time-first output (Part C, bug 2), you would see:

> assert counts.shape == (batch, N_CLASSES)
>
> E assert torch.Size(\[7, 3\]) == (4, 3)
>
> E At index 0 diff: 7 != 4

Read it as: the test expected counts of shape (4, 3), one row per window, but got (7, 3), one row per time step.

# 4. Part B — Hand checks in the Python prompt

## 4.1 How to run the checks

1.  From the project folder with the virtual environment active, start Python by typing python. The prompt changes to \>\>\>.

2.  Run the checks **in order**, starting with MT-00 and MT-02. Later checks use names created earlier: adapter (MT-02) and DummyBackbone (MT-12).

3.  Copy one code block, paste it at the \>\>\> prompt and press Enter. After a block that ends with an indented loop or try, press Enter once more on an empty line so it runs.

4.  Compare what is printed with **Expected output**, then tick Pass or Fail using the **Pass if** criteria.

5.  When finished, type exit().

If you close Python half-way, start again from MT-00 and MT-02 so that adapter is rebuilt with the same seed.

## MT-00 Session setup (imports)

**Purpose:** Load everything the later checks use.

**Automated equivalent:** —

**Code to paste:**

> import torch
>
> from snn_depression.c3_adapter import PersonalSNNAdapter
>
> from snn_depression.common.contracts import ContractError, FeatureBackbone, check_adapter_output
>
> from snn_depression.common.config import load_config
>
> from snn_depression.evaluation.profiling import count_parameters, trainable_ratio
>
> print("imports OK")

**Expected output:**

> imports OK

**Pass if:**

- imports OK is printed and no error appears.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-01 Environment versions

**Purpose:** Record the exact library versions for the test record.

**Automated equivalent:** —

**Code to paste:**

> import sys, snntorch
>
> print(sys.version.split()\[0\], torch.\_\_version\_\_, snntorch.\_\_version\_\_)

**Expected output:**

> 3.10.11 2.14.1 1.0.0

**Pass if:**

- Three version numbers are printed. Write them on the title page. Results in this guide were produced with 3.10.11 / 2.14.1 / 1.0.0.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-02 Build the adapter and inspect its layers

**Purpose:** Build an adapter with the default settings and see its four layers.

**Automated equivalent:** All tests (fixture adapter)

**Code to paste:**

> \_ = torch.manual_seed(0)
>
> adapter = PersonalSNNAdapter()
>
> print(adapter)

**Expected output:**

> PersonalSNNAdapter(
>
> (fc1): Linear(in_features=256, out_features=64, bias=True)
>
> (lif1): Leaky()
>
> (fc2): Linear(in_features=64, out_features=3, bias=True)
>
> (lif2): Leaky()
>
> )

**Pass if:**

- Exactly four layers: fc1 Linear 256→64, lif1 Leaky, fc2 Linear 64→3, lif2 Leaky.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-03 Output shapes for any batch size and time length

**Purpose:** The adapter must accept any batch size B and any number of time steps T′, including T′ = 1.

**Automated equivalent:** test_output_shapes_for_any_time_length

**Code to paste:**

> for B, T in \[(1, 1), (4, 7), (8, 50), (2, 200)\]:
>
> counts, record = adapter(torch.rand(B, T, 256))
>
> print(B, T, tuple(counts.shape), tuple(record.shape))

**Expected output:**

> 1 1 (1, 3) (1, 1, 3)
>
> 4 7 (4, 3) (4, 7, 3)
>
> 8 50 (8, 3) (8, 50, 3)
>
> 2 200 (2, 3) (2, 200, 3)

**Pass if:**

- For each row, counts have shape (B, 3) and the record has shape (B, T′, 3).

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-04 Outputs satisfy the interface contract

**Purpose:** Outputs must pass the shared contract check and be float32.

**Automated equivalent:** test_output_satisfies_contract

**Code to paste:**

> \_ = torch.manual_seed(1)
>
> counts, record = adapter(torch.rand(4, 30, 256))
>
> check_adapter_output(counts, record)
>
> print("contract check passed;", counts.dtype, record.dtype)

**Expected output:**

> contract check passed; torch.float32 torch.float32

**Pass if:**

- contract check passed is printed, followed by torch.float32 torch.float32.

- No ContractError appears.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-05 Spike record is binary and counts are its time sum

**Purpose:** The spike record holds only 0s and 1s, and the counts are exactly the record summed over time.

**Automated equivalent:** test_record_is_binary_and_counts_are_its_time_sum

**Code to paste:**

> \_ = torch.manual_seed(2)
>
> counts, record = adapter(torch.rand(4, 40, 256) \* 3)
>
> print("values in record:", record.unique().tolist())
>
> print("counts == record summed over time:", torch.equal(counts, record.sum(dim=1)))
>
> print("0 \<= counts \<= 40:", bool((counts \>= 0).all() and (counts \<= 40).all()))
>
> print(counts)

**Expected output:**

> values in record: \[0.0, 1.0\]
>
> counts == record summed over time: True
>
> 0 \<= counts \<= 40: True
>
> tensor(\[\[ 2., 0., 24.\],
>
> \[ 4., 0., 24.\],
>
> \[ 4., 0., 25.\],
>
> \[ 2., 0., 25.\]\], grad_fn=\<SumBackward1\>)

**Pass if:**

- Record values are exactly \[0.0, 1.0\] (or a subset).

- Both checks print True.

- The count values themselves may differ on another machine.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-06 Accepts spikes, rates and membrane-like values

**Purpose:** The contract allows spikes, firing rates or membrane values (which can be negative and large). All three must work.

**Automated equivalent:** test_accepts_spikes_rates_and_membrane_values

**Code to paste:**

> \_ = torch.manual_seed(3)
>
> inputs = {
>
> "spikes": (torch.rand(4, 30, 256) \< 0.2).float(),
>
> "rates": torch.rand(4, 30, 256),
>
> "membrane": torch.randn(4, 30, 256) \* 5.0,
>
> }
>
> for name, x in inputs.items():
>
> counts, record = adapter(x)
>
> check_adapter_output(counts, record)
>
> lo, hi = x.min().item(), x.max().item()
>
> print(f"{name:9s} input \[{lo:6.2f}, {hi:5.2f}\] record values {record.unique().tolist()} OK")

**Expected output:**

> spikes input \[ 0.00, 1.00\] record values \[0.0, 1.0\] OK
>
> rates input \[ 0.00, 1.00\] record values \[0.0, 1.0\] OK
>
> membrane input \[-22.25, 23.89\] record values \[0.0, 1.0\] OK

**Pass if:**

- Three lines ending in OK, with record values only 0.0 and 1.0.

- The membrane input range includes negative numbers.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-07 Bad inputs are rejected with ContractError

**Purpose:** Every kind of bad input must be rejected with a clear ContractError, not a confusing crash later.

**Automated equivalent:** test_bad_input_raises_contract_error, test_nan_input_raises_contract_error

**Code to paste:**

> bad = {
>
> "dim128": torch.rand(4, 30, 128),
>
> "2d": torch.rand(4, 256),
>
> "empty_time": torch.rand(4, 0, 256),
>
> "float64": torch.rand(4, 30, 256, dtype=torch.float64),
>
> }
>
> nan_x = torch.rand(2, 10, 256)
>
> nan_x\[1, 3, 7\] = float("nan")
>
> bad\["nan"\] = nan_x
>
> for name, x in bad.items():
>
> try:
>
> adapter(x)
>
> print(f"{name:10s} NOT rejected \<-- FAIL")
>
> except ContractError as e:
>
> print(f"{name:10s} rejected: {e}")

**Expected output:**

> dim128 rejected: features: last dim must be 256, got 128
>
> 2d rejected: features: expected 3 dims, got shape (4, 256)
>
> empty_time rejected: features: need at least one time step (T' ≥ 1)
>
> float64 rejected: features: expected float32, got torch.float64
>
> nan rejected: features: contains NaN or Inf

**Pass if:**

- Five lines, each saying rejected: with the message shown.

- No line says NOT rejected.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-08 Constructor rejects contract-breaking settings

**Purpose:** Settings that would break the contract must be refused when the adapter is built.

**Automated equivalent:** test_constructor_rejects_contract_breaking_sizes

**Code to paste:**

> for kwargs in \[{"in_features": 128}, {"n_classes": 2}, {"surrogate_name": "foo"}\]:
>
> try:
>
> PersonalSNNAdapter(\*\*kwargs)
>
> print(kwargs, "NOT rejected \<-- FAIL")
>
> except ValueError as e:
>
> print(kwargs, "rejected:", e)

**Expected output:**

> {'in_features': 128} rejected: in_features must be 256 (interface contract), got 128
>
> {'n_classes': 2} rejected: n_classes must be 3 (interface contract), got 2
>
> {'surrogate_name': 'foo'} rejected: unknown surrogate 'foo'; supported: \['atan'\]

**Pass if:**

- Three lines saying rejected: with the messages shown.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-09 Parameter count and per-neuron beta / V_th

**Purpose:** Confirm the parameter budget and that β and V_th are per-neuron (64 hidden + 3 output).

**Automated equivalent:** test_parameter_count_with_per_neuron_beta_and_threshold

**Code to paste:**

> for name, p in adapter.named_parameters():
>
> print(f"{name:16s} {str(tuple(p.shape)):10s} {p.numel():6d}")
>
> print("total:", count_parameters(adapter))

**Expected output:**

> fc1.weight (64, 256) 16384
>
> fc1.bias (64,) 64
>
> lif1.threshold (64,) 64
>
> lif1.beta (64,) 64
>
> fc2.weight (3, 64) 192
>
> fc2.bias (3,) 3
>
> lif2.threshold (3,) 3
>
> lif2.beta (3,) 3
>
> total: 16777

**Pass if:**

- Eight rows with the shapes shown; lif1.beta and lif1.threshold have shape (64,), lif2.\* have shape (3,).

- total: 16777.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-10 Beta and V_th become fixed buffers when learning is off

**Purpose:** With learning switched off, β and V_th stop being trainable but are still saved.

**Automated equivalent:** test_beta_and_threshold_are_buffers_when_not_learnable

**Code to paste:**

> fixed = PersonalSNNAdapter(learn_beta=False, learn_threshold=False)
>
> print("parameters:", count_parameters(fixed))
>
> print("learnable:", \[n for n, \_ in fixed.named_parameters()\])
>
> print("still saved:", "lif1.beta" in fixed.state_dict(), "lif1.threshold" in fixed.state_dict())

**Expected output:**

> parameters: 16643
>
> learnable: \['fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias'\]
>
> still saved: True True

**Pass if:**

- parameters: 16643.

- Only the four fc entries are learnable.

- still saved: True True.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-11 Membrane potential is not saved in the weights

**Purpose:** The membrane potential is state, not a learned value, so it must never appear in the saved weights (patient profile).

**Automated equivalent:** test_membrane_state_is_not_saved_in_state_dict

**Code to paste:**

> \_ = adapter(torch.rand(5, 10, 256))
>
> print(list(adapter.state_dict().keys()))
>
> print("any membrane entry saved:", any(k.endswith("mem") for k in adapter.state_dict()))

**Expected output:**

> \['fc1.weight', 'fc1.bias', 'lif1.threshold', 'lif1.beta', 'lif1.graded_spikes_factor', 'lif1.reset_mechanism_val', 'fc2.weight', 'fc2.bias', 'lif2.threshold', 'lif2.beta', 'lif2.graded_spikes_factor', 'lif2.reset_mechanism_val'\]
>
> any membrane entry saved: False

**Pass if:**

- The key list contains no entry ending in mem.

- any membrane entry saved: False.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-12 Gradients reach every adapter parameter and no backbone parameter

**Purpose:** Train through a frozen stand-in backbone: every adapter parameter must receive a gradient, and no backbone parameter may. This block also defines DummyBackbone, which MT-13, MT-17 and MT-18 use.

**Automated equivalent:** test_gradients_reach_every_adapter_parameter_and_no_backbone_parameter

**Code to paste:**

> class DummyBackbone(FeatureBackbone):
>
> def \_\_init\_\_(self, n_input_channels=16):
>
> super().\_\_init\_\_()
>
> self.proj = torch.nn.Linear(n_input_channels, 256)
>
> def extract(self, spikes):
>
> return torch.sigmoid(self.proj(spikes))
>
> \_ = torch.manual_seed(42)
>
> grad_adapter = PersonalSNNAdapter()
>
> backbone = DummyBackbone(16).freeze()
>
> spikes = (torch.rand(4, 50, 16) \< 0.3).float()
>
> counts, \_ = grad_adapter(backbone(spikes))
>
> loss = torch.nn.functional.cross_entropy(counts, torch.tensor(\[0, 1, 2, 1\]))
>
> loss.backward()
>
> for name, p in grad_adapter.named_parameters():
>
> print(f"adapter {name:15s} sum\|grad\| = {p.grad.abs().sum().item():.4f}")
>
> for name, p in backbone.named_parameters():
>
> print(f"backbone {name:15s} requires_grad={p.requires_grad} grad={p.grad}")

**Expected output:**

> adapter fc1.weight sum\|grad\| = 30192.0625
>
> adapter fc1.bias sum\|grad\| = 236.9114
>
> adapter lif1.threshold sum\|grad\| = 59.6014
>
> adapter lif1.beta sum\|grad\| = 157.5721
>
> adapter fc2.weight sum\|grad\| = 132.4378
>
> adapter fc2.bias sum\|grad\| = 27.1856
>
> adapter lif2.threshold sum\|grad\| = 3.1073
>
> adapter lif2.beta sum\|grad\| = 13.0422
>
> backbone proj.weight requires_grad=False grad=None
>
> backbone proj.bias requires_grad=False grad=None

**Pass if:**

- All eight adapter lines show a sum greater than 0 (exact values may differ).

- Both backbone lines show requires_grad=False grad=None.

**Optional — what a failure looks like.** Repeat the block but build the backbone without .freeze() (backbone = DummyBackbone(16)). The backbone lines then show requires_grad=True and a non-zero gradient (on the reference machine: proj.weight 361.3394, proj.bias 88.3613). That is exactly what the automated test would flag.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-13 An optimiser step changes the adapter but not the frozen backbone

**Purpose:** Even if the optimiser is (wrongly) given the backbone's parameters too, freezing must protect them.

**Automated equivalent:** test_optimiser_step_changes_adapter_but_not_frozen_backbone

**Code to paste:**

> import itertools
>
> \_ = torch.manual_seed(42)
>
> step_adapter = PersonalSNNAdapter()
>
> backbone = DummyBackbone(16).freeze()
>
> bb_before = {k: v.clone() for k, v in backbone.state_dict().items()}
>
> ad_before = {k: v.clone() for k, v in step_adapter.state_dict().items()}
>
> all_params = itertools.chain(backbone.parameters(), step_adapter.parameters())
>
> opt = torch.optim.Adam(all_params, lr=1e-2)
>
> opt.zero_grad()
>
> counts, \_ = step_adapter(backbone((torch.rand(4, 50, 16) \< 0.3).float()))
>
> torch.nn.functional.cross_entropy(counts, torch.tensor(\[0, 1, 2, 1\])).backward()
>
> opt.step()
>
> print("backbone in training mode:", backbone.training)
>
> same = all(torch.equal(v, bb_before\[k\]) for k, v in backbone.state_dict().items())
>
> print("backbone bit-identical:", same)
>
> changed = \[k for k, v in step_adapter.state_dict().items() if not torch.equal(v, ad_before\[k\])\]
>
> print("adapter entries changed:", changed)

**Expected output:**

> backbone in training mode: False
>
> backbone bit-identical: True
>
> adapter entries changed: \['fc1.weight', 'fc1.bias', 'lif1.threshold', 'lif1.beta', 'fc2.weight', 'fc2.bias', 'lif2.threshold', 'lif2.beta'\]

**Pass if:**

- backbone in training mode: False.

- backbone bit-identical: True.

- The changed list contains all eight adapter entries.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-14 The same input gives the same output twice

**Purpose:** Membranes reset on every call, so the same input must give exactly the same output twice.

**Automated equivalent:** test_repeated_calls_give_identical_output

**Code to paste:**

> \_ = torch.manual_seed(5)
>
> x = torch.rand(4, 30, 256) \* 2
>
> c1, r1 = adapter(x)
>
> c2, r2 = adapter(x)
>
> print("records identical:", torch.equal(r1, r2), " counts identical:", torch.equal(c1, c2))

**Expected output:**

> records identical: True counts identical: True

**Pass if:**

- records identical: True counts identical: True.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-15 Samples in a batch do not affect each other

**Purpose:** One window's result must not depend on the other windows in the same batch.

**Automated equivalent:** test_samples_in_a_batch_do_not_affect_each_other

**Code to paste:**

> \_ = torch.manual_seed(6)
>
> shared = torch.rand(1, 30, 256) \* 2
>
> \_, rec_a = adapter(torch.cat(\[shared, torch.rand(3, 30, 256) \* 2\]))
>
> \_, rec_b = adapter(torch.cat(\[shared, torch.randn(3, 30, 256) \* 5\]))
>
> print("sample 0 identical in both batches:", torch.equal(rec_a\[0\], rec_b\[0\]))
>
> print("other samples identical (expected False):", torch.equal(rec_a\[1:\], rec_b\[1:\]))

**Expected output:**

> sample 0 identical in both batches: True
>
> other samples identical (expected False): False

**Pass if:**

- First line True; second line False (the other samples really were different).

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-16 Building from configs/c3_adapter.yaml

**Purpose:** The adapter can be built from configs/c3_adapter.yaml, and an unsupported neuron type is refused.

**Automated equivalent:** test_from_config_reads_yaml_values, test_from_config_rejects_unsupported_neuron

**Code to paste:**

> cfg = load_config("c3_adapter")
>
> print(cfg\["adapter"\])
>
> cfg_adapter = PersonalSNNAdapter.from_config(cfg)
>
> print("hidden:", cfg_adapter.hidden_features)
>
> print("first betas:", cfg_adapter.lif1.beta\[:3\].tolist())
>
> print("output V_th:", cfg_adapter.lif2.threshold.tolist())
>
> print("parameters:", count_parameters(cfg_adapter))
>
> cfg\["adapter"\]\["neuron"\] = "izhikevich"
>
> try:
>
> PersonalSNNAdapter.from_config(cfg)
>
> except ValueError as e:
>
> print("rejected:", e)

**Expected output:**

> {'in_features': 256, 'hidden_features': 64, 'n_classes': 3, 'neuron': 'lif', 'beta_init': 0.9, 'threshold_init': 1.0, 'learn_beta': True, 'learn_threshold': True, 'surrogate': 'atan', 'threshold_min': 0.1}
>
> hidden: 64
>
> first betas: \[0.8999999761581421, 0.8999999761581421, 0.8999999761581421\]
>
> output V_th: \[1.0, 1.0, 1.0\]
>
> parameters: 16777
>
> rejected: only neuron: lif is supported, got 'izhikevich'

**Pass if:**

- hidden 64, betas 0.9 (printed as 0.8999999761581421 because of float32), output V_th all 1.0.

- parameters: 16777.

- The last line says rejected:.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-17 Trainable ratio below 5% with a large enough backbone

**Purpose:** With a backbone of about 330k parameters, the adapter is under 5% of the total.

**Automated equivalent:** test_trainable_ratio_below_target_with_large_enough_backbone

**Code to paste:**

> big_backbone = DummyBackbone(1290)
>
> ratio = trainable_ratio(adapter, big_backbone)
>
> print("backbone parameters:", count_parameters(big_backbone))
>
> print("trainable ratio:", round(ratio, 4), " below 0.05:", ratio \< 0.05)

**Expected output:**

> backbone parameters: 330496
>
> trainable ratio: 0.0483 below 0.05: True

**Pass if:**

- backbone parameters: 330496.

- trainable ratio: 0.0483 below 0.05: True.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## MT-18 Extra: gradient check repeated over 20 seeds

**Purpose:** Some gradients (fc2.weight) exist only if hidden neurons spike. Repeating MT-12 over 20 seeds shows the result does not depend on one lucky seed. This is an extra check, not one of the 27 automated tests.

**Automated equivalent:** — (extra check)

**Code to paste:**

> failures = 0
>
> for seed in range(20):
>
> \_ = torch.manual_seed(seed)
>
> a = PersonalSNNAdapter()
>
> b = DummyBackbone(16).freeze()
>
> counts, \_ = a(b((torch.rand(4, 50, 16) \< 0.3).float()))
>
> torch.nn.functional.cross_entropy(counts, torch.tensor(\[0, 1, 2, 1\])).backward()
>
> zero = \[n for n, p in a.named_parameters() if p.grad is None or p.grad.abs().sum() == 0\]
>
> if zero:
>
> failures += 1
>
> print("seed", seed, "zero gradient in", zero)
>
> print("seeds with a zero-gradient parameter:", failures, "of 20")

**Expected output:**

> seeds with a zero-gradient parameter: 0 of 20

**Pass if:**

- seeds with a zero-gradient parameter: 0 of 20.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

# 5. Part C — Deliberate-bug checks

A test that never fails proves little. Here you plant a known bug, confirm the tests catch it, then undo it. This shows the tests really guard the properties they claim to.

## 5.1 Safety first: back up adapter.py

**Important:** adapter.py also contains the Milestone 2 work, which is not committed yet. Do **not** use git checkout or git restore on it to undo a bug, or you will lose that work. Instead, take a copy before each bug and restore it afterwards:

> cp src/snn_depression/c3_adapter/adapter.py /tmp/adapter_backup.py \# before editing
>
> cp /tmp/adapter_backup.py src/snn_depression/c3_adapter/adapter.py \# to undo the bug

After undoing each bug, run pytest tests/c3/test_adapter.py and confirm 27 passed before moving on.

## Bug 1: remove the input check

In adapter.py, find the method \_simulate and delete this line:

> check_features(features)

Then run pytest tests/c3/test_adapter.py. **Expected summary:** 4 failed, 23 passed. The failing tests are:

> FAILED tests/c3/test_adapter.py::test_bad_input_raises_contract_error\[dim128\]
>
> FAILED tests/c3/test_adapter.py::test_bad_input_raises_contract_error\[2d\]
>
> FAILED tests/c3/test_adapter.py::test_bad_input_raises_contract_error\[float64\]
>
> FAILED tests/c3/test_adapter.py::test_nan_input_raises_contract_error

**What it shows:** without the check, bad input either crashes deep inside PyTorch with an unclear error or, for NaN, passes silently. The empty_time case still passes, because the adapter has its own separate T′ = 0 check.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## Bug 2: return time-first output

In \_simulate, change the last line from dim=1 to dim=0:

> \# before
>
> return torch.stack(out_spikes, dim=1), torch.stack(out_mems, dim=1)
>
> \# after (bug)
>
> return torch.stack(out_spikes, dim=0), torch.stack(out_mems, dim=0)

**Expected summary:** 5 failed, 22 passed. The failing tests are:

> FAILED tests/c3/test_adapter.py::test_output_shapes_for_any_time_length\[4-7\]
>
> FAILED tests/c3/test_adapter.py::test_output_shapes_for_any_time_length\[8-50\]
>
> FAILED tests/c3/test_adapter.py::test_output_shapes_for_any_time_length\[2-200\]
>
> FAILED tests/c3/test_adapter.py::test_gradients_reach_every_adapter_parameter_and_no_backbone_parameter
>
> FAILED tests/c3/test_adapter.py::test_optimiser_step_changes_adapter_but_not_frozen_backbone

**What it shows:** this bug breaks the batch-first contract. Notably, the shared contract check alone does **not** catch it: with a time-first record \[T′, B, 3\], the counts become \[T′, 3\], and both tensors still have matching first dimensions and 3 classes. The explicit shape tests catch it. The \[1-1\] case passes because B and T′ are both 1, so the swap is invisible there.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

## Bug 3: one β per layer instead of per neuron

In \_\_init\_\_, inside the lif1 definition, change the β line:

> \# before
>
> beta=torch.full((hidden_features,), beta_init),
>
> \# after (bug)
>
> beta=torch.tensor(beta_init),

**Expected summary:** 2 failed, 25 passed. The failing tests are:

> FAILED tests/c3/test_adapter.py::test_parameter_count_with_per_neuron_beta_and_threshold
>
> FAILED tests/c3/test_adapter.py::test_from_config_reads_yaml_values

**What it shows:** the per-neuron design decision is guarded. The adapter still runs, so only the parameter-count checks notice that 63 values have gone missing.

Result: ☐ Pass ☐ Fail Notes: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

# 6. Part D — Test record sheet

Copy each result here. A milestone re-test passes when every row passes.

| **ID** | **Check**                                                         | **Pass criterion (short)**                    | **Pass / Fail** | **Notes** |
|--------|-------------------------------------------------------------------|-----------------------------------------------|-----------------|-----------|
| A1     | Run test_adapter.py                                               | 27 passed                                     |                 |           |
| A2     | List tests with -vv                                               | 27 PASSED lines                               |                 |           |
| A3     | Run a single test                                                 | 1 passed (each)                               |                 |           |
| A4     | Select by keyword                                                 | 2 passed, 25 deselected                       |                 |           |
| A5     | Component and project                                             | 54 passed; 69 passed                          |                 |           |
| MT-00  | Session setup (imports)                                           | imports OK                                    |                 |           |
| MT-01  | Environment versions                                              | versions recorded                             |                 |           |
| MT-02  | Build the adapter and inspect its layers                          | 4 layers: fc1, lif1, fc2, lif2                |                 |           |
| MT-03  | Output shapes for any batch size and time length                  | (B, 3) and (B, T', 3) for all 4 rows          |                 |           |
| MT-04  | Outputs satisfy the interface contract                            | contract passed; float32 twice                |                 |           |
| MT-05  | Spike record is binary and counts are its time sum                | record only 0/1; True; True                   |                 |           |
| MT-06  | Accepts spikes, rates and membrane-like values                    | 3 lines OK; record only 0/1                   |                 |           |
| MT-07  | Bad inputs are rejected with ContractError                        | 5 x rejected; none NOT rejected               |                 |           |
| MT-08  | Constructor rejects contract-breaking settings                    | 3 x rejected                                  |                 |           |
| MT-09  | Parameter count and per-neuron beta / V_th                        | per-neuron shapes; total 16777                |                 |           |
| MT-10  | Beta and V_th become fixed buffers when learning is off           | 16643; only fc learnable; True True           |                 |           |
| MT-11  | Membrane potential is not saved in the weights                    | no mem key; False                             |                 |           |
| MT-12  | Gradients reach every adapter parameter and no backbone parameter | 8 adapter sums \> 0; backbone grad=None       |                 |           |
| MT-13  | An optimiser step changes the adapter but not the frozen backbone | False; True; 8 adapter entries changed        |                 |           |
| MT-14  | The same input gives the same output twice                        | True True                                     |                 |           |
| MT-15  | Samples in a batch do not affect each other                       | True, then False                              |                 |           |
| MT-16  | Building from configs/c3_adapter.yaml                             | 64, 0.9, 1.0; 16777; neuron rejected          |                 |           |
| MT-17  | Trainable ratio below 5% with a large enough backbone             | 330496; 0.0483; True                          |                 |           |
| MT-18  | Extra: gradient check repeated over 20 seeds                      | 0 of 20                                       |                 |           |
| Bug 1  | Remove input check                                                | 4 failed, 23 passed; then restored: 27 passed |                 |           |
| Bug 2  | Time-first output                                                 | 5 failed, 22 passed; then restored: 27 passed |                 |           |
| Bug 3  | Per-layer β                                                       | 2 failed, 25 passed; then restored: 27 passed |                 |           |

Tester signature: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Date: \_\_\_\_\_\_\_\_\_\_\_\_\_\_

# 7. Troubleshooting

| **Problem**                                           | **Cause**                                                                                 | **Fix**                                                                               |
|-------------------------------------------------------|-------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------|
| zsh: command not found: pytest                        | The virtual environment is not active.                                                    | source .venv/bin/activate from the project folder.                                    |
| ModuleNotFoundError: No module named 'snn_depression' | Wrong Python, or the package is not installed.                                            | Activate .venv; if it persists, run pip install -e ..                                 |
| NameError: name 'adapter' is not defined              | MT-02 was skipped or Python was restarted.                                                | Run MT-00 and MT-02 again.                                                            |
| NameError: name 'DummyBackbone' is not defined        | MT-13, MT-17 or MT-18 was run before MT-12.                                               | Run MT-12 first.                                                                      |
| IndentationError or SyntaxError after pasting         | A block was pasted while a previous loop was still open, or a line was split by the copy. | Press Enter on an empty line, then paste the block again. Paste blocks one at a time. |
| Nothing happens after pasting a loop                  | The prompt shows ... and is waiting for the end of the block.                             | Press Enter once more on an empty line.                                               |
| Numbers differ from the guide                         | A different machine or PyTorch/snnTorch version.                                          | Check the pass criteria, not the exact numbers (Section 1.3).                         |
| pytest shows dots but no names with -v                | pyproject.toml adds -q.                                                                   | Use -vv (Part A2).                                                                    |
| Tests fail after Part C                               | A planted bug was not undone.                                                             | Restore from /tmp/adapter_backup.py and re-run (Section 5.1).                         |
