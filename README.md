# Linear response of GPT-2 small to steering

In a recurrent rate circuit, the Jacobian at the operating point predicts the response to a small input. This repository tests whether the same calculation predicts how much a steering vector changes the output of a language model, up to the strength at which the steering takes effect.

## The test

A steering vector for sentiment is added to the residual stream of GPT-2 small at one layer, with strength α in units of the size of the residual stream. The readout is logit(" great") − logit(" terrible") at the last token. The Jacobian gives a linear prediction of the change in the readout, and the steered model gives the measured change. For each item (one prompt at one layer):

- α_lin is the first strength at which prediction and measurement differ by more than 10%;
- α_flip is the first strength at which the readout changes sign;
- the ratio α_lin / α_flip says how far the linear prediction can be trusted. At 1 or more, the prediction was still within 10% when the steer flipped the output.

The ratio does not measure how well steering works.

## Pre-registered result

The prediction and the decision rule were fixed in commit `0557194` before any run. The run was made from commit `6326b1f` on 2026-12-23; its outputs are in `results/pre_registered/`.

| | Predicted | Measured |
|---|---|---|
| Median ratio, 250 items (50 prompts × layers 2, 4, 6, 8, 10) | about 1 (0.8 to 1.2) | 0.49 |
| Median over the 125 items with the largest unsteered readout | | 0.24 |
| Median per layer 2, 4, 6, 8, 10 | lower at early layers | 0.013, 0.20, 0.012, 0.84, 2.42 |

The prediction was wrong. Linear response reaches the flip only for a steer in the last blocks.

## What was found afterwards (post-hoc)

1. **All 12 layers.** Linear response fails at a similar strength at layers 0 to 9, between 1% and 6% of the residual norm. The layers differ in the strength needed to flip the output: 20% to 200% at layers 0 to 6, and 2% to 5% from layer 7 on, where the steering vector becomes aligned with the gradient of the readout.
2. **The MLPs produce the nonlinearity under steering.** With two of the three kinds of module (layer norm, attention, MLP) replaced by their first-order expansion, the MLPs alone account for 88% to 105% of the second-order error at every layer.
3. **A token swap is outside the linear range.** Swapping two names in a sentence changes the residual stream by 33% to 77% at the swapped positions at every layer. The linear prediction of the effect is off by more than 120% at layers 0 to 10 and by 1.6% at layer 11.
4. **For the swap, attention is the part that has to stay nonlinear**, not the MLPs.

Linear response is accurate for changes of up to about a tenth of the residual norm at any layer. Which part of the network limits it beyond that depends on the perturbation.

Limits: one model, one concept, one readout, 50 prompts and 50 swap sentences. GPT-2 small solves the name task for 23 of the 50 sentences.

## Contents

| Path | What it is |
|---|---|
| `math.md` | Definitions, the leading-order estimate, the closed form at the last layer, and all results |
| `scripts/steering_test.py` | The steering test: pre-registered mode, `smoke`, and `all_layers` |
| `scripts/check_last_layer.py` | Check of the closed form at layer 11 against the measured curves |
| `scripts/nonlinearity_split.py` | Steering with one kind of module left nonlinear |
| `scripts/swap_test.py` | The token-swap test |
| `scripts/swap_split.py` | The token swap with one kind of module left nonlinear |
| `results/` | Outputs of each script: one row per item, the curves, and a run log |
| `notebooks/analysis.ipynb` | Plots for the steering test |
| `notebooks/analysis_swap.ipynb` | Plots for the token-swap test |
| `implementation-notes.md` | Dated log of decisions, checks and corrections |

At the run commit `6326b1f` the layout was flat: `steering_test.py` in the top folder, writing to `results/`.

## Running

Python 3.11, torch 2.16, transformers 5.27; the notebooks also need matplotlib, pandas and ipykernel. Everything runs on CPU in float64.

```
python scripts/steering_test.py smoke        # 2 prompts, 1 layer, a few seconds
python scripts/steering_test.py all_layers   # 50 prompts × 12 layers, about 5 minutes
python scripts/check_last_layer.py
python scripts/nonlinearity_split.py         # about 10 minutes
python scripts/swap_test.py                  # about 4 minutes
python scripts/swap_split.py                 # about 11 minutes
```

`python scripts/steering_test.py` without an argument is the pre-registered mode. It requires a clean git tree and overwrites `results/pre_registered/`. The two split scripts read the results of the scripts listed before them. The notebooks read `results/` and do not load the model; open them with `notebooks/` as working folder.
