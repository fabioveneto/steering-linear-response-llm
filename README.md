# Linear response of GPT-2 small to steering

In a recurrent rate circuit, the Jacobian at the operating point predicts the response to a small input. This repository tests whether the same calculation predicts how much a steering vector changes the output of a language model, up to the strength at which the steering takes effect.

**Which part of the network limits the linear prediction depends on the perturbation.** For a steering vector, which adds the same small vector at every position, the MLPs produce 88% to 105% of the second-order error at every layer. For a swap of two tokens, the attention is the part that has to stay nonlinear. No single kind of module can be linearised for both.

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

## Relation to earlier work

What is already known, and how the results here relate to it:

- **Attention is a known failure point of the linear approximation to activation patching.** [Kramár et al. 2024 (AtP*)](https://arxiv.org/abs/2403.00745) show that the gradient misses the effect of queries and keys when the attention softmax is saturated, and repair it by recomputing the softmax. [Edin et al. 2025 (GIM)](https://arxiv.org/abs/2505.17630) modify the backward pass through the softmax for the same reason. Both concern patching between a clean and a corrupted prompt, as the token swap here does. Neither measures how much of the error comes from attention, the MLPs and layer norm.
- **Large patches are approximated badly.** [Nanda 2023](https://www.alignmentforum.org/posts/gtLLBhzQTG6nKTeCZ) reports that attribution patching works for small activations such as head outputs and badly for the whole residual stream, without a number. Here the limit is about a tenth of the residual norm, at each position separately.
- **The error is second order.** [Zhang and Wang 2026](https://arxiv.org/abs/2606.09899) write the error of attribution patching as a Hessian term plus a cubic remainder and correct for it, for patching between prompts. They do not split it by kind of module and do not study steering vectors.
- **Layer norm is not the main source.** [Baroni et al. 2025](https://arxiv.org/abs/2507.02559) remove layer norm from GPT-2 and find no improvement in attribution patching; they attribute the rest to other nonlinearities without saying which. Here layer norm accounts for at most 19% of the second-order error under steering.
- **A steering vector can act through the MLP and leave attention patterns largely intact.** [Sinii et al. 2025](https://arxiv.org/abs/2509.06608) show this for a trained steering vector at the penultimate layer of Qwen2.5-Math-7B, and find a larger role of attention in Llama 3.1. This is the closest earlier result to the steering half of the finding here. It concerns which module carries the effect, not which one makes the response nonlinear.
- **Freezing attention and normalisation is standard practice.** Attribution graphs ([Ameisen et al. 2025](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)) and the detached Jacobian of [Golden 2025](https://arxiv.org/abs/2505.24293) freeze attention patterns and normalisation at their values for the prompt. Ameisen et al. state that the method then cannot explain effects that pass through a change of attention pattern. The steering result here supports the freezing for small additive perturbations, and the swap result shows the case where it fails.
- **The first-order model of steering is usually assumed.** [Venkatesh and Kurapath 2026](https://arxiv.org/abs/2602.06801) state that the nonlinear residual is of second order in the strength and negligible for small strengths, and leave the nonlinear regime for future work. [Nettasinghe and Joseph 2026](https://arxiv.org/abs/2603.12541) compare Jacobian-based predictions with measured steering gains across depth. Neither reports the strength at which the linear prediction fails.

What I did not find in any of these:

1. **A measured split of the linearisation error by kind of module**, with two kinds replaced by their first-order expansion and the third left as it is.
2. **The comparison of two perturbations in the same model**, with the MLPs limiting the linear prediction for a steer and the attention for a token swap.
3. **The strength at which the linear prediction of a steer fails, in units of the residual norm and per layer**, and the observation that it hardly changes with depth while the strength needed to flip the output does.

