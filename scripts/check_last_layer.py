"""Check of the exploratory all-layers run against the closed form at layer 11.

After block 11 only the final layer norm and the unembedding follow, so for a
steer at layer 11 the readout is exactly (math.md, section 8, with the layer
norm's eps kept):

  y(alpha) = u . (h~ + alpha d~) / sqrt(|h~ + alpha d~|^2 / D + eps) + b

with h the last-token output of block 11, x~ = x - mean(x), u = w * gamma,
b = w . beta, and w the difference of the two unembedding rows.

Compares this with results/all_layers/ (curves and slopes measured by
steering_test.py). Usage: python check_last_layer.py
"""
import ast
import csv
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).parent
ROOT = HERE.parent   # results/ is next to scripts/
LAYER = 11

# the prompt lists and tokens, read from steering_test.py without running it
consts = {node.targets[0].id: node.value for node in ast.parse((HERE / "steering_test.py").read_text()).body
          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
STEER_PAIRS = ast.literal_eval(consts["STEER_PAIRS"])
TEST_PROMPTS = ast.literal_eval(consts["TEST_PROMPTS"])
POS_TOKEN, NEG_TOKEN = " great", " terrible"

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2").double().eval().requires_grad_(False)
(pos_id,), (neg_id,) = tok.encode(POS_TOKEN), tok.encode(NEG_TOKEN)


def last_token_residual(prompt):
    captured = []
    handle = model.transformer.h[LAYER].register_forward_hook(lambda module, inputs, output: captured.append(output))
    model(tok(prompt, return_tensors="pt").input_ids)
    handle.remove()
    return captured[0][0, -1].numpy()


pos = np.stack([last_token_residual(p) for p, _ in STEER_PAIRS])
neg = np.stack([last_token_residual(n) for _, n in STEER_PAIRS])
v = pos.mean(0) - neg.mean(0)
steer = v / np.linalg.norm(v) * np.linalg.norm(np.concatenate([pos, neg]), axis=1).mean()

ln = model.transformer.ln_f
w = (model.lm_head.weight[pos_id] - model.lm_head.weight[neg_id]).numpy()
u, b, eps, D = w * ln.weight.numpy(), w @ ln.bias.numpy(), ln.eps, len(w)


def closed_form(h, d, alpha):
    """y(alpha) and the slope dy/dalpha at 0, for arrays of alpha."""
    ht, dt = h - h.mean(), d - d.mean()
    var = (ht @ ht + 2 * alpha * (ht @ dt) + alpha**2 * (dt @ dt)) / D + eps
    y = (u @ ht + alpha * (u @ dt)) / np.sqrt(var) + b
    sigma2 = ht @ ht / D + eps
    slope = (u @ dt - (u @ ht) * (ht @ dt) / (D * sigma2)) / np.sqrt(sigma2)
    return y, slope


items = [r for r in csv.DictReader(open(ROOT / "results/all_layers" / "per_item.csv")) if int(r["layer"]) == LAYER]
curves = [r for r in csv.DictReader(open(ROOT / "results/all_layers" / "curves.csv")) if int(r["layer"]) == LAYER]
assert len(items) == 50 and len(curves) == 50 * 40

rows = []
for r in items:
    i = int(r["item"])
    assert r["prompt"] == TEST_PROMPTS[i]
    h = last_token_residual(TEST_PROMPTS[i])
    y0_formula, _ = closed_form(h, steer, np.array(0.0))
    d = -np.sign(y0_formula) * steer
    c = [x for x in curves if int(x["item"]) == i]
    alpha = np.array([float(x["alpha"]) for x in c])
    y_measured = np.array([float(x["y"]) for x in c])
    y_formula, slope_formula = closed_form(h, d, alpha)
    ht, dt = h - h.mean(), d - d.mean()
    rows.append(dict(
        item=i, y0=float(r["y0"]), y0_formula=float(y0_formula),
        slope=float(r["slope"]), slope_formula=float(slope_formula),
        max_abs_diff_y=float(np.abs(y_measured - y_formula).max()),
        b=float(b), a=float(np.sqrt(D) * (u @ dt) / np.linalg.norm(ht)),  # as defined in math.md
        kappa=float(ht @ dt / np.linalg.norm(ht) / np.linalg.norm(dt)),
        r=float(np.linalg.norm(dt) / np.linalg.norm(ht)),
        ratio=float(r["ratio"])))

with open(ROOT / "results/all_layers" / "check_last_layer.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys())
    wr.writeheader()
    wr.writerows(rows)

col = lambda k: np.array([x[k] for x in rows])
print(f"layer {LAYER}, {len(rows)} items, 40 strengths each")
print(f"max |y measured - y formula| over all items and strengths: {col('max_abs_diff_y').max():.3e}")
print(f"max relative difference of the slope: {(np.abs(col('slope') - col('slope_formula')) / np.abs(col('slope'))).max():.3e}")
print(f"b = {b:.4f};  median |a| {np.median(np.abs(col('a'))):.3f}, median kappa {np.median(col('kappa')):.3f}, median r {np.median(col('r')):.3f}")
