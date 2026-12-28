"""Token-swap test: does the Jacobian of the blocks after layer L map a natural
perturbation onto the output of GPT-2 small?

Per item (sentence x layer L):
  x, x'      = a sentence and the same sentence with two name tokens swapped
  dH         = (output of block L on x') - (output of block L on x), all positions
  y(alpha)   = logit(expected name) - logit(other name) at the last token, with
               alpha * dH added to the output of block L on x.
               y(1) is exactly the readout of x'.
  prediction = alpha * <G, dH>, G = gradient of y at alpha = 0 (one backward pass)
  rel_err_1  = |measured - predicted| / |measured| change at alpha = 1  (primary)
  dy_last, dy_rest = measured change at alpha = 1 when dH is applied at the last
               token only, or at all other tokens only (added after the first run)
  alpha_lin, alpha_flip, ratio: as in steering_test.py, on its grid cut at 1
Gate: median rel_err_1 <= TOL at layers 10 and 11.

Exploratory, not pre-registered. Usage: python swap_test.py   (writes results/swap/)
"""
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).parent
ROOT = HERE.parent   # results/ is next to scripts/

# ---- design, fixed before the run -------------------------------------------
MODEL = "gpt2"
ALPHAS = np.logspace(-2, 1, 40)[:27]   # the steering grid up to alpha = 1 (the full swap)
TOL = 0.10
GATE_LAYERS = [10, 11]

# (template, which name the model should continue with). Every template starts
# with a lead-in word, so both names have a leading space and can be swapped.
TEMPLATES = [
    ("Yesterday {A} called {B}. The phone was answered by", "B"),
    ("Then {A} wrote to {B}. The letter was opened by", "B"),
    ("Today {A} gave the book to {B}. The book now belongs to", "B"),
    ("Later {A} handed the keys to {B}. The keys are now held by", "B"),
    ("Yesterday {A} passed the ball to {B}. The ball was caught by", "B"),
    ("Then {A} sent a long letter to {B}. The letter was read by", "B"),
    ("Today {A} lent a lot of money to {B}. The money was spent by", "B"),
    ("Later {A} threw the old red ball over the fence to {B}. The ball was caught by", "B"),
    ("Yesterday {A} took the keys from {B}. The keys are now held by", "A"),
    ("Then {A} borrowed the old car from {B}. The car is now driven by", "A"),
]
NAME_PAIRS = [("Mary", "John"), ("Anna", "Tom"), ("Sarah", "James"), ("Lisa", "Paul"), ("Emma", "Mark")]
# ------------------------------------------------------------------------------

assert np.isclose(ALPHAS[-1], 1.0)
out_dir = ROOT / "results/swap"
out_dir.mkdir(exist_ok=True)
head_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE).decode().strip()
dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE) != b""
start = datetime.now().astimezone().isoformat(timespec="seconds")

tok = GPT2TokenizerFast.from_pretrained(MODEL)
model = GPT2LMHeadModel.from_pretrained(MODEL).double().eval().requires_grad_(False)
blocks = model.transformer.h
alphas = torch.tensor(ALPHAS)


def name_id(name):
    (token,) = tok.encode(" " + name)   # must be a single token
    return token


def block_outputs(ids):
    """Outputs of all blocks for one prompt, each (1, T, D), and the last-token logits."""
    captured = []
    handles = [b.register_forward_hook(lambda module, inputs, output: captured.append(output)) for b in blocks]
    logits = model(ids).logits[0, -1]
    for handle in handles:
        handle.remove()
    return captured, logits


def readout(ids, layer, add, pos_id, neg_id):
    """y for each row of ids, with `add` added to the output of block `layer`."""
    handle = blocks[layer].register_forward_hook(lambda module, inputs, output: output + add)
    logits = model(ids).logits[:, -1]
    handle.remove()
    return logits[:, pos_id] - logits[:, neg_id]


def head(x, pos_id, neg_id):
    """y for residuals x at the output of the last block: final layer norm, then unembedding."""
    logits = model.lm_head(model.transformer.ln_f(x))
    return logits[..., pos_id] - logits[..., neg_id]


rows, curves = [], []
for t, (template, expected) in enumerate(TEMPLATES):
    for a, b in NAME_PAIRS:
        item = len(rows) // len(blocks)
        prompt, swapped = template.format(A=a, B=b), template.format(A=b, B=a)
        ids = tok(prompt, return_tensors="pt").input_ids
        ids_swapped = tok(swapped, return_tensors="pt").input_ids
        assert ids.shape == ids_swapped.shape, (prompt, swapped)
        first, second = (ids != ids_swapped)[0].nonzero().flatten().tolist()   # exactly two positions differ
        assert ids[0, first] == ids_swapped[0, second] and ids[0, second] == ids_swapped[0, first]
        pos_id, neg_id = (name_id(b), name_id(a)) if expected == "B" else (name_id(a), name_id(b))

        with torch.no_grad():
            h_orig, logits_orig = block_outputs(ids)
            h_swap, logits_swap = block_outputs(ids_swapped)
        y0 = (logits_orig[pos_id] - logits_orig[neg_id]).item()
        y1 = (logits_swap[pos_id] - logits_swap[neg_id]).item()

        for layer in range(len(blocks)):
            dh = h_swap[layer] - h_orig[layer]

            zero = torch.zeros_like(dh, requires_grad=True)
            readout(ids, layer, zero, pos_id, neg_id).backward()
            slope = (zero.grad * dh).sum().item()
            slope_last = (zero.grad[0, -1] @ dh[0, -1]).item()

            with torch.no_grad():
                if not rows:  # check the Jacobian against a finite difference, once
                    fd = (readout(ids, layer, 1e-3 * dh, pos_id, neg_id).item() - y0) / 1e-3
                    assert abs(fd - slope) < 0.01 * abs(slope), (fd, slope)
                y = readout(ids.expand(len(ALPHAS), -1), layer, alphas[:, None, None] * dh, pos_id, neg_id).numpy()
                assert np.isclose(y[-1], y1), (y[-1], y1)   # the full patch reproduces the swapped sentence
                if layer == len(blocks) - 1:  # after the last block only the last position matters
                    assert np.allclose(head(h_orig[layer][0, -1] + alphas[:, None] * dh[0, -1], pos_id, neg_id).numpy(), y)
                # the full swap split by position: last token only, and all other tokens only
                last = torch.zeros(1, ids.shape[1], 1, dtype=dh.dtype)
                last[0, -1] = 1
                dy_last = readout(ids, layer, dh * last, pos_id, neg_id).item() - y0
                dy_rest = readout(ids, layer, dh * (1 - last), pos_id, neg_id).item() - y0
            measured, predicted = y - y0, ALPHAS * slope

            off = np.abs(measured - predicted) > TOL * np.abs(measured)
            flip = np.sign(y) != np.sign(y0)
            alpha_lin = ALPHAS[off.argmax()] if off.any() else ALPHAS[-1]
            alpha_flip = ALPHAS[flip.argmax()] if flip.any() else np.nan
            rows.append(dict(
                item=item, template=t, expected=expected, name_a=a, name_b=b, prompt=prompt,
                tokens=ids.shape[1], tokens_between=second - first - 1, layer=layer,
                y0=y0, y1=y1, task_correct=y0 > 0 > y1, slope=slope, slope_last=slope_last,
                rel_err_1=abs(measured[-1] - slope) / abs(measured[-1]),
                sign_predicted=bool(np.sign(y0 + slope) == np.sign(y1)),
                size_last=(dh[0, -1].norm() / h_orig[layer][0, -1].norm()).item(),
                size_swapped=(dh[0, [first, second]].norm(dim=1) / h_orig[layer][0, [first, second]].norm(dim=1)).mean().item(),
                dy_last=dy_last, dy_rest=dy_rest,
                alpha_lin=alpha_lin, lin_never_off=not off.any(),
                alpha_flip=alpha_flip, flipped=bool(flip.any()), ratio=alpha_lin / alpha_flip))
            curves += [dict(item=item, layer=layer, alpha=al, y=yy, predicted_y=y0 + p)
                       for al, yy, p in zip(ALPHAS, y, predicted)]

for name, data in (("per_item.csv", rows), ("curves.csv", curves)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)

layer_of = np.array([r["layer"] for r in rows])
err = np.array([r["rel_err_1"] for r in rows])
ratio = np.array([r["ratio"] for r in rows])
median_err = {l: np.median(err[layer_of == l]) for l in range(len(blocks))}
log = [
    f"start   {start}",
    f"end     {datetime.now().astimezone().isoformat(timespec='seconds')}",
    f"commit  {head_commit}" + (" + uncommitted changes (exploratory run)" if dirty else ""),
    f"model   {MODEL} @ {Path(snapshot_download(MODEL, local_files_only=True)).name}",
    f"torch {torch.__version__}, transformers {transformers.__version__}, python {sys.version.split()[0]}",
    f"items {len(rows)} = {len(rows) // len(blocks)} sentences x {len(blocks)} layers; "
    f"task correct (y0 > 0 > y1) for {sum(r['task_correct'] for r in rows) // len(blocks)} sentences",
] + [
    f"  layer {l:2d}: median rel_err_1 {median_err[l]:.4f}, share <= {TOL:.0%}: {(err[layer_of == l] <= TOL).mean():.2f}, "
    f"median ratio {np.nanmedian(ratio[layer_of == l]):.4f}, sign predicted {np.mean([r['sign_predicted'] for r in rows if r['layer'] == l]):.2f}"
    for l in range(len(blocks))
] + [
    f"gate (median rel_err_1 <= {TOL} at layers {GATE_LAYERS}): "
    + ("PASSED" if all(median_err[l] <= TOL for l in GATE_LAYERS) else "FAILED"),
]
(out_dir / "run_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
