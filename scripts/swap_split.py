"""Swap test with one kind of module left nonlinear and the other two linearised.

For the 50 swap sentences of swap_test.py: at layer L the difference dH between
the block-L outputs of the swapped and the original sentence is added with
strength alpha. Every module after L is a layer norm, an attention module or an
MLP, and is *linearised* by replacing it with its first-order expansion around
its input on the original sentence (as in nonlinearity_split.py). "mlp" below is
the hybrid: MLPs kept, attention and layer norm linearised.

Reads y0, y1, the slope and the real curves from results/swap/. Writes one row per
sentence, layer and kind; the curves of the variants are not stored.
Exploratory. Usage: python swap_split.py          (writes results/swap_split/)
                    python swap_split.py smoke    (2 sentences, layers 6 and 10)
"""
import ast
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).parent
ROOT = HERE.parent   # results/ is next to scripts/
SMOKE = sys.argv[1:] == ["smoke"]
assert SMOKE or not sys.argv[1:], sys.argv

MODEL = "gpt2"
EPS = 1e-6             # finite-difference step for the Jacobian-vector product
KINDS = ["layer_norm", "attention", "mlp"]
LAYERS = [6, 10] if SMOKE else list(range(11))
N_CHECK = 3            # sentences for which the fully linearised network is checked

# templates and names, read from swap_test.py without running it
consts = {node.targets[0].id: node.value for node in ast.parse((HERE / "swap_test.py").read_text()).body
          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
TEMPLATES = ast.literal_eval(consts["TEMPLATES"])
NAME_PAIRS = ast.literal_eval(consts["NAME_PAIRS"])
sentences = [(template, expected, a, b) for template, expected in TEMPLATES for a, b in NAME_PAIRS][:2 if SMOKE else None]

previous = {(int(r["item"]), int(r["layer"])): r for r in csv.DictReader(open(ROOT / "results/swap" / "per_item.csv"))}
real_curves = {}
for r in csv.DictReader(open(ROOT / "results/swap" / "curves.csv")):
    real_curves.setdefault((int(r["item"]), int(r["layer"])), []).append((float(r["alpha"]), float(r["y"])))

out_dir = ROOT / ("smoke_split" if SMOKE else "results/swap_split")
out_dir.mkdir(exist_ok=True)
start = datetime.now().astimezone().isoformat(timespec="seconds")

tok = GPT2TokenizerFast.from_pretrained(MODEL)
model = GPT2LMHeadModel.from_pretrained(MODEL).double().eval().requires_grad_(False)
blocks = model.transformer.h
first = lambda output: output[0] if isinstance(output, tuple) else output


def name_id(name):
    (token,) = tok.encode(" " + name)
    return token


def modules_after(layer):
    """The modules after block `layer`, by kind."""
    kinds = {kind: [] for kind in KINDS}
    for block in blocks[layer + 1:]:
        kinds["layer_norm"] += [block.ln_1, block.ln_2]
        kinds["attention"].append(block.attn)
        kinds["mlp"].append(block.mlp)
    kinds["layer_norm"].append(model.transformer.ln_f)
    return kinds


def unperturbed(ids):
    """Input and output of every module, the block outputs, and the last-token logits."""
    store, residuals = {}, []
    handles = [m.register_forward_hook(lambda mod, args, kwargs, out: store.__setitem__(mod, (args[0], first(out))), with_kwargs=True)
               for ms in modules_after(-1).values() for m in ms]
    handles += [b.register_forward_hook(lambda mod, args, out: residuals.append(out)) for b in blocks]
    logits = model(ids, use_cache=False).logits[0, -1]
    for handle in handles:
        handle.remove()
    return store, residuals, logits


def linearise(module, x0, out0):
    """Replace the module by out0 + J (x - x0), with J (x - x0) from a finite difference."""
    def hook(mod, args, kwargs, output):
        moved = first(mod.forward(x0 + EPS * (args[0] - x0), *args[1:], **kwargs))
        linear = out0 + (moved - out0) / EPS
        return (linear,) + tuple(output[1:]) if isinstance(output, tuple) else linear
    return module.register_forward_hook(hook, with_kwargs=True)


def perturbed(ids, layer, add, linearised, store, pos_id, neg_id):
    """y for each row of ids with `add` at the output of block `layer` and the given modules linearised."""
    handles = [linearise(m, *store[m]) for m in linearised]
    handles.append(blocks[layer].register_forward_hook(lambda mod, args, out: out + add))
    logits = model(ids, use_cache=False).logits[:, -1]
    for handle in handles:
        handle.remove()
    return (logits[:, pos_id] - logits[:, neg_id]).numpy()


rows, worst_check = [], 0.0
with torch.no_grad():
    for item, (template, expected, a, b) in enumerate(sentences):
        ids = tok(template.format(A=a, B=b), return_tensors="pt").input_ids
        ids_swapped = tok(template.format(A=b, B=a), return_tensors="pt").input_ids
        pos_id, neg_id = (name_id(b), name_id(a)) if expected == "B" else (name_id(a), name_id(b))
        store, h_orig, logits = unperturbed(ids)
        _, h_swap, _ = unperturbed(ids_swapped)
        y0 = (logits[pos_id] - logits[neg_id]).item()

        for layer in LAYERS:
            before = previous[(item, layer)]
            assert np.isclose(y0, float(before["y0"])), (y0, before["y0"])
            y1, slope = float(before["y1"]), float(before["slope"])
            alpha, y_real = map(np.array, zip(*real_curves[(item, layer)]))
            assert np.isclose(alpha[-1], 1.0) and np.isclose(y_real[-1], y1)
            add = torch.tensor(alpha)[:, None, None] * (h_swap[layer] - h_orig[layer])
            batch = ids.expand(len(alpha), -1)
            kinds = modules_after(layer)
            linear = y0 + alpha * slope

            if item < N_CHECK:  # with everything linearised the network must be exactly linear
                y_all = perturbed(batch, layer, add, [m for ms in kinds.values() for m in ms], store, pos_id, neg_id)
                check = np.abs(y_all - linear).max() / np.abs(alpha * slope).max()
                assert check < 1e-4, (item, layer, check)
                worst_check = max(worst_check, check)

            for kind in KINDS:
                y_kind = perturbed(batch, layer, add, [m for k in KINDS if k != kind for m in kinds[k]], store, pos_id, neg_id)
                rows.append(dict(item=item, layer=layer, kind=kind, y0=y0, y1=y1, slope=slope, y_kind_1=y_kind[-1],
                                 rel_err_1=abs(y_kind[-1] - y1) / abs(y1 - y0),
                                 rel_err_1_linear=abs(y0 + slope - y1) / abs(y1 - y0),
                                 sign_predicted=bool(np.sign(y_kind[-1]) == np.sign(y1))))

with open(out_dir / "per_item.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

log = [f"start   {start}", f"end     {datetime.now().astimezone().isoformat(timespec='seconds')}",
       f"items {len(rows) // len(KINDS)} = {len(sentences)} sentences x {len(LAYERS)} layers",
       f"fully linearised network against y0 + alpha*slope, worst relative difference: {worst_check:.2e}",
       "median relative error at the full swap (share of sentences with the sign of the swapped readout right):"]
for layer in LAYERS:
    g = [r for r in rows if r["layer"] == layer]
    parts = [f"all linear {np.median([r['rel_err_1_linear'] for r in g if r['kind'] == 'mlp']):.3f}"]
    for kind in KINDS:
        k = [r for r in g if r["kind"] == kind]
        parts.append(f"only {kind} nonlinear {np.median([r['rel_err_1'] for r in k]):.3f} ({np.mean([r['sign_predicted'] for r in k]):.2f})")
    log.append(f"  layer {layer:2d}: " + ", ".join(parts))
(out_dir / "run_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
