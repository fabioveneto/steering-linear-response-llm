"""Which kind of module makes linear response fail: layer norm, attention or MLP?

For a steer at layer L, every module after L is of one of three kinds. A module
is *linearised* by replacing it with its first-order expansion around its
unsteered input, f(x0) + J (x - x0). Linearising all three kinds makes the
network after L exactly linear, y = y0 + alpha * s. Leaving one kind nonlinear
and linearising the other two gives the remainder that this kind alone produces
(math.md, section 10). The slope s is the same in every variant.

Reads y0, the slope and the real curves from results/all_layers/.
Exploratory. Usage: python nonlinearity_split.py          (writes results/split/)
                    python nonlinearity_split.py smoke    (2 prompts, layers 6 and 10)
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
N_ALPHAS = 27          # the steering grid up to alpha = 1
TOL = 0.10
EPS = 1e-6             # finite-difference step for the Jacobian-vector product
KINDS = ["layer_norm", "attention", "mlp"]
LAYERS = [6, 10] if SMOKE else list(range(11))   # at layer 11 only the final layer norm follows
N_CHECK = 3            # prompts for which the fully linearised network is checked

# the prompt lists and tokens, read from steering_test.py without running it
consts = {node.targets[0].id: node.value for node in ast.parse((HERE / "steering_test.py").read_text()).body
          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
STEER_PAIRS = ast.literal_eval(consts["STEER_PAIRS"])
TEST_PROMPTS = ast.literal_eval(consts["TEST_PROMPTS"])[:2 if SMOKE else None]

previous = {(int(r["item"]), int(r["layer"])): r for r in csv.DictReader(open(ROOT / "results/all_layers" / "per_item.csv"))}
real_curves = {}
for r in csv.DictReader(open(ROOT / "results/all_layers" / "curves.csv")):
    real_curves.setdefault((int(r["item"]), int(r["layer"])), []).append((float(r["alpha"]), float(r["y"])))

out_dir = ROOT / ("smoke_split" if SMOKE else "results/split")
out_dir.mkdir(exist_ok=True)
start = datetime.now().astimezone().isoformat(timespec="seconds")

tok = GPT2TokenizerFast.from_pretrained(MODEL)
model = GPT2LMHeadModel.from_pretrained(MODEL).double().eval().requires_grad_(False)
blocks = model.transformer.h
(pos_id,), (neg_id,) = tok.encode(" great"), tok.encode(" terrible")
first = lambda output: output[0] if isinstance(output, tuple) else output


def modules_after(layer):
    """The modules after block `layer`, by kind."""
    kinds = {kind: [] for kind in KINDS}
    for block in blocks[layer + 1:]:
        kinds["layer_norm"] += [block.ln_1, block.ln_2]
        kinds["attention"].append(block.attn)
        kinds["mlp"].append(block.mlp)
    kinds["layer_norm"].append(model.transformer.ln_f)
    return kinds


def unsteered(ids):
    """Input and output of every module on the unsteered prompt, the block outputs, and y0."""
    store, residuals = {}, []
    handles = [m.register_forward_hook(lambda mod, args, kwargs, out: store.__setitem__(mod, (args[0], first(out))), with_kwargs=True)
               for ms in modules_after(-1).values() for m in ms]
    handles += [b.register_forward_hook(lambda mod, args, out: residuals.append(out)) for b in blocks]
    logits = model(ids, use_cache=False).logits[0, -1]
    for handle in handles:
        handle.remove()
    return store, residuals, (logits[pos_id] - logits[neg_id]).item()


def linearise(module, x0, out0):
    """Replace the module by out0 + J (x - x0), with J (x - x0) from a finite difference."""
    def hook(mod, args, kwargs, output):
        moved = first(mod.forward(x0 + EPS * (args[0] - x0), *args[1:], **kwargs))
        linear = out0 + (moved - out0) / EPS
        return (linear,) + tuple(output[1:]) if isinstance(output, tuple) else linear
    return module.register_forward_hook(hook, with_kwargs=True)


def steered(ids, layer, add, linearised, store):
    """y for each row of ids with `add` at the output of block `layer` and the given modules linearised."""
    handles = [linearise(m, *store[m]) for m in linearised]
    handles.append(blocks[layer].register_forward_hook(lambda mod, args, out: out + add))
    logits = model(ids, use_cache=False).logits[:, -1]
    for handle in handles:
        handle.remove()
    return (logits[:, pos_id] - logits[:, neg_id]).numpy()


rows, curves, worst_check = [], [], 0.0
with torch.no_grad():
    # steering vectors, as in steering_test.py
    pos = [unsteered(tok(p, return_tensors="pt").input_ids)[1] for p, _ in STEER_PAIRS]
    neg = [unsteered(tok(n, return_tensors="pt").input_ids)[1] for _, n in STEER_PAIRS]
    steer = {}
    for layer in LAYERS:
        p = torch.stack([r[layer][0, -1] for r in pos])
        n = torch.stack([r[layer][0, -1] for r in neg])
        v = p.mean(0) - n.mean(0)
        steer[layer] = v / v.norm() * torch.cat([p, n]).norm(dim=1).mean()

    for item, prompt in enumerate(TEST_PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids
        store, _, y0 = unsteered(ids)
        for layer in LAYERS:
            before = previous[(item, layer)]
            assert np.isclose(y0, float(before["y0"])), (y0, before["y0"])
            slope = float(before["slope"])
            alpha_real, y_real = map(np.array, zip(*real_curves[(item, layer)][:N_ALPHAS]))
            add = torch.tensor(alpha_real)[:, None, None] * (-np.sign(y0) * steer[layer])
            batch = ids.expand(N_ALPHAS, -1)
            kinds = modules_after(layer)
            linear = y0 + alpha_real * slope
            remainder_real = y_real - linear

            if item < N_CHECK:  # with everything linearised the network must be exactly linear
                y_all = steered(batch, layer, add, [m for ms in kinds.values() for m in ms], store)
                check = np.abs(y_all - linear).max() / np.abs(alpha_real * slope).max()
                assert check < 1e-4, (item, layer, check)
                worst_check = max(worst_check, check)

            for kind in KINDS:
                y_kind = steered(batch, layer, add, [m for k in KINDS if k != kind for m in kinds[k]], store)
                remainder = y_kind - linear
                off = np.abs(remainder) > TOL * np.abs(y_kind - y0)
                rows.append(dict(item=item, layer=layer, kind=kind, y0=y0, slope=slope,
                                 curvature_share=remainder[0] / remainder_real[0],
                                 alpha_lin_kind=alpha_real[off.argmax()] if off.any() else alpha_real[-1],
                                 never_off=not off.any()))
                curves += [dict(item=item, layer=layer, kind=kind, alpha=a, y=yy, y_real=yr, y_linear=yl)
                           for a, yy, yr, yl in zip(alpha_real, y_kind, y_real, linear)]

for name, data in (("per_item.csv", rows), ("curves.csv", curves)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)

log = [f"start   {start}", f"end     {datetime.now().astimezone().isoformat(timespec='seconds')}",
       f"items {len(rows) // len(KINDS)} = {len(TEST_PROMPTS)} prompts x {len(LAYERS)} layers",
       f"fully linearised network against y0 + alpha*s, worst relative difference: {worst_check:.2e}",
       "median curvature share (and median alpha_lin if only this kind is nonlinear):"]
for layer in LAYERS:
    parts = []
    for kind in KINDS:
        g = [r for r in rows if r["layer"] == layer and r["kind"] == kind]
        parts.append(f"{kind} {np.median([r['curvature_share'] for r in g]):+.2f} ({np.median([r['alpha_lin_kind'] for r in g]):.3f})")
    total = np.median([sum(r["curvature_share"] for r in rows if r["layer"] == layer and r["item"] == i) for i in range(len(TEST_PROMPTS))])
    log.append(f"  layer {layer:2d}: " + ", ".join(parts) + f", sum of shares {total:.3f}")
(out_dir / "run_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
