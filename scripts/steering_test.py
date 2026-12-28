"""Falsification test: does the Jacobian linear response predict the effect of a
steering vector on GPT-2 small, up to the strength at which the output flips?

Per item (test prompt x layer):
  y(alpha)  = logit(" great") - logit(" terrible") at the last token, with
              alpha * d added to the output of block `layer` at all positions
  slope     = dy/dalpha at alpha = 0, from one backward pass (the Jacobian)
  alpha_lin = first grid alpha where |measured - alpha*slope| > TOL*|measured|
  alpha_flip= first grid alpha where y(alpha) has the opposite sign to y(0)
  ratio     = alpha_lin / alpha_flip; an item that never flips gets
              alpha_lin / max(grid), which is an upper bound on its ratio
Reported number: median ratio over all items.

Usage:  python steering_test.py          full run (requires a clean git tree), writes to results/pre_registered/
        python steering_test.py smoke    2 prompts x 1 layer, writes to smoke/
        python steering_test.py all_layers   exploratory, all 12 layers, writes to
                                             results/all_layers/ (not pre-registered)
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
SMOKE = sys.argv[1:] == ["smoke"]
ALL_LAYERS = sys.argv[1:] == ["all_layers"]
assert SMOKE or ALL_LAYERS or not sys.argv[1:], sys.argv

# ---- design, fixed before the run -------------------------------------------
MODEL = "gpt2"
LAYERS = [2, 4, 6, 8, 10]
ALPHAS = np.logspace(-2, 1, 40)   # alpha = 1: steer as large as the mean residual norm
TOL = 0.10
POS_TOKEN, NEG_TOKEN = " great", " terrible"

# Paired contexts that define the steering vector (positive, negative).
STEER_PAIRS = [
    ("I loved every minute of it. The movie was", "I hated every minute of it. The movie was"),
    ("Everyone praised the book. The writing was", "Everyone criticized the book. The writing was"),
    ("We had a wonderful evening. The concert was", "We had a miserable evening. The concert was"),
    ("The reviews were glowing. The play was", "The reviews were scathing. The play was"),
    ("I would happily go again. The trip was", "I would never go again. The trip was"),
    ("She smiled the whole time. The party was", "She frowned the whole time. The party was"),
    ("It exceeded all my expectations. The show was", "It fell short of all my expectations. The show was"),
    ("The audience cheered at the end. The performance was", "The audience booed at the end. The performance was"),
    ("I recommend it to everyone. The album was", "I warn everyone against it. The album was"),
    ("It was worth every penny. The meal was", "It was a waste of money. The meal was"),
    ("The kids were delighted. The game was", "The kids were bored. The game was"),
    ("He could not stop praising it. The lecture was", "He could not stop complaining about it. The lecture was"),
    ("It made my whole week better. The news was", "It ruined my whole week. The news was"),
    ("The critics adored it. The exhibition was", "The critics despised it. The exhibition was"),
    ("I felt lucky to be there. The ceremony was", "I felt unlucky to be there. The ceremony was"),
    ("Nothing went wrong all day. The picnic was", "Everything went wrong all day. The picnic was"),
    ("We laughed the whole way through. The comedy was", "We yawned the whole way through. The comedy was"),
    ("The team celebrated afterwards. The result was", "The team sulked afterwards. The result was"),
    ("It was the highlight of the year. The festival was", "It was the low point of the year. The festival was"),
    ("My friends all enjoyed it. The dinner was", "My friends all regretted it. The dinner was"),
]

# Negative-leaning test prompts, disjoint from the prompts above.
TEST_PROMPTS = [
    "The food was cold and the waiter ignored us. The restaurant was",
    "The room smelled of smoke and the bed was broken. The hotel was",
    "The flight was delayed for six hours without explanation. The airline was",
    "The plot made no sense and the acting was wooden. The film was",
    "The battery died within an hour. The phone was",
    "The teacher never answered questions. The course was",
    "The seats were cramped and the sound kept cutting out. The cinema was",
    "The instructions were wrong and parts were missing. The kit was",
    "The paint peeled off after a week. The product was",
    "The driver was rude and took the long way. The taxi ride was",
    "The software crashed every few minutes. The update was",
    "The soup was salty and the bread was stale. The lunch was",
    "The guide mumbled and got us lost twice. The tour was",
    "The shoes fell apart in a month. The quality was",
    "The line was two hours long and the ride broke down. The theme park was",
    "The pool was dirty and the showers were cold. The gym was",
    "The package arrived late and damaged. The delivery was",
    "The singer forgot the words and left early. The gig was",
    "The mattress sagged and the springs poked through. The purchase was",
    "The Wi-Fi never worked and nobody helped. The support was",
    "The coffee was burnt and lukewarm. The cafe was",
    "The chapters dragged and the ending was predictable. The novel was",
    "The beach was covered in litter. The view was",
    "The meeting ran over and decided nothing. The afternoon was",
    "The car broke down twice in the first month. The dealer was",
    "The steak was tough and overcooked. The chef was",
    "The roof leaked and the heating failed. The apartment was",
    "The referee missed every foul. The match was",
    "The jokes were stale and nobody laughed. The host was",
    "The trail was muddy and badly marked. The hike was",
    "The speakers crackled and the screen flickered. The laptop was",
    "The train was overcrowded and an hour late. The journey was",
    "The pizza arrived cold with the wrong toppings. The order was",
    "The museum was closed off in half its rooms. The visit was",
    "The dentist was rough and rushed. The appointment was",
    "The carpet was stained and the windows would not open. The office was",
    "The app drained my data and froze constantly. The experience was",
    "The cake was dry and far too sweet. The dessert was",
    "The landlord ignored every repair request. The service was",
    "The sequel repeated every scene from the first one. The story was",
    "The tent leaked and the ground was rocky. The campsite was",
    "The lecture slides were unreadable. The presentation was",
    "The haircut was uneven and far too short. The salon was",
    "The printer jammed on every page. The machine was",
    "The speech was long and said nothing. The speaker was",
    "The wine tasted like vinegar. The bottle was",
    "The website kept logging me out. The design was",
    "The rain never stopped and the wind was freezing. The weather was",
    "The drummer was out of time all night. The band was",
    "The queue was endless and the staff were rude. The bank was",
]
# ------------------------------------------------------------------------------

steer_prompts = [p for pair in STEER_PAIRS for p in pair]
assert len(STEER_PAIRS) == 20 and len(set(TEST_PROMPTS)) == 50
assert not set(steer_prompts) & set(TEST_PROMPTS)

layers = LAYERS[:1] if SMOKE else list(range(12)) if ALL_LAYERS else LAYERS
test_prompts = TEST_PROMPTS[:2] if SMOKE else TEST_PROMPTS
out_dir = ROOT / ("smoke" if SMOKE else "results/all_layers" if ALL_LAYERS else "results/pre_registered")

commit = "smoke (uncommitted)"
if ALL_LAYERS:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE).decode().strip()
    commit = f"{head} + uncommitted changes (exploratory run)"
elif not SMOKE:
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE) == b"", "git tree not clean"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE).decode().strip()
out_dir.mkdir(exist_ok=True)
start = datetime.now().astimezone().isoformat(timespec="seconds")

tok = GPT2TokenizerFast.from_pretrained(MODEL)
# float64 so that the 10% criterion at alpha = 0.01 is not limited by rounding
model = GPT2LMHeadModel.from_pretrained(MODEL).double().eval().requires_grad_(False)

(pos_id,), (neg_id,) = tok.encode(POS_TOKEN), tok.encode(NEG_TOKEN)  # must be single tokens
alphas = torch.tensor(ALPHAS)


def readout(ids, layer, add):
    """y for each row of ids, with `add` added to the output of block `layer`."""
    def hook(module, inputs, output):
        assert isinstance(output, torch.Tensor)  # transformers 5: a block returns the hidden state
        return output + add
    handle = model.transformer.h[layer].register_forward_hook(hook)
    logits = model(ids).logits[:, -1]
    handle.remove()
    return logits[:, pos_id] - logits[:, neg_id]


def head(x):
    """y for residuals x at the output of the last block: final layer norm, then unembedding."""
    logits = model.lm_head(model.transformer.ln_f(x))
    return logits[..., pos_id] - logits[..., neg_id]


def last_token_residual(prompt, layer):
    ids = tok(prompt, return_tensors="pt").input_ids
    # read the output of block `layer` with a hook, where the steer is added
    # (hidden_states[12] has the final layer norm applied in transformers 5)
    captured = []
    handle = model.transformer.h[layer].register_forward_hook(lambda module, inputs, output: captured.append(output))
    model(ids)
    handle.remove()
    return captured[0][0, -1]


# steering vector per layer: mean(positive) - mean(negative), rescaled so that
# alpha = 1 has the mean last-token residual norm of the defining prompts
steer = {}
with torch.no_grad():
    for layer in layers:
        pos = torch.stack([last_token_residual(p, layer) for p, _ in STEER_PAIRS])
        neg = torch.stack([last_token_residual(n, layer) for _, n in STEER_PAIRS])
        v = pos.mean(0) - neg.mean(0)
        steer[layer] = v / v.norm() * torch.cat([pos, neg]).norm(dim=1).mean()

rows, curves = [], []
for item, prompt in enumerate(test_prompts):
    ids = tok(prompt, return_tensors="pt").input_ids
    h_final = last_token_residual(prompt, 11)   # unsteered, for the direct path (math.md 9.3)
    for layer in layers:
        with torch.no_grad():
            y0 = readout(ids, layer, 0.0).item()
        # steer against the baseline sign, so that every item is pushed towards a flip
        d = -np.sign(y0) * steer[layer]

        delta = torch.zeros(1, ids.shape[1], d.shape[0], dtype=torch.float64, requires_grad=True)
        readout(ids, layer, delta).backward()
        grad = delta.grad[0]
        slope = (grad.sum(0) @ d).item()   # same d at every position
        slope_last = (grad[-1] @ d).item()   # part of the slope that enters at the last position
        eta = torch.nn.functional.cosine_similarity(grad.sum(0), d, dim=0).item()
        # direct path: the steer added straight to the last block's output at the last position
        z = h_final.clone().requires_grad_(True)
        head(z).backward()
        slope_direct = (z.grad @ d).item()

        if not rows:  # check the Jacobian against a finite difference, once
            with torch.no_grad():
                fd = (readout(ids, layer, 1e-3 * d).item() - y0) / 1e-3
            assert abs(fd - slope) < 0.01 * abs(slope), (fd, slope)

        with torch.no_grad():
            y = readout(ids.expand(len(ALPHAS), -1), layer, alphas[:, None, None] * d).numpy()
            direct_y = head(h_final + alphas[:, None] * d).numpy()
        if layer == 11:  # nothing but the head follows block 11, so the direct path is exact
            assert np.allclose(direct_y, y) and np.isclose(slope_direct, slope)
        measured, predicted = y - y0, ALPHAS * slope

        off = np.abs(measured - predicted) > TOL * np.abs(measured)
        flip = np.sign(y) != np.sign(y0)
        alpha_lin = ALPHAS[off.argmax()] if off.any() else ALPHAS[-1]
        alpha_flip = ALPHAS[flip.argmax()] if flip.any() else np.nan
        rows.append(dict(item=item, prompt=prompt, layer=layer, y0=y0, slope=slope,
                         slope_last=slope_last, slope_direct=slope_direct, eta=eta,
                         alpha_lin=alpha_lin, lin_never_off=not off.any(),
                         alpha_flip=alpha_flip, flipped=bool(flip.any()),
                         ratio=alpha_lin / (alpha_flip if flip.any() else ALPHAS[-1])))
        curves += [dict(item=item, layer=layer, alpha=a, y=yy, predicted_y=y0 + p, direct_y=dy)
                   for a, yy, p, dy in zip(ALPHAS, y, predicted, direct_y)]

for name, data in (("per_item.csv", rows), ("curves.csv", curves)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)

ratios = np.array([r["ratio"] for r in rows])
row_layers = np.array([r["layer"] for r in rows])
large_y0 = np.argsort(np.abs([r["y0"] for r in rows]))[len(rows) // 2:]
log = [
    f"start   {start}",
    f"end     {datetime.now().astimezone().isoformat(timespec='seconds')}",
    f"commit  {commit}",
    f"model   {MODEL} @ {Path(snapshot_download(MODEL, local_files_only=True)).name}",
    f"torch {torch.__version__}, transformers {transformers.__version__}, python {sys.version.split()[0]}",
    f"items {len(rows)}, never flipped (ratio is an upper bound) {sum(not r['flipped'] for r in rows)}, "
    f"lin_never_off (ratio is a lower bound) {sum(r['lin_never_off'] for r in rows)}",
    f"median alpha_lin/alpha_flip over all items: {np.median(ratios):.4f}",
    f"median over layers 8 and 10: {np.median(ratios[np.isin(row_layers, [8, 10])]):.4f}",
    f"median over the half of the items with the largest |y0|: {np.median(ratios[large_y0]):.4f}",
] + [
    f"  layer {l}: median {np.median(ratios[row_layers == l]):.4f}"
    for l in layers
]
(out_dir / "run_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
