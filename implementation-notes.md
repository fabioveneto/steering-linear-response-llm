# Implementation notes

## 2026-12-23 ~11:40 — design of `steering_test.py`, written before any run

Context: pre-registered falsification test for the CTGT written step. Claim under test: the Jacobian linear-response calculation predicts how much a steering vector changes a language model's output, up to the strength at which the steering takes effect.

Every choice below moves the reported number (median `alpha_lin / alpha_flip`). All were fixed before the first run.

- **Model:** `gpt2` (124M), CPU. The Hugging Face revision hash is written to the run log.
- **Precision:** the model is cast to float64. In float32 the change in the readout at alpha = 0.01 is close enough to rounding error to disturb the 10% criterion.
- **Readout:** logit(" great") − logit(" terrible") at the last token. Both must be single tokens; the script fails if they are not.
- **Steering vector:** mean last-token residual over 20 positive contexts minus the mean over their 20 negative partners, at the output of the steered block.
- **Unit of alpha:** the vector is rescaled so that alpha = 1 has the mean last-token residual norm of the 40 defining prompts at that layer. The last token is used because the first position in GPT-2 has an atypically large norm.
- **Injection:** added to the block output at all positions, including the first.
- **Layers:** 2, 4, 6, 8, 10 (0-indexed blocks).
- **Items:** 50 test prompts × 5 layers = 250.
- **Alpha grid:** 40 log-spaced values from 0.01 to 10. `alpha_lin` and `alpha_flip` are grid values, so the ratio is resolved to one grid step (factor 1.19).
- **alpha_lin:** first grid alpha where |measured − predicted| exceeds 10% of |measured|. If never, the grid maximum (flag `lin_never_off`), which makes the ratio a lower bound for that item.
- **alpha_flip:** first grid alpha where the readout has the opposite sign to its unsteered value. Items that never flip have no ratio; they are left out of the median and counted in the log.
- **Prediction:** one backward pass through a zero perturbation added at the hook gives dy/dalpha. Checked once per run against a finite difference at alpha = 0.001 (1% tolerance).

### Change from the approved plan

- **Steer direction.** The plan steered every item towards positive sentiment. The script steers against the sign of each item's unsteered readout (`d = −sign(y0) · v`). Reason: the test prompts are meant to lean negative, but GPT-2 may still prefer " great" on some of them, and those items could then never flip. Decided before any run, so I do not know how many items this affects.

### Disclosure

- The script and both prompt lists were drafted by Claude (Claude Code session of 2026-12-23). The prompt lists were not tuned against the model: nothing had been run when they were written.

### Environment

- conda env `steering`: Python 3.11, torch 2.16.0, transformers 5.27.1.

## 2026-12-23 ~12:00 — design frozen before the reply to CTGT, still before any run

Second Claude Code session, planning only. Nothing has been executed; GPT-2 has not been downloaded.

### Changes to the design (both move the reported number)

- **Never-flipped items are kept in the median.** Before, they were left out, so the median was conditional on flipping, which favours the claim. Now such an item gets `ratio = alpha_lin / 10` (the grid maximum). Its flip strength is above 10, so this is an upper bound on its ratio. `alpha_flip` stays `nan` in the CSV and `flipped` is `False`. The reported median is over all 250 items.
- **Second number, pre-registered:** the median over the 125 items with the largest |y0|. Reason: an item whose unsteered readout is close to zero flips at a small alpha, where linear theory holds trivially, so the pooled median depends on how far my prompts sit from zero. The second number does not enter the decision rule. If it falls on the other side of 1 from the pooled median, the report says so.

### Prediction and decision rule (Fabio, 2026-12-23)

- Expected pooled median: about 1 (0.8–1.2). The first session's prior from Claude was 0.3–0.8; Fabio set his own.
- Pooled median ≥ 1: the claim stands.
- Pooled median < 1 and the median over layers 8 and 10 (100 items) ≥ 1: the claim is narrowed to late layers.
- Otherwise: the claim is narrowed to the direction and small-signal gain of a steer.
- "Late layers" is fixed here as 8 and 10.
- Ratios are grid values (steps of 1.19). A median below 1 is therefore 0.84 or less, or 0.92 if it falls between two grid values.

### Reading the bounds

- A never-flipped item's ratio is an upper bound; a `lin_never_off` item's ratio is a lower bound. The median is exact only if the first kind lies below it and the second kind above it. Both counts are in the run log, and the check is made on `per_item.csv` after the run. If it fails, the median is reported as a bound.

### Other

- `*-session.txt` is ignored by git. The exported session logs contain text from the circuit repository and go to CTGT as attachments, not into this repository.
- The script edits of this entry were made by Claude and have not been executed. The first execution is the smoke run, after the reply is sent.

## 2026-12-23 ~12:19 — the three lines as Fabio sends them to CTGT

Fabio's wording, logged verbatim before sending. Still nothing has been executed.

> a. The Jacobian linear-response calculation I use to predict the gain in RNN circuits in my PhD (see repo here https://github.com/comp-neural-circuits/parallel-inhibition-SST ) should also predict how much a steering vector changes a language model's output, up to the strength at which the steering takes effect.
> b. In GPT-2 small, I add a steering vector to the residual stream at one layer with strength α, predict the change in a logit difference from the Jacobian, and measure it by running the steered model, for 250 items (50 prompts × 5 layers).
> c. Per item I take the strength at which prediction and measurement first differ by more than 10%, divided by the strength at which the output changes sign, and report the median over all 250 items. I expect about 1 (0.8–1.2), lower at early layers than at late ones because of approximation propagation. Below 1, I narrow the claim: to layers 8 and 10 if their median is at least 1, and otherwise to the direction and small-signal gain of a steer. Because items whose unsteered output is near zero flip trivially, I also report the median over the 125 items with the largest unsteered logit difference.

### What Fabio changed from Claude's draft

- Line a: added the link to the circuit repository, "RNN circuits in my PhD" for "interneuron circuits", and "should also predict" for "also predicts".
- Line b: dropped "sentiment".
- Line c: added the reason for the layer trend ("because of approximation propagation"), so the layer prediction is now his own. Dropped the clause on never-flipped items and the sentence quoting the frozen commit.

### Consequences for the report

- The reply does not say how never-flipped items are handled or quote a commit. Both are fixed in commit 0557194 (2026-12-23 12:00:49 +0100), which predates the mail and any run; the report of Jan 4 has to state the never-flipped rule and that commit explicitly.
- The script is unchanged by this entry.

## 2026-12-23 ~12:25 — email sent, GPT-2 downloaded, one code fix (no model run yet)

- Fabio confirmed at about 12:21 that the three lines were sent to CTGT. The exact time is the sent-mail timestamp.
- GPT-2 small downloaded at 12:22 into the Hugging Face cache: revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, `model.safetensors`. The weights were loaded once to trigger the download; no forward pass was made.
- Checked: " great" and " terrible" are single tokens (ids 1049 and 7818).
- **Fix, not a design change.** `model.config._commit_hash` does not exist in transformers 5.27.1, so the run log line with the model revision would have crashed at the end of a run. The revision is now read from the cached snapshot folder (`snapshot_download(MODEL, local_files_only=True)`). Reported numbers are unaffected.
- From here on Fabio asked for no git commits unless he says so. This entry and the fix are uncommitted. The full run asserts a clean tree, so it needs his go-ahead for a commit first.

## 2026-12-23 ~12:30 — smoke run (2 prompts × layer 2), after the email

- **Second fix, not a design change.** In transformers 5.27.1 a GPT-2 block returns the hidden state as a tensor, not a tuple, so the hook's `assert isinstance(output, tuple)` failed on the first attempt (no output was written). The hook now asserts a tensor and returns `output + add`. The steer is added to the same quantity as before.
- **Index check, one-off, on the neutral sentence "The sky is":** `hidden_states[l+1]` equals the output of block `l` exactly for l = 0…10. `hidden_states[12]` is the output after the final layer norm in this version, so it differs from block 11's output; the script does not use it (layers ≤ 10).
- **Smoke run passed** at 12:24:16–12:24:19, including the finite-difference check on the slope. `np.sign(y0) * tensor` works. The "median over layers 8 and 10" is `nan` in smoke mode because only layer 2 is run.
- Smoke output (in `smoke/`, ignored by git): item 0 at layer 2 has y0 = +1.33 (GPT-2 prefers " great" on a negative prompt), is steered towards negative, and never flips up to alpha = 10; item 1 has ratio 0.84. These two items are also items 0 and 1 of the full run at layer 2, so two of the 250 values were seen before the full run. The design has not been changed after seeing them.
- Still uncommitted: both fixes and the notes entries from 12:25 on.

## 2026-12-23 ~12:35 — commit for the full run

- Fabio asked for the full run. The script only starts from a clean tree and writes the commit hash into the run log, so the two fixes and the notes are committed here (local only, nothing pushed). I read "start the full run" as covering this one commit, since I had asked about both together.
- Difference between the frozen design (0557194) and the run commit, in `steering_test.py`: the model revision line and the hook's tensor/tuple handling. No design change.

## 2026-12-23 ~14:57 — full run started; math.md written

- Correction: the previous entry is headed "~12:35" but was written at about 14:55 (the commit it describes, 6326b1f, is stamped 14:57:03). I had not re-read the clock after a pause in the session.
- Full run started from the clean commit 6326b1f. Exact start and end times are in `results/run_log.txt`.
- `math.md` (new, uncommitted, written while the run was in progress): formal statement of the quantities the script computes, plus two parts the script does not use: a leading-order estimate, rho ≈ 2·tol·s² / (|c|·|y0|), and a toy model of a steer just before the final layer norm. Both were written before the full results were read.

## 2026-12-23 ~15:01 — full run: what happened and what it gave

### Correction to the previous entry

- The run announced there did **not** start. I launched it in the same step in which I wrote `math.md`, so the tree was dirty and the script stopped at its clean-tree assertion before loading the model. No output was written.
- To rerun without a new commit, I moved `math.md` and the uncommitted notes entries out of the folder, ran from the clean commit 6326b1f, and put both back afterwards. The notes at the run commit therefore end with the "commit for the full run" entry.

### The run

- start 2026-12-23T14:58:15+01:00, end 2026-12-23T15:00:23+01:00, commit 6326b1f5b971d6881bf978401a81379f5300852e, gpt2 @ 607a30d783dfa663caf39e06633721c8d4cfcd7e.
- Outputs, uncommitted: `results/per_item.csv` (250 rows), `results/curves.csv` (10,000 rows), `results/run_log.txt`.
- Medians recomputed from `per_item.csv` agree with `run_log.txt`.

### Result against the pre-registered rule

- Pooled median: **0.49**. Expected 0.8–1.2. Below 1, so the claim as sent does not stand.
- Median over layers 8 and 10: **1.43**. By the rule, the claim is narrowed to late layers.
- Median over the 125 items with the largest |y0|: **0.24**.
- Per layer (median; items with ratio ≥ 1 out of 50): layer 2: 0.013 (5); layer 4: 0.20 (9); layer 6: 0.012 (4); layer 8: 0.84 (23); layer 10: 2.42 (49).
- Bounds: 31 items never flip, all at layer 2, with ratios of at most 0.02, so they lie below the median and the median is exact. No item is `lin_never_off`.

### Things the report should not hide

- Layer 8 on its own is below 1 (0.84). The late-layer median of 1.43 is carried by layer 10.
- Within layers 8 and 10, the 50 items that fall in the large-|y0| half have a median of 0.92.
- The trend with depth is not monotonic: layer 6 is worse than layer 4. At layer 6 the linear prediction is already about 10% off at alpha = 0.01 for the median item (23 of 50 items have alpha_lin at the grid minimum, so their ratio is an upper bound), and the median flip is at alpha = 2.0 where linear theory predicts 0.07. I have no explanation for this yet. The slope itself is not small at layer 6 (median |s| = 11.2) and the error grows in proportion to alpha, as a smooth second-order term would.
- GPT-2 prefers " great" on 170 of the 250 items although the prompts were written to lean negative, so most items were steered towards negative. Without the change of steer direction made before the run, these items would not have been pushed towards a flip.
- The slope pushes towards a flip (s·y0 < 0) in 248 of 250 items.
- The finite-difference check in the script covers one item. Across all items, (y(0.01) − y0)/0.01 differs from the slope by a median of 1–3% at layers 2, 4, 8, 10 and 9% at layer 6, which is consistent with curvature and not with a wrong gradient.
- Post-hoc numbers in this entry (per-layer counts, the layer 6 diagnosis, the late-layer large-|y0| median) were not pre-registered.

## 2026-12-28 ~10:41 — math.md extended; list of things to do

- `math.md` has three new sections, written after the full run and marked as such in its first paragraph: 9 (decomposition of s by position, by direction and by path, with hypothesis H1), 10 (the three sources of curvature), 11 (token swap as a second perturbation). Nothing in them has been computed.
- Assumption I made in section 10: the split of the curvature into attention, layer-norm and MLP parts is exact at second order. This follows from the chain rule for second derivatives; it has not been checked numerically.

### To do (Fabio's order, 2026-12-28)

1. **Finish the first batch.** Open: commit or attach `results/`, `math.md` and these notes (no commit without Fabio's word); optional plot in `decisions.ipynb`; Fabio's final wording of the two comparison sentences and the rewritten claim; `/export` of this session; the report to CTGT, due Mon, Jan 4.
2. **Test hypothesis H1** (math.md, 9.3): compute phi = s_direct / s for the existing 250 items and compare it with rho, per layer and per item. Exploratory, on the data of the first run; to be labelled as post-hoc in any report.
3. **Name-swap experiment** (math.md, 11), after the first batch is done: own script, and its own prediction written down before it runs.
- Also possible, not yet asked for: the curvature split of section 10 at layer 6.

## 2026-12-28 ~11:15 — exploratory run over all 12 layers, and the closed form at layer 11

Post-hoc and not pre-registered. Asked for by Fabio after he noticed that the script only used even layers.

- **Why only layers 2, 4, 6, 8, 10 in the first place:** no reason was recorded. The set comes from the plan Claude wrote in the first session and was carried over unchanged. Cost was not a reason (the full run took two minutes).
- **Script changes (uncommitted):** a mode `python steering_test.py all_layers`, which runs layers 0–11, writes to `results_all_layers/`, and does not require a clean tree (the log records HEAD plus "uncommitted changes"). The steering vector's residual is now read with a hook on the block instead of from `hidden_states`, because `hidden_states[12]` has the final layer norm applied. The pre-registered mode is otherwise unchanged.
- **Reproduction check:** the 250 pre-registered items come out identical in the all-layers run (maximum difference 0.0 in y0, slope, alpha_lin, alpha_flip and ratio), so the hook-based residual changes nothing for layers 2–10.
- **Run:** 2026-12-28T11:10:13+01:00 to 11:15:16+01:00, 600 items.
- **Median ratio per layer (items with ratio ≥ 1 of 50):** 0: 0.012 (2); 1: 0.070 (6); 2: 0.013 (5); 3: 0.12 (7); 4: 0.20 (9); 5: 0.13 (6); 6: 0.012 (4); 7: 0.54 (13); 8: 0.84 (23); 9: 1.43 (36); 10: 2.42 (49); 11: 22.3 (50).
- Never-flipped items: 26 at layer 0 and 31 at layer 2, none elsewhere. At layers 1 and 6 every item flips, but late (median alpha_flip 2.0).
- **Reading:** from layer 7 upward the ratio rises steadily and crosses 1 at layer 9. Below layer 7 it stays under 0.2 and is irregular. Layer 6 is an isolated dip (layers 5 and 7 are higher), still unexplained.
- **Layer 11 closed form** (`check_last_layer.py`, output in `results_all_layers/check_last_layer.csv`): after block 11 only the final layer norm and the unembedding follow, so the formula of math.md section 8 is exact there. Measured and closed-form readouts agree to 6.5e-13 over all 50 items and 40 strengths, and the slopes to 4e-16 relative. This checks the hook, the steering vector and the backward pass end to end at that layer.
- Parameters at layer 11: b = 2.25 (the layer-norm bias alone favours " great" by 2.25 logits), median kappa = −0.006, median r = 1.06. So the steer is orthogonal to the residual and as large as it, which are the two assumptions of the section 8 discussion.
- The all-layers pooled median (0.41 over 600 items) is not comparable with the pre-registered 0.49 over 250 items and should not replace it.

## 2026-12-28 ~11:42 — analysis.ipynb on the existing all-layers data

- **Commit and push not done.** Fabio allowed a commit and a push before this work. Claude Code's auto mode blocked the command, so nothing was committed or pushed. Because he wanted the commit first, I did not touch `steering_test.py` or `results_all_layers/`: the direct-path columns of the plan (slope_direct, slope_last, eta, direct_y) and the rerun are still to do, and with them hypothesis H1.
- **Environment:** matplotlib 3.11.2, pandas 3.1.2, ipykernel 7.4.0 and nbconvert 7.18.0 installed into the `steering` env.
- **`analysis.ipynb`** (new, executed, 15 figures): reads only `results_all_layers/`; sections on layers, linear theory against the numerics, items, flip prediction, the nonlinearity N, and a summary of findings written after the run.
- **Choices that move the numbers in the notebook:**
  - Curvature c is estimated from the measured curve at alpha = 0.01: c = 2(Δy − αs)/α². It carries a third-order bias and uses one measured point beyond the Jacobian.
  - Flip predictions are put on the alpha grid (first grid value at or above the prediction) before they are compared with the measured alpha_flip; a prediction above 10 counts as "no flip in range".
  - Accuracy thresholds: one grid step (factor 1.19) and a factor of 2.
  - Example items are chosen by rule (the item at the 25th, 50th or 75th percentile of the ratio in its layer), not by hand.
  - "Early" and "late" layers are split at 7, chosen after seeing where the ratio starts to rise.
- **Changed from the plan:** section 2.1 shows one item per layer (the median) plus three items for one selectable layer, instead of three items in every panel, which was unreadable. Added a plot of the median ratio by steer direction and a plot of prediction error against predicted flip strength, because the first pass showed both to matter. Rank correlations are computed as correlations of ranks, to avoid adding scipy.
- **Main findings** (details and numbers in section 6 of the notebook): linear theory stops at a similar strength at layers 0–9, and what changes with depth is where the output flips; from layer 7 the error is a clean second-order term; at layer 11 the third order sets the limit (alpha_lin ≈ sqrt(2·tol) = 0.45); at layers 0–6 steers towards negative do far worse than steers towards positive, which is the whole of the layer 6 dip; the linear prediction of the flip strength is right when it predicts an early flip (below about 0.03) and fails late or never otherwise; a quadratic correction does not help.
- Direction and |y0| are confounded (median |y0| 1.05 towards negative, 0.43 towards positive), so the direction effect at late layers may be only the 1/|y0| dependence. At early layers it is much larger than that.

## 2026-12-28 ~11:52 — direct-path columns, rerun of all layers, notebook extended

Fabio said to continue without the commit and that he will push later. Still nothing committed since 6326b1f.

- **`steering_test.py`:** new per-item columns `slope_last`, `slope_direct`, `eta` and a new curve column `direct_y` (definitions in math.md section 9). New function `head` (final layer norm and unembedding). New assertion: at layer 11 the direct-path curve and slope equal the measured ones. The columns are written in every mode; the existing columns are unchanged.
- **Rerun** of `all_layers` (overwrites `results_all_layers/`): all earlier columns are identical to the previous run for the 600 items and the 24,000 curve points, and the 250 pre-registered items still match `results/`. The layer 11 assertion passed.
- `eta` is the cosine with d = −sign(y0)·v, so its sign depends on the steer direction. The notebook uses −sign(y0)·eta, the cosine between the readout gradient and the positive-sentiment vector v.
- **Notebook, now 18 figures:** third flip predictor (direct path), validity range of the direct-path curve (same 10% rule), the three decompositions per layer, and the test of H1.
- **H1 is not supported.** phi (median) is 0.2–0.5 at layers 0–8, 0.71 at 9, 0.99 at 10, 1 at 11, while the ratio rises from layer 7. Within layers the rank correlation between ratio and phi is between −0.37 and +0.20.
- **What does change at layer 7:** the cosine between readout gradient and steering vector jumps from 0.03–0.19 (layers 0–6) to 0.31–0.40 (layers 7–11). The slope is then large and the flip needs only 2–5% of the residual norm, where linear theory still holds. This is an observation from one concept and one readout, not a tested claim.
- **Direct path as a predictor:** exact at layer 11, close at 10, and worse than linear theory at layers 0–8 (off by more than 10% at alpha = 0.01 for 46–50 of 50 items; flip within a factor of 2 for 8–52% of items).
- `check_last_layer.py` is now partly redundant with the assertion in the script; kept, since it tests the formula written out by hand and not through the model's own layer norm.

## 2026-12-28 ~12:04 — math.md updated with the results

- New section 12 in `math.md` (post-hoc): the two strengths per layer group, the test of the section 7 estimate, H1 (not supported), the alignment observation written as a formula (linear flip strength inversely proportional to the cosine between readout gradient and steer), the three flip predictors, and what is open. The old section 12 is now 13. H1 in section 9.3 carries a pointer to its result.
- Derived there and checked against the data: at layer 11, with the steer orthogonal to the residual, the third-order term limits linear response at alpha_lin ≈ sqrt(2·tol)/r = 0.42 for every item; the measured median is 0.49, the next grid value above.
