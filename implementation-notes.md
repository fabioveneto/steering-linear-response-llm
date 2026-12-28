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

## 2026-12-28 ~12:17 — design of `swap_test.py`, written before it runs

Exploratory, outside the pre-registration with CTGT. Question (Fabio): does the per-prompt Jacobian of the last blocks also map a natural perturbation, a swap of two tokens, onto the output? If yes at the last layers, a second step replaces one random token.

Choices, all fixed before the first run (each moves the reported numbers):

- **Perturbation (Fabio's choice):** at layer L, the difference between the block-L outputs of the swapped and the original sentence, at all positions. Interpolating it from 0 to 1 goes from the original to exactly the swapped readout. This differs from math.md section 11, which interpolated the token embeddings at the input.
- **Primary number:** relative error of the linear prediction of the readout change at the full swap (alpha = 1), median over items, per layer.
- **Gate for the random-replacement step (Fabio's choice):** median error ≤ 10% at layer 10 and at layer 11.
- **Sentences:** 10 templates × 5 name pairs = 50 items, drafted by Claude, not tuned against the model. Every template starts with a lead-in word so that both names have a leading space and the swap of the two token ids is a proper sentence. 8 templates expect the second name, 2 expect the first.
- **Readout:** logit(expected name) − logit(other name) on the original sentence.
- **Grid:** the first 27 values of the steering grid, 0.01 to 1.
- **Items GPT-2 gets wrong** (readout not positive before and negative after) stay in the error statistics; they are counted in the log.
- Not done: the 2×2 interaction of math.md 11.3, and the embedding input as an extra layer.

**My expectation before the run:** the gate fails. Layer 11 borderline (10–30% error), layer 10 worse, earlier layers far off. Reason: at layer 11 the closed form limits linear response to a perturbation of about 0.45 of the residual norm, and two different sentences may differ by that much at the last token. Fabio has not stated an expectation.

## 2026-12-28 ~12:28 — swap test: run, result, gate

- **Run:** `python swap_test.py`, 2026-12-28 12:17–12:21 and a second run after one addition (below); HEAD d082aed (Fabio's commit of 12:16) plus uncommitted changes. Output in `results_swap/` (600 rows, 16,200 curve points). All assertions passed: single-token names, exactly two positions differ, the full patch reproduces the swapped sentence at every layer for every item, and at layer 11 the curve equals the closed form at the last token.
- **Gate: FAILED.** Median relative error at the full swap: 1.6% at layer 11, 137% at layer 10 (and 122–190% at layers 0–9). The random-replacement step is therefore not run, as agreed.
- **My prediction was wrong in both directions:** I expected 10–30% at layer 11 and "worse" at layer 10. Layer 11 is far better, because the swap changes the last-token residual by only 7% of its norm there, well inside the closed form's linear range. Layer 10 is far worse.
- **Added after the first run, to find out why** (not in the plan; earlier columns are identical in the rerun): `dy_last` and `dy_rest`, the measured change at alpha = 1 when the perturbation is applied at the last token only or at all other tokens only, and `size_swapped`, the relative size of the change at the two swapped tokens.
- **Finding:** the linear map works for the part of the swap at the last token at every layer (size 0.5–10% of the residual, median error 1–13%, rank correlation with the measured change 0.98–1.00) and has no predictive value for the part at the swapped tokens (size 33–77%, median error above 100% at every layer). Up to layer 7 the readout changes only through the swapped tokens; at layer 11 only through the last token. So the failure is a matter of perturbation size per position, not of depth as such.
- **Limits:** GPT-2 does the task (readout positive before, negative after) for 23 of 50 sentences; the median change of the readout is 0.79 logits. Distance between names is confounded with the template.
- `analysis_swap.ipynb`: new, executed, 7 figures and a findings section.
- A choice in the notebook that moves numbers: the errors of the two parts are relative to each part's own measured change; for the other-token part at layer 11 that change is zero and the error is left out.

## 2026-12-28 ~13:28 — design of `nonlinearity_split.py`, before it runs

Question (Fabio): which part of the network makes linear theory fail in the middle layers, the layer norms, the attention or the MLPs? This is the split of math.md section 10. Exploratory.

- **Method:** for a steer at layer L, every module after L belongs to one of three kinds: layer norm (ln_1 and ln_2 of each later block, and ln_f), attention (the attention module after its layer norm: softmax and the product of pattern and values), MLP (the GELU). A module is *linearised* by replacing it with its first-order expansion around its unsteered input, f(x0) + J·(x − x0). The steered model is then run three times, each time with one kind left nonlinear and the other two linearised. The remainder of each run against the same linear prediction, y0 + alpha·s, is the nonlinearity that this kind alone produces.
- **Why linearise and not freeze** (the usual choice, e.g. freezing attention patterns or layer-norm scales): freezing changes the slope as well, so each variant would have its own linear prediction. Linearising keeps the slope s identical in all variants, and at second order the three remainders add up to the real one (math.md section 10).
- **The Jacobian-vector product is taken by a finite difference** with step 1e-6 in float64: J·dx ≈ (f(x0 + 1e-6·dx) − f(x0)) / 1e-6. Chosen over forward-mode autodiff because it needs only forward calls of the unchanged modules.
- **Checks:** with all three kinds linearised the readout must equal y0 + alpha·s (run for the first 3 prompts at every layer); the sum of the three curvature shares should be close to 1 (reported, not asserted).
- **Reported per item and kind:** the share of the real remainder at alpha = 0.01 (the curvature share), and alpha_lin for that kind alone (first grid strength where its remainder exceeds 10% of its own change), on the grid cut at alpha = 1 to save time.
- **Data:** the same 50 prompts and steering vectors, layers 0–10 (at layer 11 only the final layer norm follows). y0, the slope and the real curve are read from `results_all_layers/`; the script asserts that its own y0 matches.
- I have no firm expectation. From the closed form, the layer norm should account for everything at layer 10 except block 11; for the middle layers I would guess attention, since the steer is added at all positions and changes what the last token attends to. Written before the run.

## 2026-12-28 ~13:40 — nonlinearity split: result

- **Run:** `python nonlinearity_split.py`, 2026-12-28 13:28–13:39, 550 items (50 prompts × layers 0–10), output in `results_split/` (1,650 rows, 44,550 curve points). Uncommitted.
- **Checks:** the fully linearised network equals y0 + alpha·s (worst relative difference 5.7e-5 over 3 prompts × 11 layers); the script's y0 matches `results_all_layers/` for every item; the three curvature shares add up to 1 in the median of every layer (0.995–1.002). For single items the sum ranges from −2.2 to 1.6; these are items whose real remainder at alpha = 0.01 is close to zero, so the ratio is unstable.
- **Result: the MLPs.** Median share of the second-order remainder per layer: MLP 0.88–1.05, layer norm −0.02 to +0.19, attention −0.17 to +0.04. With only the MLPs nonlinear, linear theory stops at the same strength as in the real model at every layer (within one grid step). With only layer norm nonlinear it would hold to 0.24–0.59, with only attention to 0.12–0.59.
- The MLP-only model stays within 2–7% of the real change at alpha = 0.1 at every layer, and reproduces whether the output flips by alpha = 1 for 94–100% of items at layers 0–2 and 5–10. So the turning back of the early-layer responses is mostly an MLP effect as well.
- **My guess before the run (attention) was wrong.**
- **What "MLP" means here:** the GELU of all MLPs after the steered layer, with their inputs (through a linearised ln_2) linear in the steer. Not separated: which blocks.
- **Limits:** one concept, one readout, a steer added at all positions. The grid is cut at alpha = 1.
- `analysis.ipynb` has a new section 7 (three figures, 21 in total). `math.md` section 10 carries the result.

## 2026-12-28 ~13:52 — design of `swap_split.py`, before it runs

Question (Fabio): if attention and layer norm are replaced by their linear expansions and the MLPs are kept, how well is the swapped output reproduced? Exploratory.

- Same 50 swap sentences, same perturbation (the difference of block-L outputs between swapped and original sentence, all positions), same grid up to alpha = 1, layers 0–10.
- Three variants as in `nonlinearity_split.py`: one kind left nonlinear, the other two linearised around the original sentence. "MLP kept" is the hybrid Fabio asks about; the other two are run for comparison.
- **Number reported:** relative error of each variant at the full swap, |y_variant(1) − y_swapped| / |y_swapped − y_original|, median per layer, next to the 122–190% of full linear theory.
- y0, the swapped readout, the slope and the real curve are read from `results_swap/`; the script asserts that its own y0 matches. Check: with all three kinds linearised the curve equals the linear prediction (first 3 sentences, all layers).
- The three helper functions are copied from `nonlinearity_split.py`, which cannot be imported because it runs on import. The readout tokens differ per sentence, so they are passed as arguments here.
- **My expectation before the run:** the hybrid improves on full linear theory but still fails at layers 0–8 (error above 50%), because linearised attention and layer norm are themselves only good up to 0.1–0.6 of the residual norm and the swap changes the swapped tokens by 0.33–0.77. Possibly usable at layers 9–10.

## 2026-12-28 ~14:05 — swap split: result

- **Run:** `python swap_split.py`, 2026-12-28 13:53–14:04, 550 items (50 sentences × layers 0–10), output in `results_swap_split/` (1,650 rows, 44,550 curve points). Uncommitted.
- **Checks:** fully linearised network equals the linear prediction (worst relative difference 3.4e-5, 3 sentences × 11 layers); y0 matches `results_swap/` for every item; the last grid point is alpha = 1 and the real curve there equals the swapped readout.
- **Result: the hybrid Fabio asked about (MLPs kept, attention and layer norm linearised) does not reproduce the swap.** Median error at the full swap 128–208% at layers 0–10, against 122–190% for full linear theory; sign right for 34–52%.
- **Keeping attention instead helps at late layers:** median error 70%, 56%, 48%, 13% at layers 7, 8, 9, 10; rank correlation of predicted and measured change 0.85–0.96 there; sign right 74–92%. Above 100% at layers 0–6. Within 10% for only 36% of sentences at layer 10.
- Keeping layer norm alone: 142–231%, no better than full linear theory.
- **My expectation was wrong in one respect:** I expected the hybrid to improve on full linear theory. It does not.
- Reading: the steer and the swap are limited by different modules. A steer adds the same small vector at all positions (attention patterns barely move; the GELU operating point shifts). A swap exchanges the content of two positions, so the last token must attend differently.
- Not tested: attention and MLPs both kept with only layer norm linearised.
- `analysis_swap.ipynb` has a new section 7 (one figure and a table).

## 2026-12-28 ~14:11 — clean-up of notebooks and math.md (Fabio's request)

Fabio asked to remove what is not needed for the summary of the findings. What I cut was my choice; nothing changes any number.

- **`analysis.ipynb`: 52 → 31 cells, 21 → 12 figures.** Removed: the bar chart of items with ratio ≥ 1, the table of median error at three strengths, "all items on one scale", prompt-by-layer heat map, rank correlation of prompts between layers, the two steer-direction views, "when does the linear prediction of the flip work", "does the direct-path curve stay valid for longer", the dimensionless nonlinearity N and its table, the H1 scatter. Kept: ratio per layer, the two strengths, one item per layer, relative error, ratio against |y0|, flip prediction (figure and table), decompositions of the slope, the module split (three figures). One findings section at the end, rewritten to refer only to what is shown.
- **`analysis_swap.ipynb`: 20 → 11 cells, 8 → 4 figures.** Removed: predicted against measured, interpolation curves, error against size, distance between the names. Kept: the gate plot, the split by position (two figures), the module split.
- Both notebooks were edited directly and re-executed from a fresh kernel (0 errors). The generator scripts in the session's temporary folder are no longer the source. Copies of the full notebooks are in that folder (`analysis.full.ipynb`, `analysis_swap.full.ipynb`); it is deleted with the session.
- Numbers that now have no plot: distance between names against error (rank correlation +0.07 to +0.31 at layers 0–10, confounded with template); steer direction at early layers (kept as an open point in math.md 12.5).
- **`math.md`:** sections 1–8 unchanged except the opening paragraph. Sections 9–13 rewritten in place with the same section numbers (scripts and notebooks refer to them): removed the swap design that was never run (interpolation at the embeddings, the 2×2 interaction term, the expectation paragraph), the "not yet computed" labels and the hypothesis H1 as a separate block (now two sentences in 9.4); results moved next to the definitions they belong to; new summary 12.4.
- Deleted `smoke_split/` (scratch output of the two split scripts) and its .gitignore line. Kept all scripts and all results folders: each one produces or holds numbers that are reported.

## 2026-12-28 ~14:15 — clean-up of results folders (Fabio's request)

Rule I applied: a file stays if a script or notebook reads it, or if it holds a number that is reported.

- **Deleted `results_swap_split/curves.csv`** (4 MB, 44,550 rows): nothing reads it; the reported errors are in `per_item.csv`. `swap_split.py` no longer writes it (checked with its smoke mode: same two layers, same numbers as before).
- **Deleted `smoke/`**, the output of the smoke run of 2026-12-23 (2 prompts × layer 2; start 12:24:16, end 12:24:19 +01:00, after the email and before the full run; item 0 never flipped, item 1 ratio 0.84). It was never tracked by git, so this entry is the remaining record. Its line in `.gitignore` is removed; `python steering_test.py smoke` writes the folder again, so do not commit it.
- **Kept:** `results/` (pre-registered run), `results_all_layers/` (read by `analysis.ipynb`, `check_last_layer.py`, `nonlinearity_split.py`), `results_split/` (read by `analysis.ipynb`, curves included, for section 6.3), `results_swap/` (read by `analysis_swap.ipynb` and `swap_split.py`), `results_swap_split/per_item.csv` and its log, `check_last_layer.py` with its csv (the closed-form check quoted in math.md 12.2).
- Not mine: `.gitignore` has a line `implementation-notes.md` that I did not add. The file is tracked, so the line has no effect at present.

## 2026-12-28 ~14:19 — files moved into folders (Fabio's request)

Fabio asked to distribute the files over folders without naming a layout. I chose:

- `scripts/`: `steering_test.py`, `check_last_layer.py`, `nonlinearity_split.py`, `swap_test.py`, `swap_split.py`.
- `notebooks/`: `analysis.ipynb`, `analysis_swap.ipynb`.
- `results/`: `pre_registered/` (was `results/`), `all_layers/` (was `results_all_layers/`), `split/` (`results_split/`), `swap/` (`results_swap/`), `swap_split/` (`results_swap_split/`).
- Top folder: `math.md`, `implementation-notes.md`, and the two files git ignores (`email-draft.md`, the pre-session log).

Consequences:
- Each script has a new line `ROOT = HERE.parent` and reads and writes results under `ROOT`. The pre-registered mode of `steering_test.py` now writes to `results/pre_registered/`. Nothing else in the scripts changed.
- The notebooks read `../results/...`, so they must run with `notebooks/` as working folder (the VS Code default).
- **At the run commit 6326b1f the layout is the old one** (`steering_test.py` and `results/` in the top folder). The email draft says so.
- Earlier entries in this file use the old names; I did not edit them.
- Files moved with plain `mv`, nothing staged. Git shows the old paths as deleted and the new ones as untracked until they are added.
- `.gitignore`: `smoke/` and `smoke_split/` added (the smoke modes write there).
- Checked after the move: `check_last_layer.py` (its csv is byte-identical), the smoke modes of `steering_test.py`, `nonlinearity_split.py` and `swap_split.py`, both notebooks from a fresh kernel (0 errors, 12 and 4 figures). `swap_test.py` was only parsed, not rerun (4 minutes, and it would overwrite the run log of `results/swap/`).

## 2026-12-28 ~14:50 — README.md added

- Written for the public repository: the test, the pre-registered prediction against the result, the four post-hoc findings, the folder contents and the commands. It names the two commits (`0557194` frozen design, `6326b1f` run) and says that the layout at the run commit was flat. No names of people and nothing about the application.
