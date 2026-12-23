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
