# The mathematics of the steering test

This note states what `steering_test.py` computes. Sections 1 to 6 define the quantities exactly as the script uses them. Sections 7 and 8 are leading-order estimates and a toy model; they explain what to expect and are not used by the script. Sections 1 to 8 were written before the results of the full run were read. Sections 9 to 11 were added on 2026-12-28, after the run: they say what the formula for $s$ can be decomposed into, state one hypothesis about the result, and define a second experiment. When they were written, nothing in them had been computed. Section 12, added later the same day, states what the run over all 12 layers showed for sections 7 to 9; the numbers and plots are in `analysis.ipynb`. Sections 10 and 11 are still uncomputed.

## 1. The steered model

GPT-2 small has $L = 12$ blocks and residual width $D = 768$. For a prompt $x$ with $T$ tokens, write $H_\ell(x) \in \mathbb{R}^{T \times D}$ for the output of block $\ell$ (0-indexed), with rows $h_{\ell,t}$.

Everything after block $\ell$ is a deterministic map from $H_\ell$ to the logits at the last token. The readout is the scalar

$$
y = \mathrm{logit}(\text{" great"}) - \mathrm{logit}(\text{" terrible"}) = F_\ell\big(H_\ell(x)\big),
\qquad F_\ell : \mathbb{R}^{T \times D} \to \mathbb{R}.
$$

Steering with a vector $d \in \mathbb{R}^D$ at strength $\alpha$ adds the same vector to every position:

$$
y(\alpha) = F_\ell\big(H_\ell(x) + \alpha\, \mathbf{1}_T d^\top\big), \qquad y_0 = y(0).
$$

## 2. The steering vector and the unit of $\alpha$

Let $P$ and $N$ be the 20 positive and 20 negative contexts. At layer $\ell$,

$$
v_\ell = \frac{1}{20}\sum_{p \in P} h_{\ell,-1}(p) \;-\; \frac{1}{20}\sum_{n \in N} h_{\ell,-1}(n),
$$

where $h_{\ell,-1}$ is the last-token row. The vector is rescaled to the typical size of the residual stream:

$$
\hat d_\ell = \bar r_\ell \, \frac{v_\ell}{\lVert v_\ell \rVert},
\qquad
\bar r_\ell = \frac{1}{40} \sum_{q \in P \cup N} \lVert h_{\ell,-1}(q) \rVert .
$$

So $\alpha = 1$ is a steer as large as the residual itself. Each item is steered against its own baseline sign:

$$
d = -\,\mathrm{sign}(y_0)\, \hat d_\ell .
$$

## 3. The linear-response prediction

Expand $y(\alpha)$ around $\alpha = 0$:

$$
y(\alpha) = y_0 + \alpha\, s + R(\alpha),
\qquad
s = \frac{dy}{d\alpha}\Big|_{0} = \sum_{t=1}^{T} \nabla_{h_{\ell,t}} F_\ell \cdot d .
$$

The prediction is $\Delta y_{\text{pred}}(\alpha) = \alpha s$. The measured change is $\Delta y(\alpha) = y(\alpha) - y_0$.

Because $y$ is a scalar, its Jacobian with respect to $H_\ell$ is a single $T \times D$ array $G = \partial F_\ell / \partial H_\ell$, and one backward pass gives all of it. Then $s = \langle G, \mathbf{1}_T d^\top \rangle$. The script obtains $G$ as the gradient with respect to a zero tensor added at the hook.

The script checks $s$ once per run against a finite difference:

$$
\left| \frac{y(10^{-3}) - y_0}{10^{-3}} - s \right| < 0.01\,|s| .
$$

### Relation to the circuit calculation

In a rate circuit $\tau \dot r = -r + \phi(W r + I)$, the steady-state response to a small input change is

$$
\delta r = (\mathbb{1} - \Phi W)^{-1} \Phi\, \delta I, \qquad \Phi = \mathrm{diag}\big(\phi'\big),
$$

and the gain is one entry of this response matrix. The inverse is a sum over recurrent paths of all lengths, $(\mathbb{1} - \Phi W)^{-1} = \sum_{n \ge 0} (\Phi W)^n$, and it exists only if the fixed point is stable.

In the transformer, each block is $H_{k} = H_{k-1} + f_k(H_{k-1})$, so the response is a finite product:

$$
G = \frac{\partial y}{\partial H_{L-1}} \prod_{k = \ell+1}^{L-1} \left( \mathbb{1} + \frac{\partial f_k}{\partial H_{k-1}} \right),
$$

with the factors ordered from the last block down to block $\ell+1$. Expanding the product gives a sum over paths through subsets of the later blocks. The object is the same (the Jacobian of the output with respect to the perturbed state, evaluated at the unperturbed operating point), but there is no inverse and no stability condition. This is why the test covers gain and not stability.

## 4. Where linear response stops: $\alpha_{\text{lin}}$

The relative error of the prediction is

$$
\varepsilon(\alpha) = \frac{\lvert \Delta y(\alpha) - \alpha s \rvert}{\lvert \Delta y(\alpha) \rvert} = \frac{|R(\alpha)|}{|\Delta y(\alpha)|}.
$$

With tolerance $\tau = 0.1$ and the grid of section 6,

$$
\alpha_{\text{lin}} = \min \{ \alpha_k : \varepsilon(\alpha_k) > \tau \}.
$$

If no grid value qualifies, $\alpha_{\text{lin}} = \alpha_{\max}$ and the item is flagged `lin_never_off`.

## 5. Where the steer takes effect: $\alpha_{\text{flip}}$

$$
\alpha_{\text{flip}} = \min \{ \alpha_k : \mathrm{sign}\, y(\alpha_k) \ne \mathrm{sign}\, y_0 \}.
$$

The reported quantity per item is

$$
\rho = \frac{\alpha_{\text{lin}}}{\alpha_{\text{flip}}} .
$$

$\rho \ge 1$ means the linear prediction was still within 10% when the output changed sign. The claim is that this holds for the median item.

## 6. The grid, and items with bounds

The grid has 40 values, $\alpha_k = 10^{-2 + 3k/39}$ for $k = 0, \dots, 39$, so neighbours differ by the factor $g = 10^{3/39} \approx 1.194$. Both strengths are grid values, so $\rho = g^{m}$ for an integer $m$: the possible values near 1 are $\dots, 0.70, 0.84, 1, 1.19, 1.43, \dots$

Two kinds of item carry a bound instead of a value:

| Case | What is known | Value used |
|---|---|---|
| never flips | $\alpha_{\text{flip}} > \alpha_{\max} = 10$ | $\rho = \alpha_{\text{lin}} / 10$, an upper bound |
| `lin_never_off` | $\alpha_{\text{lin}} > 10$ | $\rho = 10 / \alpha_{\text{flip}} \ge 1$, a lower bound |

The median over all items is exact as long as every upper-bound item lies below it and every lower-bound item lies above it. Otherwise the median is itself only a bound.

## 7. Leading-order estimate of $\rho$ (not used by the script)

Let $c = \frac{d^2 y}{d\alpha^2}\big|_0$ be the curvature along the steer, so $R(\alpha) = \tfrac{1}{2} c\, \alpha^2 + O(\alpha^3)$. For small $\alpha$,

$$
\varepsilon(\alpha) \approx \frac{|c|}{2|s|}\, \alpha
\quad\Longrightarrow\quad
\alpha_{\text{lin}} \approx \frac{2 \tau |s|}{|c|}.
$$

If the steer pushes the readout towards zero ($s\, y_0 < 0$), linear theory itself predicts a flip at

$$
\alpha_{\text{flip}}^{\text{lin}} = \frac{|y_0|}{|s|}.
$$

If $s\, y_0 > 0$, linear theory predicts no flip at any strength. Combining the two estimates,

$$
\rho \approx \frac{2\tau\, s^2}{|c|\,|y_0|}.
$$

Three consequences:

1. $\rho \ge 1$ is roughly the condition $\dfrac{|c|\,|y_0|}{s^2} \le 2\tau = 0.2$. The left side is a dimensionless measure of how nonlinear the response is over the distance the readout has to travel.
2. $\rho$ scales as $1/|y_0|$. An item whose unsteered readout is near zero has a large $\rho$ for any model. This is the reason for the second number, the median over the 125 items with the largest $|y_0|$.
3. $\rho$ is proportional to $\tau$ at this order. A 20% tolerance would roughly double it.

These hold only while the quadratic term dominates the remainder. At early layers the higher-order terms need not be small at $\alpha_{\text{flip}}$.

## 8. Toy model: steering just before the final layer norm (not used by the script)

Suppose only the final layer norm and the unembedding lay between the steer and the readout. Write $\tilde z$ for a vector with its mean over the $D$ components removed. The layer norm with gain $\gamma$ and bias $\beta$, followed by the readout direction $w$ (the difference of the two unembedding rows), gives

$$
y = \frac{u \cdot \tilde h}{\lVert \tilde h \rVert} + b, \qquad u = \sqrt{D}\,(w \odot \gamma), \quad b = w \cdot \beta .
$$

Only the last position matters here. Define

$$
r = \frac{\lVert \tilde d \rVert}{\lVert \tilde h \rVert}, \qquad
\kappa = \cos(\tilde h, \tilde d), \qquad
a = \frac{u \cdot \tilde d}{\lVert \tilde h \rVert}, \qquad
y_0' = y_0 - b .
$$

Then the steered readout is exactly

$$
y(\alpha) - b = \frac{y_0' + \alpha\, a}{\sqrt{1 + 2 \alpha \kappa r + \alpha^2 r^2}} .
$$

Expanding the square root to second order gives

$$
s = a - \kappa r\, y_0', \qquad
\tfrac{1}{2} c = -\,a\, \kappa r + \tfrac{1}{2}\, y_0'\, r^2 \left( 3\kappa^2 - 1 \right).
$$

What the toy model says:

- By the normalisation of section 2, $r \approx 1$. The numerator is exactly linear in $\alpha$; all the nonlinearity comes from the growth of the norm in the denominator.
- If the steer is nearly orthogonal to the residual ($\kappa \approx 0$) and aligned with the readout ($|a| \gg |y_0'|$), then $|c|/s^2 \approx |y_0'|/a^2$ and the condition of section 7 becomes $(y_0'/a)^2 \lesssim 0.2$. That is $\alpha_{\text{flip}}^{\text{lin}} \lesssim 0.45$: the claim holds when the flip needs less than about half the residual norm.
- As $\alpha \to \infty$, $y \to b + u \cdot \tilde d / \lVert \tilde d \rVert$. The output is then set by the steering direction alone. If that limit has the same sign as $y_0$ and the path there does not cross zero, the item never flips.

This toy model leaves out block 11 for a steer at layer 10, and all later blocks for earlier layers, including the effect of the steer at other positions through attention. It gives the best case, and it is the reason I expected $\rho$ to be larger at late layers.

## 9. What the formula for $s$ can be decomposed into (not yet computed)

$s = \langle G, \mathbf{1}_T d^\top \rangle$ is not a closed form. $G$ depends on the prompt through the attention patterns, the MLP gates and the layer-norm scales, in the same way that $\Phi$ in the circuit depends on the fixed point. Given the operating point, $s$ splits in three ways.

### 9.1 By position

Write $g_t = \nabla_{h_{\ell,t}} F_\ell$ for row $t$ of $G$. Then

$$
s = \sum_{t=1}^{T} s_t, \qquad s_t = g_t \cdot d .
$$

$s_t$ is the part of the effect that enters at position $t$. The last position reaches the readout directly. Every earlier position reaches it only through the attention of later blocks. The backward pass already yields all $g_t$; the script sums them.

### 9.2 By direction

Let $\hat g = \sum_t g_t \in \mathbb{R}^D$. Then

$$
s = \hat g \cdot d = \lVert \hat g \rVert\, \lVert d \rVert\, \eta, \qquad \eta = \cos(\hat g, d).
$$

For a fixed norm, the steer with the largest linear effect is $d \propto \hat g$. The efficiency $\eta$ says how much of that maximum the mean-difference vector achieves. A steer orthogonal to $\hat g$ has no linear effect at all, and its whole response is nonlinear.

For all logits at once, the Jacobian is a matrix $J \in \mathbb{R}^{V \times D}$ per position, and the linear response is $\alpha J d$. Its singular vectors are the directions the output is most sensitive to. They play the role of the response modes of the circuit matrix, and the components of $J d$ outside the target readout are the linear prediction of the off-target effects.

### 9.3 By path

Expanding the product of section 3, the term that takes the identity in every factor is the direct path: the steer at the last position goes unchanged to the final layer norm and the unembedding. All other terms pass through at least one later block.

$$
s = s_{\text{direct}} + s_{\text{indirect}}, \qquad
s_{\text{direct}} = \frac{\partial y}{\partial h_{L-1,T}} \cdot d .
$$

$s_{\text{direct}}$ has the closed form of section 8, $s_{\text{direct}} = a - \kappa r\, y_0'$, with $r$, $\kappa$ and $a$ now taken relative to the final residual $h_{L-1,T}$ and not to the residual at the steered layer.

This is the counterpart of the series $\sum_{n \ge 0} (\Phi W)^n$ in the circuit: the $n = 0$ term is the feedforward gain, and the higher terms are the paths through the recurrent weights.

**Hypothesis H1 (to test).** Define $\varphi = s_{\text{direct}} / s$. Linear response reaches the flip strength where the direct path dominates. In numbers: $\varphi$ is close to 1 at layer 10 and falls at earlier layers, and across items $\rho$ increases with $\varphi$. The hypothesis is wrong if $\varphi$ is similar across layers, or if $\rho$ does not depend on it.

**Result: H1 is not supported** (section 12.3).

## 10. Where the curvature comes from (not yet computed)

The map $F_\ell$ would be exactly linear in $H_\ell$ if three things were held at their unsteered values: the attention patterns, the layer-norm scales, and the slopes of the MLP nonlinearity. These are the only sources of the remainder $R(\alpha)$.

At second order the split is exact. The second derivative of a composition, $(f \circ g)'' = f''\,(g')^2 + f'\, g''$, contains the second derivative of one component at a time, with linear propagation before and after it. So

$$
c = c_{\text{attention}} + c_{\text{layer norm}} + c_{\text{MLP}},
$$

where each term is the curvature that remains when the other two kinds of component are replaced by their linearisation. Beyond second order the three mix.

This gives a way to ask which nonlinearity breaks linear response at layer 6, where the result is worse than at layer 4 and I have no explanation. In the toy model of section 8, $c$ is all layer norm.

## 11. A second perturbation: swapping two tokens (planned, not run)

### 11.1 The perturbation

Let tokens $a$ and $b$ sit at positions $i < j$, with token embeddings $e_a, e_b$. Position embeddings are added separately and do not change. Swapping the two tokens changes the embedding input $E \in \mathbb{R}^{T \times D}$ by

$$
\Delta E = (\delta_i - \delta_j)\,(e_b - e_a)^\top ,
$$

where $\delta_t$ is the unit vector of position $t$. Compare with the steer $\mathbf{1}_T d^\top$:

| | Steer | Swap |
|---|---|---|
| Where | output of block $\ell$ | embedding input, before block 0 |
| Positions | all, same sign | two, opposite signs |
| Strength | free, $\alpha \in [0.01, 10]$ | only $\alpha = 1$ is a real sentence |
| Size | $\alpha$ times the residual norm | about the norm of a token embedding, at two positions |

### 11.2 Linear prediction

With $g_t = \partial y / \partial e_t$ the gradient of the readout with respect to the embedding at position $t$,

$$
\Delta y_{\text{pred}} = (g_i - g_j) \cdot (e_b - e_a).
$$

The prediction vanishes if the model is equally sensitive to the direction $e_b - e_a$ at both positions. The path $E + \alpha\, \Delta E$ for $\alpha \in [0, 1]$ interpolates between the two sentences, so $\alpha_{\text{lin}}$ is defined as in section 4, and the question is whether $\alpha_{\text{lin}} \ge 1$.

### 11.3 Separating size from interaction

A swap is two replacements at once. Let $y_i$ be the readout with only position $i$ replaced ($a \to b$), $y_j$ with only position $j$ replaced ($b \to a$), and $y_{ij}$ with both. Any additive theory, linear response included, predicts $y_{ij} - y_0 = (y_i - y_0) + (y_j - y_0)$. The interaction is what is left:

$$
I_{ij} = y_{ij} - y_i - y_j + y_0 .
$$

At leading order it is the cross-position curvature,

$$
I_{ij} \approx \Delta_i^\top \frac{\partial^2 y}{\partial e_i\, \partial e_j}\, \Delta_j,
\qquad \Delta_i = e_b - e_a, \quad \Delta_j = e_a - e_b .
$$

So there are two separate ways for linear response to fail on a swap:

1. Each single replacement is already too large (the size effect).
2. The two replacements interact (the term $I_{ij}$).

The size of the perturbation does not depend on $j - i$. The number of tokens between $a$ and $b$ can therefore act only through $g_i - g_j$ in the linear term and through $I_{ij}$. Its dependence on $j - i$ is the measurable form of the question whether distance matters.

### 11.4 Design

Prompts of the form "Mary gave the book to John. The book now belongs to", with readout $y = \mathrm{logit}(\text{" John"}) - \mathrm{logit}(\text{" Mary"})$ and single-token names. Swapping the two names should flip the sign of $y$ by construction, so the swap at $\alpha = 1$ is itself the point where the perturbation takes effect. Templates with different numbers of tokens between the names give the dependence on $j - i$.

Per item: $y_0$, $y_i$, $y_j$, $y_{ij}$, the linear prediction, the relative error at $\alpha = 1$, $\alpha_{\text{lin}}$ along the interpolation, and $I_{ij}$.

### 11.5 Expectation, before any run

In the steering test, linear response broke at a median $\alpha$ of 0.01 to 0.05 at layers 2 to 6. A swap is a perturbation of relative size about 1 at the earliest possible layer. I therefore expect $\alpha_{\text{lin}}$ well below 1 for most items, with the linear prediction getting the sign of the change right at best. This is an extrapolation from the first experiment and has to be fixed as a number before the swap experiment runs.

## 12. What the run over all layers showed (post-hoc)

600 items, 50 prompts × 12 layers, in `results_all_layers/`. All numbers are medians over the 50 items of a layer unless stated. None of this was predicted in advance, except H1.

### 12.1 The two strengths

| Layers | $\alpha_{\text{lin}}$ | $\alpha_{\text{flip}}$ | $\rho$ |
|---|---|---|---|
| 0 to 6 | 0.01 to 0.06 | 0.2 to 2 (57 items never flip) | 0.01 to 0.2 |
| 7 to 9 | 0.02 to 0.06 | 0.04 to 0.05 | 0.5, 0.8, 1.4 |
| 10 | 0.10 | 0.04 | 2.4 |
| 11 | 0.49 | 0.02 | 22 |

Linear response stops at a similar strength at layers 0 to 9. The layers differ in where the output flips.

### 12.2 The estimate of section 7

From layer 7 on, the relative error of every item grows in proportion to $\alpha$, as a second-order remainder should. The estimate $\rho \approx 2\tau / N$, with no fitted parameter, is within a factor of 2 of the measured $\rho$ for 74% to 92% of the items at layers 7 to 10. At layers 0 to 6 it holds for 20% to 56%.

At layer 11 it fails for every item, and the closed form of section 8 says why. With $\kappa \approx 0$ (measured: $-0.006$) the expansion is

$$
\Delta y = \alpha\, a \;-\; \tfrac{1}{2}\, y_0'\, r^2 \alpha^2 \;-\; \tfrac{1}{2}\, a\, r^2 \alpha^3 + \dots,
\qquad
\varepsilon(\alpha) \approx \frac{|y_0'|}{2|a|}\, r^2 \alpha + \tfrac{1}{2}\, r^2 \alpha^2 .
$$

Here $|y_0'|/|a| \approx 0.05$, so the second-order term is small and the third-order term takes over above $\alpha \approx 0.05$. Then

$$
\alpha_{\text{lin}} \approx \frac{\sqrt{2\tau}}{r} = \frac{0.447}{1.06} = 0.42 ,
$$

the same for every item. The measured median is 0.49, the next grid value above 0.42. So at layer 11 the limit of linear response is set by the growth of the norm under the final layer norm, and does not depend on the prompt.

### 12.3 The decompositions of section 9

| Layer | $\varphi$ (direct-path share) | last-position share | $\cos(\hat g, v)$ | $\lvert s \rvert$ |
|---|---|---|---|---|
| 0 to 5 | 0.23 to 0.42 | 0.19 to 0.73 | 0.03 to 0.13 | 1.1 to 6.8 |
| 6 | 0.34 | 0.50 | 0.19 | 11 |
| 7 | 0.27 | 0.51 | 0.40 | 23 |
| 8 | 0.49 | 0.64 | 0.38 | 20 |
| 9 | 0.71 | 0.78 | 0.35 | 19 |
| 10 | 0.99 | 0.90 | 0.31 | 20 |
| 11 | 1 | 1 | 0.34 | 35 |

**H1 is not supported.** $\rho$ starts to rise at layer 7, where $\varphi$ is 0.27, as low as at the early layers. Within a layer, the rank correlation between $\rho$ and $\varphi$ lies between $-0.37$ and $+0.20$.

**What changes at layer 7 is the alignment.** Section 9.2 gives $s = \lVert \hat g \rVert\, \lVert d \rVert\, \eta$, so the flip strength that linear theory predicts is

$$
\alpha_{\text{flip}}^{\text{lin}} = \frac{|y_0|}{|s|} = \frac{|y_0|}{\lVert \hat g \rVert\, \bar r_\ell\, |\eta|} .
$$

It is inversely proportional to the alignment $\eta$ between the steer and the gradient of the readout. That alignment jumps from 0.19 at layer 6 to 0.40 at layer 7. From there on the flip needs 2% to 5% of the residual norm, which is inside the range where linear response holds at any layer. Below layer 7 it needs 7% to 80%, which is outside it. Layer 6 is the borderline case: its predicted flip strength (0.067) is not far above that of the late layers, but its curvature is the largest of all layers, so linear response already stops at 0.012. This is an observation on one concept and one readout. Why the alignment jumps there is not explained.

### 12.4 Predicting the flip

- **Linear, $|y_0|/|s|$:** within a factor of 2 for 86% to 100% of the items at layers 7 to 11, and for 34% to 56% at layers 0 to 6. At any layer it is right for nearly every item when it predicts a flip below 0.03. When it is wrong, the output flips later than predicted or never.
- **Quadratic (root of $y_0 + s\alpha + \tfrac12 c\alpha^2$):** no better where linear works, and at layers 1 to 7 it predicts "no flip" for 9 to 27 items that do flip. The second-order term alone overcorrects.
- **Direct path (the closed form of section 8 applied at any layer):** exact at layer 11 and within a factor of 2 for all items at layers 9 and 10, but for only 8% to 52% at layers 0 to 8, where it is already more than 10% off at $\alpha = 0.01$. Keeping the full nonlinearity of one path is worse than linearising all paths.

### 12.5 Open

- At layers 0 to 6 a steer towards negative does 6 to 60 times worse than a steer towards positive, and every item that never flips is steered towards negative. At layer 6 this is the whole of the dip ($\rho$ = 0.005 against 0.29). The two directions also differ in $|y_0|$ (1.05 against 0.43), which accounts for a factor of about 2 only.
- The curvature split of section 10 would say which nonlinearity turns the response back in that direction.

## 13. What the test does not cover

- Stability: there is no fixed point in depth, so the eigenvalue part of the circuit calculation has no counterpart here.
- Off-target effects: only one readout is measured.
- Other concepts, readout tokens, models, and injection at a single position.
