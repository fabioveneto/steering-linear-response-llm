# The mathematics of the steering test

This note states what the scripts compute and what the runs showed. Sections 1 to 6 define the quantities of `steering_test.py` exactly as the script uses them. Sections 7 and 8 are a leading-order estimate and a closed form for the last layer. Sections 1 to 8 were written before the results of the pre-registered run were read. Sections 9 to 12 were written afterwards and are post-hoc: decompositions of the slope (9), the source of the nonlinearity (10), the token-swap test (11), and a summary of what linear response predicts (12). The scripts are in `scripts/`, their outputs in `results/`, and the plots in `notebooks/analysis.ipynb` and `notebooks/analysis_swap.ipynb`.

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

## 9. Decompositions of the slope

$s = \langle G, \mathbf{1}_T d^\top \rangle$ is not a closed form. $G$ depends on the prompt through the attention patterns, the MLP gates and the layer-norm scales, in the same way that $\Phi$ in the circuit depends on the fixed point. Given the operating point, $s$ splits in three ways. The numbers are medians over the 50 items of a layer, from the run over all 12 layers (`results/all_layers/`).

### 9.1 By position

Write $g_t = \nabla_{h_{\ell,t}} F_\ell$ for row $t$ of $G$. Then

$$
s = \sum_{t=1}^{T} s_t, \qquad s_t = g_t \cdot d .
$$

$s_t$ is the part of the effect that enters at position $t$. The last position reaches the readout directly. Every earlier position reaches it only through the attention of later blocks.

### 9.2 By direction

Let $\hat g = \sum_t g_t \in \mathbb{R}^D$. Then

$$
s = \hat g \cdot d = \lVert \hat g \rVert\, \lVert d \rVert\, \eta, \qquad \eta = \cos(\hat g, d).
$$

For a fixed norm, the steer with the largest linear effect is $d \propto \hat g$. The alignment $\eta$ says how much of that maximum the mean-difference vector achieves. The flip strength that linear theory predicts is inversely proportional to it:

$$
\alpha_{\text{flip}}^{\text{lin}} = \frac{|y_0|}{|s|} = \frac{|y_0|}{\lVert \hat g \rVert\, \bar r_\ell\, |\eta|} .
$$

### 9.3 By path

Expanding the product of section 3, the term that takes the identity in every factor is the direct path: the steer at the last position goes unchanged to the final layer norm and the unembedding. All other terms pass through at least one later block.

$$
s = s_{\text{direct}} + s_{\text{indirect}}, \qquad
s_{\text{direct}} = \frac{\partial y}{\partial h_{L-1,T}} \cdot d , \qquad \varphi = \frac{s_{\text{direct}}}{s} .
$$

$s_{\text{direct}}$ has the closed form of section 8, with $r$, $\kappa$ and $a$ taken relative to the final residual $h_{L-1,T}$. This is the counterpart of the series $\sum_{n \ge 0} (\Phi W)^n$ in the circuit: the $n = 0$ term is the feedforward gain, and the higher terms are the paths through the recurrent weights.

### 9.4 What the three give

| Layer | $\varphi$ (direct-path share) | last-position share | $\cos(\hat g, v)$ | $\lvert s \rvert$ |
|---|---|---|---|---|
| 0 to 5 | 0.23 to 0.42 | 0.19 to 0.73 | 0.03 to 0.13 | 1.1 to 6.8 |
| 6 | 0.34 | 0.50 | 0.19 | 11 |
| 7 | 0.27 | 0.51 | 0.40 | 23 |
| 8 | 0.49 | 0.64 | 0.38 | 20 |
| 9 | 0.71 | 0.78 | 0.35 | 19 |
| 10 | 0.99 | 0.90 | 0.31 | 20 |
| 11 | 1 | 1 | 0.34 | 35 |

The alignment jumps from 0.19 at layer 6 to 0.40 at layer 7. From there on the flip needs 2% to 5% of the residual norm, which is inside the range where linear response holds at any layer. Below layer 7 it needs 7% to 80%. Why the alignment jumps there is not explained.

The direct-path share does not explain $\rho$. I had stated the hypothesis that linear response reaches the flip where $\varphi$ is close to 1, before computing $\varphi$. It is not supported: $\rho$ starts to rise at layer 7, where $\varphi$ is 0.27, and within a layer the rank correlation between $\rho$ and $\varphi$ lies between $-0.37$ and $+0.20$.

## 10. Where the nonlinearity comes from

The map $F_\ell$ would be exactly linear in $H_\ell$ if three kinds of module were linear: the layer norms (both in every later block, and the final one), the attention modules, and the MLPs. These are the only sources of the remainder $R(\alpha)$.

At second order the split is exact. The second derivative of a composition, $(f \circ g)'' = f''\,(g')^2 + f'\, g''$, contains the second derivative of one component at a time, with linear propagation before and after it. So

$$
c = c_{\text{attention}} + c_{\text{layer norm}} + c_{\text{MLP}},
$$

where each term is the curvature that remains when the other two kinds are replaced by their linearisation. Beyond second order the three mix.

### 10.1 Measurement (`nonlinearity_split.py`)

A module $f$ with unsteered input $x_0$ is linearised by replacing it with

$$
f_{\text{lin}}(x) = f(x_0) + J_f(x_0)\,(x - x_0),
$$

where the product with the Jacobian is taken by a finite difference, $J_f\,\delta \approx \big(f(x_0 + \epsilon\,\delta) - f(x_0)\big)/\epsilon$ with $\epsilon = 10^{-6}$. Linearising a module leaves the slope $s$ unchanged, which freezing it (for example, fixing the attention pattern) would not.

Running the steered model with one kind nonlinear and the other two linearised gives the remainder $R_X(\alpha)$ of that kind alone, and $c_X / c = R_X(\alpha)/R(\alpha)$ at the smallest strength. With all three linearised the readout equals $y_0 + \alpha s$ to a relative $6 \times 10^{-5}$, and the three shares add up to 1 in the median of every layer (0.995 to 1.002).

### 10.2 Result for the steer

Medians over 50 items, layers 0 to 10:

| Kind left nonlinear | Share of $c$ | Linear theory would hold up to |
|---|---|---|
| MLP | 0.88 to 1.05 | 0.010 to 0.12, the same as the real model at every layer |
| layer norm | −0.02 to +0.19 | 0.24 to 0.59 |
| attention | −0.17 to +0.04 | 0.12 to 0.59 |

So $c \approx c_{\text{MLP}}$ at every layer. The largest layer-norm shares are at layers 9 and 10 (0.14 and 0.19), in line with section 8, where the layer norm is all that is left.

In circuit terms, the MLP is the one place where the network has a rate nonlinearity $\phi$, and the steer shifts its operating point: $\Phi = \mathrm{diag}(\phi')$ is no longer the one the Jacobian was computed with. The curvature is

$$
c_{\text{MLP}} = \sum_{k > \ell} \sum_{t,\, i} \frac{\partial y}{\partial m_{k,t,i}}\; \phi''(z_{k,t,i})\, \big(\dot z_{k,t,i}\big)^2 ,
$$

a sum over later blocks $k$, positions $t$ and hidden units $i$, with $z$ the pre-activation, $m = \phi(z)$, and $\dot z$ its first-order change per unit strength. This sum has not been evaluated term by term, so it is not known which blocks or units dominate, or why layer 6 has the largest curvature.

The model with only the MLPs nonlinear also follows the real one beyond the linear range: it is within 2% to 7% of the real change at $\alpha = 0.1$ at every layer, and it reproduces whether the output flips by $\alpha = 1$ for 94% to 100% of the items at layers 0 to 2 and 5 to 10.

## 11. A second perturbation: swapping two tokens

### 11.1 The test (`swap_test.py`)

50 sentences of the form "Today Mary gave the book to John. The book now belongs to", with readout $y = \mathrm{logit}(\text{expected name}) - \mathrm{logit}(\text{other name})$ and single-token names. For the original sentence $x$ and the sentence with the two names swapped, $x'$, the swap is applied at layer $L$ as the change it induces there:

$$
\Delta H_L = H_L(x') - H_L(x), \qquad
y(\alpha) = F_L\big(H_L(x) + \alpha\, \Delta H_L\big), \qquad
\Delta y_{\text{pred}} = \alpha\, \langle G_L, \Delta H_L \rangle .
$$

$y(1)$ is exactly the readout of $x'$, so the error of the prediction at $\alpha = 1$ says how well the linearised blocks after $L$ reproduce the real change. Compared with the steer $\mathbf{1}_T d^\top$, the perturbation is not the same at all positions, and only $\alpha = 1$ is a real sentence.

### 11.2 Result: the size of the change at each position decides

The median error at the full swap is 122% to 190% at layers 0 to 10 and 1.6% at layer 11.

$\Delta H_L$ has two parts of very different size, and the prediction splits with them, $\langle G_L, \Delta H_L\rangle = g_T \cdot \Delta h_{L,T} + \sum_{t<T} g_t \cdot \Delta h_{L,t}$:

| Part of $\Delta H_L$ | Size $\lVert \Delta h \rVert / \lVert h \rVert$ | Median error of linear theory at $\alpha = 1$ |
|---|---|---|
| last token $T$ | 0.005 (layer 0) to 0.10 (layer 9) | 1% to 13%, at every layer |
| the two swapped tokens | 0.33 to 0.77, at every layer | above 100%, at every layer |

Up to layer 7 the readout changes only through the swapped tokens, and at layer 11 only through the last token. The bound found in the steering test, about a tenth of the residual norm, applies per position, and a changed token is a large change at its own position at every layer. At layers 7 to 10 the last-token part is itself at the edge of the range (5% to 10% of the norm), and only 42% to 64% of the items are within 10% there.

### 11.3 Which kind of module limits the swap (`swap_split.py`)

The split of section 10.1, with the modules linearised around the original sentence. Median relative error at the full swap:

| Kind left nonlinear | Layers 0 to 6 | Layer 7 | Layer 8 | Layer 9 | Layer 10 |
|---|---|---|---|---|---|
| none (full linear theory) | 1.22 to 1.77 | 1.63 | 1.90 | 1.86 | 1.37 |
| MLP | 1.28 to 1.62 | 1.74 | 1.75 | 2.08 | 1.37 |
| layer norm | 1.57 to 1.80 | 1.59 | 1.96 | 2.31 | 1.42 |
| attention | 1.04 to 1.89 | 0.70 | 0.56 | 0.48 | 0.13 |

For the swap the nonlinearity that matters is in attention, and for the steer it is in the MLPs. A steer adds the same small vector at every position, which leaves attention patterns almost unchanged and shifts the operating point of the GELU. A swap exchanges the content of two positions, and the last token has to attend to a different one, which a first-order expansion of attention around the original sentence does not give. Even with attention kept, only 36% of the sentences are within 10% at layer 10.

Limits: GPT-2 small does the task for 23 of the 50 sentences, and the readout changes by a median of 0.79 logits.

## 12. What linear response predicts, and what it does not

600 items, 50 prompts × 12 layers, in `results/all_layers/`. Medians over the 50 items of a layer. The 250 pre-registered items (layers 2, 4, 6, 8, 10) are contained unchanged.

### 12.1 The two strengths

| Layers | $\alpha_{\text{lin}}$ | $\alpha_{\text{flip}}$ | $\rho$ |
|---|---|---|---|
| 0 to 6 | 0.01 to 0.06 | 0.2 to 2 (57 items never flip) | 0.01 to 0.2 |
| 7 to 9 | 0.02 to 0.06 | 0.04 to 0.05 | 0.5, 0.8, 1.4 |
| 10 | 0.10 | 0.04 | 2.4 |
| 11 | 0.49 | 0.02 | 22 |

Linear response stops at a similar strength at layers 0 to 9. The layers differ in where the output flips, and that is set by the alignment of section 9.2.

### 12.2 The estimate of section 7 and the closed form of section 8

From layer 7 on, the relative error of every item grows in proportion to $\alpha$, as a second-order remainder should. The estimate of section 7, with no fitted parameter, is within a factor of 2 of the measured $\rho$ for 74% to 92% of the items at layers 7 to 10, and for 20% to 56% at layers 0 to 6.

At layer 11 the closed form of section 8 is exact (largest difference from the measured curves $6.5 \times 10^{-13}$, `check_last_layer.py`). With $\kappa \approx 0$ (measured: $-0.006$) its expansion is

$$
\Delta y = \alpha\, a \;-\; \tfrac{1}{2}\, y_0'\, r^2 \alpha^2 \;-\; \tfrac{1}{2}\, a\, r^2 \alpha^3 + \dots,
\qquad
\varepsilon(\alpha) \approx \frac{|y_0'|}{2|a|}\, r^2 \alpha + \tfrac{1}{2}\, r^2 \alpha^2 .
$$

Here $|y_0'|/|a| \approx 0.05$, so the second-order term is small and the third-order term takes over above $\alpha \approx 0.05$. Then

$$
\alpha_{\text{lin}} \approx \frac{\sqrt{2\tau}}{r} = \frac{0.447}{1.06} = 0.42 ,
$$

the same for every item. The measured median is 0.49, the next grid value above 0.42. At layer 11 the limit of linear response is set by the growth of the norm under the final layer norm and does not depend on the prompt.

### 12.3 Predicting the flip

- **Linear, $|y_0|/|s|$:** within a factor of 2 for 86% to 100% of the items at layers 7 to 11, and for 34% to 56% at layers 0 to 6. When it is wrong, the output flips later than predicted or never.
- **Quadratic (root of $y_0 + s\alpha + \tfrac12 c\alpha^2$):** no better where linear works, and at layers 1 to 7 it predicts "no flip" for 9 to 27 items that do flip.
- **Direct path (the closed form of section 8 applied at any layer):** exact at layer 11 and within a factor of 2 for all items at layers 9 and 10, but for only 8% to 52% at layers 0 to 8.

### 12.4 Summary

1. Linear response predicts the effect of a perturbation of the residual stream up to about 1% to 10% of the residual norm, at every layer and for both perturbations (steer, and the last-token part of a swap).
2. Whether that range reaches the point where the output flips depends on the alignment of the steer with the gradient of the readout. For this steering vector it does from layer 9 on.
3. Beyond that range the first nonlinearity to matter is the MLPs for a steer and attention for a token swap. No single kind of module can be linearised for both.
4. A changed token is a change of 33% to 77% of the residual norm at its position at every layer, outside the range of linear response.

### 12.5 Open

- At layers 0 to 6 a steer towards negative does 6 to 60 times worse than a steer towards positive, and every item that never flips is steered towards negative. At layer 6 this is the whole of the dip ($\rho$ = 0.005 against 0.29). The two directions also differ in $|y_0|$ (1.05 against 0.43), which accounts for a factor of about 2 only.
- Which blocks' MLPs carry the curvature (the sum of section 10.2), and why the alignment jumps at layer 7.

## 13. What the tests do not cover

- Stability: there is no fixed point in depth, so the eigenvalue part of the circuit calculation has no counterpart here.
- Off-target effects: only one readout is measured, not the full output distribution.
- Other concepts, readout tokens, models, and injection at a single position.
