---
title: "Cheat Sheet: Differential Entropy"
description: One-page exam reference for differential entropy. The tools that turn a Gaussian problem into arithmetic, the key steps of Problem Set 5 Problems 1 to 4, the entropies and rules to know, and the common mistakes.
date: 2026-11-30
lastmod: 2026-11-30
draft: false
tags:
  - information-theory
  - differential-entropy
  - cheat-sheet
---

For Midterm 2: the Gaussian relay question and the squared-error rate distortion bounds are solved with the tools of Section 1. The explanations are in [[differential-entropy|note 6, Differential Entropy]]. $\log$ is base 2 (bits), $\ln$ gives nats. $h$ is differential entropy, $H$ is discrete entropy.

## 1. Tools the exam problems use

| Tool | Formula | Use it when |
|---|---|---|
| Additive noise | ${I(X;Y) = h(Y) - h(Y \mid X)} = {h(Y) - h(Z)}$ | $Y = X + Z$ with $Z$ independent of $X$ |
| Gaussian is largest | ${h(Y) \le \tfrac12\log(2\pi e\,\mathrm{Var}(Y))}$, equality only if Gaussian | Bounding the output term $h(Y)$ |
| Variances add | ${\mathrm{Var}(X + Z) = \mathrm{Var}(X) + \mathrm{Var}(Z)}$ if independent | Finding $\mathrm{Var}(Y)$ |
| Variance of a multiple | ${\mathrm{Var}(aX) = a^2\,\mathrm{Var}(X)}$ | A stage that amplifies, $X_2 = \alpha Y_1$ |
| Sum of Gaussians | Independent Gaussians add to a Gaussian | Showing the bound is reached |
| Scaling | ${h(aX) = h(X) + \log\lvert a\rvert}$, ${h(X + c) = h(X)}$ | A scaled or shifted variable |
| Scaling and $I$ | ${I(aX;Y) = I(X;Y)}$ | Dropping a constant gain |
| Gaussian pair | ${I(X;Y) = -\tfrac12\log(1 - \rho^2)}$ | Jointly Gaussian, correlation $\rho$ |
| Gaussian Markov chain | $X \to Y \to Z$ gives ${\rho_{XZ} = \rho_1\rho_2}$ | Several Gaussian stages in a row |
| Conditioning | ${h(X \mid Y) \le h(X)}$ | Dropping a condition in a bound |

The first four rows in one line. For $Y = X + Z$ with $\mathrm{Var}(X) \le P$ and $Z$ Gaussian of variance $N$, independent of $X$:

$$
\begin{aligned}
I(X;Y) = h(Y) - h(Z) &\le \tfrac12\log\bigl(2\pi e(P+N)\bigr) - \tfrac12\log(2\pi e N) \\
&= \tfrac12\log\bigl(1 + \tfrac{P}{N}\bigr) ,
\end{aligned}
$$

with equality when $X$ is Gaussian with variance $P$.

## 2. Homework patterns

**HW5 P4, Gaussian chain.** $X \to Y \to Z$ jointly Gaussian, correlations $\rho_1$ (for $X,Y$) and $\rho_2$ (for $Y,Z$). Find $I(X;Z)$.

1. Take mean $0$ and variance $1$ for all three, so $\rho_{XZ} = E[XZ]$.
2. $E[X|Y] = \rho_1 Y$, $E[Z|Y] = \rho_2 Y$, and the Markov chain gives $E[XZ|Y] = E[X|Y]\,E[Z|Y]$.
3. $\rho_{XZ} = \rho_1\rho_2\,E[Y^2] = \rho_1\rho_2$.
4. **Answer:** $I(X;Z) = -\tfrac12\log(1 - \rho_1^2\rho_2^2)$, which is at most $I(X;Y)$.

**HW5 P1, find $h$.** Use $h(X) = E[-\ln f(X)]$. The problem uses $\ln$, so the answers are in nats.

- (a) Exponential: $-\ln f = -\ln\lambda + \lambda x$ and $E[X] = \tfrac1\lambda$. **Answer:** $h = 1 - \ln\lambda = \ln\frac{e}{\lambda}$ nats.
- (b) Laplace: $-\ln f = -\ln\frac{\lambda}{2} + \lambda|x|$ and $E|X| = \tfrac1\lambda$. **Answer:** $h = \ln\frac{2e}{\lambda}$ nats, one bit more than (a).
- (c) $X_1 + X_2$, independent Gaussians: the sum is Gaussian with variance $\sigma_1^2 + \sigma_2^2$. **Answer:** $h = \tfrac12\ln\bigl(2\pi e(\sigma_1^2 + \sigma_2^2)\bigr)$ nats.

**HW5 P3, uniform noise.** $Y = X + Z$, $X \in \{0, \pm1, \pm2\}$, $Z$ uniform on $[-1,1]$. Find $C$.

1. $h(Y|X) = h(Z) = \log 2 = 1$ bit, for every $p(x)$.
2. $Y$ lies in $[-3,3]$, so $h(Y) \le \log 6$, with equality only if $Y$ is uniform.
3. $Y$ is uniform when $p_{-2} = p_0 = p_2 = \tfrac13$ and $p_{\pm1} = 0$ (the three output intervals do not overlap).
4. **Answer:** $C = \log 6 - \log 2 = \log 3 \approx 1.58$ bits.

**HW5 P2, determinants.** Show $|\lambda K_1 + \bar\lambda K_2| \ge |K_1|^{\lambda}|K_2|^{\bar\lambda}$.

1. $\mathbf{Z} = \mathbf{X}_\theta$ with $\mathbf{X}_i \sim \mathcal{N}(0,K_i)$ and an independent coin $\theta \sim$ Bernoulli($\lambda$). $\mathbf{Z}$ is a mixture, not Gaussian.
2. $h(\mathbf{Z}|\theta) = \tfrac12\log\bigl((2\pi e)^n|K_1|^{\lambda}|K_2|^{\bar\lambda}\bigr)$.
3. $\mathbf{Z}$ has covariance $\lambda K_1 + \bar\lambda K_2$, so $h(\mathbf{Z}) \le \tfrac12\log\bigl((2\pi e)^n|\lambda K_1 + \bar\lambda K_2|\bigr)$.
4. $h(\mathbf{Z}|\theta) \le h(\mathbf{Z})$, then cancel the common terms.

## 3. Entropies to know

$$
h(X) = -\int_S f(x)\log f(x)\,dx = E\bigl[-\log f(X)\bigr] .
$$

| Distribution | Density | $h$ (bits) |
|---|---|---|
| Uniform, interval of width $a$ | $\tfrac1a$ | $\log a$ |
| Gaussian, variance $\sigma^2$, any mean | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | ${\tfrac12\log(2\pi e\sigma^2)}$ |
| Exponential, rate $\lambda$ | $\lambda e^{-\lambda x}$, $x \ge 0$ | $\log\frac{e}{\lambda}$ |
| Laplace, rate $\lambda$ | $\tfrac12\lambda e^{-\lambda\lvert x\rvert}$ | $\log\frac{2e}{\lambda}$ |
| Jointly Gaussian, covariance $K$ | $n$ variables | ${\tfrac12\log\bigl((2\pi e)^n\lvert K\rvert\bigr)}$ |
| Two Gaussians, variance $\sigma^2$, correlation $\rho$ | ${\lvert K\rvert = \sigma^4(1-\rho^2)}$ | ${\tfrac12\log\bigl((2\pi e)^2\sigma^4(1-\rho^2)\bigr)}$ |

## 4. Rules

| Rule | Statement |
|---|---|
| Mutual information | ${I(X;Y) = h(X) - h(X \mid Y)} = {h(Y) - h(Y \mid X)} = {h(X) + h(Y) - h(X,Y)}$ |
| Conditional entropy | ${h(X \mid Y) = h(X,Y) - h(Y)}$ |
| Never negative | $D(f \Vert g) \ge 0$ and $I(X;Y) \ge 0$ |
| Chain rule | $h(X_1,\ldots,X_n) = \sum_i h(X_i \mid X_1,\ldots,X_{i-1})$ |
| Independence bound | $h(X_1,\ldots,X_n) \le \sum_i h(X_i)$, equality only if independent |
| Vectors | ${h(A\mathbf{X}) = h(\mathbf{X}) + \log\lvert\det A\rvert}$, $A$ invertible |
| Discrete input, continuous output | $I(X;Y) = h(Y) - h(Y \mid X)$, with $h(Y \mid X)$ averaged over $x$ |
| Quantization, bins of width $\Delta$ | $H(X^\Delta) \approx h(X) + \log\frac1\Delta$ |

## 5. Maximum entropy

| Constraint | Largest $h$ | Reached by |
|---|---|---|
| Variance $\sigma^2$ | ${\tfrac12\log(2\pi e\sigma^2)}$ | Gaussian only |
| Mean zero, covariance $K$ | ${\tfrac12\log\bigl((2\pi e)^n\lvert K\rvert\bigr)}$ | $\mathcal{N}(0,K)$ only |
| Values in an interval of width $a$ | $\log a$ | Uniform |

Proof pattern, with $\phi$ the candidate and $g$ any density under the same constraint:

$$
0 \le D(g\|\phi) = -h(g) - \int g\log\phi = -h(g) - \int \phi\log\phi = -h(g) + h(\phi) .
$$

The middle step holds because $\log\phi$ is a constant plus a multiple of $x^2$, and $g$ and $\phi$ have the same variance.

## 6. Checks and common mistakes

- $h$ can be negative (uniform of width $a < 1$). $I$ and $D$ cannot.
- $h(aX) = h(X) + \log|a|$, but $H(aX) = H(X)$ and $I(aX;Y) = I(X;Y)$.
- $2\pi e$ goes inside the logarithm, with the variance $\sigma^2$ and not $\sigma$: $\tfrac12\log(2\pi e\sigma^2)$.
- The entropy of a Gaussian does not depend on its mean.
- Nats and bits: an answer with $\ln$ is in nats. One nat is $\log e \approx 1.44$ bits.
- A sum of independent Gaussians is Gaussian. A mixture of Gaussians is not.
- The bound must match the constraint: fixed variance gives the Gaussian, a fixed interval gives the uniform.
- $\rho = \pm1$ gives $I(X;Y) = \infty$. That is correct for continuous variables.
- Numbers: $\tfrac12\log(2\pi e) \approx 2.047$, $\sqrt{2\pi e} \approx 4.133$, $\log e \approx 1.443$, $\log 3 \approx 1.585$, $\log 6 \approx 2.585$.
