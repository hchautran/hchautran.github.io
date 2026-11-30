---
title: "Cheat Sheet: Rate Distortion Theory"
description: Exam reference for rate distortion theory. A line-by-line template for finding R(D) from a distortion matrix (Practice Midterm 2, Problem 4), the key steps and answers of every Problem Set 6 problem, the formulas to know, and a list of checks and common mistakes.
date: 2026-11-30
lastmod: 2026-11-30
draft: false
tags:
  - information-theory
  - rate-distortion
  - cheat-sheet
---

Built for solving problems: the Practice Midterm 2 pattern first, then Problem Set 6. Explanations are in [[rate-distortion-theory|note 8, Rate Distortion Theory]]. Logs are base 2. $H(p)$ is the binary entropy (the sheets write $h(p)$), and $h(X)$ is differential entropy.

$$
R(D) = \min_{p(\hat{x}|x)\,:\; E\,d(X,\hat{X}) \,\le\, D} I(X;\hat{X}), \qquad I(X;\hat{X}) = H(X) - H(X|\hat{X}) .
$$

## 1. Exam pattern: $R(D)$ for a distortion matrix

Running example (Practice Midterm 2, Problem 4): $X$ uniform on $\{0,1,2\}$, rows $x$, columns $\hat{x}$,

$$
d(x,\hat{x}) = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix} .
$$

**First, read each column.** For each $\hat{x}$, list the $x$ at distortion $0$ and the $x$ at distortion $1$. Call the counts $n_0$ and $n_1$ (the template below is for a $0/1$ matrix with the same counts in every column; otherwise bound each column separately). *Example:* the cost is $1$ exactly when $x = \hat{x} + 1 \pmod 3$, so $n_0 = 2$ ($x = \hat{x}$ and $x = \hat{x} - 1$) and $n_1 = 1$.

**(a) $R(0)$ with ties.** Only zero-cost pairs may occur. Given $\hat{x}$, the source is one of $n_0$ symbols, so $H(X|\hat{X}) \le \log n_0$ and

$$
R(0) \;\ge\; H(X) - \log n_0 .
$$

Meet it: $\hat{X}$ uniform, and given $\hat{x}$ let $X$ be uniform over its $n_0$ free symbols. Check that $X$ gets the source distribution. *Example:* $R(0) = \log 3 - 1 \approx 0.585$ bits, less than $H(X) = \log 3$.

**(b) Lower bound.** Let $E = d(X,\hat{X})$ and $\delta = \Pr(E = 1) = E\,d(X,\hat{X}) \le D$. $E$ is a function of $(X,\hat{X})$, so

$$
\begin{aligned}
H(X|\hat{X}) &= H(X, E \mid \hat{X}) = H(E \mid \hat{X}) + H(X \mid E, \hat{X}) \\
&\le H(E) + \Pr(E=0)\,H(X \mid E=0, \hat{X}) + \Pr(E=1)\,H(X \mid E=1, \hat{X}) \\
&\le H(\delta) + (1-\delta)\log n_0 + \delta\log n_1 .
\end{aligned}
$$

Line 1: chain rule. Line 2: drop the conditioning on $\hat{X}$ in the first term. Line 3: $E$ is $0$ or $1$, and given $E = k$ and $\hat{x}$ the source is one of $n_k$ symbols. *Example:* $H(X|\hat{X}) \le H(\delta) + (1 - \delta)\cdot 1 + \delta\cdot 0$.

To replace $\delta$ by $D$, show the bound $g(\delta)$ is increasing: $g'(\delta) = \log\frac{1-\delta}{\delta} + \log\frac{n_1}{n_0} \ge 0$ exactly when $\delta \le \frac{n_1}{n_0 + n_1}$. *Example:* $g'(\delta) = \log\frac{1-\delta}{\delta} - 1 \ge 0$ when $\delta \le \tfrac13$. So for $D < \tfrac13$,

$$
I(X;\hat{X}) = \log 3 - H(X|\hat{X}) \;\ge\; \log 3 - H(D) - (1 - D) .
$$

**(c) A joint distribution that meets the bound.** Make each inequality an equality: $E$ independent of $\hat{X}$, $\Pr(E=1) = D$ exactly, and $X$ uniform over its candidates. So take $\hat{X}$ uniform (by symmetry) and the backward channel $p(x|\hat{x})$: probability $\frac{1-D}{n_0}$ for each zero-cost $x$, and $\frac{D}{n_1}$ for each cost-one $x$. *Example:*

| | $x = \hat{x}$ | $x = \hat{x} - 1$ | $x = \hat{x} + 1$ |
|---|---|---|---|
| $p(x \mid \hat{x})$ | $\frac{1-D}{2}$ | $\frac{1-D}{2}$ | $D$ |

Three checks to write down:

1. *Marginal of $X$.* Each $x$ gets $\tfrac13\bigl(\tfrac{1-D}{2} + \tfrac{1-D}{2} + D\bigr) = \tfrac13$.
2. *Distortion.* $\Pr(X = \hat{X} + 1) = D$.
3. *Entropy.* $H(X|\hat{X}) = H\bigl(\tfrac{1-D}{2}, \tfrac{1-D}{2}, D\bigr) = H(D) + (1 - D)$: first “error or not”, then a fair coin between the two free symbols.

So $R(D) = \log 3 - H(D) - (1 - D)$ for $0 \le D < \tfrac13$. If the source is not uniform, solve for $p(\hat{x})$ from $\sum_{\hat{x}} p(\hat{x})\,p(x|\hat{x}) = p(x)$.

**(d) $R(D) = 0$ for $D \ge D_{\max}$.**

$$
D_{\max} = \min_{\hat{x}} \sum_x p(x)\,d(x,\hat{x}) \quad (\text{smallest } p\text{-weighted column sum}).
$$

Output that $\hat{x}$ always. A constant carries no information, so $R(D_{\max}) = 0$, and $R$ is never negative and never increases with $D$. *Example:* every column has one $1$, so every column sum is $\tfrac13$. $\hat{X} = 0$ is wrong only when $X = 1$. Check: the formula of (c) is $0$ at $D = \tfrac13$, because $H(\tfrac13) = \log 3 - \tfrac23$.

## 2. Homework patterns

**HW6 P1, infinite distortion.** Fair coin, $d(1,0) = 1$, $d(0,1) = \infty$.
- $\infty$ forces $p(\hat{x} = 1 \mid x = 0) = 0$. One free number: $a = \Pr(\hat{X} = 0 \mid X = 1)$. Distortion $\tfrac12 a \le D$.
- $I = H(\hat{X}) - H(\hat{X}|X) = H\bigl(\tfrac{1-a}{2}\bigr) - \tfrac12 H(a)$. Convex in $a$ and $0$ at $a = 1$, so nonincreasing: take $a = 2D$.
- **Answer:** $R(D) = H\bigl(\tfrac12 - D\bigr) - \tfrac12 H(2D)$ for $D \le \tfrac12$, and $0$ beyond. At $D = \tfrac14$ it is $0.311$ bits.

**HW6 P2, uniform on $m$ symbols, Hamming.** This is Section 1 with $n_0 = 1$, $n_1 = m - 1$.
- Fano: $H(X|\hat{X}) \le H(\delta) + \delta\log(m-1)$. Derivative $\log\frac{1-\delta}{\delta} + \log(m-1) \ge 0$ when $\delta \le 1 - \tfrac1m$.
- Test channel: $\hat{X}$ uniform, $x = \hat{x}$ with probability $1 - D$, each other $x$ with probability $\frac{D}{m-1}$.
- **Answer:** $R(D) = \log m - H(D) - D\log(m-1)$ for $D \le 1 - \tfrac1m$, and $0$ beyond. With $m = 2$: $1 - H(D)$.

**HW6 P3, erasure distortion.** Fair coin, $\hat{x} \in \{0, e, 1\}$, wrong bit costs $\infty$, erasure costs $1$.
- Each bit is kept or erased, so the distortion is $\Pr(\hat{X} = e) \le D$.
- $H(X|\hat{X}) = \Pr(\hat{X} = e)\,H(X \mid \hat{X} = e) \le D \cdot 1$, so $I \ge 1 - D$. Met by erasing each bit with probability $D$, independently of its value.
- **Answer:** $R(D) = 1 - D$ for $0 \le D \le 1$. Simple scheme: store the first $(1-D)n$ bits exactly, erase the rest.

**HW6 P4, squared-error bounds.** Mean $0$, variance $\sigma^2$, any density.
- Lower: $I = h(X) - h(X - \hat{X} \mid \hat{X}) \ge h(X) - h(X - \hat{X}) \ge h(X) - \tfrac12\log(2\pi e D)$.
- Upper: $R(D)$ is a minimum, so any allowed test channel bounds it. With $\hat{X} = c(X + Z)$, $c = \frac{\sigma^2 - D}{\sigma^2}$, $\operatorname{Var} Z = N = \frac{D\sigma^2}{\sigma^2 - D}$: $\ E(X - \hat{X})^2 = D$ and $I = h(X + Z) - h(Z) \le \tfrac12\log\bigl(1 + \tfrac{\sigma^2}{N}\bigr) = \tfrac12\log\frac{\sigma^2}{D}$.
- **Answer:** $h(X) - \tfrac12\log(2\pi e D) \le R(D) \le \tfrac12\log\frac{\sigma^2}{D}$. The Gaussian is the hardest source to describe.

**HW6 P5, separation with distortion.**
- (a) Pick $R(D) < R < C$. Source code: $2^{nR}$ indices, distortion at most $D + \epsilon$. Channel code: error at most $\epsilon$ for every index (maximal error). Total distortion at most $D + \epsilon + \epsilon\,d_{\max}$.
- (b) $V^n \to X^n \to Y^n \to \hat{V}^n$ is a Markov chain, so

$$
n\,R(D) \;\le\; I(V^n;\hat{V}^n) \;\le\; I(X^n;Y^n) \;\le\; n\,C .
$$

Reasons in order: the converse inequality (i.i.d. source, distortion $D$), data processing, $n$ uses of a memoryless channel. So $C \ge R(D)$.

## 3. Formulas to know

| Source and distortion | $R(D)$ | Zero for $D \ge$ |
|---|---|---|
| Bernoulli($p$), Hamming | ${H(p) - H(D)}$ | $\min\{p, 1-p\}$ |
| Uniform on $m$ symbols, Hamming | ${\log m - H(D) - D\log(m-1)}$ | $1 - \tfrac1m$ |
| $\mathcal{N}(0,\sigma^2)$, squared error | $\tfrac12\log\frac{\sigma^2}{D}$ | $\sigma^2$ |

- **Coin test channel:** BSC from $\hat{X}$ to $X$ with flip probability $D$ and $\Pr(\hat{X} = 1) = \frac{p - D}{1 - 2D}$.
- **Gaussian test channel:** $X = \hat{X} + Z$ with $\hat{X} \sim \mathcal{N}(0, \sigma^2 - D)$ and independent $Z \sim \mathcal{N}(0, D)$. Turned around, $D(R) = \sigma^2\,2^{-2R}$.
- **Reverse water-filling** (independent Gaussians, total squared error $D$): $R(D) = \sum_i \tfrac12\log\frac{\sigma_i^2}{D_i}$ with $D_i = \min\{\lambda, \sigma_i^2\}$ and $\sum_i D_i = D$. Variances $4$ and $1$: $D = 1$ gives $\lambda = \tfrac12$, $R = 2$ bits. $D = 3$ gives $D_2 = 1$, $D_1 = 2$, $R = 0.5$ bits.
- **Shape:** $R(D)$ is nonincreasing and convex in $D$.
- **Converse:** any $\hat{X}^n$ within distortion $D$ of an i.i.d. source has $I(X^n;\hat{X}^n) \ge n\,R(D)$, from

$$
\begin{aligned}
nR \ge H(W) \ge I(X^n;\hat{X}^n) &\ge \textstyle\sum_{i} I(X_i;\hat{X}_i) \ge \sum_i R(D_i) \\
&\ge n\,R\bigl(\tfrac1n\textstyle\sum_i D_i\bigr) \ge n\,R(D) .
\end{aligned}
$$

- **Source over a channel:** distortion $D$ is possible if $C > R(D)$ and impossible if $C < R(D)$. Best distortion: solve $R(D) = C$. Fair coin over BSC(0.11): $C = 0.5$, so $D = 0.11$.

| $p$ | 0.1 | 0.11 | 0.2 | 0.25 | $\tfrac13$ | 0.5 |
|---|---|---|---|---|---|---|
| $H(p)$ | 0.469 | 0.500 | 0.722 | 0.811 | 0.918 | 1 |

$\log 3 \approx 1.585$, $\ \log 3 - 1 \approx 0.585$, $\ H(\tfrac13) = \log 3 - \tfrac23$.

## 4. Checks and common mistakes

- **$R(0)$ is not always $H(X)$.** With ties (a row with several zeros) it is smaller. $R(0) = H(X)$ only when $\hat{x} = x$ is the only free choice.
- **State the range of $D$.** Every formula holds up to $D_{\max}$, and $R(D) = 0$ beyond it.
- **Do not replace $\delta$ by $D$ without the derivative.** The bound must be increasing in $\delta$ on the range.
- **Check both ends.** The formula should give $R(0)$ at $D = 0$ and $0$ at $D = D_{\max}$.
- **Check the test channel.** It must give $X$ the source distribution, have distortion $D$, and give the claimed $H(X|\hat{X})$.
- **An $\infty$ entry means probability zero** for that pair, not a large cost.
- **Lower bound versus upper bound.** A lower bound must hold for every allowed $p(\hat{x}|x)$. One test channel only gives an upper bound.
- **Which $H$.** The sheets' $h(p)$ is the binary entropy $H(p)$ here. $h(X)$ here is differential entropy.
- **Units.** $\log_2$ gives bits. $H(p)$ is at most $1$ bit, reached at $p = \tfrac12$.
