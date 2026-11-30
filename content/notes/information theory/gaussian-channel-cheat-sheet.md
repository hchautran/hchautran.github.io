---
title: "Cheat Sheet: The Gaussian Channel"
description: One-page exam reference for the Gaussian channel. A worked template for chains of Gaussian stages (Practice Midterm 2 Problem 2), the key steps and answers of the Problem Set 5 problems, the capacities to know, the water-filling recipe, and common mistakes.
date: 2026-11-30
lastmod: 2026-11-30
draft: false
tags:
  - information-theory
  - gaussian-channel
  - cheat-sheet
---

A sheet for solving Gaussian channel problems: Practice Midterm 2 first, Problem Set 5 second. The explanations are in [[gaussian-channel|note 7, The Gaussian Channel]]. All logarithms are base 2. SNR means signal power divided by noise power.

## 1. Exam pattern: a chain of Gaussian stages

Every chain of linear stages with Gaussian noises is one Gaussian channel. The left column works on any chain. The right column is Practice Midterm 2, Problem 2: $Y_1 = X_1 + Z_1$, $X_2 = \alpha Y_1$, $Y_2 = X_2 + Z_2$, noise variances $N_1, N_2$, power constraints $P_1, P_2$.

| Step | On any chain | Practice Problem 2 |
|---|---|---|
| 1. Power at each point | Variances of independent terms add. Scaling by $\alpha$ multiplies power by $\alpha^2$. | $E[Y_1^2] = P_1 + N_1$, $\ E[X_2^2] = \alpha^2(P_1 + N_1)$ |
| 2. Find the scaling **(a)** | Set $\alpha^2 \times (\text{power going in})$ equal to the power allowed | $\alpha = \sqrt{\frac{P_2}{P_1 + N_1}}$ |
| 3. Carry everything to the output | Write the output as $(\text{gain}) \times X + (\text{total noise})$ | $Y_2 = \alpha X_1 + (\alpha Z_1 + Z_2)$ |
| 4. Two powers at the output | Signal power, and total noise power (independent noises add) | signal $\alpha^2 Q$ with $Q = E[X_1^2]$, noise $\alpha^2 N_1 + N_2$ |
| 5. Capacity for fixed parameters | $I = h(\text{output}) - h(\text{total noise}) \le \tfrac12\log(1 + \text{SNR})$ | $I(X_1;Y_2) \le \tfrac12\log\left(1 + \frac{\alpha^2 Q}{\alpha^2 N_1 + N_2}\right)$ |
| 6. Choose the free parameters | Check that the SNR grows with each one, then use the largest value allowed | $\alpha^2 = \frac{P_2}{Q + N_1}$ gives $\text{SNR} = \frac{P_2 Q}{P_2 N_1 + N_2(Q + N_1)}$, growing in $Q$, so $Q = P_1$ |
| 7. Limits **(c)** | Divide the top and bottom of the SNR by the quantity that grows | $\frac{P_1}{N_1 + (P_1 N_2 + N_1 N_2)/P_2} \to \frac{P_1}{N_1}$ |

**Why the Gaussian input is best (one line for step 5).** The total noise is Gaussian and independent of $X_1$, the output has mean square at most signal power plus noise power, and a Gaussian has the largest entropy for a given mean square. Equality holds for a Gaussian $X_1$.

**Answer to (b).** With the link ratios $S_1 = \frac{P_1}{N_1}$ and $S_2 = \frac{P_2}{N_2}$,

$$
C = \tfrac12\log\left(1 + \frac{P_1 P_2}{P_1 N_2 + P_2 N_1 + N_1 N_2}\right) = \tfrac12\log\left(1 + \frac{S_1 S_2}{S_1 + S_2 + 1}\right) .
$$

**Answer to (c) and how to read a limit.**

$$
\lim_{P_2 \to \infty} C = \tfrac12\log\left(1 + \frac{P_1}{N_1}\right) .
$$

With unlimited power on the second link its noise $Z_2$ becomes negligible, the receiver effectively sees $Y_1$, and what remains is the first channel alone. The formula is symmetric in $S_1$ and $S_2$, so $P_1 \to \infty$ leaves the second channel alone, $\tfrac12\log\left(1 + \frac{P_2}{N_2}\right)$.

**Facts worth a sentence in the answer.** The ratio $\frac{S_1S_2}{S_1+S_2+1}$ is smaller than both $S_1$ and $S_2$, so the chain is worse than either link and worse than $\min(C_1, C_2)$: the amplifier scales the first noise along with the signal. A relay that decodes and re-encodes reaches $\min(C_1, C_2)$.

## 2. Homework patterns

**Two looks, $Y_1 = X + Z_1$, $Y_2 = X + Z_2$ (HW5 P5).** $I(X;Y_1,Y_2) = h(Y_1,Y_2) - h(Z_1,Z_2)$, and a Gaussian pair has the largest entropy for its covariance, so $C = \tfrac12\log\frac{|K_Y|}{|K_Z|}$ with $X \sim \mathcal{N}(0,P)$. Here $K_Y$ has $P + N$ on the diagonal and $P + \rho N$ off it, so $|K_Y| = N(1-\rho)\bigl(2P + N(1+\rho)\bigr)$ and $|K_Z| = N(1-\rho)\,N(1+\rho)$.

$$
C = \tfrac12\log\left(1 + \frac{2P}{N(1+\rho)}\right) .
$$

Shortcut: average the looks. $\frac{Y_1+Y_2}{2} = X + \frac{Z_1+Z_2}{2}$ has noise variance $\frac{N(1+\rho)}{2}$.

| Case | Argument | Capacity |
|---|---|---|
| $\rho = 1$ | $Y_2 = Y_1$, the second look is a copy | $\tfrac12\log\left(1 + \frac{P}{N}\right)$ |
| $\rho = 0$ | Averaging halves the noise power | $\tfrac12\log\left(1 + \frac{2P}{N}\right)$ |
| $\rho = -1$ | $Y_1 + Y_2 = 2X$, the noise cancels | $\infty$ |

At $\rho = \pm 1$ the determinant of $K$ is zero, so argue directly as in the table.

**Impulse versus spread power (HW5 P8).** (a) All power at time 1: the other inputs are zero and their outputs are pure noise, so $I(X^n;Y^n) = I(X_1;Y_1) \le \tfrac12\log\left(1 + \frac{nP}{N}\right)$. (b) With $P_i = E X_i^2$, the parallel-channel bound and then Jensen for the concave $\log$:

$$
\frac1n I(X^n;Y^n) \le \frac1n\sum_{i=1}^n \tfrac12\log\left(1 + \frac{P_i}{N}\right) \le \tfrac12\log\left(1 + \frac{P}{N}\right) .
$$

Equality in (b) for independent $X_i \sim \mathcal{N}(0,P)$. Per transmission (a) gives $\frac{1}{2n}\log\left(1 + \frac{nP}{N}\right)$, which is smaller unless $n = 1$, since $(1+x)^n \ge 1 + nx$.

**Water-filling with costs, $\beta_1 P_1 + \beta_2 P_2 \le \beta$ (HW5 P7).** The gain per unit of cost, $\frac{1}{2\beta_i(N_i + P_i)}$, is equal for the channels in use, so $\beta_i(N_i + P_i) = \nu$:

$$
P_i = \left(\frac{\nu}{\beta_i} - N_i\right)^+, \qquad \text{money spent } \ \beta_i P_i = (\nu - \beta_i N_i)^+ .
$$

This is water-filling with bottom heights $\beta_i N_i$ and total water $\beta$. (a) Both channels are used when $\beta > |\beta_1 N_1 - \beta_2 N_2|$. (b) With $\beta_1 = 1$, $\beta_2 = 2$, $N_1 = 3$, $N_2 = 2$, $\beta = 10$: heights $3$ and $4$, $(\nu - 3) + (\nu - 4) = 10$ gives $\nu = 8.5$, money $5.5$ and $4.5$, so $P_1 = 5.5$, $P_2 = 2.25$ and $C \approx 0.751 + 0.544 = 1.295$ bits.

**Fading with side information, $Y = XV + Z$ (HW5 P6).** Expand $I(X;Y,V)$ in both orders. $I(X;V) = 0$ because $V$ is independent of $X$, and $I(X;V|Y) \ge 0$:

$$
I(X;Y|V) = I(X;Y) + I(X;V|Y) \ge I(X;Y) .
$$

## 3. Reference

| Situation | Capacity |
|---|---|
| One channel, $Y = X + Z$, $E[X^2] \le P$ | $\tfrac12\log\left(1 + \frac{P}{N}\right)$ bits per use, input $\mathcal{N}(0,P)$ |
| Scaled input, $Y = aX + W$, noise variance $N_W$ | $\tfrac12\log\left(1 + \frac{a^2P}{N_W}\right)$ |
| Parallel channels, total power $P$ | $\sum_j \tfrac12\log\left(1 + \frac{P_j}{N_j}\right)$ with $P_j = (\nu - N_j)^+$ |
| Correlated noise, $K_Z = Q\Lambda Q^T$ | water-filling over the eigenvalues: $P_j = (\nu - \lambda_j)^+$ |
| Band-limited, bandwidth $W$, noise density $\frac{N_0}{2}$ | $W\log\left(1 + \frac{P}{N_0W}\right)$ bits per second |

**The three steps behind every formula.** $I(X;Y) = h(Y) - h(Z)$ with ${h(Z) = \tfrac12\log(2\pi e N)}$. Then $E[Y^2] \le P + N$. Then $h(Y) \le \tfrac12\log\bigl(2\pi e(P+N)\bigr)$.

**Water-filling recipe.** Extra power in channel $j$ gains $\frac{1}{2(N_j + P_j)}$, so it goes to the lowest level $N_j + P_j$.

1. Guess which channels are used and solve $\sum(\nu - N_j) = P$ over them.
2. Check: every used channel has $N_j < \nu$ and every unused one has $N_j \ge \nu$. If not, change the guess.
3. Powers are $P_j = (\nu - N_j)^+$. With equal noise the power is spread evenly.

Example, $N = (3, 2)$. With $P = 4$: $\nu = 4.5$, powers $(1.5,\ 2.5)$, $C \approx 0.88$ bits. With $P = 0.5$: $\nu = 2.5$, powers $(0,\ 0.5)$, $C \approx 0.16$ bits. Both are used when $P > 1$.

For $K_Z$ with $N$ on the diagonal and $\rho N$ off it, the directions are $(1,1)$ with noise $N(1+\rho)$ and $(1,-1)$ with noise $N(1-\rho)$.

**Band-limited.** $2W$ samples per second, each with SNR $\frac{P}{N_0W}$. As $W \to \infty$, $C \to \frac{P}{N_0}\log e \approx 1.44\,\frac{P}{N_0}$ bits per second.

| SNR $P/N$ | 1 | 3 | 7 | 15 | 255 |
|---|---|---|---|---|---|
| $\tfrac12\log(1 + P/N)$ | 0.5 | 1 | 1.5 | 2 | 4 |

## 4. Checks and common mistakes

- Noise from an earlier stage passes through the amplifier, so it is multiplied by $\alpha^2$ too.
- Variances add only for independent terms. The noise must also be independent of the input.
- The power constraint applies where it is stated. With $\alpha^2 = \frac{P_2}{Q + N_1}$ the second constraint is met for any input power $Q$.
- State why the Gaussian input is optimal, and why full power is used (the SNR grows with it).
- $\tfrac12\log(1 + \text{SNR})$ is bits per use of a real channel. $W\log\left(1 + \frac{P}{N_0W}\right)$ is bits per second.
- A channel whose noise is at or above the water level gets zero power. Recheck the guess after solving for $\nu$.
- Check the budget at the end: $1 \times 5.5 + 2 \times 2.25 = 10$.
- When $|K_Z| = 0$ the determinant formula cannot be used. Argue directly.
- Only the ratio of powers matters. With $\log$ base 2 the answer is in bits.
- At low SNR, $C \approx 0.72\,\frac{P}{N}$ bits. At high SNR each extra bit costs about four times the power.
