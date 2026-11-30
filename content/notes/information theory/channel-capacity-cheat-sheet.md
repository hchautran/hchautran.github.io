---
title: "Cheat Sheet: Channel Capacity"
description: One-page reference for channel capacity. The recipe, the capacities to know, which method fits which channel, the inequalities used in proofs, and the key step and answer of every Problem Set 4 and Practice Midterm 2 problem on the topic.
date: 2026-11-29
lastmod: 2026-11-29
draft: false
tags:
  - information-theory
  - channels
  - cheat-sheet
---

Built for Practice Midterm 2 (Problems 1 and 3) and Problem Set 4. Explanations are in [[channel-capacity|note 5, Channel Capacity]], and section numbers point there. Logs are base 2. $H(p)$ is the binary entropy.

## 1. Exam pattern: capacity of a structured channel

Practice Problem 1 (12 points): $Y = X + Z \bmod 12$, $Z$ uniform on $\{-1,0,1\}$, independent of $X$. The same steps work for any $Y = X + Z \bmod m$ and for any channel whose rows are permutations of each other.

1. **$H(Y \mid X)$.** Given $X = x$, $Y$ is $x$ plus the noise, so $H(Y \mid X = x) = H(Z)$ for every $x$ and $H(Y \mid X) = H(Z)$, whatever $p(x)$ is. *Here: $\log 3 \approx 1.585$.*
2. **Maximize $H(X,Y)$.** Chain rule: $H(X,Y) = H(X) + H(Y \mid X) = H(X) + H(Z)$. Only $H(X)$ depends on $p(x)$, so the uniform input is best, and it is the only maximizer. *Here: $\log 12 + \log 3 = \log 36 \approx 5.17$.*
3. **Maximize $I(X;Y)$.** $I = H(Y) - H(Y \mid X) = H(Y) - H(Z) \le \log m - H(Z)$. Equality needs $Y$ uniform, and a uniform $X$ gives a uniform $Y$. So $C = \log m - H(Z)$. *Here: $\log 12 - \log 3 = 2$ bits.*
4. **If asked whether the maximizer is unique.** For $I$ it need not be: inputs $\{0,3,6,9\}$ with probability $\tfrac14$ each also give a uniform $Y$, and no errors at all (noisy typewriter idea).

If the question asks for another quantity, expand it with the chain rule and keep only the terms that depend on $p(x)$: $\max H(Y) = \log m$ (uniform $X$), $\max H(X) = \log m$, $H(Y \mid X)$ is fixed.

If the channel is not symmetric (Z-channel type), use Section 3 below: write $I$ with $\pi = \Pr(X=1)$ and differentiate.

## 2. Exam pattern: cascade and data processing proofs

Practice Problem 3 (10 points): $X \to$ DMC 1 $\to Y \to$ DMC 2 $\to Z$, capacities $C_1$, $C_2$.

**(a) Show $C \le \min(C_1, C_2)$.** Write these lines:

1. The cascade is a DMC from $X$ to $Z$, so $C = \max_{p(x)} I(X;Z)$.
2. $X \to Y \to Z$ is a Markov chain. By data processing, for every $p(x)$: $I(X;Z) \le I(X;Y) \le C_1$ and $I(X;Z) \le I(Y;Z) \le C_2$.
3. The second bounds hold because $C_1$ and $C_2$ are maxima over all input distributions, and $p(x)$, $p(y) = \sum_x p(x)p(y \mid x)$ are particular ones.
4. Maximize the left side over $p(x)$: $C \le \min(C_1, C_2)$.

**(b) Decode and re-encode: $C = \min(C_1, C_2)$.**

- *Achievable.* Take $R < \min(C_1, C_2)$. The coding theorem gives each channel a code with $2^{nR}$ codewords and error at most $\epsilon$. The relay decodes the block to $\hat W_1$ and sends it with the second code. Union bound: $\Pr(\hat W \ne W) \le 2\epsilon$.
- *Converse.* $W \to X^n \to Y^n \to \tilde X^n \to Z^n \to \hat W$ is a Markov chain, so $I(W;\hat W) \le I(X^n;Y^n) \le nC_1$ and $I(W;\hat W) \le I(\tilde X^n;Z^n) \le nC_2$. With Fano, $nR \le 1 + P_e^{(n)} nR + n\min(C_1,C_2)$, so $R \le \min(C_1, C_2)$.
- *Plain cascade can be strictly worse.* Two BSC($p$) in a row make a BSC($2p(1-p)$).

Same argument, other questions: processing the output $\tilde Y = g(Y)$ gives $X \to Y \to \tilde Y$, so $I(X;\tilde Y) \le I(X;Y)$ and the capacity cannot go up (HW4 P2). No loss exactly when $X \to \tilde Y \to Y$ also holds, for example $g$ one-to-one.

## 3. Homework patterns

| Problem | Key steps | Answer |
|---|---|---|
| HW4 P4 Z-channel ($1 \to 0$ w.p. $\tfrac12$) | $\pi = \Pr(X=1)$. $H(Y \mid X) = \pi$, $\Pr(Y=1) = \pi/2$, $I = H(\pi/2) - \pi$. Derivative: $\tfrac12\log\frac{1-\pi/2}{\pi/2} = 1$. | $\pi = \tfrac25$, ${C = \log 5 - 2 \approx 0.322}$ |
| HW4 P6(a) $Y = XZ$, $Z \sim$ Bern($\alpha$) | $I = H(\alpha\pi) - \pi H(\alpha)$. Derivative: $\log\frac{1-\alpha\pi}{\alpha\pi} = \frac{H(\alpha)}{\alpha}$. | ${C = \log(1 + 2^{-H(\alpha)/\alpha})}$, ${\pi = 1/\bigl(\alpha(1+2^{H(\alpha)/\alpha})\bigr)}$ |
| HW4 P6(b) receiver sees $Z$ | $I(X;Y,Z) = I(X;Z) + I(X;Y \mid Z) = \alpha H(X)$ | $C = \alpha$, uniform |
| HW4 P1(a) all rows equal | Output does not depend on input | $0$ |
| HW4 P1(b) row $(\tfrac12,\tfrac12,0)$ | Symmetric: $\log\lvert\mathcal{Y}\rvert - H(\text{row})$ | $\log 3 - 1 \approx 0.585$ |
| HW4 P1(c) two BSC blocks | $I = H(\pi) + \pi C_1 + (1-\pi) C_2$, $\pi$ = share of block 1, ${\pi^* = 2^{C_1}/(2^{C_1}+2^{C_2})}$ | ${\log(2^{1-H(p)} + 2^{1-H(q)})}$ |
| HW4 P3 typewriter | $H(Y \mid X) = 1$, uniform input gives uniform output | (a) $\log 26$ (b) $\log 13$ (c) every other letter, 13 codewords, zero error |
| HW4 P5 noise with memory | Take $X^n$ i.i.d. uniform: $H(Y^n) = n$, $H(Y^n \mid X^n) = H(Z^n) \le nH(p)$ | $I(X^n;Y^n) \ge n(1-H(p))$ |
| HW4 P7 feedback $X_i = Y_{i-1}$ | $Y_i = X_i \oplus Z_i$. $H(Y^n) = 1 + (n-1)H(p)$, $H(Y^n \mid X^n) = H(p)$. $W$ only sets $X_1$. | (a) $H(p)$ (b) $> C$ when $H(p) > \tfrac12$ (c) $0$ |
| HW4 P8 three independent typical sequences | $\Pr = \sum_{\text{typical}} p(x^n)p(y^n)p(z^n)$ = (count $\approx 2^{nH(X,Y,Z)}$) $\times$ (each $\approx 2^{-n(H(X)+H(Y)+H(Z))}$) | $2^{-n(T \pm 4\epsilon)}$, $T = H(X)+H(Y)+H(Z)-H(X,Y,Z)$ |

## 4. Capacities to know

| Channel | Capacity (bits) | Best input |
|---|---|---|
| Noiseless, $m$ symbols | $\log m$ | uniform |
| BSC, flip probability $p$ | $1 - H(p)$ | uniform |
| BEC, erasure probability $\alpha$ | $1 - \alpha$ | uniform |
| Weakly symmetric | ${\log\lvert\mathcal{Y}\rvert - H(\text{row})}$ | uniform |
| $Y = X + Z \bmod m$ | $\log m - H(Z)$ | uniform |
| Sum of two channels (separate alphabets) | ${\log(2^{C_1} + 2^{C_2})}$ | channel 1 a fraction ${2^{C_1}/(2^{C_1}+2^{C_2})}$ |
| Cascade | $\le \min(C_1, C_2)$ | equality with a decoding relay |
| With feedback (DMC) | $C_{\text{FB}} = C$ | |
| Noise with memory | at least the memoryless $C$ | |

**Symmetric:** rows are permutations of each other, and so are columns. **Weakly symmetric:** rows are permutations of each other and all column sums are equal.

**Optimality check (Section 4.2).** $p^*(x)$ achieves capacity exactly when $D\bigl(p(y \mid x)\,\Vert\,p^*(y)\bigr) = C$ for every used $x$ and $\le C$ for every unused $x$.

## 5. Theorems and inequalities for proofs

| Name | Statement |
|---|---|
| Code and rate | $(M, n)$ code, $R = \frac{\log M}{n}$, $M = 2^{nR}$ |
| Coding theorem | $R < C$: error $\to 0$ possible. Error $\to 0$ forces $R \le C$. |
| Converse chain | $nR = H(W) = H(W \mid \hat W) + I(W;\hat W) \le 1 + P_e^{(n)} nR + nC$ |
| Error above capacity | $P_e^{(n)} \ge 1 - \frac{C}{R} - \frac{1}{nR}$ |
| Data processing | $X \to Y \to Z$: $I(X;Z) \le I(X;Y)$ and $I(X;Z) \le I(Y;Z)$ |
| Fano | $H(W \mid \hat W) \le 1 + P_e^{(n)} nR$ |
| $n$ uses, memoryless, no feedback | $I(X^n;Y^n) \le \sum_i I(X_i;Y_i) \le nC$ |
| Independence bound | $H(Z^n) \le \sum_i H(Z_i)$ |
| Chain rules | $H(X,Y) = H(X) + H(Y \mid X)$, $I(X;Y,Z) = I(X;Z) + I(X;Y \mid Z)$ |
| Joint AEP | true pair typical w.p. $\to 1$; at most $2^{n(H(X,Y)+\epsilon)}$ typical pairs; independent pair typical w.p. $\le 2^{-n(I(X;Y)-3\epsilon)}$ |
| Source over a channel | reliable if $H < C$, impossible if $H > C$ |

## 6. Checks and common mistakes

- Always $0 \le C \le \min(\log\lvert\mathcal{X}\rvert, \log\lvert\mathcal{Y}\rvert)$. An answer outside this range is wrong.
- The uniform input is optimal only when the channel is (weakly) symmetric. For the Z-channel it is not ($\tfrac25$, not $\tfrac12$).
- BEC: $H(Y)$ cannot reach $\log 3$, because the erasure symbol appears with probability $\alpha$ whatever is sent.
- State the Markov chain before using data processing. State “for every $p(x)$” before taking the maximum.
- $I(X^n;Y^n) \le nC$ fails with feedback. Bound $I(W;Y^n)$ instead.
- Useful: $H(p) = H(1-p)$, $H'(q) = \log\frac{1-q}{q}$, $H(\tfrac15) - \tfrac25 = \log 5 - 2$.

## 7. Numbers

| $m$ | 3 | 5 | 12 | 13 | 26 | 36 |
|---|---|---|---|---|---|---|
| $\log m$ | 1.585 | 2.322 | 3.585 | 3.700 | 4.700 | 5.170 |

| $p$ | 0.1 | 0.11 | 0.2 | 0.25 | $\tfrac13$ | 0.5 |
|---|---|---|---|---|---|---|
| $H(p)$ | 0.469 | 0.500 | 0.722 | 0.811 | 0.918 | 1 |
