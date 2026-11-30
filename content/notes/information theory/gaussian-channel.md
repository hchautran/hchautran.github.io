---
title: 7. The Gaussian Channel
description: Channels with continuous inputs and Gaussian noise. The capacity formula one half log of one plus signal-to-noise ratio, how to reduce a chain of Gaussian stages to a single channel, several looks at the same input, parallel channels and water-filling, and the band-limited channel.
date: 2026-11-28
lastmod: 2026-11-28
draft: false
tags:
  - information-theory
  - channels
  - gaussian
  - notes
---

You send a voltage down a wire. The receiver measures it, but the measurement is off by a random amount: thermal noise in the electronics adds a little to every reading. **How many bits can one such transmission carry?**

If you could use any voltage you liked, the answer would be: as many as you want. Space the allowed voltages a kilometre apart and no noise will ever confuse them. What stops this is that large voltages cost power. So the real question has two numbers in it, the power $P$ you may use and the power $N$ of the noise, and the answer is one of the best-known formulas in the subject:

$$
C = \tfrac12\log\left(1 + \frac{P}{N}\right) \text{ bits per transmission.}
$$

Only the ratio $\frac{P}{N}$ matters. It is called the **signal-to-noise ratio**, or SNR.

![The Gaussian channel: the input X, with average power at most P, is added to Gaussian noise Z of variance N to give the output Y.](gauss-channel.svg)

This note follows Chapter 9 of Cover & Thomas, *Elements of Information Theory* (second edition), referred to below as "the book". It covers what Problem Set 5 and the practice Midterm 2 use: the capacity formula and why the Gaussian input is best, reducing a chain of Gaussian stages to one channel, several looks at the same input, parallel channels with water-filling, and the band-limited channel as a result. It leaves out the proof of the converse, channels with feedback (book Section 9.6) and water-filling over a noise spectrum. The coding theorem is explained only as an idea.

> [!tip] How to read this note
> Almost every problem here is solved by the same three lines: write $I(X;Y) = h(Y) - h(Z)$, bound $h(Y)$ by the entropy of a Gaussian with the same variance, and read off a signal-to-noise ratio. Homework and exam problems sit in the section they belong to, with the solution in a collapsed box. Try each one before opening it.

> [!note] What we use from earlier notes
> Every term below is used later. Each has a one-line reminder here.
>
> - **Channel capacity** $C = \max_{p(x)} I(X;Y)$: the largest rate at which a channel can carry bits reliably. See [[channel-capacity|channel capacity]].
> - **Differential entropy** $h(X)$: entropy for a continuous variable. For continuous variables $I(X;Y) = h(Y) - h(Y|X)$, and it is still a true number of bits. See [[differential-entropy|differential entropy]].
> - **Entropy of a Gaussian.** If $X \sim \mathcal{N}(\mu,\sigma^2)$ then $h(X) = \tfrac12\log(2\pi e\sigma^2)$. See [[differential-entropy#13-normal-distribution|the normal distribution]].
> - **The Gaussian has the largest entropy.** Among all variables with variance $\sigma^2$, the Gaussian has the largest $h$. So $h(X) \le \tfrac12\log(2\pi e\sigma^2)$ always. See [[differential-entropy#6-the-gaussian-has-the-largest-entropy|the Gaussian has the largest entropy]].
> - **Entropy of a Gaussian vector.** If $X \sim \mathcal{N}(0,K)$ has $k$ components and covariance matrix $K$, then $h(X) = \tfrac12\log\bigl((2\pi e)^k |K|\bigr)$, where $|K|$ is the determinant. This is also the largest entropy of any vector with covariance $K$. See [[differential-entropy#32-entropy-of-a-multivariate-normal-distribution|the multivariate normal]].
> - **Shifting and scaling.** $h(X + c) = h(X)$ and $h(aX) = h(X) + \log|a|$. See [[differential-entropy#52-what-is-different-translation-and-scaling|translation and scaling]].
> - **Variances of independent variables add.** If $X$ and $Z$ are independent, $\text{Var}(X+Z) = \text{Var}(X) + \text{Var}(Z)$, and $\text{Var}(aX) = a^2\text{Var}(X)$. A sum of independent Gaussians is Gaussian.
> - **Power.** The power of a zero-mean signal $X$ is $E[X^2]$, which is its variance.
> - **Chain rule for mutual information.** $I(X;Y,V) = I(X;V) + I(X;Y|V)$.
> - **Concave function and Jensen's inequality.** $\log$ is concave: the average of the logs is at most the log of the average. See [[information-inequalities-data-processing-fano#1-jensens-inequality-and-its-consequences|Jensen's inequality]].

---

## 1. The Gaussian Channel

### 1.1 The model

Time is divided into uses of the channel. At use $i$ the sender puts in a real number $X_i$ and the receiver gets

$$
Y_i = X_i + Z_i, \qquad Z_i \sim \mathcal{N}(0, N).
$$

The noise values $Z_1, Z_2, \ldots$ are independent of each other and of the input. The number $N$ is the noise variance, also called the **noise power**.

The Gaussian is the right model for noise that is the sum of very many small independent disturbances, by the central limit theorem. It is also the worst case: among all noises of a given power, Gaussian noise gives the smallest capacity.

### 1.2 The power constraint

Without a limit on the input, the capacity is infinite, as the opening example showed. So every codeword $(x_1, \ldots, x_n)$ must satisfy an **average power constraint**

$$
\frac1n\sum_{i=1}^n x_i^2 \le P .
$$

For a single use this becomes a limit on the input distribution: $E[X^2] \le P$.

---

## 2. Capacity

### 2.1 The formula

> **Definition.** The capacity of the Gaussian channel with power constraint $P$ is
>
> $$
> C = \max_{f(x)\,:\; E[X^2] \le P} I(X;Y).
> $$

This is the definition of capacity from the discrete case, with one change: the maximum is only over input distributions that respect the power limit.

The calculation takes three steps. First, given $X$, the only uncertainty in $Y = X + Z$ is the noise:

$$
I(X;Y) = h(Y) - h(Y|X) = h(Y) - h(Z).
$$

Second, the noise entropy is fixed, $h(Z) = \tfrac12\log(2\pi e N)$, so we must make $h(Y)$ as large as possible. Since $X$ and $Z$ are independent and $Z$ has mean zero,

$$
E[Y^2] = E[X^2] + E[Z^2] \le P + N .
$$

Third, a variable whose mean square is at most $P + N$ has entropy at most that of a Gaussian with variance $P + N$. Therefore

$$
I(X;Y) \le \tfrac12\log\bigl(2\pi e(P+N)\bigr) - \tfrac12\log(2\pi e N) = \tfrac12\log\left(1 + \frac{P}{N}\right).
$$

Equality needs $Y$ to be Gaussian with variance $P + N$. That happens when $X \sim \mathcal{N}(0,P)$, because a sum of independent Gaussians is Gaussian.

> **Theorem.** The capacity of the Gaussian channel with power constraint $P$ and noise variance $N$ is
>
> $$
> \boxed{C = \tfrac12\log\left(1 + \frac{P}{N}\right) \text{ bits per use}}
> $$
>
> and it is achieved by the input $X \sim \mathcal{N}(0, P)$.

### 2.2 What it means

**Why the Gaussian input is best.** The channel fixes the noise. All the sender can do is make the *output* as unpredictable as possible, and for a given power the most unpredictable output is a Gaussian one. A Gaussian input is what produces it.

**Only the ratio matters.** Doubling both the power and the noise changes nothing. Measuring voltages in millivolts instead of volts changes nothing either.

**The growth is logarithmic.**

| Signal-to-noise ratio $P/N$ | Capacity |
|---|---|
| $1$ | $0.5$ bits |
| $3$ | $1$ bit |
| $15$ | $2$ bits |
| $255$ | $4$ bits |

At high SNR each extra bit costs about four times the power. At low SNR the formula is almost a straight line, $C \approx 0.72\,\frac{P}{N}$ bits, so there doubling the power doubles the capacity.

![The capacity curve of the Gaussian channel against the signal-to-noise ratio. It passes through half a bit at ratio 1, one bit at ratio 3, 1.5 bits at ratio 7 and two bits at ratio 15.](gauss-capacity-curve.svg)

### 2.3 The coding theorem

As in the discrete case, the number $C$ is the sharp limit for real codes: every rate below $C$ can be achieved with error probability going to zero, by codes whose codewords satisfy the power constraint, and no rate above $C$ can.

A picture makes this believable. Send a codeword of length $n$. The noise moves it by a distance of about $\sqrt{nN}$, so the received vector lies in a small ball of that radius around the codeword. Whatever was sent, the received vector has power about $P + N$ per coordinate, so it lies in a big ball of radius $\sqrt{n(P+N)}$. Decoding works when the small balls do not overlap, and the number of small balls that fit into the big one is about the ratio of the volumes:

$$
\left(\frac{\sqrt{n(P+N)}}{\sqrt{nN}}\right)^{n} = \left(1 + \frac{P}{N}\right)^{n/2} = 2^{\,n\cdot\frac12\log\left(1+\frac{P}{N}\right)} = 2^{nC}.
$$

So about $2^{nC}$ codewords can be told apart, which is $C$ bits per use.

---

## 3. Chains of Gaussian Stages

Many problems give a channel that is not simply $Y = X + Z$. The signal is scaled, noise enters at several points, or the output of one channel is fed into another. As long as every stage is linear and every noise is Gaussian, the whole chain is equivalent to a single Gaussian channel. Three rules do all the work.

1. **Scaling.** Multiplying a signal by $a$ multiplies its power by $a^2$. This holds for the wanted signal and for any noise it already carries.
2. **Noises add.** Independent Gaussian noises add to one Gaussian noise, and the noise powers add.
3. **Read off the ratio.** Write the final output as $(\text{constant}) \times X + (\text{total noise})$. The capacity is $\tfrac12\log(1 + \text{SNR})$, where the SNR is the signal power at the output divided by the total noise power at the output.

Rule 3 is the three steps of Section 2.1 again. If $Y = aX + W$ with $W$ Gaussian of variance $N_W$ and independent of $X$, then $I(X;Y) = h(Y) - h(W)$, the output has mean square at most $a^2P + N_W$, and so

$$
C = \tfrac12\log\left(1 + \frac{a^2 P}{N_W}\right).
$$

![A chain of Gaussian stages. The input has noise added, is scaled by alpha, and has more noise added. The output is alpha times the input plus the total noise alpha Z1 plus Z2. Signal power is alpha squared P1 and noise power is alpha squared N1 plus N2.](gauss-relay.svg)

The figure shows the chain of the next problem. The first noise passes through the amplifier together with the signal, so it is amplified too. That is why amplifying cannot repair a noisy first stage.

> [!exercise] Practice Midterm 2, Problem 2: Amplify and forward relaying (13 points)
> Consider the following cascade of two Gaussian channels, where the output of the first channel is scaled and sent on the second channel:
>
> $$
> \begin{aligned}
> Y_1 &= X_1 + Z_1, \\
> X_2 &= \alpha Y_1, \\
> Y_2 &= X_2 + Z_2 .
> \end{aligned}
> $$
>
> The noise terms $Z_1$ and $Z_2$ are independent zero-mean Gaussian with variances $N_1$ and $N_2$, respectively. The inputs $X_1$ and $X_2$ are required to satisfy average power constraints $P_1$ and $P_2$, respectively, and $\alpha$ is a design parameter.
>
> **(a)** Find the scaling factor $\alpha$ that allows the power constraint $P_2$ to be met with equality at the input of the second channel, assuming that $E[X_1^2] = P_1$.
>
> **(b)** Find the information capacity of this relay channel, i.e., find
>
> $$
> C = \max_{p(x_1)\,:\; E[X_1^2] \le P_1,\; E[X_2^2] \le P_2} I(X_1; Y_2).
> $$
>
> **(c)** Find $\lim_{P_2 \to \infty} C$.
>
> *Note:* you may be able to answer this even if you did not find the answer to part (b).

> [!note]- Solution to Practice Midterm 2, Problem 2
> **(a)** $X_1$ and $Z_1$ are independent, so $E[Y_1^2] = P_1 + N_1$, and $E[X_2^2] = \alpha^2(P_1 + N_1)$. Setting this equal to $P_2$,
>
> $$
> \alpha = \sqrt{\frac{P_2}{P_1 + N_1}} .
> $$
>
> **(b)** Carry everything to the output:
>
> $$
> Y_2 = \alpha(X_1 + Z_1) + Z_2 = \alpha X_1 + (\alpha Z_1 + Z_2).
> $$
>
> The total noise $\alpha Z_1 + Z_2$ is Gaussian with variance $\alpha^2 N_1 + N_2$ and is independent of $X_1$. By Rule 3, for a given $\alpha$ and input power $Q = E[X_1^2]$,
>
> $$
> I(X_1;Y_2) \le \tfrac12\log\left(1 + \frac{\alpha^2 Q}{\alpha^2 N_1 + N_2}\right),
> $$
>
> with equality for a Gaussian $X_1$.
>
> It remains to choose $\alpha$ and $Q$. The ratio grows with $\alpha^2$, so use the largest $\alpha$ that the second power constraint allows, $\alpha^2 = \frac{P_2}{Q + N_1}$. Substituting,
>
> $$
> \text{SNR} = \frac{P_2\,Q}{P_2 N_1 + N_2(Q + N_1)} .
> $$
>
> This grows with $Q$ (divide the top and bottom by $Q$: the denominator shrinks). So use full power, $Q = P_1$, which gives the $\alpha$ of part (a), and
>
> $$
> C = \tfrac12\log\left(1 + \frac{P_1 P_2}{P_1 N_2 + P_2 N_1 + N_1 N_2}\right).
> $$
>
> In terms of the two separate signal-to-noise ratios $S_1 = \frac{P_1}{N_1}$ and $S_2 = \frac{P_2}{N_2}$, the ratio of the chain is $\frac{S_1 S_2}{S_1 + S_2 + 1}$.
>
> **(c)** Divide the top and bottom of the ratio by $P_2$:
>
> $$
> \frac{P_1}{N_1 + \dfrac{P_1 N_2 + N_1 N_2}{P_2}} \;\longrightarrow\; \frac{P_1}{N_1}, \qquad\text{so}\qquad \lim_{P_2\to\infty} C = \tfrac12\log\left(1 + \frac{P_1}{N_1}\right).
> $$
>
> This can be seen without part (b). With unlimited power on the second link its noise $Z_2$ becomes negligible, so the receiver effectively sees $Y_1$. What remains is the first channel alone.
>
> **Remark.** The ratio $\frac{S_1S_2}{S_1+S_2+1}$ is smaller than both $S_1$ and $S_2$, so the chain is worse than either link, and worse than $\min(C_1, C_2)$. The relay here only amplifies, and it amplifies the first noise along with the signal. A relay that decodes the message and sends it afresh would reach $\min(C_1, C_2)$, as in the cascade problem of the channel capacity note ([[channel-capacity#10-cascades-and-processing-the-output|cascades]]).

---

## 4. Several Looks and Side Information

### 4.1 Two looks at the same input

Suppose the receiver gets two noisy copies of the same input, $Y_1 = X + Z_1$ and $Y_2 = X + Z_2$. The output is now a pair, and the three steps of Section 2.1 work with vectors:

$$
I(X; Y_1, Y_2) = h(Y_1, Y_2) - h(Y_1, Y_2 \mid X) = h(Y_1,Y_2) - h(Z_1, Z_2).
$$

The entropy of a pair with covariance matrix $K$ is at most $\tfrac12\log\bigl((2\pi e)^2|K|\bigr)$, with equality when the pair is Gaussian. So the capacity is

$$
C = \tfrac12\log\frac{|K_Y|}{|K_Z|},
$$

where $K_Y$ is the covariance matrix of the two outputs when $X \sim \mathcal{N}(0,P)$ and $K_Z$ is that of the two noises.

There is also a shortcut that uses Section 3. The receiver can average its two looks,

$$
\frac{Y_1 + Y_2}{2} = X + \frac{Z_1 + Z_2}{2},
$$

which is a single Gaussian channel whose noise is the average of the two noises. In the next problem the two methods give the same answer, so the average keeps everything the two looks contain.

> [!exercise] HW5 Problem 5: The two-look Gaussian channel (book Problem 9.2)
> Consider the ordinary Gaussian channel with two correlated looks at $X$, i.e., $Y = (Y_1, Y_2)$, where
>
> $$
> \begin{aligned}
> Y_1 &= X + Z_1, \\
> Y_2 &= X + Z_2,
> \end{aligned}
> $$
>
> with a power constraint $P$ on $X$, and $(Z_1, Z_2) \sim \mathcal{N}_2(0, K)$, where
>
> $$
> K = \begin{bmatrix} N & N\rho \\ N\rho & N \end{bmatrix}.
> $$
>
> Find the capacity $C$ for
>
> **(a)** $\rho = 1$.
>
> **(b)** $\rho = 0$.
>
> **(c)** $\rho = -1$.

> [!note]- Solution to Problem 5
> **For any $\rho$ strictly between $-1$ and $1$.** With $X \sim \mathcal{N}(0,P)$ independent of the noise, each output has variance $P + N$, and the covariance of the two outputs is $E[(X+Z_1)(X+Z_2)] = P + \rho N$. So
>
> $$
> K_Y = \begin{bmatrix} P + N & P + \rho N \\ P + \rho N & P + N \end{bmatrix}.
> $$
>
> The determinants are differences of squares:
>
> $$
> \begin{aligned}
> |K_Y| &= (P+N)^2 - (P + \rho N)^2 = N(1-\rho)\bigl(2P + N(1+\rho)\bigr), \\
> |K_Z| &= N^2 - \rho^2N^2 = N(1-\rho)\,N(1+\rho).
> \end{aligned}
> $$
>
> Therefore
>
> $$
> C = \tfrac12\log\frac{|K_Y|}{|K_Z|} = \tfrac12\log\left(1 + \frac{2P}{N(1+\rho)}\right).
> $$
>
> The Gaussian input is best because the outputs have covariance $K_Y$ whatever the distribution of $X$ with power $P$, and the Gaussian pair has the largest entropy for that covariance. Full power is best because $|K_Y|$ grows with $P$.
>
> *Check by averaging.* The noise of the averaged look, $\frac{Z_1+Z_2}{2}$, has variance $\frac{N + N + 2\rho N}{4} = \frac{N(1+\rho)}{2}$. A single channel with that noise has SNR $\frac{2P}{N(1+\rho)}$. The same.
>
> **(a)** $\rho = 1$. The two noises are equal, $Z_2 = Z_1$, so $Y_2 = Y_1$. The second look is a copy of the first and adds nothing:
>
> $$
> C = \tfrac12\log\left(1 + \frac{P}{N}\right).
> $$
>
> **(b)** $\rho = 0$. The noises are independent, and averaging halves the noise power:
>
> $$
> C = \tfrac12\log\left(1 + \frac{2P}{N}\right).
> $$
>
> **(c)** $\rho = -1$. The noises are opposite, $Z_2 = -Z_1$, so $Y_1 + Y_2 = 2X$. The receiver recovers $X$ exactly, and a real number carries as many bits as we like:
>
> $$
> C = \infty .
> $$
>
> In cases (a) and (c) the matrix $K$ has determinant zero, so the determinant formula cannot be used directly. The direct arguments above are needed, and they agree with the limits of the general formula.

### 4.2 Knowing something extra at the receiver

In the next problem the channel multiplies the input by a random factor $V$ before the noise is added. The question is whether it helps the receiver to know $V$. The answer does not need Gaussians at all, only the chain rule.

> [!exercise] HW5 Problem 6: Fading channel (book Problem 9.5)
> Consider an additive noise fading channel
>
> $$
> Y = XV + Z,
> $$
>
> where $Z$ is additive noise, $V$ is a random variable representing fading, and $Z$ and $V$ are independent of each other and of $X$. Argue that knowledge of the fading factor $V$ improves capacity by showing
>
> $$
> I(X;Y \mid V) \ge I(X;Y).
> $$

> [!note]- Solution to Problem 6
> Expand $I(X; Y, V)$ with the chain rule in the two possible orders:
>
> $$
> \begin{aligned}
> I(X;Y,V) &= I(X;V) + I(X;Y \mid V), \\
> I(X;Y,V) &= I(X;Y) + I(X;V \mid Y).
> \end{aligned}
> $$
>
> In the first line $I(X;V) = 0$, because the fading is independent of the input. In the second line $I(X;V \mid Y) \ge 0$, because mutual information is never negative. Setting the two lines equal,
>
> $$
> I(X;Y \mid V) = I(X;Y) + I(X;V\mid Y) \ge I(X;Y).
> $$
>
> **What it means.** A receiver that knows $V$ has the pair $(Y, V)$ to work with. It can always ignore $V$, so it cannot do worse. The inequality holds for every input distribution, so it also holds after maximizing: the capacity with $V$ known at the receiver is at least the capacity without.
>
> The gain is $I(X;V \mid Y)$. It is positive because, once $Y$ is seen, $X$ and $V$ are no longer independent. A small $Y$ could mean a small input or a deep fade, and knowing which one it was says something about $X$.
>
> The same two lines prove the general rule: side information at the receiver that is independent of the input can only help.

---

## 5. Parallel Gaussian Channels and Water-Filling

### 5.1 The problem

Now the sender has $k$ Gaussian channels side by side,

$$
Y_j = X_j + Z_j, \qquad Z_j \sim \mathcal{N}(0, N_j), \qquad j = 1, \ldots, k,
$$

with independent noises of *different* powers $N_j$. There is one power budget for all of them:

$$
\sum_{j=1}^k E[X_j^2] \le P .
$$

Think of $k$ frequency bands, some noisier than others, fed by one transmitter. **How should the power be divided?** Putting it all in the best channel is not right, and neither is sharing it equally.

### 5.2 The solution

Let $P_j = E[X_j^2]$ be the power given to channel $j$. The three steps of Section 2.1, applied to the vector of outputs, give

$$
\begin{aligned}
I(X_1,\ldots,X_k;\, Y_1,\ldots,Y_k) &= h(Y_1,\ldots,Y_k) - h(Z_1,\ldots,Z_k) \\
&\le \sum_j h(Y_j) - \sum_j h(Z_j) \\
&\le \sum_j \tfrac12\log\left(1 + \frac{P_j}{N_j}\right).
\end{aligned}
$$

The second line uses that the entropy of a vector is at most the sum of the entropies of its components, and that the noises are independent. The third is the single-channel bound for each $j$. Both become equalities when the inputs are independent Gaussians, $X_j \sim \mathcal{N}(0,P_j)$. So the channels can be used separately, and what remains is to choose the powers:

$$
\text{maximize } \sum_j \tfrac12\log\left(1 + \frac{P_j}{N_j}\right) \quad\text{subject to}\quad \sum_j P_j = P,\ \ P_j \ge 0 .
$$

Adding a little power to channel $j$ raises its term at the rate

$$
\frac{d}{dP_j}\,\tfrac12\ln\left(1 + \frac{P_j}{N_j}\right) = \frac{1}{2(N_j + P_j)} .
$$

This depends only on the total level $N_j + P_j$ in that channel, noise plus signal. The lower the level, the more an extra unit of power is worth. So power should always go to the channel whose level is lowest, which raises the low levels until all the channels in use stand at one common level $\nu$.

> **Theorem (water-filling).** The capacity of $k$ parallel Gaussian channels with total power $P$ is
>
> $$
> \boxed{C = \sum_{j=1}^k \tfrac12\log\left(1 + \frac{P_j}{N_j}\right), \qquad P_j = (\nu - N_j)^+}
> $$
>
> where $(a)^+$ means $a$ if $a$ is positive and $0$ otherwise, and the level $\nu$ is chosen so that $\sum_j (\nu - N_j)^+ = P$.

![Water-filling. Five bars show the noise levels of five channels. Water fills the space above the bars up to a common level nu. The depth of water over a bar is the power given to that channel. One bar is taller than the water level and gets no power.](gauss-water-filling.svg)

**What it means.** Draw the noise levels as the bottom of a vessel and pour in an amount $P$ of water. The water settles at a flat level $\nu$. The depth of water over channel $j$ is its power. Quiet channels get the most power. A channel whose noise is above the water level gets none and is not used at all.

**How to find $\nu$.** Guess which channels are used, solve $\sum(\nu - N_j) = P$ over those channels, and check the guess: every used channel must have $N_j < \nu$, and every unused one $N_j \ge \nu$.

For example, take two channels with noise levels $N = (3, 2)$.

- Budget $P = 4$. Guess that both are used: $(\nu - 3) + (\nu - 2) = 4$ gives $\nu = 4.5$, which is above both noise levels, so the guess is right. The powers are $(1.5,\ 2.5)$ and $C = \tfrac12\log\frac{4.5}{3} + \tfrac12\log\frac{4.5}{2} \approx 0.88$ bits.
- Budget $P = 0.5$. Guessing both gives $\nu = 2.75$, which is below $N_1 = 3$, so the guess is wrong. Only the quieter channel is used: $\nu = 2.5$, powers $(0,\ 0.5)$, and $C = \tfrac12\log\frac{2.5}{2} \approx 0.16$ bits.

The noisier channel comes into use when the water reaches its level, that is, when $P > 3 - 2 = 1$.

### 5.3 Equal noise: spread the power evenly

Using one Gaussian channel $n$ times is the same as having $n$ parallel channels with *equal* noise. Water over a flat bottom has the same depth everywhere, so the power should be spread evenly over time. The next problem shows how much is lost by doing the opposite.

> [!exercise] HW5 Problem 8: Impulse power (book Problem 9.17)
> Consider the additive white Gaussian channel $Y_i = X_i + Z_i$, where $Z_i \sim \mathcal{N}(0,N)$, and the input signal has average power constraint $P$.
>
> **(a)** Suppose we use all our power at time 1, i.e., $E X_1^2 = nP$ and $E X_i^2 = 0$ for $i = 2, 3, \ldots, n$. Find
>
> $$
> \max_{f(x^n)} \frac{I(X^n;Y^n)}{n},
> $$
>
> where the maximization is over all distributions $f(x^n)$ subject to the constraint $E X_1^2 = nP$ and $E X_i^2 = 0$ for $i = 2, 3, \ldots, n$.
>
> **(b)** Find
>
> $$
> \max_{f(x^n)\,:\; E\left(\frac1n\sum_{i=1}^n X_i^2\right) \le P} \frac1n I(X^n;Y^n)
> $$
>
> and compare to part (a).

> [!note]- Solution to Problem 8
> **(a)** Since $E X_i^2 = 0$ for $i \ge 2$, those inputs are zero, and the outputs at those times are pure noise: $Y_i = Z_i$. They are independent of $X_1$ and of $Y_1$, so they carry no information, and
>
> $$
> I(X^n;Y^n) = I(X_1;Y_1) \le \tfrac12\log\left(1 + \frac{nP}{N}\right),
> $$
>
> with equality for $X_1 \sim \mathcal{N}(0, nP)$. This is one use of a Gaussian channel with power $nP$. Per transmission,
>
> $$
> \max \frac{I(X^n;Y^n)}{n} = \frac{1}{2n}\log\left(1 + \frac{nP}{N}\right).
> $$
>
> **(b)** Let $P_i = E X_i^2$, so $\frac1n\sum_i P_i \le P$. By the parallel-channel bound of Section 5.2 and then Jensen's inequality for the concave function $\log$,
>
> $$
> \frac1n I(X^n;Y^n) \le \frac1n\sum_{i=1}^n \tfrac12\log\left(1 + \frac{P_i}{N}\right) \le \tfrac12\log\left(1 + \frac{\frac1n\sum_i P_i}{N}\right) \le \tfrac12\log\left(1 + \frac{P}{N}\right).
> $$
>
> All three are equalities when the $X_i$ are independent $\mathcal{N}(0,P)$. So the maximum is the capacity $\tfrac12\log\left(1 + \frac{P}{N}\right)$, reached by spreading the power evenly.
>
> **Comparison.** Since $(1 + x)^n \ge 1 + nx$,
>
> $$
> \frac{1}{2n}\log\left(1 + \frac{nP}{N}\right) \le \tfrac12\log\left(1 + \frac{P}{N}\right),
> $$
>
> with equality only for $n = 1$. Spending everything at once is worse, and as $n$ grows the impulse scheme's rate per transmission goes to zero. With $\frac{P}{N} = 1$ and $n = 4$, the impulse carries $\tfrac12\log 5 \approx 1.16$ bits in total, while even spreading carries $4 \times 0.5 = 2$ bits.
>
> The reason is the logarithm. Capacity grows more and more slowly with power, so the first unit of power in each transmission is worth more than the $n$-th unit in one transmission.

### 5.4 Power with different prices

In the next problem, power costs a different amount in each channel, and the budget is on the total cost. The derivation is the same, with one change in the answer.

> [!exercise] HW5 Problem 7: Parallel Gaussian channel (book Problem 9.8)
> Consider two parallel channels $Y_i = X_i + Z_i$, $i = 1, 2$, where $Z_1 \sim \mathcal{N}(0,N_1)$ and $Z_2 \sim \mathcal{N}(0,N_2)$ are independent Gaussian random variables. We wish to allocate power to the two parallel channels. Let $\beta_1$ and $\beta_2$ be fixed. Consider a total cost constraint $\beta_1 P_1 + \beta_2 P_2 \le \beta$, where $P_i$ is the power allocated to the $i$-th channel and $\beta_i$ is the cost per unit power in that channel. Thus $P_1 \ge 0$ and $P_2 \ge 0$ can be chosen subject to the cost constraint $\beta$.
>
> **(a)** For what value of $\beta$ does the channel stop acting like a single channel and start acting like a pair of channels?
>
> **(b)** Evaluate the capacity and find $P_1$, $P_2$ that achieve capacity for $\beta_1 = 1$, $\beta_2 = 2$, $N_1 = 3$, $N_2 = 2$ and $\beta = 10$.

> [!note]- Solution to Problem 7
> **The allocation.** We maximize $\sum_i \tfrac12\log\left(1 + \frac{P_i}{N_i}\right)$ subject to $\beta_1P_1 + \beta_2P_2 = \beta$. Adding a little power to channel $i$ gains $\frac{1}{2(N_i + P_i)}$ and costs $\beta_i$ per unit, so the gain *per unit of cost* is
>
> $$
> \frac{1}{2\beta_i(N_i + P_i)} .
> $$
>
> At the optimum this is the same for every channel in use. So $\beta_i(N_i + P_i)$ equals a common level $\nu$, and
>
> $$
> P_i = \left(\frac{\nu}{\beta_i} - N_i\right)^+ .
> $$
>
> It is clearer in units of cost. The money spent on channel $i$ is
>
> $$
> \beta_i P_i = (\nu - \beta_i N_i)^+ .
> $$
>
> This is ordinary water-filling in which the bottom of the vessel is at height $\beta_i N_i$ and the water is money, with total amount $\beta$.
>
> **(a)** The first money goes to the channel with the smaller $\beta_iN_i$. The other channel comes into use when the water level reaches its bottom, and by then the money spent is the difference of the two heights. So the channel acts like a pair of channels when
>
> $$
> \beta > \lvert \beta_1 N_1 - \beta_2 N_2 \rvert ,
> $$
>
> and like a single channel for smaller $\beta$. If $\beta_1N_1 = \beta_2N_2$, both channels are used for every budget.
>
> **(b)** The heights are $\beta_1N_1 = 3$ and $\beta_2N_2 = 4$. The threshold of part (a) is $1$, and $\beta = 10$ is above it, so both channels are used:
>
> $$
> (\nu - 3) + (\nu - 4) = 10 \quad\Longrightarrow\quad \nu = 8.5 .
> $$
>
> The money spent is $5.5$ and $4.5$, so the powers are
>
> $$
> P_1 = \frac{5.5}{1} = 5.5, \qquad P_2 = \frac{4.5}{2} = 2.25 .
> $$
>
> Check: $1 \times 5.5 + 2 \times 2.25 = 10$. The capacity is
>
> $$
> C = \tfrac12\log\left(1 + \frac{5.5}{3}\right) + \tfrac12\log\left(1 + \frac{2.25}{2}\right) \approx 0.751 + 0.544 = 1.295 \text{ bits.}
> $$
>
> Channel 2 has less noise, but its power costs twice as much, so it ends up with less power than channel 1.

### 5.5 Correlated noise

If the noises of the parallel channels are correlated, with covariance matrix $K_Z$, the channels can no longer be treated one at a time. The fix is to change coordinates.

> **Result.** Write $K_Z = Q\Lambda Q^T$, where the columns of $Q$ are the eigenvectors of $K_Z$ and $\Lambda$ is the diagonal matrix of its eigenvalues $\lambda_1, \ldots, \lambda_k$. Along the eigenvector directions the noise components are independent, with variances $\lambda_j$. The capacity is found by water-filling over the eigenvalues:
>
> $$
> P_j = (\nu - \lambda_j)^+, \qquad \sum_j (\nu - \lambda_j)^+ = P .
> $$

**What it means.** Correlated noise is strong in some directions and weak in others. The sender should aim its power at the directions in which the noise is weak. For two channels with $K_Z = \begin{bmatrix} N & \rho N \\ \rho N & N \end{bmatrix}$, the directions are the sum $(1,1)$, with noise $N(1+\rho)$, and the difference $(1,-1)$, with noise $N(1-\rho)$. When $\rho$ is close to $1$ the two noises are nearly equal, they nearly cancel in the difference of the two outputs, and almost all the power should be sent as a difference between the two inputs.

---

## 6. The Band-Limited Channel

Real channels are used in continuous time and pass only a band of frequencies of width $W$ hertz. The noise is described by its power per hertz, written $\frac{N_0}{2}$.

> **Result.** The capacity of a channel with bandwidth $W$, signal power $P$ and noise power spectral density $\frac{N_0}{2}$ is
>
> $$
> \boxed{C = W\log\left(1 + \frac{P}{N_0 W}\right) \text{ bits per second}}
> $$

**Where it comes from.** A signal of bandwidth $W$ is completely described by $2W$ samples per second (the sampling theorem). Each sample is one use of a Gaussian channel. The power $P$ is shared among $2W$ samples per second, and each sample meets noise of variance $\frac{N_0}{2}$, so the signal-to-noise ratio per sample is $\frac{P/2W}{N_0/2} = \frac{P}{N_0W}$. Each sample therefore carries $\tfrac12\log\left(1 + \frac{P}{N_0W}\right)$ bits, and there are $2W$ of them per second.

**What it means.** More bandwidth means more samples per second, but the same power is spread more thinly over them, and a wider band lets in more noise. The capacity still grows with $W$, but it levels off:

$$
\lim_{W\to\infty} C = \frac{P}{N_0}\log e \approx 1.44\,\frac{P}{N_0} \text{ bits per second.}
$$

With unlimited bandwidth the capacity is proportional to the power. That is the low-SNR straight line of Section 2.2 again, because every sample now has a tiny signal-to-noise ratio.

![Capacity of the band-limited channel against bandwidth. The curve rises quickly, passes through 1 at W equal to P over N0, and flattens toward the limit 1.44 P over N0.](gauss-bandlimited.svg)

---

## Summary

**The channel.** $Y = X + Z$ with $Z \sim \mathcal{N}(0,N)$ independent of $X$, and $E[X^2] \le P$.

**The three steps.**

1. $I(X;Y) = h(Y) - h(Z)$.
2. The output has mean square at most (signal power) $+$ (noise power).
3. A Gaussian has the largest entropy for that mean square, so $I \le \tfrac12\log(1 + \text{SNR})$, with equality for a Gaussian input.

**Formulas.**

| Situation | Capacity |
|---|---|
| One Gaussian channel | $\tfrac12\log\left(1 + \frac{P}{N}\right)$ bits per use |
| Scaled input, $Y = aX + W$, noise variance $N_W$ | $\tfrac12\log\left(1 + \frac{a^2P}{N_W}\right)$ |
| Amplify and forward, link ratios $S_1$, $S_2$ | $\tfrac12\log\left(1 + \frac{S_1S_2}{S_1+S_2+1}\right)$ |
| Two looks, noise correlation $\rho$ | $\tfrac12\log\left(1 + \frac{2P}{N(1+\rho)}\right)$ |
| Vector output | $\tfrac12\log\frac{\lvert K_Y\rvert}{\lvert K_Z\rvert}$ |
| Parallel channels | $\sum_j \tfrac12\log\left(1 + \frac{P_j}{N_j}\right)$ with $P_j = (\nu - N_j)^+$ |
| Parallel channels, cost $\beta_j$ per unit power | the same with $P_j = \left(\frac{\nu}{\beta_j} - N_j\right)^+$ |
| Correlated noise | water-filling over the eigenvalues of $K_Z$ |
| Band-limited | $W\log\left(1 + \frac{P}{N_0W}\right)$ bits per second |

**Facts to remember.**

- Only the signal-to-noise ratio matters, and the Gaussian input is best.
- In a chain, carry the signal and every noise to the output. An amplifier scales the noise that is already there along with the signal.
- Independent looks add up: two looks with independent noise double the SNR. A look with the same noise adds nothing.
- Side information at the receiver that is independent of the input can only help.
- Water-filling: quiet channels get more power, and channels above the water level get none.
- With equal noise, spread the power evenly. Spending it all at once wastes it.
