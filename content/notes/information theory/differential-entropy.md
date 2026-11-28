---
title: 6. Differential Entropy
description: Entropy for continuous random variables. What differential entropy measures and what it does not, quantization, the continuous AEP, the entropy of the Gaussian, mutual information for densities, and why the Gaussian has the largest entropy for a given variance.
date: 2026-11-20
lastmod: 2026-11-20
draft: false
tags:
  - information-theory
  - probability
  - continuous
  - notes
---

So far every random variable has been discrete: a coin, a letter, a bit. Real signals are not. A voltage, a temperature, the position of a robot arm: these take values on a continuous line. **Can we still talk about how many bits such a quantity contains?**

A first attempt fails immediately. Let $X$ be a number chosen uniformly between $0$ and $1$. To write $X$ down exactly we need all of its binary digits, $0.1011010\ldots$, and there are infinitely many. The entropy of a continuous variable, in the old sense, is **infinite**.

But this is the wrong question. Nobody needs a voltage to infinitely many digits. The useful question is: **how many bits do we need to describe $X$ to a given accuracy?** For the uniform number above the answer is easy. To pin it down to $n$ binary digits takes $n$ bits.

Now take a number that is uniform between $0$ and $\tfrac18$. Its first three binary digits after the point are always $000$, so they need not be sent. Describing it to $n$ digits takes only $n - 3$ bits. The distribution is narrower, and it is cheaper to describe by exactly $3$ bits.

![A number uniform on 0 to 1 needs n bits for n binary digits. A number uniform on 0 to one eighth always starts with three zeros, so it needs n minus 3 bits.](diffent-digits.svg)

That offset is the quantity this note is about. The **differential entropy** $h(X)$ is defined so that

$$
\text{bits to describe } X \text{ to } n\text{-digit accuracy} \;\approx\; h(X) + n .
$$

For the uniform number on $[0,1]$, $h(X) = 0$. For the one on $[0, \tfrac18]$, $h(X) = -3$. The accuracy term $n$ is the same for every distribution. The differential entropy is the part that depends on the distribution: **how spread out $X$ is.**

Three things make differential entropy worth learning:

- It measures spread in a precise way: $2^{h(X)}$ is the "effective width" of the distribution.
- It behaves almost like ordinary entropy, with a few traps: it can be negative, and it changes when we change units.
- Mutual information built from it has no traps at all. $I(X;Y)$ for continuous variables is a true number of bits, and it is what gives the capacity of real channels with continuous noise.

This note follows Chapter 8 of Cover & Thomas, *Elements of Information Theory* (second edition), referred to below as "the book".

> [!tip] How to read this note
> Each result is stated, then explained in plain words: what it says and why it is believable. The proofs and derivations are in collapsed boxes titled **Proof**. They are optional. You can skip all of them and still follow the note.

> [!note] What we use from earlier notes
> Every term below is used later. Each has a one-line reminder here.
>
> - **Entropy** $H(X) = -\sum_x p(x)\log p(x)$: the average uncertainty of a discrete variable, in bits. See [[entropy-relative-entropy-mutual-information|entropy and mutual information]].
> - **Relative entropy** $D(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$: how different $p$ is from $q$. It is never negative, and is zero only when $p = q$.
> - **Mutual information** $I(X;Y) = H(X) - H(X|Y)$: the number of bits that one variable tells us about the other.
> - **Typical sequences (the AEP).** A long sequence of $n$ independent draws is almost certainly one of about $2^{nH(X)}$ typical sequences. See [[asymptotic-equipartition-property|the asymptotic equipartition property]].
> - **Channel capacity** $C = \max_{p(x)} I(X;Y)$: the largest rate at which a channel can carry information reliably. See [[channel-capacity|channel capacity]].
> - **Density.** A continuous random variable $X$ has a **probability density** $f(x) \ge 0$ with $\int f(x)\,dx = 1$. The probability that $X$ lands in a small interval of width $\Delta$ around $x$ is about $f(x)\Delta$. A density is not a probability, and it can be larger than $1$.
> - **Support.** The set of $x$ where $f(x) > 0$, that is, the values $X$ can actually take.
> - **Mean and variance.** $\mu = E[X]$ and $\sigma^2 = E[(X-\mu)^2]$. The variance measures how far $X$ typically is from its mean.
> - **Gaussian (normal) distribution** $\mathcal{N}(\mu, \sigma^2)$: the bell curve with density $f(x) = \frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$.
> - **Bits and nats.** $\log$ means base 2 and gives bits. $\ln$ is the natural logarithm and gives **nats**. One nat is $\log e \approx 1.44$ bits. Integrals are easier in nats, so some calculations use them.

---

## 1. Definition and First Examples

### 1.1 From sums to integrals

For a discrete variable, $H(X) = -\sum_x p(x)\log p(x)$. For a continuous variable we replace the probabilities by the density and the sum by an integral.

> **Definition.** The **differential entropy** of a continuous random variable $X$ with density $f(x)$ is
> $$\boxed{h(X) = -\int_S f(x)\log f(x)\,dx}$$
> where $S$ is the support of $X$.

Equivalently, $h(X) = E[-\log f(X)]$: the average of $-\log$ of the density at the point where $X$ lands. We write a small $h$ to keep it apart from the discrete entropy $H$. The value depends only on the density, so it is also written $h(f)$.

The formula looks the same as before, but one thing has changed. A probability $p(x)$ is at most $1$, so $-\log p(x) \ge 0$ and discrete entropy is never negative. A density $f(x)$ can exceed $1$, so $-\log f(x)$ can be negative, and so can $h(X)$.

### 1.2 Uniform distribution

Let $X$ be uniform on an interval of width $a$, so $f(x) = \tfrac1a$ on that interval. Then

$$
h(X) = -\int_0^a \frac1a \log\frac1a\,dx = \log a .
$$

![Three uniform densities of width 2, 1 and one half, with differential entropies +1, 0 and -1 bits.](diffent-uniform-widths.svg)

**What it means.** For a uniform variable, the differential entropy is simply the logarithm of the width of the interval. Doubling the width adds one bit. A width of $1$ gives $h = 0$, and a width below $1$ gives a negative value.

A negative entropy looks alarming, but nothing is wrong. Turn the formula around: $2^{h(X)} = a$ is the width of the interval, which is always positive. Think of $2^{h(X)}$ as the size of the region where $X$ lives. A negative $h$ only says that this region is smaller than one unit.

### 1.3 Gaussian distribution

> **Result.** If $X \sim \mathcal{N}(\mu, \sigma^2)$, then
> $$\boxed{h(X) = \tfrac12 \log\bigl(2\pi e\,\sigma^2\bigr)}$$

**What it means.**

- The entropy depends on the variance $\sigma^2$ and not on the mean $\mu$. Sliding the bell curve left or right does not change how uncertain we are.
- The entropy grows with $\log\sigma$. Doubling the standard deviation $\sigma$ adds one bit, exactly as doubling the width of a uniform did.
- The effective width is $2^{h(X)} = \sqrt{2\pi e}\,\sigma \approx 4.13\,\sigma$. A Gaussian is as uncertain as a uniform variable spread over about four standard deviations.

![A Gaussian density with a uniform density of the same differential entropy drawn over it. The uniform has width 4.13 standard deviations.](diffent-effective-width.svg)

> [!note]- Proof: entropy of the Gaussian
> Work in nats and take $\mu = 0$ (the mean does not matter, see Section 6). With $\phi(x) = \frac{1}{\sqrt{2\pi\sigma^2}}e^{-x^2/2\sigma^2}$,
> $$-\ln\phi(x) = \tfrac12\ln(2\pi\sigma^2) + \frac{x^2}{2\sigma^2}.$$
> Taking the average over $X$ and using $E[X^2] = \sigma^2$,
> $$h(X) = \tfrac12\ln(2\pi\sigma^2) + \frac{E[X^2]}{2\sigma^2} = \tfrac12\ln(2\pi\sigma^2) + \tfrac12 = \tfrac12\ln(2\pi e\sigma^2) \text{ nats}.$$
> Changing the base of the logarithm gives $\tfrac12\log(2\pi e\sigma^2)$ bits.

### 1.4 A small table

| Distribution | Density | Differential entropy |
|---|---|---|
| Uniform on an interval of width $a$ | $\tfrac1a$ | $\log a$ |
| Gaussian, variance $\sigma^2$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$ | $\tfrac12\log(2\pi e\sigma^2)$ |
| Exponential, rate $\lambda$ | $\lambda e^{-\lambda x}$, $x \ge 0$ | $\log\frac{e}{\lambda}$ |
| Laplace, rate $\lambda$ | $\tfrac12\lambda e^{-\lambda\lvert x\rvert}$ | $\log\frac{2e}{\lambda}$ |

In every row the entropy is the logarithm of a length: the width $a$, the standard deviation $\sigma$, or the scale $\tfrac1\lambda$. The last two rows are derived in the problem below.

![Left: the exponential density, which lives on the positive numbers. Right: the Laplace density, a two-sided version. Its entropy is one bit larger.](diffent-exp-laplace.svg)

> [!exercise] HW5 Problem 1: Differential entropy (book Problem 8.1)
> Evaluate the differential entropy $h(X) = -\int f \ln f$ for the following:
>
> **(a)** The exponential density, $f(x) = \lambda e^{-\lambda x}$, $x \ge 0$.
>
> **(b)** The Laplace density, $f(x) = \tfrac12 \lambda e^{-\lambda |x|}$.
>
> **(c)** The sum of $X_1$ and $X_2$, where $X_1$ and $X_2$ are independent Gaussian random variables with means $\mu_i$ and variances $\sigma_i^2$, $i = 1, 2$.

> [!note]- Solution to Problem 1
> The problem uses $\ln$, so the answers are in nats. In each case use $h(X) = E[-\ln f(X)]$.
>
> **(a)** $-\ln f(x) = -\ln\lambda + \lambda x$. The mean of an exponential variable is $E[X] = \tfrac1\lambda$, so
> $$h(X) = -\ln\lambda + \lambda E[X] = 1 - \ln\lambda = \ln\frac{e}{\lambda} \text{ nats}.$$
>
> **(b)** $-\ln f(x) = -\ln\frac{\lambda}{2} + \lambda|x|$. For the Laplace density, $|X|$ is exponential with rate $\lambda$, so $E|X| = \tfrac1\lambda$ and
> $$h(X) = \ln\frac{2}{\lambda} + 1 = \ln\frac{2e}{\lambda} \text{ nats}.$$
> This is $\ln 2$ nats (one bit) more than the exponential. The Laplace density is an exponential with a random sign attached, and the sign costs one extra bit.
>
> **(c)** The sum of independent Gaussians is Gaussian. Its mean is $\mu_1 + \mu_2$ and its variance is $\sigma_1^2 + \sigma_2^2$. The entropy of a Gaussian depends only on the variance, so
> $$h(X_1 + X_2) = \tfrac12\ln\bigl(2\pi e(\sigma_1^2 + \sigma_2^2)\bigr) \text{ nats}.$$

---

## 2. What Differential Entropy Measures: Quantization

The introduction claimed that $h(X) + n$ is the number of bits needed to describe $X$ to $n$-digit accuracy. Here is where that comes from.

To turn a continuous variable into a discrete one, chop the line into bins of width $\Delta$ and record only which bin $X$ falls into. This is **quantization**. Call the result $X^\Delta$. It is an ordinary discrete random variable, so it has an ordinary entropy $H(X^\Delta)$.

![A bell-shaped density divided into bins of width delta. The probability of a bin is about the density times delta.](diffent-quantization.svg)

> **Theorem (quantization).** If the density of $X$ is well behaved (Riemann integrable), then as the bins shrink,
> $$\boxed{H(X^\Delta) + \log\Delta \;\to\; h(X) \quad\text{as } \Delta \to 0}$$

In other words, $H(X^\Delta) \approx h(X) + \log\frac1\Delta$ for small bins. With bins of width $\Delta = 2^{-n}$, which is $n$-binary-digit accuracy, this reads $H(X^\Delta) \approx h(X) + n$.

**What it means.** The cost of describing a continuous variable splits into two parts.

- $\log\frac1\Delta$ is the price of the accuracy we ask for. Halving the bin width costs exactly one more bit. This part is the same for every distribution, and it goes to infinity as $\Delta \to 0$. That is the "infinitely many digits" from the introduction.
- $h(X)$ is the part that belongs to the distribution. It is what remains when the accuracy term is subtracted.

So differential entropy is **not** the information content of $X$. That is infinite. It is a *relative* measure: it tells us how much more or less it costs to describe $X$ than to describe a uniform variable on an interval of width $1$, at any fixed accuracy.

**Examples.**

| Variable | $h(X)$ | Bits for $n$-digit accuracy | Why |
|---|---|---|---|
| Uniform on $[0, 1]$ | $0$ | $n$ | The first $n$ binary digits are fair coin flips. |
| Uniform on $[0, \tfrac18]$ | $-3$ | $n - 3$ | The first three digits are always $000$. |
| Gaussian with $\sigma^2 = 100$ | $\tfrac12\log(2\pi e \cdot 100) \approx 5.37$ | $n + 5.37$ | The value ranges over tens of units, so digits before the point are needed too. |

> [!note] A discrete variable has differential entropy $-\infty$
> If $X$ takes only a few isolated values, then once the bins are small enough, shrinking them further costs nothing. $H(X^\Delta)$ stays fixed while $\log\Delta \to -\infty$, so $h(X) = -\infty$. This agrees with the "size" picture: $2^{-\infty} = 0$, and a set of isolated points has zero width.

> [!note]- Proof: the quantization theorem
> Inside the $i$-th bin pick the point $x_i$ where $f(x_i)\Delta$ equals the probability of the bin, $p_i = \int_{\text{bin } i} f(x)\,dx$. Such a point exists by the mean value theorem when $f$ is continuous on the bin. Then
> $$H(X^\Delta) = -\sum_i p_i\log p_i = -\sum_i f(x_i)\Delta\,\log\bigl(f(x_i)\Delta\bigr) = -\sum_i \Delta\, f(x_i)\log f(x_i) \;-\; \log\Delta ,$$
> where the last step uses $\sum_i f(x_i)\Delta = \int f = 1$. As $\Delta\to 0$ the first sum is a Riemann sum that converges to $-\int f\log f = h(X)$. So $H(X^\Delta) + \log\Delta \to h(X)$.

---

## 3. The AEP for Continuous Variables

For discrete variables the AEP said that a long i.i.d. sequence is almost certainly one of about $2^{nH(X)}$ typical sequences. For continuous variables we cannot count sequences, because there are infinitely many. We measure **volume** instead. The volume of a set $A$ in $n$ dimensions is $\text{Vol}(A) = \int_A dx_1\cdots dx_n$: length when $n=1$, area when $n=2$, and so on.

> **Theorem (AEP for continuous variables).** Let $X_1, \ldots, X_n$ be i.i.d. with density $f$. Then
> $$-\frac1n\log f(X_1, \ldots, X_n) \to h(X) \quad\text{in probability}.$$
> Define the **typical set** $A_\epsilon^{(n)}$ as the sequences $x^n$ with $\bigl|-\tfrac1n\log f(x^n) - h(X)\bigr| \le \epsilon$. For large $n$:
>
> 1. $\Pr\bigl(X^n \in A_\epsilon^{(n)}\bigr) > 1 - \epsilon$.
> 2. $\text{Vol}\bigl(A_\epsilon^{(n)}\bigr) \le 2^{n(h(X)+\epsilon)}$.
> 3. $\text{Vol}\bigl(A_\epsilon^{(n)}\bigr) \ge (1-\epsilon)\,2^{n(h(X)-\epsilon)}$.
>
> Moreover, no set with probability close to $1$ has a much smaller volume.

**What it means.** A long sequence of $n$ draws is a point in $n$-dimensional space. The theorem says that this point almost certainly lands in a region of volume about $2^{nh(X)}$, and that no smaller region captures most of the probability.

![Inside the space of all sequences, a small region called the typical set holds almost all the probability. Its volume is about 2 to the n h, the same as a cube with side 2 to the h.](diffent-typical-volume.svg)

A cube in $n$ dimensions with volume $2^{nh}$ has side length $2^{h}$. This gives the cleanest reading of differential entropy:

> **$2^{h(X)}$ is the side length, per coordinate, of the smallest box that contains most of the probability.**

Low entropy means the variable is confined to a small effective volume. High entropy means it is widely dispersed. The discrete and continuous pictures match:

| | Discrete | Continuous |
|---|---|---|
| Where long sequences live | about $2^{nH(X)}$ typical sequences | a region of volume about $2^{nh(X)}$ |
| Per symbol | $2^{H(X)}$ = effective number of values | $2^{h(X)}$ = effective width |

> [!note]- Proof: the continuous AEP
> **Convergence.** $-\frac1n\log f(X^n) = \frac1n\sum_i -\log f(X_i)$ is an average of i.i.d. terms with mean $E[-\log f(X)] = h(X)$. The law of large numbers gives convergence in probability, which is also property 1.
>
> **Property 2.** Every point of the typical set has density at least $2^{-n(h+\epsilon)}$. Since the total probability is at most $1$,
> $$1 \ge \int_{A_\epsilon^{(n)}} f(x^n)\,dx^n \ge 2^{-n(h+\epsilon)}\,\text{Vol}\bigl(A_\epsilon^{(n)}\bigr).$$
>
> **Property 3.** Every point of the typical set has density at most $2^{-n(h-\epsilon)}$, and for large $n$ the set has probability at least $1-\epsilon$:
> $$1 - \epsilon \le \int_{A_\epsilon^{(n)}} f(x^n)\,dx^n \le 2^{-n(h-\epsilon)}\,\text{Vol}\bigl(A_\epsilon^{(n)}\bigr).$$

---

## 4. Several Variables and the Multivariate Gaussian

### 4.1 Joint and conditional differential entropy

The definitions carry over from the discrete case with integrals in place of sums.

- **Joint:** $h(X_1, \ldots, X_n) = -\int f(x^n)\log f(x^n)\,dx^n$, for variables with joint density $f(x_1,\ldots,x_n)$.
- **Conditional:** $h(X|Y) = -\int f(x,y)\log f(x|y)\,dx\,dy$, where $f(x|y) = f(x,y)/f(y)$ is the density of $X$ once $Y = y$ is known.

They are related as before: $h(X|Y) = h(X,Y) - h(Y)$. In words, the uncertainty left in $X$ after learning $Y$ is the joint uncertainty minus the uncertainty of $Y$.

### 4.2 Entropy of a multivariate Gaussian

Several Gaussian variables are described together by a **covariance matrix** $K$. Its entry $K_{ij} = E[(X_i-\mu_i)(X_j-\mu_j)]$ says how $X_i$ and $X_j$ vary together. The diagonal entries are the variances. The **determinant** $|K|$ is a single number computed from the matrix. Geometrically, $\sqrt{|K|}$ is proportional to the volume of the cloud of points that the variables form.

> **Theorem (entropy of a multivariate normal).** If $X_1, \ldots, X_n$ are jointly Gaussian with covariance matrix $K$, then
> $$\boxed{h(X_1, \ldots, X_n) = \tfrac12\log\bigl((2\pi e)^n\,|K|\bigr)}$$

**What it means.** This is the one-dimensional formula $\tfrac12\log(2\pi e\sigma^2)$ with the variance replaced by the determinant. The entropy is again the logarithm of a volume: the volume of the ellipsoid in which the Gaussian vector lives.

Correlation shrinks that volume. For two variables with variance $\sigma^2$ each and correlation $\rho$,

$$
K = \begin{pmatrix} \sigma^2 & \rho\sigma^2 \\ \rho\sigma^2 & \sigma^2 \end{pmatrix}, \qquad |K| = \sigma^4(1 - \rho^2).
$$

When $\rho = 0$ the cloud is a round disc and $|K| = \sigma^4$. As $\rho \to \pm 1$ the cloud flattens onto a line, $|K| \to 0$, and the joint entropy goes to $-\infty$. Two variables that move together are, jointly, much less uncertain than two independent ones.

![Three clouds of points for correlation 0, 0.6 and 0.95. The cloud flattens toward a line and the joint entropy drops from 4.09 to 3.77 to 2.42 bits.](diffent-correlation-ellipses.svg)

> [!note]- Proof: entropy of a multivariate normal
> The density is $f(\mathbf{x}) = \dfrac{1}{(2\pi)^{n/2}|K|^{1/2}}\exp\bigl(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^T K^{-1}(\mathbf{x}-\boldsymbol\mu)\bigr)$. In nats,
> $$h = E[-\ln f(\mathbf{X})] = \tfrac12\ln\bigl((2\pi)^n|K|\bigr) + \tfrac12 E\bigl[(\mathbf{X}-\boldsymbol\mu)^T K^{-1}(\mathbf{X}-\boldsymbol\mu)\bigr].$$
> The expectation of the quadratic form equals $\sum_{i,j}(K^{-1})_{ij}K_{ji} = \text{trace}(K^{-1}K) = n$. So
> $$h = \tfrac12\ln\bigl((2\pi)^n|K|\bigr) + \tfrac{n}{2} = \tfrac12\ln\bigl((2\pi e)^n|K|\bigr) \text{ nats}.$$

---

## 5. Relative Entropy and Mutual Information

### 5.1 Definitions

> **Definition.** The **relative entropy** between two densities $f$ and $g$ is
> $$D(f\|g) = \int f(x)\log\frac{f(x)}{g(x)}\,dx .$$
> The **mutual information** between $X$ and $Y$ with joint density $f(x,y)$ is
> $$I(X;Y) = \int f(x,y)\log\frac{f(x,y)}{f(x)f(y)}\,dx\,dy = D\bigl(f(x,y)\,\|\,f(x)f(y)\bigr).$$

As in the discrete case,

$$
I(X;Y) = h(X) - h(X|Y) = h(Y) - h(Y|X) = h(X) + h(Y) - h(X,Y).
$$

### 5.2 Why these two are better behaved than $h$

Section 2 showed that $h(X)$ is entropy with an accuracy term $\log\frac1\Delta$ removed. Mutual information is a **difference** of two entropies, and when we quantize, the accuracy term appears in both and cancels:

$$
I(X^\Delta; Y) = H(X^\Delta) - H(X^\Delta|Y) \approx \bigl[h(X) - \log\Delta\bigr] - \bigl[h(X|Y) - \log\Delta\bigr] = I(X;Y).
$$

**What it means.** Mutual information for continuous variables is the limit of the mutual information between their quantized versions. It is a true number of bits, with no hidden offset. All the oddities of $h$ disappear:

| | Differential entropy $h(X)$ | Relative entropy and mutual information |
|---|---|---|
| Sign | can be negative | never negative |
| Change of units (meters to centimeters) | changes | unchanged |
| Meaning | relative: bits compared with a unit-width uniform | absolute: actual bits |

This is the reason the continuous theory works at all. Channel capacity is a mutual information, so it keeps its meaning for channels with continuous inputs, outputs and noise.

> [!note] The general definition
> The book takes this one step further and *defines* mutual information for any pair of random variables as the largest value obtained over all ways of quantizing them, $I(X;Y) = \sup I([X]; [Y])$. This single definition covers discrete variables, continuous variables, and mixtures of both, such as a discrete input with a continuous output (Problem 3 below).

### 5.3 Example: correlated Gaussians

> **Result.** If $X$ and $Y$ are jointly Gaussian with correlation coefficient $\rho$, then
> $$\boxed{I(X;Y) = -\tfrac12\log\bigl(1 - \rho^2\bigr)}$$

The **correlation coefficient** $\rho = \frac{E[(X-\mu_X)(Y-\mu_Y)]}{\sigma_X\sigma_Y}$ is a number between $-1$ and $1$ that measures how closely the two variables follow a straight-line relationship.

![The curve I = -1/2 log(1 - rho squared) against the correlation rho. It is 0 at rho = 0 and goes to infinity as rho approaches 1.](diffent-gaussian-mi.svg)

**What it means.**

- The answer depends only on $\rho$. The variances have dropped out, as expected: rescaling $X$ or $Y$ changes units, and mutual information does not care about units.
- At $\rho = 0$ the variables are independent and share $0$ bits.
- As $\rho \to \pm1$ the mutual information grows without bound. If $Y$ determines $X$ exactly, then knowing $Y$ reveals all the infinitely many digits of $X$. This cannot happen for discrete variables, where $I(X;Y) \le H(X)$ is finite.

> [!note]- Proof: mutual information of correlated Gaussians
> Take both variances equal to $\sigma^2$ (rescaling does not change $I$). Then $h(X) = h(Y) = \tfrac12\log(2\pi e\sigma^2)$, and by Section 4.2, $h(X,Y) = \tfrac12\log\bigl((2\pi e)^2\sigma^4(1-\rho^2)\bigr)$. So
> $$I(X;Y) = h(X) + h(Y) - h(X,Y) = \tfrac12\log\frac{(2\pi e\sigma^2)^2}{(2\pi e)^2\sigma^4(1-\rho^2)} = -\tfrac12\log(1-\rho^2).$$

> [!exercise] HW5 Problem 4: Gaussian mutual information (book Problem 8.9)
> Suppose that $(X, Y, Z)$ are jointly Gaussian and that $X \to Y \to Z$ forms a Markov chain. Let $X$ and $Y$ have correlation coefficient $\rho_1$ and let $Y$ and $Z$ have correlation coefficient $\rho_2$. Find $I(X;Z)$.

> [!note]- Solution to Problem 4
> $X$ and $Z$ are jointly Gaussian, so by the result above $I(X;Z) = -\tfrac12\log(1 - \rho_{XZ}^2)$. We only need the correlation $\rho_{XZ}$ between $X$ and $Z$.
>
> Shifting and rescaling do not change correlations or mutual information, so assume all three variables have mean $0$ and variance $1$. Then $\rho_{XZ} = E[XZ]$.
>
> For jointly Gaussian variables, the best guess of $X$ given $Y$ is $E[X|Y] = \rho_1 Y$, and similarly $E[Z|Y] = \rho_2 Y$. The Markov chain $X \to Y \to Z$ means that $X$ and $Z$ are independent once $Y$ is known, so $E[XZ\mid Y] = E[X|Y]\,E[Z|Y]$. Therefore
> $$\rho_{XZ} = E[XZ] = E\bigl[E[X|Y]\,E[Z|Y]\bigr] = \rho_1\rho_2\,E[Y^2] = \rho_1\rho_2 .$$
>
> Hence
> $$I(X;Z) = -\tfrac12\log\bigl(1 - \rho_1^2\rho_2^2\bigr).$$
>
> *Check.* Since $\rho_2^2 \le 1$, this is at most $-\tfrac12\log(1-\rho_1^2) = I(X;Y)$, as the data processing inequality requires. Correlations multiply along a Markov chain, so each extra step can only weaken the link.

---

## 6. Properties

Most properties of entropy survive the move to continuous variables. A few do not. This section sorts them.

### 6.1 What stays the same

> **Theorem.** For densities,
>
> 1. $D(f\|g) \ge 0$, with equality only when $f = g$ (almost everywhere).
> 2. $I(X;Y) \ge 0$, with equality only when $X$ and $Y$ are independent.
> 3. $h(X|Y) \le h(X)$, with equality only when $X$ and $Y$ are independent.
> 4. **Chain rule:** $h(X_1, \ldots, X_n) = \sum_{i=1}^n h(X_i \mid X_1, \ldots, X_{i-1})$.
> 5. **Independence bound:** $h(X_1, \ldots, X_n) \le \sum_{i=1}^n h(X_i)$, with equality only when the $X_i$ are independent.

**What it means.** These are the same statements as for discrete variables, and they mean the same things.

- (1) Two different densities are always a positive "distance" apart.
- (2) and (3) Knowing $Y$ can never make us more uncertain about $X$ on average. **Conditioning reduces entropy.**
- (4) The uncertainty of a group can be added up one variable at a time, each given the ones before it.
- (5) Dependence between variables can only reduce their joint uncertainty.

> [!note]- Proof: properties that carry over
> **(1)** Use Jensen's inequality for the concave function $\log$:
> $$-D(f\|g) = \int f\log\frac{g}{f} \le \log\int f\,\frac{g}{f} = \log\int_S g \le \log 1 = 0 .$$
> Equality in Jensen requires $g/f$ to be constant, which forces $f = g$.
>
> **(2)** $I(X;Y) = D\bigl(f(x,y)\,\|\,f(x)f(y)\bigr) \ge 0$ by (1), with equality only when $f(x,y) = f(x)f(y)$.
>
> **(3)** $h(X) - h(X|Y) = I(X;Y) \ge 0$.
>
> **(4)** follows from $f(x_1,\ldots,x_n) = \prod_i f(x_i|x_1,\ldots,x_{i-1})$ by taking $-\log$ and averaging.
>
> **(5)** Apply (3) to each term of (4): $h(X_i|X_1,\ldots,X_{i-1}) \le h(X_i)$.

> [!note]- Application: Hadamard's inequality
> Apply the independence bound to a Gaussian vector with covariance $K$. The left side is $\tfrac12\log((2\pi e)^n|K|)$ and each term on the right is $\tfrac12\log(2\pi e K_{ii})$. Comparing gives
> $$|K| \le \prod_{i=1}^n K_{ii},$$
> a fact about matrices: the determinant of a nonnegative definite matrix is at most the product of its diagonal entries. Several determinant inequalities can be proved this way, by reading an entropy inequality for Gaussians. Problem 2 below is another example.

### 6.2 What is different: shifting and scaling

> **Theorem.**
>
> - **Translation:** $h(X + c) = h(X)$ for any constant $c$.
> - **Scaling:** $h(aX) = h(X) + \log|a|$ for any constant $a \ne 0$.
> - **Vectors:** $h(A\mathbf{X}) = h(\mathbf{X}) + \log|\det A|$ for any invertible matrix $A$.

**What it means.**

- *Translation.* Moving a distribution along the line does not change its spread, so the entropy is unchanged. This is why the entropy of a Gaussian does not depend on its mean.
- *Scaling.* Stretching a distribution by a factor $a$ makes it $a$ times wider, which adds $\log|a|$ bits. The uniform examples of Section 1.2 showed exactly this: twice the width, one more bit.

![Left: a bell curve moved sideways has the same entropy. Right: a bell curve stretched to twice the width has one more bit of entropy.](diffent-shift-scale.svg)

The scaling rule is the main trap. Discrete entropy does not change when we relabel the values: $H(2X) = H(X)$. Differential entropy does change: $h(2X) = h(X) + 1$. It follows that $h$ depends on the **units** of measurement. A length measured in centimeters has $\log 100 \approx 6.64$ bits more differential entropy than the same length measured in meters. No information was gained by switching units. The number changed because $h$ is measured relative to "one unit of width", and the unit changed.

Mutual information is safe: $I(aX; Y) = I(X;Y)$, because the $\log|a|$ appears in both $h(aX)$ and $h(aX|Y)$ and cancels.

> [!note]- Proof: translation and scaling
> **Translation.** The density of $X + c$ is $f(x - c)$. Substituting $x' = x - c$ in the integral $-\int f(x-c)\log f(x-c)\,dx$ gives back $h(X)$.
>
> **Scaling.** Let $Y = aX$. Its density is $f_Y(y) = \frac{1}{|a|}f_X\bigl(\frac{y}{a}\bigr)$: the curve is stretched by $|a|$ and lowered by $|a|$ so that the area stays $1$. Then
> $$h(aX) = -\int f_Y(y)\log f_Y(y)\,dy = -\int \frac{1}{|a|}f_X\Bigl(\frac{y}{a}\Bigr)\log\Bigl[\frac{1}{|a|}f_X\Bigl(\frac{y}{a}\Bigr)\Bigr]dy = -\int f_X(x)\log f_X(x)\,dx + \log|a| ,$$
> after the change of variables $x = y/a$.
>
> **Vectors.** The same calculation with the density $f_Y(\mathbf{y}) = \frac{1}{|\det A|}f_X(A^{-1}\mathbf{y})$.

---

## 7. The Gaussian Has the Largest Entropy

This is the most used result of the chapter.

> **Theorem (maximum entropy).** Let $X$ be any random variable with variance $\sigma^2$. Then
> $$\boxed{h(X) \le \tfrac12\log\bigl(2\pi e\,\sigma^2\bigr)}$$
> with equality only when $X$ is Gaussian. More generally, if a random vector $\mathbf{X}$ has covariance matrix $K$, then $h(\mathbf{X}) \le \tfrac12\log\bigl((2\pi e)^n|K|\bigr)$, with equality only when $\mathbf{X} \sim \mathcal{N}(0, K)$.

![A uniform, a Laplace and a Gaussian density with the same variance. Their differential entropies are 1.79, 1.94 and 2.05 bits.](diffent-max-entropy.svg)

**What it means.** Fix the variance, which fixes the average "power" or spread of a variable. Among all the densities with that variance, the bell curve is the most random one. Any other shape with the same variance, whether flat-topped, peaked or lopsided, has more structure and is cheaper to describe.

Two consequences explain why Gaussians are everywhere in communication theory.

- **Gaussian noise is the worst noise.** For a given noise power, Gaussian noise has the most entropy, so it destroys the most information. A system designed for Gaussian noise is designed for the worst case.
- **Gaussian signals carry the most.** For a given signal power, a Gaussian output has the largest entropy. This is why the best input to a channel with Gaussian noise is itself Gaussian. The capacity formula $\tfrac12\log(1 + P/N)$ of the Gaussian channel (Chapter 9 of the book) comes straight from this theorem.

What is being maximized depends on the constraint. With a different constraint, a different distribution wins.

| Constraint | Maximum-entropy distribution | Its entropy |
|---|---|---|
| Fixed variance $\sigma^2$ | Gaussian | $\tfrac12\log(2\pi e\sigma^2)$ |
| Values confined to an interval of width $a$ | Uniform | $\log a$ |

> [!note]- Proof: the Gaussian maximizes entropy
> Let $g$ be any density with mean $0$ and variance $\sigma^2$, and let $\phi$ be the Gaussian density with the same variance. Since relative entropy is never negative,
> $$0 \le D(g\|\phi) = \int g\log\frac{g}{\phi} = -h(g) - \int g\log\phi .$$
> Now $\log\phi(x) = -\tfrac12\log(2\pi\sigma^2) - \frac{x^2}{2\sigma^2}\log e$ involves $x$ only through $x^2$. So $\int g\log\phi$ depends on $g$ only through $\int g(x)x^2\,dx = \sigma^2$, which is the same for $g$ and for $\phi$. Therefore $\int g\log\phi = \int\phi\log\phi = -h(\phi)$, and
> $$0 \le -h(g) + h(\phi) \quad\Longrightarrow\quad h(g) \le h(\phi) = \tfrac12\log(2\pi e\sigma^2).$$
> Equality requires $D(g\|\phi) = 0$, that is, $g = \phi$. The vector case is identical, with $\log\phi_K$ a quadratic form whose average depends only on the covariance matrix.
>
> **The uniform case.** If $g$ lives on an interval of width $a$ and $u = \tfrac1a$ is the uniform density there, then $0 \le D(g\|u) = -h(g) + \log a$, so $h(g) \le \log a$.

> [!exercise] HW5 Problem 2: Concavity of determinants (book Problem 8.2)
> Let $K_1$ and $K_2$ be two symmetric nonnegative definite $n \times n$ matrices. Prove the following result:
> $$|\lambda K_1 + \bar\lambda K_2| \ge |K_1|^{\lambda}\,|K_2|^{\bar\lambda}, \qquad\text{for } 0 \le \lambda \le 1,\ \bar\lambda = 1 - \lambda,$$
> where $|K|$ denotes the determinant of $K$.
>
> *Hint:* Let $\mathbf{Z} = \mathbf{X}_\theta$, where $\mathbf{X}_1 \sim \mathcal{N}(0, K_1)$, $\mathbf{X}_2 \sim \mathcal{N}(0, K_2)$ and $\theta$ = Bernoulli($\lambda$). Then use $h(\mathbf{Z} \mid \theta) \le h(\mathbf{Z})$.

> [!note]- Solution to Problem 2
> If $|K_1| = 0$ or $|K_2| = 0$ the right side is $0$ and there is nothing to prove, because the determinant of a nonnegative definite matrix is never negative. So assume both are positive.
>
> **Set-up.** Flip a coin $\theta$ that picks index $1$ with probability $\lambda$ and index $2$ with probability $\bar\lambda$, independently of $\mathbf{X}_1$ and $\mathbf{X}_2$. Let $\mathbf{Z} = \mathbf{X}_\theta$: a random vector that is drawn from $\mathcal{N}(0,K_1)$ or from $\mathcal{N}(0,K_2)$ depending on the coin. $\mathbf{Z}$ is a *mixture* of two Gaussians. It is generally not Gaussian.
>
> **Left side: $h(\mathbf{Z}|\theta)$.** Once the coin is known, $\mathbf{Z}$ is Gaussian, so by Section 4.2
> $$h(\mathbf{Z}|\theta) = \lambda\cdot\tfrac12\log\bigl((2\pi e)^n|K_1|\bigr) + \bar\lambda\cdot\tfrac12\log\bigl((2\pi e)^n|K_2|\bigr) = \tfrac12\log\bigl((2\pi e)^n\,|K_1|^\lambda|K_2|^{\bar\lambda}\bigr).$$
>
> **Right side: $h(\mathbf{Z})$.** $\mathbf{Z}$ has mean $0$ and covariance
> $$E[\mathbf{Z}\mathbf{Z}^T] = \lambda K_1 + \bar\lambda K_2 .$$
> By the maximum entropy theorem, any vector with this covariance has entropy at most that of the Gaussian:
> $$h(\mathbf{Z}) \le \tfrac12\log\bigl((2\pi e)^n\,|\lambda K_1 + \bar\lambda K_2|\bigr).$$
>
> **Combine.** Conditioning reduces entropy, $h(\mathbf{Z}|\theta) \le h(\mathbf{Z})$, so
> $$\tfrac12\log\bigl((2\pi e)^n\,|K_1|^\lambda|K_2|^{\bar\lambda}\bigr) \le \tfrac12\log\bigl((2\pi e)^n\,|\lambda K_1 + \bar\lambda K_2|\bigr).$$
> Cancelling the common terms gives $|K_1|^\lambda|K_2|^{\bar\lambda} \le |\lambda K_1 + \bar\lambda K_2|$.
>
> *What it says.* Taking logarithms, $\log|\lambda K_1 + \bar\lambda K_2| \ge \lambda\log|K_1| + \bar\lambda\log|K_2|$: the function $\log|K|$ is concave. A purely algebraic fact about matrices has been proved using two ideas about uncertainty: knowing the coin cannot hurt, and Gaussians are the most uncertain.

> [!exercise] HW5 Problem 3: Channel with uniformly distributed noise (book Problem 8.8)
> Consider an additive channel whose input alphabet is $\mathcal{X} = \{0, \pm1, \pm2\}$, and whose output is $Y = X + Z$, where $Z$ is uniformly distributed over the interval $[-1, 1]$. Thus the input of the channel is a discrete random variable, while the output is continuous. Calculate the capacity $C = \max_{p(x)} I(X;Y)$ of this channel.

> [!note]- Solution to Problem 3
> Use the same recipe as in the [[channel-capacity|channel capacity]] note: $I(X;Y) = h(Y) - h(Y|X)$. Find the noise term, then make the output entropy as large as possible.
>
> **Noise.** Given $X = x$, the output is $x + Z$, a shifted copy of the noise. Translation does not change entropy, so
> $$h(Y|X) = h(Z) = \log 2 = 1 \text{ bit},$$
> because $Z$ is uniform on an interval of width $2$. This does not depend on $p(x)$.
>
> **Output.** $Y$ always lies in $[-3, 3]$, an interval of width $6$. By the maximum entropy table in Section 7, $h(Y) \le \log 6$, with equality only if $Y$ is uniform on $[-3,3]$.
>
> Can we make $Y$ uniform? Write $p_k = \Pr(X = k)$. Each input $k$ spreads its probability evenly over $[k-1, k+1]$ with height $\tfrac{p_k}{2}$. The density of $Y$ on the six unit intervals is
>
> | Interval | $(-3,-2)$ | $(-2,-1)$ | $(-1,0)$ | $(0,1)$ | $(1,2)$ | $(2,3)$ |
> |---|---|---|---|---|---|---|
> | Density of $Y$ | $\frac{p_{-2}}{2}$ | $\frac{p_{-2}+p_{-1}}{2}$ | $\frac{p_{-1}+p_0}{2}$ | $\frac{p_0+p_1}{2}$ | $\frac{p_1+p_2}{2}$ | $\frac{p_2}{2}$ |
>
> For all six to equal $\tfrac16$ we need $p_{-2} = p_2 = \tfrac13$, then $p_{-1} = p_1 = 0$, then $p_0 = \tfrac13$. This is a valid distribution, so the bound is achieved.
>
> **Capacity.**
> $$C = \log 6 - \log 2 = \log 3 \approx 1.58 \text{ bits},$$
> achieved by using only the inputs $-2$, $0$, $2$, each with probability $\tfrac13$.

![Inputs -2, 0 and 2 produce outputs in the intervals -3 to -1, -1 to 1 and 1 to 3, which do not overlap. Inputs -1 and 1 are not used.](diffent-uniform-noise-channel.svg)

The answer has the same explanation as the noisy typewriter in the channel capacity note. Each input is smeared over an interval of width $2$. Inputs that are $2$ apart produce outputs that never overlap, so the receiver can always tell them apart. Three such inputs fit, which gives $\log 3$ bits with no errors at all. The inputs $\pm1$ would overlap with their neighbours, and the best strategy is to leave them unused.

---

## 8. Entropy Limits How Well We Can Estimate

Fano's inequality said that if a discrete variable has a lot of entropy left after observing something, then it cannot be guessed reliably. The continuous version replaces "probability of a wrong guess" with **mean squared error**: the average of the squared distance between $X$ and our estimate $\hat X$, written $E(X - \hat X)^2$.

> **Theorem (estimation error and differential entropy).** For any random variable $X$ and any estimate $\hat X$, with $h(X)$ in nats,
> $$\boxed{E(X - \hat X)^2 \ge \frac{1}{2\pi e}\,e^{2h(X)}}$$
> with equality only if $X$ is Gaussian and $\hat X$ is its mean. If the estimate may use side information $Y$, the same holds with $h(X|Y)$ in place of $h(X)$:
> $$E\bigl(X - \hat X(Y)\bigr)^2 \ge \frac{1}{2\pi e}\,e^{2h(X|Y)} .$$

**What it means.** The more differential entropy a variable has, the larger the error of *any* estimate of it must be. Entropy sets a floor under the squared error that no cleverness can get below.

The right-hand side, $\frac{1}{2\pi e}e^{2h(X)}$, has a simple interpretation. It is the variance of the Gaussian that has the same entropy as $X$. For a Gaussian $X$ it equals $\sigma^2$ exactly, and the bound says the obvious: guessing the mean leaves an error of $\sigma^2$. For any other distribution it is smaller than the variance.

With side information, the bound says that $Y$ helps us estimate $X$ only as much as it lowers the remaining entropy $h(X|Y)$. Each bit of mutual information between $X$ and $Y$ can lower the floor on the squared error by at most a factor of four.

> [!note]- Proof: estimation error and differential entropy
> For any estimate $\hat X$ that does not depend on $X$,
> $$E(X - \hat X)^2 \ge \min_{c} E(X - c)^2 = E(X - E[X])^2 = \text{Var}(X),$$
> because the mean is the best constant guess in the squared-error sense. By the maximum entropy theorem (in nats), $h(X) \le \tfrac12\ln\bigl(2\pi e\,\text{Var}(X)\bigr)$, which rearranges to
> $$\text{Var}(X) \ge \frac{1}{2\pi e}e^{2h(X)} .$$
> Equality in the first step needs $\hat X = E[X]$. Equality in the second needs $X$ to be Gaussian. With side information, apply the same argument for each value $Y = y$ and average.

---

## Summary

| Concept | Statement |
|---------|-------------|
| Differential entropy | $h(X) = -\int f\log f$. Measures spread: $2^{h(X)}$ is the effective width. |
| Uniform, width $a$ | $h = \log a$. Negative when $a < 1$. |
| Gaussian, variance $\sigma^2$ | $h = \tfrac12\log(2\pi e\sigma^2)$ |
| Multivariate Gaussian | $h = \tfrac12\log\bigl((2\pi e)^n\lvert K\rvert\bigr)$ |
| Quantization | $H(X^\Delta) \approx h(X) + \log\frac1\Delta$: accuracy cost plus $h(X)$ |
| AEP | Long sequences fill a volume of about $2^{nh(X)}$ |
| Mutual information | $I(X;Y) = h(X) - h(X \mid Y) \ge 0$. A true number of bits, unaffected by units. |
| Correlated Gaussians | $I(X;Y) = -\tfrac12\log(1-\rho^2)$ |
| Same as discrete | $D \ge 0$, conditioning reduces entropy, chain rule, independence bound |
| Different from discrete | $h$ can be negative; $h(aX) = h(X) + \log\lvert a\rvert$ |
| Maximum entropy | For fixed variance, the Gaussian has the largest $h$ |
| Estimation | $E(X-\hat X)^2 \ge \frac{1}{2\pi e}e^{2h(X)}$ |

The main ideas in one paragraph: a continuous variable needs infinitely many bits to describe exactly, so we separate the cost of accuracy from the cost of the distribution. The second part is the differential entropy, the logarithm of the effective width. It can be negative and it depends on units, so it is not an amount of information by itself. Differences of differential entropies are well behaved: mutual information is a true number of bits. For a fixed variance the Gaussian is the most spread out distribution, which is why it is both the hardest noise to fight and the best signal to send.

The book closes the chapter with three parallel statements that tie the notes together:

- $2^{H(X)}$ is the effective alphabet size of a discrete random variable.
- $2^{h(X)}$ is the effective width of the support of a continuous random variable.
- $2^{C}$ is the effective alphabet size of a channel of capacity $C$.
