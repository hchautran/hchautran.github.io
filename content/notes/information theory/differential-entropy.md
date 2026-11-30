---
title: 6. Differential Entropy
description: Entropy for continuous random variables. What differential entropy measures and what it does not, quantization, the entropy of the Gaussian, mutual information for densities, and why the Gaussian has the largest entropy for a given variance.
date: 2026-11-20
lastmod: 2026-11-28
draft: false
tags:
  - information-theory
  - probability
  - continuous
  - notes
---

So far every random variable has been discrete: a coin, a letter, a bit. Real signals are not. A voltage, a temperature, the position of a robot arm: these take values on a continuous line. **Can we still talk about how many bits such a quantity contains?**

A first attempt fails immediately. Let $X$ be a number chosen uniformly between $0$ and $1$. To write $X$ down exactly we need all of its binary digits, $0.1011010\ldots$, and there are infinitely many. In the old sense, the entropy of a continuous variable is **infinite**.

But that is the wrong question, because nobody needs a voltage to infinitely many digits. The useful question is: **how many bits do we need to describe $X$ to a given accuracy?** For the uniform number above the answer is easy. Its binary digits are fair coin flips, so pinning it down to $n$ binary digits takes $n$ bits.

Now take a number that is uniform between $0$ and $\tfrac18$. Its first three binary digits after the point are always $000$, so they need not be sent. Describing it to $n$ digits takes only $n - 3$ bits. The distribution is narrower, and it is cheaper to describe by exactly $3$ bits.

![A number uniform on 0 to 1 needs n bits for n binary digits. A number uniform on 0 to one eighth always starts with three zeros, so it needs n minus 3 bits.](diffent-digits.svg)

That offset is what this note is about. The **differential entropy** $h(X)$ is the quantity for which

$$
\text{bits to describe } X \text{ to } n\text{-digit accuracy} \;\approx\; h(X) + n .
$$

For the uniform number on $[0,1]$, $h(X) = 0$. For the one on $[0, \tfrac18]$, $h(X) = -3$. The accuracy term $n$ is the same for every distribution. The differential entropy is the part that depends on the distribution, and it measures **how spread out $X$ is**.

Differential entropy is similar to the entropy of a discrete variable in many ways, and most of this note consists of checking that familiar results still hold. But there are some important differences, and the concept needs care. It can be negative, and it changes when we change the units in which $X$ is measured. Mutual information built from it has neither problem. For continuous variables $I(X;Y)$ is still a true number of bits, which is why the theory of channel capacity carries over to channels with continuous noise.

This note follows Chapter 8 of Cover & Thomas, *Elements of Information Theory* (second edition), referred to below as "the book". It covers only the parts that Problem Set 5 and the practice Midterm 2 use: the definition and the closed forms, translation and scaling, mutual information for continuous variables, and the fact that the Gaussian has the largest entropy. It leaves out the AEP for continuous variables and the bound on estimation error (book Sections 8.2 and the end of 8.6). The Gaussian channel problems of Problem Set 5 are in the next note, [[gaussian-channel|the Gaussian channel]].

> [!tip] How to read this note
> Short calculations are shown in the text, because they are the quickest way to see where a formula comes from. Homework problems sit in the section they belong to, with the full statement in a box and the solution in a collapsed box below it. Try each problem before opening its solution.

> [!note] What we use from earlier notes
> Every term below is used later. Each has a one-line reminder here.
>
> - **Entropy** $H(X) = -\sum_x p(x)\log p(x)$: the average uncertainty of a discrete variable, in bits. See [[entropy-relative-entropy-mutual-information|entropy and mutual information]].
> - **Relative entropy** $D(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$: how different $p$ is from $q$. It is never negative, and is zero only when $p = q$.
> - **Mutual information** $I(X;Y) = H(X) - H(X|Y)$: the number of bits that one variable tells us about the other.
> - **Channel capacity** $C = \max_{p(x)} I(X;Y)$: the largest rate at which a channel can carry information reliably. See [[channel-capacity|channel capacity]].
> - **Mean and variance.** $\mu = E[X]$ and $\sigma^2 = E[(X-\mu)^2]$. The variance measures how far $X$ typically is from its mean. Its square root $\sigma$ is the **standard deviation**.
> - **Gaussian (normal) distribution** $\mathcal{N}(\mu, \sigma^2)$: the bell curve with density $\phi(x) = \frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$.
> - **Bits and nats.** $\log$ means base 2 and gives bits. $\ln$ is the natural logarithm and gives **nats**. One nat is $\log e \approx 1.44$ bits. Integrals are easier in nats, so some calculations use them.

---

## 1. Definitions

### 1.1 Densities and differential entropy

A continuous random variable $X$ is described by a **probability density function** $f(x)$. It satisfies $f(x) \ge 0$ and $\int f(x)\,dx = 1$, and the probability that $X$ lands in a small interval of width $\Delta$ around $x$ is about $f(x)\Delta$. A density is not a probability. It is a probability *per unit length*, and it can be larger than $1$. The set of $x$ where $f(x) > 0$, that is, the set of values $X$ can actually take, is called the **support** of $X$.

For a discrete variable, $H(X) = -\sum_x p(x)\log p(x)$. For a continuous variable we replace the probabilities by the density and the sum by an integral.

> **Definition.** The **differential entropy** of a continuous random variable $X$ with density $f(x)$ is
>
> $$
> \boxed{h(X) = -\int_S f(x)\log f(x)\,dx}
> $$
>
> where $S$ is the support of $X$.

Equivalently, $h(X) = E[-\log f(X)]$: the average of $-\log$ of the density at the point where $X$ lands. We write a small $h$ to keep it apart from the discrete entropy $H$. As in the discrete case, the value depends only on the density and not on what $X$ represents, so it is also written $h(f)$. (For some densities the integral does not exist. Every statement below assumes that it does.)

The formula looks the same as before, but one thing has changed. A probability $p(x)$ is at most $1$, so $-\log p(x) \ge 0$, and discrete entropy is never negative. A density $f(x)$ can exceed $1$, so $-\log f(x)$ can be negative, and so can $h(X)$. The first example shows this happening.

### 1.2 Uniform distribution

Let $X$ be uniform from $0$ to $a$, so its density is $\tfrac1a$ on that interval and $0$ elsewhere. Then

$$
h(X) = -\int_0^a \frac1a \log\frac1a\,dx = \log a .
$$

![Three uniform densities of width 2, 1 and one half, with differential entropies +1, 0 and -1 bits.](diffent-uniform-widths.svg)

For a uniform variable, the differential entropy is simply the logarithm of the width of the interval. Doubling the width adds one bit. A width of $1$ gives $h = 0$, and a width below $1$ gives a negative value.

A negative entropy looks alarming, but nothing is wrong. Turn the formula around: $2^{h(X)} = 2^{\log a} = a$ is the width of the support, which is always positive, as it should be. So think of $2^{h(X)}$ as the size of the region where $X$ lives. A negative $h$ only says that this region is smaller than one unit.

### 1.3 Normal distribution

Let $X$ be Gaussian with mean $0$ and variance $\sigma^2$, with density $\phi(x) = \frac{1}{\sqrt{2\pi\sigma^2}}e^{-x^2/2\sigma^2}$. The calculation is easiest in nats. Taking the logarithm of the density,

$$
-\ln\phi(x) = \frac{x^2}{2\sigma^2} + \tfrac12\ln(2\pi\sigma^2),
$$

and the differential entropy is the average of this over $X$:

$$
\begin{aligned}
h(\phi) &= E\bigl[-\ln\phi(X)\bigr] \\
&= \frac{E[X^2]}{2\sigma^2} + \tfrac12\ln(2\pi\sigma^2) \\
&= \tfrac12 + \tfrac12\ln(2\pi\sigma^2) \\
&= \tfrac12\ln e + \tfrac12\ln(2\pi\sigma^2) \\
&= \tfrac12\ln(2\pi e\sigma^2) \text{ nats}.
\end{aligned}
$$

The third line uses $E[X^2] = \sigma^2$. Changing the base of the logarithm gives the result in bits:

$$
\boxed{h(X) = \tfrac12 \log\bigl(2\pi e\,\sigma^2\bigr) \text{ bits}}
$$

The same formula holds for a Gaussian with any mean $\mu$, because shifting a density sideways does not change its entropy (Section 5.2).

**What it means.** The entropy depends on the variance and not on the mean: sliding the bell curve left or right does not change how uncertain we are. It grows with $\log\sigma$, so doubling the standard deviation adds one bit, exactly as doubling the width of a uniform did. And the effective width is

$$
2^{h(X)} = \sqrt{2\pi e}\,\sigma \approx 4.13\,\sigma .
$$

A Gaussian is as uncertain as a uniform variable spread over about four standard deviations.

![A Gaussian density with a uniform density of the same differential entropy drawn over it. The uniform has width 4.13 standard deviations.](diffent-effective-width.svg)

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
>
> $$
> h(X) = -\ln\lambda + \lambda E[X] = 1 - \ln\lambda = \ln\frac{e}{\lambda} \text{ nats}.
> $$
>
> **(b)** $-\ln f(x) = -\ln\frac{\lambda}{2} + \lambda|x|$. For the Laplace density, $|X|$ is exponential with rate $\lambda$, so $E|X| = \tfrac1\lambda$ and
>
> $$
> h(X) = \ln\frac{2}{\lambda} + 1 = \ln\frac{2e}{\lambda} \text{ nats}.
> $$
>
> This is $\ln 2$ nats (one bit) more than the exponential. The Laplace density is an exponential with a random sign attached, and the sign costs one extra bit.
>
> **(c)** The sum of independent Gaussians is Gaussian. Its mean is $\mu_1 + \mu_2$ and its variance is $\sigma_1^2 + \sigma_2^2$. The entropy of a Gaussian depends only on the variance, so
>
> $$
> h(X_1 + X_2) = \tfrac12\ln\bigl(2\pi e(\sigma_1^2 + \sigma_2^2)\bigr) \text{ nats}.
> $$

---

## 2. Relation of Differential Entropy to Discrete Entropy

The introduction claimed that $h(X) + n$ is the number of bits needed to describe $X$ to $n$-digit accuracy. This section shows where that comes from. It is the most direct answer to the question "what does differential entropy measure?"

To turn a continuous variable into a discrete one, divide the line into bins of width $\Delta$ and record only which bin $X$ falls into. This is called **quantization**. Call the result $X^\Delta$. It is an ordinary discrete random variable, so it has an ordinary entropy $H(X^\Delta)$.

![A bell-shaped density divided into bins of width delta. The probability of a bin is about the density times delta.](diffent-quantization.svg)

The probability of the $i$-th bin is the area under the density over that bin, which is the height of the density at some point $x_i$ of the bin times the width: $p_i = f(x_i)\,\Delta$. Put this into the entropy formula:

$$
\begin{aligned}
H(X^\Delta) &= -\sum_i f(x_i)\Delta\,\log\bigl(f(x_i)\Delta\bigr) \\
&= -\sum_i \Delta\, f(x_i)\log f(x_i) \;-\; \log\Delta .
\end{aligned}
$$

The second line splits the logarithm of the product and uses $\sum_i f(x_i)\Delta = \sum_i p_i = 1$. As the bins shrink, the remaining sum becomes the integral $-\int f(x)\log f(x)\,dx$, which is $h(X)$.

> **Theorem.** If the density of $X$ is well behaved (Riemann integrable), then
>
> $$
> \boxed{H(X^\Delta) + \log\Delta \;\to\; h(X) \quad\text{as } \Delta \to 0}
> $$

In other words, $H(X^\Delta) \approx h(X) + \log\frac1\Delta$ for small bins. Take bins of width $\Delta = 2^{-n}$, which means knowing $X$ to $n$ binary digits. Then $\log\frac1\Delta = n$, and the statement reads: **the entropy of an $n$-bit quantization of $X$ is approximately $h(X) + n$.**

**What it means.** The cost of describing a continuous variable splits into two parts.

- $\log\frac1\Delta$ is the price of the accuracy we ask for. Halving the bin width costs exactly one more bit. This part is the same for every distribution, and it grows without limit as $\Delta \to 0$. That is the "infinitely many digits" of the introduction.
- $h(X)$ is the part that belongs to the distribution. It is what remains when the accuracy term is subtracted.

So differential entropy is **not** the information content of $X$. That is infinite. It is a *relative* measure. It tells us how much more or less it costs to describe $X$ than to describe a uniform variable on an interval of width $1$, at any fixed accuracy.

---

## 3. Joint and Conditional Differential Entropy

### 3.1 Definitions

As in the discrete case, the definition extends from one variable to several, with integrals in place of sums.

> **Definition.** The **joint differential entropy** of $X_1, \ldots, X_n$ with joint density $f(x_1,\ldots,x_n)$ is
>
> $$
> h(X_1, \ldots, X_n) = -\int f(x^n)\log f(x^n)\,dx^n .
> $$
>
> If $X, Y$ have joint density $f(x,y)$, the **conditional differential entropy** is
>
> $$
> h(X|Y) = -\int f(x,y)\log f(x|y)\,dx\,dy ,
> $$
>
> where $f(x|y) = f(x,y)/f(y)$ is the density of $X$ once $Y = y$ is known.

Because $f(x|y) = f(x,y)/f(y)$, taking $-\log$ and averaging gives

$$
h(X|Y) = h(X,Y) - h(Y),
$$

exactly as for discrete variables: the uncertainty left in $X$ after learning $Y$ is the joint uncertainty minus the uncertainty of $Y$. (This needs care if any of the entropies is infinite.)

### 3.2 Entropy of a multivariate normal distribution

The next result is used again and again, here and in the next note.

Several Gaussian variables are described together by a **covariance matrix** $K$. Its entry $K_{ij} = E[(X_i-\mu_i)(X_j-\mu_j)]$ says how $X_i$ and $X_j$ vary together, and the diagonal entries $K_{ii}$ are the variances. The **determinant** $|K|$ is a single number computed from the matrix. Geometrically, $\sqrt{|K|}$ is proportional to the volume of the cloud of points that the variables form.

> **Theorem (entropy of a multivariate normal).** If $X_1, \ldots, X_n$ are jointly Gaussian with mean $\boldsymbol\mu$ and covariance matrix $K$, then
>
> $$
> \boxed{h(X_1, \ldots, X_n) = \tfrac12\log\bigl((2\pi e)^n\,|K|\bigr) \text{ bits}}
> $$

The proof is the one-dimensional calculation of Section 1.3 with matrices: the average of the quadratic form in the exponent is $n$, where before the average of $x^2/\sigma^2$ was $1$.

**What it means.** This is the one-dimensional formula $\tfrac12\log(2\pi e\sigma^2)$ with the variance replaced by the determinant. For $n = 1$ the matrix $K$ is just the number $\sigma^2$ and the two formulas agree. The entropy is again the logarithm of a volume: the volume of the ellipsoid in which the Gaussian vector lives.

Correlation shrinks that volume. For two variables with variance $\sigma^2$ each and correlation $\rho$,

$$
K = \begin{pmatrix} \sigma^2 & \rho\sigma^2 \\ \rho\sigma^2 & \sigma^2 \end{pmatrix}, \qquad |K| = \sigma^4(1 - \rho^2).
$$

When $\rho = 0$ the cloud is a round disc and $|K| = \sigma^4$. As $\rho \to \pm 1$ the cloud flattens onto a line, $|K| \to 0$, and the joint entropy goes to $-\infty$. Two variables that move together are, jointly, much less uncertain than two independent ones.

![Three clouds of points for correlation 0, 0.6 and 0.95. The cloud flattens toward a line and the joint entropy drops from 4.09 to 3.77 to 2.42 bits.](diffent-correlation-ellipses.svg)

---

## 4. Relative Entropy and Mutual Information

### 4.1 Definitions

Two more familiar quantities extend to densities in the same way.

> **Definition.** The **relative entropy** (Kullback-Leibler distance) between two densities $f$ and $g$ is
>
> $$
> D(f\|g) = \int f(x)\log\frac{f(x)}{g(x)}\,dx .
> $$
>
> The **mutual information** between $X$ and $Y$ with joint density $f(x,y)$ is
>
> $$
> I(X;Y) = \int f(x,y)\log\frac{f(x,y)}{f(x)f(y)}\,dx\,dy .
> $$

$D(f\|g)$ is finite only if $g$ is positive wherever $f$ is, that is, if the support of $f$ is contained in the support of $g$.

From the definitions, the usual identities hold:

$$
I(X;Y) = h(X) - h(X|Y) = h(Y) - h(Y|X) = h(X) + h(Y) - h(X,Y),
$$

and mutual information is a relative entropy, $I(X;Y) = D\bigl(f(x,y)\,\|\,f(x)f(y)\bigr)$: it measures how far the joint density is from what it would be if $X$ and $Y$ were independent.

### 4.2 Why these two are better behaved than $h$

Section 2 showed that $h(X)$ is an entropy with an accuracy term $\log\frac1\Delta$ taken out. Mutual information is a **difference** of two entropies. When we quantize, the accuracy term appears in both and cancels:

$$
\begin{aligned}
I(X^\Delta; Y^\Delta) &= H(X^\Delta) - H(X^\Delta|Y^\Delta) \\
&\approx \bigl[h(X) - \log\Delta\bigr] - \bigl[h(X|Y) - \log\Delta\bigr] \\
&= I(X;Y).
\end{aligned}
$$

**What it means.** The mutual information between two continuous variables is the limit of the mutual information between their quantized versions. It is a true number of bits, with no hidden offset. The properties of $D(f\|g)$ and $I(X;Y)$ are therefore the same as in the discrete case, and all the oddities of $h$ disappear:

| | Differential entropy $h(X)$ | Relative entropy and mutual information |
|---|---|---|
| Sign | can be negative | never negative |
| Change of units (meters to centimeters) | changes | unchanged |
| Meaning | relative: bits compared with a unit-width uniform | absolute: actual bits |

This is the reason the continuous theory works at all. Channel capacity is a mutual information, so it keeps its meaning for channels with continuous inputs, outputs and noise.

The same argument covers a pair in which one variable is discrete and the other continuous, such as a channel with a discrete input and a continuous output (Problem 3 in Section 6). There $I(X;Y) = h(Y) - h(Y|X)$, where $h(Y|X)$ is the average over the input values $x$ of the differential entropy of $Y$ given $X = x$.

### 4.3 Example: correlated Gaussians

Let $X$ and $Y$ be jointly Gaussian with mean $0$, variance $\sigma^2$ each, and **correlation coefficient** $\rho$. The correlation coefficient $\rho = \frac{E[(X-\mu_X)(Y-\mu_Y)]}{\sigma_X\sigma_Y}$ is a number between $-1$ and $1$ that measures how closely the two variables follow a straight-line relationship. The covariance matrix is the one from Section 3.2, with $|K| = \sigma^4(1-\rho^2)$.

All three entropies are known:

$$
h(X) = h(Y) = \tfrac12\log(2\pi e\sigma^2), \qquad h(X,Y) = \tfrac12\log\bigl((2\pi e)^2\sigma^4(1-\rho^2)\bigr).
$$

Therefore

$$
I(X;Y) = h(X) + h(Y) - h(X,Y) = \tfrac12\log\frac{(2\pi e\sigma^2)^2}{(2\pi e)^2\sigma^4(1-\rho^2)} ,
$$

and everything cancels except the factor $1 - \rho^2$:

$$
\boxed{I(X;Y) = -\tfrac12\log\bigl(1 - \rho^2\bigr)}
$$

![The curve I = -1/2 log(1 - rho squared) against the correlation rho. It is 0 at rho = 0 and goes to infinity as rho approaches 1.](diffent-gaussian-mi.svg)

**What it means.** The answer depends only on $\rho$. The variance has dropped out, as it should: rescaling $X$ or $Y$ is a change of units, and mutual information does not depend on units. If $\rho = 0$, the variables are independent and the mutual information is $0$. If $\rho = \pm1$, they are perfectly correlated and the mutual information is infinite. That is not a mistake. If $Y$ determines $X$ exactly, then knowing $Y$ reveals all the infinitely many digits of $X$. This cannot happen for discrete variables, where $I(X;Y) \le H(X)$ is finite.

> [!exercise] HW5 Problem 4: Gaussian mutual information (book Problem 8.9)
> Suppose that $(X, Y, Z)$ are jointly Gaussian and that $X \to Y \to Z$ forms a Markov chain. Let $X$ and $Y$ have correlation coefficient $\rho_1$ and let $Y$ and $Z$ have correlation coefficient $\rho_2$. Find $I(X;Z)$.

> [!note]- Solution to Problem 4
> $X$ and $Z$ are jointly Gaussian, so by the result above $I(X;Z) = -\tfrac12\log(1 - \rho_{XZ}^2)$. We only need the correlation $\rho_{XZ}$ between $X$ and $Z$.
>
> Shifting and rescaling do not change correlations or mutual information, so assume all three variables have mean $0$ and variance $1$. Then $\rho_{XZ} = E[XZ]$.
>
> For jointly Gaussian variables, the best guess of $X$ given $Y$ is $E[X|Y] = \rho_1 Y$, and similarly $E[Z|Y] = \rho_2 Y$. The Markov chain $X \to Y \to Z$ means that $X$ and $Z$ are independent once $Y$ is known, so $E[XZ\mid Y] = E[X|Y]\,E[Z|Y]$. Therefore
>
> $$
> \rho_{XZ} = E[XZ] = E\bigl[E[X|Y]\,E[Z|Y]\bigr] = \rho_1\rho_2\,E[Y^2] = \rho_1\rho_2 .
> $$
>
> Hence
>
> $$
> I(X;Z) = -\tfrac12\log\bigl(1 - \rho_1^2\rho_2^2\bigr).
> $$
>
> *Check.* Since $\rho_2^2 \le 1$, this is at most $-\tfrac12\log(1-\rho_1^2) = I(X;Y)$, as the data processing inequality requires. Correlations multiply along a Markov chain, so each extra step can only weaken the link.

---

## 5. Properties

Most properties of discrete entropy survive the move to continuous variables. A few do not. This section sorts them. Section 6 then gives the most important consequence.

### 5.1 What stays the same

Everything here rests on one fact: relative entropy between densities is never negative.

> **Theorem.** $D(f\|g) \ge 0$, with equality only when $f = g$ (almost everywhere).

The proof is the same as for discrete distributions. Let $S$ be the support of $f$. Then

$$
\begin{aligned}
-D(f\|g) &= \int_S f\log\frac{g}{f} \\
&\le \log\int_S f\,\frac{g}{f} \\
&= \log\int_S g \\
&\le \log 1 = 0 .
\end{aligned}
$$

The second line is Jensen's inequality for the concave function $\log$: the average of a logarithm is at most the logarithm of the average. The last line holds because a density integrates to at most $1$ over any set. Equality in Jensen's inequality requires $g/f$ to be constant, which forces $f = g$.

The other familiar properties follow in one step each.

> **Corollaries.**
>
> 1. $I(X;Y) \ge 0$, with equality only when $X$ and $Y$ are independent.
> 2. $h(X|Y) \le h(X)$, with equality only when $X$ and $Y$ are independent.
> 3. **Chain rule:** $h(X_1, \ldots, X_n) = \sum_{i=1}^n h(X_i \mid X_1, \ldots, X_{i-1})$.
> 4. **Independence bound:** $h(X_1, \ldots, X_n) \le \sum_{i=1}^n h(X_i)$, with equality only when the $X_i$ are independent.

Corollary 1 holds because $I(X;Y)$ is the relative entropy $D\bigl(f(x,y)\,\|\,f(x)f(y)\bigr)$. Corollary 2 holds because $h(X) - h(X|Y) = I(X;Y) \ge 0$. The chain rule follows from the definitions, by writing $f(x_1,\ldots,x_n) = \prod_i f(x_i|x_1,\ldots,x_{i-1})$, taking $-\log$ and averaging. The independence bound follows by applying corollary 2 to each term of the chain rule.

**What it means.** These are the same statements as for discrete variables, and they mean the same things. Knowing $Y$ can never make us more uncertain about $X$ on average: **conditioning reduces entropy**. The uncertainty of a group of variables can be added up one variable at a time, each given the ones before it. And dependence between variables can only reduce their joint uncertainty. Note that these are statements about *differences* and comparisons of entropies. The values themselves may still be negative.

### 5.2 What is different: translation and scaling

> **Theorem.**
>
> - **Translation:** $h(X + c) = h(X)$ for any constant $c$.
> - **Scaling:** $h(aX) = h(X) + \log|a|$ for any constant $a \ne 0$.
> - **Vectors:** $h(A\mathbf{X}) = h(\mathbf{X}) + \log|\det A|$ for any invertible matrix $A$.

Translation follows directly from the definition. The density of $X + c$ is the same curve moved sideways, $f(x-c)$, and moving a curve sideways does not change the integral $-\int f\log f$.

For scaling, let $Y = aX$. Stretching the variable by $|a|$ stretches the density curve horizontally by $|a|$ and lowers it by the same factor, so that the area stays $1$: $f_Y(y) = \frac{1}{|a|}f_X\bigl(\frac{y}{a}\bigr)$. Then

$$
\begin{aligned}
h(aX) &= -\int f_Y(y)\log f_Y(y)\,dy \\
&= -\int \frac{1}{|a|}f_X\Bigl(\frac{y}{a}\Bigr)\log\Bigl[\frac{1}{|a|}f_X\Bigl(\frac{y}{a}\Bigr)\Bigr]dy \\
&= -\int f_X(x)\log f_X(x)\,dx + \log|a| \\
&= h(X) + \log|a| ,
\end{aligned}
$$

where the third line is the change of variables $x = y/a$. The lowering of the curve by $\frac{1}{|a|}$ is what produces the extra $\log|a|$. The vector case is the same calculation with $f_Y(\mathbf{y}) = \frac{1}{|\det A|}f_X(A^{-1}\mathbf{y})$.

![Left: a bell curve moved sideways has the same entropy. Right: a bell curve stretched to twice the width has one more bit of entropy.](diffent-shift-scale.svg)

**What it means.** Moving a distribution along the line does not change its spread, so the entropy is unchanged. This is why the entropy of a Gaussian does not depend on its mean. Stretching a distribution by a factor $a$ makes it $|a|$ times wider, which adds $\log|a|$ bits. The uniform examples of Section 1.2 showed exactly this: twice the width, one more bit.

The scaling rule is the main trap of the chapter. Discrete entropy does not change when we relabel the values: $H(2X) = H(X)$. Differential entropy does change: $h(2X) = h(X) + 1$. It follows that $h$ depends on the **units** of measurement. A length measured in centimeters has $\log 100 \approx 6.64$ bits more differential entropy than the same length measured in meters. No information was gained by switching units. The number changed because $h$ is measured relative to "one unit of width", and the unit changed.

Mutual information is safe: $I(aX; Y) = I(X;Y)$, because the $\log|a|$ appears in both $h(aX)$ and $h(aX|Y)$ and cancels.

---

## 6. The Gaussian Has the Largest Entropy

This is the most used result of the chapter. Among all distributions with the same variance, the Gaussian has the largest differential entropy.

> **Theorem (maximum entropy).** Let $X$ be any random variable with variance $\sigma^2$. Then
>
> $$
> \boxed{h(X) \le \tfrac12\log\bigl(2\pi e\,\sigma^2\bigr)}
> $$
>
> with equality only when $X$ is Gaussian. More generally, if a random vector $\mathbf{X}$ has mean zero and covariance matrix $K$, then $h(\mathbf{X}) \le \tfrac12\log\bigl((2\pi e)^n|K|\bigr)$, with equality only when $\mathbf{X} \sim \mathcal{N}(0, K)$.

![A uniform, a Laplace and a Gaussian density with the same variance. Their differential entropies are 1.79, 1.94 and 2.05 bits.](diffent-max-entropy.svg)

The proof is short and uses only $D \ge 0$. Let $g$ be any density with mean $0$ and variance $\sigma^2$, and let $\phi$ be the Gaussian density with the same variance. (The mean can be taken to be $0$ because translation does not change entropy.) Then

$$
\begin{aligned}
0 &\le D(g\|\phi) \\
&= \int g\log\frac{g}{\phi} \\
&= -h(g) - \int g\log\phi \\
&= -h(g) - \int \phi\log\phi \\
&= -h(g) + h(\phi) .
\end{aligned}
$$

So $h(g) \le h(\phi) = \tfrac12\log(2\pi e\sigma^2)$.

The only step that needs explaining is the fourth line, where $g$ was replaced by $\phi$ inside the integral. Look at what is being averaged:

$$
\log\phi(x) = -\tfrac12\log(2\pi\sigma^2) - \frac{x^2}{2\sigma^2}\log e .
$$

This is a constant plus a multiple of $x^2$. Its average under any density depends on that density only through the average of $x^2$, which is the variance. Since $g$ and $\phi$ have the same variance, they give the same average. That is the whole trick, and it is why the Gaussian is the answer: it is the density whose logarithm is quadratic, and variance is the average of a quadratic.

Equality requires $D(g\|\phi) = 0$, that is, $g = \phi$. The vector case is identical: $\log\phi_K$ is a quadratic form, and its average depends only on the covariance matrix.

**What it means.** Fix the variance, which fixes the average "power" or spread of a variable. Among all the densities with that variance, the bell curve is the most random one. Any other shape with the same variance, whether flat-topped, peaked or lopsided, has more structure and is cheaper to describe.

Two consequences explain why Gaussians are everywhere in communication theory.

- **Gaussian noise is the worst noise.** For a given noise power, Gaussian noise has the most entropy, so it destroys the most information. A system designed for Gaussian noise is designed for the worst case.
- **Gaussian signals carry the most.** For a given signal power, a Gaussian output has the largest entropy. This is why the best input to a channel with Gaussian noise is itself Gaussian. The capacity formula $\tfrac12\log(1 + P/N)$ of the [[gaussian-channel|Gaussian channel]] comes straight from this theorem.

What is being maximized depends on the constraint. With a different constraint, a different distribution wins, and the same proof works. For example, if $g$ lives on an interval of width $a$ and $u = \tfrac1a$ is the uniform density there, then $0 \le D(g\|u) = -h(g) + \log a$, so $h(g) \le \log a$.

| Constraint | Maximum-entropy distribution | Its entropy |
|---|---|---|
| Fixed variance $\sigma^2$ | Gaussian | $\tfrac12\log(2\pi e\sigma^2)$ |
| Values confined to an interval of width $a$ | Uniform | $\log a$ |

> [!exercise] HW5 Problem 2: Concavity of determinants (book Problem 8.2)
> Let $K_1$ and $K_2$ be two symmetric nonnegative definite $n \times n$ matrices. Prove the following result:
>
> $$
> |\lambda K_1 + \bar\lambda K_2| \ge |K_1|^{\lambda}\,|K_2|^{\bar\lambda}, \qquad\text{for } 0 \le \lambda \le 1,\ \bar\lambda = 1 - \lambda,
> $$
>
> where $|K|$ denotes the determinant of $K$.
>
> *Hint:* Let $\mathbf{Z} = \mathbf{X}_\theta$, where $\mathbf{X}_1 \sim \mathcal{N}(0, K_1)$, $\mathbf{X}_2 \sim \mathcal{N}(0, K_2)$ and $\theta$ = Bernoulli($\lambda$). Then use $h(\mathbf{Z} \mid \theta) \le h(\mathbf{Z})$.

> [!note]- Solution to Problem 2
> If $|K_1| = 0$ or $|K_2| = 0$ the right side is $0$ and there is nothing to prove, because the determinant of a nonnegative definite matrix is never negative. So assume both are positive.
>
> **Set-up.** Flip a coin $\theta$ that picks index $1$ with probability $\lambda$ and index $2$ with probability $\bar\lambda$, independently of $\mathbf{X}_1$ and $\mathbf{X}_2$. Let $\mathbf{Z} = \mathbf{X}_\theta$: a random vector that is drawn from $\mathcal{N}(0,K_1)$ or from $\mathcal{N}(0,K_2)$ depending on the coin. $\mathbf{Z}$ is a *mixture* of two Gaussians. It is generally not Gaussian.
>
> **Left side: $h(\mathbf{Z}|\theta)$.** Once the coin is known, $\mathbf{Z}$ is Gaussian, so by Section 3.2
>
> $$
> h(\mathbf{Z}|\theta) = \lambda\cdot\tfrac12\log\bigl((2\pi e)^n|K_1|\bigr) + \bar\lambda\cdot\tfrac12\log\bigl((2\pi e)^n|K_2|\bigr) = \tfrac12\log\bigl((2\pi e)^n\,|K_1|^\lambda|K_2|^{\bar\lambda}\bigr).
> $$
>
> **Right side: $h(\mathbf{Z})$.** $\mathbf{Z}$ has mean $0$ and covariance
>
> $$
> E[\mathbf{Z}\mathbf{Z}^T] = \lambda K_1 + \bar\lambda K_2 .
> $$
>
> By the maximum entropy theorem, any vector with this covariance has entropy at most that of the Gaussian:
>
> $$
> h(\mathbf{Z}) \le \tfrac12\log\bigl((2\pi e)^n\,|\lambda K_1 + \bar\lambda K_2|\bigr).
> $$
>
> **Combine.** Conditioning reduces entropy, $h(\mathbf{Z}|\theta) \le h(\mathbf{Z})$, so
>
> $$
> \tfrac12\log\bigl((2\pi e)^n\,|K_1|^\lambda|K_2|^{\bar\lambda}\bigr) \le \tfrac12\log\bigl((2\pi e)^n\,|\lambda K_1 + \bar\lambda K_2|\bigr).
> $$
>
> Cancelling the common terms gives $|K_1|^\lambda|K_2|^{\bar\lambda} \le |\lambda K_1 + \bar\lambda K_2|$.
>
> *What it says.* Taking logarithms, $\log|\lambda K_1 + \bar\lambda K_2| \ge \lambda\log|K_1| + \bar\lambda\log|K_2|$: the function $\log|K|$ is concave. A purely algebraic fact about matrices has been proved using two ideas about uncertainty: knowing the coin cannot hurt, and Gaussians are the most uncertain.

> [!exercise] HW5 Problem 3: Channel with uniformly distributed noise (book Problem 8.8)
> Consider an additive channel whose input alphabet is $\mathcal{X} = \{0, \pm1, \pm2\}$, and whose output is $Y = X + Z$, where $Z$ is uniformly distributed over the interval $[-1, 1]$. Thus the input of the channel is a discrete random variable, while the output is continuous. Calculate the capacity $C = \max_{p(x)} I(X;Y)$ of this channel.

> [!note]- Solution to Problem 3
> Use the same recipe as in the [[channel-capacity|channel capacity]] note: $I(X;Y) = h(Y) - h(Y|X)$. Find the noise term, then make the output entropy as large as possible.
>
> **Noise.** Given $X = x$, the output is $x + Z$, a shifted copy of the noise. Translation does not change entropy, so
>
> $$
> h(Y|X) = h(Z) = \log 2 = 1 \text{ bit},
> $$
>
> because $Z$ is uniform on an interval of width $2$. This does not depend on $p(x)$.
>
> **Output.** $Y$ always lies in $[-3, 3]$, an interval of width $6$. By the maximum entropy table above, $h(Y) \le \log 6$, with equality only if $Y$ is uniform on $[-3,3]$.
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
>
> $$
> C = \log 6 - \log 2 = \log 3 \approx 1.58 \text{ bits},
> $$
>
> achieved by using only the inputs $-2$, $0$, $2$, each with probability $\tfrac13$.

![Inputs -2, 0 and 2 produce outputs in the intervals -3 to -1, -1 to 1 and 1 to 3, which do not overlap. Inputs -1 and 1 are not used.](diffent-uniform-noise-channel.svg)

The answer to Problem 3 has the same explanation as the noisy typewriter in the channel capacity note. Each input is smeared over an interval of width $2$. Inputs that are $2$ apart produce outputs that never overlap, so the receiver can always tell them apart. Three such inputs fit, which gives $\log 3$ bits with no errors at all. The inputs $\pm1$ would overlap with their neighbours, and the best strategy is to leave them unused.

---

## Summary

| Concept | Statement |
|---------|-------------|
| Differential entropy | $h(X) = -\int f\log f$. Measures spread: $2^{h(X)}$ is the effective width. |
| Uniform, width $a$ | $h = \log a$. Negative when $a < 1$. |
| Gaussian, variance $\sigma^2$ | $h = \tfrac12\log(2\pi e\sigma^2)$ |
| Exponential and Laplace, rate $\lambda$ | $h = \log\frac{e}{\lambda}$ and $h = \log\frac{2e}{\lambda}$ |
| Multivariate Gaussian | $h = \tfrac12\log\bigl((2\pi e)^n\lvert K\rvert\bigr)$ |
| Quantization | $H(X^\Delta) \approx h(X) + \log\frac1\Delta$: accuracy cost plus $h(X)$ |
| Mutual information | $I(X;Y) = h(X) - h(X \mid Y) \ge 0$. A true number of bits, unaffected by units. |
| Correlated Gaussians | $I(X;Y) = -\tfrac12\log(1-\rho^2)$. Along a Gaussian Markov chain the correlations multiply. |
| Same as discrete | $D \ge 0$, conditioning reduces entropy, chain rule, independence bound |
| Translation and scaling | $h(X + c) = h(X)$ and $h(aX) = h(X) + \log\lvert a\rvert$ |
| Maximum entropy | For fixed variance, the Gaussian has the largest $h$. On a fixed interval, the uniform does. |

The main ideas in one paragraph: a continuous variable needs infinitely many bits to describe exactly, so we separate the cost of accuracy from the cost of the distribution. The second part is the differential entropy, the logarithm of the effective width. It can be negative and it depends on units, so it is not an amount of information by itself. Differences of differential entropies are well behaved: mutual information is a true number of bits. For a fixed variance the Gaussian is the most spread out distribution, which is why it is both the hardest noise to fight and the best signal to send.

The recipe that the problems use, here and in the next note: write $I(X;Y) = h(Y) - h(Y|X)$, note that $h(Y|X)$ is the entropy of the noise, and bound $h(Y)$ by the largest entropy that the constraint allows.
