---
title: 8. Rate Distortion Theory
description: Lossy compression. How many bits per symbol are needed to describe a source when some error is allowed? The rate distortion function, the two-step method for calculating it, what happens at zero distortion and at large distortion, the Gaussian source, the converse, and sending a source over a noisy channel.
date: 2026-11-28
lastmod: 2026-11-30
draft: false
tags:
  - information-theory
  - compression
  - rate-distortion
  - notes
---

A fair coin is flipped a million times and you have to store the result. Compression cannot help. The entropy of a fair coin is $1$ bit per flip, so a million bits is the least that will do.

Now change the rules a little. You are allowed to get some of the flips wrong. **If 11% of the stored flips may be wrong, how many bits do you need?**

The answer is half a million: half a bit per flip. Tolerating one error in nine cuts the storage in half. And if half of the flips may be wrong, you need no bits at all, because you can simply guess.

![The curve R = 1 - H(D) for fair coin flips. It falls from 1 bit at no errors, through half a bit at 11% errors, to 0 bits at 50% errors. Points above the curve are possible, points below are impossible. A purple dot above the curve marks the majority-of-three code: one third of a bit per flip with 25% of the flips wrong.](rd-tradeoff.svg)

This curve is what the note is about. The number of bits per symbol is called the **rate** $R$. The amount of error we tolerate is called the **distortion** $D$. The **rate distortion function** $R(D)$ is the smallest rate that keeps the distortion at or below $D$. Every point above the curve can be reached by some code. No code can reach a point below it.

The main result is a formula for the curve:

$$
R(D) = \min I(X;\hat{X}),
$$

where $X$ is one source symbol and $\hat{X}$ is the symbol the decoder puts in its place. Section 1 explains what is being minimized. Sections 2 to 4 calculate the minimum for the sources that appear in the problems.

This note follows Chapter 10 of Cover & Thomas, *Elements of Information Theory* (second edition), referred to below as "the book". It covers only the parts that Problem Set 6 and the practice Midterm 2 use: calculating $R(D)$ for a given source and distortion measure, the two ends of the curve, the Gaussian source, the converse, and sending a source over a noisy channel. It leaves out strongly typical sequences, the general equations for the minimizing distribution, and the Blahut–Arimoto algorithm (book Sections 10.6 to 10.8). The proof that the curve can be reached is given only as an idea.

> [!tip] How to read this note
> Every section starts from an example with numbers and then states the general rule. Short calculations are shown in the text, because the same few steps solve every problem here. The two longer proofs, in Section 5, are in collapsed boxes. Homework and exam problems sit in the section they belong to, with the full statement in a box and the solution in a collapsed box below it. Try each problem before opening its solution.

> [!note] What we use from earlier notes
> Every term below is used later. Each has a one-line reminder here.
>
> - **Entropy** $H(X)$ and **conditional entropy** $H(X|Y)$: the uncertainty in $X$, and what is left of it once $Y$ is known. Conditioning never increases entropy: $H(X|Y) \le H(X)$. A variable with $k$ possible values has entropy at most $\log k$. See [[entropy-relative-entropy-mutual-information|entropy and mutual information]].
> - **Binary entropy** $H(p) = -p\log p - (1-p)\log(1-p)$: the entropy of a coin with bias $p$. It increases from $0$ at $p = 0$ to $1$ bit at $p = \tfrac12$. The problem sheets write this function as $h(p)$. This note writes $H(p)$ and keeps the small $h$ for differential entropy.
> - **Mutual information** $I(X;\hat{X}) = H(X) - H(X|\hat{X})$: the number of bits that $\hat{X}$ tells us about $X$.
> - **Data-processing inequality.** If $X \to Y \to Z$ is a Markov chain, then $I(X;Z) \le I(X;Y)$. Processing cannot create information. See [[information-inequalities-data-processing-fano#3-the-data-processing-inequality|data processing]].
> - **Fano's inequality.** If $X$ takes $m$ values and $P_e = \Pr(\hat{X} \ne X)$, then $H(X|\hat{X}) \le H(P_e) + P_e\log(m-1)$. See [[information-inequalities-data-processing-fano#5-fanos-inequality|Fano's inequality]].
> - **Convex function and Jensen's inequality.** A function is convex if its graph lies below its chords. For a convex $f$, the average of $f$ is at least $f$ of the average. See [[information-inequalities-data-processing-fano#1-jensens-inequality-and-its-consequences|Jensen's inequality]].
> - **Channel capacity** $C = \max_{p(x)} I(X;Y)$: the largest rate at which a channel can carry bits reliably. See [[channel-capacity|channel capacity]].
> - **Differential entropy** $h(X)$: entropy for a continuous variable. Among all variables with $E[X^2] \le \sigma^2$, the Gaussian has the largest: $h(X) \le \tfrac12\log(2\pi e\sigma^2)$. See [[differential-entropy|differential entropy]].

---

## 1. The Problem

### 1.1 A small lossy code

Here is the smallest code that shows every part of the problem. Take the fair coin flips three at a time, and store each group of three in **one bit**: the majority.

| Source flips | Stored bit | Decoder outputs | Flips wrong |
|---|---|---|---|
| 000 | 0 | 000 | 0 of 3 |
| 001, 010, 100 | 0 | 000 | 1 of 3 |
| 011, 101, 110 | 1 | 111 | 1 of 3 |
| 111 | 1 | 111 | 0 of 3 |

Three flips cost one bit, so the rate is $R = \tfrac13$ bit per flip. The eight groups are equally likely. Six of them come back with one flip in three wrong and two come back exact, so the average fraction of wrong flips is

$$
D = \frac68\cdot\frac13 = \frac14 .
$$

This code is the purple dot in the figure above, at $(D, R) = (0.25, 0.33)$. It is above the curve, so it is possible, but it is not the best. At a rate of $\tfrac13$ the curve allows $D \approx 0.17$. Closing the gap takes codes that work on many more than three flips at a time.

The parts of this code have names, and every code in this note has the same parts.

- The list of sequences that the decoder can output, here $\{000, 111\}$, is the **codebook**. Its members are **codewords**.
- The **encoder** looks at the source sequence, finds the closest codeword, and sends its position in the list. That position is the **index**.
- The **decoder** outputs the codeword with that index. This output is the **reconstruction**.

### 1.2 Encoder and decoder in general

A source produces symbols $X_1, X_2, \ldots, X_n$, independent and all with the same distribution $p(x)$. We write the whole sequence as $X^n$.

A code of rate $R$ has a codebook of $2^{nR}$ codewords, each $n$ symbols long. The index is then a number between $1$ and $2^{nR}$. Writing it down takes $nR$ bits, which is $R$ bits per source symbol. The reconstruction is written $\hat{X}^n$. In the small code, $n = 3$ and $2^{nR} = 2$.

![A source sequence enters the encoder, which sends an index of nR bits. The decoder looks the index up in its codebook and outputs the reconstruction.](rd-encoder-decoder.svg)

To say which codeword is "closest", we need a way to measure how far a reconstruction is from the source.

### 1.3 Distortion

A **distortion measure** is a function $d(x, \hat{x}) \ge 0$. It is the cost of representing the source symbol $x$ by the reconstruction symbol $\hat{x}$. Two measures are used far more than any other.

- **Hamming distortion**: $d(x,\hat{x}) = 0$ if $\hat{x} = x$ and $1$ otherwise. The average distortion is then the probability of error, $\Pr(\hat{X} \ne X)$. This is what "fraction of flips wrong" measured in the small code.
- **Squared-error distortion**: $d(x,\hat{x}) = (x - \hat{x})^2$, for real-valued sources.

For finite alphabets the measure is often given as a matrix, with one row for each $x$ and one column for each $\hat{x}$. Hamming distortion for a coin is

$$
d(x,\hat{x}) = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix} .
$$

The distortion between two sequences is the average over their symbols,

$$
d(x^n, \hat{x}^n) = \frac1n\sum_{i=1}^n d(x_i, \hat{x}_i),
$$

and the **distortion of a code** is the expected value $E\,d(X^n, \hat{X}^n)$ when the source sequence is random. For the small code it is $\tfrac14$.

### 1.4 The rate distortion function

A pair $(R, D)$ is **achievable** if there are codes with rate $R$, for longer and longer blocks, whose distortion is at most $D$ in the limit.

> **Definition.** The **rate distortion function** $R(D)$ is the smallest rate $R$ such that $(R, D)$ is achievable.

This definition is about codes. It says what $R(D)$ *means*, but it gives no way to compute it, since we cannot search over all codes of all lengths.

### 1.5 The rate distortion theorem

> **Theorem (rate distortion theorem).** For an i.i.d. source $X \sim p(x)$ and a bounded distortion measure $d(x,\hat{x})$,
>
> $$
> \boxed{R(D) = \min_{p(\hat{x}|x)\,:\; E\,d(X,\hat{X}) \,\le\, D} I(X;\hat{X})}
> $$
>
> The minimum is over all conditional distributions $p(\hat{x}|x)$ for which the pair $(X, \hat{X})$, with joint distribution $p(x)\,p(\hat{x}|x)$, has expected distortion at most $D$.

**What $p(\hat{x}|x)$ is.** It is a table with one row for each source symbol. Row $x$ says: of all the source symbols equal to $x$, what fraction is reconstructed as each $\hat{x}$? Every code has such a table. In the majority code a flip comes back wrong one time in four, whatever its value, so the table is

$$
p(\hat{x}|x) = \begin{pmatrix} \tfrac34 & \tfrac14 \\ \tfrac14 & \tfrac34 \end{pmatrix}
\qquad
\begin{aligned} &\text{row 1: the flip was } 0 \\ &\text{row 2: the flip was } 1 \end{aligned}
$$

Two numbers can be read off a table, once the source distribution $p(x)$ is known:

- its **distortion** $E\,d(X,\hat{X})$, here $\tfrac14$,
- its **mutual information** $I(X;\hat{X})$, here $H(\hat{X}) - H(\hat{X}|X) = 1 - H(\tfrac14) \approx 0.19$ bits.

**What it means.** The mutual information of a table is its price in bits per symbol. No code can have a rate below the mutual information of its own table (Section 5 proves this), and good codes on long blocks have a rate barely above it. The majority code pays $0.33$ bits for a table that is worth $0.19$. That waste is the cost of working on three flips at a time.

So the search for the best code turns into a search for the cheapest table: among all tables with distortion at most $D$, find the one with the smallest mutual information. That smallest value is $R(D)$. The right-hand side of the theorem contains no codes and no block length. It is a calculation about a single source symbol $X$ and a single reconstruction symbol $\hat{X}$.

It also makes sense that less mutual information means fewer bits. A table is a noisy way of copying $X$. The more noise, the less $\hat{X}$ says about $X$, and the less there is to store. The distortion limit is what stops us from adding too much noise.

**Reading the formula once.** Take the fair coin and $D = 0.11$. One allowed table is "copy the flip, but get it wrong with probability $0.11$". Its distortion is $0.11$, and its mutual information is

$$
I(X;\hat{X}) = H(\hat{X}) - H(\hat{X}|X) = 1 - H(0.11) = 0.5 \text{ bits}.
$$

A minimum cannot be larger than the value at one particular table, so $R(0.11) \le 0.5$. To show that it *equals* $0.5$ we still have to show that no other table with at most 11% errors is cheaper. That is the work of Section 2.

The parallel with channel capacity is close.

| | Channel capacity | Rate distortion |
|---|---|---|
| What is given | the channel $p(y \mid x)$ | the source $p(x)$ and the measure $d$ |
| What we choose | the input distribution $p(x)$ | the table $p(\hat{x} \mid x)$ |
| What we compute | $\max I(X;Y)$ | $\min I(X;\hat{X})$ |
| What it is | the most bits a channel can carry | the fewest bits a source needs |

**Why it is believable.** Count, for fair coin flips. There are $2^n$ source sequences of length $n$, all equally likely, and each one needs a codeword that differs from it in at most $nD$ places. One codeword can serve only the sequences that are that close to it, and there are about $2^{nH(D)}$ of those. So the codebook needs at least

$$
\frac{2^n}{2^{nH(D)}} = 2^{n(1 - H(D))}
$$

codewords, which is a rate of $1 - H(D)$. The surprising half of the theorem is that about this many are also enough. When $n$ is large, a codebook of that size filled at random leaves almost no source sequence without a codeword nearby. The proof uses [[channel-capacity#7-jointly-typical-sequences|jointly typical sequences]] and is not given here. The other half, that no code does better than the formula, is proved in Section 5.

---

## 2. Calculating $R(D)$: the Two-Step Method

### 2.1 The method

We cannot try every table. Almost every problem is solved by two steps that avoid the search.

> [!tip] The two-step method
> **Step 1: a floor.** Show that *every* allowed table has $I(X;\hat{X})$ at least some number. Start from $I(X;\hat{X}) = H(X) - H(X|\hat{X})$. The first term is fixed by the source, so the work is to show that $H(X|\hat{X})$ cannot be large when the distortion is small.
>
> **Step 2: one table that reaches the floor.** Write down one allowed pair $(X, \hat{X})$ whose mutual information equals that number.
>
> Step 1 gives $R(D) \ge$ floor. Step 2 gives $R(D) \le$ floor. So $R(D)$ is the floor.

Step 1 is a chain of inequalities. Each inequality becomes an equality only under some condition, and those conditions say what the pair in Step 2 must look like. So Step 2 is never a guess.

### 2.2 Binary source with Hamming distortion

Let $X$ be a coin with $\Pr(X = 1) = p$, and let the distortion be the probability of error.

> **Theorem.** The rate distortion function of a Bernoulli($p$) source with Hamming distortion is
>
> $$
> \boxed{R(D) = \begin{cases} H(p) - H(D), & 0 \le D \le \min\{p,\, 1-p\}, \\ 0, & D > \min\{p,\, 1-p\}. \end{cases}}
> $$

Assume $p \le \tfrac12$ (otherwise swap the names of the two symbols) and take $D \le p$.

**Step 1: the floor.** Let $X \oplus \hat{X}$ be the error indicator: it is $1$ when $\hat{X} \ne X$ and $0$ otherwise. For any table with $\Pr(\hat{X} \ne X) \le D$,

$$
\begin{aligned}
I(X;\hat{X}) &= H(X) - H(X|\hat{X}) \\
&= H(p) - H(X \oplus \hat{X}\,|\,\hat{X}) \\
&\ge H(p) - H(X \oplus \hat{X}) \\
&\ge H(p) - H(D).
\end{aligned}
$$

- *Line 2.* Once $\hat{X}$ is known, knowing $X$ is the same as knowing whether an error occurred.
- *Line 3.* Dropping the conditioning can only increase an entropy.
- *Line 4.* $X \oplus \hat{X}$ is a coin that shows $1$ with the error probability. That probability is at most $D \le \tfrac12$, and $H$ is increasing on that range, so the entropy is at most $H(D)$.

In words: once $\hat{X}$ is known, all that is left to learn about $X$ is where the errors are, and an error pattern with at most a fraction $D$ of errors has entropy at most $H(D)$.

**Step 2: a pair that reaches it.** Line 3 is an equality when the error indicator is independent of $\hat{X}$. Line 4 is an equality when the error probability is exactly $D$. Both conditions describe $X$ *given* $\hat{X}$, so build the pair in that direction: choose $\hat{X}$ first, then produce $X$ by flipping $\hat{X}$ with probability $D$.

![The test channel for a binary source. Reconstruction symbols on the left, source symbols on the right. Straight arrows have probability 1 - D and crossing arrows have probability D.](rd-binary-test-channel.svg)

This backward description, $p(x|\hat{x})$, is called the **test channel**. Nothing is sent through it. It is only a convenient way to write down the joint distribution of $(X, \hat{X})$.

One thing is left to choose: $r = \Pr(\hat{X} = 1)$. The $X$ that comes out of the test channel must have the source distribution, $\Pr(X = 1) = p$:

$$
r(1 - D) + (1 - r)D = p \quad\Longrightarrow\quad r = \frac{p - D}{1 - 2D}.
$$

For a fair coin this gives $r = \tfrac12$. In general $r$ is a valid probability exactly when $D \le p$. For this pair $H(X|\hat{X}) = H(D)$ and the error probability is $D$, so $I(X;\hat{X}) = H(p) - H(D)$. The floor is reached.

**When $D \ge p$.** Let $\hat{X} = 0$ always. This is wrong exactly when $X = 1$, so the distortion is $p \le D$, and it costs no bits because the decoder already knows what to output. Hence $R(D) = 0$.

**What it means.** At $D = 0$ the rate is $H(p)$, the lossless rate. Allowing errors lowers the rate by $H(D)$, which is the entropy of the error pattern: these are the bits we no longer have to send. The curve reaches zero at $D = p$, the error rate of the trivial reconstruction "always output the more likely symbol".

![Three rate distortion curves for coins with bias 0.5, 0.2 and 0.1. Each starts at H(p) and reaches zero at D = p.](rd-binary-curves.svg)

For example, for a coin with $p = \tfrac14$ and $D = 0.1$,

$$
R(0.1) = H(0.25) - H(0.1) \approx 0.811 - 0.469 = 0.342 \text{ bits per symbol}.
$$

### 2.3 Step 1 by counting

Step 1 has a version that works for any distortion matrix of zeros and ones, and it is the one to use in exam problems. It rests on one question:

**Given the reconstruction $\hat{x}$, and given whether a cost was paid, how many values of $x$ are still possible?**

Call the answers $n_0$ and $n_1$:

- $n_0$ is the number of source symbols at distortion $0$ from a given $\hat{x}$ (the zeros in its column of the matrix),
- $n_1$ is the number of source symbols at distortion $1$ from it (the ones in its column).

For the coin, $n_0 = 1$ and $n_1 = 1$: knowing $\hat{x}$ and whether there was an error leaves exactly one $x$.

Now let $E = d(X, \hat{X})$ be the cost that actually occurs, $0$ or $1$, and let $\delta = \Pr(E = 1)$, which is the expected distortion. Then

$$
\begin{aligned}
H(X|\hat{X}) &= H(X, E\,|\,\hat{X}) \\
&= H(E\,|\,\hat{X}) + H(X\,|\,E, \hat{X}) \\
&\le H(E) + \Pr(E = 0)\, H(X\,|\,E = 0, \hat{X}) + \Pr(E = 1)\, H(X\,|\,E = 1, \hat{X}) \\
&\le H(\delta) + (1 - \delta)\log n_0 + \delta\log n_1 .
\end{aligned}
$$

- *Line 1.* $E$ is computed from $X$ and $\hat{X}$, so writing it next to $X$ adds nothing.
- *Line 2.* The chain rule.
- *Line 3.* Drop the conditioning in the first term, and split the second term by the value of $E$.
- *Line 4.* $E$ is a coin with bias $\delta$. Given $E = 0$ and $\hat{X}$, the source is one of $n_0$ symbols, so its entropy is at most $\log n_0$. The same holds for $E = 1$ with $n_1$.

The result is worth remembering as it stands:

$$
\boxed{H(X|\hat{X}) \le H(\delta) + (1 - \delta)\log n_0 + \delta\log n_1}
$$

It says that what $\hat{X}$ leaves unknown about $X$ has two parts: whether a cost was paid, and which of the remaining candidates $X$ is. Here is what it gives for the three matrices in this note.

| Source and distortion | $n_0$ | $n_1$ | Bound on $H(X \mid \hat{X})$ |
|---|---|---|---|
| Coin, Hamming (Section 2.2) | $1$ | $1$ | $H(\delta)$ |
| $m$ symbols, Hamming (the next problem) | $1$ | $m - 1$ | $H(\delta) + \delta\log(m-1)$, which is Fano's inequality |
| Three symbols with ties (practice midterm, Section 3) | $2$ | $1$ | $H(\delta) + 1 - \delta$ |

The first three lines of the chain are the hint printed in the practice midterm problem. Two more things finish a calculation.

**From $\delta$ to $D$.** We only know $\delta \le D$, and we want the bound with $D$ in it. That is allowed when the right-hand side is increasing in $\delta$. Its derivative is $\log\frac{1-\delta}{\delta} + \log\frac{n_1}{n_0}$, which is nonnegative exactly when $\delta \le \frac{n_1}{n_0 + n_1}$. In the three rows above this limit is $\tfrac12$, $1 - \tfrac1m$ and $\tfrac13$.

**Reaching the floor.** Line 3 is an equality when $E$ is independent of $\hat{X}$. Line 4 is an equality when $X$ is equally likely to be any of its candidates. So the test channel gives probability $\frac{1-D}{n_0}$ to each zero-cost $x$ and $\frac{D}{n_1}$ to each cost-one $x$. Then check that $X$ comes out with the source distribution.

> [!exercise] HW6 Problem 2: Rate distortion for uniform source with Hamming distortion (book Problem 10.5)
> Let $X$ be uniformly distributed on $\{1, 2, \ldots, m\}$. Find the rate distortion function of $X$ under Hamming distortion,
>
> $$
> d(x,\hat{x}) = \begin{cases} 0, & x = \hat{x}, \\ 1, & x \ne \hat{x}. \end{cases}
> $$

> [!note]- Solution to Problem 2
> **Answer.**
>
> $$
> R(D) = \begin{cases} \log m - H(D) - D\log(m-1), & 0 \le D \le 1 - \tfrac1m, \\ 0, & D > 1 - \tfrac1m. \end{cases}
> $$
>
> **Step 1.** Let $\delta = \Pr(\hat{X} \ne X) \le D$. Given $\hat{x}$, no error leaves one possible $x$ and an error leaves $m - 1$. So $n_0 = 1$, $n_1 = m - 1$, and the counting bound of Section 2.3 (here it is Fano's inequality) gives
>
> $$
> H(X|\hat{X}) \le H(\delta) + \delta\log(m-1).
> $$
>
> We want to replace $\delta$ by $D$, so we need the right-hand side to be increasing in $\delta$. Its derivative is
>
> $$
> \log\frac{1-\delta}{\delta} + \log(m-1),
> $$
>
> which is nonnegative exactly when $(1-\delta)(m-1) \ge \delta$, that is, when $\delta \le 1 - \tfrac1m$. So for $D \le 1 - \tfrac1m$,
>
> $$
> I(X;\hat{X}) = \log m - H(X|\hat{X}) \ge \log m - H(D) - D\log(m-1).
> $$
>
> **Step 2.** Equality needs the error to be independent of $\hat{X}$ and, when there is an error, $X$ to be equally likely to be any of the other $m - 1$ symbols. So take $\hat{X}$ uniform on $\{1,\ldots,m\}$ and the test channel
>
> $$
> p(x|\hat{x}) = \begin{cases} 1 - D, & x = \hat{x}, \\ \dfrac{D}{m-1}, & x \ne \hat{x}. \end{cases}
> $$
>
> By symmetry $X$ is uniform, as required. The error probability is $D$, and $H(X|\hat{X}) = H(D) + D\log(m-1)$. The floor is reached.
>
> **Large distortion.** Output a fixed symbol, say $\hat{X} = 1$. It is wrong with probability $1 - \tfrac1m$, and it costs no bits. So $R(D) = 0$ for $D \ge 1 - \tfrac1m$. As a check, the formula gives $\log m - H(\tfrac1m) - (1 - \tfrac1m)\log(m-1) = 0$ at $D = 1 - \tfrac1m$, so the two pieces join.
>
> With $m = 2$ this is $1 - H(D)$, the fair coin of Section 2.2.

---

## 3. The Two Ends of the Curve

Before computing a whole curve it helps to know where it starts and where it ends. Both ends can be found without the two-step method, and exam problems often ask for them separately.

### 3.1 The right end: $D_{\max}$

Suppose the decoder gets no bits at all. It must output a reconstruction that does not depend on the source, and the best it can do is to output, every time, the single symbol $\hat{x}$ with the smallest average cost. That cost is

$$
\boxed{D_{\max} = \min_{\hat{x}} \sum_x p(x)\, d(x,\hat{x})}
$$

Then $R(D) = 0$ for every $D \ge D_{\max}$, and $R(D) > 0$ for every $D < D_{\max}$.

To find $D_{\max}$ from a distortion matrix: weight each row by $p(x)$, add up each column, and take the smallest column sum. For example, take a coin with $p = 0.2$ and Hamming distortion. The rows have weights $0.8$ and $0.2$.

$$
d(x,\hat{x}) = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}
\qquad
\begin{aligned} &\text{column } \hat{x} = 0:\quad 0.8\cdot 0 + 0.2\cdot 1 = 0.2 \\ &\text{column } \hat{x} = 1:\quad 0.8\cdot 1 + 0.2\cdot 0 = 0.8 \end{aligned}
$$

So $D_{\max} = 0.2$: always output $0$, and be wrong on the 20% of symbols that are $1$. In general a coin has $D_{\max} = \min\{p, 1-p\}$, and the uniform source on $m$ symbols has $D_{\max} = 1 - \tfrac1m$, since every column sum is the same.

The reason no other zero-rate scheme does better is short. $I(X;\hat{X}) = 0$ exactly when $\hat{X}$ is independent of $X$. For an independent $\hat{X}$ the expected distortion is an average of the column sums, and an average cannot be smaller than the smallest of them.

### 3.2 The left end: $R(0)$

At $D = 0$ every symbol must be reconstructed at zero cost.

If the only zero-cost reconstruction of $x$ is $x$ itself, as with Hamming distortion, then $\hat{X} = X$ and

$$
R(0) = I(X;X) = H(X).
$$

This is lossless compression. The source coding theorem of the earlier notes is the point $D = 0$ of this theory.

**With ties, $R(0)$ can be smaller than $H(X)$.** A row of the distortion matrix with more than one $0$ is a **tie**: that source symbol has several reconstructions that cost nothing. Then $\hat{X}$ does not have to identify $X$, and fewer bits are needed.

For example, let $X$ be uniform on $\{0,1,2,3\}$ and let the reconstruction be one of two labels: "low", which costs nothing when $x \in \{0,1\}$, and "high", which costs nothing when $x \in \{2,3\}$. Zero distortion only requires us to say which half $X$ is in. That takes $1$ bit, while $H(X) = 2$ bits.

The count $n_0$ of Section 2.3 gives the general rule. At $D = 0$ only zero-cost pairs may occur, so given $\hat{x}$ the source is one of $n_0$ symbols. Hence $H(X|\hat{X}) \le \log n_0$ and

$$
R(0) \ge H(X) - \log n_0 ,
$$

with equality when some allowed pair makes $X$ equally likely to be any of the $n_0$ candidates. In the example, $n_0 = 2$ and $R(0) = 2 - 1 = 1$ bit.

![A distortion measure with ties. Each of the three source symbols is joined to two reconstruction symbols at distortion 0 and to one at distortion 1.](rd-ternary-ties.svg)

The figure shows the distortion measure of the practice midterm problem at the end of this section. Each reconstruction symbol is free for two source symbols, so $n_0 = 2$ and $R(0) \ge \log 3 - 1$.

### 3.3 Infinite distortion: forbidden pairs

An entry equal to $\infty$ marks a **forbidden pair**: that $x$ must never be reconstructed as that $\hat{x}$. The reason is that any table that gives the pair positive probability has infinite expected distortion. So for every finite $D$,

$$
p(\hat{x}|x) = 0 \quad\text{whenever } d(x,\hat{x}) = \infty .
$$

This removes most of the freedom in the table. Often only one or two free numbers remain, and then $I(X;\hat{X})$ can be written as a function of them and minimized directly. The next two problems are of this kind.

The rate distortion theorem was stated for bounded distortion measures. The two problems ask for the formula $\min I(X;\hat{X})$ itself, which is well defined with infinite entries.

> [!exercise] HW6 Problem 1: Rate distortion function with infinite distortion (book Problem 10.2)
> Let $X \sim \text{Bernoulli}(\tfrac12)$, and consider the distortion measure
>
> $$
> d(x,\hat{x}) = \begin{cases} 0, & x = \hat{x}, \\ 1, & x = 1,\ \hat{x} = 0, \\ \infty, & x = 0,\ \hat{x} = 1. \end{cases}
> $$
>
> Find the rate distortion function $R(D) = \min I(X;\hat{X})$.

> [!note]- Solution to Problem 1
> **Answer.**
>
> $$
> R(D) = \begin{cases} H\!\left(\tfrac12 - D\right) - \tfrac12 H(2D), & 0 \le D \le \tfrac12, \\ 0, & D > \tfrac12. \end{cases}
> $$
>
> **Which tables are allowed.** The pair $(x = 0, \hat{x} = 1)$ is forbidden, so a source $0$ is always reconstructed as $0$. The only freedom is what happens to a source $1$. Let
>
> $$
> a = \Pr(\hat{X} = 0 \mid X = 1).
> $$
>
> The only pair with distortion $1$ is $(x = 1, \hat{x} = 0)$, which has probability $\tfrac12 a$. So the distortion is $\tfrac12 a$, and the constraint is $a \le 2D$.
>
> **The mutual information as a function of $a$.** The reconstruction is $1$ only when $X = 1$ and it is kept, so $\Pr(\hat{X} = 1) = \tfrac12(1 - a)$. Given $X = 0$ the reconstruction is certain. Given $X = 1$ it is a coin with bias $a$. Hence
>
> $$
> I(X;\hat{X}) = H(\hat{X}) - H(\hat{X}|X) = H\!\left(\frac{1-a}{2}\right) - \frac12 H(a).
> $$
>
> **Which $a$ is best.** At $a = 0$ this is $H(\tfrac12) = 1$, and at $a = 1$ it is $0$. Mutual information is a convex function of $p(\hat{x}|x)$ for a fixed $p(x)$, and here $p(\hat{x}|x)$ depends linearly on $a$, so $I$ is a convex function of $a$. A convex function on $[0,1]$ that attains its smallest possible value, $0$, at $a = 1$ is nonincreasing on $[0,1]$. So we should take $a$ as large as the constraint allows: $a = 2D$ when $D \le \tfrac12$. Substituting gives the answer.
>
> **Large distortion.** For $D \ge \tfrac12$ take $a = 1$, that is, $\hat{X} = 0$ always. This agrees with Section 3.1: the column sums are $\tfrac12$ for $\hat{x} = 0$ and $\infty$ for $\hat{x} = 1$, so $D_{\max} = \tfrac12$.
>
> **Another form.** Computing $H(X) - H(X|\hat{X})$ instead gives the same function written differently. When $\hat{X} = 1$ the source is certainly $1$. When $\hat{X} = 0$, which has probability $\tfrac12 + D$, the source is $1$ with probability $\frac{2D}{1+2D}$. So
>
> $$
> R(D) = 1 - \left(\tfrac12 + D\right) H\!\left(\frac{2D}{1+2D}\right).
> $$
>
> At $D = \tfrac14$ both forms give $0.311$ bits.

> [!exercise] HW6 Problem 3: Erasure distortion (book Problem 10.7)
> Let $X \sim \text{Bernoulli}(\tfrac12)$, let the reconstruction alphabet be $\hat{\mathcal{X}} = \{0, e, 1\}$, where $e$ denotes an erasure, and let the distortion matrix be
>
> $$
> d(x,\hat{x}) = \begin{bmatrix} 0 & 1 & \infty \\ \infty & 1 & 0 \end{bmatrix},
> $$
>
> with rows indexed by $x \in \{0,1\}$ and columns by $\hat{x} \in \{0, e, 1\}$. Find the rate distortion function of this source. Can you suggest a simple scheme that achieves any value of the rate distortion function?

> [!note]- Solution to Problem 3
> **Answer.** $R(D) = 1 - D$ for $0 \le D \le 1$, and $R(D) = 0$ for $D > 1$.
>
> **Which tables are allowed.** Reconstructing a bit as the opposite bit is forbidden. So each source bit is either reproduced exactly, at cost $0$, or erased, at cost $1$. The expected distortion is the probability of erasure:
>
> $$
> E\,d(X,\hat{X}) = \Pr(\hat{X} = e) \le D.
> $$
>
> **Step 1.** If $\hat{X}$ is $0$ or $1$, then $X = \hat{X}$ and nothing is uncertain. Uncertainty about $X$ remains only when $\hat{X} = e$, and then it is at most $1$ bit. So
>
> $$
> H(X|\hat{X}) = \Pr(\hat{X} = e)\, H(X \mid \hat{X} = e) \le D \cdot 1,
> $$
>
> and $I(X;\hat{X}) = 1 - H(X|\hat{X}) \ge 1 - D$.
>
> **Step 2.** Erase each source bit with probability $D$, independently of its value. Then $\Pr(\hat{X} = e) = D$, and given an erasure the source bit is still a fair coin, so $H(X \mid \hat{X} = e) = 1$. Both inequalities are equalities, and $R(D) = 1 - D$. The test channel from $\hat{X}$ to $X$ is not needed here. Read from $X$ to $\hat{X}$, this is a binary erasure channel with erasure probability $D$, whose capacity is also $1 - D$.
>
> **Large distortion.** Erasing everything gives distortion $1$ at rate $0$, and the column sums confirm $D_{\max} = 1$.
>
> **A simple scheme.** Out of every $n$ source bits, store the first $(1 - D)n$ exactly and declare the rest erased. This uses $(1 - D)n$ bits, so the rate is $1 - D$, and the fraction of erasures is $D$. It reaches the curve at every point, with no long codebook and no search for the closest codeword. This is unusual. It happens here because the curve is a straight line between the points $(D, R) = (0, 1)$ and $(1, 0)$, so mixing the two trivial schemes "store the bit" and "erase the bit" is already optimal.

The last problem of this section is from the practice midterm. It uses everything so far: a tie at zero distortion, Step 1 by counting, a test channel, and $D_{\max}$.

> [!exercise] Practice Midterm 2, Problem 4: Rate distortion (15 points)
> Consider a ternary source coding problem with $\mathcal{X} = \hat{\mathcal{X}} = \{0, 1, 2\}$. Suppose the source $X$ is uniformly distributed, and the distortion measure is given by
>
> $$
> d(x,\hat{x}) = \begin{cases} 1, & \text{if } (x = 0, \hat{x} = 2) \text{ or } (x = 1, \hat{x} = 0) \text{ or } (x = 2, \hat{x} = 1), \\ 0, & \text{otherwise.} \end{cases}
> $$
>
> Alternatively, we can describe the distortion measure by the matrix
>
> $$
> d(x,\hat{x}) = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}.
> $$
>
> Note: for each source symbol there are *two* reproduction symbols that result in zero distortion.
>
> **(a)** Find $R(D)$ for $D = 0$. (Be careful, this is not the same as lossless source coding.)
>
> **(b)** For $0 \le D < \tfrac13$, show that
>
> $$
> I(X;\hat{X}) \ge \log 3 - H(D) - (1 - D).
> $$
>
> *Hint:* you may want to use the following as a starting point,
>
> $$
> \begin{aligned}
> H(X|\hat{X}) &= H\bigl(X, d(X,\hat{X})\,\big|\,\hat{X}\bigr) \\
> &= H\bigl(d(X,\hat{X})\,\big|\,\hat{X}\bigr) + H\bigl(X\,\big|\,d(X,\hat{X}), \hat{X}\bigr) \\
> &\le H\bigl(d(X,\hat{X})\bigr) + H\bigl(X\,\big|\,d(X,\hat{X}) = 0, \hat{X}\bigr)\Pr\{d(X,\hat{X}) = 0\} \\
> &\qquad + H\bigl(X\,\big|\,d(X,\hat{X}) = 1, \hat{X}\bigr)\Pr\{d(X,\hat{X}) = 1\},
> \end{aligned}
> $$
>
> and then show that
>
> $$
> H(X|\hat{X}) \le H(\delta) + 1 - \delta,
> $$
>
> where $\delta = \Pr\{d(X,\hat{X}) = 1\} = E[d(X,\hat{X})]$.
>
> **(c)** Find a joint distribution on $(X,\hat{X})$ that achieves the lower bound in part (b), thus establishing that the lower bound in (b) equals $R(D)$ for $0 \le D < \tfrac13$.
>
> **(d)** Show that $R(D) = 0$ for $D \ge \tfrac13$.

> [!note]- Solution to Practice Midterm 2, Problem 4
> Read the matrix first. All arithmetic on symbols is modulo $3$. The pair $(x,\hat{x})$ costs $1$ exactly when $x = \hat{x} + 1$. So, given the reconstruction $\hat{x}$:
>
> - the source symbols at distortion $0$ are $x = \hat{x}$ and $x = \hat{x} - 1$, so $n_0 = 2$,
> - the source symbol at distortion $1$ is $x = \hat{x} + 1$, so $n_1 = 1$.
>
> **(a)** $R(0) = \log 3 - 1 = \log\tfrac32 \approx 0.585$ bits.
>
> *Lower bound.* At $D = 0$ only zero-cost pairs may occur. Given $\hat{X} = \hat{x}$, the source is then one of two symbols, so $H(X|\hat{X}) \le \log 2 = 1$ and
>
> $$
> I(X;\hat{X}) = \log 3 - H(X|\hat{X}) \ge \log 3 - 1.
> $$
>
> *A distribution that meets it.* Let $\hat{X}$ be uniform, and given $\hat{X} = \hat{x}$ let $X$ be $\hat{x}$ or $\hat{x} - 1$ with probability $\tfrac12$ each. Then $X$ is uniform by symmetry, the distortion is $0$, and $H(X|\hat{X}) = 1$.
>
> This is less than $H(X) = \log 3 \approx 1.585$ bits, the rate of lossless coding. The decoder does not need to know $X$. It only needs to name a symbol that is free for $X$, and there are two such symbols to choose from.
>
> **(b)** Follow the hint. Write $E = d(X,\hat{X})$ and $\delta = \Pr(E = 1) = E[d(X,\hat{X})] \le D$. In the last line of the hint:
>
> - $H(E) = H(\delta)$, since $E$ is $0$ or $1$.
> - Given $E = 0$ and $\hat{X}$, the source is one of two symbols, so $H(X \mid E = 0, \hat{X}) \le 1$.
> - Given $E = 1$ and $\hat{X}$, the source is $\hat{X} + 1$ for certain, so $H(X \mid E = 1, \hat{X}) = 0$.
>
> Therefore
>
> $$
> H(X|\hat{X}) \le H(\delta) + (1 - \delta)\cdot 1 + \delta \cdot 0 = H(\delta) + 1 - \delta .
> $$
>
> To replace $\delta$ by $D$ we need $g(\delta) = H(\delta) + 1 - \delta$ to be increasing. Its derivative is
>
> $$
> g'(\delta) = \log\frac{1-\delta}{\delta} - 1,
> $$
>
> which is nonnegative exactly when $\frac{1-\delta}{\delta} \ge 2$, that is, when $\delta \le \tfrac13$. Since $\delta \le D < \tfrac13$, we get $H(X|\hat{X}) \le H(D) + 1 - D$, and
>
> $$
> I(X;\hat{X}) = \log 3 - H(X|\hat{X}) \ge \log 3 - H(D) - (1 - D).
> $$
>
> **(c)** Make every inequality in (b) an equality. We need $E$ independent of $\hat{X}$, the distortion equal to $D$, and $X$ equally likely to be either of its two candidates when $E = 0$. So let $\hat{X}$ be uniform on $\{0,1,2\}$ and use the test channel
>
> $$
> p(x|\hat{x}) = \begin{cases} \dfrac{1-D}{2}, & x = \hat{x}, \\[6pt] \dfrac{1-D}{2}, & x = \hat{x} - 1, \\[6pt] D, & x = \hat{x} + 1. \end{cases}
> $$
>
> Check the three requirements. Each $x$ receives probability $\tfrac13\bigl(\tfrac{1-D}{2} + \tfrac{1-D}{2} + D\bigr) = \tfrac13$, so $X$ is uniform. The distortion is $\Pr(X = \hat{X} + 1) = D$. And
>
> $$
> H(X|\hat{X}) = H\!\left(\tfrac{1-D}{2}, \tfrac{1-D}{2}, D\right) = H(D) + (1 - D),
> $$
>
> because choosing among the three outcomes is the same as first deciding whether there is an error, which has entropy $H(D)$, and then, with probability $1 - D$, flipping a fair coin between the two free symbols. So $I(X;\hat{X}) = \log 3 - H(D) - (1 - D)$, and this is $R(D)$ for $0 \le D < \tfrac13$. At $D = 0$ it agrees with part (a).
>
> **(d)** Let $\hat{X} = 0$ always. The distortion is $1$ only when $X = 1$, which has probability $\tfrac13$. A constant reconstruction carries no information, so the pair $(R, D) = (0, \tfrac13)$ is achievable and $R(\tfrac13) = 0$. Since $R(D)$ is never negative and never increases with $D$, $R(D) = 0$ for all $D \ge \tfrac13$. This is $D_{\max}$ of Section 3.1: every column of the matrix has exactly one $1$, so every column sum is $\tfrac13$.
>
> As a check, the formula of part (c) also gives zero at $D = \tfrac13$, because $H(\tfrac13) = \log 3 - \tfrac23$:
>
> $$
> \log 3 - \left(\log 3 - \tfrac23\right) - \tfrac23 = 0 .
> $$

---

## 4. The Gaussian Source

### 4.1 The rate distortion function

Now the source is a real number, $X \sim \mathcal{N}(0,\sigma^2)$, and the cost is the squared error $(x - \hat{x})^2$. The theorem of Section 1.5 still holds, with differential entropies in place of entropies, and the same two steps work.

> **Theorem.** The rate distortion function of a $\mathcal{N}(0,\sigma^2)$ source with squared-error distortion is
>
> $$
> \boxed{R(D) = \begin{cases} \dfrac12\log\dfrac{\sigma^2}{D}, & 0 \le D \le \sigma^2, \\[6pt] 0, & D > \sigma^2. \end{cases}}
> $$

**Step 1: the floor.** For any pair with $E(X - \hat{X})^2 \le D$,

$$
\begin{aligned}
I(X;\hat{X}) &= h(X) - h(X|\hat{X}) \\
&= \tfrac12\log(2\pi e\sigma^2) - h(X - \hat{X}\,|\,\hat{X}) \\
&\ge \tfrac12\log(2\pi e\sigma^2) - h(X - \hat{X}) \\
&\ge \tfrac12\log(2\pi e\sigma^2) - \tfrac12\log(2\pi e D) \\
&= \tfrac12\log\frac{\sigma^2}{D}.
\end{aligned}
$$

- *Line 2.* The first term is the entropy of a Gaussian. In the second, $\hat{X}$ is known, so subtracting it is only a shift, and a shift does not change differential entropy.
- *Line 3.* Dropping the conditioning can only increase an entropy.
- *Line 4.* The error $X - \hat{X}$ has mean square at most $D$, and no variable with that mean square has more entropy than a Gaussian of variance $D$.

These are the same moves as for the coin. There the error was $X \oplus \hat{X}$ and its entropy was at most $H(D)$. Here the error is $X - \hat{X}$ and its entropy is at most $\tfrac12\log(2\pi e D)$.

**Step 2: a pair that reaches it.** Line 3 is an equality when the error is independent of $\hat{X}$. Line 4 is an equality when the error is Gaussian with variance exactly $D$. So build the pair from $\hat{X}$ again: the test channel adds independent Gaussian noise to the reconstruction.

$$
X = \hat{X} + Z, \qquad \hat{X} \sim \mathcal{N}(0, \sigma^2 - D), \qquad Z \sim \mathcal{N}(0, D).
$$

![The test channel for a Gaussian source: the reconstruction, with variance sigma squared minus D, plus independent noise Z with variance D, gives the source with variance sigma squared.](rd-gaussian-test-channel.svg)

The variance of $\hat{X}$ is chosen so that $X$ has variance $(\sigma^2 - D) + D = \sigma^2$, as the source requires. This is possible when $D \le \sigma^2$.

**When $D \ge \sigma^2$.** Output $\hat{X} = 0$ always. The squared error is $E[X^2] = \sigma^2 \le D$, at no cost. So $D_{\max} = \sigma^2$.

**What it means.** Turn the formula around to get the smallest distortion at a given rate:

$$
D(R) = \sigma^2\, 2^{-2R}.
$$

Each extra bit per sample divides the squared error by four. With $1$ bit per sample the best possible distortion is $\tfrac14\sigma^2$.

Compare this with the obvious way to spend one bit on one sample: send the sign of $X$, and reconstruct a positive sample as $+0.80\sigma$ and a negative one as $-0.80\sigma$ (the averages of the two halves of the bell curve). This is the best that can be done with one sample at a time, and its distortion is $(1 - \tfrac2\pi)\sigma^2 \approx 0.36\sigma^2$. The curve promises $0.25\sigma^2$ at the same rate. As with the majority code of Section 1.1, the gap is closed only by describing many samples together with one index, even though the samples are independent.

![The rate distortion curve of a Gaussian source. It passes through 2 bits at D equal to sigma squared over 16 and 1 bit at sigma squared over 4, and reaches 0 at sigma squared. The best one-sample quantizer at 1 bit has distortion 0.36 sigma squared, to the right of the curve.](rd-gaussian-curve.svg)

The next problem repeats the two steps for a source that is not Gaussian. They no longer meet, but they trap $R(D)$ between two bounds.

> [!exercise] HW6 Problem 4: Bounds on rate distortion function for squared-error distortion (book Problem 10.8)
> Let $X$ be a continuous random variable with mean $0$ and variance $\sigma^2$, and use squared-error distortion. Show that
>
> $$
> h(X) - \tfrac12\log(2\pi e D) \;\le\; R(D) \;\le\; \tfrac12\log\frac{\sigma^2}{D}.
> $$
>
> For the upper bound, consider the test channel
>
> $$
> \hat{X} = \frac{\sigma^2 - D}{\sigma^2}\,(X + Z), \qquad Z \sim \mathcal{N}\!\left(0, \frac{D\sigma^2}{\sigma^2 - D}\right),
> $$
>
> where $Z$ is independent of $X$. Using these bounds, decide whether a Gaussian random variable is harder or easier to describe than a non-Gaussian one with the same variance.
>
> (The problem sheet writes $H(X)$ for the differential entropy. It is written $h(X)$ here.)

> [!note]- Solution to Problem 4
> **Lower bound.** This is Step 1 of Section 4.1 without replacing $h(X)$ by its Gaussian value. For any $\hat{X}$ with $E(X - \hat{X})^2 \le D$,
>
> $$
> \begin{aligned}
> I(X;\hat{X}) &= h(X) - h(X - \hat{X}\,|\,\hat{X}) \\
> &\ge h(X) - h(X - \hat{X}) \\
> &\ge h(X) - \tfrac12\log(2\pi e D).
> \end{aligned}
> $$
>
> The last line uses that $X - \hat{X}$ has mean square at most $D$, so its entropy is at most that of a Gaussian with variance $D$. The bound holds for every allowed $\hat{X}$, so it holds for the minimum, $R(D)$.
>
> **Upper bound.** $R(D)$ is a minimum, so the mutual information of *any* allowed test channel is an upper bound. Use the one in the statement, and write $c = \frac{\sigma^2 - D}{\sigma^2}$ and $N = \frac{D\sigma^2}{\sigma^2 - D}$ for the variance of $Z$.
>
> *It meets the distortion limit.* The error is $X - \hat{X} = (1 - c)X - cZ$, with $1 - c = \frac{D}{\sigma^2}$. Since $X$ and $Z$ are independent with mean zero,
>
> $$
> E(X - \hat{X})^2 = \frac{D^2}{\sigma^4}\,\sigma^2 + \frac{(\sigma^2 - D)^2}{\sigma^4}\cdot\frac{D\sigma^2}{\sigma^2 - D} = \frac{D^2 + D(\sigma^2 - D)}{\sigma^2} = D.
> $$
>
> *Its mutual information.* Multiplying by the constant $c$ can be undone, so $I(X;\hat{X}) = I(X; X + Z)$. Then
>
> $$
> \begin{aligned}
> I(X; X+Z) &= h(X + Z) - h(X + Z \mid X) \\
> &= h(X + Z) - h(Z) \\
> &\le \tfrac12\log\bigl(2\pi e(\sigma^2 + N)\bigr) - \tfrac12\log(2\pi e N) \\
> &= \tfrac12\log\left(1 + \frac{\sigma^2}{N}\right) = \tfrac12\log\frac{\sigma^2}{D}.
> \end{aligned}
> $$
>
> The inequality holds because $X + Z$ has variance $\sigma^2 + N$, and a Gaussian has the largest entropy for a given variance. The last step uses $\frac{\sigma^2}{N} = \frac{\sigma^2 - D}{D}$. Hence $R(D) \le \tfrac12\log\frac{\sigma^2}{D}$.
>
> **Is the Gaussian harder or easier?** Harder. For a Gaussian source $R(D)$ *equals* $\tfrac12\log\frac{\sigma^2}{D}$ (Section 4.1). For every other source with the same variance, $R(D)$ is *at most* that. So at every distortion the Gaussian needs at least as many bits as any other source of the same variance.
>
> The two bounds differ by $\tfrac12\log(2\pi e\sigma^2) - h(X)$. This is zero for a Gaussian and positive for every other density, since the Gaussian has the largest differential entropy for a given variance. The further a source is from Gaussian, the more room there is to describe it with fewer bits.

### 4.2 Several independent Gaussians: reverse water-filling

Suppose we must describe $m$ independent Gaussian components $X_1, \ldots, X_m$ with different variances $\sigma_1^2, \ldots, \sigma_m^2$, and the limit is on the *total* squared error $\sum_i E(X_i - \hat{X}_i)^2 \le D$. How should the distortion be shared among the components?

Start with two components, with variances $4$ and $1$.

- **Total distortion $D = 1$.** Give each component the same distortion, $\tfrac12$. The rate is $\tfrac12\log\frac{4}{1/2} + \tfrac12\log\frac{1}{1/2} = 1.5 + 0.5 = 2$ bits.
- **Total distortion $D = 3$.** An equal share would be $1.5$ each, but the second component has variance only $1$. Outputting $0$ for it already has distortion $1$ and costs nothing. So drop it, with $D_2 = 1$, which leaves $D_1 = 2$. The rate is $\tfrac12\log\frac42 = 0.5$ bits, all spent on the first component.

The general rule is the same: an equal level for every component, except that no component is given more distortion than its own variance.

> **Theorem (reverse water-filling).**
>
> $$
> R(D) = \sum_{i=1}^m \frac12\log\frac{\sigma_i^2}{D_i}, \qquad D_i = \begin{cases} \lambda, & \text{if } \lambda < \sigma_i^2, \\ \sigma_i^2, & \text{if } \lambda \ge \sigma_i^2, \end{cases}
> $$
>
> where the level $\lambda$ is chosen so that $\sum_i D_i = D$.

![Reverse water-filling. Six bars show the variances of six components. A horizontal level lambda cuts across. Components taller than lambda keep distortion lambda. Components shorter than lambda get zero bits.](rd-reverse-water-filling.svg)

**What it means.** Every component is described down to the same distortion $\lambda$. A component whose variance is already below $\lambda$ is not described at all: the decoder outputs $0$ for it, its distortion is its whole variance, and it receives no bits. All the bits go to the components with large variance.

The reason for the equal level is that the rate of component $i$ is $\tfrac12\log\frac{\sigma_i^2}{D_i}$, so allowing it a little more distortion saves bits in proportion to $\frac{1}{D_i}$. If two components had different $D_i$, moving some distortion from the larger to the smaller would lower the total rate. The exception is a component that has reached $D_i = \sigma_i^2$. Its rate is already zero and cannot be lowered further.

The name comes from the channel version of the same picture. There, power is poured on top of the noise levels up to a common water level. Here the level is drawn from above, and what lies under it is thrown away.

---

## 5. The Converse: No Code Can Beat $R(D)$

Sections 2 to 4 calculated the formula $\min I(X;\hat{X})$. This section shows that no code can do better than the formula. From here on, $R(D)$ stands for the formula.

### 5.1 The curve is nonincreasing and convex

> **Lemma.** $R(D)$ is a nonincreasing, convex function of $D$.

**What it means.** The curve falls, and it falls most steeply at the start: the first units of distortion we tolerate save the most bits. Every curve in this note has this shape. The straight line $1 - D$ of the erasure problem is the borderline case.

It is nonincreasing because a larger $D$ allows more tables, and a minimum over a larger set cannot be larger. Convexity takes one more idea, which is to mix two tables.

> [!note]- Proof that $R(D)$ is convex
> Take two points on the curve, $(D_1, R(D_1))$ and $(D_2, R(D_2))$, reached by the tables $p_1(\hat{x}|x)$ and $p_2(\hat{x}|x)$. Mix them:
>
> $$
> p_\lambda = \lambda p_1 + (1-\lambda)p_2 .
> $$
>
> - *Its distortion.* Distortion is an average, so it mixes in the same proportion: $D_\lambda = \lambda D_1 + (1-\lambda)D_2$.
> - *Its mutual information.* Mutual information is a convex function of $p(\hat{x}|x)$ for a fixed $p(x)$ (a consequence of the [[information-inequalities-data-processing-fano#21-convexity-of-relative-entropy|convexity of relative entropy]]). So the mixture has mutual information at most $\lambda R(D_1) + (1-\lambda)R(D_2)$.
>
> $R(D_\lambda)$ is a minimum, so it is no larger than the mutual information of this particular table. Hence
>
> $$
> R(D_\lambda) \le \lambda R(D_1) + (1-\lambda)R(D_2).
> $$

### 5.2 The converse

> **Theorem (converse).** Let $X^n$ be an i.i.d. source and let $\hat{X}^n$ be any sequence with $E\,d(X^n,\hat{X}^n) \le D$, however it was produced. Then
>
> $$
> \boxed{I(X^n;\hat{X}^n) \ge n\,R(D)}
> $$

**What it means.** To be within distortion $D$ of the source, a reconstruction must contain at least $nR(D)$ bits of information about it. The statement does not mention an encoder or an index, so it applies to every way of producing $\hat{X}^n$. The next section uses it when the reconstruction is made from the output of a noisy channel.

**Why this limits every code.** Take a code with rate $R$ and distortion at most $D$, and let $W$ be the index it sends. Then

$$
nR \;\ge\; H(W) \;\ge\; I(X^n; W) \;\ge\; I(X^n;\hat{X}^n) \;\ge\; n\,R(D).
$$

The index takes at most $2^{nR}$ values, so its entropy is at most $nR$. Mutual information with $W$ cannot exceed the entropy of $W$. The reconstruction is computed from $W$ alone, so by the data-processing inequality it cannot know more about $X^n$ than $W$ does. The last step is the theorem. So $R \ge R(D)$: the index is the only way information reaches the decoder, and it must carry at least $nR(D)$ bits.

> [!note]- Proof of the converse
> Write $D_i = E\,d(X_i,\hat{X}_i)$ for the distortion of the $i$-th symbol.
>
> $$
> \begin{aligned}
> I(X^n;\hat{X}^n) &= H(X^n) - H(X^n|\hat{X}^n) \\
> &= \sum_{i=1}^n H(X_i) - \sum_{i=1}^n H(X_i \mid \hat{X}^n, X_1, \ldots, X_{i-1}) \\
> &\ge \sum_{i=1}^n H(X_i) - \sum_{i=1}^n H(X_i \mid \hat{X}_i) \\
> &= \sum_{i=1}^n I(X_i;\hat{X}_i) \\
> &\ge \sum_{i=1}^n R(D_i) \\
> &\ge n\,R\!\left(\frac1n\sum_{i=1}^n D_i\right) \\
> &\ge n\,R(D).
> \end{aligned}
> $$
>
> - *Line 2.* The source symbols are independent, so $H(X^n)$ is a sum. The second sum is the chain rule.
> - *Line 3.* Dropping part of the conditioning can only increase each entropy.
> - *Line 5.* The pair $(X_i, \hat{X}_i)$ has the source distribution and distortion $D_i$, and $R(D_i)$ is the smallest mutual information of any such pair.
> - *Line 6.* Jensen's inequality for the convex function $R$.
> - *Line 7.* The average of the $D_i$ is the distortion of the whole sequence, which is at most $D$, and $R$ is nonincreasing.

---

## 6. Sending a Source over a Noisy Channel

The [[channel-capacity#12-source-channel-separation|source-channel separation theorem]] said that a source can be sent over a channel with vanishing error exactly when its entropy is below the capacity. If the entropy is above the capacity, perfect reconstruction is impossible. But we may be content with a reconstruction that is only close. How close can it be?

Start with an example. Fair coin flips are sent over a binary symmetric channel with flip probability $0.11$, one channel use per flip. The capacity is $1 - H(0.11) = 0.5$ bits per use, less than the $1$ bit per flip that the source produces, so some flips must arrive wrong. The fewest errors come from the $D$ at which the source needs exactly what the channel delivers:

$$
R(D) = 1 - H(D) = 0.5 \quad\Longrightarrow\quad D = 0.11 .
$$

No scheme can deliver the flips with fewer than 11% errors. For this source and channel, sending the flips uncoded already achieves it.

![A source sequence is encoded, sent through a channel of capacity C, and decoded into a reconstruction. Distortion D can be reached when C is greater than R(D) and cannot when C is less than R(D).](rd-separation.svg)

> **Theorem (source-channel separation with distortion).** Let $V_1, \ldots, V_n$ be an i.i.d. source with a finite alphabet, sent with one channel use per source symbol over a discrete memoryless channel with capacity $C$, and reconstructed as $\hat{V}^n$. Distortion $D$ can be achieved if $C > R(D)$, and cannot be achieved if $C < R(D)$.

**What it means.** $R(D)$ is the number of bits per symbol that the source *needs* for distortion $D$. $C$ is the number of bits per use that the channel *delivers*. The reconstruction can have distortion $D$ exactly when the channel delivers more than the source needs. To find the best distortion for a given source and channel, solve $R(D) = C$, as in the example.

The two-stage design is again enough: first compress the source to about $R(D)$ bits per symbol with a rate distortion code, ignoring the channel, then protect those bits with a channel code, ignoring where they came from. No design that mixes the two stages can reach a smaller distortion.

The proof is the next problem.

> [!exercise] HW6 Problem 5: Source-channel separation theorem with distortion (book Problem 10.17)
> Let $V_1, V_2, \ldots, V_n$ be an i.i.d. source with a finite alphabet. The source sequence is encoded into $n$ inputs $X^n = X^n(V^n)$ of a discrete memoryless channel with capacity $C$, and the channel output $Y^n$ is mapped to a reconstruction $\hat{V}^n = g(Y^n)$. Let
>
> $$
> D = E\,d(V^n,\hat{V}^n) = \frac1n\sum_{i=1}^n E\,d(V_i,\hat{V}_i)
> $$
>
> be the average distortion of this combined source and channel coding scheme, and let $R(D)$ be the rate distortion function of $V$.
>
> **(a)** Show that if $C > R(D)$, there exist encoders and decoders whose average distortion is arbitrarily close to $D$.
>
> **(b)** (Converse) Show that if the average distortion equals $D$, then the capacity $C$ must be greater than $R(D)$.

> [!note]- Solution to Problem 5
> **(a) Two stages.** Assume the distortion measure is bounded, with largest value $d_{\max}$. Pick a rate $R$ with $R(D) < R < C$, and any $\epsilon > 0$.
>
> *Source code.* Since $R > R(D)$, the rate distortion theorem gives, for large $n$, a code with $2^{nR}$ codewords and distortion at most $D + \epsilon$. It maps $V^n$ to an index $W$.
>
> *Channel code.* Since $R < C$, the channel coding theorem gives, for large $n$, a code that sends one of $2^{nR}$ indices over the channel with probability of error at most $\epsilon$, whichever index is sent. (The theorem holds for the maximal probability of error. This matters, because the indices produced by the source code need not be equally likely.)
>
> *Together.* Send $W$ with the channel code, decode it as $\hat{W}$, and output codeword number $\hat{W}$ of the source code. If $\hat{W} = W$, the reconstruction is the one the source code intended. If not, the distortion is still at most $d_{\max}$. So
>
> $$
> E\,d(V^n,\hat{V}^n) \le (D + \epsilon) + \epsilon\, d_{\max},
> $$
>
> which is as close to $D$ as we like.
>
> **(b) Converse.** Take any scheme with average distortion $D$. The sequence passes through the stages $V^n \to X^n \to Y^n \to \hat{V}^n$, and each stage depends only on the one before it, so this is a Markov chain. Then
>
> $$
> \begin{aligned}
> n\,R(D) &\le I(V^n;\hat{V}^n) \\
> &\le I(X^n; Y^n) \\
> &\le n\,C.
> \end{aligned}
> $$
>
> The first line is the converse of Section 5.2. It applies because $V^n$ is i.i.d. and $\hat{V}^n$ is within distortion $D$ of it, however the reconstruction was produced. The second line is the data-processing inequality for the Markov chain. The third is the fact, from the converse of the channel coding theorem, that $n$ uses of a memoryless channel carry at most $nC$ bits: $I(X^n;Y^n) \le \sum_i I(X_i;Y_i) \le nC$.
>
> Dividing by $n$ gives $R(D) \le C$. So distortion $D$ is impossible when $C < R(D)$. The proof gives $C \ge R(D)$, with equality allowed. That is the precise meaning of "greater than" in the statement.

---

## Summary

**The problem.** A rate distortion code describes $n$ source symbols with $nR$ bits. $R(D)$ is the smallest rate at which the average distortion can be kept at or below $D$.

**The theorem.**

$$
R(D) = \min_{p(\hat{x}|x)\,:\; E\,d(X,\hat{X}) \le D} I(X;\hat{X}).
$$

Here $p(\hat{x}|x)$ is a table saying how often each source symbol is reconstructed as each $\hat{x}$. Its mutual information is its price in bits per symbol, and $R(D)$ is the price of the cheapest table with distortion at most $D$.

**How to calculate it.**

1. Read the distortion matrix. Entries equal to $\infty$ force $p(\hat{x}|x) = 0$. Rows with several zeros are ties. For each column count $n_0$, the number of zeros, and $n_1$, the number of ones.
2. Find the right end: $D_{\max} = \min_{\hat{x}}\sum_x p(x)d(x,\hat{x})$, and $R(D) = 0$ for $D \ge D_{\max}$.
3. Step 1, the floor: write $I(X;\hat{X}) = H(X) - H(X|\hat{X})$ and use $H(X|\hat{X}) \le H(\delta) + (1-\delta)\log n_0 + \delta\log n_1$. Check that the bound is increasing in $\delta$ before replacing $\delta$ by $D$.
4. Step 2, a pair that reaches it: choose $p(\hat{x})$ and a test channel $p(x|\hat{x})$ that give $X$ its distribution, have distortion $D$, and make every inequality an equality. This usually means: the error is independent of $\hat{X}$, and $X$ is uniform over its candidates.
5. Check the ends: the formula should give $R(0)$ at $D = 0$ and $0$ at $D = D_{\max}$.

**Closed forms.**

| Source and distortion | $R(D)$ | Range of $D$ |
|---|---|---|
| Bernoulli($p$), Hamming | $H(p) - H(D)$ | $0 \le D \le \min\{p, 1-p\}$ |
| Uniform on $m$ symbols, Hamming | $\log m - H(D) - D\log(m-1)$ | $0 \le D \le 1 - \tfrac1m$ |
| Fair coin, erasure distortion | $1 - D$ | $0 \le D \le 1$ |
| Gaussian $\mathcal{N}(0,\sigma^2)$, squared error | $\tfrac12\log\frac{\sigma^2}{D}$ | $0 \le D \le \sigma^2$ |
| Any source with variance $\sigma^2$, squared error | between $h(X) - \tfrac12\log(2\pi e D)$ and $\tfrac12\log\frac{\sigma^2}{D}$ | $0 \le D \le \sigma^2$ |
| Independent Gaussians, total squared error | $\sum_i \tfrac12\log\frac{\sigma_i^2}{D_i}$ with $D_i = \min\{\lambda, \sigma_i^2\}$ | $\sum_i D_i = D$ |

Beyond the stated range, $R(D) = 0$.

**Facts to remember.**

- $R(D)$ is nonincreasing and convex.
- $R(0) = H(X)$ when only $\hat{x} = x$ has zero distortion. With ties, $R(0)$ is smaller.
- Among sources with the same variance, the Gaussian is the hardest to describe.
- Any reconstruction within distortion $D$ of an i.i.d. source satisfies $I(X^n;\hat{X}^n) \ge nR(D)$.
- A source can be sent over a channel with distortion $D$ if $C > R(D)$, and cannot if $C < R(D)$.
