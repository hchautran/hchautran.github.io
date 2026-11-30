---
title: 5. Channel Capacity
description: How much information can be reliably sent through a noisy channel? The definition of channel capacity, examples (BSC, BEC, Z-channel, noisy typewriter), symmetric and additive-noise channels, joint typicality, the channel coding theorem and its converse, cascades and data processing, feedback, and source-channel separation.
date: 2026-11-19
lastmod: 2026-11-28
draft: false
tags:
  - information-theory
  - coding
  - channels
  - notes
---

What does it mean for A to communicate with B? A does something physical (puts a voltage on a wire, sends a radio wave, magnetizes a spot on a disk), and that act should leave B in a state that reflects what A intended. Every physical process of this kind is disturbed by noise that nobody controls. We say the communication has succeeded when **A and B agree on what was sent**.

Call what A puts into the channel the **input** and what B observes the **output**. The output is random, but its distribution depends on the input. The trouble is that two different inputs can produce the same output. When that happens, B cannot tell which of the two was sent. We say those inputs are **confusable**.

The way out is to stop using every possible input. We pick a subset of inputs that are so far apart that, with high probability, each output could have come from only one of them. Then B can work backwards from the output to the input with a negligible chance of error.

Restricting the inputs has a cost, because fewer usable inputs means fewer different messages. So the question of this note is: **how many inputs can we keep while still being able to tell them apart?** If we use the channel $n$ times, the answer turns out to grow exponentially with $n$, like $2^{nC}$. The exponent $C$ is the **channel capacity**. It is the number of bits that each use of the channel can reliably carry. The main result of the note is that $C$ can be computed from a simple formula involving mutual information.

This note follows Chapter 7 of Cover & Thomas, *Elements of Information Theory* (second edition), referred to below as "the book". It covers what Problem Set 4 and the practice Midterm 2 use: computing the capacity of a given channel, joint typicality, the channel coding theorem and its converse, cascades and processing of the output, and the results on feedback, noise with memory and source-channel separation. It leaves out Hamming codes and the design of practical codes (book Section 7.11), and it states the source-channel separation theorem without proof.

> [!tip] How to read this note
> Short calculations are shown in the text, because they are the quickest way to see where a formula comes from. Longer proofs are in collapsed boxes titled **Proof**. Before each of those, the text explains what the result says and why it is believable, so you can skip every box and still follow the note.

> [!note] What we use from earlier notes
> Every term below is used later. Each has a one-line reminder here and a full treatment in the linked note.
>
> - **Bits.** All logarithms are base 2, so information is measured in bits.
> - **Entropy** $H(X)$: the average uncertainty about $X$, in bits. A fair coin has $1$ bit. A variable with $k$ possible values has at most $\log k$ bits, reached when all values are equally likely (**uniform**). See [[entropy-relative-entropy-mutual-information|entropy and mutual information]].
> - **Binary entropy** $H(p)=-p\log p-(1-p)\log(1-p)$: the entropy of a coin that lands heads with probability $p$. It is $0$ at $p=0$ or $p=1$ and largest ($1$ bit) at $p=\tfrac12$.
> - **Conditional entropy** $H(Y|X)$: the uncertainty that remains about $Y$ once $X$ is known. It is an average over the values of $X$: $H(Y|X)=\sum_x p(x)\,H(Y|X=x)$.
> - **Mutual information** $I(X;Y)=H(Y)-H(Y|X)$: the number of bits that knowing one variable tells us about the other. It is $0$ when they are independent.
> - **Relative entropy** $D(p\|q)=\sum_y p(y)\log\frac{p(y)}{q(y)}$: how different the distribution $p$ is from $q$. It is never negative, and it is zero only when $p=q$.
> - **Typical sequences (the AEP).** A long sequence of $n$ independent draws of $X$ is almost certainly one of about $2^{nH(X)}$ "typical" sequences, all roughly equally likely. See [[asymptotic-equipartition-property|the asymptotic equipartition property]].
> - **Markov chain** $X \to Y \to Z$: $Z$ depends on $X$ only through $Y$. The **data processing inequality** then says $I(X;Z)\le I(X;Y)$: processing cannot create information. **Fano's inequality** says that if $X$ can be guessed from $Y$ with small error probability, then $H(X|Y)$ is small. See [[information-inequalities-data-processing-fano|inequalities, data processing and Fano]].
> - **Notation.** $X^n=(X_1,\ldots,X_n)$ is a block of $n$ symbols. *i.i.d.* means independent and identically distributed. Bernoulli($p$) is a bit that equals $1$ with probability $p$. $\oplus$ is addition modulo 2 (XOR), so $1\oplus 1=0$.

---

## 1. Channels and Their Capacity

### 1.1 The discrete memoryless channel

A **discrete channel** is described by three things:

- an input **alphabet** $\mathcal{X}$: the set of symbols we are allowed to send,
- an output alphabet $\mathcal{Y}$: the set of symbols that can be received,
- transition probabilities $p(y|x)$: the probability of observing $y$ at the output when we send $x$.

Sending one symbol is called one **channel use**. The transition probabilities are usually collected in a **transition matrix**, with one row for each input and one column for each output. The entry in row $x$ and column $y$ is $p(y|x)$, so every row sums to $1$. For example, a channel that carries bits and flips each one with probability $0.1$ has the matrix

$$
p(y|x) = \begin{pmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{pmatrix}
\qquad
\begin{aligned} &\text{row 1: we sent } 0 \\ &\text{row 2: we sent } 1 \end{aligned}
$$

The channel is **memoryless** if each output depends only on the input at that moment, and not on earlier inputs or outputs. The noise starts fresh on every use. When we send a block of $n$ symbols, the probabilities then simply multiply:

$$
p(y^n | x^n) = \prod_{i=1}^n p(y_i | x_i).
$$

A discrete memoryless channel is abbreviated **DMC**. Every channel in this note is a DMC.

### 1.2 The definition of capacity

The channel $p(y|x)$ is given to us. The one thing we choose is how often we send each input symbol. This choice is a probability distribution $p(x)$ on the input alphabet, called the **input distribution**. Once $p(x)$ is fixed, the pair $(X, Y)$ has a joint distribution $p(x)p(y|x)$, and we can compute the mutual information $I(X;Y)$: the number of bits that one output symbol tells us about one input symbol.

> **Definition.** The **information capacity** of a discrete memoryless channel is
>
> $$
> \boxed{C = \max_{p(x)} I(X; Y)}
> $$
>
> where the maximum is over all input distributions $p(x)$.

In words: try every way of using the input symbols, and keep the one that makes the output as informative as possible about the input.

This is a formula, and so far nothing more. What we actually care about is an engineering quantity: the highest **rate**, in message bits per channel use, at which information can be sent with an error probability as small as we like. That quantity is called the *operational* capacity, and it will be defined carefully in Section 6. Shannon's channel coding theorem (Section 8) says that the two are the same number. That is why the formula deserves the name capacity, and after Section 8 we stop distinguishing between the two.

### 1.3 How capacity is calculated

Almost every calculation in this note starts from the same way of writing mutual information:

$$
I(X;Y) = \underbrace{H(Y)}_{\text{all the randomness in the output}} - \underbrace{H(Y|X)}_{\text{the part caused by noise}}.
$$

The output is random for two reasons. Part of the randomness comes from our own choice of input, and part comes from the noise. $H(Y|X)$ is the randomness that is still there when the input is known, so it is the noise part. Subtracting it leaves the part that reflects the input. This gives a two-step recipe:

1. Compute $H(Y|X)$, the uncertainty that the noise adds.
2. Choose $p(x)$ to make $H(Y)$ as large as possible.

In the examples below, step 1 usually does not depend on $p(x)$ at all, so the whole problem reduces to step 2.

> [!tip] Source coding versus channel coding
> **Redundancy** means symbols that carry no new information because they can be predicted from the others. Data compression (source coding) *removes* redundancy to make the data as short as possible. Channel coding does the opposite: it *adds* redundancy in a controlled way so that the receiver can undo the errors of the channel. Section 12 shows that the two tasks can be handled separately.

---

## 2. Examples of Channel Capacity

The examples go from easy to hard. In the first three we can see the answer directly by counting how many inputs can be told apart, and then check that the formula agrees.

### 2.1 Noiseless binary channel

Suppose the output is an exact copy of the input, $Y = X$, and the input is a bit. Every bit we send arrives without error, so one error-free bit goes through per channel use. The capacity should be $1$ bit.

The formula agrees. There is no noise, so $H(Y|X)=0$ and $I(X;Y) = H(Y) = H(X)$. A bit has entropy at most $1$, so

$$
C = \max_{p(x)} H(X) = 1 \text{ bit},
$$

achieved by the **uniform input** $p(0) = p(1) = \tfrac{1}{2}$.

### 2.2 Noisy channel with nonoverlapping outputs

Now there are two inputs and four outputs. Input $0$ produces output $1$ or $2$ at random. Input $1$ produces output $3$ or $4$ at random.

![A channel with two inputs and four outputs. Input 0 leads to output 1 or 2, input 1 leads to output 3 or 4. The two groups of outputs do not overlap.](channel-nonoverlapping.svg)

This channel looks noisy, because the output is a random consequence of the input. But it is not really noisy. Outputs $1$ and $2$ can only come from input $0$, and outputs $3$ and $4$ only from input $1$, so the input can always be determined from the output. Every transmitted bit is recovered without error, and the capacity is again **1 bit** per use. (The formula gives the same value, with the uniform input.)

The lesson is that randomness in the output does not hurt by itself. What hurts is **overlap**: different inputs that can lead to the same output.

### 2.3 Noisy typewriter

A typewriter has 26 keys. When a key is pressed, the machine prints either that letter or the next letter in the alphabet, each with probability $\tfrac12$. Z wraps around to A.

![Noisy typewriter channel: each input letter is printed correctly or shifted to the next letter, each with probability one half.](channel-noisy-typewriter.svg)

Here there is real overlap. A printed B could have come from key A or from key B. But suppose we agree to use only every other key: A, C, E, and so on. Key A prints A or B. Key C prints C or D. The sets of possible outputs no longer overlap, so the receiver always knows which key was pressed.

![Zero-error code for the noisy typewriter: only the keys A, C, E are used. A prints A or B, C prints C or D, E prints E or F, so the groups of possible outputs never overlap.](channel-typewriter-code.svg)

That leaves 13 keys that can be told apart perfectly. Choosing one of 13 keys conveys $\log 13 \approx 3.70$ bits, with no errors at all. By restricting the inputs, we turned the noisy typewriter into a channel with nonoverlapping outputs, like the one in Section 2.2.

The formula gives the same number. Follow the recipe:

1. Whatever key is pressed, the printed letter is one of two letters with equal probability. So $H(Y|X) = 1$ bit, for any $p(x)$.
2. The output is one of 26 letters, so $H(Y) \le \log 26$. A uniform input makes the output uniform, which reaches $\log 26$.

$$
C = \max_{p(x)} \bigl[H(Y) - H(Y|X)\bigr] = \log 26 - 1 = \log 13 .
$$

This example is the model for the whole chapter. Section 5 will argue that when a channel is used many times in a row, **every channel behaves like a noisy typewriter**: it has a subset of input sequences whose possible outputs barely overlap.

> [!exercise] HW4 Problem 3: Noisy typewriter (book Problem 7.6)
> Consider a 26-key typewriter.
>
> **(a)** If pushing a key always prints the associated letter, what is the capacity $C$ in bits?
>
> **(b)** Now suppose that pushing a key prints that letter or the next one, with equal probability. Thus A prints A or B, ..., and Z prints Z or A. What is the capacity?
>
> **(c)** What is the highest-rate code with block length one that achieves zero probability of error for the channel in part (b)?

> [!note]- Solution to Problem 3
> **(a)** The channel is noiseless with 26 symbols: $H(Y|X) = 0$, so $C = \max H(X) = \log 26 \approx 4.70$ bits, with a uniform input.
>
> **(b)** Each key creates one bit of uncertainty, so $H(Y|X) = 1$ for any input distribution. A uniform input makes the printed letter uniform over 26 letters, so $\max H(Y) = \log 26$. Hence $C = \log 26 - 1 = \log 13 \approx 3.70$ bits.
>
> **(c)** Use every other letter: A, C, E, ..., Y. These 13 keys have non-overlapping outputs, so there are 13 codewords with zero error and rate $\log 13$ bits. No zero-error code of block length one can do better: any 14 keys must include two neighbours, whose outputs overlap. The rate also equals the capacity from (b), so nothing better is possible at any block length.

### 2.4 Binary symmetric channel (BSC)

The input and output are bits, and each bit is flipped with probability $p$, independently of the others. This is the simplest model of a channel with errors, and it already contains most of the difficulty of the general problem.

![Binary symmetric channel: input 0 or 1 passes through correctly with probability 1-p, or flips to the other value with probability p.](channel-bsc.svg)

The typewriter trick does not work here. Both inputs can produce both outputs, so with a single use the inputs always overlap. Worse, when an error happens, a $0$ simply arrives as a $1$. Nothing in the received bits shows *where* the errors are, so in a sense every received bit is unreliable. It is not at all obvious that such a channel can carry information reliably. We will see later that it can. For now we just compute the formula:

$$
\begin{aligned}
I(X;Y) &= H(Y) - H(Y|X) \\
&= H(Y) - \sum_x p(x)\, H(Y|X=x) \\
&= H(Y) - \sum_x p(x)\, H(p) \\
&= H(Y) - H(p) \\
&\le 1 - H(p).
\end{aligned}
$$

The third line holds because, whichever bit we send, the output is "the same bit" with probability $1-p$ and "the other bit" with probability $p$. That is a coin with bias $p$, which has entropy $H(p)$. The last line holds because $Y$ is a single bit, so $H(Y)\le 1$. A uniform input makes the output uniform and gives equality. Therefore

$$
\boxed{C_{\text{BSC}} = 1 - H(p) \text{ bits}}
$$

**What it means.** Without noise, a binary symbol carries $1$ bit. For each symbol the noise makes a decision, flip or do not flip, and that decision has $H(p)$ bits of uncertainty. The capacity is what remains:

$$
\underbrace{1}_{\text{what a binary symbol can carry}} - \underbrace{H(p)}_{\text{what the noise scrambles}} .
$$

Here is another way to see the same thing. If a helper wanted to tell the receiver exactly which bits were flipped, the helper would need about $H(p)$ bits per symbol to describe the flips. That is the amount of information the noise takes away.

![Capacity of the binary symmetric channel as a function of the flip probability p. The curve equals 1 at p = 0 and p = 1, and drops to 0 at p = 1/2.](channel-bsc-capacity-curve.svg)

| Flip probability | Capacity | Why |
|---|---|---|
| $p = 0$ | $1$ bit | No noise. |
| $p = 0.1$ | $\approx 0.53$ bits | A little more than half of each symbol survives. |
| $p = \tfrac12$ | $0$ bits | The output is a fair coin, independent of the input. |
| $p = 1$ | $1$ bit | Every bit is flipped, so the receiver flips it back. |

The last row is worth remembering. A channel that is *always* wrong is as good as one that is always right. What hurts is not being wrong but being unpredictable.

### 2.5 Binary erasure channel (BEC)

In the erasure channel, bits are lost instead of corrupted. Each bit either arrives intact, or with probability $\alpha$ it is **erased** and the receiver sees a special symbol $e$ in its place. The channel has two inputs and three outputs. A bit that arrives is never wrong, and the receiver knows exactly which positions were erased.

![Binary erasure channel: each input bit passes through with probability 1-alpha or is replaced by an erasure symbol e with probability alpha.](channel-bec.svg)

Follow the recipe. Given the input, the only uncertainty in the output is "erased or not", so $H(Y|X) = H(\alpha)$ for any $p(x)$, and

$$
C = \max_{p(x)} \bigl[H(Y) - H(\alpha)\bigr].
$$

Now we need the largest possible $H(Y)$. Since $Y$ has three values, a first guess is $\log 3$. But no input distribution can achieve that, because we have no control over how often $e$ appears: it appears a fraction $\alpha$ of the time whatever we do. So we compute $H(Y)$ honestly. Let $\pi = \Pr(X = 1)$, and describe $Y$ in two stages. First, was the symbol erased? That is a coin with bias $\alpha$, costing $H(\alpha)$ bits. Second, if it was not erased, which happens with probability $1-\alpha$, which bit was it? That costs $H(\pi)$ bits. So

$$
H(Y) = H(\alpha) + (1-\alpha)\,H(\pi),
$$

and

$$
C = \max_{\pi}\, \bigl[H(\alpha) + (1-\alpha)H(\pi) - H(\alpha)\bigr] = \max_\pi\, (1-\alpha)H(\pi) = 1-\alpha,
$$

where the maximum is reached at $\pi = \tfrac12$.

$$
\boxed{C_{\text{BEC}} = 1 - \alpha \text{ bits}}
$$

**What it means.** A fraction $\alpha$ of the bits is lost, so we can recover at most a fraction $1-\alpha$ of them. The capacity cannot be more than $1-\alpha$. The result says this obvious upper limit can actually be *reached*. That is not obvious, because the sender does not know in advance which bits will be lost, and so cannot simply put the message into the positions that survive. That it can be done is a consequence of the channel coding theorem.

There is one situation in which reaching $1-\alpha$ is easy. Suppose the receiver can tell the sender what arrived. This is called **feedback**. Then the sender just repeats each erased bit until it gets through. Each bit gets through with probability $1-\alpha$, so the rate is $1-\alpha$. Section 11 shows that feedback never allows more than this: for a discrete memoryless channel, feedback does not increase capacity.

> [!note] Knowing where the damage is
> Compare the two channels when 10% of the symbols are damaged. The erasure channel with $\alpha = 0.1$ has $C = 0.9$. The symmetric channel with $p = 0.1$ has $C \approx 0.53$. Losing a bit costs far less than flipping it, because an erasure tells the receiver *where* the damage is. On the BSC the receiver has to work that out, and that costs information.

### 2.6 The Z-channel: when the uniform input is not best

In every example so far, the uniform input was the best one. That happened because those channels treat all inputs alike. It is not a general rule. In the Z-channel (Problem 7.8 in the book), input $0$ is always received correctly, while input $1$ is received as $0$ or $1$ with probability $\tfrac12$ each. Its transition matrix (row 1 for input $0$, row 2 for input $1$) is

$$
p(y|x) = \begin{pmatrix} 1 & 0 \\ 1/2 & 1/2 \end{pmatrix}.
$$

![Z-channel: input 0 always maps to output 0, input 1 maps to output 0 or 1 each with probability one half.](channel-z-channel.svg)

> [!exercise] HW4 Problem 4: The Z-channel (book Problem 7.8)
> The Z-channel has binary input and output alphabets and transition probabilities $p(y|x)$ given by the matrix
>
> $$
> Q = \begin{pmatrix} 1 & 0 \\ 1/2 & 1/2 \end{pmatrix}, \qquad x, y \in \{0, 1\}.
> $$
>
> Find the capacity of the Z-channel and the maximizing input probability distribution.

> [!note]- Solution to Problem 4
> Let $\pi = \Pr(X=1)$ and follow the recipe.
>
> 1. *Noise.* Input $0$ produces no uncertainty. Input $1$ produces one full bit of uncertainty. So $H(Y|X) = (1-\pi)\cdot 0 + \pi \cdot 1 = \pi$.
> 2. *Output.* $\Pr(Y=1) = \pi/2$, so $H(Y) = H(\pi/2)$.
>
> $$
> I(X;Y) = H(\pi/2) - \pi.
> $$
>
> Set the derivative to zero, using $H'(q) = \log\frac{1-q}{q}$:
>
> $$
> \frac12\log\frac{1-\pi/2}{\pi/2} - 1 = 0 \quad\Longrightarrow\quad \frac{1-\pi/2}{\pi/2} = 4 \quad\Longrightarrow\quad \pi^* = \frac25 .
> $$
>
> The maximizing input distribution is $\Pr(X=0) = \tfrac35$, $\Pr(X=1) = \tfrac25$, and
>
> $$
> C = H(1/5) - \tfrac25 = \log 5 - 2 \approx 0.322 \text{ bits}.
> $$

The capacity is $\log 5 - 2 \approx 0.322$ bits, reached when $1$ is sent with probability $\pi = \tfrac25$. Notice what is different from the earlier examples: here the noise term $H(Y|X) = \pi$ depends on the input distribution, because only input $1$ is noisy. Sending $1$ more often makes the output more varied, but it also adds more noise. The best choice balances the two. The curve below shows $I(X;Y)$ for every $\pi$.

![Mutual information of the Z-channel as a function of the probability of sending 1. The curve peaks at 0.4 with value about 0.322 bits; the uniform input at 0.5 gives about 0.311 bits.](channel-z-mutual-information.svg)

The best input uses the noisy symbol $1$ only $40\%$ of the time. A uniform input would give $H(1/4)-\tfrac12\approx 0.311$ bits, slightly less. When one input is noisier than the others, it pays to use it less often.

The next problem is the same channel with a general probability $\alpha$ that a $1$ gets through, followed by a version in which the receiver can also see the noise.

> [!exercise] HW4 Problem 6: Binary multiplier channel (book Problem 7.23)
> **(a)** Consider the channel $Y = XZ$, where $X$ and $Z$ are independent binary random variables that take on values $0$ and $1$. $Z$ is Bernoulli($\alpha$), that is, $\Pr(Z = 1) = \alpha$. Find the capacity of this channel and the maximizing distribution on $X$.
>
> **(b)** Now suppose that the receiver can observe $Z$ as well as $Y$. What is the capacity?

> [!note]- Solution to Problem 6
> **(a)** If $X=0$ then $Y=0$. If $X=1$ then $Y = Z$. This is a Z-channel in which input $1$ gets through with probability $\alpha$. Let $\pi = \Pr(X=1)$.
>
> - *Noise.* $H(Y|X) = \pi H(\alpha)$.
> - *Output.* $\Pr(Y=1) = \alpha\pi$, so $H(Y) = H(\alpha\pi)$.
>
> $$
> I(X;Y) = H(\alpha\pi) - \pi H(\alpha).
> $$
>
> Setting the derivative to zero gives $\log\frac{1-\alpha\pi}{\alpha\pi} = \frac{H(\alpha)}{\alpha}$. Solving for $\pi$, the maximizing distribution is
>
> $$
> \Pr(X=1) = \pi^* = \frac{1}{\alpha\bigl(1 + 2^{H(\alpha)/\alpha}\bigr)},
> $$
>
> and substituting back,
>
> $$
> C = \log\Bigl(1 + 2^{-H(\alpha)/\alpha}\Bigr).
> $$
>
> *Check.* For $\alpha = \tfrac12$ this gives $\pi^* = \tfrac25$ and $C = \log(1+\tfrac14) = \log 5 - 2$, matching the Z-channel above.
>
> **(b)** Now the receiver knows $Z$. When $Z = 0$, $Y=0$ whatever was sent, and nothing gets through. When $Z = 1$, $Y = X$ exactly. So
>
> $$
> I(X;Y,Z) = I(X;Y|Z) = \alpha H(X) \le \alpha,
> $$
>
> and $C = \alpha$ with a uniform input. With $Z$ visible, the channel behaves like an erasure channel with erasure probability $1-\alpha$.

---

## 3. Symmetric Channels

The BSC and the noisy typewriter were easy for the same two reasons. Step 1 of the recipe was easy because every input suffers the same noise. Step 2 was easy because a uniform input produced a uniform output. Whenever both of these hold, the capacity can be read directly off the transition matrix.

### 3.1 Reading the capacity off the matrix

Consider the channel with transition matrix

$$
p(y|x) = \begin{pmatrix} 0.3 & 0.2 & 0.5 \\ 0.5 & 0.3 & 0.2 \\ 0.2 & 0.5 & 0.3 \end{pmatrix}.
$$

Every row contains the numbers $0.3, 0.2, 0.5$ in some order, and so does every column. A **permutation** of a list is the same numbers in a different order, so in this matrix the rows are permutations of each other, and so are the columns.

Let $\mathbf{r}$ be one row of the matrix. The same steps as for the BSC give

$$
\begin{aligned}
I(X;Y) &= H(Y) - H(Y|X) \\
&= H(Y) - H(\mathbf{r}) \\
&\le \log|\mathcal{Y}| - H(\mathbf{r}).
\end{aligned}
$$

The second line holds because, given any input $x$, the output has the distribution in row $x$, and all rows have the same entropy $H(\mathbf{r})$. The third line holds because an output with $|\mathcal{Y}|$ values has entropy at most $\log|\mathcal{Y}|$, with equality when the output is uniform. And the uniform input does make the output uniform:

$$
p(y) = \sum_x p(x)\,p(y|x) = \frac{1}{|\mathcal{X}|}\sum_x p(y|x),
$$

which is $\frac{1}{|\mathcal{X}|}$ times the sum of column $y$. All columns have the same sum, so $p(y)$ is the same for every $y$.

So this channel has capacity $C = \log 3 - H(0.5, 0.3, 0.2) \approx 0.10$ bits, achieved by the uniform input.

Look at what the calculation used: the rows are permutations of each other, and the column **sums** are equal. It did not need the columns to be permutations of each other. This leads to two definitions.

> **Definition.** A channel is **symmetric** if the rows of its transition matrix are permutations of each other and the columns are permutations of each other. It is **weakly symmetric** if the rows are permutations of each other and all the column sums $\sum_x p(y|x)$ are equal.

Every symmetric channel is weakly symmetric. The channel

$$
p(y|x) = \begin{pmatrix} 1/3 & 1/6 & 1/2 \\ 1/3 & 1/2 & 1/6 \end{pmatrix}
$$

is weakly symmetric (each column sums to $\tfrac23$) but not symmetric.

> **Theorem.** For a weakly symmetric channel,
>
> $$
> \boxed{C = \log|\mathcal{Y}| - H(\text{row of the transition matrix})}
> $$
>
> and the uniform input achieves it.

**What it means.** In a weakly symmetric channel every input suffers exactly the same amount of noise, so there is no reason to prefer one input over another, and we use them all equally. The formula is the same subtraction as for the BSC:

$$
\underbrace{\log|\mathcal{Y}|}_{\text{the most the output can carry}} - \underbrace{H(\mathbf{r})}_{\text{what the noise scrambles}} .
$$

No optimization is needed. The noise cost is the entropy of one row.

| Channel | Row $\mathbf{r}$ | Capacity |
|---|---|---|
| The $3\times 3$ matrix above | $(0.3, 0.2, 0.5)$ | $\log 3 - H(0.3, 0.2, 0.5) \approx 0.10$ bits |
| The $2\times 3$ matrix above | $(\tfrac13, \tfrac16, \tfrac12)$ | $\log 3 - H(\tfrac13, \tfrac16, \tfrac12) \approx 0.13$ bits |
| BSC | $(1-p,\ p)$ | $1 - H(p)$ |
| Noisy typewriter | $(\tfrac12, \tfrac12, 0, \ldots, 0)$ | $\log 26 - 1$ |
| Additive noise, $Y = X + Z \bmod m$ (Section 3.3) | distribution of $Z$ | $\log m - H(Z)$ |

The BEC and the Z-channel are not weakly symmetric, which is why each needed its own calculation.

> [!exercise] HW4 Problem 1: Channel capacity (book Problem 7.18)
> Calculate the capacity of the following channels with probability transition matrices.
>
> **(a)** $\mathcal{X} = \mathcal{Y} = \{0, 1, 2\}$
>
> $$
> p(y|x) = \begin{pmatrix} 1/3 & 1/3 & 1/3 \\ 1/3 & 1/3 & 1/3 \\ 1/3 & 1/3 & 1/3 \end{pmatrix}
> $$
>
> **(b)** $\mathcal{X} = \mathcal{Y} = \{0, 1, 2\}$
>
> $$
> p(y|x) = \begin{pmatrix} 1/2 & 1/2 & 0 \\ 0 & 1/2 & 1/2 \\ 1/2 & 0 & 1/2 \end{pmatrix}
> $$
>
> **(c)** $\mathcal{X} = \mathcal{Y} = \{0, 1, 2, 3\}$
>
> $$
> p(y|x) = \begin{pmatrix} p & 1-p & 0 & 0 \\ 1-p & p & 0 & 0 \\ 0 & 0 & q & 1-q \\ 0 & 0 & 1-q & q \end{pmatrix}
> $$

> [!note]- Solution to Problem 1(a)
> The channel is symmetric with $\mathbf{r}=(\tfrac13,\tfrac13,\tfrac13)$, so $C = \log 3 - \log 3 = 0$.
>
> This makes sense: all rows are identical, so the output has the same distribution whatever we send. Every input is confused with every other input, and the channel is useless.

> [!note]- Solution to Problem 1(b)
> Every row and every column is a permutation of $(\tfrac12, \tfrac12, 0)$, so the channel is symmetric and
>
> $$
> C = \log 3 - H(\tfrac12,\tfrac12,0) = \log 3 - 1 \approx 0.585 \text{ bits},
> $$
>
> achieved by the uniform input. This is a noisy typewriter with three keys.

> [!note]- Solution to Problem 1(c)
> The matrix has two blocks. Inputs $\{0,1\}$ form a binary symmetric channel, and so do inputs $\{2,3\}$. Since $H(p) = H(1-p)$, their capacities are $C_1 = 1-H(p)$ and $C_2 = 1-H(q)$. Outputs from different blocks never mix, so the receiver always knows **which block** was used. That choice carries information too.
>
> Let $\pi$ be the probability of using block 1. The information splits into "which block" plus "what was sent inside the block":
>
> $$
> I(X;Y) = H(\pi) + \pi\, I_1 + (1-\pi)\, I_2 \le H(\pi) + \pi C_1 + (1-\pi) C_2,
> $$
>
> with equality when the input is uniform inside each block.
>
> Setting the derivative in $\pi$ to zero gives $\log\frac{1-\pi}{\pi} = C_2 - C_1$, so $\pi^* = \dfrac{2^{C_1}}{2^{C_1}+2^{C_2}}$ and
>
> $$
> C = \log\bigl(2^{C_1} + 2^{C_2}\bigr) = \log\bigl(2^{1-H(p)} + 2^{1-H(q)}\bigr).
> $$
>
> *Checks.* If $p=q=1$, then $C=\log 4 = 2$ bits (a noiseless four-symbol channel). If $p=q=\tfrac12$, then $C = \log 2 = 1$ bit: the bits inside each block are destroyed, but the choice of block still gets through. Note that $C$ is larger than $\max\{C_1, C_2\}$.

### 3.2 Sum of channels

Part (c) of the problem is an instance of a general fact. Suppose a channel is made of two separate channels, with capacities $C_1$ and $C_2$, whose input alphabets do not overlap and whose output alphabets do not overlap. On each use the sender picks one of the two and sends a symbol through it. The transition matrix then has two blocks, as in part (c), and the same calculation gives

$$
\boxed{2^{C} = 2^{C_1} + 2^{C_2}}
$$

with the first channel used a fraction $\frac{2^{C_1}}{2^{C_1}+2^{C_2}}$ of the time.

**What it means.** $2^C$ is the number of inputs that one use of a channel can effectively tell apart. The receiver always knows which of the two channels was used, so their distinguishable inputs never get mixed up and the two counts simply add. The capacity is larger than both $C_1$ and $C_2$, because the choice of channel carries information too. For example, two noiseless binary channels side by side give $2 + 2 = 4$ inputs, which is $2$ bits.

### 3.3 Additive noise modulo $m$

One family of symmetric channels appears so often that it deserves its own formula. The input $X$ and the noise $Z$ take values in $\{0, 1, \ldots, m-1\}$, the noise is independent of the input, and the output is

$$
Y = X + Z \pmod m .
$$

Addition "mod $m$" wraps around like a clock: after $m-1$ comes $0$. Follow the recipe.

1. *Noise.* Once $X$ is known, the only thing unknown about $Y$ is $Z$. So $H(Y|X) = H(Z)$, for any $p(x)$.
2. *Output.* $Y$ has $m$ values, so $H(Y) \le \log m$. A uniform input makes the output uniform, because a uniform number plus an independent shift, taken mod $m$, is still uniform.

$$
\boxed{C = \log m - H(Z)}
$$

and the uniform input achieves it. In the transition matrix, row $x$ is the distribution of $Z$ shifted cyclically by $x$ places, so the rows are permutations of each other, and so are the columns. This is the symmetric-channel formula with $H(\mathbf{r}) = H(Z)$.

**What it means.** The output can carry $\log m$ bits, and the noise takes away its own entropy, whatever its shape. The BSC is the case $m = 2$ with $Z \sim$ Bernoulli($p$). The noisy typewriter is the case $m = 26$, where $Z$ is $0$ or $1$ with probability $\tfrac12$ each.

The practice midterm problem below is of this kind. It also asks for the input that maximizes a different quantity, $H(X,Y)$. The method for such questions is always the same: expand the quantity with the chain rule and see which terms the input distribution can change.

> [!exercise] Practice Midterm 2, Problem 1: Noisy clock (12 points)
> Consider the channel $Y = X + Z \pmod{12}$, where $X \in \{0, 1, 2, \ldots, 11\}$, and $Z$ is uniformly distributed on $\{-1, 0, 1\}$ independently of $X$. Note that $Y \in \{0, 1, 2, \ldots, 11\}$ also.
>
> **(a)** Find $H(Y|X)$.
>
> **(b)** Find the input distribution $p(x)$ that maximizes $H(X,Y)$, and give the resulting value of $H(X,Y)$.
>
> **(c)** Find the input distribution $p(x)$ that maximizes $I(X;Y)$, and find the capacity of the channel.

> [!note]- Solution to Practice Midterm 2, Problem 1
> Think of a clock with 12 hours. The channel moves the hand one hour back, leaves it, or moves it one hour forward, each with probability $\tfrac13$.
>
> **(a)** Given $X = x$, the output is one of the three hours $x-1$, $x$, $x+1$, each with probability $\tfrac13$. So $H(Y \mid X = x) = \log 3$ for every $x$, and
>
> $$
> H(Y|X) = \log 3 \approx 1.585 \text{ bits},
> $$
>
> whatever the input distribution is.
>
> **(b)** By the chain rule,
>
> $$
> H(X,Y) = H(X) + H(Y|X) = H(X) + \log 3 .
> $$
>
> The second term does not depend on $p(x)$, so we maximize $H(X)$. That is done by the uniform distribution, $p(x) = \tfrac1{12}$ for every $x$, and only by it. The value is
>
> $$
> H(X,Y) = \log 12 + \log 3 = \log 36 \approx 5.17 \text{ bits}.
> $$
>
> **(c)** This is additive noise modulo $12$ (Section 3.3):
>
> $$
> I(X;Y) = H(Y) - H(Y|X) = H(Y) - \log 3 \le \log 12 - \log 3 = \log 4 = 2 \text{ bits}.
> $$
>
> Equality needs $Y$ to be uniform, and the uniform input $p(x) = \tfrac1{12}$ makes it uniform. So
>
> $$
> C = 2 \text{ bits per use},
> $$
>
> achieved by the uniform input.
>
> *A remark.* The uniform input is not the only one that works. Use only the four hours $\{0, 3, 6, 9\}$, each with probability $\tfrac14$. Their sets of possible outputs are $\{11,0,1\}$, $\{2,3,4\}$, $\{5,6,7\}$ and $\{8,9,10\}$, which do not overlap and together cover the clock, so $Y$ is again uniform and $I(X;Y) = 2$ bits. The receiver can then tell which hour was sent with no error at all. This is the noisy typewriter idea of Section 2.3: $\log 4 = 2$ bits per use with zero error. In part (b), by contrast, the uniform input is the only maximizer, because $H(X) = \log 12$ only for the uniform distribution.

---

## 4. Properties of Channel Capacity

### 4.1 General facts

A few general facts follow directly from the definition $C = \max_{p(x)} I(X;Y)$.

1. $C \ge 0$, because mutual information is never negative.
2. $C \le \log|\mathcal{X}|$, because $I(X;Y) \le H(X) \le \log|\mathcal{X}|$. A channel with binary input can never carry more than $1$ bit per use.
3. $C \le \log|\mathcal{Y}|$, for the same reason applied to $Y$.
4. $I(X;Y)$ is a continuous function of $p(x)$.
5. $I(X;Y)$ is a **concave** function of $p(x)$. Concave means shaped like a single hill, with no separate smaller peaks.

Properties 4 and 5 are what make capacity computable. Together with the bounds in 2 and 3, they guarantee that the maximum exists and is finite. And because the function is a single hill, any local maximum is the global maximum. So when we set a derivative to zero, as in the Z-channel, the point we find is the true maximum.

In general there is no closed formula for $C$. It is computed numerically, for example by gradient search or by the Blahut-Arimoto algorithm, an iterative method designed for this problem. The channels in this note are special: symmetry or a small number of parameters lets us solve them by hand.

### 4.2 Checking that an input distribution is optimal

Because $I(X;Y)$ is concave in $p(x)$, there is a simple test for whether a given input distribution is the best one. Write $p^*(y) = \sum_x p^*(x)\,p(y|x)$ for the output distribution that $p^*(x)$ produces.

> **Theorem (optimality condition).** An input distribution $p^*(x)$ achieves capacity if and only if there is a number $C$ such that
>
> $$
> D\bigl(p(y|x)\,\|\,p^*(y)\bigr) \;\begin{cases} = C & \text{for every } x \text{ with } p^*(x) > 0, \\ \le C & \text{for every } x \text{ with } p^*(x) = 0. \end{cases}
> $$
>
> The number $C$ is then the capacity.

**What it means.** The relative entropy $D\bigl(p(y|x)\,\|\,p(y)\bigr)$ measures how much the outputs produced by input $x$ stand out from the overall mix of outputs. It is the number of bits the receiver gains when $x$ is sent. Mutual information is the average of these gains,

$$
I(X;Y) = \sum_x p(x)\, D\bigl(p(y|x)\,\|\,p(y)\bigr).
$$

At the best input distribution, every input that is used is equally informative. If one input were more informative than the others, we would gain by using it more often. An input that is not used must be no more informative than the ones that are. These are the Kuhn-Tucker (KKT) conditions for maximizing a concave function over probability distributions.

The condition is used to *check* an answer, not to find one. Take the Z-channel of Section 2.6 with $\Pr(X=1) = \tfrac25$. The output distribution is $p^*(0) = \tfrac45$, $p^*(1) = \tfrac15$.

- Input $0$ always gives output $0$: $\;D = 1\cdot\log\frac{1}{4/5} = \log\tfrac54$.
- Input $1$ gives $0$ or $1$ with probability $\tfrac12$ each: $\;D = \tfrac12\log\frac{1/2}{4/5} + \tfrac12\log\frac{1/2}{1/5} = \tfrac12\log\tfrac{25}{16} = \log\tfrac54$.

Both equal $\log\tfrac54 = \log 5 - 2 \approx 0.322$ bits, so $\pi = \tfrac25$ is optimal and that number is the capacity. For a symmetric channel with the uniform input, all the relative entropies are equal by symmetry, which is another way to see that the uniform input is optimal.

---

## 5. Preview of the Channel Coding Theorem

So far $C$ is the answer to an optimization problem. Before proving anything, this section gives the intuitive reason why about $C$ bits per use can actually be sent. The idea is the one promised in Section 2.3: **for long blocks, every channel looks like the noisy typewriter.** It has a subset of input sequences whose possible outputs are essentially disjoint.

![Jointly typical decoding: each codeword X^n maps to about 2^nH(Y|X) possible output sequences. The total number of typical Y sequences is 2^nH(Y), giving room for about 2^nI(X;Y) distinguishable codewords.](channel-jointly-typical.svg)

Fix an input distribution $p(x)$ and use the channel $n$ times, with $n$ large. The argument is a count with three steps.

**Step 1: each input sequence produces a cloud of outputs.** Send a typical input sequence $x^n$. The noise makes the exact output unpredictable. But by the AEP, the output almost surely falls in a set of about $2^{nH(Y|X)}$ sequences, all roughly equally likely. Think of this set as a **cloud** around the input sequence.

- On the typewriter with $n=1$, the cloud of key A is $\{A, B\}$, of size $2 = 2^{H(Y|X)}$.
- On a BSC, the output differs from the input in about $np$ positions. The number of ways to choose those positions is about $2^{nH(p)}$, and $H(p)$ is exactly $H(Y|X)$ for this channel.

**Step 2: the outputs we ever see form a larger set.** Over all inputs, the output sequence is almost surely one of about $2^{nH(Y)}$ typical output sequences.

**Step 3: count how many clouds fit.** To decode without confusion, no two input sequences that we use may produce the same output. So their clouds must not overlap. The set of $2^{nH(Y)}$ typical outputs has to be divided into disjoint clouds of size $2^{nH(Y|X)}$. The number of clouds that fit is at most

$$
\frac{2^{nH(Y)}}{2^{nH(Y|X)}} = 2^{n[H(Y)-H(Y|X)]} = 2^{nI(X;Y)}.
$$

So we can send at most about $2^{nI(X;Y)}$ distinguishable sequences of length $n$. Choosing one of them conveys $nI(X;Y)$ bits in $n$ uses, which is $I(X;Y)$ bits per use. With the best input distribution, that is $C$ bits per use.

For the noisy typewriter with $n=1$ this count is exact: 26 outputs, clouds of size 2, hence 13 distinguishable inputs.

This argument shows only an upper limit: no more than $2^{nI}$ clouds can fit. It does not show that we can actually find that many input sequences with disjoint clouds. The channel coding theorem (Section 8) makes a stronger version of this argument precise and shows that the limit can be reached, with an error probability as small as we like. For that we first need precise definitions.

---

## 6. Definitions: Codes, Rate and Error

### 6.1 The communication system

![A communication system: message W goes through an encoder to produce X^n, passes through a noisy channel p(y|x), and the decoder estimates the message from Y^n.](channel-comm-system.svg)

Reading the picture from left to right:

1. A **message** $W$ is drawn from the index set $\{1, 2, \ldots, M\}$. There are $M$ possible messages.
2. The **encoder** turns message $w$ into a sequence of $n$ channel inputs, the **codeword** $x^n(w)$. The number $n$ is the **block length**. The list of all $M$ codewords, $x^n(1), \ldots, x^n(M)$, is the **codebook**. Sender and receiver both know it.
3. The **channel** corrupts the codeword. The receiver sees a random sequence $Y^n$, distributed as $p(y^n|x^n)$.
4. The **decoder** guesses the message using a fixed rule, $\hat{W} = g(Y^n)$.

The receiver makes an **error** if $\hat{W} \neq W$.

> **Definition.** An $(M, n)$ **code** for a channel consists of an index set $\{1, \ldots, M\}$, an encoding function that assigns a codeword $x^n(w)$ to each index, and a decoding function $g$ that assigns a guess to every possible received sequence.

In the language of the introduction, the codebook *is* the nonconfusable subset of inputs. Out of all $|\mathcal{X}|^n$ possible input sequences we use only $M$, chosen so that the channel rarely turns one into something that looks like another.

### 6.2 Probability of error

There are three ways to measure how often a code fails, and all three appear later.

- The **conditional probability of error** for message $i$ is the chance of a wrong guess when $i$ was sent:

  $$
  \lambda_i = \Pr\bigl(g(Y^n) \ne i \mid X^n = x^n(i)\bigr).
  $$

- The **maximal probability of error** is the worst case over messages:

  $$
  \lambda^{(n)} = \max_{i} \lambda_i .
  $$

- The **average probability of error** is the plain average over messages:

  $$
  P_e^{(n)} = \frac1M \sum_{i=1}^M \lambda_i .
  $$

If the message $W$ is chosen uniformly, then $P_e^{(n)}$ is exactly $\Pr(\hat W \ne W)$. An average is never larger than a maximum, so $P_e^{(n)} \le \lambda^{(n)}$.

The maximal error is the stronger guarantee: it says that *every* message is protected, not just most of them. One might expect the two measures to behave very differently. Section 8 shows they do not: a code with small average error can be turned into a code with small maximal error at essentially the same rate.

### 6.3 Rate and achievability

> **Definition.** The **rate** of an $(M, n)$ code is
>
> $$
> R = \frac{\log M}{n}\quad\text{bits per channel use}.
> $$

Choosing one of $M$ messages conveys $\log M$ bits. The code spends $n$ channel uses to deliver them. So the rate is the number of message bits delivered per symbol sent through the channel. It says how much of what we send is message and how much is protection. It is not measured in seconds.

**Example: repetition.** Take the BSC with flip probability $p = 0.1$. To protect one message bit, send it three times and let the receiver take a majority vote. This is a $(2, 3)$ code: $M = 2$ messages, codewords $000$ and $111$, block length $n = 3$. Its rate is $\frac{\log 2}{3} = \frac13$. The vote is wrong only when two or three of the copies are flipped, which has probability $3p^2(1-p) + p^3 = 0.028$. That is better than the $0.1$ we get without coding. Repeating five times lowers the error to about $0.0086$ and the rate to $\tfrac15$.

| Scheme | Messages $M$ | Block length $n$ | Rate $R$ |
|---|---|---|---|
| Send one raw bit | $2$ | $1$ | $1$ |
| Repeat a bit 3 times | $2$ | $3$ | $\tfrac13 \approx 0.33$ |
| Repeat a bit 5 times | $2$ | $5$ | $\tfrac15 = 0.2$ |

Turning the formula around, a code of rate $R$ and block length $n$ has $M=2^{nR}$ codewords. We call it a $(2^{nR}, n)$ code. (When $2^{nR}$ is not a whole number, round it up.) This is the most useful way to think about rate: **the number of messages grows exponentially with the block length, and the rate is the exponent.** This matches the count of Section 5, where the number of distinguishable sequences was $2^{nI(X;Y)}$.

> **Definition.** A rate $R$ is **achievable** if there is a sequence of $(2^{nR}, n)$ codes whose maximal probability of error $\lambda^{(n)}$ tends to $0$ as $n \to \infty$.

Achievable means: we can communicate at this rate as reliably as we want, provided we are willing to use long blocks.

> **Definition.** The **(operational) capacity** of a channel is the supremum of all achievable rates, that is, the largest rate that achievable rates can approach.

Now both capacities are on the table: the formula $\max_{p(x)} I(X;Y)$ from Section 1, and the largest achievable rate just defined. The rest of the note shows that they are equal.

**What repetition suggests, and why it is misleading.** With repetition codes, the error goes to zero only if we repeat more and more, and then the rate goes to zero as well. This suggests an unavoidable trade: perfect reliability costs all of the rate. The channel coding theorem says this is false. For the BSC with $p=0.1$, any rate below $C \approx 0.53$ is achievable. We can have error as small as we like while more than half of what we send is message.

![Error probability against rate for a bit-flipping channel with flip probability 0.1. Repetition codes lower the error only by lowering the rate toward zero, while Shannon's theorem allows any rate below the capacity of about 0.53 with arbitrarily small error.](channel-repetition-vs-capacity.svg)

Each blue point is a repetition code. Moving down (fewer errors) forces us to the left (lower rate). The theorem says the whole shaded region is available: any rate to the left of $C$, with the error as far down as we like.

---

## 7. Jointly Typical Sequences

The preview in Section 5 spoke of an output "falling in the cloud" of an input sequence. To turn that into a decoding rule we need a precise test for whether an input sequence and an output sequence belong together. The test is **joint typicality**. Roughly, we will decode a received $Y^n$ as message $i$ if the codeword $X^n(i)$ is jointly typical with $Y^n$. This section defines the test and answers two questions: how likely is a pair to pass when the input really caused the output, and how likely when it did not?

### 7.1 The definition

Recall from the AEP that a sequence $x^n$ is typical when its probability is close to $2^{-nH(X)}$. Equivalently, its **empirical entropy** $-\frac1n \log p(x^n)$, the surprise per symbol, is close to $H(X)$. Joint typicality asks for this three times.

> **Definition.** Fix a joint distribution $p(x,y)$ and a small $\epsilon > 0$. A pair of sequences $(x^n, y^n)$ is **jointly typical** if
>
> $$
> \Bigl|-\tfrac1n \log p(x^n) - H(X)\Bigr| < \epsilon,\qquad \Bigl|-\tfrac1n \log p(y^n) - H(Y)\Bigr| < \epsilon,\qquad \Bigl|-\tfrac1n \log p(x^n,y^n) - H(X,Y)\Bigr| < \epsilon ,
> $$
>
> where $p(x^n,y^n) = \prod_{i=1}^n p(x_i,y_i)$. The set of all jointly typical pairs is written $A_\epsilon^{(n)}$.

In words: $x^n$ looks like a typical input, $y^n$ looks like a typical output, and the two together look like a typical input-output pair. The third condition is the important one. It says that $y^n$ matches $x^n$ position by position in the way the channel would produce. In the picture of Section 5, it says that $y^n$ lies in the cloud of $x^n$.

### 7.2 The joint AEP

> **Theorem (joint AEP).** Let $(X^n, Y^n)$ be sequences of length $n$ drawn i.i.d. from $p(x,y)$. Then:
>
> 1. $\Pr\bigl((X^n, Y^n) \in A_\epsilon^{(n)}\bigr) \to 1$ as $n \to \infty$.
> 2. $|A_\epsilon^{(n)}| \le 2^{n(H(X,Y)+\epsilon)}$.
> 3. If $\tilde X^n$ and $\tilde Y^n$ are drawn **independently** of each other, with the same individual distributions as $X^n$ and $Y^n$, then
>
> $$
> \Pr\bigl((\tilde X^n, \tilde Y^n) \in A_\epsilon^{(n)}\bigr) \le 2^{-n(I(X;Y)-3\epsilon)} .
> $$

**What it means.** Each part answers a question about the test.

- Part 1: *does a true pair pass?* Yes, almost always. A codeword and the output it actually produced are drawn from $p(x,y)$, so they are jointly typical with probability close to $1$.
- Part 2: *how many pairs pass?* About $2^{nH(X,Y)}$.
- Part 3: *does an unrelated pair pass?* Almost never. If $\tilde X^n$ had nothing to do with producing $\tilde Y^n$, the pair passes with probability only about $2^{-nI(X;Y)}$, which shrinks exponentially in $n$.

Part 3 is the heart of the chapter, and the count behind it is short. There are about $2^{nH(X)}$ typical input sequences and about $2^{nH(Y)}$ typical output sequences, so about $2^{nH(X)}\cdot 2^{nH(Y)}$ pairs in which each member looks typical alone. But only $2^{nH(X,Y)}$ of those pairs are jointly typical. The fraction is

$$
\frac{2^{nH(X,Y)}}{2^{nH(X)}\, 2^{nH(Y)}} = 2^{-n[H(X)+H(Y)-H(X,Y)]} = 2^{-nI(X;Y)} .
$$

So a pair chosen independently hits a jointly typical pair with probability about $2^{-nI(X;Y)}$. The more the output depends on the input (the larger $I$), the harder it is for an unrelated sequence to pass by luck.

This gives the count of Section 5 a second time. If each unrelated input sequence passes the test with probability $2^{-nI(X;Y)}$, we can try about $2^{nI(X;Y)}$ of them before one is likely to pass by accident. So there is room for about $2^{nI(X;Y)}$ distinguishable codewords.

There is also a view from the receiver's side. Fix the received sequence $y^n$. About $2^{nH(X|Y)}$ input sequences are jointly typical with it, out of about $2^{nH(X)}$ typical inputs in total. A randomly chosen input lands among them with probability $2^{nH(X|Y)}/2^{nH(X)} = 2^{-nI(X;Y)}$. The answer is the same.

> [!note]- Proof: the joint AEP
> **Part 1.** $-\frac1n\log p(X^n) = \frac1n\sum_i -\log p(X_i)$ is an average of i.i.d. terms with mean $H(X)$. By the law of large numbers it is within $\epsilon$ of $H(X)$ with probability close to $1$. The same holds for $Y^n$ with mean $H(Y)$, and for the pair with mean $H(X,Y)$. For large $n$ each of the three conditions fails with probability below $\epsilon/3$, so the probability that at least one fails is below $\epsilon$. Hence all three hold with probability at least $1-\epsilon$.
>
> **Part 2.** Every jointly typical pair has probability at least $2^{-n(H(X,Y)+\epsilon)}$, and probabilities sum to at most $1$:
>
> $$
> 1 \ge \sum_{A_\epsilon^{(n)}} p(x^n,y^n) \ge |A_\epsilon^{(n)}|\; 2^{-n(H(X,Y)+\epsilon)} \quad\Longrightarrow\quad |A_\epsilon^{(n)}| \le 2^{n(H(X,Y)+\epsilon)} .
> $$
>
> **Part 3.** For independent $\tilde X^n, \tilde Y^n$, the probability of a pair is $p(x^n)p(y^n)$. Add this up over the jointly typical pairs. For each of them $p(x^n) \le 2^{-n(H(X)-\epsilon)}$ and $p(y^n) \le 2^{-n(H(Y)-\epsilon)}$, and by part 2 there are at most $2^{n(H(X,Y)+\epsilon)}$ of them. So
>
> $$
> \Pr\bigl((\tilde X^n,\tilde Y^n)\in A_\epsilon^{(n)}\bigr) \le 2^{n(H(X,Y)+\epsilon)}\, 2^{-n(H(X)-\epsilon)}\, 2^{-n(H(Y)-\epsilon)} = 2^{-n(I(X;Y)-3\epsilon)} .
> $$
>
> The same steps with the inequalities reversed give a matching lower bound for large $n$: the probability is at least $(1-\epsilon)\,2^{-n(I(X;Y)+3\epsilon)}$. So $2^{-nI(X;Y)}$ is the right order, not just an upper bound.

The count behind part 3 works for any number of sequences. The next problem does it for three.

> [!exercise] HW4 Problem 8: Joint typicality for three variables
> Let $(X_i, Y_i, Z_i)$ be i.i.d. according to $p(x,y,z)$.
>
> **Definition of joint typicality.** The **empirical entropy** of a sequence is its surprise per symbol:
>
> $$
> -\tfrac1n\log p(x^n).
> $$
>
> A triple $(x^n, y^n, z^n)$ is **jointly typical** if the empirical entropy of each of the seven combinations is within $\epsilon$ of its true value. The seven combinations are $X$, $Y$, $Z$, the three pairs, and the triple. For example, two of the seven conditions are
>
> $$
> \begin{aligned}
> \Bigl|-\tfrac1n \log p(x^n, y^n) - H(X,Y)\Bigr| &< \epsilon, \\[4pt]
> \Bigl|-\tfrac1n \log p(x^n, y^n, z^n) - H(X,Y,Z)\Bigr| &< \epsilon .
> \end{aligned}
> $$
>
> The set of jointly typical triples is written $A_\epsilon^{(n)}$.
>
> **Question.** Now draw three sequences $\tilde{X}^n$, $\tilde{Y}^n$, $\tilde{Z}^n$ **independently** of each other, each with the same distribution as before:
>
> $$
> (\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \sim p(x^n)\,p(y^n)\,p(z^n).
> $$
>
> Find (bounds on) the probability that they are jointly typical,
>
> $$
> \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr),
> $$
>
> in terms of the entropies $H(X)$, $H(Y)$, $H(Z)$, $H(X,Y)$, $H(X,Z)$, $H(Y,Z)$ and $H(X,Y,Z)$.

> [!note]- Solution to Problem 8
> **Answer.** Write $T = H(X) + H(Y) + H(Z) - H(X,Y,Z)$. For every $n$,
>
> $$
> \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr) \;\le\; 2^{-n(T - 4\epsilon)},
> $$
>
> and for $n$ large enough,
>
> $$
> \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr) \;\ge\; (1-\epsilon)\,2^{-n(T + 4\epsilon)} .
> $$
>
> So the probability is about $2^{-nT}$.
>
> **The plan.** The probability we want is a sum over all jointly typical triples. Under independent sampling, a triple $(x^n, y^n, z^n)$ is drawn with probability $p(x^n)\,p(y^n)\,p(z^n)$, so
>
> $$
> \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr) = \sum_{(x^n,y^n,z^n)\,\in\, A_\epsilon^{(n)}} p(x^n)\,p(y^n)\,p(z^n).
> $$
>
> A sum is (number of terms) $\times$ (size of a typical term). So we need two things: how large each term is (Step 1), and how many terms there are (Steps 2 and 3). Step 4 multiplies them.
>
> **Step 1: the size of each term.** Take any triple in $A_\epsilon^{(n)}$. One of the seven conditions in the definition is
>
> $$
> \Bigl|-\tfrac1n\log p(x^n) - H(X)\Bigr| < \epsilon .
> $$
>
> Remove the absolute value, multiply by $-n$, and raise $2$ to both sides:
>
> $$
> 2^{-n(H(X)+\epsilon)} \;<\; p(x^n) \;<\; 2^{-n(H(X)-\epsilon)} .
> $$
>
> The conditions for $Y$ and $Z$ give the same bounds for $p(y^n)$ and $p(z^n)$. Multiplying the three,
>
> $$
> 2^{-n(H(X)+H(Y)+H(Z)+3\epsilon)} \;<\; p(x^n)\,p(y^n)\,p(z^n) \;<\; 2^{-n(H(X)+H(Y)+H(Z)-3\epsilon)} .
> $$
>
> The condition for the triple gives, in the same way, bounds on the *true* joint probability:
>
> $$
> 2^{-n(H(X,Y,Z)+\epsilon)} \;<\; p(x^n,y^n,z^n) \;<\; 2^{-n(H(X,Y,Z)-\epsilon)} .
> $$
>
> We do not sample from this joint distribution, but we use it in the next two steps to count the typical triples.
>
> **Step 2: there are not too many typical triples.** The true joint probabilities of all triples add up to $1$, so those of the typical triples add up to at most $1$. Each of them is larger than $2^{-n(H(X,Y,Z)+\epsilon)}$ by Step 1. Hence
>
> $$
> 1 \;\ge\; \sum_{A_\epsilon^{(n)}} p(x^n,y^n,z^n) \;\ge\; \bigl|A_\epsilon^{(n)}\bigr|\; 2^{-n(H(X,Y,Z)+\epsilon)},
> $$
>
> which gives
>
> $$
> \bigl|A_\epsilon^{(n)}\bigr| \;\le\; 2^{n(H(X,Y,Z)+\epsilon)} .
> $$
>
> **Step 3: there are not too few typical triples.** First, a triple drawn from the *true* joint distribution is almost surely typical. Each of the seven conditions is about a sample average. For example, since the symbols are i.i.d.,
>
> $$
> -\tfrac1n\log p(X^n) = \frac1n\sum_{i=1}^n \bigl(-\log p(X_i)\bigr),
> $$
>
> which is an average of i.i.d. terms with mean $H(X)$. By the law of large numbers it is within $\epsilon$ of $H(X)$ with probability at least $1 - \tfrac{\epsilon}{7}$ once $n$ is large enough. The same holds for the other six conditions. By the union bound, the chance that at least one of the seven fails is at most $\epsilon$, so
>
> $$
> \Pr\bigl((X^n,Y^n,Z^n) \in A_\epsilon^{(n)}\bigr) \;\ge\; 1 - \epsilon \qquad\text{for large } n .
> $$
>
> Now each typical triple has true probability smaller than $2^{-n(H(X,Y,Z)-\epsilon)}$ by Step 1, so
>
> $$
> 1 - \epsilon \;\le\; \sum_{A_\epsilon^{(n)}} p(x^n,y^n,z^n) \;\le\; \bigl|A_\epsilon^{(n)}\bigr|\; 2^{-n(H(X,Y,Z)-\epsilon)},
> $$
>
> which gives
>
> $$
> \bigl|A_\epsilon^{(n)}\bigr| \;\ge\; (1-\epsilon)\,2^{n(H(X,Y,Z)-\epsilon)} .
> $$
>
> **Step 4: multiply.** *Upper bound.* Use the largest possible number of terms (Step 2) and the largest possible size of a term (Step 1):
>
> $$
> \begin{aligned}
> \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr)
> &= \sum_{A_\epsilon^{(n)}} p(x^n)\,p(y^n)\,p(z^n) \\
> &\le 2^{n(H(X,Y,Z)+\epsilon)} \cdot 2^{-n(H(X)+H(Y)+H(Z)-3\epsilon)} \\
> &= 2^{-n(T - 4\epsilon)} .
> \end{aligned}
> $$
>
> *Lower bound.* Use the smallest number of terms (Step 3) and the smallest size of a term (Step 1):
>
> $$
> \begin{aligned}
> \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr)
> &\ge (1-\epsilon)\,2^{n(H(X,Y,Z)-\epsilon)} \cdot 2^{-n(H(X)+H(Y)+H(Z)+3\epsilon)} \\
> &= (1-\epsilon)\,2^{-n(T + 4\epsilon)} .
> \end{aligned}
> $$
>
> The $4\epsilon$ is one $\epsilon$ from counting the triples plus three from the three single probabilities. The upper bound holds for every $n$. The lower bound needs $n$ large, because Step 3 used the law of large numbers.
>
> **What it means.** There are about $2^{nH(X,Y,Z)}$ typical triples, and independent sampling hits each one with probability about $2^{-nH(X)}\cdot 2^{-nH(Y)}\cdot 2^{-nH(Z)}$. This is the count used for pairs in the joint AEP, with one more variable.
>
> Only the three single entropies and the triple entropy appear. The three pair entropies are part of the definition of typicality, but the proof never uses those conditions, so they do not enter the answer.
>
> **The exponent is a relative entropy.** $T$ is the relative entropy between the true joint distribution and the product of its marginals:
>
> $$
> \begin{aligned}
> D\bigl(p(x,y,z)\,\|\,p(x)p(y)p(z)\bigr) &= \sum_{x,y,z} p(x,y,z)\log\frac{p(x,y,z)}{p(x)\,p(y)\,p(z)} \\
> &= -H(X,Y,Z) + H(X) + H(Y) + H(Z) = T .
> \end{aligned}
> $$
>
> The second line splits the logarithm into four terms, and each one is an entropy. So $T \ge 0$, and $T = 0$ only when $X$, $Y$, $Z$ are independent. In that case independent sampling *is* the true distribution and the probability does not decay. The more dependent the three variables are, the faster three independent sequences stop looking jointly typical.
>
> $T$ can also be written with mutual informations, $T = I(X;Y) + I(X,Y;Z)$. For two variables it reduces to $I(X;Y)$, which is the exponent in the joint AEP.

---

## 8. The Channel Coding Theorem

We can now state and prove the central result. It is perhaps the basic theorem of information theory, and it was first stated and essentially proved by Shannon in 1948.

### 8.1 Statement

> **Theorem (channel coding theorem).** For a discrete memoryless channel with $C = \max_{p(x)} I(X;Y)$:
>
> *Achievability.* Every rate $R < C$ is achievable. That is, for every $R < C$ there is a sequence of $(2^{nR}, n)$ codes with maximal probability of error $\lambda^{(n)} \to 0$.
>
> *Converse.* Any sequence of $(2^{nR}, n)$ codes with $\lambda^{(n)} \to 0$ must have $R \leq C$.

![The capacity C is a sharp threshold: rates below C allow arbitrarily small error probability, while rates above C force the error probability up.](channel-capacity-region.svg)

The two halves have standard names. **Achievability** is the positive half: good codes exist below $C$. The **converse** is the negative half: nothing works above $C$. Together they say that the formula $C$ is exactly the largest achievable rate, so the information capacity equals the operational capacity.

Capacity is therefore a sharp threshold. Below $C$, the error can be made as small as we like by using longer blocks, without lowering the rate. Above $C$, the error probability stays above some fixed positive number, however clever the code.

This section proves achievability. Section 9 proves the converse.

### 8.2 The idea of the proof

The theorem goes against intuition: anything extra that we send to correct errors passes through the same channel and is damaged too. Shannon's way out rests on three ideas. First, we do not ask for zero errors, only for an error probability below any target we name. Second, we use the channel many times in a row, so that the law of large numbers makes the noise predictable in bulk. A BSC with $p = 0.1$ flips *about* $10\%$ of a long block and almost never $30\%$. Third, we choose the codewords at random and compute the error probability averaged over all such choices. If the average is small, at least one particular code must be good.

The proof puts these together with one decoding rule, **jointly typical decoding**: the receiver looks for a codeword that is jointly typical with the received sequence. If exactly one codeword passes the test, the receiver declares it to be the one that was sent.

Why this works follows directly from the joint AEP.

- The codeword that was sent and the received sequence are a true input-output pair. By part 1 they are jointly typical with high probability. So the right codeword passes.
- Any other codeword was chosen independently of the one that was sent, so it is independent of the received sequence. By part 3 it passes with probability only about $2^{-nI(X;Y)}$.
- There are $2^{nR}$ codewords. The chance that *any* wrong one passes is at most about

$$
2^{nR}\cdot 2^{-nI(X;Y)} = 2^{-n(I(X;Y) - R)},
$$

which goes to zero as $n$ grows, exactly when $R < I(X;Y)$.

That is the whole argument. The rate $R$ counts how many wrong codewords there are. The mutual information $I(X;Y)$ controls how unlikely it is for each of them to pass. Reliable communication is possible as long as the first number is smaller than the second. Choosing the input distribution that maximizes $I(X;Y)$ makes this work for every $R < C$.

Jointly typical decoding is not the best possible decoder. The best one picks the most likely message given the output (maximum likelihood decoding). But jointly typical decoding is easy to analyze, and it is already good enough to achieve every rate below capacity.

> [!note]- Proof: achievability
> **Random codebook.** Fix an input distribution $p(x)$. Generate $2^{nR}$ codewords of length $n$, drawing every symbol of every codeword independently from $p(x)$. Write them as the rows of a matrix:
>
> $$
> \mathcal{C} = \begin{pmatrix} x_1(1) & x_2(1) & \cdots & x_n(1) \\ \vdots & \vdots & \ddots & \vdots \\ x_1(2^{nR}) & x_2(2^{nR}) & \cdots & x_n(2^{nR}) \end{pmatrix}.
> $$
>
> Every entry is i.i.d. from $p(x)$. The codebook $\mathcal{C}$ is revealed to both sender and receiver, who also know the channel $p(y|x)$.
>
> **Encoding.** A message $W$ is chosen uniformly from $\{1, \ldots, 2^{nR}\}$. The sender transmits the $W$-th row, $X^n(W)$.
>
> **Decoding.** The receiver gets $Y^n$ and declares that $\hat W$ was sent if $(X^n(\hat W), Y^n)$ is jointly typical and no other codeword is jointly typical with $Y^n$. If there is no such codeword, or more than one, it declares an error.
>
> **Averaging over codebooks.** Let $\mathcal{E} = \{\hat W \ne W\}$. We compute $\Pr(\mathcal{E})$ averaged over the message *and* over the random choice of codebook. Because all codewords are generated in the same way, this average does not depend on which message was sent. So we may assume $W = 1$.
>
> **The two ways to fail.** Let $E_i$ be the event that codeword $i$ is jointly typical with $Y^n$. An error happens if the true codeword fails the test ($E_1^c$) or if some wrong codeword passes ($E_2 \cup \cdots \cup E_{2^{nR}}$). By the **union bound** (the probability that at least one of several events happens is at most the sum of their probabilities),
>
> $$
> \Pr(\mathcal{E}) \le \Pr(E_1^c) + \sum_{i=2}^{2^{nR}} \Pr(E_i).
> $$
>
> - By part 1 of the joint AEP, $\Pr(E_1^c) \le \epsilon$ for large $n$.
> - For $i \ne 1$, the codeword $X^n(i)$ was generated independently of $X^n(1)$, so it is independent of $Y^n$. By part 3, $\Pr(E_i) \le 2^{-n(I(X;Y) - 3\epsilon)}$.
>
> Therefore
>
> $$
> \Pr(\mathcal{E}) \le \epsilon + \bigl(2^{nR}-1\bigr)\,2^{-n(I(X;Y)-3\epsilon)} \le \epsilon + 2^{-n(I(X;Y) - R - 3\epsilon)} \le 2\epsilon
> $$
>
> for large $n$, provided $R < I(X;Y) - 3\epsilon$. So for any $R < I(X;Y)$ we can choose $\epsilon$ and $n$ to make the average error at most $2\epsilon$.
>
> **Three clean-up steps.**
>
> 1. *Use the best input distribution.* Take $p(x)$ to be the **capacity-achieving distribution** $p^*(x)$, the one that attains the maximum in the definition of $C$. The condition $R < I(X;Y)$ becomes $R < C$.
> 2. *Remove the average over codebooks.* The error averaged over all codebooks is at most $2\epsilon$. An average cannot be smaller than every one of its terms, so at least one codebook $\mathcal{C}^*$ has average error $P_e^{(n)} \le 2\epsilon$.
> 3. *Go from average error to maximal error.* In $\mathcal{C}^*$, the average of the $\lambda_i$ is at most $2\epsilon$. So at least half of the codewords have $\lambda_i \le 4\epsilon$. (If more than half had $\lambda_i > 4\epsilon$, those alone would push the average above $2\epsilon$.) Throw away the worse half. The remaining $2^{nR-1}$ codewords all have error at most $4\epsilon$, so the maximal error is at most $4\epsilon$. Halving the codebook changes the rate from $R$ to $R - \tfrac1n$, which is negligible for large $n$.
>
> The result is a code of rate $R - \frac1n$ with maximal error $\lambda^{(n)} \le 4\epsilon$. Since $\epsilon$ was arbitrary, every rate below $C$ is achievable.

Random coding is a method of proof. It shows that a good code exists, but it does not say how to build one that can be encoded and decoded efficiently.

---

## 9. The Converse

The converse says that no code can beat capacity: if the error goes to zero, the rate is at most $C$. The argument is easiest to follow when no errors at all are allowed, so we start there.

### 9.1 Zero-error codes

Suppose a $(2^{nR}, n)$ code makes no errors at all: the decoder's guess equals the message with probability $1$. Let the message $W$ be uniform over its $2^{nR}$ values, so $H(W) = nR$. Since the receiver recovers $W$ exactly from $Y^n$, nothing about $W$ is uncertain once $Y^n$ is known: $H(W|Y^n) = 0$. Then

$$
\begin{aligned}
nR = H(W) &= \underbrace{H(W|Y^n)}_{=\,0} + I(W;Y^n) \\
&= I(W;Y^n) \\
&\overset{(a)}{\le} I(X^n;Y^n) \\
&\overset{(b)}{\le} \sum_{i=1}^n I(X_i;Y_i) \\
&\overset{(c)}{\le} nC .
\end{aligned}
$$

Each step has a plain meaning.

- (a) is the data processing inequality. $W \to X^n(W) \to Y^n$ is a Markov chain, because the output depends on the message only through the codeword. So the output cannot know more about the message than it knows about the codeword.
- (b) says that $n$ uses of a memoryless channel carry at most the sum of what each single use carries. It is proved in the box below.
- (c) holds because each single use carries at most $C$, by the definition of $C$.

Dividing by $n$ gives $R \le C$.

Read as a whole, the chain is bookkeeping about bits. The message contains $nR$ bits. All of them must reach the receiver. But $n$ uses of the channel can deliver at most $nC$ bits. So $nR \le nC$.

### 9.2 Fano's inequality and the general converse

Now allow a small probability of error $P_e^{(n)}$ instead of zero. Only one thing changes in the chain above: $H(W|Y^n)$ is no longer exactly zero. This is where Fano's inequality comes in. It says that if the decoder is rarely wrong, the remaining uncertainty about the message is still small:

$$
H(W|\hat W) \leq 1 + P_e^{(n)}\, nR .
$$

Repeating the chain with this term in place of $0$,

$$
nR = H(W) = H(W|\hat W) + I(W;\hat W) \le 1 + P_e^{(n)}\, nR + I(X^n;Y^n) \le 1 + P_e^{(n)}\, nR + nC .
$$

Dividing by $n$,

$$
R \le P_e^{(n)} R + \frac1n + C .
$$

If $P_e^{(n)} \to 0$ as $n\to\infty$, the first two terms on the right vanish, leaving $R \le C$. This proves the converse. (The theorem is stated for the maximal error $\lambda^{(n)}$, but $P_e^{(n)} \le \lambda^{(n)}$, so $\lambda^{(n)} \to 0$ forces $P_e^{(n)} \to 0$.)

The same inequality, rearranged, gives a lower bound on the error of any code:

$$
P_e^{(n)} \ge 1 - \frac{C}{R} - \frac{1}{nR} .
$$

**What it means.** If $R > C$, the message holds more bits than the channel can deliver, and the missing fraction shows up as errors. For large $n$ the error probability is at least about $1 - C/R$, which is a fixed positive number. We say it is **bounded away from zero**. At a rate of twice the capacity, for example, the decoder is wrong at least about half the time.

> [!note]- Proof: the two lemmas used in the converse
> **Fano's inequality in this setting.** $W$ takes one of $2^{nR}$ values and $\hat W$ is a guess of it with $\Pr(\hat W \ne W) = P_e^{(n)}$. Fano's inequality for an alphabet of size $2^{nR}$ gives
>
> $$
> H(W|\hat W) \le 1 + P_e^{(n)} \log 2^{nR} = 1 + P_e^{(n)}\, nR .
> $$
>
> **Using the channel many times does not raise the capacity per use.** Let $Y^n$ be the result of passing $X^n$ through a discrete memoryless channel of capacity $C$. Then $I(X^n;Y^n) \le nC$ for every distribution $p(x^n)$, even one in which the inputs depend on each other:
>
> $$
> \begin{aligned}
> I(X^n;Y^n) &= H(Y^n) - H(Y^n|X^n) \\
> &= H(Y^n) - \sum_{i=1}^n H(Y_i|Y_1,\ldots,Y_{i-1},X^n) \\
> &= H(Y^n) - \sum_{i=1}^n H(Y_i|X_i) \\
> &\le \sum_{i=1}^n H(Y_i) - \sum_{i=1}^n H(Y_i|X_i) \\
> &= \sum_{i=1}^n I(X_i;Y_i) \le nC.
> \end{aligned}
> $$
>
> The second line is the chain rule for entropy. The third uses the definition of a memoryless channel: $Y_i$ depends only on $X_i$. The fourth holds because the entropy of a collection of variables is at most the sum of their individual entropies.
>
> **Data processing in the general case.** $W \to X^n \to Y^n \to \hat W$ is a Markov chain, so $I(W;\hat W) \le I(X^n;Y^n)$.

This result is called the *weak* converse. A *strong* converse also holds: above capacity the error probability does not merely stay positive, it goes to $1$ exponentially fast as $n$ grows. So capacity is a very sharp dividing line. Below it, the error can be driven to $0$. Above it, the error is driven to $1$. That is the curve drawn in the figure of Section 8.1.

---

## 10. Cascades and Processing the Output

Two questions come up again and again in problems. Can the receiver improve a channel by processing its output before decoding? And what is the capacity of two channels connected in a row? Both are answered by the data processing inequality: if $X \to Y \to Z$ is a Markov chain, then

$$
I(X;Z) \le I(X;Y) \qquad\text{and}\qquad I(X;Z) \le I(Y;Z).
$$

### 10.1 Processing the output cannot help

> [!exercise] HW4 Problem 2: Preprocessing the output (book Problem 7.1)
> One is given a communication channel with transition probabilities $p(y|x)$ and channel capacity $C = \max_{p(x)} I(X;Y)$. A helpful statistician preprocesses the output by forming $\tilde{Y} = g(Y)$. He claims that this will strictly improve the capacity.
>
> **(a)** Show that he is wrong.
>
> **(b)** Under what conditions does he not strictly decrease the capacity?

> [!note]- Solution to Problem 2
> **(a)** $X \to Y \to \tilde{Y}$ is a Markov chain ($\tilde Y$ depends on $X$ only through $Y$), so by the data processing inequality $I(X; \tilde{Y}) \leq I(X; Y)$ for every $p(x)$. Taking the maximum over $p(x)$ on both sides, the new capacity is at most $C$. Whatever $g$ computes, the decoder could have computed itself.
>
> **(b)** The capacity is unchanged when $I(X;\tilde Y) = I(X;Y)$ for a capacity-achieving input distribution. This happens exactly when $X \to \tilde Y \to Y$ is also a Markov chain: $\tilde Y$ keeps everything $Y$ says about $X$. A one-to-one function $g$ is the simplest example.

### 10.2 Two channels in a row

In a **cascade**, the output $Y$ of a first channel is fed directly into a second channel, which produces $Z$. The second channel sees only $Y$, so $X \to Y \to Z$ is a Markov chain.

![Top: a plain cascade, where the output of channel 1 goes straight into channel 2, has capacity at most the smaller of the two capacities. Bottom: with a relay that decodes whole blocks and encodes them again, the capacity equals the smaller of the two.](channel-cascade.svg)

Let the two channels have capacities $C_1$ and $C_2$. There are two results, and the difference between them is what the practice midterm problem below asks about.

- **Plain cascade.** The capacity is at most $\min(C_1, C_2)$, and it can be strictly smaller.
- **Decode and re-encode.** If a relay between the channels decodes the message and encodes it again, the capacity is exactly $\min(C_1, C_2)$.

**What it means.** A chain is never stronger than its weaker link: bits that do not get through one of the channels cannot get to the end. Whether the chain is *as* strong as its weaker link depends on what happens in the middle. In a plain cascade the noise of the first channel is passed on to the second and the two noises pile up. A relay that decodes removes the noise of the first channel before the second one adds its own.

For example, put two binary symmetric channels with flip probability $p = 0.1$ in a row. A bit arrives flipped when exactly one of the two channels flips it, which has probability $2p(1-p) = 0.18$. So the plain cascade is a BSC with flip probability $0.18$ and capacity $1 - H(0.18) \approx 0.32$ bits. Each channel alone has capacity $1 - H(0.1) \approx 0.53$ bits, and that is what a decoding relay achieves.

> [!exercise] Practice Midterm 2, Problem 3: Cascade channel (10 points)
> A channel consists of the cascade of two discrete memoryless channels (DMCs): the input $X$ enters DMC 1, its output $Y$ enters DMC 2, and the output of DMC 2 is $Z$. The capacities of DMC 1 and DMC 2 are $C_1$ and $C_2$, respectively. As usual in such a configuration, $X \to Y \to Z$ forms a Markov chain.
>
> **(a)** Prove that the capacity $C$ of the cascade channel satisfies the bound
>
> $$
> C \le \min(C_1, C_2).
> $$
>
> **(b)** What is the capacity of the cascade channel if we decode the output of the first channel and re-encode before we send it on the second channel?

> [!note]- Solution to Practice Midterm 2, Problem 3
> **(a)** The cascade is itself a discrete memoryless channel from $X$ to $Z$, so its capacity is $C = \max_{p(x)} I(X;Z)$. Fix any input distribution $p(x)$. Since $X \to Y \to Z$ is a Markov chain, the data processing inequality gives two bounds.
>
> *First channel.*
>
> $$
> I(X;Z) \le I(X;Y) \le C_1 .
> $$
>
> The second step holds because $I(X;Y)$ is the mutual information across DMC 1 for one particular input distribution, and $C_1$ is the maximum over all of them.
>
> *Second channel.*
>
> $$
> I(X;Z) \le I(Y;Z) \le C_2 .
> $$
>
> Here $Y$ is the input of DMC 2. Its distribution $p(y) = \sum_x p(x)p(y|x)$ is one particular input distribution for DMC 2, and $C_2$ is the maximum over all of them.
>
> Both bounds hold for every $p(x)$, so they hold for the one that maximizes $I(X;Z)$:
>
> $$
> C = \max_{p(x)} I(X;Z) \le \min(C_1, C_2).
> $$
>
> **(b)** The capacity is exactly $\min(C_1, C_2)$.
>
> The relay decodes each block coming out of DMC 1 into a guess $\hat W_1$ of the message, then sends that guess over DMC 2 with a new codeword $\tilde X^n$:
>
> $$
> W \;\to\; X^n \;\xrightarrow{\text{DMC 1}}\; Y^n \;\to\; \hat W_1 \;\to\; \tilde X^n \;\xrightarrow{\text{DMC 2}}\; Z^n \;\to\; \hat W .
> $$
>
> *It can be reached.* Take any $R < \min(C_1, C_2)$. Since $R < C_1$ and $R < C_2$, the channel coding theorem gives each channel a code with $2^{nR}$ codewords and probability of error at most $\epsilon$. The final guess is wrong only if one of the two decoders is wrong:
>
> $$
> \Pr(\hat W \ne W) \;\le\; \Pr(\hat W_1 \ne W) + \Pr(\hat W \ne \hat W_1) \;\le\; 2\epsilon .
> $$
>
> *Nothing more is possible.* The variables $W \to X^n \to Y^n \to \tilde X^n \to Z^n \to \hat W$ form a Markov chain, so by data processing and the lemma of Section 9.2,
>
> $$
> I(W;\hat W) \le I(X^n;Y^n) \le nC_1
> \qquad\text{and}\qquad
> I(W;\hat W) \le I(\tilde X^n;Z^n) \le nC_2 .
> $$
>
> The converse of Section 9.2, with $n\min(C_1, C_2)$ in place of $nC$, then gives $R \le \min(C_1, C_2)$.
>
> *Why part (a) is not contradicted.* Part (a) is an upper bound and the relay reaches it. A plain cascade can fall short: two BSCs with flip probability $p$ in a row form a BSC with flip probability $2p(1-p)$, which has a smaller capacity. The relay removes the errors of the first channel before the second adds its own.

---

## 11. Feedback and Noise with Memory

Two natural ways of going beyond the memoryless channel without feedback turn out to have simple answers. For the exam the results matter more than the proofs.

### 11.1 Feedback

Suppose every received symbol is sent back to the sender, immediately and without error. The sender can then choose the next input $X_i$ using both the message $W$ and everything received so far, $Y_1, \ldots, Y_{i-1}$. Can we do better with this **feedback**?

![A communication system with feedback: the channel output is sent back to the encoder, which sees all past outputs before choosing the next input.](channel-feedback.svg)

Write $C_{\text{FB}}$ for the capacity with feedback: the largest rate achievable by codes that are allowed to use it. The surprising answer is that feedback does not help.

> **Theorem (feedback capacity).** For a discrete memoryless channel, $C_{\text{FB}} = C = \max_{p(x)} I(X; Y)$.

**What it means.** The noise in a memoryless channel is fresh on every use. Knowing how the past symbols were corrupted says nothing about how the next one will be corrupted, so the sender cannot use that knowledge to push more bits through each use. Every channel use still delivers at most $C$ bits, with or without feedback.

What feedback *can* do is tell the sender what the receiver is still missing. That makes the job much simpler, without changing how much can be sent. The erasure channel of Section 2.5 is the example: with feedback, resending each erased bit until it gets through achieves rate $1-\alpha = C$ with no clever code at all.

**Why feedback cannot help.** A code may always ignore the feedback, so $C_{\text{FB}} \ge C$. For the other direction, rerun the converse of Section 9. One step breaks: with feedback, $X_i$ depends on past outputs, and the bound $I(X^n;Y^n) \le nC$ is no longer true in general (the problem below gives an example). The fix is to bound $I(W;Y^n)$ directly, without going through $X^n$:

$$
\begin{aligned}
I(W; Y^n) &= H(Y^n) - \sum_{i=1}^n H(Y_i \mid Y_1,\ldots,Y_{i-1}, W) \\
&= H(Y^n) - \sum_{i=1}^n H(Y_i \mid X_i) \\
&\le \sum_{i=1}^n H(Y_i) - \sum_{i=1}^n H(Y_i \mid X_i) \le nC.
\end{aligned}
$$

The second line holds because $X_i$ is computed from $W$ and the past outputs, and once $X_i$ is given, a memoryless channel produces $Y_i$ independently of everything earlier. With Fano's inequality this gives $nR \le 1 + P_e^{(n)}nR + nC$ as before, and so $R \le C$.

> [!exercise] HW4 Problem 7: BSC with feedback (book Problem 7.33)
> Suppose that feedback is used on a binary symmetric channel with parameter $p$. Each time a $Y$ is received, it becomes the next transmission. Thus $X_1$ is Bernoulli($\tfrac12$), $X_2 = Y_1$, $X_3 = Y_2$, ..., $X_n = Y_{n-1}$.
>
> **(a)** Find $\lim_{n \to \infty} \frac{1}{n} I(X^n; Y^n)$.
>
> **(b)** Show that for some values of $p$, this can be higher than capacity.
>
> **(c)** Using this feedback transmission scheme, $X^n(W, Y^n) = (X_1(W), Y_1, Y_2, \ldots, Y_{n-1})$, what is the asymptotic communication rate achieved? That is, what is $\lim_{n \to \infty} \frac{1}{n} I(W; Y^n)$?

> [!note]- Solution to Problem 7
> Write the channel as $Y_i = X_i \oplus Z_i$, where $Z_i$ is the **noise bit**: $Z_i = 1$ (probability $p$) when the channel flips the $i$-th bit, and the $Z_i$ are independent.
>
> **(a)** Here $X^n = (X_1, Y_1, \ldots, Y_{n-1})$. Given $X^n$, the only unknown output is $Y_n = Y_{n-1}\oplus Z_n$, so $H(Y^n|X^n) = H(p)$. For the output, $Y_1$ is uniform and each later $Y_i$ adds one fresh noise bit, so $H(Y^n) = 1 + (n-1)H(p)$. Hence
>
> $$
> I(X^n;Y^n) = 1 + (n-2)H(p), \qquad \lim_{n\to\infty}\frac1n I(X^n;Y^n) = H(p).
> $$
>
> **(b)** $H(p) > 1 - H(p)$ whenever $H(p) > \tfrac12$, roughly $0.11 < p < 0.89$. This does not contradict the feedback theorem. $I(X^n;Y^n)$ is large because the inputs are *copies of the outputs*: the sender is feeding the channel's own noise back into it. That is information about the noise, not about a message. What the theorem bounds is $I(W;Y^n)$.
>
> **(c)** The message influences only $X_1$, one bit. So $I(W; Y^n) \leq H(W) \le 1$ and the rate $\frac1n I(W;Y^n) \to 0$. The scheme is useless for communication.

### 11.2 Noise with memory

So far the noise started fresh on every use. Suppose instead that the noise symbols depend on each other, while each one separately has the same distribution as before. The result is that this can only help: among all noise processes with the same per-symbol distribution, memoryless noise is the worst. Dependent noise is more predictable, and predictable noise is easier to fight.

> [!exercise] HW4 Problem 5: Channels with memory have higher capacity (book Problem 7.3)
> Consider a binary symmetric channel with $Y_i = X_i \oplus Z_i$, where $\oplus$ is addition modulo 2 and $X_i, Y_i \in \{0,1\}$. Suppose that the noise bits have constant marginal probabilities $\Pr(Z_i = 1) = p = 1 - \Pr(Z_i = 0)$, but that $Z_1, Z_2, \ldots, Z_n$ are **not necessarily independent**. Assume that $Z^n$ is independent of the input $X^n$. Let $C = 1 - H(p)$. Show that
>
> $$
> \max_{p(x_1, x_2, \ldots, x_n)} I(X_1, X_2, \ldots, X_n;\, Y_1, Y_2, \ldots, Y_n) \geq nC.
> $$

> [!note]- Solution to Problem 5
> It is enough to exhibit one input distribution that reaches $nC$. Take $X_1, \ldots, X_n$ i.i.d. Bernoulli($\tfrac{1}{2}$).
>
> - *Noise.* Given $X^n$, the only uncertainty in $Y^n$ is the noise: $H(Y^n|X^n) = H(Z^n)$.
> - *Output.* $Y^n = X^n \oplus Z^n$ where $X^n$ is uniform and independent of $Z^n$. Adding a uniform independent block makes the result uniform, so $H(Y^n) = n$.
> - *Noise entropy.* $H(Z^n) \le \sum_i H(Z_i) = nH(p)$, with equality only when the $Z_i$ are independent.
>
> Therefore
>
> $$
> I(X^n; Y^n) = n - H(Z^n) \geq n - nH(p) = nC.
> $$
>
> When the noise bits are dependent, $H(Z^n) < nH(p)$ and the inequality is strict. Dependent noise is more predictable, and predictable noise is easier to fight. Among all noise with the same per-symbol flip probability, memoryless noise is the worst case.

---

## 12. Source-Channel Separation

It is time to combine the two main results so far. Data compression says a source can be described with $R$ bits per symbol if $R > H$. Data transmission says bits can be sent reliably at rate $R$ if $R < C$. Is $H < C$ then the exact condition for sending a source over a channel?

To make the question precise: a source (speech, text, video) produces symbols $V_1, V_2, \ldots$ with **entropy rate** $H$, meaning that on average each symbol carries $H$ bits of information (see [[entropy-rates-stochastic-processes|entropy rates]]). We want to send them over a channel with capacity $C$ bits per use, using one channel use per source symbol, so that the receiver can reconstruct the sequence.

There are two ways to design such a system.

- **One stage.** Map the source sequence directly to channel inputs, with a single code designed for this particular source and this particular channel.
- **Two stages.** First compress the source into bits in the most efficient way, ignoring the channel. Then send those bits with a channel code, ignoring where the bits came from.

The two-stage design is much simpler. But it is not clear that it loses nothing, because the compression is designed without knowing the channel and the channel code without knowing the source. The theorem says nothing is lost.

> **Theorem (source-channel coding theorem).** If a source satisfies the AEP and its entropy rate satisfies $H < C$, it can be sent over the channel with probability of error going to zero. Conversely, if $H > C$, the probability of error is bounded away from zero, whatever scheme is used.

**What it means.** $H$ is how many bits per symbol the source *produces*. $C$ is how many bits per use the channel can *deliver*. The source fits through the channel exactly when it produces less than the channel can carry. No other property of the source or the channel matters.

Just as important, the simple two-stage design is as good as any design whatsoever:

1. *Compress.* Squeeze $n$ source symbols down to about $nH$ bits.
2. *Protect.* Send those bits with a channel code whose rate is just above $H$ and below $C$.

![Separate source and channel coding: a source encoder compresses the data to bits, a channel encoder adds redundancy, the noisy channel corrupts the signal, a channel decoder recovers the bits, and a source decoder decompresses. The source code depends only on the source and the channel code only on the channel.](channel-source-channel-separation.svg)

So compression and error protection can be engineered **separately**, with bits as the common interface between them. This is how modern systems are built. A source coder (JPEG, H.265, Opus) compresses data without knowing which channel it will travel over. A channel coder (LDPC or polar codes in WiFi and 5G) protects bits without knowing what they represent. The same network can carry speech, video and files, because all of them are just bits.

The theorem asks for the source to be recovered exactly. When $H > C$ that is impossible, but the source can still be recovered approximately. How close the reconstruction can be is answered by the same kind of theorem with the rate distortion function in place of the entropy. See [[rate-distortion-theory#6-sending-a-source-over-a-noisy-channel|sending a source over a noisy channel]].

With this result the two basic theorems of information theory are tied together, and each can be summed up in a sentence. Compression works because of the AEP: a source has only about $2^{nH}$ likely sequences, so $H$ bits per symbol are enough to name one. Transmission works because of the joint AEP: the channel output is very likely to be jointly typical with the codeword that was sent, while any other codeword is jointly typical with it only with probability about $2^{-nI}$, so about $2^{nI}$ codewords can be used and still told apart.

---

## Summary

| Concept | Statement |
|---------|-------------|
| The problem | Different inputs can produce the same output. Use only inputs that cannot be confused. |
| Channel capacity | $C = \max_{p(x)} I(X;Y)$, and also the largest achievable rate |
| Recipe | $I(X;Y) = H(Y) - H(Y \mid X)$: find the noise term, then maximize the output entropy |
| BSC | $C = 1 - H(p)$ |
| BEC | $C = 1 - \alpha$ |
| Z-channel (flip probability $\tfrac12$) | $C = \log 5 - 2 \approx 0.322$, at $\Pr(X=1)=\tfrac25$ |
| Weakly symmetric channel | $C = \log \lvert\mathcal{Y}\rvert - H(\text{row})$, uniform input |
| Additive noise mod $m$ | $C = \log m - H(Z)$, uniform input |
| Sum of channels | $2^C = 2^{C_1} + 2^{C_2}$ |
| Optimality check | $D(p(y \mid x)\,\Vert\,p^*(y)) = C$ for every input in use, $\le C$ for the others |
| Properties | $0 \le C \le \min\{\log\lvert\mathcal{X}\rvert, \log\lvert\mathcal{Y}\rvert\}$; $I(X;Y)$ is continuous and concave in $p(x)$ |
| Rate of a code | $R = \frac{\log M}{n}$ message bits per channel use, so $M = 2^{nR}$ |
| Joint AEP | true pair: jointly typical with probability $\to 1$; independent pair: about $2^{-nI(X;Y)}$ |
| Achievability | $R < C \Rightarrow$ codes exist with error $\to 0$ |
| Converse | error $\to 0 \Rightarrow R \leq C$; in general $P_e^{(n)} \ge 1 - \frac{C}{R} - \frac{1}{nR}$ |
| Processing the output | $\tilde Y = g(Y)$ cannot raise the capacity |
| Cascade of two channels | $C \le \min(C_1, C_2)$, with equality if a relay decodes and re-encodes |
| Feedback | $C_{\text{FB}} = C$ for DMCs |
| Noise with memory | capacity at least that of memoryless noise with the same per-symbol distribution |
| Source-channel separation | reliable if $H < C$, impossible if $H > C$ |

The main ideas in one paragraph: capacity is the logarithm of the number of distinguishable inputs, per channel use. Noise spreads each codeword into a cloud of about $2^{nH(Y|X)}$ possible outputs. Reliable decoding needs non-overlapping clouds, and about $2^{nI(X;Y)}$ of them fit among the $2^{nH(Y)}$ typical outputs. Random coding with jointly typical decoding shows that this many can actually be packed, and Fano's inequality shows that no code can pack more. The best input distribution turns $I(X;Y)$ into the capacity $C$.