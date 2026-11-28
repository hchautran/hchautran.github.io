---
title: 5. Channel Capacity
description: How much information can be reliably sent through a noisy channel? The definition of channel capacity, examples (BSC, BEC, Z-channel, noisy typewriter), symmetric channels, the channel coding theorem, Hamming codes, feedback, and source-channel separation.
date: 2026-11-19
lastmod: 2026-11-20
draft: false
tags:
  - information-theory
  - coding
  - channels
  - notes
---

When A sends a message to B, the message travels through something physical: a wire, a radio link, a hard disk. That medium adds noise. Bits get flipped, symbols get lost, signals get distorted. Communication has succeeded when **A and B agree on what was sent**.

Noise makes this hard for one specific reason: **confusion**. Call what the sender puts into the channel the **input**, and what the receiver sees the **output**. If two different inputs can produce the same output, the receiver who sees that output cannot tell which input was sent.

The cure is to stop using every possible input. Use only a subset of inputs that are so different from each other that noise cannot make one look like another. Then every output points back to exactly one input.

This has a price. Fewer usable inputs means fewer distinct messages, so each symbol we send carries less. The whole subject comes down to one question: **how many inputs can we keep while still making them impossible to confuse?** The answer is a number called the **channel capacity**.

### A first attempt: repetition

Suppose a channel flips each bit with probability $0.1$. To protect a bit, send it three times and let the receiver take a majority vote. The vote is wrong only when two or three copies are flipped, which happens with probability about $0.028$. This is the **error probability**: the chance that the receiver ends up with the wrong message. It is better than $0.1$.

But we now send three symbols to deliver one bit of message. (A **symbol** is one item sent through the channel. Here each symbol is a bit.) We say the **rate** is $\tfrac13$: one message bit per three symbols sent. Repeating five times lowers the error further and lowers the rate to $\tfrac15$.

> [!note] Rate, in one sentence
> The **rate** of a scheme is the number of message bits delivered per symbol sent through the channel. Sending raw bits has rate $1$. Repeating each bit three times has rate $\tfrac13$. Rate measures how much of what we send is message and how much is protection. It is not measured in seconds.

Repetition suggests an unavoidable trade-off: to push the error to zero, the rate must also go to zero. Shannon showed that this is false. Every channel has a number $C$, its capacity, such that:

- at any rate **below** $C$, the error probability can be made as small as we like;
- at any rate **above** $C$, errors cannot be avoided.

For the bit-flipping channel above, $C\approx 0.53$. We can get essentially perfect reliability while more than half of what we send is message, far better than repetition.

![Error probability against rate for a bit-flipping channel with flip probability 0.1. Repetition codes lower the error only by lowering the rate toward zero, while Shannon's theorem allows any rate below the capacity of about 0.53 with arbitrarily small error.](channel-repetition-vs-capacity.svg)

Each blue point is a repetition code. Moving down (fewer errors) forces us to the left (lower rate). Shannon's theorem says the whole shaded region is available: any rate to the left of $C$, with the error as far down as we like.

This note follows Chapter 7 of Cover & Thomas, *Elements of Information Theory* (second edition), referred to below as "the book".

> [!tip] How to read this note
> Each result is stated, then explained in plain words: what it says and why it is believable. The proofs and derivations are in collapsed boxes titled **Proof**. They are optional. You can skip all of them and still follow the note.

> [!note] What we use from earlier notes
> Every term below is used later. Each has a one-line reminder here and a full treatment in the linked note.
>
> - **Bits.** All logarithms are base 2, so information is measured in bits.
> - **Entropy** $H(X)$: the average uncertainty about $X$, in bits. A fair coin has $1$ bit. A variable with $k$ possible values has at most $\log k$ bits, reached when all values are equally likely (**uniform**). See [[entropy-relative-entropy-mutual-information|entropy and mutual information]].
> - **Binary entropy** $H(p)=-p\log p-(1-p)\log(1-p)$: the entropy of a coin that lands heads with probability $p$. It is $0$ at $p=0$ or $p=1$ and largest ($1$ bit) at $p=\tfrac12$.
> - **Conditional entropy** $H(Y|X)$: the uncertainty that remains about $Y$ once $X$ is known.
> - **Mutual information** $I(X;Y)=H(Y)-H(Y|X)$: the number of bits that knowing one variable tells us about the other. It is $0$ when they are independent.
> - **Typical sequences (the AEP).** A long sequence of $n$ independent draws of $X$ is almost certainly one of about $2^{nH(X)}$ "typical" sequences, all roughly equally likely. See [[asymptotic-equipartition-property|the asymptotic equipartition property]].
> - **Markov chain** $X \to Y \to Z$: $Z$ depends on $X$ only through $Y$. The **data processing inequality** then says $I(X;Z)\le I(X;Y)$: processing cannot create information. **Fano's inequality** says that if $X$ can be guessed from $Y$ with small error probability, then $H(X|Y)$ is small. See [[information-inequalities-data-processing-fano|inequalities, data processing and Fano]].
> - **Notation.** $X^n=(X_1,\ldots,X_n)$ is a block of $n$ symbols. *i.i.d.* means independent and identically distributed. Bernoulli($p$) is a bit that equals $1$ with probability $p$. $\oplus$ is addition modulo 2 (XOR), so $1\oplus 1=0$.

> [!tip] Source coding versus channel coding
> **Redundancy** means symbols that carry no new information, because they can be predicted from the others. Compression (source coding) **removes** redundancy. Channel coding **adds** redundancy back in a controlled way, so the receiver can undo the noise. Capacity tells us how little redundancy is enough.

---

## 1. The Model

### 1.1 The channel

A **discrete memoryless channel (DMC)** is described by three things:

- an input **alphabet** $\mathcal{X}$: the set of symbols we are allowed to send,
- an output alphabet $\mathcal{Y}$: the set of symbols that can be received,
- transition probabilities $p(y|x)$: the chance of receiving $y$ when we send $x$.

Sending one symbol through the channel is called one **channel use**.

It is convenient to collect the transition probabilities in a **transition matrix**, with one row per input and one column per output. The entry in row $x$ and column $y$ is $p(y|x)$, so every row sums to $1$. For the channel of the introduction, which flips a bit with probability $0.1$,

$$
p(y|x) = \begin{pmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{pmatrix}
\qquad
\begin{aligned} &\text{row 1: we sent } 0 \\ &\text{row 2: we sent } 1 \end{aligned}
$$

**Memoryless** means that each output depends only on the current input. The noise has no memory of earlier symbols. For $n$ uses,

$$
p(y^n | x^n) = \prod_{i=1}^n p(y_i | x_i).
$$

### 1.2 The communication system

![A communication system: message W goes through an encoder to produce X^n, passes through a noisy channel p(y|x), and the decoder estimates the message from Y^n.](channel-comm-system.svg)

Reading the picture from left to right:

1. A message $W$ is chosen uniformly from $\{1, 2, \ldots, M\}$.
2. The **encoder** turns it into a block of $n$ channel inputs, the **codeword** $X^n(W)$. The number $n$ is the **block length**. The list of all $M$ codewords is the **codebook**. Sender and receiver both know it.
3. The **channel** corrupts the codeword and outputs $Y^n$.
4. The **decoder** makes a guess $\hat{W} = g(Y^n)$.

An **error** occurs when $\hat{W} \neq W$. The codebook together with the decoding rule $g$ is called a **code**.

In the language of the introduction, the codebook *is* the subset of inputs we decided to keep. Out of all $|\mathcal{X}|^n$ possible input blocks, we use only $M$ of them, chosen so that noise rarely turns one into something that looks like another.

### 1.3 Rate and reliability

Two numbers describe how good a code is.

**Rate.** Choosing one of $M$ messages conveys $\log M$ bits. If that takes $n$ channel uses, the rate is

$$
R = \frac{\log M}{n}\quad\text{bits per channel use}.
$$

| Scheme | Messages $M$ | Channel uses $n$ | Rate $R$ |
|---|---|---|---|
| Send one raw bit | $2$ | $1$ | $1$ |
| Repeat a bit 3 times | $2$ | $3$ | $\tfrac13 \approx 0.33$ |
| Repeat a bit 5 times | $2$ | $5$ | $\tfrac15 = 0.2$ |
| Hamming code (Section 6) | $16$ | $7$ | $\tfrac47 \approx 0.57$ |

Turning the formula around, a code of rate $R$ and block length $n$ has $M=2^{nR}$ codewords. We call it a $(2^{nR}, n)$ code. This is a useful way to think about rate: **the number of usable messages grows exponentially with the block length, and the rate is the exponent.** Capacity will be the largest exponent that still allows reliable decoding.

**Reliability.** We use the worst case over messages, the maximal probability of error:

$$
\lambda^{(n)} = \max_{w}\Pr\bigl(\hat W \neq w \mid W = w\bigr).
$$

A rate $R$ is **achievable** if there are $(2^{nR}, n)$ codes whose error $\lambda^{(n)}$ goes to $0$ as the block length $n$ grows. Achievable means "we can communicate at this rate as reliably as we want, if we are willing to use long blocks."

---

## 2. Channel Capacity

There are two ways to define capacity. The point of the chapter is that they give the same number.

**What we want (operational capacity).** The largest achievable rate: the most message bits per channel use that can be delivered with error going to zero. This is the engineering question, but the definition gives no hint of how to compute it.

**What we can compute (information capacity).**

$$
\boxed{C = \max_{p(x)} I(X; Y)}
$$

where the maximum is over all input distributions $p(x)$. An **input distribution** says how often we use each input symbol. This is a formula we can evaluate from the transition probabilities alone.

Shannon's channel coding theorem (Section 5) says these two are **equal**. Until then, $C$ means the formula.

**How to read the formula.** $I(X;Y)$ is the number of bits we learn about the input by looking at the output, for one channel use. The channel $p(y|x)$ is fixed by physics. The only thing we control is how often we use each input symbol, which is $p(x)$. Capacity is what gets through when we make the best choice.

It helps to write

$$
I(X;Y) = \underbrace{H(Y)}_{\text{variety in the output}} - \underbrace{H(Y|X)}_{\text{variety caused by noise}}.
$$

Some of the randomness we see at the output comes from our choice of input, and some comes from noise. Subtracting the noise part leaves the part that carries our message. Almost every capacity calculation below follows the same recipe:

1. Compute $H(Y|X)$, the uncertainty the noise adds.
2. Make $H(Y)$ as large as possible by choosing $p(x)$.

> [!note]- Properties of capacity
> - $C \ge 0$, because mutual information is never negative.
> - $C \le \log|\mathcal{X}|$ and $C \le \log|\mathcal{Y}|$, because $I(X;Y)$ cannot exceed the entropy of either variable. A binary-input channel can never carry more than 1 bit per use.
> - $I(X;Y)$ is a continuous and **concave** function of $p(x)$. Concave means shaped like a single hill, with no separate smaller peaks. So a maximum exists, and any local maximum is the global one. Setting a derivative to zero is safe.
> - In general there is no closed formula for $C$. It is found numerically, by iterative methods such as the Blahut-Arimoto algorithm. The channels in this note are special because symmetry lets us solve them by hand.

---

## 3. First Examples

The first three examples have no real confusion at all. They show what capacity is counting before any calculation gets in the way.

### 3.1 Noiseless binary channel

The output equals the input, $Y = X$. One error-free bit goes through per use, so the capacity should be 1 bit. The formula agrees: there is no noise, so $H(Y|X)=0$ and

$$
C = \max_{p(x)} H(X) = 1 \text{ bit},
$$

achieved by the **uniform input** $p(0) = p(1) = \tfrac{1}{2}$, which uses every input symbol equally often.

### 3.2 A channel that looks noisy but is not

Input $0$ produces output $1$ or $2$ at random. Input $1$ produces output $3$ or $4$ at random.

![A channel with two inputs and four outputs. Input 0 leads to output 1 or 2, input 1 leads to output 3 or 4. The two groups of outputs do not overlap.](channel-nonoverlapping.svg)

The output is random, so the channel is "noisy". But the two inputs can never be confused: outputs $1$ and $2$ can only come from input $0$, and outputs $3$ and $4$ only from input $1$. Every bit is recovered without error, and the capacity is again **1 bit**.

The lesson: **randomness alone does not hurt. Only overlap does.** What matters is whether different inputs can lead to the same output.

### 3.3 Noisy typewriter

A typewriter has 26 keys. Pressing a key prints either that letter or the next one in the alphabet (Z wraps around to A), each with probability $\tfrac12$.

![Noisy typewriter channel: each input letter is printed correctly or shifted to the next letter, each with probability one half.](channel-noisy-typewriter.svg)

Now there is real confusion: a printed B could have come from key A or key B. But we can remove the confusion by using only every other key: A, C, E, .... Pressing A prints A or B; pressing C prints C or D. The possible outputs of different keys never overlap, so the receiver always knows which key was pressed.

![Zero-error code for the noisy typewriter: only the keys A, C, E are used. A prints A or B, C prints C or D, E prints E or F, so the groups of possible outputs never overlap.](channel-typewriter-code.svg)

That is 13 perfectly distinguishable inputs, or $\log 13 \approx 3.70$ bits per use, with **zero** error. By restricting the inputs we turned the noisy typewriter into the channel of Section 3.2.

The formula gives the same number. Each key creates exactly one bit of uncertainty, so $H(Y|X) = 1$. The output has 26 possible values, so $H(Y) \le \log 26$, with equality for a uniform input. Hence

$$
C = \max_{p(x)} \bigl[H(Y) - H(Y|X)\bigr] = \log 26 - 1 = \log 13 .
$$

> [!tip] The idea to carry forward
> Reliable communication means choosing inputs whose possible outputs do not overlap. Section 5 shows that, over long blocks, **every channel behaves like a noisy typewriter**.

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

### 3.4 Binary symmetric channel (BSC)

Each bit is flipped independently with probability $p$. This is the simplest model of a channel with errors.

![Binary symmetric channel: input 0 or 1 passes through correctly with probability 1-p, or flips to the other value with probability p.](channel-bsc.svg)

Unlike the typewriter, there is no trick with a single use: both inputs can produce both outputs, so they always overlap. Worse, the received bits do not show *where* the errors happened. In a sense every received bit is unreliable. It is not obvious that anything can be sent reliably. Still, the formula gives a positive number:

$$
\boxed{C_{\text{BSC}} = 1 - H(p)}
$$

Here $H(p)$ is the binary entropy: the uncertainty, in bits, of a coin that lands heads with probability $p$.

**What it means.** Each use of the channel could carry $1$ bit if there were no noise. The noise decides, for every bit, "flip or not", and that decision is a coin with bias $p$, worth $H(p)$ bits of uncertainty. The capacity is what is left after paying for that uncertainty:

$$
\underbrace{1}_{\text{what a binary symbol can carry}} - \underbrace{H(p)}_{\text{what the noise scrambles}} .
$$

Another way to say it: if someone told the receiver exactly which bits were flipped, they would need about $H(p)$ bits per symbol to do so. That is the amount of information the noise destroys.

> [!note]- Proof: capacity of the BSC
> Follow the recipe from Section 2.
>
> 1. *Noise.* Whatever we send, the output is "right" with probability $1-p$ and "wrong" with probability $p$. So $H(Y|X) = H(p)$, no matter which $p(x)$ we choose.
> 2. *Output.* $Y$ is binary, so $H(Y) \le 1$. A uniform input gives a uniform output, which reaches $H(Y)=1$.
>
> Together,
> $$I(X;Y) = H(Y) - H(p) \leq 1 - H(p),$$
> with equality for the uniform input.

![Capacity of the binary symmetric channel as a function of the flip probability p. The curve equals 1 at p = 0 and p = 1, and drops to 0 at p = 1/2.](channel-bsc-capacity-curve.svg)

**Sanity checks.**

| Flip probability | Capacity | Why |
|---|---|---|
| $p = 0$ | $1$ bit | No noise. |
| $p = 0.1$ | $\approx 0.53$ bits | The example from the introduction. |
| $p = \tfrac12$ | $0$ bits | The output is a fair coin, independent of the input. |
| $p = 1$ | $1$ bit | Every bit is flipped, so the receiver flips it back. |

The last row is worth remembering: a channel that is *reliably wrong* is as good as one that is reliably right. What hurts is unpredictability.

### 3.5 Binary erasure channel (BEC)

Each bit either arrives intact or is **erased** with probability $\alpha$. An erased bit shows up as a special symbol $e$. Bits are lost, but never wrong, and the receiver knows exactly which positions were lost.

![Binary erasure channel: each input bit passes through with probability 1-alpha or is replaced by an erasure symbol e with probability alpha.](channel-bec.svg)

$$
\boxed{C_{\text{BEC}} = 1 - \alpha}
$$

**What it means.** A fraction $\alpha$ of the bits is lost, so at most a fraction $1-\alpha$ can get through. The result says that this obvious upper limit can actually be reached. That is the surprising part, because the sender does not know in advance which bits will be lost, and so cannot simply avoid them.

> [!note]- Proof: capacity of the BEC
> Let $\pi = \Pr(X = 1)$ and follow the recipe.
>
> 1. *Noise.* Given the input, the only uncertainty is "erased or not", so $H(Y|X) = H(\alpha)$.
> 2. *Output.* There are three output symbols, so one might hope for $H(Y) = \log 3$. No input distribution achieves that, because we do not control how often $e$ appears. Instead, describe $Y$ in two stages. First, was it erased? That costs $H(\alpha)$ bits. Second, if it was not erased (probability $1-\alpha$), which bit was it? That costs $H(\pi)$ bits. So $H(Y) = H(\alpha) + (1-\alpha)H(\pi)$.
>
> Subtracting,
> $$I(X;Y) = H(\alpha) + (1-\alpha)H(\pi) - H(\alpha) = (1-\alpha)H(\pi),$$
> which is largest at $\pi = \tfrac{1}{2}$, giving $C = 1 - \alpha$.

> [!note] Knowing where the damage is
> Compare the two channels at the same damage level of 10%. The erasure channel with $\alpha = 0.1$ has $C = 0.9$. The symmetric channel with $p = 0.1$ has $C \approx 0.53$. Losing a bit costs much less than flipping it, because an erasure tells the receiver *where* the problem is. On the BSC the receiver must spend information figuring that out.

### 3.6 The Z-channel: when uniform input is not best

In every channel so far, the uniform input was optimal. That happened because those channels treat every input in the same way. It is not a general rule. In the Z-channel (Problem 7.8 in the book), input $0$ is always received correctly, while input $1$ is received as $0$ or $1$ with probability $\tfrac12$ each. Its transition matrix (row 1 for input $0$, row 2 for input $1$) is

$$
p(y|x) = \begin{pmatrix} 1 & 0 \\ 1/2 & 1/2 \end{pmatrix}.
$$

![Z-channel: input 0 always maps to output 0, input 1 maps to output 0 or 1 each with probability one half.](channel-z-channel.svg)

> [!exercise] HW4 Problem 4: The Z-channel (book Problem 7.8)
> The Z-channel has binary input and output alphabets and transition probabilities $p(y|x)$ given by the matrix
> $$Q = \begin{pmatrix} 1 & 0 \\ 1/2 & 1/2 \end{pmatrix}, \qquad x, y \in \{0, 1\}.$$
> Find the capacity of the Z-channel and the maximizing input probability distribution.

> [!note]- Solution to Problem 4
> Let $\pi = \Pr(X=1)$ and follow the recipe.
>
> 1. *Noise.* Input $0$ produces no uncertainty. Input $1$ produces one full bit of uncertainty. So $H(Y|X) = (1-\pi)\cdot 0 + \pi \cdot 1 = \pi$.
> 2. *Output.* $\Pr(Y=1) = \pi/2$, so $H(Y) = H(\pi/2)$.
>
> $$I(X;Y) = H(\pi/2) - \pi.$$
>
> Set the derivative to zero, using $H'(q) = \log\frac{1-q}{q}$:
> $$\frac12\log\frac{1-\pi/2}{\pi/2} - 1 = 0 \quad\Longrightarrow\quad \frac{1-\pi/2}{\pi/2} = 4 \quad\Longrightarrow\quad \pi^* = \frac25 .$$
>
> The maximizing input distribution is $\Pr(X=0) = \tfrac35$, $\Pr(X=1) = \tfrac25$, and
> $$C = H(1/5) - \tfrac25 = \log 5 - 2 \approx 0.322 \text{ bits}.$$

**The answer.** The capacity is $\log 5 - 2 \approx 0.322$ bits, reached when $1$ is sent with probability $\pi = \tfrac25$. The curve below shows the information that gets through for every choice of $\pi$.

![Mutual information of the Z-channel as a function of the probability of sending 1. The curve peaks at 0.4 with value about 0.322 bits; the uniform input at 0.5 gives about 0.311 bits.](channel-z-mutual-information.svg)

The best input uses the noisy symbol $1$ only $40\%$ of the time. A uniform input would give $H(1/4)-\tfrac12\approx 0.311$ bits, slightly less. When one input is noisier than the others, it pays to use it less often.

---

## 4. Symmetric Channels: A Shortcut

For the BSC and the noisy typewriter, step 1 of the recipe was easy because every input "sees the same noise", and step 2 was easy because a uniform input made the output uniform. Whenever both of these hold, the capacity can be read directly off the transition matrix.

Recall the transition matrix from Section 1.1: one row per input $x$, one column per output $y$. For example,

$$
p(y|x) = \begin{pmatrix} 0.3 & 0.2 & 0.5 \\ 0.5 & 0.3 & 0.2 \\ 0.2 & 0.5 & 0.3 \end{pmatrix}.
$$

Every row contains the numbers $0.3, 0.2, 0.5$ in some order, and so does every column.

A **permutation** of a list is the same numbers in a different order.

- **Symmetric:** the rows are permutations of each other, and the columns are permutations of each other. The matrix above is symmetric.
- **Weakly symmetric:** the rows are permutations of each other, and all column sums $\sum_x p(y|x)$ are equal. This asks less of the columns. For example,

$$
p(y|x) = \begin{pmatrix} 1/3 & 1/6 & 1/2 \\ 1/3 & 1/2 & 1/6 \end{pmatrix}
$$

is weakly symmetric (each column sums to $\tfrac23$) but not symmetric.

Every symmetric channel is weakly symmetric. For a weakly symmetric channel whose rows are permutations of a vector $\mathbf{r}$,

$$
\boxed{C = \log|\mathcal{Y}| - H(\mathbf{r})}
$$

and the **uniform input** achieves it.

**What it means.** In a weakly symmetric channel every input suffers exactly the same amount of noise, so there is no reason to favour one input over another: use them all equally. The formula is then the same subtraction as for the BSC:

$$
\underbrace{\log|\mathcal{Y}|}_{\text{the most the output can carry}} - \underbrace{H(\mathbf{r})}_{\text{what the noise scrambles}} .
$$

The noise cost $H(\mathbf{r})$ is simply the entropy of one row of the matrix, which you can read off without any optimization.

> [!note]- Proof: capacity of a weakly symmetric channel
> 1. *Noise.* Every row has the same entries in some order, so every input creates the same uncertainty: $H(Y|X) = H(\mathbf{r})$ for any $p(x)$.
> 2. *Output.* $H(Y) \le \log|\mathcal{Y}|$, with equality when $Y$ is uniform. With a uniform input, $p(y) = \frac{1}{|\mathcal{X}|}\sum_x p(y|x)$, which is the same for every $y$ because the column sums are equal.
>
> So $I(X;Y) = H(Y) - H(\mathbf{r}) \le \log|\mathcal{Y}| - H(\mathbf{r})$, with equality for the uniform input.

**Using it.**

| Channel | Row $\mathbf{r}$ | Capacity |
|---|---|---|
| The $3\times 3$ matrix above | $(0.3, 0.2, 0.5)$ | $\log 3 - H(0.3, 0.2, 0.5) \approx 0.10$ bits |
| The $2\times 3$ matrix above | $(\tfrac13, \tfrac16, \tfrac12)$ | $\log 3 - H(\tfrac13, \tfrac16, \tfrac12) \approx 0.13$ bits |
| BSC | $(1-p,\ p)$ | $1 - H(p)$ |
| Noisy typewriter | $(\tfrac12, \tfrac12, 0, \ldots, 0)$ | $\log 26 - 1$ |
| Additive noise, $Y = X + Z \bmod c$ | distribution of $Z$ | $\log c - H(Z)$ |

In the last row, addition "mod $c$" wraps around like a clock: after $c-1$ comes $0$. The noisy typewriter is the case $c = 26$, where the noise $Z$ is $0$ or $1$ with probability $\tfrac12$ each.

The BEC and the Z-channel are not weakly symmetric, which is why they needed a separate calculation.

> [!exercise] HW4 Problem 1: Channel capacity (book Problem 7.18)
> Calculate the capacity of the following channels with probability transition matrices.
>
> **(a)** $\mathcal{X} = \mathcal{Y} = \{0, 1, 2\}$
> $$p(y|x) = \begin{pmatrix} 1/3 & 1/3 & 1/3 \\ 1/3 & 1/3 & 1/3 \\ 1/3 & 1/3 & 1/3 \end{pmatrix}$$
>
> **(b)** $\mathcal{X} = \mathcal{Y} = \{0, 1, 2\}$
> $$p(y|x) = \begin{pmatrix} 1/2 & 1/2 & 0 \\ 0 & 1/2 & 1/2 \\ 1/2 & 0 & 1/2 \end{pmatrix}$$
>
> **(c)** $\mathcal{X} = \mathcal{Y} = \{0, 1, 2, 3\}$
> $$p(y|x) = \begin{pmatrix} p & 1-p & 0 & 0 \\ 1-p & p & 0 & 0 \\ 0 & 0 & q & 1-q \\ 0 & 0 & 1-q & q \end{pmatrix}$$

> [!note]- Solution to Problem 1(a)
> The channel is symmetric with $\mathbf{r}=(\tfrac13,\tfrac13,\tfrac13)$, so $C = \log 3 - \log 3 = 0$.
>
> This makes sense: all rows are identical, so the output has the same distribution whatever we send. Every input is confused with every other input, and the channel is useless.

> [!note]- Solution to Problem 1(b)
> Every row and every column is a permutation of $(\tfrac12, \tfrac12, 0)$, so the channel is symmetric and
> $$C = \log 3 - H(\tfrac12,\tfrac12,0) = \log 3 - 1 \approx 0.585 \text{ bits},$$
> achieved by the uniform input. This is a noisy typewriter with three keys.

> [!note]- Solution to Problem 1(c)
> The matrix has two blocks. Inputs $\{0,1\}$ form a binary symmetric channel, and so do inputs $\{2,3\}$. Since $H(p) = H(1-p)$, their capacities are $C_1 = 1-H(p)$ and $C_2 = 1-H(q)$. Outputs from different blocks never mix, so the receiver always knows **which block** was used. That choice carries information too.
>
> Let $\pi$ be the probability of using block 1. The information splits into "which block" plus "what was sent inside the block":
> $$I(X;Y) = H(\pi) + \pi\, I_1 + (1-\pi)\, I_2 \le H(\pi) + \pi C_1 + (1-\pi) C_2,$$
> with equality when the input is uniform inside each block.
>
> Setting the derivative in $\pi$ to zero gives $\log\frac{1-\pi}{\pi} = C_2 - C_1$, so $\pi^* = \dfrac{2^{C_1}}{2^{C_1}+2^{C_2}}$ and
> $$C = \log\bigl(2^{C_1} + 2^{C_2}\bigr) = \log\bigl(2^{1-H(p)} + 2^{1-H(q)}\bigr).$$
>
> *Checks.* If $p=q=1$, then $C=\log 4 = 2$ bits (a noiseless four-symbol channel). If $p=q=\tfrac12$, then $C = \log 2 = 1$ bit: the bits inside each block are destroyed, but the choice of block still gets through. Note that $C$ is larger than $\max\{C_1, C_2\}$.

---

## 5. The Channel Coding Theorem

So far $C$ is the answer to an optimization problem. The channel coding theorem says it is also the answer to the engineering question from the introduction.

### 5.1 Statement

> **Theorem (Shannon's channel coding theorem).**
>
> *Achievability.* Every rate $R < C$ is achievable: there are $(2^{nR}, n)$ codes with maximal error $\lambda^{(n)} \to 0$.
>
> *Converse.* If a sequence of $(2^{nR}, n)$ codes has $\lambda^{(n)} \to 0$, then $R \leq C$.

![The capacity C is a sharp threshold: rates below C allow arbitrarily small error probability, while rates above C force the error probability up.](channel-capacity-region.svg)

The two halves have standard names. **Achievability** is the positive half: good codes exist below $C$. The **converse** is the negative half: nothing works above $C$.

In words, capacity is a sharp threshold:

- **Below $C$:** the error can be made as small as we like by using longer blocks. We do not have to lower the rate toward zero.
- **Above $C$:** the error probability stays **bounded away from zero**, meaning it cannot drop below some fixed positive number, however clever the code.

Compare this with the repetition code from the introduction: for the BSC with $p = 0.1$, repetition gets error $0.028$ at rate $\tfrac13$. The theorem promises error as close to $0$ as we want at any rate below $0.53$.

### 5.2 Why this is surprising, and the three ideas behind it

The result goes against intuition. If the channel makes errors, how can we correct all of them? Any extra symbols we send for correction pass through the same channel and are damaged too, and so on without end.

Shannon's way out rests on three ideas. Each one relaxes the problem a little.

1. **Accept a tiny error probability.** We do not ask for zero errors, only for an error probability below any target we name, such as one in a billion.
2. **Use the channel many times.** Over a long block, the law of large numbers makes the noise predictable in aggregate. A BSC with $p = 0.1$ flips *about* $10\%$ of a long block, almost never $30\%$. We do not know which bits flip, but we know roughly how many.
3. **Pick the code at random and average.** Instead of designing a clever code, choose the codewords by flipping coins and compute the average error over all such choices. If the average is small, at least one specific code must be good.

### 5.3 Why $I(X;Y)$? A counting argument

The noisy typewriter worked because we picked inputs with non-overlapping outputs. The key claim is that over long blocks, any channel looks like that.

![Jointly typical decoding: each codeword X^n maps to about 2^nH(Y|X) possible output sequences. The total number of typical Y sequences is 2^nH(Y), giving room for about 2^nI(X;Y) distinguishable codewords.](channel-jointly-typical.svg)

> [!note] Reminder: typical sequences
> Flip a coin with heads probability $p$ a large number $n$ of times. In principle any of the $2^n$ sequences can occur. In practice we almost always see one with about $np$ heads. These are the **typical** sequences. There are about $2^{nH(p)}$ of them, far fewer than $2^n$ unless the coin is fair. In general, $n$ independent draws of $X$ produce one of about $2^{nH(X)}$ typical sequences.

Send a long codeword $x^n$. The noise makes the exact output unpredictable, but by idea 2 the output almost surely falls in a set of about $2^{nH(Y|X)}$ "likely" sequences. Think of this set as a **cloud** around the codeword.

- On the typewriter with $n=1$, the cloud of key A is $\{A, B\}$.
- On a BSC, the output differs from the codeword in about $np$ positions. The number of ways to choose which positions is about $2^{nH(p)}$, and $H(p)$ is exactly $H(Y|X)$ for this channel. So the cloud contains about $2^{nH(p)}$ sequences.

Meanwhile, the outputs we ever expect to see form a set of about $2^{nH(Y)}$ typical sequences.

To decode without confusion, the clouds of different codewords must not overlap. The number of disjoint clouds that fit is at most

$$
\frac{2^{nH(Y)}}{2^{nH(Y|X)}} = 2^{n[H(Y)-H(Y|X)]} = 2^{nI(X;Y)}.
$$

So we can hope for about $2^{nI(X;Y)}$ distinguishable codewords. Since $M = 2^{nR}$, that is a rate of $R = I(X;Y)$. Choosing the best $p(x)$ gives $C$.

For the noisy typewriter with $n=1$ this count is exact: 26 outputs, clouds of size 2, hence 13 codewords.

### 5.4 Jointly typical sequences

The counting argument talks about an output "lying in the cloud" of a codeword. The precise version of that idea is joint typicality.

Two sequences $(x^n, y^n)$ are **jointly typical** if they look like a typical input-output pair of the channel: $x^n$ is typical, $y^n$ is typical, and the pair is typical for the joint distribution $p(x,y)$. Informally, "$y^n$ lies in the cloud of $x^n$."

> **Theorem (joint AEP).** For long blocks:
>
> 1. A pair $(X^n, Y^n)$ drawn from $p(x,y)$, such as a codeword and the output it actually produced, is jointly typical with probability close to $1$.
> 2. There are about $2^{nH(X,Y)}$ jointly typical pairs.
> 3. If $\tilde X^n$ and $\tilde Y^n$ are drawn **independently** (with the right individual statistics), they are jointly typical with probability only about $2^{-nI(X;Y)}$.

**What it means.** The theorem gives the decoder a test that separates the true codeword from every other one.

- Part 1 says the true codeword passes the test: the output almost always looks like something that codeword would produce.
- Part 3 says an unrelated codeword fails the test, except with a probability that shrinks exponentially in $n$. An unrelated sequence can look like a plausible input on its own, but it rarely matches the received sequence position by position the way a real input-output pair does.
- The exponent in part 3 is $I(X;Y)$. The more the output depends on the input, the harder it is for an impostor to pass by luck.

This also explains the count from Section 5.3 once more. If each impostor passes with probability $2^{-nI(X;Y)}$, we can afford about $2^{nI(X;Y)}$ codewords before an impostor is likely to appear.

> [!note]- Proof: the joint AEP
> Formally, the jointly typical set $A_\epsilon^{(n)}$ contains the pairs $(x^n, y^n)$ whose three empirical entropies are within $\epsilon$ of the true ones:
> $$\Bigl|-\tfrac1n \log p(x^n) - H(X)\Bigr| < \epsilon,\qquad \Bigl|-\tfrac1n \log p(y^n) - H(Y)\Bigr| < \epsilon,\qquad \Bigl|-\tfrac1n \log p(x^n,y^n) - H(X,Y)\Bigr| < \epsilon .$$
>
> **Part 1.** $-\frac1n\log p(X^n) = \frac1n\sum_i -\log p(X_i)$ is an average of i.i.d. terms with mean $H(X)$, so by the law of large numbers it is within $\epsilon$ of $H(X)$ with probability close to $1$. The same holds for $Y^n$ and for the pair. For large $n$ each of the three conditions fails with probability below $\epsilon/3$, so all three hold with probability at least $1-\epsilon$.
>
> **Part 2.** Every jointly typical pair has probability at least $2^{-n(H(X,Y)+\epsilon)}$, and the probabilities sum to at most $1$:
> $$1 \ge \sum_{A_\epsilon^{(n)}} p(x^n,y^n) \ge |A_\epsilon^{(n)}|\; 2^{-n(H(X,Y)+\epsilon)} \quad\Longrightarrow\quad |A_\epsilon^{(n)}| \le 2^{n(H(X,Y)+\epsilon)} .$$
>
> **Part 3.** For independent $\tilde X^n, \tilde Y^n$, add up $p(x^n)p(y^n)$ over the typical pairs. Each $p(x^n) \le 2^{-n(H(X)-\epsilon)}$ and each $p(y^n) \le 2^{-n(H(Y)-\epsilon)}$, so
> $$\Pr\bigl((\tilde X^n,\tilde Y^n)\in A_\epsilon^{(n)}\bigr) \le 2^{n(H(X,Y)+\epsilon)}\, 2^{-n(H(X)-\epsilon)}\, 2^{-n(H(Y)-\epsilon)} = 2^{-n(I(X;Y)-3\epsilon)} .$$
>
> *From the receiver's side.* Fix the received sequence $y^n$. About $2^{nH(X|Y)}$ input sequences are jointly typical with it, out of about $2^{nH(X)}$ typical inputs in total. A randomly chosen input lands among them with probability $2^{nH(X|Y)}/2^{nH(X)} = 2^{-nI(X;Y)}$, the same answer.

### 5.5 Achievability: good codes exist below $C$

**What it says.** For any rate $R < C$ there are codes of that rate whose error probability is as small as we like, provided the blocks are long enough.

**Why it is true, in three sentences.** Pick $2^{nR}$ codewords at random. The decoder outputs the one codeword that is jointly typical with what it received. By the joint AEP the true codeword passes this test, and the chance that *any* of the $2^{nR}$ wrong ones passes is about

$$
2^{nR}\cdot 2^{-nI(X;Y)} = 2^{-n(I(X;Y) - R)},
$$

which shrinks to zero exactly when $R < I(X;Y)$.

That is the whole argument: the rate $R$ counts how many impostors there are, the mutual information $I(X;Y)$ controls how unlikely each one is, and reliability is possible as long as the first number is smaller than the second.

> [!note]- Proof sketch: achievability
> **Step 1: Random codebook.** Fix an input distribution $p(x)$. Generate $2^{nR}$ codewords, drawing every symbol of every codeword independently from $p(x)$. Reveal the codebook to both sender and receiver.
>
> **Step 2: Encoding.** To send message $w$, transmit the codeword $X^n(w)$.
>
> **Step 3: Decoding.** After receiving $Y^n$, look for a codeword that is jointly typical with $Y^n$. If there is exactly one, output its index. Otherwise declare an error.
>
> **Step 4: Error analysis.** The decoder can fail in two ways.
>
> - *The true codeword is not jointly typical with $Y^n$.* By part 1 of the joint AEP this has probability close to $0$ for large $n$.
> - *Some wrong codeword is jointly typical with $Y^n$.* A wrong codeword was generated independently of $Y^n$, so by part 3 each one qualifies with probability about $2^{-nI(X;Y)}$. There are fewer than $2^{nR}$ wrong codewords, so by the **union bound** (the probability that at least one of several events happens is at most the sum of their probabilities) this failure has probability at most about $2^{nR}\cdot 2^{-nI(X;Y)} = 2^{-n(I(X;Y) - R)}$, which goes to $0$ when $R < I(X;Y)$.
>
> Taking $p(x)$ to be the **capacity-achieving distribution** $p^*(x)$, the one that attains the maximum in the definition of $C$, makes this work for every $R < C$.
>
> **Step 5: From random codes to one good code.** The analysis bounds the error *averaged* over all random codebooks. If the average is small, at least one specific codebook is at least that good. In that codebook, throw away the worse half of the codewords. The remaining ones all have small error, so the *maximal* error is small. Halving the codebook changes the rate from $R$ to $R - \tfrac1n$, which is negligible.

> [!note] Random coding is a proof technique, not a design
> Nobody transmits with a random codebook. Randomness is used only to show that a good code *exists* without having to construct it. The proof does not tell us how to find a practical one: a random codebook has $2^{nR}$ entries and no structure, so decoding means searching an exponentially large table. Finding structured codes that are easy to decode and still approach capacity became the field of coding theory (Section 6).

### 5.6 Converse: nothing works above $C$

**What it says.** If a family of codes has error probability going to zero, its rate is at most $C$. More precisely, every code of rate $R$ and block length $n$ has error probability

$$
P_e^{(n)} \ge 1 - \frac{C}{R} - \frac{1}{nR},
$$

where $P_e^{(n)} = \Pr(\hat W \ne W)$ for a uniformly chosen message.

**What it means.** This is bookkeeping about bits.

- The message contains $nR$ bits, because it is one of $2^{nR}$ equally likely values.
- Each channel use can deliver at most $C$ bits about the input, so $n$ uses deliver at most $nC$ bits. Using the channel many times does not create extra capacity.
- For the receiver to recover the message, essentially all $nR$ bits must arrive. So $nR \le nC$.

If $R > C$, the message holds more bits than the channel can deliver, and the missing fraction shows up as errors. The bound says the error probability is at least about $1 - C/R$. At a rate of twice the capacity, the decoder is wrong at least half the time.

Two refinements complete the picture:

- This statement is called the *weak* converse. A *strong* converse also holds: above capacity the error probability does not just stay positive, it goes to $1$ as $n$ grows. That is the curve drawn in the figure of Section 5.1.
- The role of **Fano's inequality** in the proof is to handle "almost no errors" in place of "no errors": if the decoder is rarely wrong, then almost all of the $nR$ message bits must have reached it.

> [!note]- Proof sketch: converse
> **Warm-up: zero-error codes.** Suppose a $(2^{nR}, n)$ code never makes an error. The message is uniform over $2^{nR}$ values, so $H(W) = nR$. Since the receiver recovers $W$ exactly from $Y^n$, nothing about $W$ remains unknown: $H(W|Y^n) = 0$. Then
> $$nR = H(W) = \underbrace{H(W|Y^n)}_{=\,0} + I(W;Y^n) = I(W;Y^n) \overset{(a)}{\le} I(X^n;Y^n) \overset{(b)}{\le} nC .$$
>
> - (a) is the data processing inequality. $W \to X^n \to Y^n$ is a Markov chain: the output depends on the message only through the codeword. So the output cannot know more about the message than about the codeword.
> - (b) says that $n$ uses of a memoryless channel carry at most $n$ times the single-use maximum:
> $$I(X^n;Y^n) = H(Y^n) - \sum_{i=1}^n H(Y_i|X_i) \le \sum_{i=1}^n \bigl[H(Y_i) - H(Y_i|X_i)\bigr] = \sum_{i=1}^n I(X_i;Y_i) \le nC.$$
>
> Dividing by $n$ gives $R \le C$.
>
> **The general case.** Now allow a small error probability $P_e^{(n)}$. The only change is that $H(W|Y^n)$ is no longer exactly zero. Fano's inequality says it is still small when errors are rare:
> $$H(W|Y^n) \leq 1 + P_e^{(n)}\, nR .$$
>
> Repeating the chain with this term in place of $0$ and dividing by $n$,
> $$R \le \frac1n + P_e^{(n)} R + C .$$
>
> If $P_e^{(n)} \to 0$ as $n\to\infty$, this leaves $R \le C$. Rearranged, the same inequality is $P_e^{(n)} \ge 1 - \frac{C}{R} - \frac{1}{nR}$.

### 5.7 What a capacity-achieving code looks like

The proof of the converse is a chain of three inequalities. A code that reaches capacity must make all of them nearly **tight**, that is, hold with almost equality. Reading off what that requires tells us what such a code looks like.

- Fano's term is nearly zero: the output determines the message.
- $H(Y^n) \approx \sum_i H(Y_i)$: the output symbols look independent of each other.
- $I(X_i;Y_i) \approx C$: each position of the codebook uses the input symbols with the capacity-achieving frequencies $p^*(x)$.

So to an observer, the output of a good code looks like pure i.i.d. noise drawn from $p^*(y)$, the output distribution that $p^*(x)$ produces, even though it is carrying a message. For the BSC, the output of a good code looks like fair coin flips. The typewriter code of Section 3.3 is a clean example: with the 13 keys used equally often, the printed letter is uniform over all 26 letters.

In the cloud picture: at rates close to $C$, the clouds cover almost all of the typical outputs with almost no gaps. Above $C$ there is no room left, the clouds must overlap, and errors become unavoidable.

---

## 6. A Real Code: Hamming (7,4)

The theorem promises good codes but does not hand us one. Here is the simplest clever code, to make "adding redundancy in a controlled way" concrete.

**Repetition** protects each bit separately. To send $1$, send $111$. It is simple but wasteful: two thirds of what we send is protection.

**Parity checks** are smarter. The **parity** of a group of bits says whether it contains an even or an odd number of $1$s. Instead of copying a bit, append a *check bit* that makes the number of $1$s in some group of bits even. If one bit in the group flips, the count becomes odd and we know something went wrong. A single check bit detects an error but cannot say where it is.

**The Hamming code** uses three check bits that cover *overlapping* groups of four message bits. Draw three overlapping circles and place the seven bits as shown: four message bits $d_1, \ldots, d_4$ in the overlaps, three check bits $p_1, p_2, p_3$ in the outer parts. Choose each check bit so that its circle contains an even number of $1$s.

![The Hamming (7,4) code drawn as three overlapping circles. Left: message 1011 with check bits 010 so that every circle has an even number of ones. Right: after one bit is flipped, circles A and C have odd parity and B is even, which identifies the flipped bit.](channel-hamming-venn.svg)

**Decoding.** The receiver recomputes the three parities. If one bit was flipped, the circles containing that bit become odd. Each of the seven positions lies in a different combination of circles, so the pattern of odd circles points to exactly one bit. Flip it back.

In the figure, circles A and C are odd and B is even. The only bit that lies in A and C but not in B is $d_2$, so $d_2$ is the one that was flipped.

> [!note]- The same code as a matrix
> The book describes this code with a parity check matrix $H$ whose columns are all seven nonzero binary vectors of length 3:
> $$H = \begin{pmatrix} 0&0&0&1&1&1&1 \\ 0&1&1&0&0&1&1 \\ 1&0&1&0&1&0&1 \end{pmatrix}.$$
> The codewords are the 7-bit vectors $c$ with $Hc = 0$, using arithmetic modulo 2, where $1 + 1 = 0$. Each row of $H$ is one circle: it lists which bits that parity check covers. If bit $i$ is flipped, the receiver computes $H$ times the received word and gets the $i$-th column of $H$, which names the position of the error. The circles are a picture of the same three checks, with the bits arranged in a different order.

**Why it works, in the language of this note.** There are $2^4 = 16$ codewords of length 7. Any two of them differ in at least 3 positions (the *minimum distance* is 3). So if at most one bit is flipped, the received word is still closer to the true codeword than to any other. The "cloud" of a codeword is the codeword itself plus its 7 one-flip neighbours, 8 words in total. The 16 clouds do not overlap, and

$$
16 \times 8 = 128 = 2^7,
$$

so they fill the space of all 7-bit words exactly, with nothing wasted. This is the cloud-packing picture of Section 5.3 in miniature.

**How good is it?** Take a BSC with $p = 0.01$ and send 4 message bits.

| Scheme | Rate | Probability that the 4 bits arrive wrong |
|---|---|---|
| No coding | $1$ | $\approx 0.039$ |
| Repeat each bit 3 times | $0.33$ | $\approx 0.0012$ |
| Hamming (7,4) | $0.57$ | $\approx 0.0020$ |

The Hamming code gives about the same protection as repetition while sending far less redundancy. The capacity of this channel is $1 - H(0.01) \approx 0.92$, so in principle much better is possible.

**Toward capacity.** A Hamming code fixes only one error per block. For a BSC, reaching capacity means correcting about $np$ errors in a block of $n$ bits while keeping about $n(1 - H(p))$ of them as message. For decades no practical code came close. Turbo codes (1993) and low-density parity check (LDPC) codes, both decoded by passing "opinions" about each bit back and forth until they agree, finally did. They are used in mobile networks, WiFi and satellite links.

---

## 7. Feedback Does Not Increase Capacity

Suppose the receiver can tell the sender, instantly and without error, everything it has received so far. The sender may now choose $X_i$ using both the message $W$ and the past outputs $Y_1, \ldots, Y_{i-1}$. Surely this helps?

![A communication system with feedback: the channel output is sent back to the encoder, which sees all past outputs before choosing the next input.](channel-feedback.svg)

Write $C_{\text{FB}}$ for the capacity when this **feedback** is available: the largest rate achievable by codes that may use it.

> **Theorem.** For a discrete memoryless channel, $C_{\text{FB}} = C = \max_{p(x)} I(X; Y)$.

**What it means.** The noise in a memoryless channel is fresh on every use. Knowing how past symbols were corrupted says nothing about how the next one will be, so the sender cannot use that knowledge to squeeze more bits through each use. Every channel use still delivers at most $C$ bits, with or without feedback.

What feedback *can* do is tell the sender what the receiver is still missing. That changes how hard the job is, not how much can be sent.

> [!note]- Proof: feedback does not increase capacity
> Any code without feedback is also a feedback code that ignores the feedback, so $C_{\text{FB}} \ge C$.
>
> For the other direction, rerun the converse. One step must change: with feedback, $X^n$ is no longer a function of $W$ alone, so we bound $I(W;Y^n)$ directly instead of going through $I(X^n;Y^n)$:
> $$I(W; Y^n) = \sum_{i=1}^n \bigl[H(Y_i | Y^{i-1}) - H(Y_i | Y^{i-1}, W)\bigr].$$
>
> - Given $W$ and $Y^{i-1}$, the sender's next symbol $X_i$ is determined. Since the channel is memoryless, $Y_i$ then depends only on $X_i$, so $H(Y_i | Y^{i-1}, W) = H(Y_i | X_i)$.
> - Conditioning reduces entropy (knowing more never increases uncertainty), so $H(Y_i | Y^{i-1}) \le H(Y_i)$.
>
> Each term is therefore at most $H(Y_i) - H(Y_i|X_i) = I(X_i;Y_i) \le C$, so $I(W;Y^n) \le nC$. The rest of the converse (Fano's inequality) goes through unchanged and gives $R \le C$.

> [!note] Feedback still helps in practice
> Feedback cannot raise capacity, but it can make coding much **simpler**. On the binary erasure channel with feedback, just resend each erased bit until it gets through. Each bit takes $\frac{1}{1-\alpha}$ uses on average, which is rate $1-\alpha = C$, with no clever code at all.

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
> $$I(X^n;Y^n) = 1 + (n-2)H(p), \qquad \lim_{n\to\infty}\frac1n I(X^n;Y^n) = H(p).$$
>
> **(b)** $H(p) > 1 - H(p)$ whenever $H(p) > \tfrac12$, roughly $0.11 < p < 0.89$. This does not contradict the feedback theorem. $I(X^n;Y^n)$ is large because the inputs are *copies of the outputs*: the sender is feeding the channel's own noise back into it. That is information about the noise, not about a message. What the theorem bounds is $I(W;Y^n)$.
>
> **(c)** The message influences only $X_1$, one bit. So $I(W; Y^n) \leq H(W) \le 1$ and the rate $\frac1n I(W;Y^n) \to 0$. The scheme is useless for communication.

---

## 8. Source-Channel Separation

Now connect this note to the compression results from earlier notes. A source (speech, text, video) produces symbols with **entropy rate** $H$: on average, each symbol carries $H$ bits of information (see [[entropy-rates-stochastic-processes|entropy rates]]). We want to send them over a channel with capacity $C$ bits per use, one channel use per source symbol.

There are two ways to design the system:

- **One stage.** Map the source symbols directly to channel inputs with a single code tailored to both this source and this channel.
- **Two stages.** First compress the source to bits, ignoring the channel. Then protect those bits with a channel code, ignoring where the bits came from.

The two-stage design is far simpler, but it looks like it might lose something, because each stage is designed without knowing about the other. It does not.

> **Theorem (source-channel separation).** If $H < C$, the source can be sent with error probability going to zero. If $H > C$, it cannot.

**What it means.** $H$ is how many bits per symbol the source *produces*. $C$ is how many bits per use the channel can *deliver*. The theorem says that these two numbers are all that matters: the source fits through the channel exactly when it produces less than the channel can carry. Nothing else about the source or the channel plays a role.

It also says the simple two-stage design is as good as any design:

1. *Compress.* Squeeze $n$ source symbols down to about $nH$ bits.
2. *Protect.* Send those bits with a channel code of rate just above $H$ and below $C$.

![Separate source and channel coding: a source encoder compresses the data to bits, a channel encoder adds redundancy, the noisy channel corrupts the signal, a channel decoder recovers the bits, and a source decoder decompresses. The source code depends only on the source and the channel code only on the channel.](channel-source-channel-separation.svg)

So compression and error protection can be engineered **separately**, with bits as the common interface between them.

> [!note]- Proof sketch: source-channel separation
> Call the source symbols $V_1, V_2, \ldots$ with alphabet $\mathcal{V}$, and let $\hat V^n$ be the receiver's reconstruction of the block $V^n$.
>
> **Achievability ($H < C$).** By the AEP, almost all the probability sits on about $2^{n(H+\epsilon)}$ typical source sequences. Number them, which takes $n(H+\epsilon)$ bits, and treat any non-typical sequence as an error (probability at most $\epsilon$). Send the number with a channel code of rate $R = H + \epsilon < C$. By the channel coding theorem the number arrives correctly with probability at least $1 - \epsilon$. The total error probability is at most $2\epsilon$.
>
> **Converse ($H > C$ fails).** For any scheme, one-stage or two-stage,
> $$H \le \frac{H(V^n)}{n} = \frac1n H(V^n|\hat V^n) + \frac1n I(V^n;\hat V^n) \le \frac1n\bigl(1 + P_e^{(n)}\, n\log|\mathcal{V}|\bigr) + \frac1n I(X^n;Y^n) \le \frac1n + P_e^{(n)}\log|\mathcal{V}| + C .$$
> The second inequality uses Fano's inequality for the first term and data processing ($V^n \to X^n \to Y^n \to \hat V^n$) for the second. The last uses $I(X^n;Y^n) \le nC$ from the converse in Section 5.6. If $P_e^{(n)} \to 0$, this leaves $H \le C$.

> [!note] Practical implications
> Modern systems are built this way. A source coder (JPEG, H.265, Opus) compresses the data without knowing which channel it will travel over. A channel coder (LDPC or polar codes in WiFi and 5G) protects bits without knowing what they represent. The same network can carry speech, video or files because all of them are just bits.

> [!note]- Where separation needs care
> The theorem is about the limit of long blocks and a single sender and receiver.
> - Redundancy already present in the source can be useful. English text sent uncompressed over an erasure channel stays readable even with many letters missing. If the text is compressed first, a few uncorrected errors can ruin everything.
> - With several senders or receivers sharing a channel, separation can fail to be optimal.

Together the two theorems give the complete picture. Compression works because of the AEP: a source has only about $2^{nH}$ likely sequences, so $H$ bits per symbol are enough. Transmission works because of the joint AEP: the channel output is jointly typical with the codeword that was sent and almost never with any other, so up to about $2^{nC}$ codewords can be told apart.

---

## 9. Further Problems

### 9.1 Processing the output cannot help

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

### 9.2 Noise with memory

> [!exercise] HW4 Problem 5: Channels with memory have higher capacity (book Problem 7.3)
> Consider a binary symmetric channel with $Y_i = X_i \oplus Z_i$, where $\oplus$ is addition modulo 2 and $X_i, Y_i \in \{0,1\}$. Suppose that the noise bits have constant marginal probabilities $\Pr(Z_i = 1) = p = 1 - \Pr(Z_i = 0)$, but that $Z_1, Z_2, \ldots, Z_n$ are **not necessarily independent**. Assume that $Z^n$ is independent of the input $X^n$. Let $C = 1 - H(p)$. Show that
> $$\max_{p(x_1, x_2, \ldots, x_n)} I(X_1, X_2, \ldots, X_n;\, Y_1, Y_2, \ldots, Y_n) \geq nC.$$

> [!note]- Solution to Problem 5
> It is enough to exhibit one input distribution that reaches $nC$. Take $X_1, \ldots, X_n$ i.i.d. Bernoulli($\tfrac{1}{2}$).
>
> - *Noise.* Given $X^n$, the only uncertainty in $Y^n$ is the noise: $H(Y^n|X^n) = H(Z^n)$.
> - *Output.* $Y^n = X^n \oplus Z^n$ where $X^n$ is uniform and independent of $Z^n$. Adding a uniform independent block makes the result uniform, so $H(Y^n) = n$.
> - *Noise entropy.* $H(Z^n) \le \sum_i H(Z_i) = nH(p)$, with equality only when the $Z_i$ are independent.
>
> Therefore
> $$I(X^n; Y^n) = n - H(Z^n) \geq n - nH(p) = nC.$$
>
> When the noise bits are dependent, $H(Z^n) < nH(p)$ and the inequality is strict. Dependent noise is more predictable, and predictable noise is easier to fight. Among all noise with the same per-symbol flip probability, memoryless noise is the worst case.

### 9.3 Binary multiplier channel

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
> $$I(X;Y) = H(\alpha\pi) - \pi H(\alpha).$$
> Setting the derivative to zero gives $\log\frac{1-\alpha\pi}{\alpha\pi} = \frac{H(\alpha)}{\alpha}$. Solving for $\pi$, the maximizing distribution is
> $$\Pr(X=1) = \pi^* = \frac{1}{\alpha\bigl(1 + 2^{H(\alpha)/\alpha}\bigr)},$$
> and substituting back,
> $$C = \log\Bigl(1 + 2^{-H(\alpha)/\alpha}\Bigr).$$
> *Check.* For $\alpha = \tfrac12$ this gives $\pi^* = \tfrac25$ and $C = \log(1+\tfrac14) = \log 5 - 2$, matching the Z-channel of Section 3.6.
>
> **(b)** Now the receiver knows $Z$. When $Z = 0$, $Y=0$ whatever was sent, and nothing gets through. When $Z = 1$, $Y = X$ exactly. So
> $$I(X;Y,Z) = I(X;Y|Z) = \alpha H(X) \le \alpha,$$
> and $C = \alpha$ with a uniform input. With $Z$ visible, the channel behaves like an erasure channel with erasure probability $1-\alpha$.

### 9.4 Joint typicality for three variables

> [!exercise] HW4 Problem 8: Joint typicality for three variables
> Let $(X_i, Y_i, Z_i)$ be i.i.d. according to $p(x,y,z)$. The **empirical entropy** of a sequence is $-\frac1n\log p(x^n)$, its surprise per symbol. We say that $(x^n, y^n, z^n)$ is jointly typical, written $(x^n, y^n, z^n) \in A_\epsilon^{(n)}$, if the empirical entropies of all seven combinations ($X$, $Y$, $Z$, the three pairs, and the triple) are within $\epsilon$ of their true values. For example,
> $$\Bigl|-\tfrac1n \log p(x^n, y^n) - H(X,Y)\Bigr| < \epsilon \qquad\text{and}\qquad \Bigl|-\tfrac1n \log p(x^n, y^n, z^n) - H(X,Y,Z)\Bigr| < \epsilon .$$
>
> Now suppose that $(\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n)$ is drawn according to $p(x^n)\,p(y^n)\,p(z^n)$. That is, the three sequences have the same marginals as $p(x^n, y^n, z^n)$ but are **independent**. Find (bounds on) $\Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr)$ in terms of the entropies $H(X)$, $H(Y)$, $H(Z)$, $H(X,Y)$, $H(X,Z)$, $H(Y,Z)$ and $H(X,Y,Z)$.

> [!note]- Solution to Problem 8
> Use the same count as for pairs in the joint AEP (Section 5.4).
>
> - There are about $2^{nH(X,Y,Z)}$ jointly typical triples.
> - Under independent sampling, each of them has probability about $2^{-nH(X)}\cdot 2^{-nH(Y)}\cdot 2^{-nH(Z)}$.
>
> Multiplying,
> $$\Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr) \doteq 2^{-n[H(X)+H(Y)+H(Z) - H(X,Y,Z)]},$$
> where $\doteq$ means equality up to terms of order $\epsilon$ in the exponent.
>
> *As bounds.* Using the exact limits in the definition of typicality (each probability is within a factor $2^{\pm n\epsilon}$ of its nominal value), with $T = H(X)+H(Y)+H(Z)-H(X,Y,Z)$,
> $$(1-\epsilon)\,2^{-n(T + 4\epsilon)} \;\le\; \Pr\bigl((\tilde{X}^n, \tilde{Y}^n, \tilde{Z}^n) \in A_\epsilon^{(n)}\bigr) \;\le\; 2^{-n(T - 4\epsilon)},$$
> where the lower bound holds for large $n$. Only the three single entropies and the triple entropy appear. The pair entropies are part of the definition of typicality but do not enter the answer.
>
> The exponent $H(X)+H(Y)+H(Z)-H(X,Y,Z)$ is the relative entropy (KL divergence) between the true joint distribution and the product of its marginals. It measures how far the three variables are from independent. For two variables it reduces to $I(X;Y)$.

---

## Summary

| Concept | Statement |
|---------|-------------|
| The problem | Different inputs can produce the same output. Use only inputs that cannot be confused. |
| Rate of a code | $R = \frac{\log M}{n}$ message bits per channel use, so $M = 2^{nR}$ |
| Channel capacity | $C = \max_{p(x)} I(X;Y)$, and also the largest achievable rate |
| Recipe | $I(X;Y) = H(Y) - H(Y \mid X)$: find the noise term, then maximize the output entropy |
| BSC | $C = 1 - H(p)$ |
| BEC | $C = 1 - \alpha$ |
| Z-channel (flip probability $\tfrac12$) | $C = \log 5 - 2 \approx 0.322$, at $\Pr(X=1)=\tfrac25$ |
| Weakly symmetric channel | $C = \log \lvert\mathcal{Y}\rvert - H(\text{row})$, uniform input |
| Joint AEP | true pair: jointly typical with probability $\to 1$; independent pair: about $2^{-nI(X;Y)}$ |
| Achievability | $R < C \Rightarrow$ codes exist with error $\to 0$ |
| Converse | error $\to 0 \Rightarrow R \leq C$ |
| Feedback | $C_{\text{FB}} = C$ for DMCs |
| Source-channel separation | reliable if $H < C$, impossible if $H > C$ |

The main ideas in one paragraph: capacity is the logarithm of the number of distinguishable inputs, per channel use. Noise spreads each codeword into a cloud of about $2^{nH(Y|X)}$ possible outputs. Reliable decoding needs non-overlapping clouds, and about $2^{nI(X;Y)}$ of them fit among the $2^{nH(Y)}$ typical outputs. Random coding shows that this many can actually be packed, and Fano's inequality shows that no code can pack more. The best input distribution turns $I(X;Y)$ into the capacity $C$.
