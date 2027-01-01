---
title: "Gaussian mean-field variational inference"
exports:
  - format: pdf
    template: ../_templates/chapter
    output: ../_build/exports/chapters/vi-mean-field-vi.pdf
    id: pdf-vi-mean-field-vi
  - format: tex
    template: ../_templates/chapter
    output: ../_build/tex/vi-mean-field-vi/vi-mean-field-vi.tex
downloads:
  - id: pdf-vi-mean-field-vi
    title: Download chapter PDF
  - file: mean_field_vi.md
    title: Download Markdown source
---

(chap:vi_mean_field_vi)=
# Gaussian mean-field variational inference

+++
In Chapter [](#chap:vi_intro), we introduced the evidence lower bound (ELBO), a tractable objective that reframes Bayesian inference as an optimisation problem. However, optimising

```{math}
:label: eq:mfvi_elbo_general

\mathcal{L}(\varparams)
    =
    \mathbb{E}_{q(\theta;\varparams)}\left[\log p(\mathcal{D} \mid \theta)\right]
    - D_{KL}\left(q(\theta;\varparams)\middle\|p(\theta)\right)
```

still requires evaluating an expectation. Unless the likelihood, prior, and variational family have special conjugate or linear-Gaussian structure, this expectation is rarely available in closed form and is generally unavailable for neural-network likelihoods.

To simplify optimisation, we adopt a strong structural assumption known as the *mean-field* assumption: the variational distribution factorises over the parameters, or over predefined groups of parameters. For {math}`\theta=(\theta_1,\dots,\theta_{P})`, the fully factorised form is

```{math}
:label: eq:mfvi_factorisation

q(\theta;\varparams)
    = \prod_{i=1}^{P} q_i(\theta_i;\varparams_i).
```

Thus, the coordinates are independent under the approximation {math}`q`, even though they are generally dependent under the true posterior {math}`p(\theta\mid\mathcal{D})`. This assumption permits coordinate-wise updates, but it prevents {math}`q` from representing posterior correlations and often leads to underestimated marginal posterior variances.

(sec:cavi)=
## Coordinate Ascent Variational Inference

+++
Under the mean-field assumption, the ELBO can be optimised by cyclically updating one factor {math}`q_j` while holding the remaining factors fixed. This procedure is known as coordinate ascent variational inference (CAVI). Define

```{math}
q_{-j}(\theta_{-j};\varparams_{-j})
    := \prod_{i\ne j} q_i(\theta_i;\varparams_i).
```

Substituting the factorised approximation into the ELBO and retaining only terms that depend on {math}`q_j` gives

```{math}
:label: eq:mfvi_cavi_update

\log q_j^\ast(\theta_j)
    = \mathbb{E}_{q_{-j}(\theta_{-j};\varparams_{-j})}\left[\log p(\mathcal{D},\theta)\right]
      + \mathrm{const},
```

where the additive constant normalises {math}`q_j^\ast`. Equivalently, the optimal factor is proportional to the exponentiated expected log-joint, with the expectation taken over the current approximation to all parameters other than {math}`\theta_j`.

The full procedure is given in [](#alg:cavi). Each exact coordinate update leaves the ELBO unchanged or increases it; under standard regularity conditions, repeated updates converge to a stationary point, but not necessarily to the global optimum. Closed-form CAVI updates are most readily available in conditionally conjugate models; otherwise, the expectation or the resulting update may itself require approximation.

:::{prf:algorithm} Coordinate ascent variational inference (CAVI).
:label: alg:cavi

- **Result:** Converged factors {math}`q_1(\theta_1),\dots,q_{P}(\theta_{P})`
1. **Initialise** all factors {math}`q_i(\theta_i;\varparams_i)` for {math}`i=1,\dots,P`
1. **While** the ELBO has not converged:
    1. **For** {math}`j=1,\dots,P`:
        1. Update {math}`q_j` using the CAVI rule:

           ```{math}
           :enumerated: false

           q_j(\theta_j)
           \propto
           \exp\!\left(\mathbb{E}_{q_{-j}(\theta_{-j};\varparams_{-j})}\left[\log p(\mathcal{D},\theta)\right]\right)
           ```

1. **Return** converged factors {math}`q_1(\theta_1),\dots,q_{P}(\theta_{P})`
:::

+++
For a recent hybrid approach combining variational inference and MCMC, see {cite:t}`boyd2022structured`.

We now strengthen the mean-field assumption by taking each factor to be Gaussian:

```{math}
:label: eq:mfvi_gaussian_factor

q_i(\theta_i;\varparams_i)
    = \mathcal{N}(\theta_i\mid\mu_i,\sigma_i^2),
    \qquad \sigma_i>0.
```

This is the *Gaussian mean-field* assumption. The variational parameters determine the per-coordinate means and positive standard deviations,

```{math}
:label: eq:mfvi_varparams

\varparams
    = \{(\mu_i,\sigma_i)\}_{i=1}^{P}.
```

For gradient-based optimisation, each positive standard deviation is typically represented through an unconstrained scale parameter. The variational parameters may be optimised by CAVI when closed-form updates are available or, more generally, by the stochastic-gradient methods introduced next.

(sec:mfvi_stochastic_optimisation)=
## Stochastic Gradient Optimisation

+++
When closed-form CAVI updates are unavailable, the ELBO can instead be maximised by stochastic gradient ascent. Writing

```{math}
g(\theta;\varparams)
    := \log p(\mathcal{D}\mid\theta)+\log p(\theta)-\log q(\theta;\varparams),
```

we require an estimator of

```{math}
:label: eq:mfvi_elbo_gradient

\nabla_{\varparams}\mathcal{L}(\varparams)
    = \nabla_{\varparams}\mathbb{E}_{q(\theta;\varparams)}\left[g(\theta;\varparams)\right].
```

The dependence of the sampling distribution {math}`q(\theta;\varparams)` on {math}`\varparams` prevents a naive interchange of the gradient and expectation.

(sec:reparameterization_gradient_estimator)=
### The Reparameterisation Gradient Estimator

+++
A standard low-variance approach is the *reparameterisation gradient estimator*, also called the pathwise estimator {cite:p}`kingma2014auto,rezende2014stochastic`. For the Gaussian mean-field family, draw parameter-free noise and transform it according to

```{math}
:label: eq:mfvi_reparam_transform

\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}),
    \qquad
    \theta=\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon}.
```

This gives

```{math}
:label: eq:mfvi_reparam_expectation

\mathbb{E}_{q(\theta;\varparams)}\left[g(\theta;\varparams)\right]
    = \mathbb{E}_{\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})}\left[g(\theta(\varparams,\boldsymbol{\epsilon});\varparams)\right].
```

Under the usual regularity conditions, differentiation can now be moved inside the expectation:

```{math}
:label: eq:mfvi_reparam_gradient

\nabla_{\varparams}\mathbb{E}_{q(\theta;\varparams)}\left[g(\theta;\varparams)\right]
    = \mathbb{E}_{\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})}\left[\nabla_{\varparams}g(\theta(\varparams,\boldsymbol{\epsilon});\varparams)\right].
```

Here {math}`\nabla_{\varparams}` is the total derivative through both {math}`\theta(\varparams,\boldsymbol{\epsilon})` and the explicit {math}`\varparams`-dependence of {math}`g`. Relative to score-function (REINFORCE) estimators, the reparameterisation estimator is typically much lower variance while remaining unbiased under the stated regularity conditions. With mini-batches, the gradient is doubly stochastic because of both data subsampling and the draw of {math}`\boldsymbol{\epsilon}`; larger mini-batches, multiple independent noise samples, and control variates can reduce variance at additional computational cost, while the resulting noise must be accounted for when selecting the step-size schedule. The pathwise construction also applies to other differentiably reparameterisable variational families.

[](#alg:bbvi) gives a single-sample stochastic-gradient step.

:::{prf:algorithm} Reparameterisation-gradient step for Gaussian mean-field variational inference.
:label: alg:bbvi

- **Input:** Variational parameters {math}`\varparams` determining {math}`\boldsymbol{\mu}` and positive {math}`\boldsymbol{\sigma}`, learning rate {math}`\rho`, mini-batch size {math}`b`
- **Result:** Updated variational parameters {math}`\varparams`
1. Sample a mini-batch {math}`\minibatch\subseteq\{1,\dots,N\}` of size {math}`b` uniformly without replacement
1. Sample {math}`\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})`
1. Compute {math}`\theta=\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon}` — *Note:* Reparameterisation
1. Compute the scaled mini-batch log-likelihood

   ```{math}
   :enumerated: false

   \widehat{\ell}_{\minibatch}(\theta)
   = \frac{N}{b}
     \sum_{n\in\minibatch}\log p(y_n\mid x_n,\theta)
   ```

1. Compute the gradient estimate

   ```{math}
   :enumerated: false

   \widehat{g}
   = \nabla_{\varparams}
     \left[\widehat{\ell}_{\minibatch}(\theta)+\log p(\theta)-\log q(\theta;\varparams)\right]
   ```

1. Update {math}`\varparams\leftarrow\varparams+\rho\,\widehat{g}`
1. **Return** {math}`\varparams`
:::

## Examples of Gaussian Mean-Field Variational Inference

+++
We begin with a conjugate linear model, then turn to Bayesian neural networks and variational autoencoders.

(sec:ex_blr)=
### Example 1: Bayesian Linear Regression

+++
Consider the Bayesian linear regression model

```{math}
:label: eq:mfvi_blr_model

y_n
    = \Phi(x_n)^\top \mathbf{w} + \epsilon_n,
    \qquad
    \epsilon_n\sim\mathcal{N}(0,\beta^{-1}),
```

where {math}`\beta` is the noise precision, {math}`\Phi(\cdot)` is a feature map, and the model parameters are {math}`\theta=\mathbf{w}`. We use

*   **Prior:** {math}`p(\mathbf{w})=\mathcal{N}(\mathbf{w}\mid\mathbf{0},\alpha^{-1}\mathbf{I})`;

*   **Likelihood:** {math}`p(y_n\mid x_n,\mathbf{w})=\mathcal{N}(y_n\mid\Phi(x_n)^\top\mathbf{w},\beta^{-1})`.

The exact posterior is a full-covariance Gaussian, which we write as

```{math}
:label: eq:mfvi_blr_exact_posterior

p(\mathbf{w}\mid\mathcal{D})=\mathcal{N}(\mathbf{w}\mid\mathbf{m},\mathbf{S}).
```

We approximate it with the Gaussian mean-field family

```{math}
:label: eq:mfvi_blr_approximation

q(\mathbf{w};\varparams)
    = \prod_{i=1}^{P}\mathcal{N}(w_i\mid\mu_i,\sigma_i^2).
```

In this conjugate setting, the coordinate updates are available in closed form. More precisely, the reverse-KL-optimal diagonal Gaussian has {math}`\mu_i=m_i` and {math}`\sigma_i^2=1/(\mathbf{S}^{-1})_{ii}`. Thus, it discards the off-diagonal covariance terms, and {math}`\sigma_i^2\leq S_{ii}` shows explicitly how the mean-field approximation can underestimate the exact marginal variances when posterior correlations are present.

(sec:ex_bnn)=
### Example 2: Bayesian Neural Networks (BNNs)

+++
Consider a Bayesian neural network whose parameters {math}`\theta` collect all weights and biases; the parameter count {math}`P` may be very large. The model is

*   **Prior:** {math}`p(\theta)=\mathcal{N}(\theta\mid\mathbf{0},\mathbf{I})` (other prior choices are possible);

*   **Likelihood:** {math}`p(\mathcal{D}\mid\theta)=\prod_{n=1}^{N}p(y_n\mid x_n,\theta)`.

With the Gaussian mean-field approximation {math}`q(\theta;\varparams)=\prod_{i=1}^{P}\mathcal{N}(\theta_i\mid\mu_i,\sigma_i^2)`, the ELBO is

```{math}
:label: eq:mfvi_bnn_elbo

\mathcal{L}(\varparams)
    = \sum_{n=1}^{N}
      \mathbb{E}_{q(\theta;\varparams)}\left[\log p(y_n\mid x_n,\theta)\right]
      - D_{KL}\left(q(\theta;\varparams)\middle\|p(\theta)\right).
```

Because of the network’s non-linear transformations, the expected log-likelihood is generally unavailable in closed form, so the analytic CAVI updates above do not apply. The ELBO can instead be optimised using the reparameterisation-gradient procedure in [](#alg:bbvi), yielding the Bayes by Backprop approach {cite:p}`blundell2015weight`. The same stochastic-gradient construction applies to any differentiably reparameterisable variational family, not only to Gaussian mean-field approximations.

(sec:ex_vae)=
### Example 3: Variational Autoencoders

+++
Variational inference also applies to generative latent-variable models. In a variational autoencoder (VAE) {cite:p}`kingma2014auto,rezende2014stochastic`, VI approximates the posterior of a *local latent variable* {math}`\mathbf{z}_n` for each data point {math}`x_n`, rather than a posterior over the decoder’s global parameters. The generative model is

1.  **Prior:** {math}`\mathbf{z}\sim p(\mathbf{z})`, for example {math}`p(\mathbf{z})=\mathcal{N}(\mathbf{z}\mid\mathbf{0},\mathbf{I})`;

2.  **Likelihood:** {math}`p_{\boldsymbol{\psi}}(x\mid\mathbf{z})`, represented by a decoder network with parameters {math}`\boldsymbol{\psi}`.

The goal is to maximise the marginal log-likelihood

```{math}
\log p_{\boldsymbol{\psi}}(x)
    = \log\int p_{\boldsymbol{\psi}}(x\mid\mathbf{z})p(\mathbf{z})\,\mathrm{d}\mathbf{z},
```

which is generally intractable. For any distribution {math}`q(\mathbf{z})`, the variational principle from [Section {name}](#sec:elbo) gives

```{math}
:label: eq:mfvi_vae_elbo_general

\log p_{\boldsymbol{\psi}}(x)
    \geq
    \mathcal{L}(q,\boldsymbol{\psi};x)
    := \mathbb{E}_{q(\mathbf{z})}\left[\log p_{\boldsymbol{\psi}}(x\mid\mathbf{z})\right]
       - D_{KL}\left(q(\mathbf{z})\middle\|p(\mathbf{z})\right).
```

The bound is tight at the true posterior {math}`q(\mathbf{z})=p_{\boldsymbol{\psi}}(\mathbf{z}\mid x)`, but this posterior cannot generally be evaluated because its normalising constant {math}`p_{\boldsymbol{\psi}}(x)` is intractable. We therefore introduce an inference network {math}`q_{\boldsymbol{\phi}}(\mathbf{z}\mid x)`, called the encoder, with parameters {math}`\boldsymbol{\phi}`. It performs *amortised inference* by mapping each input to the parameters of its variational approximation.

We use a diagonal-Gaussian encoder,

```{math}
:label: eq:mfvi_vae_encoder

q_{\boldsymbol{\phi}}(\mathbf{z}\mid x)
    = \mathcal{N}\!\left(
        \mathbf{z}
        \mid
        \boldsymbol{\mu}_{\boldsymbol{\phi}}(x),
        \operatorname{diag}\!\left(\boldsymbol{\sigma}_{\boldsymbol{\phi}}^2(x)\right)
      \right),
```

where the encoder outputs the mean {math}`\boldsymbol{\mu}_{\boldsymbol{\phi}}(x)` and positive standard deviation {math}`\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x)`. For a single data point, the VAE objective is

```{math}
:label: eq:mfvi_vae_elbo

\mathcal{L}(\boldsymbol{\psi},\boldsymbol{\phi};x)
    = \underbrace{\mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}\mid x)}\left[\log p_{\boldsymbol{\psi}}(x\mid\mathbf{z})\right]}_{\text{Expected reconstruction log-likelihood}}
      - \underbrace{D_{KL}\left(q_{\boldsymbol{\phi}}(\mathbf{z}\mid x)\middle\|p(\mathbf{z})\right)}_{\text{Latent regulariser}}.
```

The total ELBO {math}`\sum_{n=1}^{N}\mathcal{L}(\boldsymbol{\psi},\boldsymbol{\phi};x_n)` is maximised jointly over {math}`\boldsymbol{\psi}` and {math}`\boldsymbol{\phi}` by stochastic gradient ascent. The reconstruction term is estimated using reparameterised samples from {math}`q_{\boldsymbol{\phi}}(\mathbf{z}\mid x)`, while the KL term is often available in closed form, as it is for two Gaussian distributions. This joint training of a decoder and an amortised inference network is the defining construction of the variational autoencoder.

(sec:summary)=
## Limitations of Gaussian Mean-Field Variational Inference

+++
Gaussian mean-field variational inference is a fast and scalable approximation that supports complex models such as BNNs and VAEs, but its simplicity rests on strong assumptions:

1.  **Mean-field assumption:** the factorised approximation cannot represent posterior correlations between parameters and therefore loses the posterior’s covariance structure.

2.  **Reverse-KL behaviour:** minimising {math}`D_{KL}\left(q(\theta;\varparams)\middle\|p(\theta\mid\mathcal{D})\right)` strongly penalises an approximation that assigns non-negligible probability to regions where the posterior density is low. This mode-seeking behaviour can make {math}`q` concentrate too narrowly and often contributes to underestimated marginal posterior variances.

3.  **Gaussianity assumption:** a single Gaussian cannot represent skewness, heavy tails, or multimodality, and reverse-KL optimisation will often select one mode of a multimodal posterior.

These limitations motivate more expressive variational families, including structured approximations that relax the mean-field factorisation and function-space methods that define the approximation over induced distributions on functions.