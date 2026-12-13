# Bayesian Based Probabilistic Deconvolution Method for Bulk RNA-seq Data

# Probabilistic Deconvolution of Bulk RNA-seq Data

**A Dirichlet–Multinomial framework for cell-type- and condition-specific expression inference**

This repository contains the reference implementation for my PhD thesis, *Probabilistic Deconvolution Method for Bulk RNA-seq Data*. It provides a complete, self-contained pipeline for demixing bulk RNA-seq counts into cell-type-specific expression profiles and condition-specific differential signals, using single-cell RNA-seq data as a Dirichlet prior within a Bayesian formulation.

---

## 1. Overview

Bulk RNA-seq measures the aggregate expression of heterogeneous tissue. Recovering the underlying cell-type-specific signals is a deconvolution problem complicated by two features of the data: **compositional structure** (counts are shares of a fixed library) and **overdispersion** (biological and technical variability beyond Poisson). This work addresses both by modelling each bulk sample with a **Dirichlet–Multinomial distribution**, whose concentration parameters are structured through a **Non-negative Matrix Factorization (NMF)** of cell-type profiles and mixture weights, modulated by experimental covariates.

The repository implements:

- **Three estimators** of the same model — a Csiszár-style alternating scheme, a likelihood-based L-BFGS-B optimiser, and a hybrid of the two — compared on a common objective.
- **Two inferential frameworks** — a frequentist Wald test with Delta-method uncertainty propagation, and a parametric bootstrap likelihood-ratio test.
- **A simulation study** with a known ground truth for benchmarking all methods.

---

## 2. Model

Let $Y \in \mathbb{N}^{G \times S}$ be the bulk count matrix, with $y_{ij}$ the reads for gene $i$ in sample $j$. Each sample is a mixture of $K$ cell types, modelled as

$$\mathbf{y}_{\bullet j} \sim \mathrm{DirMult}\!\left(n_j,\ \boldsymbol{\alpha}_{\bullet j}\right), \qquad n_j = \sum_{i=1}^{G} y_{ij}.$$

The concentration parameters follow an NMF-structured, covariate-adjusted form:

$$\alpha_{ij} = \sum_{k=1}^{K} \underbrace{\exp\!\left(c_{ik} + b_{ik}x_j\right)}_{W_{ik}} \cdot \underbrace{\exp\!\left(\lambda_{kj}\right)}_{H_{kj}}.$$

Here $c_{ik}$ is the baseline expression of gene $i$ in cell type $k$, $b_{ik}$ the effect of covariate $x_j$ (e.g. disease status, treatment), and $\lambda_{kj}$ the log-abundance of cell type $k$ in sample $j$. The marginal log-likelihood is

$$\log \mathcal{L} = \sum_{j=1}^{S}\left[\log\Gamma(\alpha_{0j}) - \log\Gamma(n_j + \alpha_{0j}) + \sum_{i=1}^{G}\big(\log\Gamma(y_{ij} + \alpha_{ij}) - \log\Gamma(\alpha_{ij})\big)\right],$$

with $\alpha_{0j} = \sum_i \alpha_{ij}$. All estimators minimise the same negative log-likelihood, expressed through the multivariate beta function:

$$f(\boldsymbol{\theta}) = -\log\mathcal{L} = \sum_{j=1}^{S}\Big[\log B(\boldsymbol{\alpha}_{\bullet j}) - \log B(\boldsymbol{\alpha}_{\bullet j} + \mathbf{y}_{\bullet j})\Big].$$

### Identifiability

The parameterisation is invariant under the transformation $\beta_{rik} \mapsto \beta_{rik} + a_{rk}$, $\lambda_{kj} \mapsto \lambda_{kj} - \sum_r X_{jr} a_{rk}$, so the Hessian is singular everywhere. Inference is therefore carried out on the invariant quantities: the normalised profile $\omega_{\bullet kj}$, the mass fraction $q_{kj}$, the precision $\alpha_{0j}$, and the cell-type-specific log fold change $\Delta_{ik}$.

---

## 3. Estimation Strategies

Three estimators of the same model are provided and compared on the common objective $f$.

| Estimator | Sample-level update | Condition-level update | Character |
|---|---|---|---|
| **Csiszár-style** | Closed-form I-projection (multiplicative) | Abundance-weighted mean | Fast baseline |
| **L-BFGS-B** | Likelihood-based (block alternating) | Likelihood-based (block alternating) | Gold standard |
| **Hybrid** | Closed-form I-projection | Likelihood-based L-BFGS-B | Best of both |

- **Csiszár-style alternating optimisation** the scheme alternates two closed-form steps. With the profiles normalised over genes and the weights are expressed as shares of total concentration. the
**sample-level** step updates the mixture weights $q_{\bullet j}$ by the
multiplicative I-projection rule:

$$q_{kj}^{(t+1)} = q_{kj}^{(t)} \sum_{i=1}^{G} \frac{\omega_{ik}^{(g(j))}\,\hat{p}_{ij}}{\pi_{ij}^{(t)}}, \qquad \hat{p}_{ij} = \frac{y_{ij}}{n_j}. $$

The above equation keeps $q_{\bullet j}$ on the simplex, and is followed by the conversion
back to $p_{kj}$. The **condition-level** step then updates each
cell-type profile as an abundance-weighted mean of the bulk counts:

$$W_{ik}^{(g)} = \frac{\sum_{j \in \mathcal{J}_g} p_{kj}\, y_{ij}}{\sum_{j \in \mathcal{J}_g} p_{kj}}. $$

A floor of $10^{-8}$ to keep logarithms finite. Between the two, the
per-sample precision $\tau_j$ is re-estimated by minimising the sample's
contribution $f_j$. Each sweep costs $O(GKS)$. The convergence is declared
when the relative change $\delta_t$ falls below $10^{-6}$ for three
consecutive sweeps, with a safeguard that discards any sweep increasing $f$.

- **L-BFGS-B estimation** the log-posterior is minimised over $\boldsymbol{\theta} = (\boldsymbol{\beta},
\boldsymbol{\lambda})$ using box-constrained L-BFGS-B, in an alternating block
scheme (abundances, then expression) followed by gradient-norm refinement.
Gradients of the log-likelihood with respect to the intercepts, covariate
effects and log-abundances are available in **closed form** through the chain
rule. The derivative of the gamma function expressed via the digamma
function $\Psi(\cdot)$. The implementation are obtained via automatic differentiation in TensorFlow.

- **Hybrid Csiszár–L-BFGS** retains the convergent mixture-weight update but replaces the heuristic weighted-mean profile step with likelihood-based optimisation. Comparing the three estimators therefore
isolates the contribution of each step to estimation quality.

Convergence is monitored by the relative change $\delta_t = |f^{(t)} - f^{(t-1)}| / \max(1, |f^{(t-1)}|)$, with a safeguard that discards any sweep that increases $f$ and reports a `stalled` status.

---

## 4. Statistical Inference

### 4.1 Walt Test

Cell-type-specific log2 fold changes are targeted via the Delta method. The
mean and variance of the fitted expression parameters are obtained from the
observed information. The parameter covariance is estimated at the optimum and uncertainty is propagated to $\Delta_{ik}$ via the **Delta method**:

$$ V(\gamma_{uv}) \approx \nabla f(\hat{\boldsymbol{\theta}}_{uv})^T \cdot {\boldsymbol{\Sigma}_{uv}} \cdot \nabla f(\hat{\boldsymbol{\theta}}_{uv}) $$

The hypothesis $H_0: \Delta_{ik} = 0$ is tested with the **Wald
statistic**:

$$ Z = \frac{\widehat{\text{LFC}}_{uv}}{\text{SE}(\widehat{\text{LFC}}_{uv})} $$

### 4.2 Bootstrap likelihood-ratio test

Let $\hat{\boldsymbol{\Theta}}$ maximise the log-likelihood over $\mathcal{M}$ and
$\hat{\boldsymbol{\Theta}}_0^{(ik)}$ over $\mathcal{M}_0^{(ik)}$.  Therefore, the
likelihood-ratio statistic is

$$T_{ik} = 2\Bigl[\log\mathcal{L}(\hat{\boldsymbol{\Theta}})-\log\mathcal{L}\bigl(\hat{\boldsymbol{\Theta}}_0^{(ik)}\bigr)\Bigr] = 2\Bigl[f\bigl(\hat{\boldsymbol{\Theta}}_0^{(ik)}\bigr)-f\bigl(\hat{\boldsymbol{\Theta}}\bigr)\Bigr]$$

Its null distribution is obtained by the pair-specific parametric bootstrap and multiple testing correction is applied across gene–cell-type pairs.


---

## 5. Simulation Study

Bulk samples are generated directly from the model with a known ground truth:

1. **Design** — two conditions with $S/2$ samples each, design formula `~ class`;
2. **Expression** — reference profile $f_{ik}$ with total concentration $c_0$ controlling overdispersion;
3. **Condition effect** — a fraction $\rho$ of gene–cell-type pairs receive effects drawn from $U(0.7, 1.6)$, rescaled to preserve per-cell-type mass;
4. **Abundances** — Dirichlet-distributed proportions with condition-specific mean and concentration $\kappa$;
5. **Counts** — library sizes $n_j = \mathrm{round}(\bar{n}\, e^{\varepsilon_j})$, $\varepsilon_j \sim \mathcal{N}(0, 0.2^2)$, drawn as DirMult.

Methods are evaluated on **proportion accuracy** (RMSE, MAE, Pearson/Spearman), **expression accuracy** (RMSE, median absolute error of $\log\omega$), **differential expression** (RMSE and median absolute error of $\Delta_{ik}$), **optimisation behaviour** (final $f$, iterations, time, status, gradient norm), and **stability** (convergence rate across replicates).

---


## 6. Results: Comparison of Optimisers

The three estimators of Section 3 were compared on simulated data produced from Section 5.

** Estimation accuracy across optimisers.**
![Optimizer accuracy comparison](figures/fig_optimizer_accuracy.png)
On non-null pairs, Csiszár has the smallest 
RMSE ($0.70\pm0.07$ vs.\ $0.94\pm0.41$ hybrid and $1.01\pm0.12$ L-BFGS) but the largest median error ($0.51$ vs.\ $0.28$ and $0.25$) and 
the lowest sign accuracy ($0.82$ vs.\ $0.91$ and $0.89$). This pattern suggests uniformly moderate errors for Csiszár and a smaller typical 
but heavier-tailed error for hybrid and L-BFGS.

** Objective convergence.**
![Optimizer objective convergence](figures/fig_optimizer_objective.png)
The Csiszár needs $12.2\pm1.3$\,s and is the only optimiser that met its convergence criterion 
in all replicates. The L-BFGS needs $46\pm11$\,s and ended at its 30-iteration cap each time.
The hybrid estimator is the fastest ($7.5\pm1.6$\,s) but stopped through its stall criterion after 
about three iterations in all replicates.

**Preliminary inference results are very promising**: the Wald approach failed due to the coupling nature of the Dirichlet parameters.
The bootstrap LRT recover the simulated differential signal
with good calibration and agree closely on the identified gene–cell-type pairs.

## Requirements

- R
- Python 3.8+
- TensorFlow (for automatic differentiation and L-BFGS-B)

