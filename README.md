# Bayesian Based Probabilistic Deconvolution Method for Bulk RNA-seq Data

# Probabilistic Deconvolution of Bulk RNA-seq Data

**A Dirichlet–Multinomial framework for cell-type- and condition-specific expression inference**

This repository contains the reference implementation for my PhD thesis, *Probabilistic Deconvolution Method for Bulk RNA-seq Data*. It provides a complete, self-contained pipeline for demixing bulk RNA-seq counts into cell-type-specific expression profiles and condition-specific differential signals, using single-cell RNA-seq data as a Dirichlet prior within a Bayesian formulation.

---

## 1. Overview

Bulk RNA-seq measures the aggregate expression of heterogeneous tissue. Recovering the underlying cell-type-specific signals is a deconvolution problem complicated by two features of the data: **compositional structure** (counts are shares of a fixed library) and **overdispersion** (biological and technical variability beyond Poisson). This work addresses both by modelling each bulk sample with a **Dirichlet–Multinomial distribution**, whose concentration parameters are structured through a **Non-negative Matrix Factorization (NMF)** of cell-type profiles and mixture weights, modulated by experimental covariates.

The repository implements:

- **Three estimators** of the same model — a Csiszár-style alternating scheme, a likelihood-based L-BFGS-B optimiser, and a hybrid of the two — compared on a common objective;
- **Two inferential frameworks** — a frequentist Wald test with Delta-method uncertainty propagation, and a parametric bootstrap likelihood-ratio test;
- **A simulation study** with a known ground truth for benchmarking all methods.

---

## 2. Model

Let $Y \in \mathbb{N}^{G \times S}$ be the bulk count matrix, with $y_{ij}$ the reads for gene $i$ in sample $j$. Each sample is a mixture of $K$ cell types, modelled as

$$\mathbf{y}_{\bullet j} \sim \mathrm{DirMult}\!\left(n_j,\ \boldsymbol{\alpha}_{\bullet j}\right), \qquad n_j = \sum_{i=1}^{G} y_{ij}.$$

The concentration parameters follow an NMF-structured, covariate-adjusted form:

$$\alpha_{ij} = \sum_{k=1}^{K} \underbrace{\exp\!\left(c_{ik} + b_{ik}x_j\right)}_{W_{ik}} \cdot \underbrace{\exp\!\left(\lambda_{kj}\right)}_{H_{kj}},$$

where $c_{ik}$ is the baseline expression of gene $i$ in cell type $k$, $b_{ik}$ the effect of covariate $x_j$ (e.g. disease status, treatment), and $\lambda_{kj}$ the log-abundance of cell type $k$ in sample $j$. The marginal log-likelihood is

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

- **Csiszár-style alternating optimisation** alternates a sample-level I-projection of mixture weights (Csiszár–Shields alternating divergence minimisation) with a condition-level weighted-mean expression update, followed by per-sample precision re-estimation. It has closed-form updates of cost $O(GKS)$ per sweep and serves as the interpretable baseline.
- **L-BFGS-B estimation** maximises the log-posterior over $\boldsymbol{\theta} = (\boldsymbol{\beta}, \boldsymbol{\lambda})$ using box-constrained L-BFGS-B, with gradients obtained by automatic differentiation in TensorFlow. It operates in an alternating block scheme (abundances, then expression) followed by gradient-norm refinement.
- **Hybrid Csiszár–L-BFGS** retains the convergent mixture-weight update but replaces the heuristic weighted-mean profile step with likelihood-based optimisation, isolating the contribution of each step to estimation quality.

Convergence is monitored by the relative change $\delta_t = |f^{(t)} - f^{(t-1)}| / \max(1, |f^{(t-1)}|)$, with a safeguard that discards any sweep that increases $f$ and reports a `stalled` status.

---

## 4. Statistical Inference

### 4.1 Frequentist approach

Cell-type-specific log2 fold changes are targeted via the Delta method:

- **Mean and variance** of the fitted expression parameters are obtained from the observed information;
- **Parameter covariance** is estimated at the optimum (on the identified quotient manifold);
- **Uncertainty propagation** to $\Delta_{ik}$ via the Delta method;
- **Hypothesis testing** $H_0: \Delta_{ik} = 0$ via the **Wald test**.

### 4.2 Bootstrap likelihood-ratio test

The null $\Delta_{ik} = 0$ defines a nested sub-manifold $M_0^{(ik)} \subset M$ of codimension one. The likelihood-ratio statistic

$$T_{ik} = 2\Big[D_{KL}\big(\delta_Y \,\|\, P_{\hat{\Theta}_0^{(ik)}}\big) - D_{KL}\big(\delta_Y \,\|\, P_{\hat{\Theta}}\big)\Big]$$

measures how much closer the data lie to $M$ than to $M_0^{(ik)}$. Its null distribution is obtained by a **pair-specific parametric bootstrap** from the fitted null model, avoiding reliance on local curvature. **Multiple testing correction** is applied across gene–cell-type pairs.

### 4.3 Information-geometric interpretation

The family $\mathcal{M} = \{P(Y \mid \Theta)\}$ is a smooth statistical manifold; maximum likelihood is the I-projection of the empirical distribution onto $\mathcal{M}$, and testing compares KL distances to two nested sub-manifolds. This view motivates the bootstrap LRT and clarifies why the Wald covariance is fragile under the model's non-identifiability.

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


## Requirements

- R
- Python 3.8+
- TensorFlow (for automatic differentiation and L-BFGS-B)

