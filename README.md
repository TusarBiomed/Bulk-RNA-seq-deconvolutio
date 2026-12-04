# Bayesian Based Probabilistic Deconvolution Method for Bulk RNA-seq Data

This repository contains the R scripts for my PhD thesis: **Probabilistic Deconvolution Method for Bulk RNA-seq Data**.

The project implements a Dirichlet-Multinomial model (DMM) for demixing bulk RNA-seq data to uncover cell mixture proportions and impact of condition on gene expression patterns, using single-cell RNA-seq data as a prior.

## Methodology Overview

The core computational framework includes:
- **Model**: Dirichlet-Multinomial distribution with Non-negative Matrix Factorization (NMF) structure to account for overdispersion and compositional nature of RNA-seq counts.
- **Estimators**: Three parameter estimation strategies are provided for comparison:
  1. **Csiszár-style Alternating Optimization** (baseline, closed-form updates).
  2. **L-BFGS-B** (likelihood-based optimization via automatic differentiation in TensorFlow).
  3. **Hybrid Csiszár-L-BFGS** (combining closed-form mixture updates with likelihood-based profile optimization).
- **Inference**: Frequentist approaches (Wald test via Delta method) and Bootstrap-based Likelihood Ratio Test for cell-type-specific differential expression.

## Requirements

- R
- Python 3.8+
- TensorFlow (for automatic differentiation and L-BFGS-B)

