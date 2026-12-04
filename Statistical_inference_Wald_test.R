
# Statistical inference: Wald test

# Parameter covariance estimation (Hessian approach)

param_covar_Hessian <- function(model, counts, dtype = "float64",
                                parallel = FALSE, n_cores = NULL) {
  
  # Convert counts to TensorFlow constant
  TFcounts <- tf$constant(counts, dtype = dtype)
  
  # Get dimensions from the model
  W_param <- model$get_weights()[[1]]
  num_covariates <- dim(W_param)[1]
  num_genes <- dim(W_param)[2]
  num_celltypes <- dim(W_param)[3]
  
  cat(sprintf("Dimensions: %d genes × %d celltypes × %d covariates\n",
              num_genes, num_celltypes, num_covariates - 1))
  
  
  # Computing diagonal Hessian
  
  with(tf$GradientTape(persistent = TRUE) %as% tape1, {
    with(tf$GradientTape() %as% tape2, {
      tape2$watch(model$trainable_variables[[1]])
      loss_value <- model(TFcounts)
    })
    grad <- tape2$gradient(loss_value, model$trainable_variables[[1]])
  })
  
  hess_diag <- tape1$gradient(grad, model$trainable_variables[[1]])
  hess_diag_array <- as.array(hess_diag)
  
  
  # Computing cross-derivatives
  
  # Create index combinations for all (gene, celltype, covariate) triplets
  index_grid <- expand.grid(
    gene = seq_len(num_genes),
    celltype = seq_len(num_celltypes),
    covariate = 2:num_covariates  # Skip intercept
  )
  
  total_combinations <- nrow(index_grid)
  cat(sprintf("Processing %d combinations...\n", total_combinations))
  
  # Computing cross derivative
  cross_derivative <- function(model, counts, gene, celltype,
                               cov_idx, dtype = "float64") {
    
    H_cb <- tryCatch({
      
      with(tf$GradientTape(persistent = FALSE) %as% tape_outer, {
        
        tape_outer$watch(model$trainable_variables[[1]])
        
        with(tf$GradientTape(persistent = FALSE) %as% tape_inner, {
          tape_inner$watch(model$trainable_variables[[1]])
          loss_inner <- model(counts)
        })
        
        grad_inner <- tape_inner$gradient(loss_inner, model$trainable_variables[[1]])
        
        if (is.null(grad_inner)) {
          return(0)
        }
        
        indices <- tf$constant(
          matrix(c(0L, as.integer(gene - 1), as.integer(celltype - 1)), nrow = 1)
        )
        
        grad_c_element <- tf$gather_nd(grad_inner, indices)
        
        # Compute second gradient
        hess_c_wrt_all <- tape_outer$gradient(grad_c_element,
                                              model$trainable_variables[[1]])
        
        if (!is.null(hess_c_wrt_all)) {
          hess_c_array <- as.array(hess_c_wrt_all)
          cross_deriv <- hess_c_array[cov_idx, gene, celltype]
          return(cross_deriv)
        } else {
          return(0)
        }
      })
      
    }, error = function(e) {
      0
    })
    
    H_cb
  }
  
  # Progress tracking
  pb <- txtProgressBar(min = 0, max = total_combinations, style = 3)
  counter <- 0
  
  # Define the computation function for one (gene, celltype, covariate) combination
  compute_one_covariance <- function(idx) {
    
    # Extract indices
    g <- index_grid$gene[idx]
    ct <- index_grid$celltype[idx]
    cov_idx <- index_grid$covariate[idx]
    
    # Get diagonal Hessian elements
    H_cc <- hess_diag_array[1, g, ct]           # ∂²L/∂c²
    H_bb <- hess_diag_array[cov_idx, g, ct]     # ∂²L/∂b²
    
    # Compute the cross-derivative term ∂²L/∂c∂b
    H_cb <- cross_derivative(
      model = model,
      counts = TFcounts,
      gene = g,
      celltype = ct,
      cov_idx = cov_idx,
      dtype = dtype
    )
    
    H_bc <- H_cb  # Symmetry of Hessian
    
    # Construct 2×2 Hessian block
    hessian_2x2 <- matrix(
      c(H_cc, H_bc, H_cb, H_bb),
      nrow = 2,
      ncol = 2,
      byrow = TRUE
    )
    
    # Invert to get covariance matrix
    cov_matrix <- tryCatch({
      -solve(hessian_2x2)
    }, error = function(e) {
      tryCatch({
        -MASS::ginv(hessian_2x2)
      }, error = function(e2) {
        matrix(NA, 2, 2)
      })
    })
    
    # Update progress
    counter <<- counter + 1
    setTxtProgressBar(pb, counter)
    
    # Return result as list
    list(
      gene = g,
      celltype = ct,
      covariate = cov_idx - 1,
      cov_matrix = cov_matrix
    )
  }
  
  # Apply computation across all combinations
  # Parallel version
  if (parallel && !is.null(n_cores)) {
    cat(sprintf("Using parallel processing with %d cores \n", n_cores))
    library(parallel)
    library(pbapply)
    cl <- makeCluster(n_cores)
    clusterExport(cl, c("model", "TFcounts", "hess_diag_array", "dtype",
                        "index_grid", "cross_derivative"),
                  envir = environment())
    
    # Load required packages in each worker
    clusterEvalQ(cl, {
      library(tensorflow)
      library(keras)
      library(MASS)
    })
    
    results <- pblapply(X = seq_len(total_combinations),
                        FUN = compute_one_covariance,
                        cl = cl)
    stopCluster(cl)
    
  } else {
    # Sequential version
    results <- pblapply(seq_len(total_combinations), compute_one_covariance)
  }
  
  close(pb)
  cat("\n")
  cat("Organizing results into array \n")
  
  # Initialize output array
  covariances <- array(
    NA,
    dim = c(num_genes, num_celltypes, num_covariates - 1, 2, 2),
    dimnames = list(
      gene = NULL,
      celltype = NULL,
      covariate = NULL,
      param = c("c", "b"),
      param = c("c", "b")
    )
  )
  
  # Populate with results
  invisible(lapply(results,
                   function(res) {
                     covariances[res$gene, res$celltype, res$covariate, , ] <<- res$cov_matrix
                   }))
  
  covariances
}



# Parameter covariance calculation using the Fisher information (IRLS weight based)

param_covar_Fisher <- function(model, counts, colData, design,
                               parallel = TRUE,
                               n_cores = NULL,
                               verbose = TRUE) {
  
  W_param <- model$get_weights()[[1]]
  H_param <- model$get_weights()[[2]]
  
  num_covariates <- dim(W_param)[1]
  num_genes <- dim(W_param)[2]
  num_celltypes <- dim(W_param)[3]
  num_samples <- ncol(counts)
  
  modelMatrix <- model.matrix(design, data = colData)
  x_values <- modelMatrix[, 2]
  n_samples <- colSums(counts)
  
  if (verbose) {
    cat(sprintf("Dimensions: %d genes × %d cell types × %d covariates\n",
                num_genes, num_celltypes, num_covariates - 1))
  }
  
  # Create grid of all (ct, s, cov_idx) combinations
  alpha0_grid <- expand.grid(
    ct = seq_len(num_celltypes),
    s = seq_len(num_samples),
    cov_idx = seq_len(num_covariates)
  )
  
  # Compute alpha0 for each combination
  alpha0_values <- lapply(seq_len(nrow(alpha0_grid)),
                          function(i) {
                            ct <- alpha0_grid$ct[i]
                            s <- alpha0_grid$s[i]
                            cov_idx <- alpha0_grid$cov_idx[i]
                            
                            lambda_ct_s <- exp(H_param[ct, s])
                            
                            # Sum over genes
                            alpha0 <- sum(sapply(seq_len(num_genes),
                                                 function(g) {
                                                   if (cov_idx == 1) {
                                                     exp(W_param[1, g, ct]) * lambda_ct_s
                                                   } else {
                                                     exp(W_param[1, g, ct] + W_param[cov_idx, g, ct] * x_values[s]) * lambda_ct_s
                                                   }
                                                 }
                            )
                            )
                            
                            list(ct = ct, s = s, cov_idx = cov_idx, alpha0 = alpha0)
                            
                          })
  
  # Organize into array
  alpha0_array <- array(0, dim = c(num_celltypes, num_samples, num_covariates))
  invisible(lapply(alpha0_values,
                   function(item) {
                     alpha0_array[item$ct, item$s, item$cov_idx] <<- item$alpha0
                   }))
  
  index_grid <- expand.grid(
    gene = seq_len(num_genes),
    celltype = seq_len(num_celltypes),
    covariate = 2:num_covariates
  )
  
  compute_fisher_cov <- function(idx) {
    
    g <- index_grid$gene[idx]
    ct <- index_grid$celltype[idx]
    cov_idx <- index_grid$covariate[idx]
    
    c_param <- W_param[1, g, ct]
    b_param <- W_param[cov_idx, g, ct]
    lambda_ct <- exp(H_param[ct, ])
    
    # Computing alpha_gs
    alpha_gs <- sapply(seq_len(num_samples),
                       function(s) {
                         exp(c_param + b_param * x_values[s]) * lambda_ct[s]
                       })
    
    # Get precomputed α0
    alpha0_s <- alpha0_array[ct, , cov_idx]
    
    # Expected count
    mu_s <- n_samples * (alpha_gs / alpha0_s)
    
    # IRLS weights
    w_raw <- (mu_s * (n_samples - mu_s) / n_samples) *
      ((1 + alpha0_s) / (n_samples + alpha0_s))
    
    
    weights <- ifelse(is.finite(w_raw) & w_raw > 0, w_raw, 1e-10)
    
    # Fisher Information computation
    I_11 <- sum(weights)
    I_12 <- sum(weights * x_values)
    I_22 <- sum(weights * x_values^2)
    
    fisher_mat <- matrix(c(I_11, I_12, I_12, I_22), 2, 2)
    
    # Invert to get covariance
    cov_mat <- tryCatch(
      solve(fisher_mat),
      error = function(e) tryCatch(
        MASS::ginv(fisher_mat),
        error = function(e2) matrix(NA_real_, 2, 2)
      )
    )
    
    list(
      gene = g,
      celltype = ct,
      covariate = cov_idx - 1,
      cov_matrix = cov_mat
    )
  }
  
  # Execute with parallel computation
  
  start_time <- Sys.time()
  total_combinations <- nrow(index_grid)
  
  if (!requireNamespace("pbapply", quietly = TRUE)) install.packages("pbapply")
  library(pbapply)
  
  if (parallel && !is.null(n_cores)) {
    if (verbose) cat(sprintf("Parallel computation with %d cores \n", n_cores))
    
    cl <- parallel::makeCluster(n_cores)
    parallel::clusterExport(cl,
                            c("index_grid", "W_param", "H_param", "x_values",
                              "n_samples", "num_samples", "alpha0_array"),
                            envir = environment())
    parallel::clusterEvalQ(cl, library(MASS))
    
    results <- pblapply(seq_len(total_combinations), compute_fisher_cov, cl = cl)
    
    parallel::stopCluster(cl)
  } else {
    if (verbose) cat("Sequential computation...\n")
    results <- pblapply(seq_len(total_combinations), compute_fisher_cov)
  }
  
  elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
  if (verbose) cat(sprintf("\n Done: %.1fs (%.2f min)\n\n", elapsed, elapsed / 60))
  
  
  # Organize results
  
  covariances <- array(NA_real_,
                       dim = c(num_genes, num_celltypes, num_covariates - 1, 2, 2))
  
  invisible(lapply(results,
                   function(res) {
                     covariances[res$gene, res$celltype, res$covariate, , ] <<- res$cov_matrix
                   }))
  
  covariances
}


# Approximate standard error via Delta method
se_DeltaMethod <- function(c_uv, b_uv, all_c, all_b, sigma_uv, gamma_uv) {
  
  # Precompute totals for efficiency
  exp_c <- exp(all_c)
  exp_cb <- exp(all_c + all_b)
  T_base <- sum(exp_c)
  T_pert <- sum(exp_cb)
  
  # Remove focal gene from sums
  T_base_minus_u <- T_base - exp(c_uv)
  T_pert_minus_u <- T_pert - exp(c_uv + b_uv)
  
  # Partial derivative of γ_uv with respect to c_uv
  dgamma_dc <- exp(c_uv + b_uv) *
    (T_pert_minus_u - exp(b_uv) * T_base_minus_u) / (T_pert^2)
  
  # Partial derivative of γ_uv with respect to b_uv
  dgamma_db <- exp(b_uv) *
    (exp(c_uv) * T_pert_minus_u + T_base_minus_u * T_pert_minus_u) / (T_pert^2)
  
  # Gradient vector
  gradient <- c(dgamma_dc, dgamma_db)
  
  # Variance of gamma via Delta method
  var_gamma <- as.numeric(t(gradient) %*% sigma_uv %*% gradient)
  
  # Protect against negative variance (numerical issues)
  if (is.na(var_gamma) || var_gamma < 0) {
    var_gamma <- 1e-10
  }
  
  # Standard error of log2 fold change
  se <- sqrt(var_gamma) / (abs(gamma_uv) * log(2))
  
  # Return finite value
  if (!is.finite(se)) se <- NA_real_
  
  se
}

# Gene expression differentiation (GED) estimation.
cellType_de <- function(W_param, gene_names, cellType_names,
                        covariance_matrices, alpha = 0.05) {
  
  num_covariates <- dim(W_param)[1] - 1
  num_genes <- dim(W_param)[2]
  num_cellTypes <- dim(W_param)[3]
  
  cat(sprintf("Computing DE for %d covariates, %d cell types, %d genes\n", num_covariates, num_cellTypes, num_genes))
  
  # Log-sum-exp trick for numerical stability
  log_sumExp <- function(x) {
    max_x <- max(x, na.rm = TRUE)
    if (!is.finite(max_x)) return(-Inf)
    max_x + log(sum(exp(x - max_x)))
  }
  
  # Process each covariate
  deResults_all <- lapply(seq_len(num_covariates),
                          function(cov_idx) {
                            cat(sprintf("  Processing covariate %d/%d\n", cov_idx, num_covariates))
                            
                            # Process each cell type
                            ct_results <- lapply(seq_len(num_cellTypes),
                                                 function(ct_idx) {
                                                   cellType <- cellType_names[ct_idx]
                                                   
                                                   # Extract parameters for this cell type
                                                   c_params <- W_param[1, , ct_idx]              # Intercepts
                                                   b_params <- W_param[1 + cov_idx, , ct_idx]    # Covariate effects
                                                   
                                                   # Compute totals for normalization
                                                   T_base <- log_sumExp(c_params)
                                                   T_pert <- log_sumExp(c_params + b_params)
                                                   
                                                   # Process all genes of this specific cell type
                                                   gene_results <- lapply(seq_len(num_genes),
                                                                          function(g_idx) {
                                                                            c_uv <- c_params[g_idx]
                                                                            b_uv <- b_params[g_idx]
                                                                            
                                                                            # Normalized fold change
                                                                            gamma_uv <- exp(b_uv + T_base - T_pert)
                                                                            
                                                                            # Log2 fold change
                                                                            LFC_uv <- log2(gamma_uv)
                                                                            
                                                                            # Standard error via Delta method
                                                                            se_lfc <- se_DeltaMethod(
                                                                              c_uv = c_uv,
                                                                              b_uv = b_uv,
                                                                              all_c = c_params,
                                                                              all_b = b_params,
                                                                              sigma_uv = covariance_matrices[g_idx, ct_idx, cov_idx, , ],
                                                                              gamma_uv = gamma_uv
                                                                            )
                                                                            
                                                                            # Wald test
                                                                            wald_stat <- LFC_uv / se_lfc
                                                                            pvalue <- 2 * pnorm(-abs(wald_stat))
                                                                            
                                                                            data.frame(
                                                                              gene = gene_names[g_idx],
                                                                              cellType = cellType,
                                                                              covariate = cov_idx,
                                                                              baseMean = exp(c_uv),
                                                                              log2FoldChange = LFC_uv,
                                                                              lfcSE = se_lfc,
                                                                              stat = wald_stat,
                                                                              pvalue = pvalue,
                                                                              stringsAsFactors = FALSE
                                                                            )
                                                                            
                                                                          })
                                                   
                                                   # Combine all genes for this cell type
                                                   ct_df <- do.call(rbind, gene_results)
                                                   
                                                   # Apply FDR correction within the cell type
                                                   ct_df$padj <- p.adjust(ct_df$pvalue, method = "BH")
                                                   ct_df$significant <- ct_df$padj < alpha & !is.na(ct_df$padj)
                                                   
                                                   ct_df
                                                 })
                            
                            # Combine all cell types for this covariate
                            do.call(rbind, ct_results)
                          })
  
  # Combine all covariates
  final_results <- do.call(rbind, deResults_all)
  rownames(final_results) <- NULL
  
  cat(sprintf("Significant genes: %d (%.1f%%)\n",
              sum(final_results$significant,
                  na.rm = TRUE),
              100 * mean(final_results$significant, na.rm = TRUE)))
  
  final_results
}


model <- DMM(counts, coldata, W, design)
model$set_weights(kfoCall2)


# By using Fisher information based covariance matrix
covMat_Fisher <- param_covar_Fisher(model = model,
                                    counts = counts,
                                    colData = coldata,
                                    design = design,
                                    parallel = TRUE,
                                    n_cores = 32,
                                    verbose = TRUE)

str(covMat_Fisher)

# Differential gene expression analysis
cellDEG_Fisher <- cellType_de(kfoCall2[[1]], rownames(W), colnames(W), covMat_Fisher, alpha = 0.05)

boxplot(cellDEG_Fisher$padj)
table(cellDEG_Fisher$padj < 0.05)

# Cell type specific significantly differentially expressed genes.
table(cellDEG_Fisher$cellType, cellDEG_Fisher$significant)


# Hessian based covariance matrix

covMat_Hessian <- param_covar_Hessian(model = model,
                                      counts = counts,
                                      parallel = TRUE,
                                      n_cores = 32)

str(covMat_Hessian)

# Differential gene expression analysis
cellDEG_Hessian <- cellType_de(kfoCall2[[1]], rownames(W), colnames(W), covMat_Hessian, alpha = 0.05)
boxplot(cellDEG_Hessian$padj)
table(cellDEG_Hessian$padj < 0.05)

# Cell type specific significantly differentially expressed genes.
table(cellDEG_Hessian$cellType, cellDEG_Hessian$significant)

