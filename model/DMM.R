
# DMM

library(keras)
library(tensorflow)
tf$constant("Hello Tensorflow!")

# Construct the Dirichlet-multinomial model to deconvolute bulk RNA-seq data; while using single-cell RNA-seq data as Dirichlet prior. 
DMM <- function(counts, colData, initGEP, design, dtype = "float64"){
  
  ## designing the model matrix
  modelMatrix <- model.matrix(design, data = colData)
  numSamples <- nrow(colData)
  
  ## check if the prior matrix are in proper shape
  if (length(dim(initGEP)) == 2){
    numGenes <- NROW(initGEP)
    numCelltypes <- NCOL(initGEP)
    numberInitialGEPs <- 1
  } else if (length(dim(initGEP)) == 3){
    numGenes <- dim(initGEP)[2]
    numCelltypes <- dim(initGEP)[3]
    numberInitialGEPs <- dim(initGEP)[1]
  } else{
    stop("initGEP is neither a 2D matrix nor a tensor with 3 dimensions")
  }
  
  ## Constructing the prior matrix
  W <- array(0, dim = c(NCOL(modelMatrix), numGenes, numCelltypes))
  
  # Adding small constant with prior matrix for numerical stability
  if (length(dim(initGEP)) == 2) {
    W[1,,] <- initGEP + 1e-8
  } else {
    for (i in 1:numberInitialGEPs) {
      W[i,,] <- initGEP[i,,] + 1e-8
    }
  }
  
  keras_model_custom(
    model_fn = function(self){
      ## modelMatrix
      self$modelMatrix <- tf$constant(modelMatrix, dtype = dtype)
      
      ## Gene expression parameters
      self$W <- tf$Variable(W, dtype = dtype, trainable = TRUE, name = "W")
      
      ## Cell type abundances
      self$H <- tf$Variable(
        array(rnorm(numCelltypes * numSamples, mean = 0, sd = 0.1),
              dim = c(numCelltypes, numSamples)),
        dtype = dtype, trainable = TRUE, name = "H"
      )
      
      # Number of samples
      self$numSamples <- tf$constant(as.integer(numSamples))
      
      function(counts, mask = NULL, training = TRUE){
        # Transform H to positive scale
        H <- tf$exp(self$H)
        W <- tf$expand_dims(self$W, axis = 0L)
        W <- tf$tile(W, c(self$numSamples, 1L, 1L, 1L))
        # Apply covariate effects
        modelMatrix <- tf$expand_dims(tf$expand_dims(self$modelMatrix, axis = 2L), axis = 3L)
        W <- tf$reduce_sum(W * modelMatrix, axis = 1L)
        W <- tf$exp(W)
        
        # Compute alpha using proper tensor operations
        H <- tf$transpose(H)
        H <- tf$expand_dims(H, axis = 1L)
        alpha <- tf$reduce_sum(W * H, axis = 2L)
        
        alpha <- tf$transpose(alpha)
        alphaN <- counts + alpha
        tf$reduce_sum(tf$math$lbeta(alpha) - tf$math$lbeta(alphaN))
      }
    }
  )
}

# Model optimization / MLE by L-BFGS procedure

OptDMM <- function(counts, colData, initGEP, design,
                   tol = .Machine$double.eps,
                   maxit = 2000,
                   maxit_final = 5000,
                   convergence_threshold = 0.1,
                   max_final_attempts = 500,
                   dtype = "float64",
                   verbose = TRUE) {
  
  numSamples <- NCOL(counts)
  model <- DMM(counts, colData, initGEP, design, dtype = dtype)
  dims <- lapply(model$get_weights(), dim)
  
  GRAD <- NULL
  
  
  targetH <- function(p) {
    weights <- model$get_weights()
    weights[[2]] <- array(p, dim = dims[[2]])
    model$set_weights(weights)
    
    with(tf$GradientTape() %as% tape, {
      tape$watch(model$trainable_variables[[2]])
      loss_value <- model(counts)
    })
    
    GRAD <<- unlist(lapply(tape$gradient(loss_value, model$trainable_variables[[2]]),
                           function(x) as.array(x)))
    as.numeric(loss_value)
  }
  
  targetW <- function(p) {
    weights <- model$get_weights()
    weights[[1]] <- array(p, dim = dims[[1]])
    model$set_weights(weights)
    
    with(tf$GradientTape() %as% tape, {
      tape$watch(model$trainable_variables[[1]])
      loss_value <- model(counts)
    })
    
    GRAD <<- unlist(lapply(tape$gradient(loss_value, model$trainable_variables[[1]]),
                           function(x) as.array(x)))
    as.numeric(loss_value)
  }
  
  gradient <- function(p) {
    as.numeric(GRAD)
  }
  
  # Helper function: for checking convergence
  
  check_convergence <- function() {
    # Compute loss and gradient norm
    TFcounts <- tf$constant(counts, dtype = dtype)
    
    with(tf$GradientTape() %as% tape, {
      tape$watch(model$trainable_variables[[1]])
      loss_value <- model(TFcounts)
    })
    
    grad <- tape$gradient(loss_value, model$trainable_variables[[1]])
    
    loss_scalar <- as.numeric(loss_value)
    grad_array <- as.array(grad)
    grad_norm <- sqrt(sum(grad_array^2))
    grad_max <- max(abs(grad_array))
    
    list(
      loss = loss_scalar,
      grad_norm = grad_norm,
      grad_max = grad_max,
      converged = (grad_norm < convergence_threshold)
    )
  }
  
  
  if (verbose) cat("\n Initial H optimization \n")
  
  h <- unlist(model$get_weights()[[2]])
  optH <- optim(
    par = h,
    fn = targetH,
    gr = gradient,
    method = "L-BFGS-B",
    control = list(trace = as.integer(verbose), maxit = 5000),
    lower = -20,
    upper = 15
  )
  
  # Update model with optimized H
  pars <- model$get_weights()
  pars[[2]] <- array(optH$par, dim = dims[[2]])
  model$set_weights(pars)
  
  if (verbose) cat(sprintf("Initial H optimization complete. Loss: %.6f\n", optH$value))
  
  
  if (verbose) cat("\n Alternating optimization \n")
  
  oldPars <- unlist(model$get_weights())
  
  for (iter in seq_len(maxit)) {
    
    # Optimize H
    h <- unlist(model$get_weights()[[2]])
    optH <- optim(
      par = h,
      fn = targetH,
      gr = gradient,
      method = "L-BFGS-B",
      control = list(maxit = 100),
      lower = -20,
      upper = 15
    )
    
    pars <- model$get_weights()
    pars[[2]] <- array(optH$par, dim = dims[[2]])
    model$set_weights(pars)
    
    # Optimize W
    w <- unlist(model$get_weights()[[1]])
    optW <- optim(
      par = w,
      fn = targetW,
      gr = gradient,
      method = "L-BFGS-B",
      control = list(maxit = 500),
      lower = -20,
      upper = 20
    )
    
    pars <- model$get_weights()
    pars[[1]] <- array(optW$par, dim = dims[[1]])
    model$set_weights(pars)
    
    currentPars <- unlist(model$get_weights())
    
    if (verbose) {
      cat(sprintf("Iteration %d - Mean parameter change: %.6e, Loss: %.6f\n",
                  iter, mean(abs(currentPars - oldPars)), optW$value))
    }
    
    # Convergence criteria
    if (all(abs(currentPars - oldPars) < tol)) {
      if (verbose) cat(sprintf("Alternating optimization converged at iteration %d\n", iter))
      break
    }
    
    oldPars <- currentPars
  }
  
  cat(" Final W optimization with convergence checking \n")
  
  
  for (iter in seq_len(max_final_attempts)) {
    
    if (verbose) {
      cat(sprintf(" Optimization attempt %d/%d \n", iter, max_final_attempts))
    }
    
    # Optimize W
    w <- unlist(model$get_weights()[[1]])
    
    optW <- optim(
      par = w,
      fn = targetW,
      gr = gradient,
      method = "L-BFGS-B",
      control = list(
        trace = 1,
        maxit = maxit_final,
        factr = 1e6  # Tighter convergence tolerance
      ),
      lower = -20,
      upper = 20
    )
    
    # Update model with optimized parameters
    pars <- model$get_weights()
    pars[[1]] <- array(optW$par, dim = dims[[1]])
    model$set_weights(pars)
    
    
    cat("Checking model convergence...\n")
    
    conv_check <- check_convergence()
    
    if (verbose) {
      cat(sprintf("Loss: %.6f\n", conv_check$loss))
      cat(sprintf("||gradient||: %.6e\n", conv_check$grad_norm))
      cat(sprintf("max|gradient|: %.6e\n", conv_check$grad_max))
      cat(sprintf("Converged: %s\n\n",
                  ifelse(conv_check$converged, "YES ", "NO ")))
    }
    
    
    if (conv_check$converged) {
      if (verbose) {
        cat(" Model Converged ")
        cat(sprintf("Final loss: %.6f\n", conv_check$loss))
        cat(sprintf("Final gradient norm: %.6e\n", conv_check$grad_norm))
        cat("\n")
      }
      
      break
      
    }
    pars
  }
  pars
}

# Maximum likelihood estimation

dtype = "float64"
design = ~ class
model <- DMM(counts, coldata, W, design)

kfoCall2 <- OptDMM(
  counts = counts,
  colData = coldata,
  initGEP = W,
  design = design,
  maxit = 1000,
  maxit_final = 2000,
  convergence_threshold = 1.00,
  max_final_attempts = 15,
  verbose = TRUE
)

str(kfoCall2)
