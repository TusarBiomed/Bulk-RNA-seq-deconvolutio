library(keras)
library(tensorflow)
tf$constant("Hello Tensorflow!")

# source(DMMprac.R) # DMM() and OptDMM()

# Wrapper functions
# DMM parameters <-> Csiszar parameters: Translation between DMM and Csiszar parameters

# saturated categorical design
design_info <- function(X) {
  key <- apply(X, 1, paste, collapse = "|")
  ukey <- unique(key)
  
  Xu  <- X[match(ukey, key), , drop = FALSE]
  
  if (nrow(Xu) != ncol(X) || qr(Xu)$rank != ncol(X))
    stop("Saturated categorical design required one coefficient per condition")
  list(grp = match(key, ukey),
       Xu = Xu,
       M = nrow(Xu),
       R = ncol(X))
}


dmm_to_csz <- function(model, di) {
  w <- model$get_weights()
  
  B <- w[[1]]
  H <- exp(w[[2]])
  
  G <- dim(B)[2]
  K <- dim(B)[3]
  
  Wu <- exp(di$Xu %*% matrix(B, di$R, G * K)) # M x (G*K)
  
  list(W = array(t(Wu), c(G, K, di$M)), 
       tau = colSums(H), 
       P = sweep(H, 2, colSums(H), "/"))
}

# writes the update back into the SAME model
csz_to_dmm <- function(model, st, di) {
  G <- dim(st$W)[1]
  K <- dim(st$W)[2]
  
  B <- array(solve(di$Xu, 
                   t(matrix(log(st$W), 
                            G * K, di$M))),
             c(di$R, G, K))
  
  model$set_weights(list(B,
                         log(pmax(sweep(st$P, 
                                        2, st$tau, "*"),
                                  1e-300))))
  invisible(model)
}

# Csiszar updates
alpha_stratified <- function(W, P, grp) { # W^(g(j)) %*% p_.j (G x S)
  vapply(seq_len(ncol(P)), 
         function(j) 
           drop(W[, ,
                  grp[j]] %*% P[, j]),
         
         numeric(dim(W)[1]))
}



## sample level: Csiszar & Shields Example 5.1 in mass-fraction form, then q -> p
csiszar_E_step <- function(W, Y, P, grp, inner = 5) {
  
  idx <- lapply(seq_len(dim(W)[3]), 
                function(g) 
                  which(grp == g))
  
  blocks <- lapply(seq_along(idx), 
                   function(g) {
                     Wg <- W[, , g]
                     ck <- colSums(Wg)
                     
                     omega <- sweep(Wg, 2, ck, "/")
                     
                     Yg <- Y[, idx[[g]], drop = FALSE]
                     
                     phat <- sweep(Yg, 2, colSums(Yg), "/")
                     
                     q  <- P[, idx[[g]], drop = FALSE] * ck
                     
                     q <- sweep(q, 2, colSums(q), "/")
                     
                     q  <- Reduce(function(q, i) q * crossprod(omega, phat / pmax(omega %*% q, 1e-300)),
                                  seq_len(inner), q) # inner Csiszar iterations
                     
                     p  <- q / ck
                     
                     sweep(p, 2, colSums(p), "/")
                     
                   })
  P[, unlist(idx)] <- do.call(cbind, blocks)
  
  P
}

## condition level: weighted mean W^(g)_ik = sum_{j in g} p_kj y_ij / sum_{j in g} p_kj
weighted_mean_M_step <- function(Y, P, grp, M, floor = 1e-8) {
  simplify2array(lapply(seq_len(M), 
                        function(g) {
                          idx <- which(grp == g)
                          
                          pmax(sweep(Y[, idx,
                                       drop = FALSE] %*% t(P[, idx, drop = FALSE]),
                                     2,
                                     rowSums(P[, idx, drop = FALSE]), "/"),
                               floor)
                        }))
}

# Loss function: returns the DMM negative log-likelihood by calling the model on a float64 tensor.
nll_dmm <- function(model, counts) {
  as.numeric(model(tf$constant(counts, 
                               dtype = "float64")))
}

# Gradient function: returns the gradient of that loss with respect to variable v (1 = B, 2 = logH)
# v = 1: W (design coefficients), 2: H (log abundances)
grad_dmm <- function(model, counts, v) { 
  TFc <- tf$constant(counts, dtype = "float64")
  
  with(tf$GradientTape() %as% tape, { 
    tape$watch(model$trainable_variables[[v]])
    loss <- model(TFc) })
  
  as.numeric(as.array(tape$gradient(loss, 
                                    model$trainable_variables[[v]])))
}

## relative gradient norm of the final model (the same stationarity diagnostic for every method)
final_grad_norm <- function(model, counts) {
  g <- c(grad_dmm(model, counts, 1), 
         grad_dmm(model, counts, 2))
  
  sqrt(sum(g^2)) / max(1, abs(nll_dmm(model, counts)))
}


## precision step: per-sample scale tau_j by L-BFGS on the DMM loss (shift of logH_.j) 
update_tau <- function(model, counts, st, maxit = 20) {
  K <- nrow(st$P)
  S <- ncol(st$P)
  logP <- log(pmax(st$P, 1e-300))
  w <- model$get_weights()
  
  setH <- function(ls) { 
    w[[2]] <<- logP + rep(ls, each = K)
    
    model$set_weights(w) 
  }
  
  fn <- function(ls) { 
    setH(ls)
    nll_dmm(model, counts) 
  }
  
  gr <- function(ls) { 
    setH(ls)
    colSums(matrix(grad_dmm(model, counts, 2), 
                   K, 
                   S)) 
  }
  
  ls0 <- log(st$tau)
  f0 <- fn(ls0)
  o  <- optim(ls0, 
              fn, 
              gr, 
              method = "L-BFGS-B", 
              lower = -15, 
              upper = 12, 
              control = list(maxit = maxit))
  
  f1 <- fn(o$par)
  exp(if (o$convergence < 50 && is.finite(f1) && f1 <= f0) o$par else ls0)
}

# Optimization
# Monitoring relative change of the DMM NLL
new_monitor <- function(nll0, tol, patience) {
  e <- new.env()
  
  e$prev <- nll0
  e$streak <- 0
  e$trace <- nll0
  e$inc <- 0
  
  e$update <- function(nll) {
    
    d <- abs(nll - e$prev) / max(1, abs(e$prev)) # delta_t
    
    if (nll > e$prev + 1e-10 * max(1, abs(e$prev))) {
      e$inc <- e$inc + 1
    }
    
    e$streak <- if (d < tol) e$streak + 1 else 0
    
    e$trace <- c(e$trace, nll)
    e$prev <- nll
    
    e$streak >= patience
  }
  e
}


finish <- function(model, counts, mon, it, status, t0, method) {
  list(model = model,
       nll = tail(mon$trace, 1),
       nll_trace = mon$trace, 
       iters = it,
       status = status,
       converged = status == "converged",
       n_increases = mon$inc,
       grad_norm_rel = final_grad_norm(model, counts),
       secs = proc.time()[["elapsed"]] - t0,
       method = method)
}


# Csiszar-style alternating optimization
OptDMM_csiszar <- function(model, counts, X, maxit = CONV$maxit, tol = CONV$tol,
                           patience = CONV$patience, inner = 5) {
  
  t0 <- proc.time()[["elapsed"]]
  di <- design_info(X)
  st <- dmm_to_csz(model, di)
  
  nll <- nll_dmm(model, counts)
  mon <- new_monitor(nll, tol, patience)
  status <- "max_iter"
  
  for (it in seq_len(maxit)) {
    w_prev <- model$get_weights()
    
    st$P <- csiszar_E_step(st$W, counts, st$P, di$grp, inner) # sample level
    st$W <- weighted_mean_M_step(counts, st$P, di$grp, di$M) # condition level
    
    csz_to_dmm(model, st, di)
    
    st$tau <- update_tau(model, counts, st)
    csz_to_dmm(model, st, di) # precision, write back
    
    nll_new <- nll_dmm(model, counts)
    if (!is.finite(nll_new) || nll_new > nll) { 
      model$set_weights(w_prev)
      
      status <- "stalled"
      
      break 
    }
    
    nll <- nll_new
    if (mon$update(nll)) { 
      
      status <- "converged"
      
      break }
  }
  
  finish(model, counts, mon, it, status, t0, "csiszar")
}

# L-BFGS-style model optimization (run OptDMM exactly as it is)
run_unchanged_OptDMM <- function(sim, seed, ...) {
  t0 <- proc.time()[["elapsed"]]
  
  set.seed(seed) # same H start as the other arms
  out   <- capture.output(
    pars <- OptDMM(sim$Y,
                   sim$colData,
                   sim$initGEP, 
                   ~ class, 
                   verbose = TRUE, ...))
  
  model <- DMM(sim$Y, sim$colData, sim$initGEP, ~ class)
  model$set_weights(pars)
  
  conv  <- any(grepl("Model Converged", out))
  
  list(model = model,
       nll = nll_dmm(model, sim$Y),
       iters = sum(grepl("^Iteration ", out)),
       status = if (conv) "converged" else "not_converged",
       converged = conv, 
       n_increases = NA,
       grad_norm_rel = final_grad_norm(model, sim$Y), 
       secs = proc.time()[["elapsed"]] - t0, 
       method = "lbfgs")
}

# Block L-BFGS style optimization of model parameters.
# The optimization can start from any weights. Therefore, appropriate for bootstrap refits. 

OptDMM_model <- function(model, counts, X, maxit = 60, tol = CONV$tol, patience = CONV$patience,
                         maxit_H0 = 1000, maxit_H = 100, maxit_W = 500) {
  
  t0 <- proc.time()[["elapsed"]]
  
  block <- function(v, maxit_b) {
    w <- model$get_weights()
    dv <- dim(w[[v]])
    
    setv <- function(p) { 
      w[[v]] <<- array(p, dv)
      model$set_weights(w) 
    }
    
    o <- optim(as.vector(w[[v]]), 
               function(p) { 
                 setv(p)
                 nll_dmm(model, counts) 
               },
               
               function(p) {
                 setv(p)
                 grad_dmm(model, counts, v) 
               },
               
               method = "L-BFGS-B",
               lower = -20,
               upper = if (v == 1) 20 else 15,
               control = list(maxit = maxit_b))
    
    setv(o$par)
  }
  
  block(2, maxit_H0)
  
  mon <- new_monitor(nll_dmm(model, counts),
                     tol, 
                     patience)
  
  status <- "max_iter"
  
  for (it in seq_len(maxit)) { 
    block(2, maxit_H)
    block(1, maxit_W)
    
    if (mon$update(nll_dmm(model, counts))) { 
      status <- "converged"
      
      break 
    } 
  }
  
  finish(model, counts, mon, it, status, t0, "lbfgs")
}

## Hybrid: Csiszar for P (sample level) and L-BFGS for W^(g) (condition level)
OptDMM_hybrid <- function(model, counts, X, maxit = 100, 
                          tol = CONV$tol, patience = CONV$patience,
                          inner = 5, maxit_W = 50) {
  
  t0 <- proc.time()[["elapsed"]]
  di <- design_info(X)
  
  nll <- nll_dmm(model, counts)
  mon <- new_monitor(nll, tol, patience)
  
  status <- "max_iter"
  
  for (it in seq_len(maxit)) {
    w_prev <- model$get_weights()
    st <- dmm_to_csz(model, di)
    
    st$P <- csiszar_E_step(st$W, counts, st$P, di$grp, inner) # sample level
    
    csz_to_dmm(model, st, di)
    w <- model$get_weights()
    dB <- dim(w[[1]]) # condition level
    
    setB <- function(p) { 
      w[[1]] <<- array(p, dB) 
      model$set_weights(w) 
    }
    
    o <- optim(as.vector(w[[1]]),
               function(p) { 
                 setB(p)
                 nll_dmm(model, counts) 
               },
               
               function(p) { 
                 setB(p)
                 grad_dmm(model, counts, 1) 
               },
               
               method = "L-BFGS-B", 
               lower = -20, 
               upper = 20, 
               control = list(maxit = maxit_W))
    
    setB(o$par)
    
    st <- dmm_to_csz(model, di)
    st$tau <- update_tau(model, counts, st)
    
    csz_to_dmm(model, st, di)
    nll_new <- nll_dmm(model, counts)
    
    if (!is.finite(nll_new) || nll_new > nll) { 
      model$set_weights(w_prev)
      
      status <- "stalled"
      
      break 
    }
    
    nll <- nll_new
    if (mon$update(nll)) { 
      status <- "converged"
      
      break 
      
    }
  }
  
  finish(model, counts, mon, it, status, t0, "hybrid")
}

# Simulation from the DMM with known parameters.
# The effects are balanced within each cell type, so that null genes have Delta_ik = 0.

simulate_dmm_design <- function(G = 100, K = 3, S_per_group = 12, 
                                c0 = 2e4, conc = 6, n_lib = 5e4,
                                frac_de = 0.10, init_noise = 0.5, seed = 1) {
  
  set.seed(seed)
  S <- 2 * S_per_group
  
  colData <- data.frame(class = factor(rep(c("A", "B"), each = S_per_group)))
  
  X <- model.matrix(~ class, colData)
  grp <- rep(1:2, 
             each = S_per_group)
  
  f <- matrix(rlnorm(G * K, 
                     0, 1),
              G, K)
  
  mk <- matrix(runif(G * K) < 0.10, G, K)
  
  f[mk] <- f[mk] * exp(rnorm(sum(mk),
                             2, 0.3))
  
  f <- sweep(f, 2, 
             colSums(f), "/")
  
  e <- matrix(0, G, K)
  de <- matrix(runif(G * K) < frac_de, G, K)
  e[de] <- sample(c(-1, 1),
                  sum(de), TRUE) * runif(sum(de), 0.7, 1.6)
  
  e <- sapply(seq_len(K), # balance positive and negative effects
              function(k) {
                
                ek <- e[, k]
                nn <- which(ek != 0)
                
                if (length(nn) > 1 && (all(ek[nn] > 0) || all(ek[nn] < 0))) 
                  ek[nn[1]] <- -ek[nn[1]]
                
                pos <- ek > 0
                neg <- ek < 0
                
                h <- function(a) {
                  sum(f[pos, k] * (exp(a * ek[pos]) - 1)) + sum(f[neg, k] * (exp(ek[neg]) - 1))
                }
                if (any(pos) && any(neg) && h(20) > 0) 
                  ek[pos] <- uniroot(h, c(1e-6, 20))$root * ek[pos]
                
                ek 
              }
  )
  
  B <- array(0, c(2, G, K))
  B[1, , ] <- log(c0 * f)
  B[2, , ] <- e
  
  means <- list(c(.40, .30, .20, .10)[seq_len(K)], 
                c(.30, .30, .25, .15)[seq_len(K)])
  
  P <- vapply(seq_len(S), 
              function(j) { 
                m <- means[[grp[j]]]
                g <- rgamma(K, conc * m / sum(m))
                g / sum(g) 
              }, 
              numeric(K)
  )
  
  W <- array(0, c(G, K, 2))
  W[, , 1] <- c0 * f
  W[, , 2] <- c0 * f * exp(e)
  
  nj <- round(n_lib * exp(rnorm(S, 0, 0.2)))
  Y <- draw_dm(alpha_stratified(W, P, grp), nj)
  
  rownames(Y) <- paste0("gene", seq_len(G))
  colnames(Y) <- paste0("s", seq_len(S))
  
  f0 <- f * exp(rnorm(G * K, 0, init_noise))
  f0 <- sweep(f0, 2, colSums(f0), "/") * (median(nj) / 10)
  
  list(Y = Y,
       colData = colData, 
       X = X, 
       grp = grp, 
       B = B, 
       logH = log(P), 
       P = P, 
       W = W, 
       e = e,
       nonnull = e != 0, 
       nj = nj, 
       initGEP = log(f0)) # DMM() takes initGEP on the log scale (eta)
}


# ~ Dirichlet-multinomial via gamma-multinomial ~
# Generating bootstrap count data from a Dirichlet-multinomial distribution.
draw_dm <- function(alpha, n){
  vapply(seq_len(ncol(alpha)), 
         function(j) {
           g <- rgamma(nrow(alpha), 
                       shape = pmax(alpha[, j], 1e-10))
           
           as.vector(rmultinom(1, 
                               n[j], 
                               g / sum(g))) 
         },
         numeric(nrow(alpha)))
}

# Evaluation on identifiable quantities
log_omega <- function(W) { # G x K x M
  apply(W, 
        c(2, 3), 
        function(w) 
          log(w) - log(sum(w)))
}

mass_fraction <- function(W, P, grp) { 
  Q <- P * apply(W, 
                 3, 
                 colSums)[, grp]
  sweep(Q, 2, colSums(Q), "/") 
}


evaluate_fit <- function(model, truth) {
  di <- design_info(truth$X)
  st <- dmm_to_csz(model, di)
  
  qh <- mass_fraction(st$W, st$P, di$grp)
  qt <- mass_fraction(truth$W, truth$P, di$grp)
  
  lo <- log_omega(st$W)
  lt <- log_omega(truth$W)
  
  d <- lo[, , 2] - lo[, , 1]
  dt <- lt[, , 2] - lt[, , 1]
  nul <- !truth$nonnull
  
  rm <- function(a, b) 
    sqrt(mean((a - b)^2))
  
  md <- function(a, b) 
    median(abs(a - b))
  
  c(nll = nll_dmm(model, truth$Y),
    q_rmse = rm(qh, qt),
    q_mae = mean(abs(qh - qt)),
    q_pearson = cor(as.vector(qh), as.vector(qt)),
    q_spearman = cor(as.vector(qh), as.vector(qt), method = "spearman"),
    omega_rmse_log = rm(lo, lt), 
    omega_medae_log = md(lo, lt),
    delta_rmse_null = rm(d[nul], dt[nul]), 
    delta_medae_null = md(d[nul], dt[nul]),
    delta_rmse_nonnull = rm(d[!nul], dt[!nul]), 
    delta_medae_nonnull = md(d[!nul], dt[!nul]),
    delta_sign_acc = mean(sign(d[!nul]) == sign(dt[!nul])), 
    frac_collapsed = mean(lo < -15))
}

# Check all functions
fd_grad <- function(model, counts, v, i, h = 1e-4) { # central finite difference of the model loss
  w <- model$get_weights()
  w1 <- w
  w1[[v]][i] <- w[[v]][i] + h
  
  model$set_weights(w1)
  
  a <- nll_dmm(model, counts)
  w1[[v]][i] <- w[[v]][i] - h
  
  model$set_weights(w1)
  b <- nll_dmm(model, counts)
  model$set_weights(w)
  
  (a - b) / (2 * h)
}


# gradient extraction exactly as in OptDMM()
opt_style_grad <- function(model, counts, v) {
  with(tf$GradientTape() %as% tape, { 
    tape$watch(model$trainable_variables[[v]])
    loss_value <- model(tf$constant(counts, dtype = "float64")) 
  })
  
  unlist(lapply(tape$gradient(loss_value, model$trainable_variables[[v]]), 
                function(x) 
                  as.array(x)))
}


CONV <- list(tol = 1e-6, patience = 3, maxit = 500)

# Benchmark: same data, same start, same objective
run_replicate <- function(r, sc) {
  
  seed <- 100 + r
  
  sim <- simulate_dmm_design(G = sc$G, K = sc$K, S_per_group = sc$S_per_group, c0 = sc$c0, conc = sc$conc,
                             n_lib = sc$n_lib, frac_de = sc$frac_de, seed = seed)
  
  fresh <- function() { 
    set.seed(seed) # identical start
    DMM(sim$Y, sim$colData, sim$initGEP, ~ class) 
  }
  
  m_or <- fresh()
  m_or$set_weights(list(sim$B, sim$logH))
  
  ev <- evaluate_fit(m_or, sim)
  
  oracle <- data.frame(rep = r, 
                       method = "oracle_truth", 
                       t(ev), 
                       iters = NA, 
                       secs = NA, 
                       status = NA,
                       converged = NA, 
                       grad_norm_rel = final_grad_norm(m_or, sim$Y), 
                       stringsAsFactors = FALSE)
  
  arms <- list(
    lbfgs   = function() run_unchanged_OptDMM(sim, seed, maxit = 30, maxit_final = 500,
                                              convergence_threshold = 1, max_final_attempts = 5),
    
    csiszar = function() OptDMM_csiszar(fresh(), sim$Y, sim$X),
    hybrid  = function() OptDMM_hybrid(fresh(), sim$Y, sim$X))
  
  rows <- lapply(names(arms), 
                 function(a) {
                   res <- tryCatch(arms[[a]](), 
                                   error = function(e) { 
                                     message("  ", a, " failed: ", conditionMessage(e))
                                     NULL 
                                   }
                   )
                   
                   if (is.null(res)) 
                     return(data.frame(rep = r, method = a, t(setNames(rep(NA_real_, length(ev)), names(ev))), iters = NA,
                                       secs = NA, status = "error", converged = FALSE, grad_norm_rel = NA, stringsAsFactors = FALSE))
                   
                   data.frame(rep = r, method = a, t(evaluate_fit(res$model, sim)), iters = res$iters, secs = res$secs,
                              status = res$status, converged = isTRUE(res$converged), grad_norm_rel = res$grad_norm_rel, stringsAsFactors = FALSE)
                   
                 })
  do.call(rbind, c(list(oracle), rows))
}

summarise_benchmark <- function(res, stat = mean,
                                cols = c("nll", "q_rmse", "q_pearson", "omega_medae_log", "delta_medae_null", "delta_medae_nonnull",
                                         "delta_rmse_nonnull", "delta_sign_acc", "frac_collapsed", "iters", "secs", "grad_norm_rel")) {
  
  out <- aggregate(res[cols], 
                   by = list(method = res$method), 
                   FUN = function(x) 
                     stat(x, na.rm = TRUE))
  
  res$stalled <- res$status %in% "stalled"
  rates <- aggregate(cbind(conv_rate = converged, 
                           stalled_rate = stalled) ~ method, 
                     res, mean, na.action = na.pass)
  
  merge(out, rates, by = "method")
}

SCENARIO <- list(G = 100, K = 3, S_per_group = 12, c0 = 2e4, conc = 6, n_lib = 5e4, frac_de = 0.10)
N_REP <- 3

bench <- do.call(rbind, 
                 lapply(seq_len(N_REP), 
                        function(r) { 
                          cat("replicate", r, "\n")
                          run_replicate(r, SCENARIO) 
                        }
                 ))

options(width = 220)
print(summarise_benchmark(bench), digits = 4)
print(summarise_benchmark(bench, sd), digits = 3)
