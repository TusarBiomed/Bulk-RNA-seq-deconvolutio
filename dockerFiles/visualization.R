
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

load("benchFile.RData")

# Visualization of the optimization methods
mean_tab <- summarise_benchmark(bench)
sd_tab   <- summarise_benchmark(bench, sd)

# write.csv(mean_tab, "benchmark_mean.csv", row.names = FALSE)
# write.csv(sd_tab,   "benchmark_sd.csv",   row.names = FALSE)

n_rep  <- length(unique(bench$rep))
meth   <- setdiff(unique(bench$method), "oracle_truth")
pal    <- c(csiszar = "#1B9E77", hybrid = "#D95F02", lbfgs = "#5B5FC7")
labs   <- c(csiszar = "Csiszar", hybrid = "Hybrid", lbfgs = "L-BFGS")
colr   <- function(m) ifelse(m %in% names(pal), pal[m], "#555555")
lab    <- function(m) ifelse(m %in% names(labs), labs[m], m)
BG <- "#F4F5F7"; INK <- "#222222"; MUTE <- "#6B7280"


png_dev <- function(file, w, h) {
  
  png(file, width = w, height = h, 
      units = "in", 
      res = 300,
      
      type = if (capabilities("cairo")) "cairo" else "Xlib", 
      family = "sans")
}

ttl <- function(a, b) { 
  mtext(a, 3, line = 1.2, adj = 0, 
        font = 2, cex = 1.0, col = INK)
  
  mtext(b, 3, line = 0.2, 
        adj = 0, cex = 0.72, col = MUTE) 
}


backdrop <- function(vertical_grid = NULL, horizontal_grid = NULL) {
  u <- par("usr") 
  rect(u[1], u[3], u[2], u[4], col = BG, border = NA)
  
  if (!is.null(vertical_grid))   abline(v = vertical_grid,   col = "white", lwd = 1.6)
  
  if (!is.null(horizontal_grid)) abline(h = horizontal_grid, col = "white", lwd = 1.6)
}

rep_vals <- function(col, m) {
  bench[[col]][bench$method == m]
}

# Figure 1: accuracy and cost (replicates, mean and SD) 
panel <- function(col, title, better, fmt = "%.2f", ylim = NULL, hline = NULL) {
  m <- mean_tab[match(meth, mean_tab$method), col]
  s <- sd_tab[match(meth, sd_tab$method), col]
  
  rv <- lapply(meth, 
               function(k) rep_vals(col, k)
  )
  
  if (is.null(ylim)) ylim <- c(0, 
                               max(c(m + s, unlist(rv)),
                                   na.rm = TRUE) * 1.2)
  
  k <- length(meth)
  x <- seq_len(k)
  
  plot(NA, xlim = c(0.5, k + 0.5), 
       ylim = ylim, 
       xaxt = "n", xlab = "", ylab = "", 
       bty = "n", las = 1)
  
  backdrop(horizontal_grid = pretty(ylim))
  
  if (!is.null(hline)) abline(h = hline, lty = 2, col = MUTE)
  
  for (i in x) { 
    set.seed(i)
    points(i + runif(length(rv[[i]]), -0.22, 0.22), 
           rv[[i]], pch = 16, cex = 0.9, col = adjustcolor(colr(meth[i]), 0.35)) 
  }
  
  segments(x, m - s, x, m + s, lwd = 2.2, col = colr(meth))
  
  segments(x - .07, m - s, x + .07, m - s, lwd = 2.2, col = colr(meth))
  segments(x - .07, m + s, x + .07, m + s, lwd = 2.2, col = colr(meth))
  
  points(x, m, pch = 21, bg = colr(meth), col = "white", cex = 2.3, lwd = 1.5)
  text(x + 0.3, m, sprintf(fmt, m), cex = 0.8, adj = 0, col = INK)
  
  axis(1, at = x, labels = lab(meth), tick = FALSE, cex.axis = 0.95)
  ttl(title, better)
}

png_dev("fig_optimizer_accuracy.png", 8.2, 5.2)

par(mfrow = c(2, 3), mar = c(2.6, 3.4, 3.2, 1.2), mgp = c(2.2, 0.6, 0), tcl = -0.25)

panel("q_rmse",             "(a) Mass-fraction RMSE",       "lower is better", "%.3f")
panel("q_pearson",          "(b) Mass-fraction correlation", "higher is better", "%.3f", c(0, 1.12), 1)
panel("omega_medae_log",    "(c) Profile error",            "median |log-omega error|; lower is better", "%.2f")
panel("delta_rmse_nonnull", "(d) RMSE of \u0394 (non-null)",  "lower is better", "%.2f")
panel("delta_sign_acc",     "(e) Sign accuracy (non-null)", "higher is better", "%.3f", c(0, 1.12), 1)
panel("secs",               "(f) Run time (s)",             "lower is better", "%.1f")
dev.off()

# Figure 2: objective, stationarity, stopping
k <- length(meth)
ypos <- rev(seq_len(k)) # first method on top
orc <- bench[bench$method == "oracle_truth", ]

gap <- lapply(meth, function(m) { # paired by replicate
  d <- bench[bench$method == m, ] 
  d$nll - orc$nll[match(d$rep, orc$rep)] 
}
)   

hdots <- function(vals, xlim, xlab, log = FALSE, ref = NULL, ref_lab = NULL) {
  plot(NA, xlim = xlim, ylim = c(0.4, k + 1.0), yaxt = "n", 
       xaxt = "n", xlab = "", 
       ylab = "", bty = "n", log = if (log) "x" else "")
  
  backdrop(vertical_grid = if (log) 10^(seq(-12, 2)) else pretty(xlim), horizontal_grid = ypos)
  
  if (!is.null(ref)) { 
    abline(v = ref, lty = 2, lwd = 1.6, col = INK)
    text(ref, k + 0.88, ref_lab, cex = 0.75, col = INK, font = 3, adj = c(0.5, 0.5), xpd = NA) 
  }
  
  for (i in seq_len(k)) {
    set.seed(i)
    v <- vals[[i]]
    y <- ypos[i] + runif(length(v), -0.14, 0.14)
    
    points(v, y, pch = 16, cex = 1.15, 
           col = adjustcolor(colr(meth[i]), 0.45))
    
    mu <- if (log) exp(mean(log(v[v > 0]))) else mean(v)
    
    points(mu, ypos[i], pch = 23, 
           bg = colr(meth[i]), 
           col = "white", 
           cex = 2.1, 
           lwd = 1.4)
  }
  
  axis(2, at = ypos, labels = lab(meth), 
       las = 1, tick = FALSE, font = 2, 
       col.axis = INK)
  
  axis(1, tick = FALSE, 
       col.axis = MUTE, 
       cex.axis = 0.85, line = -0.4)
  
  mtext(xlab, 1, line = 1.9, cex = 0.8, col = MUTE)
}

png_dev("fig_optimizer_objective.png", 11, 3.9)
par(mfrow = c(1, 3), mar = c(3.6, 5.6, 3.6, 1.4), mgp = c(2.4, 0.6, 0), tcl = -0.25, oma = c(0, 0, 0, 0.5))

## (a) paired objective gap to the truth
gv <- unlist(gap)
lo <- min(gv, 0) * 1.12; hi <- max(0, max(gv)) * 1.12 + abs(lo) * 0.10

hdots(gap, c(lo, hi), 
      expression(f(hat(Theta)) - f(Theta[true])), 
      ref = 0, ref_lab = "truth")

text(lo + (0 - lo) * 0.03, 0.5, "below the truth: the fit absorbs noise", cex = 0.72, adj = c(0, 0), col = MUTE, font = 3)
ttl("(a) Objective relative to the truth", sprintf("paired by replicate; dots = %d replicates, diamond = mean", n_rep))

# (b) final gradient norm
gn <- lapply(meth, function(m) {
  rep_vals("grad_norm_rel", m)
})

gn <- lapply(gn, function(v) v[is.finite(v) & v > 0])
og <- median(bench$grad_norm_rel[bench$method == "oracle_truth"], na.rm = TRUE)
allg <- c(unlist(gn), og)

hdots(gn, range(allg) * c(0.6, 1.8), "relative gradient norm (log scale)", log = TRUE,
      ref = if (is.finite(og)) og else NULL, ref_lab = "truth")
ttl("(b) Stationarity at termination", "lower = closer to a stationary point")

# (c) stopping status
cat_of <- function(d) {
  ifelse(d$converged %in% TRUE, 
         "converged", 
         ifelse(d$status %in% "stalled", "stalled",
                ifelse(d$status %in% "error", 
                       "failed", "not converged")))} 

cats <- c("converged", "stalled", "not converged", "failed")

cc <- c(converged = "#3B7EA1", stalled = "#E3A72F", `not converged` = "#B4BAC6", failed = "#C0392B")

tabs <- t(sapply(meth, 
                 function(m) {
                   table(factor(cat_of(bench[bench$method == m, ]), 
                                cats))
                 }
))

plot(NA, xlim = c(0, 1), ylim = c(0.4, k + 1.0), yaxt = "n", 
     xaxt = "n", 
     xlab = "", ylab = "", 
     bty = "n")

backdrop(horizontal_grid = ypos)

for (i in seq_len(k)) {
  x0 <- 0
  n <- sum(tabs[i, ])
  for (cn in cats) if (tabs[i, cn] > 0) {
    w <- tabs[i, cn] / n
    
    rect(x0, ypos[i] - 0.28, x0 + w, ypos[i] + 0.28, col = cc[cn], border = "white", lwd = 2)
    
    text(x0 + w / 2, ypos[i], sprintf("%d/%d", tabs[i, cn], n), 
         cex = 0.8, col = ifelse(cn == "not converged", INK, "white"), font = 2)
    
    x0 <- x0 + w
  }
  
  text(1.02, ypos[i], sprintf("%.1f it", mean_tab$iters[mean_tab$method == meth[i]]), 
       adj = 0, cex = 0.78, col = MUTE, xpd = NA)
}

axis(2, at = ypos, labels = lab(meth), las = 1, tick = FALSE, font = 2, col.axis = INK)

used <- cats[colSums(tabs) > 0]

legend("top", inset = c(0, 0.015), legend = used, fill = cc[used], border = NA, bty = "n",
       horiz = TRUE, cex = 0.8, x.intersp = 0.5, text.col = INK)

ttl("(c) Stopping status", "share of replicates; right: mean iterations")
dev.off()
