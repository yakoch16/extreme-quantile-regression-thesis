# Fit one extreme-quantile method in R and write test-set predictions.
#
# Called from Python (src/evt_thesis/r_bridge.py), one call per fit:
#  Rscript r/fit_methods.R <method> <train.csv> <test.csv> <out.csv> <tau0> <taus> [<params.json>] [<valid.csv>]
#
#   train.csv : columns y, x1, ..., xp  (optional: u = threshold Q_x(tau0) at each row)
#   test.csv  : columns x1, ..., xp     (optional: u, required if train.csv has u)
#   valid.csv : optional separate validation data, columns as train.csv. Used for
#               tuning by eqrn (also early stopping), gbex and erf (decision
#               21.11.2026; default tune mode "valid"; {"tune": "cv"} gives the
#               authors' K-fold CV instead); without it, gbex/erf use K-fold CV and
#               eqrn splits off a random 20 % of the training data. evgam ignores it.
#   taus      : comma-separated quantile levels, e.g. "0.99,0.999"
#   out.csv   : one column per tau (q_0.99, ...), plus timing in seconds
#
# Methods: erf, gbex, evgam, eqrn, threshold.
#   threshold: only the shared intermediate quantile u(x) = Q_x(tau0) (grf
#   quantile forest, see intermediate_qf). Writes u at the test points as the
#   single q_ column of out.csv, the out-of-bag u at the training points to
#   u_train.csv and, with valid.csv, u at the validation points to u_valid.csv
#   (both next to out.csv). Called by estimate_threshold() in r_bridge.py.
# Hyperparameters default to the recommendations of the original authors;
# params.json can override them (e.g. {"cv": false, "B": 200, "depth": [2, 2]}).
#
# All four methods use the column u as the threshold if it is supplied;
# otherwise each estimates its own threshold. u is used as an extra covariate
# by gbex, eqrn and erf (only with {"q_feature": true}) and by evgam (only
# with {"u_term": "log_linear"} or {"u_term": "smooth"}).
#
# out.csv may contain extra columns info_* (e.g. B and depths chosen by CV).
#
# Candidate logging for the tuning-regret study (decision 24.11.2026), only with
# {"candidates": true} and only for gbex, erf (tune mode "valid") and eqrn (grid):
# every hyperparameter candidate's GPD parameters at the test points are written
# next to out.csv; out.csv itself does not change. No extra random numbers are
# drawn (predictions do not use R's RNG), so all fits are the same as without it.
#   cand_meta.csv : one row per candidate, columns
#                   cand_id (0..K-1), hyperparameters (gbex: B, depth_sigma, depth_xi;
#                   erf: kappa, lambda; eqrn: net, l2, lr), chosen (exactly one 1),
#                   is_default, ok (1 if all test parameters finite), valid_score
#                   (the method's own selection criterion, the value it compared:
#                   gbex mean validation deviance from dev_per_step, Inf if not
#                   finite; erf summed evaluate_deviance, 10^6 outside the support;
#                   eqrn last validation loss, NaN for a failed fit; NA for the
#                   refit after a tuning fallback), [valid_score_big] (same
#                   criterion on the big validation set)
#   cand_par.bin  : float64 little-endian, no header, K * n_test * 2 numbers,
#                   row-major array of shape (K, n_test, 2):
#                   cand 0: sigma_1, xi_1, sigma_2, xi_2, ..., sigma_n, xi_n; cand 1: ...
#                   (classical GPD parametrisation above the threshold u at the test
#                   points; numpy: np.fromfile(f, "<f8").reshape(K, n_test, 2))
# {"bigvalid": "<path>"}: optional big validation set (columns as valid.csv,
# column u required); gives valid_score_big per candidate, never used for selection.
# Test switches (r/tests/test_candidates.R): {"candidates_check": true} compares
# every gbex candidate with predict(fit, Blim = B) and every erf candidate with an
# unchunked prediction (error if not identical); {"cand_chunk": m} sets the erf
# chunk size (default 1000 rows).

suppressPackageStartupMessages({
  library(grf)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop("Usage: fit_methods.R method train test out tau0 taus [params.json]")
method <- args[1]
train  <- read.csv(args[2])
test   <- read.csv(args[3])
out    <- args[4]
tau0   <- as.numeric(args[5])
taus   <- as.numeric(strsplit(args[6], ",")[[1]])
params <- if (length(args) >= 7 && nchar(args[7]) > 0) fromJSON(args[7]) else list()
valid  <- if (length(args) >= 8 && nchar(args[8]) > 0) read.csv(args[8]) else NULL
seed   <- if (!is.null(params$seed)) params$seed else 1
# L'Ecuyer RNG: parallel workers (mclapply) get reproducible random number streams.
RNGkind("L'Ecuyer-CMRG")
set.seed(seed)

X  <- as.matrix(train[, setdiff(names(train), c("y", "u")), drop = FALSE])
y  <- train$y
Xt <- as.matrix(test[, colnames(X), drop = FALSE])
Xv <- if (!is.null(valid)) as.matrix(valid[, colnames(X), drop = FALSE]) else NULL
p_or <- function(name, default) if (!is.null(params[[name]])) params[[name]] else default
# Candidate logging and big validation set (decision 24.11.2026; see header).
cand_on <- isTRUE(p_or("candidates", FALSE))
bigv <- if (!is.null(params$bigvalid)) read.csv(params$bigvalid) else NULL
if (!is.null(bigv) && !cand_on) stop("bigvalid needs candidates = true")
if (!is.null(bigv) && !all(c("y", "u") %in% names(bigv))) stop("bigvalid.csv needs columns y and u")
Xb <- if (!is.null(bigv)) as.matrix(bigv[, colnames(X), drop = FALSE]) else NULL

# GPD extrapolation from the tau0-quantile u to the tau-quantile.
gpd_q <- function(u, sigma, xi, tau0, tau) {
  r <- (1 - tau0) / (1 - tau)
  ifelse(abs(xi) < 1e-8, u + sigma * log(r), u + sigma / xi * (r^xi - 1))
}

# Step 1 shared by gbex, erf and eqrn if no column u is supplied:
# generalized quantile forest at level tau0.
# Training thresholds are out-of-bag predictions (no point sees its own tree).
# Splitting quantile tau0, grf defaults otherwise; chosen over Meinshausen's QRF
# and over grf's default splitting quantiles in sandbox/threshold_qrf_vs_grf
# (20.11.2026). {"threads": 1} when replications run in parallel.
intermediate_qf <- function() {
  qf <- quantile_forest(X, y, quantiles = tau0, seed = seed,
                        num.threads = p_or("threads", NULL))
  th <- p_or("threads", NULL)
  list(train = as.numeric(predict(qf, quantiles = tau0, num.threads = th)$predictions),
       test  = as.numeric(predict(qf, Xt, quantiles = tau0, num.threads = th)$predictions),
       valid = if (!is.null(Xv)) as.numeric(predict(qf, Xv, quantiles = tau0, num.threads = th)$predictions))
}

# ---------------------------------------------------------------------------
# Cross-validation for gbex (Velthoen et al., 2023, Section 3.1, eq. (14)).
# For every depth pair in depth_grid and every fold, one model with B_max trees
# is fitted on the other folds; dev_per_step() then gives the mean deviance of
# the held-out exceedances after b = 0, 1, ..., B_max trees, so all values of B
# are evaluated with a single fit. The deviances are averaged over the folds
# and repetitions, and (depth, B) is the joint minimiser.
# A held-out exceedance outside the support of the fitted GPD has infinite
# deviance. Written by hand because CV_gbex_par() in the GitHub version of the
# package does not run (it loops over the folds instead of the jobs).
# Returns list(B, depth, dev), or NULL if no deviance is finite.
# Depth pairs (D_sigma, D_xi). The three pairs with D_sigma = 3 were added on 02.12.2026
# (the authors' grid goes up to depth 3); they come LAST, so the first five pairs are
# fitted in the same order as before.
DEPTH_GRID <- list(c(1, 0), c(1, 1), c(2, 0), c(2, 1), c(2, 2), c(3, 0), c(3, 1), c(3, 2))
# Largest number of trees B (default of {"B_max": ...}). History: 500 -> 1000 (23.11.2026:
# B = 499 was chosen in a test run), 1000 -> 3000 (01.12.2026: base_n5000 timing test chose
# B = 1000 and the test error at 0.9999 still fell from 0.46 at B = 500 to 0.32 at B = 1000),
# 3000 -> 2000 (03.12.2026: in 54 fits with the cap 3000, run of 01.12. and timing test on
# ada, the largest chosen B was 1365; 2000 saves about a third of the gbex time and memory).
# All depth pairs share one random-number stream, so with another B_max the pairs after
# the first draw other subsamples: results differ by the random draw, not systematically.
GBEX_B_MAX <- 2000

# params.json gives the grid as [[1,0],[1,1],...]; jsonlite turns it into a matrix.
as_depth_list <- function(g) {
  if (is.matrix(g)) lapply(seq_len(nrow(g)), function(i) g[i, ]) else g
}

gbex_cv <- function(z, Xz, depth_grid, B_max, n_folds, n_reps, args, cores = 1) {
  n <- length(z)
  folds <- unlist(lapply(seq_len(n_reps), function(r)
    split(sample(n), rep_len(seq_len(n_folds), n))), recursive = FALSE)
  jobs <- expand.grid(d = seq_along(depth_grid), f = seq_along(folds))
  run_job <- function(k) {
    test <- folds[[jobs$f[k]]]
    fit <- do.call(gbex, c(list(y = z[-test], X = Xz[-test, , drop = FALSE],
                                B = B_max, depth = depth_grid[[jobs$d[k]]]), args))
    d <- suppressWarnings(dev_per_step(fit, y = z[test], X = Xz[test, , drop = FALSE]))
    ifelse(is.finite(d), d, Inf)
  }
  res <- if (cores > 1) {
    parallel::mclapply(seq_len(nrow(jobs)), run_job, mc.cores = cores, mc.set.seed = TRUE)
  } else {
    lapply(seq_len(nrow(jobs)), run_job)
  }
  # dev[b + 1, d] = mean held-out deviance with b trees and depth pair d
  dev <- sapply(seq_along(depth_grid), function(d)
    rowMeans(do.call(cbind, res[jobs$d == d])))
  if (!is.finite(min(dev))) return(NULL)
  best <- which(dev == min(dev), arr.ind = TRUE)[1, ]
  list(B = unname(best[1]) - 1, depth = depth_grid[[best[2]]], dev = dev)
}

# Tuning on the separate validation set (decision 21.11.2026, as for EQRN):
# {"tune": "valid"} (default when valid.csv is given), "cv" (K-fold CV on the
# training data, as the authors recommend; default without valid.csv) or "none"
# (fixed hyperparameters). The old switch {"cv": false} still means "none".
tune_mode <- function() {
  if (isFALSE(params$cv)) return("none")
  m <- p_or("tune", if (!is.null(valid)) "valid" else "cv")
  if (!(m %in% c("valid", "cv", "none"))) stop("tune must be valid, cv or none")
  if (m == "valid" && is.null(valid)) stop("tune = valid needs valid.csv")
  m
}
# Threshold at the validation points: column u of valid.csv if the threshold is
# given from outside, otherwise the method's own threshold estimate (u$valid).
valid_threshold <- function(u) {
  if ("u" %in% names(train)) {
    if (!("u" %in% names(valid))) stop("train.csv has column u but valid.csv does not")
    valid$u
  } else u$valid
}

# Memory (03.12.2026): every tree of a gbex fit is an rpart object whose terms keep the
# environment of gbex:::gradient_tree, i.e. two copies of the subsample it was grown on
# (X and data) plus a second copy of the tree; with p = 100 that is about 90 % of a fit
# (a gbex tuning on ada grew to 55 GB). gbex_strip() points that environment to
# globalenv() and drops tree$y. Checked in the package source (gbex 0.0.1.0, rpart,
# treeClust): predict.gbex and dev_per_step call predict.gradient_tree ->
# treeClust::rpart.predict.leaves(tree, newdata) -> predict.rpart, which uses terms only
# for model.frame() on newdata (all variables are columns of newdata), then frame, splits,
# csplit, control; our gbex_path uses frame, splits, csplit, control and update_table.
# Nothing reads tree$y. tree$where IS read by rpart.predict.leaves in one branch (a
# prediction that ends in an inner node, possible only with missing covariate values),
# so it is kept. The numbers of every prediction are unchanged (bit-identical).
gbex_strip <- function(fit) {
  strip <- function(gt) {
    attr(gt$tree$terms, ".Environment") <- globalenv()
    gt$tree$y <- NULL
    gt
  }
  fit$trees_sigma <- lapply(fit$trees_sigma, strip)
  fit$trees_gamma <- lapply(fit$trees_gamma, strip)
  fit
}

# gbex on the validation set: for every depth pair, ONE fit with B_max trees on
# the training exceedances; dev_per_step() gives the deviance of the validation
# exceedances after b = 0, ..., B_max trees, so all B are scored at once.
# Only ONE fit is kept (03.12.2026, memory): each pair's deviance path, and whatever
# per_pair(d, fit, dev_d, B_cap_d) returns (the candidates, see the gbex branch), are
# computed right after its fit; the fit itself is kept only if it is the best so far.
# Selection as before: the first minimum of the deviance over the pairs in grid order
# and, within the pair, over B (a later pair replaces the kept one only if it is
# strictly better).
# Returns list(B, depth, dev (matrix [b + 1, d]), fit, d = index of the chosen depth
# pair, found = TRUE, extra = list of the per_pair results, B_cap), or
# list(found = FALSE, dev, extra, B_cap) if no deviance is finite.
gbex_valid <- function(z, Xz, zv, Xzv, depth_grid, B_max, args, cores = 1, per_pair = NULL) {
  # With few exceedances the boosting can diverge long before B_max trees (the
  # parameters become NaN and gbex stops with an error; main run 01.12.2026: nearly
  # all fits at n = 1000 with the B_max = 3000 of then). Then the same fit is repeated
  # with fewer trees (GBEX_B_FALLBACK), from the same random-number state, so that it
  # draws the same subsamples; B above the reduced cap gets deviance Inf and cannot be
  # chosen. A fit that works with B_max trees is not touched (fix 02.12.2026).
  run_one <- function(d) {
    rng0 <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
    fit <- NULL
    for (Bm in unique(c(B_max, GBEX_B_FALLBACK[GBEX_B_FALLBACK < B_max]))) {
      if (Bm < B_max && !is.null(rng0)) assign(".Random.seed", rng0, envir = globalenv())
      fit <- tryCatch(do.call(gbex, c(list(y = z, X = Xz, B = Bm, depth = depth_grid[[d]]), args)),
                      error = function(e) NULL)
      if (!is.null(fit)) break
    }
    if (is.null(fit)) stop("gbex failed for depth (", paste(depth_grid[[d]], collapse = ", "),
                           ") even with B = ", Bm, " trees")
    fit <- gbex_strip(fit)
    dv <- suppressWarnings(dev_per_step(fit, y = zv, X = Xzv))
    dv <- c(ifelse(is.finite(dv), dv, Inf), rep(Inf, B_max + 1 - length(dv)))
    list(fit = fit, dev = dv, B_cap = Bm,
         extra = if (!is.null(per_pair)) per_pair(d, fit, dv, Bm))
  }
  n_d <- length(depth_grid)
  dev <- matrix(Inf, B_max + 1, n_d)                  # dev[b + 1, d]
  B_cap <- numeric(n_d)                               # trees actually fitted per depth pair
  extra <- vector("list", n_d)
  best_fit <- NULL; best_d <- NA; best_min <- Inf
  take <- function(d, r) {
    dev[, d] <<- r$dev; B_cap[d] <<- r$B_cap
    if (!is.null(r$extra)) extra[[d]] <<- r$extra
    if (min(r$dev) < best_min) { best_min <<- min(r$dev); best_fit <<- r$fit; best_d <<- d }
  }
  if (cores > 1) {
    # parallel: the workers return their fits, so all of them are in memory for a moment
    # (the runner uses cores = 1)
    res <- parallel::mclapply(seq_len(n_d), run_one, mc.cores = cores, mc.set.seed = TRUE)
    for (d in seq_len(n_d)) { take(d, res[[d]]); res[d] <- list(NULL) }
  } else {
    for (d in seq_len(n_d)) take(d, run_one(d))
  }
  if (is.null(best_fit)) return(list(found = FALSE, dev = dev, extra = extra, B_cap = B_cap))
  # The validated model itself is kept (its first B trees), not refitted: with
  # subsampling (sf < 1) a refit would be a different model (review 23.11.2026).
  list(B = which(dev[, best_d] == best_min)[1] - 1, depth = depth_grid[[best_d]], dev = dev,
       fit = best_fit, d = best_d, found = TRUE, extra = extra, B_cap = B_cap)
}

# ---------------------------------------------------------------------------
# Candidate logging (decision 24.11.2026), see the header for the file formats.
# A candidate is list(hp = named list of hyperparameters, chosen, is_default,
# valid_score, valid_score_big (only with bigvalid), sigma, xi (at the test points)).
write_candidates <- function(cands) {
  # test switch: provoke an error, to check that the fit survives it
  if (isTRUE(p_or("candidates_fail", FALSE))) stop("candidates_fail (test switch)")
  n <- nrow(Xt)
  meta <- do.call(rbind, lapply(seq_along(cands), function(k) {
    ck <- cands[[k]]
    r <- data.frame(cand_id = k - 1, ck$hp, chosen = as.integer(ck$chosen),
                    is_default = as.integer(ck$is_default),
                    ok = as.integer(all(is.finite(ck$sigma)) && all(is.finite(ck$xi))),
                    valid_score = ck$valid_score, stringsAsFactors = FALSE)
    if (!is.null(bigv)) r$valid_score_big <- ck$valid_score_big
    r
  }))
  if (sum(meta$chosen) != 1) stop("candidates: not exactly one chosen candidate")
  # R arrays are column-major, so the row-major (K, n_test, 2) layout is built
  # explicitly: rbind(sigma, xi) is 2 x n, as.vector reads it column by column,
  # i.e. sigma_1, xi_1, sigma_2, xi_2, ...; candidates follow each other.
  v <- unlist(lapply(cands, function(ck) {
    if (length(ck$sigma) != n || length(ck$xi) != n) stop("candidates: wrong parameter length")
    as.vector(rbind(as.double(ck$sigma), as.double(ck$xi)))
  }), use.names = FALSE)
  # scores with 17 significant digits (write.csv keeps 15): exactly the compared
  # values. Still, the analysis must use the column chosen, not its own argmin
  # (the tie rules differ between the methods).
  for (cl in intersect(c("valid_score", "valid_score_big"), names(meta)))
    meta[[cl]] <- sprintf("%.17g", meta[[cl]])
  write.csv(meta, file.path(dirname(out), "cand_meta.csv"), row.names = FALSE, quote = FALSE)
  con <- file(file.path(dirname(out), "cand_par.bin"), "wb")
  writeBin(as.double(v), con, size = 8, endian = "little")
  close(con)
}

# gbex parameters after b trees, for every b in Bs, from ONE cumulative pass over
# the trees: the same additions in the same order as predict.gbex(Blim = b)
# (Reduce("+") over the tree updates, then the inverse transform; b = 0 gives
# theta_init as predict.gbex does). Tree updates as gbex:::predict.gradient_tree
# (leaf of each row, looked up in the update table), but on one precomputed rpart
# matrix per data set (fast; checked in r/tests/test_candidates.R and
# agents/rregret). Xd: data.frame of covariates. If zd is given (excesses at the
# rows of Xd), it returns instead the mean GPD deviance at each b, as
# dev_per_step() (non-finite -> Inf). No random numbers are used.
gbex_path <- function(fit, Xd, Bs, zd = NULL) {
  M  <- rpart:::rpart.matrix(Xd)
  upd <- function(gt) {
    tr <- gt$tree; tr$frame$yval <- seq_len(nrow(tr$frame))
    gt$update_table$update[match(rpart:::pred.rpart(tr, M), gt$update_table$leaf)]
  }
  ti <- gbex:::transform_parameters(fit$theta_init, fit$gamma_positive, inverse_transform = TRUE)
  res <- setNames(vector("list", length(Bs)), Bs)
  acc_s <- acc_g <- NULL
  for (b in 0:max(Bs)) {
    if (b > 0) {
      us <- upd(fit$trees_sigma[[b]]); ug <- upd(fit$trees_gamma[[b]])
      acc_s <- if (b == 1) us else acc_s + us
      acc_g <- if (b == 1) ug else acc_g + ug
    }
    if (!(b %in% Bs)) next
    th <- if (b == 0) {
      data.frame(s = rep(fit$theta_init$s, nrow(Xd)), g = rep(fit$theta_init$g, nrow(Xd)))
    } else {
      gbex:::transform_parameters(data.frame(st = ti$st - fit$lambda[1] * acc_s,
                                             gt = ti$gt - fit$lambda[2] * acc_g),
                                  fit$gamma_positive, inverse_transform = FALSE)
    }
    res[[as.character(b)]] <- if (is.null(zd)) list(sigma = th$s, xi = th$g) else {
      d <- mean(suppressWarnings((1 + 1 / th$g) * log(1 + th$g * zd / th$s) + log(th$s)))
      if (is.finite(d)) d else Inf
    }
  }
  res
}
# Checkpoints B of the gbex candidates (decision 24.11.2026), intersected with [0, B_max].
# 1500-3000 added with B_max = 3000 (01.12.2026); with the default B_max = 2000 since
# 03.12.2026 the checkpoints end at 2000 (2500 and 3000 only with an explicit larger B_max).
GBEX_CHECKPOINTS <- c(0, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000,
                      1500, 2000, 2500, 3000)
# Reduced numbers of trees tried, in this order, when a fit with B_max trees diverges
# (only those below B_max: with the default 2000 the first retry has 1500 trees).
GBEX_B_FALLBACK <- c(2000, 1500, 1000, 700, 500, 300, 200, 100)

info <- list()   # filled by methods that report extra information
cands <- NULL    # candidates (decision 24.11.2026), written if not NULL
# Candidate logging must never make a fit fail (review 24.11.2026): an error in the
# candidate code is caught, no candidate files are written and out.csv gets the
# extra column info_cand_error; the fit itself is returned as without candidates.
# Only the test switch {"candidates_check": true} lets such errors stop the script.
cand_err <- NULL
cand_error <- function(e) {
  if (isTRUE(p_or("candidates_check", FALSE))) stop(e)
  cand_err <<- conditionMessage(e)
  message("candidates failed: ", cand_err)
  NULL
}
t_start <- Sys.time()

if (method == "threshold") {
  # Shared threshold, estimated once per replication and then given to all methods.
  u <- intermediate_qf()
  write.csv(data.frame(u = u$train), file.path(dirname(out), "u_train.csv"), row.names = FALSE)
  if (!is.null(Xv))
    write.csv(data.frame(u = u$valid), file.path(dirname(out), "u_valid.csv"), row.names = FALSE)
  pred <- matrix(u$test)

} else if (method == "erf") {
  # Extremal random forests (Gnecco, Terefe & Engelke, 2024), R package erf
  # (GitHub version). Thesis: Section "Extremal random forests (ERF)" and
  # Appendix "Hyperparameters and implementation details".
  #   1. Threshold: column u if supplied (common threshold for all methods),
  #      otherwise out-of-bag predictions of a quantile forest as for gbex.
  #   2. Weights: generalised random forest grown on all (X, y) with the grf
  #      defaults (splits on the quantiles 0.1, 0.5, 0.9, honest trees,
  #      subsamples of half the data, 2000 trees); only the minimum node size
  #      kappa is set, exactly as in erf::erf().
  #   3. GPD parameters: for each test point, minimise the weighted GPD
  #      deviance of the exceedances plus lambda * (xi - xi_hat)^2, where xi_hat
  #      is the unconditional fit. This is the package's own code
  #      (erf:::predict_gpd_params, Nelder-Mead via optim).
  # erf() and erf_cv() estimate the threshold themselves and cannot take a
  # given one, so the three steps are called one by one with the package's
  # internal functions. With u = the package's own threshold, the result is
  # the same as predict(erf(...)).
  # Tuning of kappa and lambda (lambda tuned since 02.12.2026, as the authors do):
  #   "valid" (default with valid.csv, decision 21.11.2026): one full forest per
  #           kappa of the grid on the training data; for every lambda of
  #           lambda_grid (default 0, 0.001, 0.01) the GPD parameters at the
  #           validation exceedances are fitted from the SAME forest weights (the
  #           forest does not depend on lambda) and scored by the summed GPD
  #           deviance. The pair (kappa, lambda) with the smallest deviance wins
  #           and its forest is kept. Ties: within one kappa the first lambda in
  #           the order 0.001, then the rest of the grid; between kappas the later
  #           one (as before 02.12.), so that with every deviance at the 10^6
  #           penalty the old default (kappa = 5, lambda = 0.001) is chosen.
  #           The runner appends kappa = 5 (package default) LAST to the grid
  #           (decision 24.11.2026), so that the first forests keep their random
  #           number stream. With {"lambda_grid": [0.001]} the results are those
  #           of the code before 02.12.
  #   "cv"    the authors' repeated K-fold CV with small forests of 50 trees
  #           (Gnecco et al., App. C; erf:::fit_and_score_erf_lw); kappa only,
  #           lambda fixed.
  #   "none"  ({"cv": false}) fixed kappa and lambda ({"min.node.size", "lambda"};
  #           package defaults 5 and 0.001). Used for the refit.
  # grf uses all cores by default; if replications run in parallel from Python,
  # pass {"threads": 1}.
  suppressPackageStartupMessages(library(erf))
  if ("u" %in% names(train)) {
    if (!("u" %in% names(test))) stop("train.csv has column u but test.csv does not")
    u <- list(train = train$u, test = test$u)
  } else {
    u <- intermediate_qf()
  }
  lambda  <- p_or("lambda", 0.001)
  threads <- p_or("threads", NULL)
  # {"q_feature": true}: the threshold u is an extra covariate of the similarity
  # forest (as for gbex and EQRN; decision 21.11.2026, not in the ERF paper).
  # Used everywhere the forest sees covariates: kappa CV, final forest, prediction.
  # In the CV, held-out points get their out-of-bag u$train, just as test points
  # get u$test, so no information leaks.
  q_feature <- isTRUE(p_or("q_feature", FALSE))
  Xe  <- if (q_feature) cbind(X,  u = u$train) else X
  Xte <- if (q_feature) cbind(Xt, u = u$test)  else Xt
  # The package functions erf:::predict_gpd_params and erf:::fit_and_score_erf_lw
  # call grf without num.threads, so grf uses ALL cores of the machine, which
  # oversubscribes a server when many replications run in parallel. The two
  # functions below are line-by-line copies of the package versions
  # (github.com/nicolagnecco/erf, R/predict_gpd_params.R, fit_and_score_erf_lw.R,
  # fit_mini_erf_lw.R) with only num.threads added; same results otherwise.
  erf_predict_params <- function(fit, newdata) {
    W <- as.matrix(grf::get_forest_weights(forest = fit$quantile_forest, newdata = newdata,
                                           num.threads = threads))
    erf:::predict_gpd_params_helper(W, fit$quantile_forest$Y.orig, fit$Q_X, fit$lambda)
  }
  # The same for several lambda at once: the weights are computed once.
  # Returns one result of predict_gpd_params_helper per lambda (columns sigma, xi).
  erf_params_lambdas <- function(forest, newdata, lambdas) {
    W <- as.matrix(grf::get_forest_weights(forest = forest, newdata = newdata,
                                           num.threads = threads))
    lapply(lambdas, function(l) erf:::predict_gpd_params_helper(W, forest$Y.orig, u$train, l))
  }
  erf_cv_score <- function(test_idx, min_node_size) {
    tr <- setdiff(seq_len(nrow(Xe)), test_idx)
    mini <- list(quantile_forest = grf::quantile_forest(X = Xe[tr, , drop = FALSE], Y = y[tr],
                                                        min.node.size = min_node_size,
                                                        num.trees = 50, num.threads = threads),
                 Q_X = u$train[tr], lambda = lambda)
    exc <- y[test_idx] > u$train[test_idx]
    if (!any(exc)) return(10^6)
    te <- test_idx[exc]
    gpd <- erf_predict_params(mini, Xe[te, , drop = FALSE])
    erf:::evaluate_deviance(gpd, y[te], u$train[te])
  }
  kappa   <- p_or("min.node.size", 5)
  mode    <- tune_mode()
  forest  <- NULL
  if (cand_on && mode != "valid") stop("erf: candidates need tune mode valid")
  # Parameters in chunks of ~1000 rows (decision 24.11.2026): the weight matrix
  # is n_new x n_train. Each row is fitted on its own (weights of that row,
  # deterministic Nelder-Mead from the same unconditional start), so the result
  # is the same as one call on all rows.
  # Returns one list(sigma, xi) per lambda in `lambdas`.
  erf_predict_chunked <- function(forest, newdata, lambdas, chunk = p_or("cand_chunk", 1000)) {
    parts <- lapply(split(seq_len(nrow(newdata)), ceiling(seq_len(nrow(newdata)) / chunk)),
                    function(ii) erf_params_lambdas(forest, newdata[ii, , drop = FALSE], lambdas))
    lapply(seq_along(lambdas), function(j)
      list(sigma = unlist(lapply(parts, function(pt) pt[[j]]$sigma), use.names = FALSE),
           xi    = unlist(lapply(parts, function(pt) pt[[j]]$xi), use.names = FALSE)))
  }

  if (mode == "valid") {
    # (kappa, lambda) by the GPD deviance of the validation exceedances; one full
    # forest per kappa on the training data, the best one is kept as the final forest.
    uv  <- valid_threshold(u)
    Xve <- if (q_feature) cbind(Xv, u = uv) else Xv
    ev  <- valid$y > uv
    if (!any(ev)) stop("ERF: no exceedances in the validation data")
    kappa_grid <- p_or("kappa_grid", c(10, 40, 100))
    # inner loop over lambda, the old fixed value 0.001 first (it wins ties within a kappa)
    lambda_grid <- p_or("lambda_grid", c(0, 0.001, 0.01))
    is_old <- abs(lambda_grid - 0.001) < 1e-12
    lambda_grid <- c(lambda_grid[is_old], lambda_grid[!is_old])
    n_l <- length(lambda_grid)
    val_dev <- matrix(Inf, length(kappa_grid), n_l)        # val_dev[kappa, lambda]
    best_i <- NULL                # index of the chosen candidate, (i - 1) * n_l + j
    cand_ok <- cand_on            # FALSE after an error in the candidate code
    if (cand_on) {
      cands <- list()
      if (!is.null(bigv)) {
        eb  <- bigv$y > bigv$u                                  # as for valid.csv
        Xbe <- (if (q_feature) cbind(Xb, u = bigv$u) else Xb)[eb, , drop = FALSE]
      }
    }
    for (i in seq_along(kappa_grid)) {
      f_i <- quantile_forest(Xe, y, min.node.size = kappa_grid[i], num.threads = threads)
      gpd <- erf_params_lambdas(f_i, Xve[ev, , drop = FALSE], lambda_grid)
      for (j in seq_len(n_l))
        val_dev[i, j] <- erf:::evaluate_deviance(gpd[[j]], valid$y[ev], uv[ev])
      # best lambda of this kappa (which.min: the first minimum), then against the
      # earlier kappas with <= (the later kappa wins a tie, as before 02.12.2026)
      j <- which.min(val_dev[i, ])
      if (length(j) == 1 && is.finite(val_dev[i, j]) &&
          val_dev[i, j] <= min(val_dev[seq_len(i), ], na.rm = TRUE)) {
        forest <- f_i; kappa <- kappa_grid[i]; lambda <- lambda_grid[j]
        best_i <- (i - 1) * n_l + j
      }
      if (cand_ok) {
        # this forest's parameters at the test points (and its big-validation
        # deviance) for every lambda, before the next forest is grown; no random
        # numbers used
        cand_i <- tryCatch({
          th_i <- erf_predict_chunked(f_i, Xte, lambda_grid)
          big_i <- if (!is.null(bigv)) erf_predict_chunked(f_i, Xbe, lambda_grid)
          lapply(seq_len(n_l), function(j) {
            if (isTRUE(p_or("candidates_check", FALSE))) {
              ref <- erf_predict_params(list(quantile_forest = f_i, Q_X = u$train,
                                             lambda = lambda_grid[j]), Xte)
              if (!identical(th_i[[j]], list(sigma = as.double(ref$sigma), xi = as.double(ref$xi))))
                stop(sprintf("erf candidates_check: kappa %g, lambda %g, chunked prediction differs",
                             kappa_grid[i], lambda_grid[j]))
            }
            list(hp = list(kappa = kappa_grid[i], lambda = lambda_grid[j]), chosen = FALSE,
                 is_default = kappa_grid[i] == 5 && abs(lambda_grid[j] - 0.001) < 1e-12,
                 valid_score = val_dev[i, j],
                 valid_score_big = if (!is.null(bigv))
                   erf:::evaluate_deviance(big_i[[j]], bigv$y[eb], bigv$u[eb]),
                 sigma = th_i[[j]]$sigma, xi = th_i[[j]]$xi)
          })
        }, error = cand_error)
        if (is.null(cand_i)) cand_ok <- FALSE else cands[(i - 1) * n_l + seq_len(n_l)] <- cand_i
      }
    }
    info <- c(info, setNames(as.list(as.vector(t(val_dev))),
                             paste0("valid_dev_kappa", rep(kappa_grid, each = n_l),
                                    "_lambda", rep(lambda_grid, length(kappa_grid)))))
  } else if (mode == "cv") {
    kappa_grid <- p_or("kappa_grid", c(10, 40, 100))
    n_folds <- p_or("n_folds", 5)
    n_reps  <- p_or("n_reps", 3)
    folds <- unlist(lapply(seq_len(n_reps), function(r)
      split(sample(nrow(X)), rep_len(seq_len(n_folds), nrow(X)))), recursive = FALSE)
    # cv_dev[k] = mean over all folds of the summed held-out deviance with kappa_grid[k]
    cv_dev <- sapply(kappa_grid, function(k) mean(sapply(folds, function(f)
      erf_cv_score(f, k))))
    kappa <- kappa_grid[which.min(cv_dev)]
    info <- c(info, setNames(as.list(cv_dev), paste0("cv_dev_kappa", kappa_grid)))
  }

  if (is.null(forest))
    forest <- quantile_forest(Xe, y, min.node.size = kappa, num.threads = threads)
  fit <- list(quantile_forest = forest, Q_X = u$train, lambda = lambda)
  if (cand_on && cand_ok && !is.null(best_i)) {
    # the chosen forest's test parameters were computed in the loop (same values)
    cands[[best_i]]$chosen <- TRUE
    th <- cands[[best_i]][c("sigma", "xi")]
  } else {
    th <- erf_predict_params(fit, Xte)             # columns sigma, xi
    if (cand_on && !cand_ok) cands <- NULL         # candidate code failed: no files
    if (cand_on && cand_ok)   # no finite validation deviance: refit with the default kappa, lambda
      cands[[length(cands) + 1]] <- list(hp = list(kappa = kappa, lambda = lambda), chosen = TRUE,
                                         is_default = FALSE, valid_score = NA_real_,
                                         valid_score_big = NA_real_, sigma = th$sigma, xi = th$xi)
  }
  pred <- sapply(taus, function(t) gpd_q(u$test, th$sigma, th$xi, tau0, t))
  info <- c(list(min_node_size = kappa, lambda = lambda, q_feature = q_feature, tune = mode), info)

} else if (method == "gbex") {
  # Velthoen et al. (2023). gbex only fits the excess distribution.
  # Threshold: column u if supplied (common threshold for all methods),
  # otherwise a quantile forest as in the paper (Section 2.4).
  # gamma_positive = FALSE (our default) boosts xi itself, so that light tails
  # (xi <= 0) are possible; the package default TRUE boosts log xi (xi > 0 only),
  # as Pasche & Engelke (2024) did. {"gamma_positive": true} for the paper check.
  # Tuning: B and the depths (D_sigma, D_xi) jointly on the deviance of the
  # validation exceedances (tune mode "valid", default with valid.csv), or by
  # repeated K-fold CV (thesis, Section gbex); with {"cv": false} the defaults
  # B = 200, depth = (1, 1) are used instead. info$tune_fallback = TRUE if no
  # held-out deviance was finite and the defaults were used (24.11.2026).
  suppressPackageStartupMessages(library(gbex))
  if ("u" %in% names(train)) {
    if (!("u" %in% names(test))) stop("train.csv has column u but test.csv does not")
    u <- list(train = train$u, test = test$u)
  } else {
    u <- intermediate_qf()
  }
  exc <- y > u$train
  z   <- y[exc] - u$train[exc]
  # {"q_feature": true}: the threshold u is also an extra covariate, as the
  # intermediate quantile feature of EQRN (an addition of ours, not in the gbex
  # paper). Off by default in R, but the Python runner switches it on in the main
  # run AND in the oracle run (decision 23.11.2026: the two runs differ only in
  # the threshold). Used in the CV as well, since the CV works on Xz.
  q_feature <- isTRUE(p_or("q_feature", FALSE))
  Xg  <- if (q_feature) cbind(X, u = u$train) else X
  Xtg <- if (q_feature) cbind(Xt, u = u$test) else Xt
  Xz  <- as.data.frame(Xg[exc, , drop = FALSE])

  gbex_args <- list(lambda_scale = p_or("lambda_scale", 0.01),
                    lambda_ratio = p_or("lambda_ratio", 7),
                    min_leaf_size = p_or("min_leaf_size", rep(max(10, length(z) / 100), 2)),
                    sf = p_or("sf", 0.75),
                    gamma_positive = isTRUE(p_or("gamma_positive", FALSE)), silent = TRUE)

  B <- p_or("B", 200)
  depth <- p_or("depth", c(1, 1))
  # cores = 4: the CV folds run in parallel on 4 cores. If replications are ever
  # run in parallel from Python, pass {"cores": 1}; otherwise the processes
  # compete for the same cores (e.g. 4 x 4 = 16 processes on 10 cores).
  mode <- tune_mode()
  if (cand_on && mode != "valid") stop("gbex: candidates need tune mode valid")
  tune_fallback <- FALSE
  grid  <- as_depth_list(p_or("depth_grid", DEPTH_GRID))
  B_max <- p_or("B_max", GBEX_B_MAX)
  # Candidates (decision 24.11.2026): every depth pair x checkpoint B, from the
  # validation fits themselves (cumulative pass, gbex_path), plus the chosen
  # (B, depth) if it is not a checkpoint. Since 03.12.2026 (memory) a pair's candidates
  # are computed right after its fit, inside gbex_valid (per_pair), because only the
  # best fit so far is kept; the chosen B is added from the kept fit afterwards. No
  # random numbers are used, so the fits are the same as without candidates.
  if (cand_on) {
    Xtgd <- as.data.frame(Xtg)
    if (!is.null(bigv)) {
      eb  <- bigv$y > bigv$u                                    # as for valid.csv
      Xbg <- as.data.frame((if (q_feature) cbind(Xb, u = bigv$u) else Xb)[eb, , drop = FALSE])
      zb  <- bigv$y[eb] - bigv$u[eb]
    }
  }
  # candidates of depth pair d at the numbers of trees Bs (dev_d: its deviance path)
  gbex_cand_rows <- function(fit, d, Bs, dev_d) {
    par <- gbex_path(fit, Xtgd, Bs)
    if (isTRUE(p_or("candidates_check", FALSE))) for (b in Bs) {
      ref <- suppressWarnings(predict(fit, newdata = Xtgd, what = "par", Blim = b))
      if (!identical(par[[as.character(b)]], list(sigma = as.double(ref$s), xi = as.double(ref$g))))
        stop(sprintf("gbex candidates_check: depth %d, B = %d differs from predict(Blim = B)", d, b))
    }
    big <- if (!is.null(bigv)) gbex_path(fit, Xbg, Bs, zd = zb)
    lapply(Bs, function(b) {
      k <- as.character(b)
      list(hp = list(B = b, depth_sigma = grid[[d]][1], depth_xi = grid[[d]][2]),
           chosen = FALSE,
           is_default = b == 200 && all(grid[[d]] == c(1, 1)),
           valid_score = dev_d[b + 1], valid_score_big = big[[k]],
           sigma = par[[k]]$sigma, xi = par[[k]]$xi)
    })
  }
  # per_pair of gbex_valid: list(rows = candidates at the checkpoints) or list(error = message);
  # an error must not stop the fit (only the test switch candidates_check lets it)
  pair_cands <- function(d, fit, dev_d, B_cap_d) {
    tryCatch(list(rows = gbex_cand_rows(fit, d, GBEX_CHECKPOINTS[GBEX_CHECKPOINTS <= min(B_max, B_cap_d)],
                                        dev_d)),
             error = function(e) {
               if (isTRUE(p_or("candidates_check", FALSE))) stop(e)
               list(error = conditionMessage(e))
             })
  }
  if (mode != "none") {
    if (mode == "valid") {
      uv  <- valid_threshold(u)
      ev  <- valid$y > uv
      Xvg <- if (q_feature) cbind(Xv, u = uv) else Xv
      cv <- gbex_valid(z, Xz, zv = valid$y[ev] - uv[ev],
                       Xzv = as.data.frame(Xvg[ev, , drop = FALSE]),
                       depth_grid = grid, B_max = B_max, args = gbex_args, cores = p_or("cores", 4),
                       per_pair = if (cand_on) pair_cands)
    } else {
      cv <- gbex_cv(z, Xz, depth_grid = grid,
                    B_max = B_max, n_folds = p_or("n_folds", 5),
                    n_reps = p_or("n_reps", 3), args = gbex_args,
                    cores = p_or("cores", 4))
    }
    tune_fallback <- is.null(cv) || isFALSE(cv$found)
    if (tune_fallback) {
      warning("gbex tuning: no finite held-out deviance, using the default B and depth")
    } else {
      B <- cv$B
      depth <- cv$depth
    }
  }
  if (mode == "valid" && !tune_fallback) {
    th <- predict(cv$fit, newdata = as.data.frame(Xtg), what = "par", Blim = B)
  } else {
    fit <- do.call(gbex, c(list(y = z, X = Xz, B = B, depth = depth), gbex_args))
    th <- predict(fit, newdata = as.data.frame(Xtg), what = "par")
  }
  pred <- sapply(taus, function(t) gpd_q(u$test, th$s, th$g, tau0, t))
  info <- list(B = B, depth_sigma = depth[1], depth_xi = depth[2], q_feature = q_feature,
               gamma_positive = gbex_args$gamma_positive, tune = mode,
               # the chosen B is the largest allowed one (GBEX_B_MAX, see its history there)
               B_at_max = isTRUE(B >= B_max),
               tune_fallback = tune_fallback)
  # only present when a validation fit diverged and was repeated with fewer trees
  if (mode == "valid" && !is.null(cv$B_cap) && any(cv$B_cap < B_max))
    info$B_capped <- paste(cv$B_cap, collapse = "/")

  if (cand_on) {
    # Put the candidates together: the pairs in grid order, B ascending; the chosen
    # (B, depth) is marked, or added from the kept fit if B is not a checkpoint. After a
    # tuning fallback the chosen model is the refit with the default B and depth: an
    # extra candidate (its parameters th, valid_score NA).
    cands <- tryCatch({
    errs <- unlist(lapply(cv$extra, `[[`, "error"))
    if (length(errs)) stop(errs[1])
    cands <- list()
    for (d in seq_along(grid)) {
      rows <- cv$extra[[d]]$rows
      if (!tune_fallback && d == cv$d) {
        Bs <- vapply(rows, function(r) r$hp$B, numeric(1))
        if (!(B %in% Bs)) {
          rows <- c(rows, gbex_cand_rows(cv$fit, d, B, cv$dev[, d]))[order(c(Bs, B))]
          Bs <- sort(c(Bs, B))
        }
        rows[[which(Bs == B)]]$chosen <- TRUE
      }
      cands <- c(cands, rows)
    }
    if (tune_fallback)
      cands[[length(cands) + 1]] <- list(
        hp = list(B = B, depth_sigma = depth[1], depth_xi = depth[2]), chosen = TRUE,
        is_default = FALSE, valid_score = NA_real_, valid_score_big = NA_real_,
        sigma = th$s, xi = th$g)
    # self-check: the chosen candidate must equal the prediction above (the check
    # that counts is in Python, column q_reldiff of the candidate table; R's
    # warnings are not shown when the call succeeds)
    ch <- cands[[which(sapply(cands, `[[`, "chosen"))]]
    if (!identical(as.double(ch$sigma), as.double(th$s)) || !identical(as.double(ch$xi), as.double(th$g)))
      warning("gbex candidates: chosen candidate differs from predict(Blim = B)")
    cands
    }, error = cand_error)
  }
} else if (method == "evgam") {
  # Youngman (2019, 2022). GPD with log-scale and shape both additive in all
  # covariates (thin plate regression splines, smoothing by REML), as in the
  # thesis, Section "Generalised additive models (evgam)".
  # Threshold: column u if supplied (common threshold for all methods),
  # otherwise the original ALD quantile GAM at level tau0.
  # Shape (decision 21.11.2026): constant xi by default; {"xi_smooth": true}
  # gives a smooth xi(x) in all covariates (the configuration of the comparison
  # papers, kept as a variant for the base setting). The smooth shape can make
  # the fit fail ("Some gradient non-finite") or give extreme shapes (Hessian not
  # positive definite); both are reported in info.
  # Threshold as covariate of log sigma, {"u_term": ...}:
  #   "none"       not at all (default in R; the Python runner passes
  #                "log_linear" in the main AND the oracle run, decision 23.11.2026)
  #   "log_linear" + log(u) as an unpenalised linear term. In a scale model
  #                sigma(x) = c u(x), i.e. coefficient 1 (decision 21.11.2026)
  #   "smooth"     + s(u, k) in log sigma AND, with xi_smooth, in xi: the old
  #                configuration (u as an extra column of X)
  suppressPackageStartupMessages(library(evgam))
  k <- p_or("k", 5)
  smooth <- paste(sprintf("s(%s, k = %d)", colnames(X), k), collapse = " + ")
  df  <- data.frame(y = y, X)
  dft <- data.frame(Xt)

  if ("u" %in% names(train)) {
    if (!("u" %in% names(test))) stop("train.csv has column u but test.csv does not")
    u_train <- train$u
    u_test  <- test$u
  } else {
    f_ald <- evgam(as.formula(paste("y ~", smooth)), data = df, family = "ald",
                   ald.args = list(tau = tau0))
    u_train <- predict(f_ald, type = "response")$location
    u_test  <- predict(f_ald, newdata = dft, type = "response")$location
  }

  u_term <- p_or("u_term", "none")
  if (!(u_term %in% c("none", "log_linear", "smooth"))) stop("u_term must be none, log_linear or smooth")
  smooth_xi <- smooth                                  # covariates of a smooth shape
  if (u_term == "log_linear") {
    # log of the threshold floored at 10 % of its training median (decision 23.11.2026):
    # in location(-scale) settings the estimated threshold can be <= 0 at a few points.
    # Same rule as u_scale_floor() in conditional.py. The threshold itself is unchanged.
    u_floor <- 0.1 * median(u_train)
    if (!(u_floor > 0)) stop("u_term = log_linear needs a positive median threshold")
    df$log_u <- log(pmax(u_train, u_floor)); dft$log_u <- log(pmax(u_test, u_floor))
    info$u_floored_train <- mean(u_train < u_floor); info$u_floored_test <- mean(u_test < u_floor)
    smooth_sigma <- paste(smooth, "+ log_u")
  } else if (u_term == "smooth") {
    df$u <- u_train; dft$u <- u_test
    smooth_sigma <- paste0(smooth, sprintf(" + s(u, k = %d)", k))
    smooth_xi <- smooth_sigma
  } else {
    smooth_sigma <- smooth
  }

  is_exc <- y > u_train
  exc <- df[is_exc, , drop = FALSE]
  exc$z <- exc$y - u_train[is_exc]

  xi_smooth <- isTRUE(p_or("xi_smooth", FALSE))
  fml <- list(as.formula(paste("z ~", smooth_sigma)),                     # log scale
              if (xi_smooth) as.formula(paste("~", smooth_xi)) else ~ 1)  # shape
  # Keep the error message and warnings of evgam, so that failures can be explained.
  warn <- character(0)
  f_gpd <- withCallingHandlers(
    tryCatch(evgam(fml, data = exc, family = "gpd"),
             error = function(e) { info$error <<- conditionMessage(e); NULL }),
    warning = function(w) { warn <<- c(warn, conditionMessage(w)); invokeRestart("muffleWarning") },
    message = function(m) { warn <<- c(warn, trimws(conditionMessage(m))); invokeRestart("muffleMessage") })
  info$xi_smooth <- xi_smooth
  info$u_term <- u_term
  info$n_exc <- nrow(exc)
  if (length(warn)) info$warnings <- paste(unique(warn), collapse = " | ")

  if (is.null(f_gpd)) {
    # Failed fit: NA predictions, to be counted (not averaged over) in Python.
    pred <- matrix(NA_real_, nrow(Xt), length(taus))
  } else {
    th <- predict(f_gpd, newdata = dft, type = "response")
    pred <- sapply(taus, function(t) gpd_q(u_test, th$scale, th$shape, tau0, t))
    info$xi_min <- min(th$shape)
    info$xi_max <- max(th$shape)
  }

} else if (method == "eqrn") {
  # Extreme quantile regression neural networks (Pasche & Engelke, 2024),
  # R package EQRN. Thesis: Section "Extreme quantile regression neural
  # networks (EQRN)" and Appendix "Hyperparameters and implementation details".
  #   1. Threshold: column u if supplied (common threshold for all methods),
  #      otherwise out-of-bag predictions of a quantile forest as in the paper.
  #   2. Network: fully connected, tanh hidden layers, outputs nu(x) = sigma(x)
  #      (1 + xi(x)) (exp link) and xi(x) (0.6 tanh + 0.1, i.e. in (-0.5, 0.7));
  #      trained on the orthogonal GPD deviance with Adam, mini-batches of 256,
  #      learning-rate decay and early stopping on a validation set, best of 3
  #      random initialisations (own loop over EQRN_fit, see fit_one).
  #   3. Validation set: the separate validation data (valid.csv) if given,
  #      otherwise a random 20 % of the training observations; the exceedances
  #      of the validation data give the validation deviance.
  # The intermediate quantile as an extra input feature (intermediate_q_feature,
  # package default TRUE) is off by default in R; the Python runner sets
  # {"q_feature": true} in the main run AND in the oracle run, as for gbex,
  # ERF and evgam (decision 23.11.2026: the two runs differ only in the threshold).
  # Training settings as in the authors' i.i.d. simulation study
  # (github.com/opasche/EQRN_Results, main/EQRN_iid/parameters):
  # lr_decay 0.4, patience_decay 5, min_lr 1e-5, patience_stop 20,
  # n_epochs 1000, batch_size 256.
  # Tuning: architecture x L2 penalty x learning rate by the final validation
  # deviance, as in the paper; the grid is a subset of the authors' grid.
  # With {"cv": false}, a single configuration (net_structure, L2_pen,
  # learning_rate) is fitted. The package returns the network of the last
  # epoch, not the one with the smallest validation loss; restarts and grid
  # points are therefore compared by the last validation loss.
  suppressPackageStartupMessages(library(EQRN))
  # torch uses all cores by default; {"threads": 1} when replications run in parallel
  if (!is.null(params$threads)) torch::torch_set_num_threads(as.integer(params$threads))
  if ("u" %in% names(train)) {
    if (!("u" %in% names(test))) stop("train.csv has column u but test.csv does not")
    u <- list(train = train$u, test = test$u)
  } else {
    u <- intermediate_qf()
  }
  if (!is.null(valid)) {
    # separate validation data: train on all training data, validate on valid.csv
    if (("u" %in% names(train)) && !("u" %in% names(valid)))
      stop("train.csv has column u but valid.csv does not")
    Xtr <- X; ytr <- y; utr <- u$train
    Xva <- Xv; yva <- valid$y
    uva <- if ("u" %in% names(train)) valid$u else u$valid
  } else {
    # no validation data given: random split of the training data
    val <- sample(nrow(X), round(p_or("valid_frac", 0.2) * nrow(X)))
    Xtr <- X[-val, , drop = FALSE]; ytr <- y[-val]; utr <- u$train[-val]
    Xva <- X[val, , drop = FALSE];  yva <- y[val];  uva <- u$train[val]
  }
  hidden <- switch(p_or("hidden_fct", "tanh"), tanh = torch::torch_tanh,
                   sigmoid = torch::nnf_sigmoid, stop("hidden_fct must be 'tanh' or 'sigmoid'"))
  q_feature <- isTRUE(p_or("q_feature", FALSE))

  # Restarts (02.12.2026): number_fits separate calls of EQRN_fit, each in its own
  # tryCatch, with the seeds seed, seed + 1, ... The package's EQRN_fit_restart runs
  # the fits in one call, so that an error in one restart (e.g. a NaN loss) discards
  # the others too. Selection as in the package: the fit with the smallest FINITE
  # last validation loss (the first one in a tie); an error if no restart has one.
  # The number of restarts with a finite last validation loss is kept as the
  # attribute "restarts_ok" of the returned fit.
  fit_one <- function(net, l2, lr) {
    best <- NULL; best_loss <- Inf; n_ok <- 0; errs <- character(0)
    for (r in seq_len(p_or("number_fits", 3))) {
      f <- tryCatch(
        EQRN_fit(Xtr, ytr,
                 intermediate_quantiles = matrix(utr), interm_lvl = tau0,
                 shape_fixed = p_or("shape_fixed", FALSE),
                 net_structure = net, hidden_fct = hidden, p_drop = 0,
                 intermediate_q_feature = q_feature, learning_rate = lr, L2_pen = l2,
                 scale_features = TRUE, n_epochs = p_or("n_epochs", 1000),
                 batch_size = p_or("batch_size", 256),
                 X_valid = Xva, y_valid = yva,
                 quant_valid = matrix(uva),
                 lr_decay = p_or("lr_decay", 0.4), patience_decay = p_or("patience_decay", 5),
                 min_lr = p_or("min_lr", 1e-5), patience_stop = p_or("patience_stop", 20),
                 orthogonal_gpd = TRUE, seed = seed + r - 1, verbose = 0),
        error = function(e) { errs <<- c(errs, conditionMessage(e)); NULL })
      if (is.null(f)) next
      v <- tail(f$valid_loss, 1)
      if (length(v) != 1 || !is.finite(v)) next
      n_ok <- n_ok + 1
      if (v < best_loss) { best <- f; best_loss <- v }
    }
    if (is.null(best))
      stop("EQRN: no restart gave a finite validation loss",
           if (length(errs)) paste0(" (", paste(unique(errs), collapse = " | "), ")"))
    attr(best, "restarts_ok") <- n_ok
    best
  }
  last_val <- function(f) { v <- tail(f$valid_loss, 1); if (is.finite(v)) v else Inf }
  if (cand_on && !isTRUE(p_or("cv", TRUE))) stop("eqrn: candidates need the tuning grid")
  # Candidate of grid point g (decision 24.11.2026): GPD parameters of the fitted
  # network at the test points, right after the fit, so that no network is kept.
  # f = NULL (failed fit): ok = 0, NaN parameters. valid_score_big = the training
  # criterion (mean orthogonal GPD deviance of the excesses y - u >= 0, as
  # EQRN:::loss_GPD_tensor and get_excesses), in double precision here (torch
  # uses float32), so it matches the package's validation loss only to ~1e-6.
  eqrn_candidate <- function(f, net, l2, lr) {
    na <- rep(NaN, nrow(Xt))
    c0 <- list(hp = list(net = paste(net, collapse = "-"), l2 = l2, lr = lr), chosen = FALSE,
               is_default = identical(as.numeric(net), c(10, 10, 10)) &&
                 abs(l2 - 1e-5) < 1e-12 && abs(lr - 1e-3) < 1e-12,
               valid_score = if (is.null(f)) NaN else last_val(f),
               valid_score_big = NaN, sigma = na, xi = na)
    if (is.null(f)) return(c0)
    p <- tryCatch(EQRN_predict_params(f, Xt, intermediate_quantiles = matrix(u$test),
                                      interm_lvl = tau0), error = function(e) NULL)
    if (!is.null(p)) { c0$sigma <- as.double(p$scales); c0$xi <- as.double(p$shapes) }
    if (!is.null(bigv)) {
      eb <- bigv$y - bigv$u >= 0
      pb <- tryCatch(EQRN_predict_params(f, Xb[eb, , drop = FALSE],
                                         intermediate_quantiles = matrix(bigv$u[eb]),
                                         return_parametrization = "orthogonal",
                                         interm_lvl = tau0), error = function(e) NULL)
      if (!is.null(pb)) {
        zb <- bigv$y[eb] - bigv$u[eb]; nu <- pb$scales; xi <- pb$shapes
        v <- mean((1 + 1 / xi) * log(1 + xi * (xi + 1) * zb / nu) + log(nu) - log(xi + 1))
        c0$valid_score_big <- if (is.finite(v)) v else Inf
      }
    }
    c0
  }

  if (isTRUE(p_or("cv", TRUE))) {
    nets <- p_or("net_grid", list(c(5, 3, 3), c(10, 10, 10), c(20, 10, 10), c(64, 64, 64),
                                  c(128, 128, 128)))
    if (is.matrix(nets)) nets <- lapply(seq_len(nrow(nets)), function(i) nets[i, ])
    # Learning rates: wide networks get 1e-4 only (02.12.2026; before: the authors'
    # {1e-3, 1e-4}), because in the authors' own grid search for Model 1 the wide
    # networks with learning rate 1e-3 gave invalid validation losses or poor ranks
    # (authors' saved results); the decision does not rest on our test errors.
    # Small networks (all layers <= small_width neurons) get {3e-3, 1e-3} instead,
    # because with 1e-4 they were still improving after the 1000-epoch limit
    # (19.11.2026, n = 5000). Default grid: 3 small nets x 3 L2 x 2 lr + 2 wide nets
    # x 3 L2 x 1 lr = 24 configurations.
    small <- sapply(nets, function(h) max(h) <= p_or("small_width", 20))
    l2_grid <- p_or("L2_grid", c(0, 1e-5, 1e-4))
    grid <- do.call(rbind, lapply(seq_along(nets), function(i)
      expand.grid(net = i, l2 = l2_grid,
                  lr = if (small[i]) p_or("lr_grid_small", c(3e-3, 1e-3)) else p_or("lr_grid", c(1e-4)))))
    best <- NULL; best_val <- Inf; val_grid <- rep(Inf, nrow(grid))
    cand_ok <- cand_on            # FALSE after an error in the candidate code
    if (cand_on) cands <- list()
    for (g in seq_len(nrow(grid))) {
      f <- tryCatch(fit_one(nets[[grid$net[g]]], grid$l2[g], grid$lr[g]), error = function(e) NULL)
      if (cand_ok) {
        cand_g <- tryCatch(eqrn_candidate(f, nets[[grid$net[g]]], grid$l2[g], grid$lr[g]),
                           error = cand_error)
        if (is.null(cand_g)) cand_ok <- FALSE else cands[[g]] <- cand_g
      }
      if (is.null(f)) next
      val_grid[g] <- last_val(f)
      if (val_grid[g] < best_val) { best <- f; best_val <- val_grid[g]; best_g <- g }
    }
    if (is.null(best)) stop("EQRN: no grid point gave a finite validation loss")
    fit <- best
    if (cand_on && cand_ok) cands[[best_g]]$chosen <- TRUE
    if (cand_on && !cand_ok) cands <- NULL         # candidate code failed: no files
    cfg <- list(net = nets[[grid$net[best_g]]], l2 = grid$l2[best_g], lr = grid$lr[best_g])
  } else {
    cfg <- list(net = p_or("net_structure", c(10, 10, 10)), l2 = p_or("L2_pen", 1e-5),
                lr = p_or("learning_rate", 1e-3))
    fit <- fit_one(cfg$net, cfg$l2, cfg$lr)
  }
  pred <- EQRN_predict(fit, Xt, taus, intermediate_quantiles = matrix(u$test), interm_lvl = tau0)
  info <- list(net_structure = paste(cfg$net, collapse = "-"), L2_pen = cfg$l2, q_feature = q_feature,
               learning_rate = cfg$lr, epochs = length(fit$train_loss),
               valid_loss = last_val(fit), n_exc_train = fit$n_excesses,
               # early stopping diagnostics: epoch with the smallest validation loss and
               # that loss (the package returns the network of the last epoch)
               # (the minimum over the finite losses: a NaN epoch would make it NaN)
               best_epoch = which.min(fit$valid_loss),
               valid_loss_min = min(fit$valid_loss[is.finite(fit$valid_loss)]),
               # restarts of the chosen configuration with a finite last validation loss
               restarts_ok = attr(fit, "restarts_ok"),
               n_valid = length(yva),
               hit_epoch_limit = length(fit$train_loss) >= p_or("n_epochs", 1000))

} else {
  stop(paste("Unknown method:", method))
}

pred <- matrix(pred, ncol = length(taus))
res <- as.data.frame(pred)
names(res) <- paste0("q_", taus)
res$seconds <- as.numeric(difftime(Sys.time(), t_start, units = "secs"))
# candidate files first, so that an existing out.csv means a complete call; an
# error here removes the (possibly half-written) files and is reported in info
if (cand_on && !is.null(cands)) tryCatch(write_candidates(cands), error = function(e) {
  unlink(file.path(dirname(out), c("cand_meta.csv", "cand_par.bin")))
  cand_error(e)
})
if (!is.null(cand_err)) info$cand_error <- cand_err
# Extra information about the fit (e.g. tuning parameters chosen by CV).
for (nm in names(info)) res[[paste0("info_", nm)]] <- info[[nm]]
write.csv(res, out, row.names = FALSE)
