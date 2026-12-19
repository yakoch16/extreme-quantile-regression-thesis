# Tests of the candidate logging in r/fit_methods.R (decision 24.11.2026).
# Runs fit_methods.R on tiny simulated data for gbex, erf and eqrn (each only if
# its package is installed) and checks:
#   1. out.csv is identical (except seconds) without candidates, with candidates
#      and with candidates + big validation set (and, if a baseline script is
#      given, identical to the baseline except the new info_tune_fallback);
#   2. cand_meta.csv has the expected K rows and columns, exactly one chosen row,
#      the expected number of default rows; cand_par.bin has K * n_test * 2 doubles;
#   3. the chosen candidate's (sigma, xi) give out.csv's quantiles via gpd_q
#      (gbex/erf: equal to the 15 digits of write.csv; eqrn: max rel. difference
#      reported, must be < 1e-5, because EQRN_predict uses its own GPD formula);
#   4. the chosen candidate's hyperparameters are the ones in out.csv's info_*,
#      and its valid_score is the minimum (the selection rule);
#   5. gbex/erf: every candidate equals predict(fit, Blim = B) / the unchunked erf
#      prediction ({"candidates_check": true} makes fit_methods.R stop otherwise).
# EQRN could not be run where this was written (no torch): run this on the Mac/ada.
# Since 02.12.2026 (new grids: gbex depth 3, ERF lambda, EQRN restarts) also:
#   6. gbex with the default grid logs 8 depth pairs; erf logs kappa x lambda in the
#      loop order (kappa outer, lambda 0.001 first);
#   7. "only the grids changed": with a baseline script from BEFORE 02.12., gbex with
#      the old five depth pairs, erf with lambda_grid = 0.001 and eqrn with one restart
#      give the baseline's out.csv exactly (same seed; erf: the info names got the
#      suffix _lambda0.001, eqrn: new info_restarts_ok);
#   8. eqrn: the fixed configuration ({"cv": false}) runs through the crash-safe
#      restarts and reports info_restarts_ok; a configuration in which every restart
#      fails stops with "no restart gave a finite validation loss".
#
# Usage (from the repository root, conda env active):
#   Rscript r/tests/test_candidates.R [methods=gbex,erf,eqrn] [baseline fit_methods.R]
# e.g. git show 4b9b89d:r/fit_methods.R > /tmp/fit_methods_base.R  (the version
# before the grid changes of 02.12.2026; any version since the candidate logging of
# 24.11. works, e.g. main at 9221c00), then
#   Rscript r/tests/test_candidates.R gbex,erf,eqrn /tmp/fit_methods_base.R
# With a baseline from 02.12.2026 or later (e.g. git show 94c78ab:r/fit_methods.R, used
# for the memory changes of 03.12.2026) the candidate files are compared byte by byte too.
# Takes a few minutes (gbex with 250 trees is the slowest part).

suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
methods  <- if (length(args) >= 1) strsplit(args[1], ",")[[1]] else c("gbex", "erf", "eqrn")
baseline <- if (length(args) >= 2) args[2] else NULL
file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
script   <- normalizePath(file.path(dirname(file_arg), "..", "fit_methods.R"))
rscript  <- file.path(R.home("bin"), "Rscript")
# outside R's session tempdir, so that the files are kept for inspection
tmp      <- tempfile("cand_test_", tmpdir = dirname(tempdir())); dir.create(tmp)
tau0 <- 0.8; taus <- c(0.99, 0.999, 0.9999)
gpd_q <- function(u, sigma, xi, tau0, tau) {          # as in fit_methods.R
  r <- (1 - tau0) / (1 - tau)
  ifelse(abs(xi) < 1e-8, u + sigma * log(r), u + sigma / xi * (r^xi - 1))
}

# --- tiny data: y = s(x) * T_4, threshold u = true tau0-quantile -------------
set.seed(123)
sim <- function(n, with_y = TRUE) {
  X <- matrix(runif(n * 3), n, 3, dimnames = list(NULL, paste0("x", 1:3)))
  s <- exp(0.5 + X[, 1])
  d <- data.frame(X, u = s * qt(tau0, 4))
  if (with_y) d <- cbind(y = s * rt(n, 4), d)
  d
}
write.csv(sim(600), file.path(tmp, "train.csv"), row.names = FALSE)
write.csv(sim(300), file.path(tmp, "valid.csv"), row.names = FALSE)
write.csv(sim(100, FALSE), file.path(tmp, "test.csv"), row.names = FALSE)
write.csv(sim(600), file.path(tmp, "big.csv"), row.names = FALSE)
test <- read.csv(file.path(tmp, "test.csv")); n_test <- nrow(test)

n_fail <- 0
check <- function(ok, msg) {
  cat(if (isTRUE(ok)) "  ok   " else "  FAIL ", msg, "\n", sep = "")
  if (!isTRUE(ok)) n_fail <<- n_fail + 1
}
run <- function(scr, method, params, dir) {
  dir.create(dir, showWarnings = FALSE)
  pj <- file.path(dir, "params.json"); writeLines(toJSON(params, auto_unbox = TRUE), pj)
  log <- file.path(dir, "stderr.txt")
  st <- system2(rscript, c(scr, method, file.path(tmp, c("train.csv", "test.csv")),
                           file.path(dir, "out.csv"), tau0, paste(taus, collapse = ","),
                           pj, file.path(tmp, "valid.csv")), stdout = log, stderr = log)
  list(status = st, log = readLines(log),
       out = if (file.exists(file.path(dir, "out.csv")))
         read.csv(file.path(dir, "out.csv"), colClasses = "character"))
}
same_out <- function(a, b, ignore = character(0)) {
  keep <- setdiff(names(a), c("seconds", ignore))
  identical(names(a)[names(a) %in% keep], names(b)[names(b) %in% keep]) &&
    identical(a[keep], b[keep])
}

# One configuration: runs off / on (+ check) / on + bigvalid and tests 1.-5.
# base_params: parameters for the baseline script if they differ from params (a grid
# that is the baseline's default); NA = no baseline comparison (new grid). base_ignore:
# info columns that only the new script has; base_rename: new info name -> old name.
test_config <- function(method, name, params, K_expected, n_default, hp_cols, chosen_hp,
                        exact = TRUE, check_switch = TRUE, base_params = params,
                        base_ignore = "info_tune_fallback", base_rename = identity) {
  cat(sprintf("\n[%s] %s\n", method, name))
  d <- file.path(tmp, paste(method, name, sep = "_"))
  r_off <- run(script, method, params, paste0(d, "_off"))
  if (r_off$status != 0) { check(FALSE, paste("run without candidates:", tail(r_off$log, 3))); return() }
  p_on <- c(params, list(candidates = TRUE), if (check_switch) list(candidates_check = TRUE))
  r_on  <- run(script, method, p_on, paste0(d, "_on"))
  r_big <- run(script, method, c(p_on, list(bigvalid = file.path(tmp, "big.csv"))), paste0(d, "_big"))
  check(r_on$status == 0 && r_big$status == 0,
        paste("runs with candidates", paste(tail(c(r_on$log, r_big$log), 3), collapse = " | ")))
  if (r_on$status != 0 || r_big$status != 0) return()
  check(same_out(r_off$out, r_on$out), "out.csv identical without / with candidates")
  check(same_out(r_off$out, r_big$out), "out.csv identical without candidates / with bigvalid")
  check(!any(grepl("differs", c(r_on$log, r_big$log))), "no 'differs' warning on stderr")
  if (!is.null(baseline) && !identical(base_params, NA)) {
    r_base <- run(baseline, method, base_params, paste0(d, "_base"))
    new <- r_off$out; names(new) <- base_rename(names(new))
    check(r_base$status == 0 && same_out(r_base$out, new, base_ignore) &&
            same_out(new, r_base$out, base_ignore),
          sprintf("out.csv identical to the baseline script (except %s)", paste(base_ignore, collapse = ", ")))
    # candidate files of the baseline (if it logs the same candidates: baseline of 02.12.2026
    # or later with the same grid): must be the same bytes, with and without bigvalid
    if (base_new && identical(base_rename, identity)) {
      b_on <- c(base_params, list(candidates = TRUE))
      for (v in c("on", "big")) {
        rb <- run(baseline, method, c(b_on, if (v == "big") list(bigvalid = file.path(tmp, "big.csv"))),
                  paste0(d, "_base_", v))
        same <- rb$status == 0 && all(sapply(c("cand_meta.csv", "cand_par.bin"), function(f) {
          a <- file.path(paste0(d, "_base_", v), f); b <- file.path(paste0(d, "_", v), f)
          file.exists(a) && file.exists(b) && identical(readBin(a, "raw", file.size(a)),
                                                        readBin(b, "raw", file.size(b)))
        }))
        check(same, sprintf("%s: cand_meta.csv and cand_par.bin identical to the baseline script", v))
      }
    }
  }
  for (v in c("on", "big")) {
    dd <- paste0(d, "_", v)
    meta <- read.csv(file.path(dd, "cand_meta.csv"))
    K <- nrow(meta)
    cols <- c("cand_id", hp_cols, "chosen", "is_default", "ok", "valid_score",
              if (v == "big") "valid_score_big")
    check(identical(names(meta), cols), sprintf("%s: cand_meta columns %s", v, paste(names(meta), collapse = ",")))
    check(K == K_expected(meta), sprintf("%s: K = %d", v, K))
    check(identical(meta$cand_id, seq_len(K) - 1L), sprintf("%s: cand_id 0..K-1", v))
    check(sum(meta$chosen) == 1, sprintf("%s: exactly one chosen", v))
    check(sum(meta$is_default) == n_default, sprintf("%s: %d default candidate(s)", v, sum(meta$is_default)))
    sz <- file.size(file.path(dd, "cand_par.bin"))
    check(sz == K * n_test * 2 * 8, sprintf("%s: cand_par.bin size %d bytes", v, sz))
    par <- readBin(file.path(dd, "cand_par.bin"), "double", n = K * n_test * 2, size = 8, endian = "little")
    # row-major (K, n_test, 2): element [k, i, j] at ((k - 1) * n_test + i - 1) * 2 + j
    arr <- aperm(array(par, c(2, n_test, K)), c(3, 2, 1))
    k <- which(meta$chosen == 1)
    if (v == "on") check(all(meta$ok[meta$valid_score < Inf & !is.na(meta$valid_score)] == 1) ||
                           method == "eqrn", "on: ok = 1 for all candidates with finite score")
    out <- if (v == "on") r_on$out else r_big$out
    rel <- sapply(seq_along(taus), function(j) {
      q <- gpd_q(test$u, arr[k, , 1], arr[k, , 2], tau0, taus[j])
      qo <- as.numeric(out[[paste0("q_", taus[j])]])
      if (exact) check(identical(as.character(q), out[[paste0("q_", taus[j])]]),
                       sprintf("%s: chosen candidate reproduces q_%s exactly (15 digits)", v, taus[j]))
      max(abs(q - qo) / abs(qo))
    })
    check(max(rel) < if (exact) 1e-14 else 1e-5,
          sprintf("%s: chosen candidate vs out.csv, max rel. diff %.2e", v, max(rel)))
    same_hp <- function(a, b) {   # numbers numerically, strings (eqrn net) as strings
      na <- suppressWarnings(as.numeric(a)); nb <- suppressWarnings(as.numeric(b))
      if (!is.na(na) && !is.na(nb)) isTRUE(all.equal(na, nb)) else identical(as.character(a), b)
    }
    check(all(mapply(same_hp, lapply(names(chosen_hp), function(a) meta[k, a]),
                     lapply(chosen_hp, function(f) f(out)[1]))),
          sprintf("%s: chosen hyperparameters = out.csv info (%s)", v,
                  paste(meta[k, names(chosen_hp)], collapse = ", ")))
    vs <- meta$valid_score[!is.na(meta$valid_score)]
    check(meta$valid_score[k] == min(vs), sprintf("%s: chosen valid_score is the minimum", v))
    if (v == "big") check(all(is.finite(meta$valid_score_big) | meta$ok == 0 | is.infinite(meta$valid_score_big)),
                          "big: valid_score_big present")
    if (v == "big") check(isTRUE(all.equal(arr, local({
      m2 <- read.csv(file.path(paste0(d, "_on"), "cand_meta.csv"))
      p2 <- readBin(file.path(paste0(d, "_on"), "cand_par.bin"), "double", n = K * n_test * 2)
      aperm(array(p2, c(2, n_test, K)), c(3, 2, 1))
    }), tolerance = 0)), "big: same candidate parameters as without bigvalid")
  }
  invisible(file.path(paste0(d, "_on"), "cand_meta.csv"))
}

chk <- c(0, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000, 2500, 3000)
# baseline from 02.12.2026 or later (it knows the ERF lambda grid): same grids and candidate
# format as the current script, so the candidate files are compared too
base_new <- !is.null(baseline) && any(grepl("lambda_grid", readLines(baseline), fixed = TRUE))
gbex_K <- function(n_depth, B_max) function(meta) {
  # all checkpoints <= B_max per depth pair, + 1 if the chosen B is off the grid
  ch <- meta[meta$chosen == 1, ]
  n_depth * sum(chk <= B_max) + !(ch$B %in% chk)
}
base <- list(seed = 7, q_feature = TRUE, cores = 1, threads = 1)

if ("gbex" %in% methods && requireNamespace("gbex", quietly = TRUE)) {
  hp <- list(B = function(o) o$info_B, depth_sigma = function(o) o$info_depth_sigma,
             depth_xi = function(o) o$info_depth_xi)
  # quick mode of 05_simulation_study.py: no default candidate (B = 200 > B_max)
  test_config("gbex", "quick", c(base, list(B_max = 20, depth_grid = list(c(1, 0), c(1, 1)))),
              gbex_K(2, 20), 0, c("B", "depth_sigma", "depth_xi"), hp)
  f <- test_config("gbex", "B250", c(base, list(B_max = 250, depth_grid = list(c(1, 1), c(2, 0)))),
                   gbex_K(2, 250), 1, c("B", "depth_sigma", "depth_xi"), hp)
  # default grid of 02.12.2026: 8 depth pairs (new grid: no baseline comparison)
  f8 <- test_config("gbex", "depth8", c(base, list(B_max = 30)),
                    gbex_K(8, 30), 0, c("B", "depth_sigma", "depth_xi"), hp,
                    base_params = if (base_new) c(base, list(B_max = 30)) else NA)
  m8 <- read.csv(f8)
  check(identical(unique(paste(m8$depth_sigma, m8$depth_xi)),
                  c("1 0", "1 1", "2 0", "2 1", "2 2", "3 0", "3 1", "3 2")),
        "gbex: default grid has the 8 depth pairs, the old five first")
  # only the grid changed: the old five pairs, given explicitly, against the baseline's default
  old5 <- list(c(1, 0), c(1, 1), c(2, 0), c(2, 1), c(2, 2))
  test_config("gbex", "old5", c(base, list(B_max = 30, depth_grid = old5)),
              gbex_K(5, 30), 0, c("B", "depth_sigma", "depth_xi"), hp,
              base_params = c(base, list(B_max = 30), if (base_new) list(depth_grid = old5)))
  # default cap (03.12.2026: B_max 3000 -> 2000): without B_max the checkpoints end at
  # 2000, and the result is that of a baseline script called with B_max = 2000
  fc <- test_config("gbex", "cap2000", c(base, list(depth_grid = list(c(1, 0)))),
                    gbex_K(1, 2000), 0, c("B", "depth_sigma", "depth_xi"), hp,
                    base_params = c(base, list(depth_grid = list(c(1, 0)), B_max = 2000)))
  check(max(read.csv(fc)$B) == 2000, "gbex: default B_max is 2000 (largest checkpoint)")
  m <- read.csv(f)
  on_grid <- m$B %in% chk | m$chosen == 1
  check(all(on_grid) && all(sapply(split(m$B[m$B %in% chk], paste(m$depth_sigma, m$depth_xi)[m$B %in% chk]),
                                   function(b) identical(as.numeric(b), chk[chk <= 250]))),
        "gbex: checkpoints per depth pair = {0,...,200} (<= B_max), plus the chosen B")
} else if ("gbex" %in% methods) cat("\n[gbex] package not installed, skipped\n")

if ("erf" %in% methods && requireNamespace("erf", quietly = TRUE)) {
  hp <- list(kappa = function(o) o$info_min_node_size, lambda = function(o) o$info_lambda)
  # default lambda grid (0, 0.001, 0.01): 2 kappa x 3 lambda (new grid: no baseline comparison)
  f <- test_config("erf", "quick", c(base, list(kappa_grid = c(10, 40), cand_chunk = 37)),
                   function(m) 6, 0, c("kappa", "lambda"), hp, base_params = NA)
  m <- read.csv(f)
  check(identical(as.numeric(m$kappa), rep(c(10, 40), each = 3)) &&
          isTRUE(all.equal(m$lambda, rep(c(0.001, 0, 0.01), 2))),
        "erf: candidates in loop order (kappa outer; lambda 0.001, 0, 0.01 inner)")
  o <- read.csv(file.path(dirname(f), "out.csv"))
  dv <- unlist(o[1, grep("^info_valid_dev_kappa", names(o))])
  check(identical(names(dv), paste0("info_valid_dev_kappa", rep(c(10, 40), each = 3), "_lambda",
                                    rep(c("0.001", "0", "0.01"), 2))) &&
          isTRUE(all.equal(unname(dv), m$valid_score)),
        "erf: info_valid_dev_kappa<k>_lambda<l> = the candidates' valid_score")
  # 4 kappa x 3 lambda with kappa = 5 last: one default candidate (kappa 5, lambda 0.001)
  f <- test_config("erf", "k5l3", c(base, list(kappa_grid = c(10, 40, 100, 5), cand_chunk = 37)),
                   function(m) 12, 1, c("kappa", "lambda"), hp, base_params = NA)
  m <- read.csv(f)
  check(m$kappa[m$is_default == 1] == 5 && abs(m$lambda[m$is_default == 1] - 0.001) < 1e-12,
        "erf: the default candidate is kappa = 5, lambda = 0.001")
  # only the grid changed: lambda_grid = 0.001 against the baseline (fixed lambda 0.001)
  f <- test_config("erf", "k5", c(base, list(kappa_grid = c(10, 40, 100, 5), cand_chunk = 37,
                                             lambda_grid = 0.001)),
                   function(m) 4, 1, c("kappa", "lambda"), hp,
                   base_params = c(base, list(kappa_grid = c(10, 40, 100, 5), cand_chunk = 37),
                                   if (base_new) list(lambda_grid = 0.001)),
                   base_rename = if (base_new) identity else function(n) sub("_lambda0\\.001$", "", n))
  check(identical(read.csv(f)$kappa, c(10L, 40L, 100L, 5L)), "erf: candidates in grid order")
} else if ("erf" %in% methods) cat("\n[erf] package not installed, skipped\n")

if ("eqrn" %in% methods && requireNamespace("EQRN", quietly = TRUE)) {
  hp <- list(net = function(o) o$info_net_structure, l2 = function(o) o$info_L2_pen,
             lr = function(o) o$info_learning_rate)
  # 2 nets x 2 L2 x 1 lr = 4 candidates, one of them the default (10-10-10, 1e-5, 1e-3).
  # One restart: the same fit as the baseline's EQRN_fit_restart(number_fits = 1).
  test_config("eqrn", "small", c(base, list(net_grid = list(c(5, 3, 3), c(10, 10, 10)),
                                            L2_grid = c(0, 1e-5), lr_grid_small = 1e-3,
                                            n_epochs = 20, number_fits = 1)),
              function(m) 4, 1, c("net", "l2", "lr"), hp, exact = FALSE, check_switch = FALSE,
              base_ignore = c("info_tune_fallback", "info_restarts_ok"))
  # default learning rates: small nets {3e-3, 1e-3}, wide nets (> 20 neurons) 1e-4 only
  f <- test_config("eqrn", "lr", c(base, list(net_grid = list(c(5, 3, 3), c(32, 32, 32)),
                                              L2_grid = 0, n_epochs = 5, number_fits = 2)),
                   function(m) 3, 0, c("net", "l2", "lr"), hp, exact = FALSE, check_switch = FALSE,
                   base_params = NA)
  m <- read.csv(f)
  check(identical(m$net, c("5-3-3", "5-3-3", "32-32-32")) &&
          isTRUE(all.equal(m$lr, c(3e-3, 1e-3, 1e-4))),
        "eqrn: lr grid {3e-3, 1e-3} for the small net, 1e-4 only for the wide net")
  check(read.csv(file.path(dirname(f), "out.csv"))$info_restarts_ok[1] == 2,
        "eqrn: info_restarts_ok = 2 with two restarts")
  # fixed configuration (the mode of 'EQRN paper'), through the same restart loop
  cat("\n[eqrn] fixed configuration and failing restarts\n")
  fixed <- c(base, list(cv = FALSE, net_structure = c(16, 16, 16), L2_pen = 1e-5,
                        learning_rate = 1e-4, n_epochs = 5))
  r3 <- run(script, "eqrn", c(fixed, list(number_fits = 3)), file.path(tmp, "eqrn_fixed3"))
  check(r3$status == 0 && r3$out$info_restarts_ok[1] == "3" &&
          r3$out$info_net_structure[1] == "16-16-16" &&
          all(is.finite(as.numeric(unlist(r3$out[paste0("q_", taus)])))) &&
          is.finite(as.numeric(r3$out$info_valid_loss_min[1])),
        "eqrn fixed configuration: 3 restarts ok, finite quantiles and valid_loss_min")
  # the kept restart is the one with the smallest last validation loss: one of the
  # three single-restart fits with the seeds 7, 8, 9
  single <- lapply(0:2, function(k) run(script, "eqrn", c(modifyList(fixed, list(seed = 7 + k)),
                                                          list(number_fits = 1)),
                                        file.path(tmp, paste0("eqrn_fixed1_", k)))$out)
  vl <- sapply(single, function(o) as.numeric(o$info_valid_loss[1]))
  qs <- paste0("q_", taus)
  check(identical(r3$out[qs], single[[which.min(vl)]][qs]) &&
          as.numeric(r3$out$info_valid_loss[1]) == min(vl),
        sprintf("eqrn restarts: seeds seed, seed + 1, seed + 2; kept the smallest loss (restart %d)",
                which.min(vl)))
  # every restart fails (a learning rate of 1000 gives a NaN loss, on which EQRN_fit
  # stops with an error): an error of the whole fit, as before
  rf <- run(script, "eqrn", c(modifyList(fixed, list(learning_rate = 1e3)), list(number_fits = 2)),
            file.path(tmp, "eqrn_fail"))
  check(rf$status != 0 && any(grepl("no restart gave a finite validation loss", rf$log)),
        "eqrn: all restarts failing stops with 'no restart gave a finite validation loss'")
} else if ("eqrn" %in% methods) cat("\n[eqrn] package not installed, skipped\n")

cat(sprintf("\n%s (%d failure(s)); files in %s\n", if (n_fail == 0) "ALL PASSED" else "FAILED", n_fail, tmp))
quit(status = as.integer(n_fail > 0))
