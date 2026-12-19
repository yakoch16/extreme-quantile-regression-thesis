# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'paper'

Replications: 30. Training n = 5000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.8. Error: RISE (lower is better).

## 1. RISE: ours vs. paper

Each cell: **ours** / paper (mean ± sd over replications).

| Method | 0.8 | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncond | **0.67** ±0.01 / 0.68 | **1.08** ±0.00 / 1.08 | **1.86** ±0.03 / 1.83 | **2.95** ±0.09 / 2.84 | **4.45** ±0.20 / 4.25 | **6.54** ±0.35 / 6.24 | **9.54** ±0.48 / 9.16 | **13.97** ±0.55 / 13.59 |
| Semi-cond | **0.00** ±0.00 / 0.00 | **0.43** ±0.01 / 0.45 | **1.18** ±0.00 / 1.18 | **2.20** ±0.05 / 2.16 | **3.70** ±0.16 / 3.56 | **5.90** ±0.36 / 5.62 | **9.12** ±0.66 / 8.66 | **13.84** ±1.05 / 13.15 |
| GRF | (not run) / 0.51 | (not run) / 0.78 | (not run) / 1.35 | (not run) / 2.15 | (not run) / 3.68 | (not run) / 5.74 | (not run) / 8.56 | (not run) / 13.71 |
| EGAM | **0.00** ±0.00 / 0.00 | **0.21** ±0.05 / 0.21 | **0.59** ±0.14 / 0.64 | **1.49** ±0.40 / 1.79 | **3.36** ±1.16 / 4.21 | **7.13** ±3.51 / 9.07 | **15.11** ±11.23 / 19.32 | **33.55** ±37.10 / 42.64 |
| GBEX | **0.00** ±0.00 / 0.00 | **0.16** ±0.02 / 0.16 | **0.35** ±0.05 / 0.38 | **0.79** ±0.14 / 0.98 | **1.58** ±0.31 / 2.11 | **2.90** ±0.64 / 4.06 | **5.08** ±1.24 / 7.28 | **8.65** ±2.30 / 12.48 |
| EQRN | **0.00** ±0.00 / 0.00 | **0.15** ±0.03 / 0.13 | **0.42** ±0.08 / 0.32 | **0.87** ±0.21 / 0.61 | **1.69** ±0.45 / 1.26 | **3.17** ±0.88 / 2.57 | **5.69** ±1.57 / 4.89 | **9.84** ±2.61 / 8.74 |
| EGAM (const xi) | **0.00** ±0.00 | **0.15** ±0.02 | **0.39** ±0.07 | **0.76** ±0.14 | **1.52** ±0.25 | **3.11** ±0.46 | **5.98** ±0.81 | **10.78** ±1.31 |
| ERF | **0.00** ±0.00 | **0.30** ±0.02 | **0.76** ±0.05 | **1.46** ±0.08 | **2.55** ±0.16 | **4.23** ±0.29 | **6.77** ±0.44 | **10.60** ±0.63 |
| GPD reg. | **0.00** ±0.00 | **0.43** ±0.01 | **1.15** ±0.03 | **2.04** ±0.06 | **3.26** ±0.14 | **4.99** ±0.24 | **7.59** ±0.36 | **11.55** ±0.54 |

## 2. Ranking at the most extreme levels

- tau = 0.999: ours GBEX < EQRN < Semi-cond < Uncond < EGAM; paper EQRN < GBEX < Semi-cond < Uncond < EGAM  -> order differs
- tau = 0.9999: ours GBEX < EQRN < Semi-cond < Uncond < EGAM; paper EQRN < GBEX < Semi-cond < Uncond < EGAM  -> order differs

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| Uncond | 0 s | 0 s | 1 s |
| Semi-cond | 0 s | 0 s | 1 s |
| EGAM | 19 s | 29 s | 32.2 min |
| EGAM (const xi) | 5 s | 6 s | 8.5 min |
| GBEX | 50 s | 60 s | 83.3 min |
| ERF | 31 s | 37 s | 51.8 min |
| EQRN | 1.5 min | 4.0 min | 2.6 h |
| GPD reg. | 0 s | 0 s | 1 s |
| **All methods** | **3.3 min** | 6.2 min | **5.5 h** |

So one setting with 50 / 100 / 200 replications takes about 2.7 h / 5.5 h / 11.0 h (n = 5000, tau0 = 0.8, variant 'paper').

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| Uncond | {"xi": 0.16110886209681713, "sigma": 1.4813608873561983} |
| Semi-cond | {"xi": 0.2115026760675371, "sigma": 1.2088048345281992} |
| EGAM | {"xi_smooth": true, "u_term": "none", "n_exc": 1407, "warnings": "Final Hessian of negative penalized log-likelihood not numerically positive definite.", "xi_min": -0.972068455250447, "xi_max": 0.703700531745429} |
| EGAM (const xi) | {"xi_smooth": false, "u_term": "none", "n_exc": 1407, "xi_min": 0.0567438529973515, "xi_max": 0.0567438529973515} |
| GBEX | {"B": 544, "depth_sigma": 1, "depth_xi": 1, "q_feature": false, "gamma_positive": true, "tune": "none", "B_at_max": false, "tune_fallback": false} |
| ERF | {"min_node_size": 100, "lambda": 0.001, "q_feature": false, "tune": "cv", "cv_dev_kappa10": 390.110792042204, "cv_dev_kappa40": 389.374952334553, "cv_dev_kappa100": 389.101655961462} |
| EQRN | {"net_structure": "128-128-128", "L2_pen": 1e-05, "q_feature": true, "learning_rate": 0.0001, "epochs": 1000, "valid_loss": 1.36352050304413, "n_exc_train": 996, "best_epoch": 28, "valid_loss_min": 1.35753625631332, "n_valid": 2000, "hit_epoch_limit": true} |
| GPD reg. | {"xi": 0.1582150965475192, "converged": true} |

EQRN early stopping: smallest validation loss 1.35753625631332 in epoch 28 of 1000; final validation loss 1.36352050304413 (the package uses the network of the last epoch).

## 5. evgam: smooth xi(x) vs constant xi

| Version | fits | failed | with warning | median of min xi(x) | median of max xi(x) |
|---|---:|---:|---:|---:|---:|
| EGAM | 30 | 3 (10 %) | 21 (70 %) | -1.08 | 0.70 |
| EGAM (const xi) | 30 | 0 (0 %) | 0 (0 %) | 0.07 | 0.07 |

True xi(x) lies in (0.10, 0.33). Paired comparison over the replications in which both versions produced an estimate (smooth = a, constant = b):

| Level | compared | smooth better in | median RISE ratio smooth / const |
|---|---:|---:|---:|
| 0.9 | 27 | 19 % | 1.43 |
| 0.9684 | 27 | 11 % | 1.54 |
| 0.99 | 27 | 7 % | 2.01 |
| 0.9968 | 27 | 7 % | 2.22 |
| 0.999 | 27 | 4 % | 2.05 |
| 0.99968 | 27 | 4 % | 1.99 |
| 0.9999 | 27 | 7 % | 2.04 |

Ratio < 1 means the smooth version is better. Failed smooth fits are not in the comparison; count them as losses when judging the smooth version.

## Failed fits

- replication 5, EGAM: Some gradient non-finite
- replication 9, EGAM: Some gradient non-finite
- replication 10, EQRN: python/R error: R method 'eqrn' failed:
Fehler in if (abs(loss_log_train[e] - loss_log_train[e - 1]) < tol) { : 
  Fehlender Wert, wo TRUE/FALSE nötig ist
Ruft auf: fit_one -> EQRN_fit_restart -> fit_
- replication 17, EGAM: Some gradient non-finite

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).
- The paper ran one replication, so its numbers contain sampling noise: differences of about ±30 % at the most extreme levels are expected even for identical implementations. What should agree is the order of the methods and the rough size of the errors.
- Known differences to the paper: gbex boosts xi itself (paper: log xi); GRF not run.