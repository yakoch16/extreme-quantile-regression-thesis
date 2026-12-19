# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'paper'

Replications: 1. Training n = 5000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.8. Error: RISE (lower is better).

## 1. RISE: ours vs. paper

Each cell: **ours** / paper.

| Method | 0.8 | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncond | **0.67** / 0.68 | **1.07** / 1.08 | **1.86** / 1.83 | **2.88** / 2.84 | **4.24** / 4.25 | **6.17** / 6.24 | **9.12** / 9.16 | **13.76** / 13.59 |
| Semi-cond | **0.00** / 0.00 | **0.43** / 0.45 | **1.17** / 1.18 | **2.16** / 2.16 | **3.55** / 3.56 | **5.61** / 5.62 | **8.72** / 8.66 | **13.46** / 13.15 |
| GRF | (not run) / 0.51 | (not run) / 0.78 | (not run) / 1.35 | (not run) / 2.15 | (not run) / 3.68 | (not run) / 5.74 | (not run) / 8.56 | (not run) / 13.71 |
| EGAM | **0.00** / 0.00 | **0.14** / 0.21 | **0.43** / 0.64 | **0.94** / 1.79 | **1.98** / 4.21 | **3.89** / 9.07 | **7.11** / 19.32 | **12.21** / 42.64 |
| GBEX | **0.00** / 0.00 | **0.10** / 0.16 | **0.26** / 0.38 | **0.58** / 0.98 | **1.35** / 2.11 | **2.91** / 4.06 | **5.72** / 7.28 | **10.38** / 12.48 |
| EQRN | **0.00** / 0.00 | **0.15** / 0.13 | **0.44** / 0.32 | **0.82** / 0.61 | **1.54** / 1.26 | **3.01** / 2.57 | **5.71** / 4.89 | **10.26** / 8.74 |
| ERF | **0.00** | **0.26** | **0.67** | **1.26** | **2.18** | **3.68** | **6.14** | **10.17** |
| GPD reg. | **0.00** | **0.43** | **1.15** | **1.99** | **3.12** | **4.81** | **7.54** | **11.97** |

## 2. Ranking at the most extreme levels

- tau = 0.999: ours GBEX < EQRN < EGAM < Semi-cond < Uncond; paper EQRN < GBEX < Semi-cond < Uncond < EGAM  -> order differs
- tau = 0.9999: ours EQRN < GBEX < EGAM < Semi-cond < Uncond; paper EQRN < GBEX < Semi-cond < Uncond < EGAM  -> order differs

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| Uncond | 0 s | 0 s | 0 s |
| Semi-cond | 0 s | 0 s | 0 s |
| EGAM | 10 s | 10 s | 16.6 min |
| GBEX | 17 s | 17 s | 28.3 min |
| EQRN | 15 s | 15 s | 25.7 min |
| ERF | 12 s | 12 s | 19.8 min |
| GPD reg. | 0 s | 0 s | 0 s |
| **All methods** | **54 s** | 54 s | **1.5 h** |

So one setting with 50 / 100 / 200 replications takes about 45.2 min / 1.5 h / 3.0 h (n = 5000, tau0 = 0.8, variant 'paper').

Based on one replication only; tuning makes the time vary between replications.

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| Uncond | {"xi": 0.09879825691152506, "sigma": 1.70063579090783} |
| Semi-cond | {"xi": 0.14144155014993004, "sigma": 1.354670214065795} |
| EGAM | {} |
| GBEX | {"B": 544, "depth_sigma": 1, "depth_xi": 1} |
| EQRN | {"net_structure": "128-128-128", "L2_pen": 1e-05, "learning_rate": 0.0001, "epochs": 111, "valid_loss": 1.53159773349762, "n_exc_train": 1036, "best_epoch": 79, "valid_loss_min": 1.52947604656219, "n_valid": 2000} |
| ERF | {"min_node_size": 40, "lambda": 0.001, "cv_dev_kappa10": 412.67970060215, "cv_dev_kappa40": 410.755553636069, "cv_dev_kappa100": 411.235915144091} |
| GPD reg. | {"xi": 0.11133617636206049, "converged": true} |

EQRN early stopping: smallest validation loss 1.52947604656219 in epoch 79 of 111; final validation loss 1.53159773349762 (the package uses the network of the last epoch).

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).
- The paper ran one replication, so its numbers contain sampling noise: differences of about ±30 % at the most extreme levels are expected even for identical implementations. What should agree is the order of the methods and the rough size of the errors.
- Known differences to the paper: gbex boosts xi itself (paper: log xi); GRF not run.