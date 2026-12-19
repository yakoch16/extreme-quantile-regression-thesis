# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'paper'

Replications: 1. Training n = 5000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.8. Error: RISE (lower is better).

## 1. RISE: ours vs. paper

Each cell: **ours** / paper.

| Method | 0.8 | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncond | (not run) / 0.68 | (not run) / 1.08 | (not run) / 1.83 | (not run) / 2.84 | (not run) / 4.25 | (not run) / 6.24 | (not run) / 9.16 | (not run) / 13.59 |
| Semi-cond | **0.00** / 0.00 | **0.45** / 0.45 | **1.18** / 1.18 | **2.15** / 2.16 | **3.56** / 3.56 | **5.62** / 5.62 | **8.66** / 8.66 | **13.15** / 13.15 |
| GRF | (not run) / 0.51 | (not run) / 0.78 | (not run) / 1.35 | (not run) / 2.15 | (not run) / 3.68 | (not run) / 5.74 | (not run) / 8.56 | (not run) / 13.71 |
| EGAM | (not run) / 0.00 | (not run) / 0.21 | (not run) / 0.64 | (not run) / 1.79 | (not run) / 4.21 | (not run) / 9.07 | (not run) / 19.32 | (not run) / 42.64 |
| GBEX | **0.00** / 0.00 | **0.15** / 0.16 | **0.37** / 0.38 | **0.82** / 0.98 | **1.66** / 2.11 | **3.15** / 4.06 | **5.69** / 7.28 | **9.87** / 12.48 |
| EQRN | **0.00** / 0.00 | **0.14** / 0.13 | **0.32** / 0.32 | **0.64** / 0.61 | **1.37** / 1.26 | **2.86** / 2.57 | **5.49** / 4.89 | **9.83** / 8.74 |

## 2. Ranking at the most extreme levels

- tau = 0.999: ours EQRN < GBEX < Semi-cond; paper EQRN < GBEX < Semi-cond  -> same order
- tau = 0.9999: ours EQRN < GBEX < Semi-cond; paper EQRN < GBEX < Semi-cond  -> same order

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| Semi-cond | 0 s | 0 s | 0 s |
| GBEX | 18 s | 18 s | 30.2 min |
| EQRN | 4 s | 4 s | 6.8 min |
| **All methods** | **22 s** | 22 s | **37.0 min** |

So one setting with 50 / 100 / 200 replications takes about 18.5 min / 37.0 min / 74.0 min (n = 5000, tau0 = 0.8, variant 'paper').

Based on one replication only; tuning makes the time vary between replications.

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| Semi-cond | {"xi": 0.19250159730727112, "sigma": 1.2368509946420072} |
| GBEX | {"B": 544, "depth_sigma": 1, "depth_xi": 1, "q_feature": false, "gamma_positive": false, "tune": "none"} |
| EQRN | {"net_structure": "128-128-128", "L2_pen": 1e-05, "learning_rate": 0.0001, "epochs": 39, "valid_loss": 1.41283446550369, "n_exc_train": 1016, "best_epoch": 19, "valid_loss_min": 1.40952306985855, "n_valid": 2000, "hit_epoch_limit": false} |

EQRN early stopping: smallest validation loss 1.40952306985855 in epoch 19 of 39; final validation loss 1.41283446550369 (the package uses the network of the last epoch).

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).
- The paper ran one replication, so its numbers contain sampling noise: differences of about ±30 % at the most extreme levels are expected even for identical implementations. What should agree is the order of the methods and the rough size of the errors.
- Known differences to the paper: gbex boosts xi itself (paper: log xi); GRF not run.