# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'paper'

Replications: 1. Training n = 5000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.8. Error: RISE (lower is better).

## 1. RISE: ours vs. paper

Each cell: **ours** / paper.

| Method | 0.8 | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncond | (not run) / 0.68 | (not run) / 1.08 | (not run) / 1.83 | (not run) / 2.84 | (not run) / 4.25 | (not run) / 6.24 | (not run) / 9.16 | (not run) / 13.59 |
| Semi-cond | (not run) / 0.00 | (not run) / 0.45 | (not run) / 1.18 | (not run) / 2.16 | (not run) / 3.56 | (not run) / 5.62 | (not run) / 8.66 | (not run) / 13.15 |
| GRF | (not run) / 0.51 | (not run) / 0.78 | (not run) / 1.35 | (not run) / 2.15 | (not run) / 3.68 | (not run) / 5.74 | (not run) / 8.56 | (not run) / 13.71 |
| EGAM | (not run) / 0.00 | (not run) / 0.21 | (not run) / 0.64 | (not run) / 1.79 | (not run) / 4.21 | (not run) / 9.07 | (not run) / 19.32 | (not run) / 42.64 |
| GBEX | **0.00** / 0.00 | **0.16** / 0.16 | **0.38** / 0.38 | **0.98** / 0.98 | **2.12** / 2.11 | **4.08** / 4.06 | **7.33** / 7.28 | **12.59** / 12.48 |
| EQRN | (not run) / 0.00 | (not run) / 0.13 | (not run) / 0.32 | (not run) / 0.61 | (not run) / 1.26 | (not run) / 2.57 | (not run) / 4.89 | (not run) / 8.74 |

## 2. Ranking at the most extreme levels

- tau = 0.999: ours GBEX; paper GBEX  -> same order
- tau = 0.9999: ours GBEX; paper GBEX  -> same order

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| GBEX | 17 s | 17 s | 28.6 min |
| **All methods** | **17 s** | 17 s | **28.6 min** |

So one setting with 50 / 100 / 200 replications takes about 14.3 min / 28.6 min / 57.3 min (n = 5000, tau0 = 0.8, variant 'paper').

Based on one replication only; tuning makes the time vary between replications.

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| GBEX | {"B": 544, "depth_sigma": 1, "depth_xi": 1, "q_feature": false, "gamma_positive": true, "tune": "none"} |

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).
- The paper ran one replication, so its numbers contain sampling noise: differences of about ±30 % at the most extreme levels are expected even for identical implementations. What should agree is the order of the methods and the rough size of the errors.
- Known differences to the paper: gbex boosts xi itself (paper: log xi); GRF not run.