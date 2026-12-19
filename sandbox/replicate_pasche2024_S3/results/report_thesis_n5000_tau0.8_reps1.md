# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'thesis'

Replications: 1. Training n = 5000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.8. Error: RISE (lower is better).

**Not comparable with the paper** (different variant, n or tau0): the paper's numbers are not shown. Use this run for the run times (section 3) and as a first look at our settings.

## 1. RISE

Each cell: **ours**.

| Method | 0.8 | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncond | **0.67** | **1.07** | **1.86** | **2.88** | **4.24** | **6.17** | **9.12** | **13.76** |
| Semi-cond | **0.00** | **0.43** | **1.17** | **2.16** | **3.55** | **5.61** | **8.72** | **13.46** |
| EGAM | **nan** | **nan** | **nan** | **nan** | **nan** | **nan** | **nan** | **nan** |
| GBEX | **0.00** | **0.33** | **0.83** | **1.45** | **2.44** | **4.13** | **6.96** | **11.57** |
| EQRN | **0.00** | **0.39** | **1.02** | **1.82** | **2.99** | **4.84** | **7.81** | **12.55** |
| ERF | **0.00** | **0.31** | **0.79** | **1.45** | **2.47** | **4.10** | **6.76** | **11.02** |
| GPD reg. | **0.00** | **0.43** | **1.14** | **1.98** | **3.16** | **4.97** | **7.92** | **12.66** |

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| Uncond | 0 s | 0 s | 0 s |
| Semi-cond | 0 s | 0 s | 0 s |
| EGAM | 2 s | 2 s | 3.6 min |
| GBEX | 4.0 min | 4.0 min | 6.7 h |
| EQRN | 11.0 min | 11.0 min | 18.3 h |
| ERF | 8 s | 8 s | 13.9 min |
| GPD reg. | 0 s | 0 s | 0 s |
| **All methods** | **15.2 min** | 15.2 min | **25.3 h** |

So one setting with 50 / 100 / 200 replications takes about 12.6 h / 25.3 h / 50.6 h (n = 5000, tau0 = 0.8, variant 'thesis').

Based on one replication only; tuning makes the time vary between replications.

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| Uncond | {"xi": 0.09879825691152506, "sigma": 1.70063579090783} |
| Semi-cond | {"xi": 0.14144155014993004, "sigma": 1.354670214065795} |
| EGAM | {} |
| GBEX | {"B": 237, "depth_sigma": 2, "depth_xi": 2} |
| EQRN | {"net_structure": "5-3-3", "L2_pen": 1e-05, "learning_rate": 0.0001, "epochs": 1000, "valid_loss": 1.53963029384613, "n_exc_train": 1036, "best_epoch": 1000, "valid_loss_min": 1.53963029384613, "n_valid": 2000} |
| ERF | {"min_node_size": 40, "lambda": 0.001, "cv_dev_kappa10": 293.785510734786, "cv_dev_kappa40": 292.783590967413, "cv_dev_kappa100": 293.455805772294} |
| GPD reg. | {"xi": 0.09903895827185238, "converged": true} |

EQRN early stopping: smallest validation loss 1.53963029384613 in epoch 1000 of 1000; final validation loss 1.53963029384613 (the package uses the network of the last epoch).

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).