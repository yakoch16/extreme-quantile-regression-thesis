# Pasche & Engelke (2024), Suppl. S.3, Model 1 - variant 'thesis'

Replications: 1. Training n = 2000, separate validation n = 2000, 5000 Halton test points, tau0 = 0.9. Error: RISE (lower is better).

**Not comparable with the paper** (different variant, n or tau0): the paper's numbers are not shown. Use this run for the run times (section 3) and as a first look at our settings.

## 1. RISE

Each cell: **ours**.

| Method | 0.9 | 0.9684 | 0.99 | 0.9968 | 0.999 | 0.99968 | 0.9999 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uncond | **1.07** | **1.85** | **3.06** | **4.91** | **7.62** | **11.48** | **16.91** |
| Semi-cond | **0.00** | **0.77** | **1.80** | **3.61** | **6.77** | **12.10** | **20.77** |
| EGAM | **0.00** | **0.86** | **2.70** | **8.16** | **25.64** | **86.02** | **310.48** |
| GBEX | **0.00** | **0.69** | **1.54** | **2.96** | **5.46** | **9.63** | **16.40** |
| EQRN | **0.00** | **0.75** | **1.56** | **2.76** | **4.81** | **8.42** | **14.59** |
| ERF | **0.00** | **0.68** | **1.58** | **3.23** | **6.22** | **11.33** | **19.75** |
| GPD reg. | **0.00** | **0.88** | **1.97** | **3.44** | **5.44** | **8.18** | **11.96** |

## 3. Run times

Wall-clock time per fit, including R start-up and tuning. Projection = mean time per replication x number of replications, run one after the other on this computer.

| Method | mean per replication | max | 100 replications |
|---|---:|---:|---:|
| Uncond | 0 s | 0 s | 0 s |
| Semi-cond | 0 s | 0 s | 0 s |
| EGAM | 2 s | 2 s | 3.7 min |
| GBEX | 78 s | 78 s | 2.2 h |
| EQRN | 2.3 min | 2.3 min | 3.8 h |
| ERF | 4 s | 4 s | 6.5 min |
| GPD reg. | 0 s | 0 s | 0 s |
| **All methods** | **3.7 min** | 3.7 min | **6.2 h** |

So one setting with 50 / 100 / 200 replications takes about 3.1 h / 6.2 h / 12.3 h (n = 2000, tau0 = 0.9, variant 'thesis').

Based on one replication only; tuning makes the time vary between replications.

## 4. Tuning and diagnostics (last replication)

| Method | info |
|---|---|
| Uncond | {"xi": 0.24050067716834528, "sigma": 1.7133813985515194} |
| Semi-cond | {"xi": 0.35849835833498744, "sigma": 1.2041114855721065} |
| EGAM | {} |
| GBEX | {"B": 61, "depth_sigma": 1, "depth_xi": 1} |
| EQRN | {"net_structure": "10-10-10", "L2_pen": 1e-05, "learning_rate": 0.001, "epochs": 123, "valid_loss": 1.53625774383545, "n_exc_train": 196, "best_epoch": 93, "valid_loss_min": 1.53547632694244, "n_valid": 2000} |
| ERF | {"min_node_size": 100, "lambda": 0.001, "cv_dev_kappa10": 62.3503519958084, "cv_dev_kappa40": 61.300413507151, "cv_dev_kappa100": 61.1337799667246} |
| GPD reg. | {"xi": 0.252614744575353, "converged": true} |

EQRN early stopping: smallest validation loss 1.53547632694244 in epoch 93 of 123; final validation loss 1.53625774383545 (the package uses the network of the last epoch).

## How to read this

- At level tau0 every method except Uncond must have RISE exactly 0 (they all get the true threshold, and Q_x(tau0) is that threshold).