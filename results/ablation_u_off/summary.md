# Simulation study: status 2026-12-09 03:27

Folder `/sfs/u/yakoch/bachelorarbeit-evt/results/ablation_u_off`. Error: RISE at the test points (lower is better), mean over the replications without failed fits. `failed` = number of failed fits. EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.


## RISE at tau = 0.99

| setting | reps | GPD reg. | EGAM | GBEX | ERF | EQRN | best |
|---|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 50 | 2.54 | 2.33 | 1.82 | 1.92 | **1.63** | EQRN |
| step_p40_n2000 | 50 | 1.73 | 2.39 | 0.87 | **0.63** | 1.52 | ERF |
| pe2_n5000 | 50 | 7.71 | 7.47 | 6.39 | **6.06** | 7.67 | ERF |
| L4_n1000 | 50 | 2.02 | 1.76 | 1.64 | **1.59** | 1.96 | ERF |
| L4_n5000 | 50 | 1.67 | 1.33 | 0.94 | **0.85** | 1.26 | ERF |
| E2_n5000 | 50 | 0.72 | **0.50** | 0.60 | 0.65 | 0.78 | EGAM |
| E3_n1000 | 50 | 1.39 | 1.46 | 1.31 | **1.13** | 1.47 | ERF |
| E3_n5000 | 50 | 1.10 | 1.06 | 0.75 | **0.69** | 0.96 | ERF |
| shape_d02_n5000 | 50 | 1.25 | **0.75** | 0.90 | 1.40 | 1.30 | EGAM |

## RISE at tau = 0.999

| setting | reps | GPD reg. | EGAM | GBEX | ERF | EQRN | best |
|---|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 50 | 5.48 | 5.17 | **4.24** | 4.98 | 4.29 | GBEX |
| step_p40_n2000 | 50 | 3.69 | 5.61 | 2.10 | **1.88** | 3.69 | ERF |
| pe2_n5000 | 50 | 17.44 | 16.65 | **14.23** | 17.05 | 18.20 | GBEX |
| L4_n1000 | 50 | 4.16 | 3.58 | **3.42** | 3.82 | 4.37 | GBEX |
| L4_n5000 | 50 | 3.63 | 2.74 | **1.95** | 2.44 | 2.90 | GBEX |
| E2_n5000 | 50 | 1.60 | **1.21** | 1.39 | 1.90 | 2.01 | EGAM |
| E3_n1000 | 50 | 3.13 | 3.27 | **3.09** | 3.36 | 3.62 | GBEX |
| E3_n5000 | 50 | 2.43 | 2.34 | **1.70** | 2.08 | 2.40 | GBEX |
| shape_d02_n5000 | 50 | 5.07 | 4.40 | **3.75** | 5.85 | 5.12 | GBEX |

## RISE at tau = 0.9999

| setting | reps | GPD reg. | EGAM | GBEX | ERF | EQRN | best |
|---|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 50 | 11.90 | 11.95 | **10.44** | 13.06 | 11.45 | GBEX |
| step_p40_n2000 | 50 | 8.23 | 12.78 | **5.08** | 5.39 | 8.75 | GBEX |
| pe2_n5000 | 50 | 35.89 | 34.14 | **29.86** | 57.62 | 41.26 | GBEX |
| L4_n1000 | 50 | 8.01 | 7.46 | **6.99** | 9.65 | 9.78 | GBEX |
| L4_n5000 | 50 | 6.95 | 5.42 | **3.99** | 6.75 | 6.61 | GBEX |
| E2_n5000 | 50 | 3.78 | 3.69 | **3.14** | 5.06 | 5.10 | GBEX |
| E3_n1000 | 50 | **6.60** | 7.04 | 6.81 | 10.06 | 8.57 | GPD reg. |
| E3_n5000 | 50 | 4.91 | 4.97 | **3.59** | 6.00 | 5.81 | GBEX |
| shape_d02_n5000 | 50 | 18.06 | 17.91 | **13.96** | 21.54 | 17.68 | GBEX |

## Run times (seconds per replication, one worker)

```
method           EGAM    EQRN    ERF  Floor +  Floor x    GBEX  GPD reg.  threshold
setting                                                                            
base_n5000        6.0  2059.0  162.0      0.0      0.0  1567.0       0.0       47.0
step_p40_n2000   22.0   323.0  118.0      0.0      0.0  1326.0       0.0       37.0
pe2_n5000         6.0  1847.0  162.0      0.0      0.0  1560.0       0.0       47.0
L4_n1000          4.0   246.0   39.0      0.0      0.0   652.0       0.0       13.0
L4_n5000          6.0  1589.0  155.0      0.0      0.0  1570.0       0.0       46.0
E2_n5000          6.0  1404.0  143.0      0.0      0.0  1535.0       0.0       47.0
E3_n1000          4.0   296.0   37.0      0.0      0.0   645.0       0.0       13.0
E3_n5000          6.0  1793.0  147.0      0.0      0.0  1506.0       0.0       47.0
shape_d02_n5000   6.0  1563.0  146.0      0.0      0.0  1575.0       0.0       48.0
```

Projected time of the FULL run: 900 replications of the 9 settings measured so far, with 22 workers: 31.0 h (mean time per replication x replications / workers; parallel workers are usually somewhat slower than one alone).