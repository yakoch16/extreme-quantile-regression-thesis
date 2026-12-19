# Simulation study: status 2026-12-09 03:23

Folder `/sfs/u/yakoch/bachelorarbeit-evt/results/ablation_u_on`. Error: RISE at the test points (lower is better), mean over the replications without failed fits. `failed` = number of failed fits. EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.


## RISE at tau = 0.99

| setting | reps | GPD reg. | EGAM | GBEX | ERF | EQRN | best |
|---|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 50 | 1.71 | 1.70 | **1.68** | 1.73 | 1.75 | GBEX |
| step_p40_n2000 | 50 | 1.63 | 2.41 | 0.87 | **0.61** | 1.35 | ERF |
| pe2_n5000 | 50 | 5.62 | 5.40 | **5.32** | 5.54 | 5.65 | GBEX |
| L4_n1000 | 50 | 1.76 | 1.67 | 1.61 | **1.55** | 1.84 | ERF |
| L4_n5000 | 50 | 0.94 | 0.91 | 0.93 | **0.90** | 1.05 | ERF |
| E2_n5000 | 50 | 0.73 | **0.52** | 0.60 | 0.68 | 0.80 | EGAM |
| E3_n1000 | 50 | 1.40 | 1.47 | 1.30 | **1.19** | 1.52 | ERF |
| E3_n5000 | 50 | 1.10 | 1.06 | **0.76** | 0.77 | 0.94 | GBEX |
| shape_d02_n5000 | 50 | 1.25 | **0.76** | 0.91 | 1.41 | 1.32 | EGAM |

## RISE at tau = 0.999

| setting | reps | GPD reg. | EGAM | GBEX | ERF | EQRN | best |
|---|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 50 | 4.05 | 4.08 | **4.00** | 4.49 | 4.18 | GBEX |
| step_p40_n2000 | 50 | 3.50 | 5.64 | 2.09 | **1.86** | 3.43 | ERF |
| pe2_n5000 | 50 | 12.26 | **11.47** | 11.93 | 13.99 | 12.89 | EGAM |
| L4_n1000 | 50 | 3.47 | **3.35** | 3.36 | 3.75 | 4.15 | EGAM |
| L4_n5000 | 50 | 1.85 | **1.83** | 1.93 | 2.36 | 2.49 | EGAM |
| E2_n5000 | 50 | 1.62 | **1.23** | 1.40 | 2.03 | 2.08 | EGAM |
| E3_n1000 | 50 | 3.16 | 3.30 | **3.07** | 3.73 | 4.00 | GBEX |
| E3_n5000 | 50 | 2.43 | 2.35 | **1.72** | 2.34 | 2.38 | GBEX |
| shape_d02_n5000 | 50 | 5.08 | 4.40 | **3.80** | 5.87 | 5.16 | GBEX |

## RISE at tau = 0.9999

| setting | reps | GPD reg. | EGAM | GBEX | ERF | EQRN | best |
|---|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 50 | 10.93 | 11.25 | **10.13** | 12.01 | 10.81 | GBEX |
| step_p40_n2000 | 50 | 8.16 | 12.96 | **5.01** | 5.31 | 8.63 | GBEX |
| pe2_n5000 | 50 | 26.30 | **25.01** | 25.84 | 36.12 | 29.23 | EGAM |
| L4_n1000 | 50 | **6.78** | 7.08 | 6.90 | 9.45 | 9.62 | GPD reg. |
| L4_n5000 | 50 | 4.05 | 4.21 | **3.90** | 6.28 | 6.02 | GBEX |
| E2_n5000 | 50 | 3.81 | 3.73 | **3.16** | 5.78 | 5.29 | GBEX |
| E3_n1000 | 50 | **6.69** | 7.12 | 6.77 | 14.37 | 10.39 | GPD reg. |
| E3_n5000 | 50 | 4.94 | 4.99 | **3.64** | 6.69 | 5.89 | GBEX |
| shape_d02_n5000 | 50 | 18.08 | 17.92 | **14.14** | 21.18 | 17.66 | GBEX |

## Run times (seconds per replication, one worker)

```
method           EGAM    EQRN    ERF  Floor +  Floor x    GBEX  GPD reg.  threshold
setting                                                                            
base_n5000        5.0  1800.0  164.0      0.0      0.0  1494.0       0.0       46.0
step_p40_n2000   21.0   349.0  114.0      0.0      0.0  1269.0       0.0       36.0
pe2_n5000         6.0  2061.0  165.0      0.0      0.0  1499.0       0.0       46.0
L4_n1000          4.0   321.0   40.0      0.0      0.0   623.0       0.0       13.0
L4_n5000          5.0  1805.0  167.0      0.0      0.0  1487.0       0.0       45.0
E2_n5000          5.0  1314.0  153.0      0.0      0.0  1463.0       0.0       46.0
E3_n1000          4.0   274.0   39.0      0.0      0.0   600.0       0.0       13.0
E3_n5000          5.0  1757.0  157.0      0.0      0.0  1433.0       0.0       46.0
shape_d02_n5000   5.0  1414.0  156.0      0.0      0.0  1498.0       0.0       46.0
```

Projected time of the FULL run: 900 replications of the 9 settings measured so far, with 22 workers: 30.3 h (mean time per replication x replications / workers; parallel workers are usually somewhat slower than one alone).