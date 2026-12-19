# Simulation study: status 2026-12-08 21:10

Folder `/sfs/u/yakoch/bachelorarbeit-evt/results/tau095_rerun`. Error: RISE at the test points (lower is better), mean over the replications without failed fits. `failed` = number of failed fits. EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.


## RISE at tau = 0.99

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 2.91 | 2.40 | 2.10 | 2.13 | 2.17 | 2.09 | **2.00** | 2.10 | 2.72 | 2.14 | 2.06 | ERF |
| L4_n5000 | 100 | 2.09 | 1.28 | **0.98** | 1.11 | 1.14 | 1.08 | 0.98 | 1.14 | 1.54 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 1.67 | 1.27 | 1.16 | 1.15 | 1.18 | 1.09 | **0.90** | 1.14 | 0.99 | – | – | ERF |

## RISE at tau = 0.999

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 6.75 | 6.28 | 5.08 | **4.66** | 4.75 | 4.94 | 5.66 | 4.86 | 7.46 | 9.88 | 4.68 | GPD reg. |
| L4_n5000 | 100 | 4.44 | 3.29 | **1.95** | 2.45 | 2.53 | 2.47 | 2.44 | 2.81 | 3.95 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 3.87 | 3.30 | 2.75 | 2.69 | 2.75 | **2.58** | 89.21 | 2.79 | 3.35 | – | – | GBEX |

## RISE at tau = 0.9999

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 15.22 | 15.13 | 12.40 | **10.74** | 11.13 | 11.85 | 376.31 | 12.24 | 14.98 | 128.56 | 11.91 | GPD reg. |
| L4_n5000 | 100 | 8.80 | 7.49 | **3.97** | 5.01 | 5.27 | 5.49 | 9.77 | 7.14 | 7.46 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 8.59 | 7.62 | 5.86 | **5.68** | 5.86 | 5.80 | 4877953.43 | 6.86 | 6.99 | – | – | GPD reg. |

## Failed fits

```
   setting    method  failed
base_n5000 EGAM s-xi      15
```

## Run times (seconds per replication, one worker)

```
method      EGAM  EGAM s-xi   EQRN  EQRN paper    ERF  Floor +  Floor x   GBEX  GPD reg.   QRF  Rel.-exc.  Semi-cond  Uncond  threshold
setting                                                                                                                                
base_n5000   4.0        7.0  353.0        21.0  132.0      0.0      0.0  579.0       0.0  57.0        0.0        0.0     0.0       48.0
L4_n5000     4.0        NaN  277.0         NaN  133.0      0.0      0.0  578.0       0.0  68.0        0.0        0.0     0.0       49.0
E3_n5000     4.0        NaN  263.0         NaN  128.0      0.0      0.0  567.0       0.0  44.0        0.0        0.0     0.0       49.0
```

Projected time of the FULL run: 300 replications of the 3 settings measured so far, with 25 workers: 3.7 h (mean time per replication x replications / workers; parallel workers are usually somewhat slower than one alone).