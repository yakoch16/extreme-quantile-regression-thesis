# Simulation study: status 2026-12-08 22:23

Folder `/sfs/u/yakoch/bachelorarbeit-evt/results/tau090_rerun`. Error: RISE at the test points (lower is better), mean over the replications without failed fits. `failed` = number of failed fits. EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.


## RISE at tau = 0.99

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 2.93 | 2.46 | 1.93 | 1.73 | 1.76 | 1.77 | **1.72** | 1.80 | 2.72 | 2.00 | 1.76 | ERF |
| L4_n5000 | 100 | 2.09 | 1.45 | **0.86** | 0.92 | 0.94 | 0.97 | 0.88 | 1.03 | 1.54 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 1.68 | 1.41 | 1.32 | 1.11 | 1.12 | 0.94 | **0.77** | 1.11 | 0.99 | – | – | ERF |

## RISE at tau = 0.999

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 6.64 | 6.28 | 4.82 | **3.92** | 4.01 | 4.21 | 5.40 | 4.41 | 7.46 | 9.38 | 4.23 | GPD reg. |
| L4_n5000 | 100 | 4.43 | 3.51 | **1.71** | 1.92 | 1.96 | 2.14 | 2.31 | 2.60 | 3.95 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 3.77 | 3.53 | 3.26 | 2.53 | 2.53 | **2.12** | 7.02 | 2.77 | 3.35 | – | – | GBEX |

## RISE at tau = 0.9999

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 14.39 | 14.56 | 11.89 | **10.18** | 10.54 | 10.50 | 668.92 | 11.77 | 14.98 | 74.00 | 11.20 | GPD reg. |
| L4_n5000 | 100 | 8.65 | 7.58 | **3.57** | 3.99 | 4.20 | 4.57 | 6.20 | 6.70 | 7.46 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 7.72 | 7.78 | 6.91 | 5.12 | 5.20 | **4.55** | 16542.11 | 6.70 | 6.99 | – | – | GBEX |

## Failed fits

```
   setting    method  failed
base_n5000 EGAM s-xi      10
```

## Run times (seconds per replication, one worker)

```
method      EGAM  EGAM s-xi   EQRN  EQRN paper    ERF  Floor +  Floor x   GBEX  GPD reg.   QRF  Rel.-exc.  Semi-cond  Uncond  threshold
setting                                                                                                                                
base_n5000   4.0        7.0  552.0        32.0  129.0      0.0      0.0  725.0       0.0  54.0        0.0        0.0     0.0       42.0
L4_n5000     4.0        NaN  507.0         NaN  130.0      0.0      0.0  717.0       0.0  65.0        0.0        0.0     0.0       41.0
E3_n5000     4.0        NaN  444.0         NaN  124.0      0.0      0.0  702.0       0.0  42.0        0.0        0.0     0.0       43.0
```

Projected time of the FULL run: 300 replications of the 3 settings measured so far, with 25 workers: 4.9 h (mean time per replication x replications / workers; parallel workers are usually somewhat slower than one alone).