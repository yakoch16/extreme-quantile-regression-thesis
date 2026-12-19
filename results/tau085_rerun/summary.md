# Simulation study: status 2026-12-08 23:59

Folder `/sfs/u/yakoch/bachelorarbeit-evt/results/tau085_rerun`. Error: RISE at the test points (lower is better), mean over the replications without failed fits. `failed` = number of failed fits. EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.


## RISE at tau = 0.99

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 2.94 | 2.56 | 1.92 | **1.64** | 1.66 | 1.66 | 1.66 | 1.71 | 2.72 | 1.97 | 1.70 | GPD reg. |
| L4_n5000 | 100 | 2.09 | 1.59 | 0.89 | 0.91 | 0.90 | 0.94 | **0.88** | 1.01 | 1.54 | – | – | ERF |
| E3_n5000 | 100 | 1.69 | 1.48 | 1.60 | 1.10 | 1.08 | 0.82 | **0.75** | 1.02 | 0.99 | – | – | ERF |

## RISE at tau = 0.999

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 6.55 | 6.26 | 4.80 | **3.89** | 3.96 | 4.01 | 4.43 | 4.16 | 7.46 | 8.40 | 4.16 | GPD reg. |
| L4_n5000 | 100 | 4.42 | 3.68 | **1.77** | 1.83 | 1.84 | 2.00 | 2.28 | 2.46 | 3.95 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 3.65 | 3.61 | 4.14 | 2.48 | 2.41 | **1.89** | 2.36 | 2.56 | 3.35 | – | – | GBEX |

## RISE at tau = 0.9999

| setting | reps | Uncond | Semi-cond | Rel.-exc. | GPD reg. | EGAM | GBEX | ERF | EQRN | QRF | EGAM s-xi | EQRN paper | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base_n5000 | 100 | 14.05 | 14.04 | 11.92 | 10.60 | 10.91 | **10.12** | 12.12 | 10.92 | 14.98 | 58.24 | 10.93 | GBEX |
| L4_n5000 | 100 | 8.52 | 7.57 | **3.76** | 3.86 | 4.04 | 4.15 | 6.00 | 6.17 | 7.46 | – | – | Rel.-exc. |
| E3_n5000 | 100 | 7.03 | 7.73 | 9.12 | 4.95 | 4.94 | **4.09** | 7.11 | 6.20 | 6.99 | – | – | GBEX |

## Failed fits

```
   setting    method  failed
base_n5000 EGAM s-xi       3
```

## Run times (seconds per replication, one worker)

```
method      EGAM  EGAM s-xi   EQRN  EQRN paper    ERF  Floor +  Floor x   GBEX  GPD reg.   QRF  Rel.-exc.  Semi-cond  Uncond  threshold
setting                                                                                                                                
base_n5000   3.0        7.0  852.0        50.0  126.0      0.0      0.0  890.0       0.0  52.0        0.0        0.0     0.0       38.0
L4_n5000     4.0        NaN  868.0         NaN  128.0      0.0      0.0  887.0       0.0  62.0        0.0        0.0     0.0       37.0
E3_n5000     3.0        NaN  769.0         NaN  121.0      0.0      0.0  840.0       0.0  40.0        0.0        0.0     0.0       38.0
```

Projected time of the FULL run: 300 replications of the 3 settings measured so far, with 25 workers: 6.5 h (mean time per replication x replications / workers; parallel workers are usually somewhat slower than one alone).