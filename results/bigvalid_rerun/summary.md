# Simulation study: status 2026-12-08 20:51

Folder `/sfs/u/yakoch/bachelorarbeit-evt/results/bigvalid_rerun`. Error: RISE at the test points (lower is better), mean over the replications without failed fits. `failed` = number of failed fits. EGAM s-xi and EQRN paper are reference methods (block 1 only), not candidates for `best`.


## RISE at tau = 0.99

| setting | reps | GBEX | EQRN | best |
|---|---:|---:|---:|---|
| L4_n1000 | 100 | **1.61** | 1.84 | GBEX |
| E3_n1000 | 100 | **1.31** | 1.51 | GBEX |

## RISE at tau = 0.999

| setting | reps | GBEX | EQRN | best |
|---|---:|---:|---:|---|
| L4_n1000 | 100 | **3.42** | 4.23 | GBEX |
| E3_n1000 | 100 | **3.07** | 3.82 | GBEX |

## RISE at tau = 0.9999

| setting | reps | GBEX | EQRN | best |
|---|---:|---:|---:|---|
| L4_n1000 | 100 | **7.11** | 10.11 | GBEX |
| E3_n1000 | 100 | **6.70** | 9.44 | GBEX |

## Run times (seconds per replication, one worker)

```
method     EQRN  Floor +  Floor x   GBEX  threshold
setting                                            
L4_n1000  371.0      0.0      0.0  803.0       37.0
E3_n1000  345.0      0.0      0.0  777.0       37.0
```

Projected time of the FULL run: 200 replications of the 2 settings measured so far, with 20 workers: 3.3 h (mean time per replication x replications / workers; parallel workers are usually somewhat slower than one alone).