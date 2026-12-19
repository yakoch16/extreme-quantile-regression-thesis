# Rough and radial tails (block 6)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| R1_n1000 | **ERF** 0.142 | **ERF** 0.196 | **GBEX** 0.280 (ERF?) |
| R2_n1000 | **GBEX** 0.315 (ERF=) | **Uncond** 0.363 (EGAM=) | **Uncond** 0.361 (QRF?) |
| R1_n5000 | **ERF** 0.086 | **GBEX** 0.100 | **GBEX** 0.124 |
| R2_n5000 | **ERF** 0.242 | **ERF** 0.318 | **Uncond** 0.341 |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 1.99 | 1.59 | 1.19 |
| Semi-cond | 1.9 | 1.72 | 1.46 |
| Rel.-exc. | 2.28 | 2.45 | 2.55 |
| GPD reg. | 1.43 | 1.26 | 1.19 |
| EGAM | 1.35 | 1.24 | 1.18 |
| GBEX | 1.09 | 1.05 | 1.03 |
| ERF | 1 | 1.06 | 1.2 |
| EQRN | 1.53 | 1.43 | 1.42 |
| QRF | 1.19 | 1.36 | 1.26 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.37 | 1.57 | 1.21 |
| Semi-cond | 2.16 | 1.69 | 1.52 |
| Rel.-exc. | 3.1 | 3.16 | 3.68 |
| GPD reg. | 1.54 | 1.22 | 1.22 |
| EGAM | 1.46 | 1.2 | 1.2 |
| GBEX | 1.1 | 1.01 | 1.01 |
| ERF | 1 | 1.05 | 1.25 |
| EQRN | 1.65 | 1.37 | 1.38 |
| QRF | 1.42 | 1.34 | 1.28 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.37 | 1.57 | 1.21 |
| Semi-cond | 2.16 | 1.69 | 1.52 |
| GPD reg. | 1.54 | 1.22 | 1.22 |
| EGAM | 1.46 | 1.2 | 1.2 |
| GBEX | 1.1 | 1.01 | 1.01 |
| ERF | 1 | 1.05 | 1.25 |
| EQRN | 1.65 | 1.37 | 1.38 |
| QRF | 1.42 | 1.34 | 1.28 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| R1_n1000 | ERF 0.110 (next: GBEX 0.147) | ERF 0.198 (next: GBEX 0.207) | GBEX 0.272 (next: GPD reg. 0.301) |
| R2_n1000 | GBEX 0.292 (next: ERF 0.296) | EGAM 0.363 (next: Uncond 0.363) | Uncond 0.361 (next: QRF 0.383) |
| R1_n5000 | ERF 0.067 (next: GBEX 0.074) | GBEX 0.093 (next: ERF 0.122) | GBEX 0.119 (next: ERF 0.173) |
| R2_n5000 | ERF 0.236 (next: QRF 0.249) | ERF 0.322 (next: GBEX 0.324) | Uncond 0.341 (next: GBEX 0.347) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| R2_n1000 | 0.99 | GBEX | ERF | tie |
| R2_n5000 | 0.9999 | Uncond | GBEX | worse |

## Failed fits

none

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 1.09 | 1.01 | 1 |
| EQRN | 1.09 | 1.03 | 1.01 |
| ERF | 1.18 | 0.996 | 0.956 |
| GBEX | 1.14 | 1.05 | 1.03 |
| GPD reg. | 1.07 | 1.01 | 0.992 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 0.88 | 0.778 | 0.707 |
| Semi-cond | 1.05 | 1.01 | 0.981 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.0148 | 0.0491 | 0.0547 | 0.405 | 0.157 | 0.452 | 0.448 | 0.404 | 0.0512 |
| Rel.-exc. | 0.0148 | 0.463 | 0.471 | 0.521 | 0.625 | 1.08 | 0.744 | 1.19 | 0.0536 |
| GPD reg. | 0.0148 | 0.0826 | 0.0815 | 0.356 | 0.244 | 0.363 | 0.359 | 0.79 | 0.0545 |
| EGAM | 0.0148 | 0.0939 | 0.0947 | 0.368 | 0.303 | 0.362 | 0.365 | 0.902 | 0.0589 |
| GBEX | 0.0148 | 0.108 | 0.109 | 0.26 | 0.177 | 0.309 | 0.319 | 0.858 | 0.057 |
| ERF | 0.0148 | 0.167 | 0.169 | 0.232 | 0.253 | 0.342 | 0.328 | 1.1 | 0.0897 |
| EQRN | 0.0148 | 0.164 | 0.17 | 0.378 | 0.39 | 0.422 | 0.43 | 1.18 | 0.1 |

Per setting and level: budget.csv in the output folder.
