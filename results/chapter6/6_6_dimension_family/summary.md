# Dimension and tail family (block 4, around E3, n = 5000)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| E3_n5000 | **GBEX** 0.141 | **GBEX** 0.176 | **GBEX** 0.198 |
| dim_p30_n5000 | **GBEX** 0.153 | **GBEX** 0.188 | **GBEX** 0.211 |
| dim_p100_n5000 | **QRF** 0.165 | **GBEX** 0.206 | **GBEX** 0.217 |
| dim_d6_n5000 | **GBEX** 0.161 | **GBEX** 0.181 | **GBEX** 0.199 |
| tail_frechet_n5000 | **GBEX** 0.126 | **GBEX** 0.213 (EGAM?, EQRN?) | **EGAM** 0.286 (Uncond?) |
| tail_normal_n5000 | **GBEX** 0.104 | **GBEX** 0.149 | **EQRN** 0.195 (GBEX?, QRF?) |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.46 | 2.19 | 1.92 |
| Semi-cond | 2.06 | 2.31 | 2.35 |
| Rel.-exc. | 2.39 | 3.08 | 3.71 |
| GPD reg. | 1.56 | 1.42 | 1.29 |
| EGAM | 1.47 | 1.32 | 1.23 |
| GBEX | 1 | 1 | 1 |
| ERF | 1.12 | 1.27 | 1.43 |
| EQRN | 1.27 | 1.25 | 1.48 |
| QRF | 1.12 | 1.46 | 1.57 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.86 | 2.45 | 1.99 |
| Semi-cond | 2.26 | 2.42 | 2.45 |
| Rel.-exc. | 3.31 | 4.41 | 5.68 |
| GPD reg. | 1.65 | 1.47 | 1.36 |
| EGAM | 1.56 | 1.38 | 1.27 |
| GBEX | 1 | 1 | 1 |
| ERF | 1.14 | 1.33 | 1.54 |
| EQRN | 1.38 | 1.34 | 1.57 |
| QRF | 1.34 | 1.62 | 1.65 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.86 | 2.45 | 1.99 |
| Semi-cond | 2.26 | 2.42 | 2.45 |
| GPD reg. | 1.65 | 1.47 | 1.36 |
| EGAM | 1.56 | 1.38 | 1.27 |
| GBEX | 1 | 1 | 1 |
| ERF | 1.14 | 1.33 | 1.54 |
| EQRN | 1.38 | 1.34 | 1.57 |
| QRF | 1.34 | 1.62 | 1.65 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| E3_n5000 | GBEX 0.125 (next: ERF 0.135) | GBEX 0.165 (next: EQRN 0.219) | GBEX 0.186 (next: EGAM 0.241) |
| dim_p30_n5000 | GBEX 0.135 (next: ERF 0.140) | GBEX 0.176 (next: ERF 0.218) | GBEX 0.199 (next: GPD reg. 0.269) |
| dim_p100_n5000 | GBEX 0.147 (next: QRF 0.165) | GBEX 0.190 (next: ERF 0.246) | GBEX 0.210 (next: ERF 0.294) |
| dim_d6_n5000 | GBEX 0.126 (next: ERF 0.136) | GBEX 0.168 (next: ERF 0.223) | GBEX 0.195 (next: EGAM 0.241) |
| tail_frechet_n5000 | GBEX 0.093 (next: EQRN 0.119) | GBEX 0.173 (next: EGAM 0.201) | EGAM 0.262 (next: GBEX 0.282) |
| tail_normal_n5000 | GBEX 0.087 (next: ERF 0.105) | GBEX 0.137 (next: EQRN 0.160) | GBEX 0.188 (next: EQRN 0.189) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| dim_d6_n5000 | 0.99 | GBEX | ERF | worse |
| dim_p30_n5000 | 0.99 | GBEX | ERF | worse |
| tail_normal_n5000 | 0.9999 | EQRN | GBEX | inconclusive |

## Failed fits

none

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 1.08 | 1.03 | 1.01 |
| EQRN | 1.11 | 1.03 | 1.01 |
| ERF | 1.19 | 1.04 | 1.01 |
| GBEX | 1.21 | 1.08 | 1.06 |
| GPD reg. | 1.09 | 1.03 | 1.01 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 0.851 | 0.762 | 0.694 |
| Semi-cond | 1.1 | 1.04 | 1.03 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.016 | 0.0316 | 0.0474 | 0.338 | 0.163 | 0.483 | 0.492 | 0.479 | 0.0314 |
| Rel.-exc. | 0.016 | 0.411 | 0.423 | 0.46 | 0.819 | 1.13 | 0.755 | 1.76 | 0.0351 |
| GPD reg. | 0.016 | 0.0686 | 0.0704 | 0.295 | 0.15 | 0.28 | 0.291 | 0.589 | 0.0333 |
| EGAM | 0.016 | 0.0789 | 0.0731 | 0.288 | 0.173 | 0.252 | 0.262 | 0.599 | 0.0347 |
| GBEX | 0.016 | 0.0968 | 0.0981 | 0.164 | 0.112 | 0.197 | 0.205 | 0.668 | 0.0417 |
| ERF | 0.016 | 0.177 | 0.18 | 0.18 | 0.256 | 0.299 | 0.29 | 1.4 | 0.0781 |
| EQRN | 0.016 | 0.203 | 0.206 | 0.264 | 0.335 | 0.306 | 0.316 | 1.16 | 0.0899 |

Per setting and level: budget.csv in the output folder.
