# Varying shape (block 7)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| E2_n1000 | **GBEX** 0.189 (GPD reg.?, EGAM?) | **GBEX** 0.226 (GPD reg.?) | **GBEX** 0.274 |
| shape_d01_n1000 | **EGAM** 0.207 | **GPD reg.** 0.283 (EGAM=) | **GPD reg.** 0.387 |
| shape_d02_n1000 | **EGAM** 0.252 | **EGAM** 0.393 | **EGAM** 0.557 |
| E2_n5000 | **EGAM** 0.092 | **EGAM** 0.111 | **GBEX** 0.169 |
| shape_d01_n5000 | **EGAM** 0.107 | **EGAM** 0.180 | **EGAM** 0.287 (GBEX?) |
| shape_d02_n5000 | **EGAM** 0.131 | **GBEX** 0.262 | **GBEX** 0.393 |
| ncurve_E2_n10000 | **EGAM** 0.066 | **EGAM** 0.080 | **GBEX** 0.139 |
| shape_d01_n10000 | **EGAM** 0.083 | **EGAM** 0.161 (GBEX=) | **GBEX** 0.243 |
| shape_d02_n10000 | **EGAM** 0.112 | **GBEX** 0.199 | **GBEX** 0.298 |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 3.71 | 3.18 | 2.44 |
| Semi-cond | 3.26 | 3.21 | 2.65 |
| Rel.-exc. | 3.93 | 4.28 | 4.62 |
| GPD reg. | 1.57 | 1.41 | 1.19 |
| EGAM | 1 | 1 | 1.19 |
| GBEX | 1.14 | 1.13 | 1 |
| ERF | 1.74 | 1.87 | 1.74 |
| EQRN | 1.71 | 1.49 | 1.38 |
| QRF | 1.91 | 2.43 | 1.99 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 4.07 | 3.22 | 2.46 |
| Semi-cond | 3.53 | 3.18 | 2.84 |
| Rel.-exc. | 5.05 | 5.29 | 5.86 |
| GPD reg. | 1.69 | 1.4 | 1.23 |
| EGAM | 1 | 1 | 1.19 |
| GBEX | 1.14 | 1.11 | 1 |
| ERF | 1.81 | 1.86 | 1.73 |
| EQRN | 1.85 | 1.49 | 1.39 |
| QRF | 2.15 | 2.46 | 1.98 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 4.07 | 3.22 | 2.46 |
| Semi-cond | 3.53 | 3.18 | 2.84 |
| GPD reg. | 1.69 | 1.4 | 1.23 |
| EGAM | 1 | 1 | 1.19 |
| GBEX | 1.14 | 1.11 | 1 |
| ERF | 1.81 | 1.86 | 1.73 |
| EQRN | 1.85 | 1.49 | 1.39 |
| QRF | 2.15 | 2.46 | 1.98 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| E2_n1000 | GBEX 0.169 (next: ERF 0.175) | GBEX 0.221 (next: GPD reg. 0.226) | GBEX 0.271 (next: GPD reg. 0.303) |
| shape_d01_n1000 | EGAM 0.198 (next: GPD reg. 0.201) | GPD reg. 0.281 (next: EGAM 0.288) | GPD reg. 0.384 (next: EGAM 0.407) |
| shape_d02_n1000 | EGAM 0.229 (next: GBEX 0.253) | EGAM 0.382 (next: GPD reg. 0.452) | EGAM 0.552 (next: GPD reg. 0.679) |
| E2_n5000 | EGAM 0.079 (next: GBEX 0.104) | EGAM 0.110 (next: GBEX 0.137) | GBEX 0.170 (next: GPD reg. 0.188) |
| shape_d01_n5000 | EGAM 0.095 (next: GBEX 0.119) | EGAM 0.177 (next: GBEX 0.198) | EGAM 0.286 (next: GBEX 0.292) |
| shape_d02_n5000 | EGAM 0.120 (next: GBEX 0.136) | GBEX 0.245 (next: EGAM 0.294) | GBEX 0.367 (next: EGAM 0.484) |
| ncurve_E2_n10000 | EGAM 0.055 (next: GBEX 0.079) | EGAM 0.082 (next: GBEX 0.099) | GBEX 0.137 (next: GPD reg. 0.170) |
| shape_d01_n10000 | EGAM 0.073 (next: GBEX 0.096) | EGAM 0.159 (next: GBEX 0.161) | GBEX 0.244 (next: EGAM 0.268) |
| shape_d02_n10000 | EGAM 0.104 (next: GBEX 0.108) | GBEX 0.195 (next: EGAM 0.288) | GBEX 0.296 (next: EGAM 0.486) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| E2_n1000 | 0.99 | GBEX | ERF | worse |
| shape_d01_n1000 | 0.99 | EGAM | GBEX | worse |
| shape_d01_n10000 | 0.999 | EGAM | GBEX | tie |
| shape_d01_n5000 | 0.9999 | EGAM | GBEX | inconclusive |
| shape_d02_n1000 | 0.9999 | EGAM | GBEX | worse |

## Failed fits

none

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 1.1 | 1.01 | 1.01 |
| EQRN | 1.07 | 1.02 | 1 |
| ERF | 1.09 | 1.01 | 0.995 |
| GBEX | 1.1 | 1.02 | 1.01 |
| GPD reg. | 1.07 | 1.01 | 1.01 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 0.871 | 0.821 | 0.777 |
| Semi-cond | 1.05 | 1.02 | 1.01 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.0115 | 0.0306 | 0.0382 | 0.351 | 0.528 | 0.7 | 0.699 | 1.52 | 0.0352 |
| Rel.-exc. | 0.0115 | 0.453 | 0.461 | 0.482 | 1.11 | 1.41 | 1.08 | 2.29 | 0.0348 |
| GPD reg. | 0.0115 | 0.0374 | 0.0396 | 0.22 | 0.391 | 0.327 | 0.33 | 1.69 | 0.0337 |
| EGAM | 0.0115 | 0.0424 | 0.0445 | 0.192 | 0.565 | 0.38 | 0.382 | 2.12 | 0.0353 |
| GBEX | 0.0115 | 0.0947 | 0.0957 | 0.149 | 0.315 | 0.292 | 0.298 | 2.11 | 0.0557 |
| ERF | 0.0115 | 0.232 | 0.235 | 0.165 | 0.478 | 0.494 | 0.501 | 2.9 | 0.0902 |
| EQRN | 0.0115 | 0.214 | 0.221 | 0.235 | 0.475 | 0.373 | 0.371 | 1.72 | 0.0907 |

Per setting and level: budget.csv in the output folder.
