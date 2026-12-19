# Sample size (block 5)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| ncurve_E2_n500 | **ERF** 0.253 (GPD reg.=, GBEX?, EQRN?) | **GPD reg.** 0.303 (ERF?, EQRN?) | **QRF** 0.401 (Uncond?, Semi-cond?, GPD reg.?, GBEX?, ERF?, EQRN?) |
| E2_n1000 | **GBEX** 0.189 (GPD reg.?, EGAM?) | **GBEX** 0.226 (GPD reg.?) | **GBEX** 0.274 |
| ncurve_E2_n2000 | **EGAM** 0.136 | **EGAM** 0.161 | **GBEX** 0.205 |
| E2_n5000 | **EGAM** 0.092 | **EGAM** 0.111 | **GBEX** 0.169 |
| ncurve_E2_n10000 | **EGAM** 0.066 | **EGAM** 0.080 | **GBEX** 0.139 |
| ncurve_E3_n500 | **ERF** 0.273 (GBEX?) | **GPD reg.** 0.347 (GBEX?, ERF?, EQRN?) | **QRF** 0.379 |
| E3_n1000 | **ERF** 0.232 (GBEX?) | **GPD reg.** 0.296 (EGAM?, GBEX=) | **GPD reg.** 0.330 (GBEX?, QRF?) |
| ncurve_E3_n2000 | **GBEX** 0.185 (ERF?) | **GBEX** 0.230 | **GBEX** 0.268 |
| E3_n5000 | **GBEX** 0.141 | **GBEX** 0.176 | **GBEX** 0.198 |
| ncurve_E3_n10000 | **GBEX** 0.110 | **GBEX** 0.133 | **GBEX** 0.149 |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.26 | 2.05 | 1.72 |
| Semi-cond | 1.98 | 2.15 | 1.98 |
| Rel.-exc. | 2.27 | 2.77 | 2.85 |
| GPD reg. | 1.27 | 1.15 | 1.12 |
| EGAM | 1.16 | 1.12 | 1.26 |
| GBEX | 1.03 | 1.04 | 1 |
| ERF | 1.07 | 1.26 | 1.43 |
| EQRN | 1.25 | 1.28 | 1.45 |
| QRF | 1.21 | 1.49 | 1.56 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.53 | 2.15 | 1.72 |
| Semi-cond | 2.08 | 2.14 | 1.97 |
| Rel.-exc. | 3.04 | 3.97 | 4.59 |
| GPD reg. | 1.3 | 1.15 | 1.11 |
| EGAM | 1.22 | 1.14 | 1.26 |
| GBEX | 1.04 | 1.03 | 1 |
| ERF | 1.06 | 1.32 | 1.49 |
| EQRN | 1.31 | 1.33 | 1.48 |
| QRF | 1.37 | 1.57 | 1.59 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.53 | 2.15 | 1.72 |
| Semi-cond | 2.08 | 2.14 | 1.97 |
| GPD reg. | 1.3 | 1.15 | 1.11 |
| EGAM | 1.22 | 1.14 | 1.26 |
| GBEX | 1.04 | 1.03 | 1 |
| ERF | 1.06 | 1.32 | 1.49 |
| EQRN | 1.31 | 1.33 | 1.48 |
| QRF | 1.37 | 1.57 | 1.59 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| ncurve_E2_n500 | ERF 0.213 (next: GBEX 0.231) | GPD reg. 0.304 (next: ERF 0.320) | GPD reg. 0.398 (next: QRF 0.401) |
| E2_n1000 | GBEX 0.169 (next: ERF 0.175) | GBEX 0.221 (next: GPD reg. 0.226) | GBEX 0.271 (next: GPD reg. 0.303) |
| ncurve_E2_n2000 | EGAM 0.121 (next: GBEX 0.132) | EGAM 0.161 (next: GBEX 0.170) | GBEX 0.207 (next: GPD reg. 0.217) |
| E2_n5000 | EGAM 0.079 (next: GBEX 0.104) | EGAM 0.110 (next: GBEX 0.137) | GBEX 0.170 (next: GPD reg. 0.188) |
| ncurve_E2_n10000 | EGAM 0.055 (next: GBEX 0.079) | EGAM 0.082 (next: GBEX 0.099) | GBEX 0.137 (next: GPD reg. 0.170) |
| ncurve_E3_n500 | ERF 0.246 (next: EQRN 0.268) | EQRN 0.340 (next: GPD reg. 0.351) | QRF 0.379 (next: GPD reg. 0.427) |
| E3_n1000 | ERF 0.212 (next: GBEX 0.213) | GBEX 0.293 (next: GPD reg. 0.296) | GPD reg. 0.339 (next: EGAM 0.351) |
| ncurve_E3_n2000 | GBEX 0.167 (next: ERF 0.176) | GBEX 0.221 (next: EGAM 0.255) | GBEX 0.264 (next: GPD reg. 0.291) |
| E3_n5000 | GBEX 0.125 (next: ERF 0.135) | GBEX 0.165 (next: EQRN 0.219) | GBEX 0.186 (next: EGAM 0.241) |
| ncurve_E3_n10000 | GBEX 0.100 (next: ERF 0.109) | GBEX 0.128 (next: ERF 0.177) | GBEX 0.146 (next: EGAM 0.223) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| E2_n1000 | 0.99 | GBEX | ERF | worse |
| E3_n1000 | 0.999 | GPD reg. | GBEX | tie |
| ncurve_E2_n500 | 0.999 | GPD reg. | ERF | inconclusive |
| ncurve_E2_n500 | 0.9999 | QRF | Semi-cond | inconclusive |
| ncurve_E3_n2000 | 0.99 | GBEX | ERF | inconclusive |
| ncurve_E3_n500 | 0.9999 | QRF | GPD reg. | worse |

## Failed fits

none

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 1.08 | 1.01 | 1 |
| EQRN | 1.08 | 1.01 | 0.998 |
| ERF | 1.12 | 0.999 | 0.952 |
| GBEX | 1.12 | 1.04 | 1.01 |
| GPD reg. | 1.07 | 1.01 | 1.01 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 0.818 | 0.705 | 0.623 |
| Semi-cond | 1.08 | 1.03 | 1.01 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.0146 | 0.0438 | 0.0529 | 0.354 | 0.164 | 0.466 | 0.463 | 0.462 | 0.0491 |
| Rel.-exc. | 0.0146 | 0.495 | 0.502 | 0.482 | 0.706 | 1.07 | 0.669 | 1.47 | 0.052 |
| GPD reg. | 0.0146 | 0.0743 | 0.0759 | 0.302 | 0.256 | 0.272 | 0.273 | 0.991 | 0.052 |
| EGAM | 0.0146 | 0.0846 | 0.0859 | 0.315 | 0.361 | 0.274 | 0.274 | 1.18 | 0.0544 |
| GBEX | 0.0146 | 0.119 | 0.12 | 0.202 | 0.17 | 0.236 | 0.237 | 0.821 | 0.0596 |
| ERF | 0.0146 | 0.21 | 0.212 | 0.216 | 0.268 | 0.335 | 0.328 | 1.27 | 0.0962 |
| EQRN | 0.0146 | 0.207 | 0.212 | 0.302 | 0.423 | 0.343 | 0.347 | 1.42 | 0.115 |

Per setting and level: budget.csv in the output folder.
