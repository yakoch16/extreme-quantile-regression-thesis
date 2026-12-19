# Tail complexity (ladder B, strength, interaction share)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| E1_n1000 | **Semi-cond** 0.080 | **Semi-cond** 0.092 | **Semi-cond** 0.194 |
| E2_n1000 | **GBEX** 0.189 (GPD reg.?, EGAM?) | **GBEX** 0.226 (GPD reg.?) | **GBEX** 0.274 |
| E3_n1000 | **ERF** 0.232 (GBEX?) | **GPD reg.** 0.296 (EGAM?, GBEX=) | **GPD reg.** 0.330 (GBEX?, QRF?) |
| E1_n5000 | **Semi-cond** 0.052 | **Semi-cond** 0.047 | **Semi-cond** 0.131 |
| E2_n5000 | **EGAM** 0.092 | **EGAM** 0.111 | **GBEX** 0.169 |
| E3_n5000 | **GBEX** 0.141 | **GBEX** 0.176 | **GBEX** 0.198 |
| E3_S01_n1000 | **Semi-cond** 0.109 (GBEX=) | **Semi-cond** 0.120 (Uncond=) | **Semi-cond** 0.191 (Uncond?) |
| E3_S02_n1000 | **GBEX** 0.153 (ERF=) | **Uncond** 0.171 (Semi-cond=, GBEX?) | **Uncond** 0.227 (Semi-cond=) |
| E3_S08_n1000 | **GBEX** 0.353 | **EGAM** 0.619 (GBEX?, EQRN?, QRF?) | **QRF** 0.694 (EGAM?) |
| E3_S01_n5000 | **GBEX** 0.079 | **Semi-cond** 0.082 | **Semi-cond** 0.151 |
| E3_S02_n5000 | **GBEX** 0.104 | **GBEX** 0.114 | **Semi-cond** 0.150 (GBEX?, ERF?) |
| E3_S08_n5000 | **GBEX** 0.191 (ERF?) | **GBEX** 0.334 (EQRN?) | **EQRN** 0.435 (GBEX?, QRF?) |
| E3_rho1_n1000 | **ERF** 0.285 (GBEX=) | **Uncond** 0.358 (GBEX=, EQRN?) | **Uncond** 0.370 (QRF?) |
| E3_rho1_n5000 | **QRF** 0.192 (ERF=) | **GBEX** 0.261 (ERF?) | **GBEX** 0.285 |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 1.87 | 1.35 | 1.26 |
| Semi-cond | 1.41 | 1.36 | 1.33 |
| Rel.-exc. | 2.14 | 2.48 | 1.99 |
| GPD reg. | 1.52 | 1.37 | 1.3 |
| EGAM | 1.33 | 1.33 | 1.34 |
| GBEX | 1.01 | 1.03 | 1.12 |
| ERF | 1.07 | 1.2 | 1.32 |
| EQRN | 1.22 | 1.25 | 1.42 |
| QRF | 1.21 | 1.52 | 1.65 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.25 | 1.4 | 1.28 |
| Semi-cond | 1.43 | 1.33 | 1.3 |
| Rel.-exc. | 3.44 | 4.13 | 3.32 |
| GPD reg. | 1.59 | 1.37 | 1.32 |
| EGAM | 1.44 | 1.34 | 1.31 |
| GBEX | 1.01 | 1 | 1.12 |
| ERF | 1.07 | 1.23 | 1.43 |
| EQRN | 1.28 | 1.29 | 1.37 |
| QRF | 1.36 | 1.58 | 1.71 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.25 | 1.4 | 1.28 |
| Semi-cond | 1.43 | 1.33 | 1.3 |
| GPD reg. | 1.59 | 1.37 | 1.32 |
| EGAM | 1.44 | 1.34 | 1.31 |
| GBEX | 1.01 | 1 | 1.12 |
| ERF | 1.07 | 1.23 | 1.43 |
| EQRN | 1.28 | 1.29 | 1.37 |
| QRF | 1.36 | 1.58 | 1.71 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| E1_n1000 | Semi-cond 0.035 (next: GBEX 0.065) | Semi-cond 0.084 (next: Uncond 0.099) | Semi-cond 0.173 (next: Uncond 0.225) |
| E2_n1000 | GBEX 0.169 (next: ERF 0.175) | GBEX 0.221 (next: GPD reg. 0.226) | GBEX 0.271 (next: GPD reg. 0.303) |
| E3_n1000 | ERF 0.212 (next: GBEX 0.213) | GBEX 0.293 (next: GPD reg. 0.296) | GPD reg. 0.339 (next: EGAM 0.351) |
| E1_n5000 | Semi-cond 0.021 (next: GBEX 0.029) | Semi-cond 0.038 (next: GBEX 0.054) | Semi-cond 0.126 (next: GBEX 0.144) |
| E2_n5000 | EGAM 0.079 (next: GBEX 0.104) | EGAM 0.110 (next: GBEX 0.137) | GBEX 0.170 (next: GPD reg. 0.188) |
| E3_n5000 | GBEX 0.125 (next: ERF 0.135) | GBEX 0.165 (next: EQRN 0.219) | GBEX 0.186 (next: EGAM 0.241) |
| E3_S01_n1000 | Semi-cond 0.078 (next: GBEX 0.090) | Semi-cond 0.119 (next: Uncond 0.121) | Semi-cond 0.188 (next: Uncond 0.201) |
| E3_S02_n1000 | ERF 0.133 (next: GBEX 0.135) | Uncond 0.171 (next: Semi-cond 0.174) | Uncond 0.227 (next: Semi-cond 0.236) |
| E3_S08_n1000 | GBEX 0.301 (next: ERF 0.356) | GBEX 0.588 (next: EGAM 0.618) | QRF 0.694 (next: EGAM 0.733) |
| E3_S01_n5000 | GBEX 0.066 (next: Semi-cond 0.068) | Semi-cond 0.081 (next: GBEX 0.090) | Semi-cond 0.155 (next: ERF 0.174) |
| E3_S02_n5000 | GBEX 0.092 (next: ERF 0.099) | GBEX 0.111 (next: ERF 0.123) | Semi-cond 0.150 (next: Uncond 0.158) |
| E3_S08_n5000 | GBEX 0.171 (next: ERF 0.173) | GBEX 0.318 (next: EQRN 0.339) | EQRN 0.434 (next: QRF 0.457) |
| E3_rho1_n1000 | ERF 0.255 (next: GBEX 0.258) | GBEX 0.348 (next: Uncond 0.358) | Uncond 0.370 (next: QRF 0.375) |
| E3_rho1_n5000 | ERF 0.174 (next: QRF 0.192) | GBEX 0.258 (next: ERF 0.263) | GBEX 0.287 (next: Uncond 0.317) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| E2_n1000 | 0.99 | GBEX | ERF | worse |
| E3_S02_n1000 | 0.99 | GBEX | ERF | tie |
| E3_S02_n1000 | 0.999 | Uncond | Semi-cond | tie |
| E3_S02_n1000 | 0.9999 | Uncond | Semi-cond | tie |
| E3_S02_n5000 | 0.9999 | Semi-cond | GBEX | inconclusive |
| E3_S08_n1000 | 0.99 | GBEX | ERF | worse |
| E3_S08_n1000 | 0.999 | EGAM | GBEX | inconclusive |
| E3_S08_n1000 | 0.9999 | QRF | EGAM | inconclusive |
| E3_S08_n5000 | 0.9999 | EQRN | EGAM | worse |
| E3_n1000 | 0.999 | GPD reg. | GBEX | tie |
| E3_rho1_n5000 | 0.99 | QRF | ERF | tie |
| E3_rho1_n5000 | 0.999 | GBEX | ERF | inconclusive |

## Failed fits

none

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 1.09 | 1.01 | 1 |
| EQRN | 1.1 | 1.01 | 0.998 |
| ERF | 1.14 | 1.01 | 0.969 |
| GBEX | 1.13 | 1.02 | 1.01 |
| GPD reg. | 1.09 | 1.01 | 1.01 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 0.786 | 0.697 | 0.671 |
| Semi-cond | 1.11 | 1.03 | 1.01 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.0148 | 0.0335 | 0.0436 | 0.338 | 0.246 | 0.41 | 0.42 | 1.01 | 0.0514 |
| Rel.-exc. | 0.0148 | 0.377 | 0.384 | 0.463 | 0.415 | 0.873 | 0.562 | 0.82 | 0.0522 |
| GPD reg. | 0.0148 | 0.0828 | 0.0838 | 0.297 | 0.321 | 0.3 | 0.303 | 1.27 | 0.057 |
| EGAM | 0.0148 | 0.0945 | 0.0951 | 0.322 | 0.35 | 0.342 | 0.352 | 1.46 | 0.0599 |
| GBEX | 0.0148 | 0.0873 | 0.0903 | 0.175 | 0.258 | 0.253 | 0.257 | 1.38 | 0.0765 |
| ERF | 0.0148 | 0.167 | 0.18 | 0.197 | 0.326 | 0.322 | 0.291 | 1.48 | 0.0927 |
| EQRN | 0.0148 | 0.182 | 0.188 | 0.268 | 0.401 | 0.315 | 0.32 | 1.5 | 0.116 |

Per setting and level: budget.csv in the output folder.
