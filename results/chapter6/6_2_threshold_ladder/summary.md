# Threshold complexity (ladder A)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| L1_n1000 | **Uncond** 0.039 | **Uncond** 0.077 | **Uncond** 0.159 (Semi-cond?) |
| L2_n1000 | **GPD reg.** 0.144 | **GPD reg.** 0.194 | **Rel.-exc.** 0.243 |
| L3_n1000 | **EGAM** 0.208 | **EGAM** 0.257 (GBEX?) | **Rel.-exc.** 0.293 (GPD reg.?, GBEX?) |
| L4_n1000 | **GBEX** 0.307 (EGAM?) | **EGAM** 0.311 | **GPD reg.** 0.329 |
| L1_n5000 | **Uncond** 0.018 | **Uncond** 0.044 | **Uncond** 0.134 (Semi-cond?, Rel.-exc.?) |
| L2_n5000 | **GPD reg.** 0.071 | **GPD reg.** 0.092 | **GBEX** 0.158 (Rel.-exc.?) |
| L3_n5000 | **EGAM** 0.095 | **EGAM** 0.118 | **Rel.-exc.** 0.176 |
| L4_n5000 | **EGAM** 0.159 | **EGAM** 0.155 (GPD reg.=) | **Rel.-exc.** 0.164 |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.7 | 2.25 | 1.81 |
| Semi-cond | 2.17 | 2.06 | 1.76 |
| Rel.-exc. | 1.71 | 1.26 | 1.01 |
| GPD reg. | 1.25 | 1.08 | 1.15 |
| EGAM | 1.05 | 1.05 | 1.29 |
| GBEX | 1.48 | 1.31 | 1.12 |
| ERF | 1.69 | 1.54 | 1.41 |
| EQRN | 1.52 | 1.52 | 1.58 |
| QRF | 2.57 | 2.72 | 1.97 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 15.9 | 6.71 | 3.09 |
| Semi-cond | 10.3 | 5.03 | 2.85 |
| Rel.-exc. | 1 | 1 | 1.04 |
| GPD reg. | 3.72 | 2.15 | 1.41 |
| EGAM | 4.06 | 2.43 | 1.57 |
| GBEX | 4.76 | 2.43 | 1.23 |
| ERF | 4.27 | 2.72 | 1.46 |
| EQRN | 5.4 | 3.28 | 1.86 |
| QRF | 12.5 | 5.49 | 2.32 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 3.65 | 2.77 | 1.96 |
| Semi-cond | 2.41 | 2.12 | 1.71 |
| GPD reg. | 1.02 | 1 | 1.29 |
| EGAM | 1.18 | 1.18 | 1.41 |
| GBEX | 1.33 | 1.21 | 1 |
| ERF | 1.26 | 1.48 | 1.32 |
| EQRN | 1.52 | 1.67 | 1.65 |
| QRF | 3.59 | 3.26 | 2.04 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| L1_n1000 | Uncond 0.039 (next: Semi-cond 0.041) | Uncond 0.077 (next: Semi-cond 0.081) | Uncond 0.159 (next: Semi-cond 0.167) |
| L2_n1000 | GPD reg. 0.129 (next: ERF 0.130) | GPD reg. 0.183 (next: ERF 0.203) | GBEX 0.262 (next: ERF 0.285) |
| L3_n1000 | ERF 0.130 (next: GPD reg. 0.138) | GPD reg. 0.197 (next: GBEX 0.203) | GBEX 0.261 (next: GPD reg. 0.301) |
| L4_n1000 | ERF 0.135 (next: GPD reg. 0.139) | GPD reg. 0.194 (next: GBEX 0.216) | GBEX 0.276 (next: GPD reg. 0.289) |
| L1_n5000 | Uncond 0.018 (next: Semi-cond 0.020) | Semi-cond 0.041 (next: Uncond 0.044) | Uncond 0.134 (next: Semi-cond 0.139) |
| L2_n5000 | GPD reg. 0.060 (next: EGAM 0.066) | GPD reg. 0.087 (next: EGAM 0.096) | GBEX 0.146 (next: GPD reg. 0.184) |
| L3_n5000 | GPD reg. 0.063 (next: EGAM 0.069) | GPD reg. 0.094 (next: EGAM 0.102) | GBEX 0.138 (next: GPD reg. 0.188) |
| L4_n5000 | GPD reg. 0.064 (next: EGAM 0.069) | GPD reg. 0.089 (next: EGAM 0.097) | GBEX 0.134 (next: GPD reg. 0.184) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| L3_n1000 | 0.999 | EGAM | Rel.-exc. | worse |
| L3_n5000 | 0.9999 | Rel.-exc. | GBEX | worse |
| L4_n1000 | 0.99 | GBEX | ERF | worse |
| L4_n1000 | 0.999 | EGAM | GBEX | worse |
| L4_n1000 | 0.9999 | GPD reg. | Rel.-exc. | worse |
| L4_n5000 | 0.99 | EGAM | ERF | worse |
| L4_n5000 | 0.9999 | Rel.-exc. | GBEX | worse |

## Failed fits

none

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 1.23 | 1.08 | 1.04 |
| EQRN | 1.53 | 1.25 | 1.06 |
| ERF | 1.91 | 1.43 | 1.2 |
| GBEX | 1.55 | 1.26 | 1.12 |
| GPD reg. | 1.63 | 1.24 | 1.02 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 8.61 | 3.37 | 1.15 |
| Semi-cond | 1.27 | 1.13 | 1.04 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.0108 | 0.0433 | 0.0502 | 0.362 | 0.196 | 0.442 | 0.458 | 0.525 | 0.0495 |
| Rel.-exc. | 0.0108 | 0.152 | 0.161 | 0.15 | 0.309 | 0.155 | 0.188 | 2.03 | 0.0497 |
| GPD reg. | 0.0108 | 0.0988 | 0.103 | 0.21 | 0.375 | 0.239 | 0.246 | 1.8 | 0.0528 |
| EGAM | 0.0108 | 0.0755 | 0.0755 | 0.235 | 0.437 | 0.269 | 0.281 | 1.86 | 0.0571 |
| GBEX | 0.0108 | 0.138 | 0.143 | 0.153 | 0.209 | 0.185 | 0.206 | 1.13 | 0.0649 |
| ERF | 0.0108 | 0.199 | 0.205 | 0.166 | 0.308 | 0.22 | 0.257 | 1.66 | 0.0808 |
| EQRN | 0.0108 | 0.227 | 0.232 | 0.207 | 0.45 | 0.292 | 0.307 | 1.93 | 0.113 |

Per setting and level: budget.csv in the output folder.
