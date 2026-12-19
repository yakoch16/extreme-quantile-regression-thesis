# Literature settings (block 1)

Relative error decides (rules of 03.12.). 'close' = tie or inconclusive against the best.

## Best method per setting and level

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| base_n5000 | **EGAM** 0.221 (GBEX=) | **EGAM** 0.258 | **EGAM** 0.347 (GBEX?, EQRN?) |
| step_p10_n2000 | **ERF** 0.095 | **Rel.-exc.** 0.135 (ERF?) | **Rel.-exc.** 0.178 |
| step_p40_n2000 | **ERF** 0.089 | **Rel.-exc.** 0.129 (ERF?) | **Rel.-exc.** 0.172 |
| pe2_n5000 | **EGAM** 0.555 | **EGAM** 0.608 | **EGAM** 0.657 |
| pe3_n5000 | **EGAM** 0.862 (GBEX=) | **EGAM** 0.931 | **EGAM** 0.966 |
| gn1_n5000 | **EGAM** 0.092 | **EGAM** 0.160 | **GBEX** 0.241 (GPD reg.?, EGAM?) |
| gn2_n5000 | **EGAM** 0.098 | **EGAM** 0.161 | **EGAM** 0.256 |
| gn3_n5000 | **GBEX** 0.184 | **EGAM** 0.229 | **EGAM** 0.297 |
| gp_frechet_n2000 | **QRF** 0.194 | **EGAM** 0.246 | **EGAM** 0.327 |

## Median ratio to the best over the settings of the section

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 2.8 | 2.5 | 2.23 |
| Semi-cond | 2.43 | 2.43 | 2.23 |
| Rel.-exc. | 1.38 | 1.46 | 1.48 |
| GPD reg. | 1.1 | 1.09 | 1.06 |
| EGAM | 1 | 1 | 1 |
| GBEX | 1.16 | 1.12 | 1.11 |
| ERF | 1.13 | 1.33 | 1.38 |
| EQRN | 1.24 | 1.17 | 1.13 |
| QRF | 2.09 | 2.29 | 1.94 |

## The same with the true threshold (oracle run)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 13.6 | 7.44 | 3.18 |
| Semi-cond | 9.04 | 6.4 | 3.12 |
| Rel.-exc. | 1.7 | 1.52 | 1.36 |
| GPD reg. | 1 | 1 | 1 |
| EGAM | 1.05 | 1.01 | 1 |
| GBEX | 1.3 | 1.13 | 1.06 |
| ERF | 1.59 | 1.58 | 1.4 |
| EQRN | 1.36 | 1.2 | 1.11 |
| QRF | 5.6 | 4.61 | 2.48 |

## True threshold, Rel.-exc. left out (ratio to the best of the remaining methods)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| Uncond | 6.7 | 3.71 | 2.72 |
| Semi-cond | 4.78 | 3.19 | 2.73 |
| GPD reg. | 1 | 1 | 1 |
| EGAM | 1.05 | 1.01 | 1 |
| GBEX | 1.3 | 1.12 | 1.04 |
| ERF | 1.49 | 1.41 | 1.34 |
| EQRN | 1.36 | 1.2 | 1.11 |
| QRF | 5.16 | 3.46 | 2.1 |

## True threshold, lowest geometric mean without Rel.-exc. (not tested)

| setting | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| base_n5000 | GPD reg. 0.079 (next: EGAM 0.084) | GPD reg. 0.180 (next: EGAM 0.181) | GBEX 0.284 (next: GPD reg. 0.298) |
| step_p10_n2000 | ERF 0.078 (next: GPD reg. 0.098) | GPD reg. 0.139 (next: ERF 0.142) | GBEX 0.201 (next: ERF 0.211) |
| step_p40_n2000 | ERF 0.063 (next: GBEX 0.113) | ERF 0.113 (next: GBEX 0.147) | ERF 0.187 (next: GBEX 0.191) |
| pe2_n5000 | GPD reg. 0.081 (next: EGAM 0.085) | GPD reg. 0.180 (next: EGAM 0.181) | EGAM 0.300 (next: GPD reg. 0.300) |
| pe3_n5000 | GPD reg. 0.076 (next: EGAM 0.080) | GPD reg. 0.175 (next: EGAM 0.176) | GPD reg. 0.294 (next: EGAM 0.294) |
| gn1_n5000 | GPD reg. 0.072 (next: EGAM 0.074) | EGAM 0.148 (next: GPD reg. 0.149) | GPD reg. 0.236 (next: EGAM 0.237) |
| gn2_n5000 | GPD reg. 0.075 (next: EGAM 0.077) | EGAM 0.154 (next: GPD reg. 0.155) | GPD reg. 0.247 (next: EGAM 0.247) |
| gn3_n5000 | GPD reg. 0.075 (next: EGAM 0.078) | GPD reg. 0.155 (next: EGAM 0.155) | GPD reg. 0.244 (next: EGAM 0.245) |
| gp_frechet_n2000 | GPD reg. 0.082 (next: EGAM 0.086) | GPD reg. 0.165 (next: EGAM 0.169) | GPD reg. 0.281 (next: EGAM 0.281) |

## RISE picks another best method

| setting | level | best_rel_err | best_RISE | class_of_RISE_best_under_rel_err |
|---|---|---|---|---|
| base_n5000 | 0.99 | EGAM | GBEX | tie |
| base_n5000 | 0.999 | EGAM | GBEX | worse |
| base_n5000 | 0.9999 | EGAM | GBEX | inconclusive |
| gn1_n5000 | 0.99 | EGAM | GPD reg. | worse |
| gn1_n5000 | 0.999 | EGAM | GBEX | worse |
| gn2_n5000 | 0.9999 | EGAM | GBEX | worse |
| gn3_n5000 | 0.999 | EGAM | GBEX | worse |
| gn3_n5000 | 0.9999 | EGAM | GBEX | worse |
| gp_frechet_n2000 | 0.99 | QRF | GBEX | worse |
| gp_frechet_n2000 | 0.999 | EGAM | GPD reg. | worse |
| gp_frechet_n2000 | 0.9999 | EGAM | GPD reg. | worse |
| pe2_n5000 | 0.99 | EGAM | GBEX | worse |
| pe3_n5000 | 0.99 | EGAM | GBEX | tie |

## Failed fits

| setting | method | fits | failed |
|---|---|---|---|
| base_n5000 | EGAM s-xi | 100 | 1 |
| gn1_n5000 | EGAM s-xi | 100 | 2 |
| gn2_n5000 | EGAM s-xi | 100 | 1 |
| gn3_n5000 | EGAM s-xi | 100 | 1 |
| gp_frechet_n2000 | EGAM s-xi | 100 | 12 |
| pe2_n5000 | EGAM s-xi | 100 | 2 |
| pe3_n5000 | EGAM s-xi | 100 | 2 |
| step_p10_n2000 | EGAM s-xi | 100 | 9 |
| step_p40_n2000 | EGAM s-xi | 100 | 15 |

## Estimated against true threshold (median over the settings of main / oracle)

| method | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|
| EGAM | 2.45 | 1.42 | 1.16 |
| EGAM s-xi | 1.87 | 1.26 | 1.13 |
| EQRN | 2.16 | 1.42 | 1.17 |
| EQRN paper | 2.19 | 1.46 | 1.17 |
| ERF | 1.89 | 1.36 | 1.25 |
| GBEX | 1.99 | 1.38 | 1.13 |
| GPD reg. | 2.62 | 1.48 | 1.2 |
| QRF | 1 | 1 | 1 |
| Rel.-exc. | 2.24 | 1.48 | 1.32 |
| Semi-cond | 1.27 | 1.04 | 1 |
| Uncond | 1 | 1 | 1 |

## Error budget at 0.9999 (median over the settings; see the module docstring)

| method | thr_only | via_params | thr_total | scale_only | shape_only | total_oracle | total_main | shape_over_scale | xi_sd |
|---|---|---|---|---|---|---|---|---|---|
| Semi-cond | 0.0176 | 0.0463 | 0.0543 | 0.377 | 0.648 | 0.776 | 0.789 | 1.79 | 0.0341 |
| Rel.-exc. | 0.0176 | 0.222 | 0.237 | 0.117 | 0.326 | 0.336 | 0.443 | 3.31 | 0.0367 |
| GPD reg. | 0.0176 | 0.174 | 0.188 | 0.177 | 0.368 | 0.281 | 0.337 | 2.17 | 0.036 |
| EGAM | 0.0176 | 0.157 | 0.171 | 0.184 | 0.427 | 0.281 | 0.327 | 2.12 | 0.0372 |
| GBEX | 0.0176 | 0.166 | 0.17 | 0.116 | 0.301 | 0.26 | 0.313 | 2.59 | 0.0675 |
| ERF | 0.0176 | 0.22 | 0.23 | 0.135 | 0.353 | 0.33 | 0.409 | 2.98 | 0.0826 |
| EQRN | 0.0176 | 0.27 | 0.279 | 0.189 | 0.42 | 0.309 | 0.352 | 2.14 | 0.101 |

Per setting and level: budget.csv in the output folder.
