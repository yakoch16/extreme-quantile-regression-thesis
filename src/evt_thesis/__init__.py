"""Code for the bachelor thesis "Extreme Quantile Regression: A Simulation Study Comparing
Classical Extreme Value Models and Machine Learning" (ETH Zurich, 2026).

Modules
-------
simulate_study  data-generating processes of the simulation study (true quantiles in closed form)
conditional     peaks-over-threshold methods fitted in Python (Uncond, Semi-cond, Rel.-exc., GPD regression)
qrf             quantile regression forest (pure machine-learning baseline)
r_bridge        calls the R implementations (evgam, gbex, ERF, EQRN) and the grf threshold
evaluation      fit status and failure summaries used by the simulation runner
"""
