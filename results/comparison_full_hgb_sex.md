### sex — full features, histogram gradient boosting — train: 39,073; test: 9,769; bootstrap resamples: 1,000

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |
|---|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.876 [0.869, 0.882] | 0.308 [0.270, 0.345] | 0.178 [0.164, 0.192] | 0.078 [0.056, 0.133] | Yes |
| Unmitigated HGB (attribute not an input) | 0.876 [0.869, 0.882] | 0.307 [0.270, 0.347] | 0.177 [0.163, 0.192] | 0.097 [0.057, 0.153] | No |
| Reweighing, Kamiran-Calders (implemented here) + HGB | 0.871 [0.864, 0.877] | 0.547 [0.491, 0.605] | 0.099 [0.084, 0.114] | 0.129 [0.078, 0.176] | No |
| Fairlearn CorrelationRemover + HGB (Space dropdown) | 0.874 [0.867, 0.881] | 0.301 [0.263, 0.339] | 0.182 [0.168, 0.197] | 0.118 [0.069, 0.172] | No |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.853 [0.846, 0.860] | 0.978 [0.892, 0.998] | 0.004 [0.000, 0.020] | 0.333 [0.290, 0.373] | Yes |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.855 [0.849, 0.862] | 0.906 [0.825, 0.988] | 0.016 [0.002, 0.031] | 0.300 [0.254, 0.341] | No |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.873 [0.866, 0.879] | 0.442 [0.394, 0.494] | 0.122 [0.108, 0.135] | 0.038 [0.018, 0.088] | No |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.865 [0.858, 0.872] | 0.509 [0.457, 0.563] | 0.114 [0.099, 0.129] | 0.014 [0.003, 0.067] | Yes |

Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)

| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Unmitigated HGB (attribute not an input) minus Reweighing, Kamiran-Calders (implemented here) + HGB | 0.005 [0.001, 0.009] **\*** | -0.240 [-0.276, -0.207] **\*** | 0.079 [0.071, 0.088] **\*** | -0.032 [-0.114, 0.065] |
| Fairlearn CorrelationRemover + HGB (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + HGB | 0.003 [-0.001, 0.008] | -0.246 [-0.285, -0.212] **\*** | 0.083 [0.075, 0.092] **\*** | -0.012 [-0.095, 0.084] |
| Fairlearn ThresholdOptimizer DP (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.017 [-0.022, -0.013] **\*** | 0.431 [0.294, 0.481] **\*** | -0.095 [-0.107, -0.065] **\*** | 0.204 [0.170, 0.240] **\*** |
| Fairlearn ExponentiatedGradient (DemographicParity) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.015 [-0.019, -0.011] **\*** | 0.359 [0.310, 0.405] **\*** | -0.083 [-0.090, -0.075] **\*** | 0.170 [0.141, 0.199] **\*** |
| Fairlearn ExponentiatedGradient (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + HGB | 0.002 [-0.001, 0.005] | -0.105 [-0.136, -0.075] **\*** | 0.023 [0.016, 0.030] **\*** | -0.091 [-0.120, -0.050] **\*** |
| Fairlearn ThresholdOptimizer (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.006 [-0.010, -0.002] **\*** | -0.038 [-0.074, -0.004] **\*** | 0.016 [0.008, 0.024] **\*** | -0.115 [-0.159, -0.017] **\*** |

Metrics: Fraction of correct predictions; Minimum / maximum group selection rate; Maximum - minimum group selection rate; Maximum of between-group TPR and FPR ranges over defined rates.
CIs: percentile bootstrap over test rows, single split and seed.
The Adult rows were already used in earlier versions of this demo, so these are reused-data results, not a fresh held-out test.