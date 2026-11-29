### race — full features, logistic regression — train: 39,073; test: 9,769; bootstrap resamples: 1,000

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |
|---|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.855 [0.848, 0.862] | 0.237 [0.073, 0.342] | 0.206 [0.157, 0.274] | 0.178 [0.127, 0.557] | Yes |
| Unmitigated LR (attribute not an input) | 0.855 [0.849, 0.862] | 0.375 [0.126, 0.448] | 0.158 [0.122, 0.240] | 0.255 [0.116, 0.625] | No |
| Reweighing, Kamiran-Calders (implemented here) + LR | 0.856 [0.849, 0.863] | 0.355 [0.110, 0.455] | 0.157 [0.116, 0.236] | 0.155 [0.104, 0.554] | No |
| Fairlearn CorrelationRemover + LR (Space dropdown) | 0.853 [0.846, 0.859] | 0.724 [0.375, 0.847] | 0.061 [0.031, 0.154] | 0.439 [0.405, 0.583] | No |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.851 [0.843, 0.857] | 0.806 [0.413, 0.895] | 0.041 [0.022, 0.145] | 0.451 [0.400, 0.600] | Yes |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.814 [0.807, 0.822] | 0.823 [0.385, 0.843] | 0.028 [0.026, 0.135] | 0.422 [0.183, 0.727] | No |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.843 [0.836, 0.851] | 0.503 [0.204, 0.594] | 0.113 [0.082, 0.196] | 0.255 [0.110, 0.636] | No |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.853 [0.846, 0.860] | 0.539 [0.246, 0.654] | 0.109 [0.074, 0.194] | 0.290 [0.129, 0.583] | Yes |

Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)

| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Unmitigated LR (attribute not an input) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.001 [-0.002, 0.001] | 0.020 [-0.038, 0.105] | 0.001 [-0.021, 0.023] | 0.100 [-0.092, 0.250] |
| Fairlearn CorrelationRemover + LR (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.003 [-0.006, -0.001] **\*** | 0.369 [0.129, 0.568] **\*** | -0.096 [-0.140, -0.033] **\*** | 0.284 [-0.091, 0.383] |
| Fairlearn ThresholdOptimizer DP (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.006 [-0.009, -0.003] **\*** | 0.450 [0.124, 0.619] **\*** | -0.116 [-0.166, -0.016] **\*** | 0.297 [-0.089, 0.397] |
| Fairlearn ExponentiatedGradient (DemographicParity) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.042 [-0.048, -0.036] **\*** | 0.468 [0.106, 0.601] **\*** | -0.129 [-0.179, -0.023] **\*** | 0.267 [-0.071, 0.442] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.013 [-0.017, -0.008] **\*** | 0.148 [0.011, 0.271] **\*** | -0.044 [-0.084, 0.000] | 0.100 [-0.093, 0.284] |
| Fairlearn ThresholdOptimizer (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.003 [-0.006, -0.001] **\*** | 0.184 [0.038, 0.370] **\*** | -0.048 [-0.091, -0.008] **\*** | 0.136 [-0.173, 0.295] |

Metrics: Fraction of correct predictions; Minimum / maximum group selection rate; Maximum - minimum group selection rate; Maximum of between-group TPR and FPR ranges over defined rates.
CIs: percentile bootstrap over test rows, single split and seed.
The Adult rows were already used in earlier versions of this demo, so these are reused-data results, not a fresh held-out test.