### race — 5 numeric features, logistic regression — train: 39,073; test: 9,769; bootstrap resamples: 1,000

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |
|---|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.818 [0.810, 0.825] | 0.250 [0.104, 0.337] | 0.128 [0.097, 0.181] | 0.308 [0.147, 0.675] | Yes |
| Unmitigated LR (attribute not an input) | 0.816 [0.809, 0.824] | 0.394 [0.126, 0.490] | 0.112 [0.077, 0.182] | 0.211 [0.102, 0.643] | No |
| Reweighing, Kamiran-Calders (implemented here) + LR | 0.816 [0.808, 0.823] | 0.389 [0.130, 0.492] | 0.110 [0.075, 0.179] | 0.228 [0.110, 0.647] | No |
| Fairlearn CorrelationRemover + LR (Space dropdown) | 0.815 [0.807, 0.822] | 0.517 [0.202, 0.740] | 0.089 [0.035, 0.197] | 0.483 [0.258, 0.750] | No |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.816 [0.808, 0.823] | 0.539 [0.229, 0.824] | 0.091 [0.027, 0.197] | 0.422 [0.251, 0.702] | Yes |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.752 [0.744, 0.760] | 0.576 [0.187, 0.705] | 0.047 [0.028, 0.134] | 0.235 [0.088, 0.641] | No |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.738 [0.729, 0.747] | 0.649 [0.121, 0.723] | 0.027 [0.019, 0.106] | 0.200 [0.113, 0.500] | No |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.816 [0.808, 0.823] | 0.525 [0.218, 0.656] | 0.076 [0.046, 0.173] | 0.321 [0.128, 0.693] | Yes |

Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)

| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Unmitigated LR (attribute not an input) minus Reweighing, Kamiran-Calders (implemented here) + LR | 0.000 [-0.001, 0.002] | 0.005 [-0.018, 0.021] | 0.001 [-0.003, 0.010] | -0.018 [-0.036, 0.000] |
| Fairlearn CorrelationRemover + LR (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.001 [-0.003, 0.001] | 0.128 [-0.106, 0.463] | -0.021 [-0.114, 0.082] | 0.255 [-0.050, 0.442] |
| Fairlearn ThresholdOptimizer DP (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.000 [-0.003, 0.002] | 0.149 [-0.088, 0.524] | -0.019 [-0.115, 0.082] | 0.194 [-0.071, 0.400] |
| Fairlearn ExponentiatedGradient (DemographicParity) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.064 [-0.071, -0.057] **\*** | 0.187 [-0.177, 0.439] | -0.063 [-0.121, 0.020] | 0.006 [-0.285, 0.246] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.077 [-0.086, -0.069] **\*** | 0.260 [-0.243, 0.486] | -0.084 [-0.139, -0.005] **\*** | -0.028 [-0.407, 0.184] |
| Fairlearn ThresholdOptimizer (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.000 [-0.002, 0.002] | 0.136 [-0.093, 0.371] | -0.034 [-0.086, 0.057] | 0.093 [-0.072, 0.286] |

Metrics: Fraction of correct predictions; Minimum / maximum group selection rate; Maximum - minimum group selection rate; Maximum of between-group TPR and FPR ranges over defined rates.
CIs: percentile bootstrap over test rows, single split and seed.
The Adult rows were already used in earlier versions of this demo, so these are reused-data results, not a fresh held-out test.