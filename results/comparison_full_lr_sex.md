### sex — full features, logistic regression — train: 39,073; test: 9,769; bootstrap resamples: 1,000

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |
|---|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.855 [0.848, 0.861] | 0.304 [0.268, 0.345] | 0.177 [0.163, 0.191] | 0.092 [0.067, 0.148] | Yes |
| Unmitigated LR (attribute not an input) | 0.854 [0.848, 0.861] | 0.320 [0.283, 0.361] | 0.171 [0.157, 0.185] | 0.078 [0.061, 0.135] | No |
| Reweighing, Kamiran-Calders (implemented here) + LR | 0.848 [0.841, 0.855] | 0.584 [0.527, 0.648] | 0.087 [0.073, 0.102] | 0.135 [0.079, 0.188] | No |
| Fairlearn CorrelationRemover + LR (Space dropdown) | 0.845 [0.838, 0.852] | 0.575 [0.518, 0.633] | 0.090 [0.076, 0.105] | 0.122 [0.071, 0.179] | No |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.833 [0.826, 0.840] | 0.952 [0.873, 0.997] | 0.009 [0.001, 0.025] | 0.341 [0.297, 0.386] | Yes |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.833 [0.826, 0.839] | 0.967 [0.881, 0.998] | 0.005 [0.000, 0.019] | 0.294 [0.241, 0.343] | No |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.841 [0.833, 0.848] | 0.563 [0.506, 0.622] | 0.096 [0.081, 0.110] | 0.019 [0.004, 0.075] | No |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.838 [0.831, 0.845] | 0.600 [0.543, 0.659] | 0.089 [0.073, 0.105] | 0.015 [0.004, 0.075] | Yes |

Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)

| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Unmitigated LR (attribute not an input) minus Reweighing, Kamiran-Calders (implemented here) + LR | 0.006 [0.002, 0.010] **\*** | -0.264 [-0.304, -0.229] **\*** | 0.084 [0.075, 0.093] **\*** | -0.057 [-0.119, 0.048] |
| Fairlearn CorrelationRemover + LR (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.003 [-0.006, 0.000] | -0.009 [-0.040, 0.022] | 0.002 [-0.005, 0.009] | -0.013 [-0.045, 0.023] |
| Fairlearn ThresholdOptimizer DP (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.015 [-0.019, -0.010] **\*** | 0.368 [0.238, 0.452] **\*** | -0.079 [-0.097, -0.049] **\*** | 0.205 [0.169, 0.243] **\*** |
| Fairlearn ExponentiatedGradient (DemographicParity) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.015 [-0.019, -0.011] **\*** | 0.383 [0.292, 0.414] **\*** | -0.082 [-0.089, -0.063] **\*** | 0.159 [0.132, 0.188] **\*** |
| Fairlearn ExponentiatedGradient (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.007 [-0.011, -0.003] **\*** | -0.021 [-0.065, 0.022] | 0.008 [-0.002, 0.018] | -0.117 [-0.147, -0.045] **\*** |
| Fairlearn ThresholdOptimizer (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.010 [-0.014, -0.006] **\*** | 0.016 [-0.026, 0.058] | 0.001 [-0.008, 0.011] | -0.121 [-0.158, -0.049] **\*** |

Metrics: Fraction of correct predictions; Minimum / maximum group selection rate; Maximum - minimum group selection rate; Maximum of between-group TPR and FPR ranges over defined rates.
CIs: percentile bootstrap over test rows, single split and seed.
The Adult rows were already used in earlier versions of this demo, so these are reused-data results, not a fresh held-out test.