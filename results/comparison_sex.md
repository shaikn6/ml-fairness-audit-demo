### sex — 5 numeric features, logistic regression — train: 39,073; test: 9,769; bootstrap resamples: 1,000

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |
|---|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.826 [0.819, 0.834] | 0.178 [0.144, 0.210] | 0.163 [0.151, 0.174] | 0.249 [0.198, 0.296] | Yes |
| Unmitigated LR (attribute not an input) | 0.816 [0.808, 0.823] | 0.523 [0.461, 0.597] | 0.075 [0.062, 0.088] | 0.039 [0.005, 0.094] | No |
| Reweighing, Kamiran-Calders (implemented here) + LR | 0.816 [0.808, 0.823] | 0.545 [0.477, 0.625] | 0.069 [0.055, 0.082] | 0.020 [0.003, 0.075] | No |
| Fairlearn CorrelationRemover + LR (Space dropdown) | 0.805 [0.797, 0.812] | 0.935 [0.829, 0.996] | 0.008 [0.000, 0.022] | 0.116 [0.064, 0.172] | No |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.802 [0.794, 0.809] | 0.936 [0.827, 0.997] | 0.007 [0.000, 0.021] | 0.140 [0.086, 0.193] | Yes |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.785 [0.777, 0.793] | 0.865 [0.751, 0.982] | 0.012 [0.001, 0.022] | 0.057 [0.019, 0.110] | No |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.811 [0.803, 0.818] | 0.575 [0.506, 0.655] | 0.063 [0.050, 0.076] | 0.023 [0.003, 0.075] | No |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.811 [0.804, 0.818] | 0.605 [0.531, 0.693] | 0.053 [0.040, 0.065] | 0.010 [0.006, 0.064] | Yes |

Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)

| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Unmitigated LR (attribute not an input) minus Reweighing, Kamiran-Calders (implemented here) + LR | 0.000 [-0.002, 0.002] | -0.022 [-0.044, -0.001] **\*** | 0.006 [0.002, 0.010] **\*** | 0.020 [-0.022, 0.033] |
| Fairlearn CorrelationRemover + LR (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.010 [-0.014, -0.007] **\*** | 0.390 [0.319, 0.441] **\*** | -0.061 [-0.068, -0.050] **\*** | 0.097 [-0.008, 0.153] |
| Fairlearn ThresholdOptimizer DP (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.014 [-0.017, -0.010] **\*** | 0.391 [0.213, 0.496] **\*** | -0.062 [-0.078, -0.034] **\*** | 0.120 [0.014, 0.175] **\*** |
| Fairlearn ExponentiatedGradient (DemographicParity) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.031 [-0.037, -0.025] **\*** | 0.320 [0.213, 0.430] **\*** | -0.057 [-0.070, -0.045] **\*** | 0.037 [-0.046, 0.092] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.005 [-0.007, -0.003] **\*** | 0.030 [0.002, 0.059] **\*** | -0.006 [-0.010, -0.001] **\*** | 0.003 [-0.017, 0.021] |
| Fairlearn ThresholdOptimizer (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + LR | -0.004 [-0.007, -0.002] **\*** | 0.060 [0.023, 0.103] **\*** | -0.016 [-0.023, -0.010] **\*** | -0.010 [-0.031, 0.023] |

Metrics: Fraction of correct predictions; Minimum / maximum group selection rate; Maximum - minimum group selection rate; Maximum of between-group TPR and FPR ranges over defined rates.
CIs: percentile bootstrap over test rows, single split and seed.
The Adult rows were already used in earlier versions of this demo, so these are reused-data results, not a fresh held-out test.