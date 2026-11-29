### race — full features, histogram gradient boosting — train: 39,073; test: 9,769; bootstrap resamples: 1,000

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict |
|---|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.877 [0.871, 0.883] | 0.346 [0.110, 0.423] | 0.164 [0.127, 0.240] | 0.107 [0.093, 0.500] | Yes |
| Unmitigated HGB (attribute not an input) | 0.877 [0.871, 0.884] | 0.395 [0.143, 0.468] | 0.151 [0.119, 0.228] | 0.164 [0.104, 0.571] | No |
| Reweighing, Kamiran-Calders (implemented here) + HGB | 0.876 [0.870, 0.882] | 0.417 [0.157, 0.497] | 0.138 [0.110, 0.218] | 0.164 [0.085, 0.578] | No |
| Fairlearn CorrelationRemover + HGB (Space dropdown) | 0.870 [0.864, 0.876] | 0.302 [0.095, 0.407] | 0.172 [0.134, 0.246] | 0.245 [0.111, 0.667] | No |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.871 [0.864, 0.877] | 0.797 [0.416, 0.892] | 0.046 [0.025, 0.161] | 0.366 [0.322, 0.571] | Yes |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.865 [0.858, 0.872] | 0.647 [0.261, 0.793] | 0.067 [0.037, 0.158] | 0.255 [0.123, 0.678] | No |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.874 [0.867, 0.880] | 0.452 [0.177, 0.522] | 0.133 [0.104, 0.218] | 0.272 [0.150, 0.625] | No |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.873 [0.867, 0.879] | 0.539 [0.235, 0.621] | 0.089 [0.067, 0.166] | 0.319 [0.182, 0.625] | Yes |

Method minus Reweighing (implemented here), 95% CI (**\***: CI excludes 0)

| Method minus Reweighing | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Unmitigated HGB (attribute not an input) minus Reweighing, Kamiran-Calders (implemented here) + HGB | 0.001 [-0.001, 0.003] | -0.022 [-0.140, 0.088] | 0.013 [-0.018, 0.045] | 0.000 [-0.222, 0.217] |
| Fairlearn CorrelationRemover + HGB (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.006 [-0.009, -0.003] **\*** | -0.115 [-0.257, 0.003] | 0.034 [-0.003, 0.072] | 0.082 [-0.182, 0.324] |
| Fairlearn ThresholdOptimizer DP (Space dropdown) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.005 [-0.008, -0.002] **\*** | 0.380 [0.075, 0.589] **\*** | -0.092 [-0.148, 0.016] | 0.202 [-0.114, 0.316] |
| Fairlearn ExponentiatedGradient (DemographicParity) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.011 [-0.016, -0.006] **\*** | 0.230 [0.043, 0.378] **\*** | -0.071 [-0.110, -0.025] **\*** | 0.091 [-0.064, 0.247] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.002 [-0.005, 0.001] | 0.035 [-0.031, 0.116] | -0.005 [-0.031, 0.023] | 0.108 [-0.033, 0.250] |
| Fairlearn ThresholdOptimizer (EqualizedOdds) minus Reweighing, Kamiran-Calders (implemented here) + HGB | -0.003 [-0.007, 0.002] | 0.122 [-0.045, 0.254] | -0.049 [-0.086, -0.009] **\*** | 0.155 [-0.017, 0.299] |

Metrics: Fraction of correct predictions; Minimum / maximum group selection rate; Maximum - minimum group selection rate; Maximum of between-group TPR and FPR ranges over defined rates.
CIs: percentile bootstrap over test rows, single split and seed.
The Adult rows were already used in earlier versions of this demo, so these are reused-data results, not a fresh held-out test.