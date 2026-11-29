# Base model and feature comparison

Cells show accuracy / DIR / EOD.

## sex

| Method | 5 numeric, LR | full, LR | full, HGB |
|---|---|---|---|
| Scorecard (attribute as input) | 0.826 / 0.178 / 0.249 | 0.855 / 0.304 / 0.092 | 0.876 / 0.308 / 0.078 |
| Attribute not an input | 0.816 / 0.523 / 0.039 | 0.854 / 0.320 / 0.078 | 0.876 / 0.307 / 0.097 |
| Reweighing (implemented here) | 0.816 / 0.545 / 0.020 | 0.848 / 0.584 / 0.135 | 0.871 / 0.547 / 0.129 |
| Fairlearn CorrelationRemover | 0.805 / 0.935 / 0.116 | 0.845 / 0.575 / 0.122 | 0.874 / 0.301 / 0.118 |
| Fairlearn ThresholdOptimizer DP | 0.802 / 0.936 / 0.140 | 0.833 / 0.952 / 0.341 | 0.853 / 0.978 / 0.333 |
| Fairlearn ExponentiatedGradient DP | 0.785 / 0.865 / 0.057 | 0.833 / 0.967 / 0.294 | 0.855 / 0.906 / 0.300 |
| Fairlearn ExponentiatedGradient EO | 0.811 / 0.575 / 0.023 | 0.841 / 0.563 / 0.019 | 0.873 / 0.442 / 0.038 |
| Fairlearn ThresholdOptimizer EO | 0.811 / 0.605 / 0.010 | 0.838 / 0.600 / 0.015 | 0.865 / 0.509 / 0.014 |

Highest DIR by column — 5 numeric, LR → Fairlearn ThresholdOptimizer DP, full, LR → Fairlearn ExponentiatedGradient DP, full, HGB → Fairlearn ThresholdOptimizer DP.

## race

| Method | 5 numeric, LR | full, LR | full, HGB |
|---|---|---|---|
| Scorecard (attribute as input) | 0.818 / 0.250 / 0.308 | 0.855 / 0.237 / 0.178 | 0.877 / 0.346 / 0.107 |
| Attribute not an input | 0.816 / 0.394 / 0.211 | 0.855 / 0.375 / 0.255 | 0.877 / 0.395 / 0.164 |
| Reweighing (implemented here) | 0.816 / 0.389 / 0.228 | 0.856 / 0.355 / 0.155 | 0.876 / 0.417 / 0.164 |
| Fairlearn CorrelationRemover | 0.815 / 0.517 / 0.483 | 0.853 / 0.724 / 0.439 | 0.870 / 0.302 / 0.245 |
| Fairlearn ThresholdOptimizer DP | 0.816 / 0.539 / 0.422 | 0.851 / 0.806 / 0.451 | 0.871 / 0.797 / 0.366 |
| Fairlearn ExponentiatedGradient DP | 0.752 / 0.576 / 0.235 | 0.814 / 0.823 / 0.422 | 0.865 / 0.647 / 0.255 |
| Fairlearn ExponentiatedGradient EO | 0.738 / 0.649 / 0.200 | 0.843 / 0.503 / 0.255 | 0.874 / 0.452 / 0.272 |
| Fairlearn ThresholdOptimizer EO | 0.816 / 0.525 / 0.321 | 0.853 / 0.539 / 0.290 | 0.873 / 0.539 / 0.319 |

Highest DIR by column — 5 numeric, LR → Fairlearn ExponentiatedGradient EO, full, LR → Fairlearn ExponentiatedGradient DP, full, HGB → Fairlearn ThresholdOptimizer DP.
