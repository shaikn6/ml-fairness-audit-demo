#### sex

| Method | Accuracy | Disparate impact | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.822 ± 0.003 (0.818–0.827) | 0.163 ± 0.011 (0.148–0.177) | 0.168 ± 0.004 (0.162–0.172) | 0.242 ± 0.026 (0.207–0.265) |
| Unmitigated LR (attribute not an input) | 0.813 ± 0.003 (0.808–0.818) | 0.489 ± 0.027 (0.449–0.525) | 0.081 ± 0.006 (0.072–0.089) | 0.037 ± 0.016 (0.016–0.059) |
| Reweighing, Kamiran-Calders (implemented here) + LR | 0.815 ± 0.004 (0.809–0.820) | 0.506 ± 0.032 (0.466–0.552) | 0.076 ± 0.006 (0.066–0.083) | 0.024 ± 0.007 (0.014–0.031) |
| Fairlearn CorrelationRemover + LR (Space dropdown) | 0.805 ± 0.004 (0.800–0.812) | 0.868 ± 0.051 (0.788–0.921) | 0.016 ± 0.006 (0.009–0.026) | 0.104 ± 0.024 (0.082–0.139) |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.804 ± 0.004 (0.800–0.809) | 0.950 ± 0.044 (0.885–0.991) | 0.006 ± 0.005 (0.001–0.013) | 0.136 ± 0.024 (0.109–0.175) |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.788 ± 0.003 (0.785–0.794) | 0.793 ± 0.018 (0.765–0.811) | 0.018 ± 0.002 (0.016–0.021) | 0.082 ± 0.014 (0.061–0.101) |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.810 ± 0.004 (0.804–0.814) | 0.535 ± 0.050 (0.492–0.616) | 0.071 ± 0.010 (0.055–0.079) | 0.024 ± 0.012 (0.009–0.038) |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.812 ± 0.004 (0.808–0.817) | 0.555 ± 0.040 (0.514–0.606) | 0.064 ± 0.010 (0.050–0.075) | 0.031 ± 0.017 (0.010–0.054) |

#### race

| Method | Accuracy | Disparate impact | Dem. parity diff | Equalized odds diff |
|---|---|---|---|---|
| Scorecard (attribute as input, unmitigated) | 0.816 ± 0.003 (0.813–0.822) | 0.203 ± 0.087 (0.069–0.289) | 0.131 ± 0.019 (0.105–0.149) | 0.235 ± 0.103 (0.147–0.409) |
| Unmitigated LR (attribute not an input) | 0.815 ± 0.003 (0.813–0.820) | 0.311 ± 0.047 (0.244–0.354) | 0.120 ± 0.017 (0.092–0.134) | 0.197 ± 0.119 (0.125–0.409) |
| Reweighing, Kamiran-Calders (implemented here) + LR | 0.815 ± 0.003 (0.813–0.820) | 0.307 ± 0.049 (0.244–0.360) | 0.118 ± 0.017 (0.090–0.132) | 0.195 ± 0.121 (0.122–0.409) |
| Fairlearn CorrelationRemover + LR (Space dropdown) | 0.814 ± 0.003 (0.812–0.819) | 0.637 ± 0.147 (0.398–0.760) | 0.053 ± 0.026 (0.032–0.097) | 0.427 ± 0.167 (0.289–0.709) |
| Fairlearn ThresholdOptimizer DP (Space dropdown) | 0.813 ± 0.003 (0.811–0.818) | 0.655 ± 0.129 (0.530–0.799) | 0.051 ± 0.019 (0.031–0.075) | 0.421 ± 0.119 (0.336–0.618) |
| Fairlearn ExponentiatedGradient (DemographicParity) | 0.766 ± 0.008 (0.757–0.776) | 0.418 ± 0.061 (0.345–0.471) | 0.068 ± 0.028 (0.019–0.086) | 0.198 ± 0.141 (0.018–0.400) |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | 0.744 ± 0.016 (0.730–0.762) | 0.399 ± 0.259 (0.000–0.614) | 0.067 ± 0.027 (0.026–0.093) | 0.197 ± 0.068 (0.116–0.272) |
| Fairlearn ThresholdOptimizer (EqualizedOdds) | 0.813 ± 0.002 (0.812–0.817) | 0.434 ± 0.085 (0.313–0.527) | 0.080 ± 0.009 (0.073–0.093) | 0.265 ± 0.198 (0.092–0.600) |

5 stratified 80/20 splits (seeds 0–4), point estimates only.