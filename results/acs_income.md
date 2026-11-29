### ACSIncome 2018, 10 held-out states

Rows: 200,000 train, 100,000 dev, 270,277 test. Held-out states: AL, CO, FL, IA, ID, IN, LA, NV, SC, VT. Test group counts: White 226,046, Black 30,118, Asian 7,547, Other 6,566. Test positives: 90,292. Models were fitted on train states only; post-processing and every operating point were chosen on dev rows; the held-out states were scored once (frozen/acs_income_heldout_states.sha256.txt). Intervals: 1,000-draw bootstrap over test rows; they do not cover the choice of states.

#### Dev-selected operating points, scored on the held-out states

| Constraint (dev) | Method | Base | Selected setting | Dev accuracy | Dev gap | Test accuracy | Test EOD | Test DPD | Test DIR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev eod <= 0.05 | Fairlearn CorrelationRemover | LR | alpha 0.75 | 0.798 | 0.039 | 0.790 [0.789, 0.792] | 0.075 [0.060, 0.090] | 0.084 [0.079, 0.089] | 0.771 [0.756, 0.785] |
| dev eod <= 0.05 | Fairlearn ExponentiatedGradient (DemographicParity) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | eps 0.02 | 0.794 | 0.024 | 0.786 [0.785, 0.788] | 0.055 [0.041, 0.069] | 0.103 [0.098, 0.109] | 0.722 [0.707, 0.736] |
| dev eod <= 0.05 | Fairlearn ThresholdOptimizer (demographic_parity, strict) | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | Fairlearn ThresholdOptimizer (demographic_parity, strict) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | Fairlearn ThresholdOptimizer (equalized_odds, strict) | HGB | fit on dev | 0.798 | 0.019 | 0.793 [0.791, 0.794] | 0.040 [0.034, 0.062] | 0.116 [0.110, 0.121] | 0.676 [0.662, 0.691] |
| dev eod <= 0.05 | Fairlearn ThresholdOptimizer (equalized_odds, strict) | LR | fit on dev | 0.796 | 0.003 | 0.791 [0.790, 0.793] | 0.038 [0.031, 0.055] | 0.114 [0.109, 0.119] | 0.678 [0.664, 0.692] |
| dev eod <= 0.05 | Reweighing (implemented here) | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | Reweighing (implemented here) | LR | threshold 0.50 | 0.799 | 0.034 | 0.791 [0.789, 0.793] | 0.055 [0.042, 0.070] | 0.105 [0.099, 0.111] | 0.717 [0.702, 0.731] |
| dev eod <= 0.05 | error-parity relaxed thresholds (demographic_parity) | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | error-parity relaxed thresholds (demographic_parity) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.02 | 0.809 | 0.023 | 0.803 [0.801, 0.804] | 0.063 [0.053, 0.076] | 0.131 [0.126, 0.137] | 0.640 [0.625, 0.653] |
| dev eod <= 0.05 | error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.02 | 0.800 | 0.020 | 0.792 [0.791, 0.794] | 0.054 [0.047, 0.071] | 0.129 [0.124, 0.135] | 0.655 [0.640, 0.668] |
| dev eod <= 0.05 | unconstrained, threshold sweep | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev eod <= 0.05 | unconstrained, threshold sweep | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | Fairlearn CorrelationRemover | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | Fairlearn ExponentiatedGradient (DemographicParity) | LR | eps 0.01 | 0.794 | 0.024 | 0.786 [0.785, 0.788] | 0.203 [0.187, 0.217] | 0.081 [0.070, 0.096] | 0.796 [0.765, 0.821] |
| dev dpd <= 0.05 | Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | Fairlearn ThresholdOptimizer (demographic_parity, strict) | HGB | fit on dev | 0.805 | 0.004 | 0.797 [0.796, 0.799] | 0.207 [0.192, 0.220] | 0.088 [0.072, 0.102] | 0.768 [0.734, 0.805] |
| dev dpd <= 0.05 | Fairlearn ThresholdOptimizer (demographic_parity, strict) | LR | fit on dev | 0.794 | 0.002 | 0.785 [0.783, 0.787] | 0.208 [0.193, 0.223] | 0.087 [0.070, 0.102] | 0.782 [0.748, 0.819] |
| dev dpd <= 0.05 | Fairlearn ThresholdOptimizer (equalized_odds, strict) | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | Fairlearn ThresholdOptimizer (equalized_odds, strict) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | Reweighing (implemented here) | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | Reweighing (implemented here) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.02 | 0.806 | 0.020 | 0.798 [0.796, 0.799] | 0.190 [0.176, 0.205] | 0.071 [0.059, 0.086] | 0.808 [0.772, 0.838] |
| dev dpd <= 0.05 | error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.02 | 0.795 | 0.020 | 0.787 [0.786, 0.789] | 0.183 [0.167, 0.197] | 0.062 [0.055, 0.078] | 0.835 [0.796, 0.852] |
| dev dpd <= 0.05 | error-parity relaxed thresholds (equalized_odds) | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | error-parity relaxed thresholds (equalized_odds) | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | unconstrained, threshold sweep | HGB | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| dev dpd <= 0.05 | unconstrained, threshold sweep | LR | no setting met the target on dev | n/a | n/a | n/a | n/a | n/a | n/a |
| none | unconstrained, threshold sweep | LR | threshold 0.50 | 0.802 | n/a | 0.795 [0.793, 0.796] | 0.329 [0.296, 0.364] | 0.277 [0.264, 0.292] | 0.332 [0.309, 0.353] |
| none | unconstrained, threshold sweep | HGB | threshold 0.50 | 0.812 | n/a | 0.805 [0.804, 0.807] | 0.315 [0.281, 0.350] | 0.263 [0.252, 0.277] | 0.330 [0.308, 0.353] |

**dev eod <= 0.05.** Highest test accuracy was 0.803 for error-parity relaxed thresholds (equalized_odds) / HGB / tolerance 0.02. 5 of 7 selected points had test EOD above 0.05: Fairlearn CorrelationRemover / LR / alpha 0.75 (0.075); Fairlearn ExponentiatedGradient (EqualizedOdds) / LR / eps 0.02 (0.055); Reweighing (implemented here) / LR / threshold 0.50 (0.055); error-parity relaxed thresholds (equalized_odds) / HGB / tolerance 0.02 (0.063); error-parity relaxed thresholds (equalized_odds) / LR / tolerance 0.02 (0.054).

**dev dpd <= 0.05.** Highest test accuracy was 0.798 for error-parity relaxed thresholds (demographic_parity) / HGB / tolerance 0.02. 5 of 5 selected points had test DPD above 0.05: Fairlearn ExponentiatedGradient (DemographicParity) / LR / eps 0.01 (0.081); Fairlearn ThresholdOptimizer (demographic_parity, strict) / HGB / fit on dev (0.088); Fairlearn ThresholdOptimizer (demographic_parity, strict) / LR / fit on dev (0.087); error-parity relaxed thresholds (demographic_parity) / HGB / tolerance 0.02 (0.071); error-parity relaxed thresholds (demographic_parity) / LR / tolerance 0.02 (0.062).

#### Per-state spread

| Method | Base | Setting | Accuracy min–max over states | EOD min–max | DPD min–max | Worst state by EOD |
| --- | --- | --- | --- | --- | --- | --- |
| Fairlearn CorrelationRemover | LR | alpha 0.75 | 0.783–0.799 | 0.058–0.424 | 0.079–0.210 | ID |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | eps 0.02 | 0.776–0.796 | 0.070–0.430 | 0.082–0.204 | ID |
| Fairlearn ThresholdOptimizer (equalized_odds, strict) | HGB | fit on dev | 0.785–0.803 | 0.055–0.312 | 0.109–0.205 | ID |
| Fairlearn ThresholdOptimizer (equalized_odds, strict) | LR | fit on dev | 0.782–0.801 | 0.049–0.324 | 0.104–0.194 | ID |
| Reweighing (implemented here) | LR | threshold 0.50 | 0.784–0.800 | 0.077–0.424 | 0.106–0.210 | ID |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.02 | 0.797–0.812 | 0.068–0.369 | 0.117–0.205 | IA |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.02 | 0.785–0.801 | 0.057–0.424 | 0.118–0.201 | ID |
| Fairlearn ExponentiatedGradient (DemographicParity) | LR | eps 0.01 | 0.775–0.798 | 0.145–0.355 | 0.037–0.152 | ID |
| Fairlearn ThresholdOptimizer (demographic_parity, strict) | HGB | fit on dev | 0.786–0.809 | 0.175–0.475 | 0.047–0.227 | IA |
| Fairlearn ThresholdOptimizer (demographic_parity, strict) | LR | fit on dev | 0.774–0.797 | 0.150–0.312 | 0.019–0.159 | ID |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.02 | 0.789–0.809 | 0.166–0.475 | 0.029–0.227 | IA |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.02 | 0.777–0.798 | 0.118–0.355 | 0.016–0.147 | ID |

<details><summary>All 60 trade-off points (test)</summary>

| Method | Base | Setting | Test accuracy | Test EOD | Test DPD | Test DIR |
| --- | --- | --- | --- | --- | --- | --- |
| unconstrained, threshold sweep | LR | threshold 0.30 | 0.739 [0.738, 0.741] | 0.234 [0.205, 0.264] | 0.296 [0.286, 0.308] | 0.462 [0.442, 0.480] |
| unconstrained, threshold sweep | LR | threshold 0.35 | 0.760 [0.758, 0.761] | 0.256 [0.224, 0.289] | 0.295 [0.283, 0.310] | 0.425 [0.403, 0.445] |
| unconstrained, threshold sweep | LR | threshold 0.40 | 0.776 [0.774, 0.777] | 0.273 [0.239, 0.305] | 0.292 [0.278, 0.306] | 0.391 [0.370, 0.412] |
| unconstrained, threshold sweep | LR | threshold 0.45 | 0.787 [0.785, 0.788] | 0.302 [0.268, 0.336] | 0.282 [0.268, 0.298] | 0.369 [0.347, 0.391] |
| unconstrained, threshold sweep | LR | threshold 0.50 | 0.795 [0.793, 0.796] | 0.329 [0.296, 0.364] | 0.277 [0.264, 0.292] | 0.332 [0.309, 0.353] |
| unconstrained, threshold sweep | LR | threshold 0.55 | 0.798 [0.797, 0.800] | 0.355 [0.320, 0.388] | 0.271 [0.258, 0.285] | 0.296 [0.273, 0.320] |
| unconstrained, threshold sweep | LR | threshold 0.60 | 0.799 [0.797, 0.800] | 0.372 [0.336, 0.405] | 0.260 [0.246, 0.273] | 0.262 [0.241, 0.284] |
| unconstrained, threshold sweep | LR | threshold 0.65 | 0.794 [0.792, 0.795] | 0.387 [0.353, 0.421] | 0.242 [0.230, 0.254] | 0.235 [0.214, 0.256] |
| unconstrained, threshold sweep | LR | threshold 0.70 | 0.785 [0.783, 0.786] | 0.375 [0.342, 0.407] | 0.220 [0.209, 0.232] | 0.214 [0.193, 0.236] |
| Reweighing (implemented here) | LR | threshold 0.50 | 0.791 [0.789, 0.793] | 0.055 [0.042, 0.070] | 0.105 [0.099, 0.111] | 0.717 [0.702, 0.731] |
| unconstrained, threshold sweep | HGB | threshold 0.30 | 0.756 [0.755, 0.758] | 0.217 [0.191, 0.246] | 0.286 [0.275, 0.297] | 0.461 [0.442, 0.481] |
| unconstrained, threshold sweep | HGB | threshold 0.35 | 0.774 [0.772, 0.775] | 0.241 [0.211, 0.272] | 0.284 [0.274, 0.294] | 0.425 [0.405, 0.445] |
| unconstrained, threshold sweep | HGB | threshold 0.40 | 0.788 [0.787, 0.790] | 0.260 [0.224, 0.294] | 0.277 [0.267, 0.287] | 0.393 [0.372, 0.415] |
| unconstrained, threshold sweep | HGB | threshold 0.45 | 0.798 [0.796, 0.799] | 0.284 [0.250, 0.318] | 0.269 [0.261, 0.281] | 0.361 [0.339, 0.381] |
| unconstrained, threshold sweep | HGB | threshold 0.50 | 0.805 [0.804, 0.807] | 0.315 [0.281, 0.350] | 0.263 [0.252, 0.277] | 0.330 [0.308, 0.353] |
| unconstrained, threshold sweep | HGB | threshold 0.55 | 0.808 [0.807, 0.810] | 0.332 [0.299, 0.366] | 0.254 [0.241, 0.268] | 0.303 [0.281, 0.326] |
| unconstrained, threshold sweep | HGB | threshold 0.60 | 0.809 [0.807, 0.810] | 0.362 [0.327, 0.395] | 0.248 [0.235, 0.260] | 0.270 [0.250, 0.295] |
| unconstrained, threshold sweep | HGB | threshold 0.65 | 0.805 [0.803, 0.806] | 0.367 [0.334, 0.404] | 0.236 [0.224, 0.248] | 0.243 [0.219, 0.266] |
| unconstrained, threshold sweep | HGB | threshold 0.70 | 0.797 [0.795, 0.798] | 0.366 [0.329, 0.398] | 0.221 [0.209, 0.233] | 0.218 [0.194, 0.241] |
| Reweighing (implemented here) | HGB | threshold 0.50 | 0.802 [0.801, 0.804] | 0.087 [0.073, 0.120] | 0.132 [0.127, 0.141] | 0.644 [0.627, 0.657] |
| Fairlearn CorrelationRemover | LR | alpha 0.25 | 0.794 [0.793, 0.796] | 0.169 [0.134, 0.200] | 0.195 [0.181, 0.210] | 0.501 [0.474, 0.529] |
| Fairlearn CorrelationRemover | LR | alpha 0.5 | 0.793 [0.791, 0.794] | 0.087 [0.060, 0.119] | 0.131 [0.120, 0.145] | 0.651 [0.619, 0.677] |
| Fairlearn CorrelationRemover | LR | alpha 0.75 | 0.790 [0.789, 0.792] | 0.075 [0.060, 0.090] | 0.084 [0.079, 0.089] | 0.771 [0.756, 0.785] |
| Fairlearn CorrelationRemover | LR | alpha 1.0 | 0.788 [0.786, 0.789] | 0.137 [0.122, 0.152] | 0.049 [0.043, 0.055] | 0.865 [0.849, 0.880] |
| Fairlearn ExponentiatedGradient (DemographicParity) | LR | eps 0.01 | 0.786 [0.785, 0.788] | 0.203 [0.187, 0.217] | 0.081 [0.070, 0.096] | 0.796 [0.765, 0.821] |
| Fairlearn ExponentiatedGradient (DemographicParity) | LR | eps 0.02 | 0.786 [0.785, 0.788] | 0.204 [0.189, 0.219] | 0.081 [0.071, 0.096] | 0.797 [0.764, 0.818] |
| Fairlearn ExponentiatedGradient (DemographicParity) | LR | eps 0.05 | 0.787 [0.785, 0.788] | 0.201 [0.185, 0.216] | 0.079 [0.067, 0.095] | 0.801 [0.764, 0.825] |
| Fairlearn ExponentiatedGradient (DemographicParity) | LR | eps 0.1 | 0.786 [0.785, 0.788] | 0.204 [0.189, 0.220] | 0.082 [0.070, 0.098] | 0.795 [0.760, 0.819] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | eps 0.01 | 0.786 [0.785, 0.788] | 0.053 [0.038, 0.068] | 0.103 [0.098, 0.108] | 0.723 [0.708, 0.736] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | eps 0.02 | 0.786 [0.785, 0.788] | 0.055 [0.041, 0.069] | 0.103 [0.098, 0.109] | 0.722 [0.707, 0.736] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | eps 0.05 | 0.786 [0.785, 0.788] | 0.053 [0.038, 0.068] | 0.103 [0.098, 0.109] | 0.723 [0.708, 0.737] |
| Fairlearn ExponentiatedGradient (EqualizedOdds) | LR | eps 0.1 | 0.787 [0.785, 0.788] | 0.054 [0.039, 0.070] | 0.103 [0.098, 0.109] | 0.721 [0.707, 0.736] |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.0 | 0.791 [0.790, 0.793] | 0.038 [0.031, 0.054] | 0.115 [0.110, 0.120] | 0.678 [0.664, 0.692] |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.01 | 0.792 [0.791, 0.794] | 0.046 [0.040, 0.064] | 0.121 [0.116, 0.127] | 0.671 [0.656, 0.684] |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.02 | 0.792 [0.791, 0.794] | 0.054 [0.047, 0.071] | 0.129 [0.124, 0.135] | 0.655 [0.640, 0.668] |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.05 | 0.793 [0.792, 0.795] | 0.082 [0.071, 0.103] | 0.148 [0.143, 0.154] | 0.605 [0.591, 0.617] |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.1 | 0.794 [0.793, 0.796] | 0.114 [0.101, 0.136] | 0.162 [0.158, 0.168] | 0.567 [0.553, 0.578] |
| error-parity relaxed thresholds (equalized_odds) | LR | tolerance 0.2 | 0.795 [0.793, 0.796] | 0.209 [0.189, 0.230] | 0.213 [0.203, 0.226] | 0.476 [0.459, 0.492] |
| Fairlearn ThresholdOptimizer (equalized_odds, strict) | LR | fit on dev | 0.791 [0.790, 0.793] | 0.038 [0.031, 0.055] | 0.114 [0.109, 0.119] | 0.678 [0.664, 0.692] |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.0 | 0.785 [0.784, 0.787] | 0.202 [0.185, 0.217] | 0.081 [0.064, 0.096] | 0.795 [0.761, 0.834] |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.01 | 0.786 [0.785, 0.788] | 0.191 [0.176, 0.206] | 0.070 [0.055, 0.086] | 0.816 [0.780, 0.853] |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.02 | 0.787 [0.786, 0.789] | 0.183 [0.167, 0.197] | 0.062 [0.055, 0.078] | 0.835 [0.796, 0.852] |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.05 | 0.790 [0.788, 0.791] | 0.153 [0.140, 0.168] | 0.090 [0.084, 0.095] | 0.756 [0.741, 0.770] |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.1 | 0.792 [0.791, 0.794] | 0.102 [0.087, 0.116] | 0.143 [0.138, 0.149] | 0.618 [0.604, 0.631] |
| error-parity relaxed thresholds (demographic_parity) | LR | tolerance 0.2 | 0.795 [0.793, 0.796] | 0.163 [0.149, 0.185] | 0.190 [0.185, 0.195] | 0.494 [0.482, 0.507] |
| Fairlearn ThresholdOptimizer (demographic_parity, strict) | LR | fit on dev | 0.785 [0.783, 0.787] | 0.208 [0.193, 0.223] | 0.087 [0.070, 0.102] | 0.782 [0.748, 0.819] |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.0 | 0.793 [0.791, 0.794] | 0.044 [0.036, 0.066] | 0.116 [0.111, 0.121] | 0.675 [0.661, 0.689] |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.01 | 0.802 [0.800, 0.803] | 0.050 [0.043, 0.064] | 0.120 [0.116, 0.126] | 0.659 [0.645, 0.673] |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.02 | 0.803 [0.801, 0.804] | 0.063 [0.053, 0.076] | 0.131 [0.126, 0.137] | 0.640 [0.625, 0.653] |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.05 | 0.802 [0.801, 0.804] | 0.093 [0.080, 0.107] | 0.154 [0.149, 0.159] | 0.597 [0.583, 0.610] |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.1 | 0.804 [0.802, 0.805] | 0.147 [0.134, 0.161] | 0.183 [0.178, 0.188] | 0.522 [0.509, 0.534] |
| error-parity relaxed thresholds (equalized_odds) | HGB | tolerance 0.2 | 0.806 [0.804, 0.807] | 0.207 [0.195, 0.226] | 0.215 [0.211, 0.220] | 0.437 [0.424, 0.447] |
| Fairlearn ThresholdOptimizer (equalized_odds, strict) | HGB | fit on dev | 0.793 [0.791, 0.794] | 0.040 [0.034, 0.062] | 0.116 [0.110, 0.121] | 0.676 [0.662, 0.691] |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.0 | 0.797 [0.796, 0.799] | 0.207 [0.193, 0.221] | 0.089 [0.073, 0.104] | 0.765 [0.732, 0.802] |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.01 | 0.797 [0.796, 0.799] | 0.199 [0.184, 0.214] | 0.080 [0.064, 0.095] | 0.787 [0.752, 0.825] |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.02 | 0.798 [0.796, 0.799] | 0.190 [0.176, 0.205] | 0.071 [0.059, 0.086] | 0.808 [0.772, 0.838] |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.05 | 0.800 [0.798, 0.801] | 0.163 [0.148, 0.176] | 0.089 [0.084, 0.095] | 0.755 [0.741, 0.770] |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.1 | 0.801 [0.799, 0.802] | 0.118 [0.104, 0.133] | 0.144 [0.138, 0.149] | 0.624 [0.610, 0.637] |
| error-parity relaxed thresholds (demographic_parity) | HGB | tolerance 0.2 | 0.805 [0.803, 0.806] | 0.205 [0.192, 0.220] | 0.214 [0.209, 0.219] | 0.439 [0.428, 0.451] |
| Fairlearn ThresholdOptimizer (demographic_parity, strict) | HGB | fit on dev | 0.797 [0.796, 0.799] | 0.207 [0.192, 0.220] | 0.088 [0.072, 0.102] | 0.768 [0.734, 0.805] |

</details>

### Check against Cruz & Hardt (ICLR 2024)

| Quantity | Paper | This pipeline | Note |
| --- | --- | --- | --- |
| ACSIncome rows | 1.6M | 1,664,500 (all groups) / 1,604,975 (four groups) |  |
| Constant-predictor accuracy (train / test) | 62.41% / 62.45% | 62.44% / 62.38% | Committed preprocessing notebook, two groups, 70/30 split |
| Unconstrained equalized-odds violation (four groups) | 0.38 (tuned LightGBM) | 0.395 [0.373, 0.416] | untuned HistGradientBoosting, not like-for-like |
| Unconstrained equalized-odds violation (two groups) | 0.16 (tuned LightGBM) | 0.174 [0.161, 0.185] | untuned HistGradientBoosting fitted on four groups, scored on White and Black test rows; the paper fits a two-group model; not like-for-like |
| Post-processed test accuracy / EOD (tolerance 0.0) | not reported | 0.787 [0.786, 0.788] / 0.011 [0.008, 0.031] | No ACSIncome table |
| Post-processed test accuracy / EOD (tolerance 0.05) | not reported | 0.810 [0.809, 0.811] / 0.055 [0.045, 0.076] | No ACSIncome table |

The paper reports ACSIncome results only as figures; no number was read off a figure.
