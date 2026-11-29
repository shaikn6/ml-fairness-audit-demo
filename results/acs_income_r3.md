### Round 3: dev-to-unused change vs state shift, and a fresh 2019 test

Round 3 used 200,000 training rows, 100,000 dev rows, 1,026,103 unused 2018 rows and 274,089 fresh 2019 rows. The refit reproduces the round-2 dev numbers exactly for 44 of 60 points; the other 16 (hgb_pp_eo0.0, hgb_pp_eo0.01, hgb_pp_eo0.02, lr_cr1.0, lr_pp_dp0.0, lr_pp_dp0.01, lr_pp_dp0.02, lr_pp_dp0.05, lr_pp_dp0.1, lr_pp_dp0.2, lr_pp_eo0.0, lr_pp_eo0.01, lr_pp_eo0.02, lr_pp_eo0.05, lr_pp_eo0.1, lr_pp_eo0.2) moved by at most 0.012 (most likely solver and linear-algebra numerics on a different CPU type), and every round-2 dev selection is unchanged.

**Dev-selected operating points**

| Constraint | Method | Setting | Dev accuracy | Dev gap | Unused-rows accuracy | Unused-rows gap | 2018 held-out states gap | 2019 held-out states accuracy | 2019 gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev eod <= 0.05 | Fairlearn CorrelationRemover / LR | alpha 0.75 | 0.798 [0.795, 0.800] | 0.039 [0.033, 0.064] | 0.797 [0.797, 0.798] | 0.057 [0.045, 0.069] | 0.075 [0.060, 0.090] | 0.788 [0.787, 0.790] | 0.090 [0.076, 0.105] |
| dev eod <= 0.05 | Fairlearn ExponentiatedGradient (EqualizedOdds) / LR | eps 0.02 | 0.794 [0.792, 0.797] | 0.024 [0.018, 0.055] | 0.794 [0.793, 0.795] | 0.038 [0.027, 0.049] | 0.055 [0.041, 0.069] | 0.785 [0.783, 0.786] | 0.070 [0.056, 0.086] |
| dev eod <= 0.05 | Fairlearn ExponentiatedGradient (EqualizedOdds, difference_bound sweep) / LR | difference_bound 0.02, eps 0.01 | 0.798 [0.795, 0.800] | 0.034 [0.024, 0.066] | 0.797 [0.797, 0.798] | 0.044 [0.035, 0.056] | not scored (method added after the 2018 test) | 0.789 [0.787, 0.790] | 0.090 [0.076, 0.104] |
| dev eod <= 0.05 | Fairlearn ThresholdOptimizer (equalized_odds, strict) / HGB | fit on dev | 0.798 [0.796, 0.801] | 0.019 [0.011, 0.053] | 0.796 [0.795, 0.796] | 0.045 [0.035, 0.056] | 0.040 [0.034, 0.062] | 0.789 [0.787, 0.790] | 0.046 [0.039, 0.069] |
| dev eod <= 0.05 | Fairlearn ThresholdOptimizer (equalized_odds, strict) / LR | fit on dev | 0.796 [0.794, 0.799] | 0.003 [0.007, 0.047] | 0.795 [0.794, 0.796] | 0.065 [0.052, 0.076] | 0.038 [0.031, 0.055] | 0.789 [0.787, 0.790] | 0.050 [0.040, 0.067] |
| dev eod <= 0.05 | Reweighing (implemented here) / LR | threshold 0.50 | 0.799 [0.796, 0.801] | 0.034 [0.023, 0.068] | 0.798 [0.798, 0.799] | 0.079 [0.068, 0.090] | 0.055 [0.042, 0.070] | 0.789 [0.787, 0.790] | 0.076 [0.063, 0.092] |
| dev eod <= 0.05 | error-parity relaxed thresholds (equalized_odds) / HGB | tolerance 0.02 | 0.809 [0.806, 0.811] | 0.023 [0.017, 0.054] | 0.808 [0.807, 0.809] | 0.067 [0.056, 0.079] | 0.063 [0.053, 0.076] | 0.800 [0.798, 0.801] | 0.064 [0.055, 0.079] |
| dev eod <= 0.05 | error-parity relaxed thresholds (equalized_odds) / LR | tolerance 0.02 | 0.800 [0.798, 0.802] | 0.020 [0.016, 0.058] | 0.799 [0.798, 0.800] | 0.086 [0.075, 0.098] | 0.054 [0.047, 0.071] | 0.791 [0.789, 0.792] | 0.059 [0.054, 0.082] |
| dev dpd <= 0.05 | Fairlearn ExponentiatedGradient (DemographicParity) / LR | eps 0.01 | 0.794 [0.791, 0.796] | 0.024 [0.011, 0.041] | 0.793 [0.792, 0.794] | 0.024 [0.019, 0.028] | 0.081 [0.070, 0.096] | 0.785 [0.783, 0.786] | 0.093 [0.078, 0.108] |
| dev dpd <= 0.05 | Fairlearn ExponentiatedGradient (DemographicParity, difference_bound sweep) / LR | difference_bound 0.02, eps 0.01 | 0.795 [0.792, 0.797] | 0.043 [0.027, 0.059] | 0.794 [0.793, 0.795] | 0.043 [0.039, 0.049] | not scored (method added after the 2018 test) | 0.785 [0.784, 0.787] | 0.084 [0.073, 0.097] |
| dev dpd <= 0.05 | Fairlearn ThresholdOptimizer (demographic_parity, strict) / HGB | fit on dev | 0.805 [0.802, 0.807] | 0.004 [0.003, 0.025] | 0.802 [0.802, 0.803] | 0.021 [0.017, 0.027] | 0.088 [0.072, 0.102] | 0.794 [0.792, 0.795] | 0.098 [0.082, 0.114] |
| dev dpd <= 0.05 | Fairlearn ThresholdOptimizer (demographic_parity, strict) / LR | fit on dev | 0.794 [0.791, 0.796] | 0.002 [0.003, 0.023] | 0.793 [0.792, 0.794] | 0.020 [0.015, 0.025] | 0.087 [0.070, 0.102] | 0.784 [0.782, 0.785] | 0.097 [0.081, 0.114] |
| dev dpd <= 0.05 | error-parity relaxed thresholds (demographic_parity) / HGB | tolerance 0.02 | 0.806 [0.803, 0.808] | 0.020 [0.015, 0.040] | 0.804 [0.803, 0.805] | 0.040 [0.035, 0.044] | 0.071 [0.059, 0.086] | 0.795 [0.793, 0.796] | 0.079 [0.063, 0.093] |
| dev dpd <= 0.05 | error-parity relaxed thresholds (demographic_parity) / LR | tolerance 0.02 | 0.795 [0.793, 0.798] | 0.020 [0.015, 0.039] | 0.794 [0.794, 0.795] | 0.041 [0.036, 0.045] | 0.062 [0.055, 0.078] | 0.785 [0.784, 0.787] | 0.078 [0.064, 0.095] |

**ExponentiatedGradient: eps sweep (round 2) vs difference_bound sweep (round 3), dev rows**

| Key | Setting | Dev accuracy | Dev DPD | Dev EOD |
| --- | --- | --- | --- | --- |
| lr_egb_dp0.01 | difference_bound 0.01, eps 0.01 | 0.794 [0.791, 0.796] | 0.024 [0.011, 0.041] | 0.154 [0.141, 0.186] |
| lr_egb_dp0.02 | difference_bound 0.02, eps 0.01 | 0.795 [0.792, 0.797] | 0.043 [0.027, 0.059] | 0.137 [0.125, 0.161] |
| lr_egb_dp0.05 | difference_bound 0.05, eps 0.01 | 0.797 [0.794, 0.799] | 0.102 [0.088, 0.118] | 0.083 [0.073, 0.109] |
| lr_egb_dp0.1 | difference_bound 0.1, eps 0.01 | 0.800 [0.797, 0.802] | 0.204 [0.189, 0.220] | 0.140 [0.115, 0.164] |
| lr_egb_eo0.01 | difference_bound 0.01, eps 0.01 | 0.794 [0.792, 0.797] | 0.134 [0.115, 0.153] | 0.025 [0.017, 0.059] |
| lr_egb_eo0.02 | difference_bound 0.02, eps 0.01 | 0.798 [0.795, 0.800] | 0.132 [0.116, 0.150] | 0.034 [0.024, 0.066] |
| lr_egb_eo0.05 | difference_bound 0.05, eps 0.01 | 0.799 [0.797, 0.801] | 0.175 [0.157, 0.194] | 0.073 [0.050, 0.096] |
| lr_egb_eo0.1 | difference_bound 0.1, eps 0.01 | 0.801 [0.799, 0.804] | 0.246 [0.228, 0.264] | 0.166 [0.140, 0.189] |
| lr_eg_dp0.01 | eps 0.01 | 0.794 [0.791, 0.796] | 0.024 [0.011, 0.041] | 0.154 [0.141, 0.186] |
| lr_eg_dp0.02 | eps 0.02 | 0.793 [0.791, 0.796] | 0.021 [0.011, 0.040] | 0.164 [0.143, 0.194] |
| lr_eg_dp0.05 | eps 0.05 | 0.794 [0.791, 0.796] | 0.020 [0.009, 0.038] | 0.153 [0.141, 0.180] |
| lr_eg_dp0.1 | eps 0.1 | 0.794 [0.791, 0.796] | 0.023 [0.012, 0.041] | 0.161 [0.144, 0.192] |
| lr_eg_eo0.01 | eps 0.01 | 0.794 [0.792, 0.797] | 0.134 [0.115, 0.153] | 0.025 [0.017, 0.059] |
| lr_eg_eo0.02 | eps 0.02 | 0.794 [0.792, 0.797] | 0.134 [0.117, 0.152] | 0.024 [0.018, 0.055] |
| lr_eg_eo0.05 | eps 0.05 | 0.794 [0.792, 0.797] | 0.137 [0.118, 0.155] | 0.023 [0.017, 0.056] |
| lr_eg_eo0.1 | eps 0.1 | 0.794 [0.792, 0.797] | 0.134 [0.117, 0.153] | 0.025 [0.017, 0.057] |

Settings are tuned on dev rows. Post-processing is also fitted on dev, so its dev scores are in-sample. Unused rows are out-of-sample rows from the same 40 states. The 2018 and 2019 columns cover the 10 held-out states. The change from dev to unused mixes in-sample fitting with the dev rows being a low-gap draw: models with nothing fitted on dev (unconstrained thresholds, Reweighing) rise by a similar amount, so this change alone does not show in-sample optimism. The change from unused to held-out states shows state shift and, for 2019, year shift.