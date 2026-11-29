### Mitigation benchmark (95% CIs)

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict | Note |
|---|---|---|---|---|---|---|
| Baseline scorecard (attribute as input) | 0.826 [0.818, 0.834] | 0.178 [0.146, 0.213] | 0.163 [0.150, 0.174] | 0.249 [0.198, 0.296] | Yes |  |
| Attribute-blind LR | 0.816 [0.808, 0.823] | 0.523 [0.458, 0.593] | 0.075 [0.062, 0.088] | 0.039 [0.006, 0.092] | No |  |
| Fairlearn CorrelationRemover (pre-processing) | 0.805 [0.797, 0.813] | 0.941 [0.840, 0.997] | 0.007 [0.000, 0.020] | 0.118 [0.062, 0.175] | No |  |
| Fairlearn ThresholdOptimizer, demographic parity (post-processing) | 0.802 [0.794, 0.810] | 0.936 [0.831, 0.996] | 0.007 [0.000, 0.021] | 0.140 [0.084, 0.199] | Yes |  |
| Reweighing, Kamiran-Calders (implemented here; pre-processing) | 0.816 [0.808, 0.823] | 0.545 [0.477, 0.620] | 0.069 [0.056, 0.082] | 0.020 [0.003, 0.075] | No |  |

Scored on all 9,769 held-out rows (20% split, seed 42), with 1,000 shared bootstrap resamples (seed 42).
Pass rules: DIR ≥ 0.8, DPD ≤ 0.1, EOD ≤ 0.1.
Accuracy is the fraction correct. DIR is min/max group selection rate, DPD is max minus min selection rate, and EOD is the larger of the group TPR and FPR ranges.
Intervals cover test-row sampling on one split; they do not cover refitting.