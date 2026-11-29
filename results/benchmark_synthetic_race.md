### Mitigation benchmark (95% CIs)

| Method | Accuracy | Disparate impact (min/max) | Dem. parity diff | Equalized odds diff | Uses attribute at predict | Note |
|---|---|---|---|---|---|---|
| Baseline scorecard (attribute as input) | 0.715 [0.685, 0.746] | 0.461 [0.367, 0.559] | 0.524 [0.423, 0.621] | 0.661 [0.509, 0.817] | Yes |  |
| Attribute-blind LR | 0.718 [0.689, 0.748] | 0.812 [0.692, 0.923] | 0.163 [0.062, 0.280] | 0.239 [0.102, 0.458] | No |  |
| Fairlearn CorrelationRemover (pre-processing) | 0.719 [0.689, 0.748] | 0.812 [0.692, 0.923] | 0.163 [0.062, 0.280] | 0.239 [0.102, 0.458] | No |  |
| Fairlearn ThresholdOptimizer, demographic parity (post-processing) | 0.718 [0.686, 0.749] | 0.789 [0.662, 0.909] | 0.180 [0.074, 0.307] | 0.211 [0.113, 0.438] | Yes |  |
| Reweighing, Kamiran-Calders (implemented here; pre-processing) | 0.716 [0.688, 0.748] | 0.812 [0.692, 0.923] | 0.163 [0.062, 0.280] | 0.239 [0.104, 0.458] | No |  |

Scored on all 800 held-out rows (20% split, seed 42), with 1,000 shared bootstrap resamples (seed 42).
Pass rules: DIR ≥ 0.8, DPD ≤ 0.1, EOD ≤ 0.1.
Accuracy is the fraction correct. DIR is min/max group selection rate, DPD is max minus min selection rate, and EOD is the larger of the group TPR and FPR ranges.
Intervals cover test-row sampling on one split; they do not cover refitting.