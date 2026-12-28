[![CI](https://github.com/shaikn6/ml-fairness-audit-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/shaikn6/ml-fairness-audit-demo/actions/workflows/ci.yml)
**Source:** github.com/shaikn6/ml-fairness-audit-demo


# ⚖️ ML Fairness Audit

**Audits a classifier for disparate impact, and tests the usual mitigations on fresh census data.** On ACSIncome, 14 method settings were picked on dev rows to keep an equalized-odds or demographic-parity gap at or below 0.05. On a fresh test (2019 census rows from 10 held-out states, frozen on the hub before scoring and scored once) only one point estimate stays at or below 0.05 (Fairlearn's strict equalized-odds ThresholdOptimizer on gradient boosting, 0.046), and for 12 of the 14 the whole 95% interval lies above it. Scoring the same models on 1,026,103 unused rows of the training states separates the two causes only in part: the equalized-odds gap also rises there, by 0.03 to 0.07 for post-processing fitted on dev and by 0.04 to 0.05 for models with nothing fitted on dev (unconstrained models, Reweighing), so the dev rows are a low-gap draw and that rise is not evidence of in-sample optimism; for the demographic-parity points the miss appears only in other states (state shift). The audit's FAIL verdict is calibrated by a frozen simulation (`results/calibration.md`): it keeps false FAILs at or below 0.029 whenever no threshold is truly breached, and reports its detection rate for planted disparities, which is high for large groups and low for groups under 100 rows. On Adult `sex × race`, Female / Black (disparate impact 0.081) FAILs; tiny groups whose breach cannot be confirmed are INCONCLUSIVE (`results/audits.md`).

What is in the Space:

- **Sample dataset / Upload CSV.** Fits a logistic scorecard (scaled features, protected attribute as an input) on 80% of rows and audits its predictions on the **20% held-out rows only**. Each group gets disparate impact, demographic-parity and equalized-odds gaps against the largest group, with bootstrap intervals corrected for the number of groups. The mitigation panel shows before, after and the paired difference with 95% intervals. Each tab shows its own results.
- **Benchmark all mitigations.** Baseline, attribute-blind model and the three dropdown mitigations on all held-out rows, with 95% intervals.
- **Compare with Fairlearn.** Eight methods on UCI Adult, with paired bootstrap differences against Reweighing.
- **Verdict calibration.** False-FAIL and detection rates of the verdict rule in simulation (old and new rule on the same simulated data).
- **Fresh data: ACSIncome.** Accuracy-vs-disparity trade-off curves for every method on held-out states, the round-3 table (dev vs unused rows vs held-out states, and the 2019 test), plus a check against Cruz & Hardt (ICLR 2024).

## Verdict rules

| Metric | Meaning | Pass rule |
|---|---|---|
| **Disparate Impact Ratio** | group approval ÷ approval of the largest group | ≥ 0.80 (four-fifths rule of thumb, EEOC Uniform Guidelines, 29 CFR 1607.4(D)) |
| **Demographic Parity Difference** | gap in approval rate vs the largest group | ≤ 0.10 |
| **Equalized Odds Difference** | larger of the TPR and FPR gaps vs the largest group | ≤ 0.10 |

The four-fifths rule is an EEOC employment-selection guideline used here as a screening signal. A FAIL means "review this"; it is not a legal finding under the EEOC guidelines, ECOA or any other law.

A group whose point estimate breaches a threshold is **FAIL** only when the breach is confirmed, otherwise **INCONCLUSIVE**:

- The interval must clear the threshold. Intervals are percentile bootstrap intervals (4,000 draws) at level 1 - 0.05 / (number of non-reference groups), a Bonferroni correction because every group is tested.
- Equalized-odds breaches also need at least 30 rows of each label in the group (TPR and FPR are estimated from the labels alone).
- Disparate-impact and demographic-parity breaches need no labels, but they must also clear an exact (Clopper-Pearson) bound on the group's own selection rate, because the percentile bootstrap is too narrow for groups with few rows.

The reference is the **largest group**, not the highest-rate group as in the four-fifths convention; a ratio above 1.0 means the group is approved more often than the reference. Summary tables (Compare, Benchmark, mitigation panel, ACSIncome) instead report the **min/max selection-rate ratio across all groups**, a model-level number; the audit summary shows both.

**How well does the rule decide?** (`results/calibration.md`, frozen run.) The seeds, scenarios, target and the sha256 of the scoring code were written to `frozen/calibration_round3.sha256.txt` and uploaded to the hub (commit recorded in the file) before the run; the rule itself was chosen on other seeds. Each simulated data set is audited by the previous (round-2) rule and the current rule.

- False FAIL when nothing is truly breached (true DI ≥ 0.8), current rule: at most 0.029 in every scenario (target ≤ 0.05). At a true DI of exactly 0.80 it is 0.029 [0.020, 0.041] with two groups (nominal 0.025) and 0.020 with Adult sex × race group sizes. The round-2 rule gave 0.124 [0.105, 0.146] in that Adult-sized boundary scenario, so it did not meet the target there.
- Detection (power), share of planted groups that FAIL, current rule vs round-2 rule. Two groups (500-row minority): 0.996 / 0.881 / 0.319 at true DI 0.5 / 0.6 / 0.7 (round 2: 0.996 / 0.881 / 0.307). Adult sizes, groups of 400+ rows: 0.984 / 0.745 / 0.274 (round 2: 0.996 / 0.927 / 0.525); 100-399 rows: 0.424 / 0.140 / 0.018 (round 2: 0.005 / 0.159 / 0.098); under 100 rows: 0.051 / 0.017 / 0.004 (round 2: 0 / 0 / 0). The correction costs power on large groups at DI 0.6-0.7; dropping the label minimum for selection-rate checks gains it on mid-sized groups at DI 0.5.
- INCONCLUSIVE is common when groups are small: with no disparity and Adult sizes, 29% to 37% of non-reference groups are INCONCLUSIVE under either rule (a noisy point estimate breaches but cannot be confirmed). That is the honest answer for groups of 34 to 104 rows.
- Interval coverage is below nominal for small groups: the corrected intervals cover every group's DIR and DPD together in 0.938 (2 groups) and 0.916 (5 groups, smallest 80 rows) of simulations, against 0.95; per-group 95% intervals cover 0.919 to 0.952.

<!-- BEGIN results/calibration.md -->
# Verdict calibration

Frozen run: 1,000 simulated data sets per scenario, seeds 7300-7314 (frozen in `frozen/calibration_round3.sha256.txt` before the run; the rule was chosen on other seeds). Every data set is audited by all four rules. Cells: rate [95% Wilson interval].

Rules: **Round-2 rule** = 30 rows of each label for every check, per-group 95% intervals. **EOD-only minimum** = the 30-label minimum applies only to equalized odds. **+ Bonferroni** = intervals at level 1 - 0.05 / (non-reference groups), 4,000 draws. **Current** = also requires the exact binomial bound on the group's own selection rate to clear the threshold.

## False FAIL: no threshold truly breached (true DI >= 0.8)

Share of simulations with at least one FAIL. Target for the current rule: at most 0.05.

| Scenario | True DI | Round-2 rule | EOD-only minimum | + Bonferroni | Current (+ exact guard) |
|---|---|---|---|---|---|
| two groups (2,000 + 500 rows) | 0.80 | 0.029 [0.020, 0.041] | 0.029 [0.020, 0.041] | 0.029 [0.020, 0.041] | 0.029 [0.020, 0.041] |
| two groups (2,000 + 500 rows) | 0.90 | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] |
| two groups (2,000 + 500 rows) | 1.00 | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.004] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.80 | 0.124 [0.105, 0.146] | 0.306 [0.278, 0.335] | 0.055 [0.042, 0.071] | 0.020 [0.013, 0.031] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.90 | 0.009 [0.005, 0.017] | 0.074 [0.059, 0.092] | 0.009 [0.005, 0.017] | 0.003 [0.001, 0.009] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 1.00 | 0.004 [0.002, 0.010] | 0.023 [0.015, 0.034] | 0.001 [0.000, 0.006] | 0.000 [0.000, 0.004] |
| null, Adult sizes, base rate 0.24 | 1.00 | 0.005 [0.002, 0.012] | 0.068 [0.054, 0.085] | 0.019 [0.012, 0.029] | 0.000 [0.000, 0.004] |
| null, 3,000 + 11 x 110 rows (about 33 positives each) | 1.00 | 0.023 [0.015, 0.034] | 0.033 [0.024, 0.046] | 0.002 [0.001, 0.007] | 0.001 [0.000, 0.006] |

At a true DI of exactly 0.80 the nominal one-sided rate is 0.025. Two groups give 0.029 under the current rule (the correction changes nothing with one comparison).

## Detection rate: planted disparity (true DI < 0.8)

Share of planted (non-reference) groups that FAIL, by group size. Every non-reference group has the planted DI; true equalized-odds gap 0.

| Scenario | True DI | Groups | Round-2 rule | EOD-only minimum | + Bonferroni | Current (+ exact guard) |
|---|---|---|---|---|---|---|
| two groups (2,000 + 500 rows) | 0.50 | groups of 400+ rows | 0.996 [0.990, 0.998] | 0.996 [0.990, 0.998] | 0.996 [0.990, 0.998] | 0.996 [0.990, 0.998] |
| two groups (2,000 + 500 rows) | 0.60 | groups of 400+ rows | 0.881 [0.859, 0.900] | 0.881 [0.859, 0.900] | 0.881 [0.859, 0.900] | 0.881 [0.859, 0.900] |
| two groups (2,000 + 500 rows) | 0.70 | groups of 400+ rows | 0.307 [0.279, 0.336] | 0.307 [0.279, 0.336] | 0.319 [0.291, 0.349] | 0.319 [0.291, 0.349] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.50 | groups of 400+ rows | 0.996 [0.993, 0.998] | 0.999 [0.998, 1.000] | 0.987 [0.983, 0.991] | 0.984 [0.979, 0.988] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.50 | groups of 100-399 rows | 0.005 [0.003, 0.009] | 0.778 [0.760, 0.796] | 0.534 [0.513, 0.556] | 0.424 [0.403, 0.446] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.50 | groups under 100 rows | 0.000 [0.000, 0.001] | 0.382 [0.367, 0.397] | 0.148 [0.138, 0.160] | 0.051 [0.045, 0.059] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.60 | groups of 400+ rows | 0.927 [0.917, 0.935] | 0.927 [0.917, 0.935] | 0.769 [0.754, 0.784] | 0.745 [0.729, 0.760] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.60 | groups of 100-399 rows | 0.159 [0.144, 0.176] | 0.458 [0.436, 0.479] | 0.205 [0.188, 0.224] | 0.140 [0.125, 0.155] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.60 | groups under 100 rows | 0.000 [0.000, 0.001] | 0.216 [0.203, 0.229] | 0.067 [0.060, 0.075] | 0.017 [0.013, 0.021] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.70 | groups of 400+ rows | 0.525 [0.507, 0.543] | 0.525 [0.507, 0.543] | 0.287 [0.271, 0.303] | 0.274 [0.259, 0.291] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.70 | groups of 100-399 rows | 0.098 [0.086, 0.112] | 0.164 [0.148, 0.181] | 0.041 [0.033, 0.050] | 0.018 [0.013, 0.025] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.70 | groups under 100 rows | 0.000 [0.000, 0.001] | 0.101 [0.092, 0.111] | 0.023 [0.019, 0.028] | 0.004 [0.003, 0.007] |

## INCONCLUSIVE share per group

Share of non-reference groups whose point estimate breaches a threshold without confirmation.

| Scenario | True DI | Round-2 rule | EOD-only minimum | + Bonferroni | Current (+ exact guard) |
|---|---|---|---|---|---|
| two groups (2,000 + 500 rows) | 0.50 | 0.004 [0.002, 0.010] | 0.004 [0.002, 0.010] | 0.004 [0.002, 0.010] | 0.004 [0.002, 0.010] |
| two groups (2,000 + 500 rows) | 0.60 | 0.119 [0.100, 0.141] | 0.119 [0.100, 0.141] | 0.119 [0.100, 0.141] | 0.119 [0.100, 0.141] |
| two groups (2,000 + 500 rows) | 0.70 | 0.643 [0.613, 0.672] | 0.643 [0.613, 0.672] | 0.631 [0.601, 0.660] | 0.631 [0.601, 0.660] |
| two groups (2,000 + 500 rows) | 0.80 | 0.503 [0.472, 0.534] | 0.503 [0.472, 0.534] | 0.503 [0.472, 0.534] | 0.503 [0.472, 0.534] |
| two groups (2,000 + 500 rows) | 0.90 | 0.097 [0.080, 0.117] | 0.097 [0.080, 0.117] | 0.097 [0.080, 0.117] | 0.097 [0.080, 0.117] |
| two groups (2,000 + 500 rows) | 1.00 | 0.011 [0.006, 0.020] | 0.011 [0.006, 0.020] | 0.011 [0.006, 0.020] | 0.011 [0.006, 0.020] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.50 | 0.664 [0.654, 0.673] | 0.321 [0.312, 0.331] | 0.483 [0.473, 0.494] | 0.552 [0.541, 0.562] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.60 | 0.635 [0.625, 0.645] | 0.473 [0.463, 0.483] | 0.648 [0.638, 0.657] | 0.693 [0.683, 0.702] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.70 | 0.708 [0.699, 0.718] | 0.649 [0.639, 0.659] | 0.791 [0.782, 0.799] | 0.808 [0.800, 0.816] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.80 | 0.629 [0.619, 0.639] | 0.605 [0.595, 0.615] | 0.637 [0.627, 0.647] | 0.641 [0.631, 0.651] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 0.90 | 0.373 [0.363, 0.383] | 0.366 [0.356, 0.376] | 0.373 [0.363, 0.383] | 0.374 [0.364, 0.384] |
| Adult sex x race sizes (10 groups, 5,747 to 34 rows) | 1.00 | 0.287 [0.278, 0.297] | 0.285 [0.276, 0.294] | 0.287 [0.278, 0.297] | 0.288 [0.278, 0.297] |
| null, Adult sizes, base rate 0.24 | 1.00 | 0.373 [0.363, 0.383] | 0.366 [0.356, 0.376] | 0.372 [0.362, 0.382] | 0.374 [0.364, 0.384] |
| null, 3,000 + 11 x 110 rows (about 33 positives each) | 1.00 | 0.315 [0.307, 0.324] | 0.314 [0.306, 0.323] | 0.317 [0.309, 0.326] | 0.317 [0.309, 0.326] |

## Interval coverage

| Design | Group | Check | Coverage |
|---|---|---|---|
| 2 groups | 01 | per-group 95% DIR coverage | 0.947 [0.931, 0.959] |
| 2 groups | 01 | per-group 95% DPD coverage | 0.950 [0.935, 0.962] |
| 2 groups | all | corrected intervals cover every group's DIR and DPD | 0.938 [0.921, 0.951] |
| 5 groups | 01 | per-group 95% DIR coverage | 0.930 [0.912, 0.944] |
| 5 groups | 01 | per-group 95% DPD coverage | 0.935 [0.918, 0.949] |
| 5 groups | 02 | per-group 95% DIR coverage | 0.946 [0.930, 0.958] |
| 5 groups | 02 | per-group 95% DPD coverage | 0.945 [0.929, 0.958] |
| 5 groups | 03 | per-group 95% DIR coverage | 0.949 [0.934, 0.961] |
| 5 groups | 03 | per-group 95% DPD coverage | 0.952 [0.937, 0.964] |
| 5 groups | 04 | per-group 95% DIR coverage | 0.919 [0.900, 0.934] |
| 5 groups | 04 | per-group 95% DPD coverage | 0.924 [0.906, 0.939] |
| 5 groups | all | corrected intervals cover every group's DIR and DPD | 0.916 [0.897, 0.932] |

Nominal coverage is 0.95 for every row.
<!-- END results/calibration.md -->

## Fresh held-out data: ACSIncome

Data: ACS PUMS 2018 1-Year person files via [folktables](https://github.com/socialfoundations/folktables) (ACSIncome task: income above $50,000; protected attribute RAC1P, four largest groups as in Cruz & Hardt). `scripts/acs_build.py` downloads all 51 files, draws 10 held-out states with a fixed seed and writes the split ids; their sha256 are in `frozen/acs_income_heldout_states.sha256.txt` with every sweep grid and the dev-only selection rule. That file was committed together with the results, so its claim to predate every model fit cannot be proven from history; `frozen/acs_income_heldout_states.note-2026-11-25.txt` records what can be checked (the data and split ids were on the hub before the first fit; the grids cannot be dated). `scripts/acs_eval.py` fits on 200,000 train rows from the other 40 states, fits post-processing and picks every operating point on 100,000 dev rows, and scored the held-out states once. Methods: unconstrained LR and HistGradientBoosting (threshold sweep), Reweighing (implemented here), Fairlearn CorrelationRemover (alpha sweep), ExponentiatedGradient DP/EO (eps sweep; round 3 adds a difference_bound sweep), ThresholdOptimizer DP/EO, and error-parity relaxed post-processing (tolerance sweep, the method of Cruz & Hardt). Pins: `scripts/requirements-acs.txt` (error-parity needs numpy < 2, so it is a separate environment from the Space).

Findings on the 2018 held-out states (scored once in round 2; reported unchanged):

- Unconstrained models have large gaps: equalized-odds difference 0.315 to 0.329 and demographic-parity difference 0.263 to 0.277 at threshold 0.5.
- Every dev-selected point cuts its targeted gap several-fold, but only Fairlearn's strict equalized-odds ThresholdOptimizer (LR and HGB) stays at or below 0.05 on the held-out states (point estimates 0.038 and 0.040); the five demographic-parity points land between 0.062 and 0.088.
- Relaxed post-processing of HistGradientBoosting is the most accurate equalized-odds point (0.803), with a gap of 0.063 [0.053, 0.076]. Per state its gap ranges from 0.068 to 0.369, but small states have few Black, Asian and Other rows, so much of that spread is sampling noise; the intervals above cover row sampling only, not the choice of states.
- Reweighing, the method implemented here, is competitive on ACSIncome race with logistic regression (equalized-odds gap 0.055 at accuracy 0.791), unlike on Adult.

<!-- BEGIN results/acs_income.md -->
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
<!-- END results/acs_income.md -->

**Round 3 (`results/acs_income_r3.md`).** Two new sets were frozen before scoring (`frozen/acs_round3.sha256.txt`, with the hub commit): the 1,026,103 rows of the 40 training states used for neither train nor dev, and ACS PUMS 2019 rows of the same 10 held-out states (274,089 rows; `scripts/acs_round3_sets.py`; RELP is recoded from the 2019 variable RELSHIPP). `scripts/acs_eval.py --mode r3` refits every method on the same train rows, never loads the 2018 test ids, and scored both sets once. The 2018 test states are used up, so the new sweep below was not scored on them.

- The refit reproduces 44 of the 60 round-2 dev points exactly; 15 error-parity points and CorrelationRemover alpha 1.0 moved by at most 0.012, and every dev selection is unchanged.
- Dev-to-unused change vs state shift. The equalized-odds gap of post-processing fitted on dev rises on unseen rows of the same states: dev gap 0.020 / 0.023 / 0.003 becomes 0.086 / 0.067 / 0.065 on the unused rows (error-parity LR, error-parity HGB, strict ThresholdOptimizer LR). This does not show in-sample optimism, because models with nothing fitted on dev rise by a similar amount (unconstrained LR at threshold 0.5 from 0.362 to 0.412, Reweighing LR from 0.034 to 0.079): the dev rows are a low-gap draw. The held-out states are no worse than the unused rows (2019: 0.059 / 0.064 / 0.050). Demographic-parity points stay at or below 0.043 on the unused rows and miss only in other states (2019: 0.078 to 0.098): that is state shift.
- ExponentiatedGradient: the round-2 eps sweep left the constraint bound at Fairlearn's default 0.01, so it was flat (dev DPD 0.020 to 0.024). Sweeping `difference_bound` (0.01 to 0.1, eps 0.01) moves dev DPD from 0.024 to 0.204 and dev EOD from 0.025 to 0.166. The dev rule picks bound 0.02 for both constraints; accuracy rises by at most 0.004, and the 2019 gaps are 0.090 (EO) and 0.084 (DP).
- 2019 test: only strict equalized-odds ThresholdOptimizer stays near the target (HGB 0.046 [0.039, 0.069], LR 0.050 [0.040, 0.067]); for 12 of the 14 selected points the interval lies above 0.05. Across the 60 points scored on both, 2019 accuracy differs from 2018 test-state accuracy by -0.012 to +0.007.

<!-- BEGIN results/acs_income_r3.md -->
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
<!-- END results/acs_income_r3.md -->

The two "paper" values for equalized-odds violation come from the text of Cruz & Hardt for their tuned LightGBM; this pipeline uses an untuned HistGradientBoosting model, so only the data-level rows (row count, constant-predictor accuracy) are like-for-like. The row count matches folktables exactly (1,664,500 ACSIncome rows); the constant-predictor accuracy differs by under 0.1 percentage point because the split depends on row order.

## UCI Adult (reused data)

The Adult rows (48,842; Becker & Kohavi 1996, CC BY 4.0) were used in earlier versions of this demo, so every Adult number is a reused-data result, not a fresh held-out test. The bundled `data/adult_income.csv` holds the 5 numeric features used by the audit tabs; `data/adult_full.csv` (built by `scripts/build_adult_full.py` from OpenML data id 1590, sha256 `ee1ea7fea156ce75515ac53bd5626bf700b4e6bae1d455282bd6fe5cfe06b95d`) adds the categorical features for the stronger base models.

**Do the conclusions hold with stronger models?** Same split and methods with the 5 numeric features and LR, with all features one-hot and LR, and with all features and HistGradientBoosting:

With all features, the conclusions change. (1) On `sex`, dropping the attribute barely helps (disparate impact 0.304 with it, 0.320 without, LR; 0.308 and 0.307 with HGB), because features such as relationship act as proxies. (2) Reweighing then helps more (0.584 LR, 0.547 HGB) but raises the equalized-odds gap from 0.078 (attribute-blind LR) to 0.135, and to 0.129 with HGB. (3) ThresholdOptimizer DP still has a high disparate impact (0.952 LR, 0.978 HGB), but its equalized-odds gap grows to 0.341 and 0.333. On `race`, Reweighing is below the attribute-blind model with LR (0.355 vs 0.375) and above it with HGB (0.417 vs 0.395). HGB is the most accurate base in every row (0.853 to 0.877). Disparate impact here is the min/max selection-rate ratio across groups. Point estimates only; the interval tables are in `results/comparison_full_*.md`. Since round 3 the Compare tab uses the same held-out rows and the same scorecard as the audit tab, so all Adult comparison numbers were regenerated.

<!-- BEGIN results/comparison_bases.md -->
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
<!-- END results/comparison_bases.md -->

**Benchmark button (Adult, sex):**

<!-- BEGIN results/benchmark_adult_sex.md -->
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
<!-- END results/benchmark_adult_sex.md -->

Full per-attribute comparisons with paired differences are in `results/comparison_*.md` and the Compare tab; the spread over 5 re-splits is in `results/comparison_seeds.md`.

## Limits

- The audit fits its own logistic scorecard; it does not load your model. Uploads: at most 100,000 rows, a 0/1 label and numeric features.
- Intervals cover row sampling on one split, not refitting or the choice of held-out states. Percentile intervals on gaps near zero can exclude the point estimate.
- ThresholdOptimizer (both variants) and the attribute-input scorecard use the protected attribute at prediction time; the other methods do not.
- On ACSIncome, ExponentiatedGradient is fitted on LR only (with HistGradientBoosting it was too slow for the CPU budget); the difference_bound sweep exists only from round 3 and was scored on the 2019 rows, not the 2018 test states.
- The verdict intervals under-cover small groups (joint coverage 0.916 against 0.95 with a smallest group of 80 rows), and the rule has little power for groups under 100 rows.
- The 2019 test reuses the 10 held-out states with a new year of respondents, so it tests the same state shift plus a one-year shift; incomes are in nominal dollars.
- Paired comparisons in the Compare tab are starred one by one, with no multiple-comparison correction.
- The synthetic loan data has its bias planted by the generator that also produces its benchmark rows.

Measured wall times (`results/timings.md`):

<!-- BEGIN results/timings.md -->
| Dataset | Attribute | Mitigation | Wall seconds | Machine note |
|---|---|---|---|---|
| UCI Adult Income (real) | sex | none | 0.156 | HF Jobs cpu-upgrade |
| UCI Adult Income (real) | race | none | 0.176 | HF Jobs cpu-upgrade |
| UCI Adult Income (real) | sex × race | none | 0.328 | HF Jobs cpu-upgrade |
| Synthetic loan data | race | none | 0.068 | HF Jobs cpu-upgrade |
| Synthetic loan data | gender | none | 0.050 | HF Jobs cpu-upgrade |
| UCI Adult Income (real) | sex | correlation_remover | 0.318 | HF Jobs cpu-upgrade |
| UCI Adult Income (real) | sex | threshold_optimizer | 0.341 | HF Jobs cpu-upgrade |
| UCI Adult Income (real) | sex | reweighing | 0.191 | HF Jobs cpu-upgrade |
<!-- END results/timings.md -->

## Reproduce

```bash
pip install -r requirements.txt
python scripts/build_adult_full.py   # data/adult_full.csv from OpenML
python scripts/reproduce.py          # Adult tables, benchmarks, audits, calibration, timings, ACS report
pytest -q
# ACSIncome (separate pinned environment, about 40 minutes on 8 CPUs)
pip install -r scripts/requirements-acs.txt
python scripts/acs_build.py --out acs_data
python scripts/acs_eval.py --data acs_data --mode test        # 2018 test states (used up)
python scripts/acs_cruz_hardt.py --data acs_data
python scripts/acs_round3_sets.py --data acs_data --out acs_r3  # unused rows + 2019 held-out states
python scripts/acs_eval.py --data acs_data --mode r3 --r3-data acs_r3
python scripts/acs_verify.py --rebuild --dir rebuilt           # rebuild from census.gov and check every frozen hash
```

`tests/test_reproduce.py` re-runs the Adult comparison and checks it against the saved JSON, and checks that every table above equals its results file. `tests/test_acs_report.py` checks the ACS report against its JSON, the frozen sha256 file and the dev-only selection rule. `tests/test_calibration.py` checks the frozen calibration run against its target and re-runs one frozen scenario exactly; `tests/test_frozen.py` checks every frozen code hash and hub proof.

**Data files.** The hashed ACS files are too large for the Space. They are in the private dataset `9mark9/push10-scratch` (folders `ml-fairness-audit-demo/acs` and `ml-fairness-audit-demo/acs_r3`); `scripts/acs_verify.py --rebuild` rebuilds them from census.gov and checks them. In round 3 a rebuild reproduced every frozen sha256, including the .csv.gz files.

---

Source: the Files tab of this Space · Contact: github.com/shaikn6/ml-fairness-audit-demo
