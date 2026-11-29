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
