# Sample audits

## UCI Adult Income (real) — sex

### Audit verdict: <span style='color:#dc2626'>FAIL — potential disparate impact detected</span>

Wall time 0.156 s.

| Group | N | Positives | Approval Rate | Disparate impact vs largest group (CI) | Equalized odds diff vs largest group (CI) | Verdict |
|---|---|---|---|---|---|---|
| Female | 3239 | 354 | 0.035 | 0.178 [0.15, 0.21] | 0.249 [0.20, 0.30] | FAIL |
| Male (reference) | 6530 | 1984 | 0.198 | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | BASELINE |

## UCI Adult Income (real) — race

### Audit verdict: <span style='color:#dc2626'>FAIL — potential disparate impact detected</span>

Wall time 0.176 s.

| Group | N | Positives | Approval Rate | Disparate impact vs largest group (CI) | Equalized odds diff vs largest group (CI) | Verdict |
|---|---|---|---|---|---|---|
| Amer-Indian-Eskimo | 94 | 11 | 0.064 | 0.439 [0.07, 0.93] | 0.049 [0.02, 0.46] | INCONCLUSIVE |
| Asian-Pac-Islander | 304 | 82 | 0.171 | 1.175 [0.81, 1.57] | 0.046 [0.00, 0.18] | PASS |
| Black | 937 | 113 | 0.043 | 0.293 [0.18, 0.41] | 0.113 [0.04, 0.22] | FAIL |
| Other | 81 | 10 | 0.086 | 0.594 [0.11, 1.20] | 0.195 [0.02, 0.60] | INCONCLUSIVE |
| White (reference) | 8353 | 2122 | 0.146 | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | BASELINE |

## UCI Adult Income (real) — sex × race

### Audit verdict: <span style='color:#dc2626'>FAIL — potential disparate impact detected</span>

Wall time 0.328 s.

| Group | N | Positives | Approval Rate | Disparate impact vs largest group (CI) | Equalized odds diff vs largest group (CI) | Verdict |
|---|---|---|---|---|---|---|
| Female / Amer-Indian-Eskimo | 37 | 3 | 0.000 | 0.000 [0.00, 0.00] | 0.478 [0.45, 0.51] | FAIL |
| Female / Asian-Pac-Islander | 104 | 14 | 0.038 | 0.178 [0.00, 0.47] | 0.335 [0.07, 0.50] | FAIL |
| Female / Black | 461 | 26 | 0.017 | 0.081 [0.01, 0.16] | 0.209 [0.08, 0.43] | FAIL |
| Female / Other | 31 | 2 | 0.000 | 0.000 [0.00, 0.00] | 0.478 [0.45, 0.51] | INCONCLUSIVE |
| Female / White | 2606 | 309 | 0.040 | 0.183 [0.13, 0.24] | 0.245 [0.17, 0.32] | FAIL |
| Male / Amer-Indian-Eskimo | 57 | 8 | 0.053 | 0.244 [0.00, 0.71] | 0.103 [0.08, 0.52] | INCONCLUSIVE |
| Male / Asian-Pac-Islander | 200 | 68 | 0.245 | 1.137 [0.73, 1.55] | 0.022 [0.00, 0.20] | PASS |
| Male / Black | 476 | 87 | 0.078 | 0.361 [0.21, 0.54] | 0.122 [0.06, 0.27] | FAIL |
| Male / Other | 50 | 8 | 0.000 | 0.000 [0.00, 0.00] | 0.478 [0.45, 0.51] | FAIL |
| Male / White (reference) | 5747 | 1813 | 0.215 | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | BASELINE |

## Synthetic loan data — race

### Audit verdict: <span style='color:#dc2626'>FAIL — potential disparate impact detected</span>

Wall time 0.068 s.

| Group | N | Positives | Approval Rate | Disparate impact vs largest group (CI) | Equalized odds diff vs largest group (CI) | Verdict |
|---|---|---|---|---|---|---|
| Asian | 75 | 55 | 0.973 | 1.157 [1.08, 1.23] | 0.279 [0.10, 0.41] | INCONCLUSIVE |
| Black | 98 | 53 | 0.449 | 0.534 [0.40, 0.68] | 0.382 [0.26, 0.57] | FAIL |
| Hispanic | 143 | 76 | 0.601 | 0.715 [0.59, 0.84] | 0.253 [0.12, 0.42] | FAIL |
| White (reference) | 484 | 338 | 0.841 | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | BASELINE |

## Synthetic loan data — gender

### Audit verdict: <span style='color:#16a34a'>PASS — no threshold breaches</span>

Wall time 0.050 s.

| Group | N | Positives | Approval Rate | Disparate impact vs largest group (CI) | Equalized odds diff vs largest group (CI) | Verdict |
|---|---|---|---|---|---|---|
| F | 386 | 255 | 0.806 | 1.049 [0.98, 1.13] | 0.063 [0.01, 0.18] | PASS |
| M (reference) | 414 | 267 | 0.768 | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | BASELINE |

## Adult sex audit timings by mitigation

| Method | Wall seconds |
|---|---|
| None — measure only | 0.156 |
| Fairlearn CorrelationRemover (pre-processing) | 0.318 |
| Fairlearn ThresholdOptimizer, demographic parity (post-processing) | 0.341 |
| Reweighing, Kamiran-Calders (implemented here; pre-processing) | 0.191 |