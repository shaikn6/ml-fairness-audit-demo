"""Fairness audit code adapted from the ml-fairness-audit project.

Changes to the adapted files:
- data_generator.py: unchanged.
- fairness_metrics.py: adds bootstrap_intervals() (row bootstrap, with a level
  argument), largest_group() and an n_selected column in compute_all_metrics();
  docstrings no longer call the 0.8 floor a legal (ECOA) threshold.
- bias_detector.py: the 0.8 disparate-impact flag is named after the EEOC
  four-fifths rule of thumb and described as a screening signal; breaches are
  confirmed only by bootstrap intervals Bonferroni-corrected across groups;
  equalized-odds breaches also need 30 rows of each label; selection-rate
  breaches must also clear an exact binomial bound; the __main__ self-test
  skips when model_trainer is absent.
Written for this Space: mitigation.py, real_data.py, fairlearn_compare.py,
fast_bootstrap.py, calibration.py and acs_report.py.
"""

__version__ = "1.0.0"
