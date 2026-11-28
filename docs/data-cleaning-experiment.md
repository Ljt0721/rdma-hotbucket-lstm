# Twitter trace data cleaning experiment

## Purpose

This experiment checks whether data-quality controls and outlier-resistant preprocessing improve
the persistent-hotspot LSTM. The raw Twitter trace is kept unchanged. Cleaning produces separate
datasets and models so that every result can be compared with the original pipeline.

## Raw-data audit

The current topology-transfer experiment uses all 1,000,000 requests from `cluster045`, remapped to
six Node/Bucket layouts. A full scan found:

- 1,000,000 accepted rows and 0 rejected rows;
- no schema, numeric, negative-size, unknown-operation, or timestamp-order errors;
- 773,859 GET and 226,141 ADD requests;
- key sizes from 1 to 14 bytes and value sizes from 0 to 1,748 bytes;
- 30-second window counts from 4 to 615 requests.

Therefore, no source row was deleted. High request counts are not automatically treated as bad
data because real workload peaks are the phenomenon that this project tries to predict. The audit
is stored in `results/data-cleaning/twitter-cluster045-audit.json`.

## Cleaning rules

The importer now rejects only records with an invalid field count, a non-integer numeric field, a
negative timestamp, an empty key, a non-positive key size, a negative value size or TTL, an unknown
operation, or a timestamp before the trace start. Rejection reasons and non-fatal warnings are
written into the manifest.

For model features, optional winsorization caps values outside training-set quantiles instead of
deleting samples. Quantile bounds, scaling statistics, and clipped-value counts are fitted on the
training split only. Raw arrays remain available as `x_raw`. Validation and test data cannot change
the preprocessing parameters.

## Controlled comparison

All variants use the same 101,633 training, 17,664 validation, and 105,414 test samples; the same
one-layer LSTM; CPU training; seed 42; batch size 512; and validation early stopping.

| Preprocessing | Test precision | Test recall | Test F1 | Test loss |
| --- | ---: | ---: | ---: | ---: |
| Standard scaling, no clipping | 29.73% | 70.22% | 0.4177 | 0.7900 |
| Robust scaling, no clipping | 31.54% | 60.85% | 0.4154 | 0.7953 |
| Robust scaling, 0.1%/99.9% clipping | 31.53% | 60.99% | 0.4157 | 0.7951 |
| Standard scaling, 0.1%/99.9% clipping | 32.62% | 57.36% | 0.4159 | 0.7981 |

At the default 0.5 threshold, winsorization raises precision but loses recall. It does not improve
F1 or test loss. It would be inaccurate to claim a general increase in model accuracy.

The controller needs fewer wrong copies more than it needs maximum recall. A second comparison
therefore selects the highest-recall threshold that reaches at least 50% precision on validation
data only, then freezes that threshold for the test split.

| Preprocessing | Selected threshold | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: |
| Standard scaling, no clipping | 0.74 | 54.37% | 18.97% | 0.2813 |
| Robust scaling, no clipping | 0.71 | 51.97% | 21.85% | 0.3077 |
| Robust scaling, 0.1%/99.9% clipping | 0.71 | 51.91% | 21.96% | 0.3086 |
| Standard scaling, 0.1%/99.9% clipping | 0.70 | 51.11% | 23.73% | 0.3241 |

Under this predeclared gate rule, winsorized standard scaling detects 636 more persistent hotspots
than the standard baseline, while test precision remains above 50%. This is the strongest candidate
from this single-seed preprocessing experiment, but it is not yet the final model.

## Claim boundary and next test

The result shows a different precision-recall trade-off, not an end-to-end performance gain. The
next required experiment is fixed-request replay through the cost-aware controller. It must count
copy time, metadata updates, unnecessary copies, and total completion time. Multiple random seeds
and additional Twitter clusters are also needed before claiming that the preprocessing change is
stable across workloads.
