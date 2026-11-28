# LSTM hyperparameter sweep

## Method

Eight alternatives were trained on the winsorized topology-transfer dataset. Every run used the
same samples, CPU device, seed 42, batch size 512, early stopping rule, and maximum 60 epochs. The
selection rule uses validation data only: choose the highest-recall probability threshold that
reaches at least 50% validation precision, then compare validation F1.

| Configuration | Validation F1 at 0.5 | Validation gate F1 | Test F1 at 0.5 | Test gate F1 |
| --- | ---: | ---: | ---: | ---: |
| Baseline: 32 units | 0.4519 | **0.4506** | 0.4159 | 0.3241 |
| 16 units | 0.4495 | 0.4493 | 0.4153 | 0.3027 |
| 64 units | 0.4495 | 0.4467 | 0.4153 | 0.2578 |
| Learning rate 0.0005 | 0.4477 | 0.4481 | 0.4119 | 0.2760 |
| Learning rate 0.002 | 0.4548 | 0.4442 | 0.4171 | 0.3201 |
| Positive-class weight x0.5 | **0.4651** | 0.4506 | 0.3448 | 0.2910 |
| Positive-class weight x0.75 | 0.4638 | 0.4461 | 0.3981 | 0.2685 |
| Regression weight 0.1 | 0.4541 | 0.4447 | 0.4087 | 0.2792 |
| Two layers, 64 units | 0.4541 | 0.4486 | **0.4178** | **0.3377** |

## Interpretation

No candidate reliably beats the baseline under the predeclared validation-gate objective. Reducing
the positive-class weight raises validation F1 at the default threshold, but the gain does not
transfer to the held-out topologies. The two-layer model has the highest observed test F1, but its
validation-gate F1 is lower than the baseline. Selecting it because of the test result would be test
set leakage. It also has 51,842 parameters rather than 5,186. For a batch of 112 bucket sequences,
single-thread CPU inference averaged 1.914 ms instead of 0.295 ms, about 6.5 times slower.

The current 32-unit model remains the defensible choice. The sweep is exploratory and uses one
seed. A later confirmation should repeat the baseline and strongest candidate across several seeds
and use a new, untouched Twitter cluster for final testing. Model F1 is still secondary to the
fixed-request replay result after RDMA copy and metadata costs are included.
