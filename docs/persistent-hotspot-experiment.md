# Persistent-hotspot LSTM experiment

## Revised question

The first overload window can be caused by an external event that is absent from the storage
metrics. This experiment therefore does not ask the LSTM to prevent every hotspot onset. It asks a
narrower question after overload has been observed:

> Will this bucket remain severely hot long enough for one RDMA replica to repay its copy cost?

Short spikes are left to immediate overload controls such as request queuing, rate limiting, or a
reactive policy. Replication is reserved for load that is likely to remain high.

## Implemented target and decision

- Input: six completed 30-second bucket windows with the existing five workload features.
- Entry condition: the latest observed bucket window must already exceed the severe GET threshold.
- Classification target: at least two of the next three windows are severe.
- Regression target: mean GET share across those three future windows.
- Copy rule: predicted persistence probability multiplied by the estimated benefit over the useful
  horizon must exceed the measured copy cost. The useful horizon cannot exceed replica TTL.

The former one-window mode remains available by using the default dataset arguments. Persistence
mode is enabled explicitly:

```powershell
python -m ml.build_dataset `
  --raw-dir data/traces/formal/raw `
  --output-dir data/training/persistence-3w `
  --sequence-length 6 `
  --prediction-horizon-windows 3 `
  --minimum-persistent-hot-windows 2 `
  --require-current-hotspot
```

## Prediction result

The formal synthetic corpus contains 8,976 candidate decisions after an observed hotspot. Of
these, 6,042 remain severe for at least two of the next three windows and 2,934 do not. The test
split has 1,311 samples.

The selected 5,058-parameter LSTM reached 1.000 precision, 0.922 recall, and 0.959 F1 on the
chronological test split. A one-bucket CPU inference had a measured p95 of 0.094 ms. These numbers
show that the synthetic persistence patterns are learnable; they do not prove generalization to a
production trace.

## System result on fresh seeds

The frozen checkpoint was replayed on 48 traces generated from a different seed range. All policies
received the same requests and the p50 Soft-RoCE copy-cost calibration.

| Policy | Mean improvement over no action | Mean copies |
|---|---:|---:|
| Reactive | 56.52% | 8.38 |
| Recent-window | 56.46% | 8.27 |
| Persistence LSTM | 55.33% | 6.90 |

The persistence LSTM used about 17.7% fewer copies than the reactive policy. Its paired mean change
against reactive was -1.45%, with a 95% bootstrap interval from -5.49% to 2.12%. The interval
crosses zero, so this experiment does not show a reliable completion-time advantage over reactive
copying. It does show that similar overall time can be reached with fewer copy operations in this
synthetic setting.

## Interpretation

This result supports a two-stage design rather than a claim that LSTM eliminates hotspot onset:

1. Detect and contain the first overload window with an immediate mechanism.
2. Use the LSTM to estimate whether the overload will persist.
3. Copy only when the remaining multi-window benefit is expected to repay the measured cost.

The next required test is a production cache trace. It must determine whether real hot keys contain
enough persistence information for the same decision. Rate limiting and circuit breaking should be
described as first-stage controls unless their effects are explicitly implemented and measured.
