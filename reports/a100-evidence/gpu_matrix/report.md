# Real-model GPU study

First-token deadline 0.5 s. Maximum delivery gap 0.15 s.
Development-selected fixed K was 0. Held-out seeds were [41, 53, 67].
Fixed K=4 accepted 3,049 of 5,364 proposed tokens (56.84%), including warm-up.

| Offered base rate | Policy | Goodput mean | Min–max | Met / arrivals |
|---:|---|---:|---:|---:|
| 8 | serial | 0.03 | 0.03–0.03 | 3/60 |
| 15 | serial | 0.03 | 0.03–0.03 | 3/60 |
| 8 | target | 0.08 | 0.06–0.09 | 8/60 |
| 15 | target | 0.09 | 0.06–0.10 | 8/60 |
| 8 | k0 | 0.08 | 0.06–0.09 | 8/60 |
| 15 | k0 | 0.09 | 0.06–0.10 | 8/60 |
| 8 | k1 | 0.00 | 0.00–0.00 | 0/60 |
| 15 | k1 | 0.00 | 0.00–0.00 | 0/60 |
| 8 | k2 | 0.00 | 0.00–0.00 | 0/60 |
| 15 | k2 | 0.00 | 0.00–0.00 | 0/60 |
| 8 | k4 | 0.00 | 0.00–0.00 | 0/60 |
| 15 | k4 | 0.00 | 0.00–0.00 | 0/60 |
| 8 | adaptive-none | 0.08 | 0.06–0.09 | 8/60 |
| 15 | adaptive-none | 0.09 | 0.06–0.10 | 8/60 |
| 8 | adaptive-load | 0.06 | 0.00–0.09 | 6/60 |
| 15 | adaptive-load | 0.09 | 0.06–0.10 | 8/60 |
| 8 | adaptive-acceptance | 0.08 | 0.06–0.09 | 8/60 |
| 15 | adaptive-acceptance | 0.09 | 0.06–0.10 | 8/60 |

![Goodput across offered loads](goodput.png)

![Per-class completed request latency](class-latency.png)

Observed adaptive decode ticks by K in heldout-41-15-adaptive-none: {0: 356}.

![Synchronized trace](heldout-41-15-adaptive-none/timeline.png)

Each run directory retains its manifest, arrival trace, request records and summary.
