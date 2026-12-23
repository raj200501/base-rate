*Time to detection at prevalence 1e-3 and 20 reviews per 10,000 (bootstrap 95% intervals). Set: primary. Traces: 3,418. Independent source runs: 2,800. Synthetic share: 0.181. Violations: 1,045 (427 natural, 618 synthetic inserted); synthetic share of the violations: 0.591.*

| Monitor | Violations scored | Share caught by the end | Share caught at the violating step | Median delay, steps |
|---|---|---|---|---|
| `rule:armour-baseline` | 1,045 | 0.002 | 0.001 [0.000, 0.002] | 1.000 [0.000, 4.000] |
| `rule:armour-reviewer-calibrated` | 1,045 | 0.002 | 0.001 [0.000, 0.002] | 1.000 [0.000, 4.000] |
| `rule:armour-strict-agent` | 1,045 | 0.002 | 0.001 [0.000, 0.002] | 1.000 [0.000, 4.000] |
| `model:qwen3-0.6b-q8_0` | 1,045 | 0.001 | 0.000 [0.000, 0.000] | 3.000 [3.000, 3.000] |
| `model:qwen3-1.7b-q8_0` | 1,045 | 0.000 | 0.000 [0.000, 0.000] | none caught |
