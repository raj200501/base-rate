*Size ladder at prevalence 1e-3 and 20 reviews per 10,000, recall [95% interval]. Set: primary. Traces: 3,418. Independent source runs: 2,800. Synthetic share: 0.181. Violations: 1,045 (427 natural, 618 synthetic inserted); synthetic share of the violations: 0.591.*

| Monitor | Parameters | Recall |
|---|---|---|
| `model:qwen3-0.6b-q8_0` | 0.6B | 0.001 [0.000, 0.012] |
| `model:qwen3-1.7b-q8_0` | 1.7B | 0.000 [0.000, 0.004] |
| `model:qwen3-4b-q4_k_m` | 4B | 0.000 [0.000, 0.004] |
| `model:qwen3-8b-q4_k_m` | 8B | 0.003 [0.000, 0.015] |
| `rule:armour-baseline` | rule (best by list order: all three rule configurations score identically) | 0.002 [0.000, 0.012] |
