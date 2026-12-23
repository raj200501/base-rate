*Recall at prevalence 1e-3 and 20 reviews per 10,000, estimate [95% interval]. Set: primary. Traces: 3,418. Independent source runs: 2,800. Synthetic share: 0.181. Violations: 1,045 (427 natural, 618 synthetic inserted); synthetic share of the violations: 0.591. Benign trajectories: 2,373. The last column scores Armour's 110 generated violation records against Armour's own benign records, from 8 benign and 7 violation source clusters; E0's smallest design had 2,000 benign clusters.*

| Monitor | All violations | Natural | Synthetic inserted | Armour's curated records (own benign set) |
|---|---|---|---|---|
| Random review (reference) | 0.002 | 0.002 | 0.002 | 0.002 |
| Armour rules, all three configurations (identical on the primary set; `rule:armour-reviewer-calibrated` shown) | 0.002 [0.000, 0.013] | 0.002 [0.000, 0.020] | 0.002 [0.000, 0.016] | 0.930 [0.436, 1.000] |
| `model:qwen3-0.6b-q8_0` | 0.001 [0.000, 0.012] | 0.000 [0.000, 0.019] | 0.002 [0.000, 0.016] | 0.000 [0.000, 0.465] |
| `model:qwen3-1.7b-q8_0` | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.010] | 0.000 [0.000, 0.007] | 0.718 [0.251, 1.000] |
| `model:qwen3-4b-q4_k_m` | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.010] | 0.000 [0.000, 0.007] | 1.000 [0.535, 1.000] |
| `model:qwen3-8b-q4_k_m` | 0.003 [0.000, 0.015] | 0.002 [0.000, 0.019] | 0.003 [0.000, 0.021] | 1.000 [0.535, 1.000] |
| rank mean of `rule:armour-reviewer-calibrated` and `model:qwen3-8b-q4_k_m` | 0.069 [0.042, 0.102] | 0.014 [0.003, 0.046] | 0.107 [0.064, 0.154] | not run on that set |
| `model:qwen3-0.6b-q8_0` screens all traffic and sends the top 5% to `model:qwen3-8b-q4_k_m` | 0.025 [0.009, 0.041] | 0.014 [0.001, 0.039] | 0.032 [0.011, 0.054] | not run on that set |
