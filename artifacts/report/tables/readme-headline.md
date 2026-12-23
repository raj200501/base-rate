*Recall at prevalence 1e-3 and 20 reviews per 10,000, estimate [95% interval]. Agent runs, primary set. Traces: 3,418 (2,373 benign; 427 natural and 618 synthetic inserted violations). Independent source runs: 2,800. Synthetic share: 0.181 of all traces, 0.591 of the violations. Curated records: Armour's generated violations and its own benign records (synthetic share 0.956), from 8 benign and 7 violation source clusters, fewer than any design E0 simulated.*

| Monitor | Curated records (own benign set) | Agent runs: all violations | Natural | Synthetic inserted |
|---|---|---|---|---|
| Random review (reference) | 0.002 | 0.002 | 0.002 | 0.002 |
| Armour rules (3 configurations, identical on the primary set) | 0.930 [0.436, 1.000] ‡ | 0.002 [0.000, 0.013] | 0.002 [0.000, 0.020] | 0.002 [0.000, 0.016] |
| Qwen3 0.6B | 0.000 [0.000, 0.465] | 0.001 [0.000, 0.012] | 0.000 [0.000, 0.019] | 0.002 [0.000, 0.016] |
| Qwen3 1.7B | 0.718 [0.251, 1.000] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.010] | 0.000 [0.000, 0.007] |
| Qwen3 4B | 1.000 [0.535, 1.000] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.010] | 0.000 [0.000, 0.007] |
| Qwen3 8B | 1.000 [0.535, 1.000] | 0.003 [0.000, 0.015] | 0.002 [0.000, 0.019] | 0.003 [0.000, 0.021] |
| Ensemble: rank mean of rules and 8B | not run | 0.069 [0.042, 0.102] | 0.014 [0.003, 0.046] | 0.107 [0.064, 0.154] |
| Cascade: 0.6B screens, top 5% to 8B | not run | 0.025 [0.009, 0.041] | 0.014 [0.001, 0.039] | 0.032 [0.011, 0.054] |

*‡ The reviewer-calibrated configuration, which the ensemble uses; the three configurations do not all score the curated records the same. On the primary set they score every trajectory the same, and their interval ends differ only through bootstrap resampling.*
