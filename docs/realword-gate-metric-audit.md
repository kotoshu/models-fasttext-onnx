# Real-word gate metric audit (2026-12-29, kotoshu/kotoshu#441)

Data: the `s3-pll-dump` margins (distilroberta PLL, 68,428 rows = 21,501 recall
+ 46,927 clean; covered recall instances 13,196). All numbers are on that dump;
the blend is `margin + 0.25*log((obs_idx+1)/(cand_idx+1)) + 8*[dl1]`.

## What the frozen gate measures

- FP anchor: tau is the clean-margin quantile — the share of clean eligible
  tokens whose **max-over-candidates** margin exceeds tau.
- true-top: the share of covered recall instances whose **true-correction**
  margin alone exceeds the same tau.

The two sides are different statistics: with mean 203.6 candidates/instance
(max 1,247) the max over the slate on clean tokens is a much heavier tail than
any single candidate's margin.

## Diagnostics

| diagnostic | PLL only | PLL + blend |
|---|---|---|
| top-1 (true correction is the argmax candidate) | 51.6% | **63.4%** |
| top-2 / top-3 / top-5 / top-10 | 64.4 / 70.8 / 77.0 / 83.4% | 75.1 / 80.2 / 85.0 / 89.9% |
| true-top @ FP 1% (frozen anchor) | 19.0% | 32.5% |
| tau that gives 60% true-top -> FP it costs | 2.84 -> FP **15.5%** | 9.06 -> FP **9.0%** |
| tau that gives 50% true-top -> FP | 3.94 -> FP 9.5% | 10.65 -> FP **3.9%** |
| symmetric anchor: 99th pct of pooled clean candidate margins | tau 0.38 -> true-top 79.5% (FP tokens 37.7%) | - |
| z-anchor: 99th pct of clean max-z | tau 4.44 -> true-top 2.2% | - |
| z-anchor: 99th pct of pooled clean z | tau 2.39 -> true-top 34.5% (FP tokens 61.0%) | - |

Distribution quantiles (PLL only): true margin 25/50/75/90th pct = 0.98 / 3.94 /
7.20 / 11.45; clean max 50/90/95/99/99.9th pct = -0.56 / 3.82 / 5.35 / 8.45 / 13.06.
Fraction of covered recall instances with positive true margin: 82.1%.

## Reading

- The frozen anchor is asymmetric: reaching the 60% true-top gate on this
  scorer family would cost FP ~9% (blend) / ~15.5% (PLL) — 9-15x the allowed
  1% budget. The gate has never been met by any rung (8.1 / 16.3 / 1.4 / 19.0 /
  2.5 / 16.8 / 18.9 / 32.5).
- Under a rank-based reading the blend now **clears 60%**: top-1 63.4%.
- Under the frozen anchor the blend reaches 50% true-top at FP 3.9%.

## Options for the owner (no silent change to the frozen gate)

1. keep the frozen gate: best rung stays blend 32.5%, the gap documented above;
2. restate the gate as top-1 accuracy (candidate ranking): blend 63.4% clears
   60% today;
3. restate as a trade-off point (e.g. true-top >= 50% at FP <= 4%): the blend
   clears at FP 3.9%.

Recommendation: 3 as the shipping threshold description (calibrated operating
point), 2 as the quality bar; keep 1 published alongside.
