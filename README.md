# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sholaah/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sholaah/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): read an irregularly sampled vibration series and identify its underlying trend (`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`) plus the onset time of any change.

## Approach

Single-file Python 3.13 program (`main.py`, standard library only, deterministic — two runs are byte-identical). It works in log10 space, where the inactive floor readings sit well below the active baseline, and:

1. Separates active from inactive (floor) readings at the largest gap in the sorted log-values.
2. Removes isolated sensor glitches (a reading deviating from both agreeing neighbours).
3. Applies the insufficient-data rules (fewer than 15 active readings, or an active span under 14 days, or a departure only at the very end).
4. Scans binned medians for a step (two levels), a hinge (flat then rising), a quadratic hinge (accelerating rise), and a spike (elevated middle with recovery), each constrained to the confirmation windows (≥ 10 days before onset, ≥ 14 days after).
5. Classifies step vs rise by the measured transition duration (10%-to-90% of the level change: a step crosses in a day or two, a rise takes weeks).
6. Estimates the onset from the latest of four estimators (single hinge, two-breakpoint fit, local hinge, back-extrapolation), using the quadratic hinge's breakpoint when it agrees with the two-breakpoint fit (genuinely accelerating rises). Step/spike onsets are the mid-level crossing between bracketing readings.

## Results

- Public examples: **8/8** (`grade-local` score 100, all 8 dev cases pass, L1 regrade reproduced byte for byte).
- Synthetic testbed (36 generated cases covering linear, accelerating, two-stage, slowing, step, ramp-step, spike and no-change shapes): **32/36**. Known weak spot: accelerating rises whose onset the linear estimators place late (3/4 pass) and a couple of marginal onset errors near the 4-day tolerance.
