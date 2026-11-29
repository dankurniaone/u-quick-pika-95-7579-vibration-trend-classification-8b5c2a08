# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dankurniaone/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/dankurniaone/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun bounty](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): classify a vibration
amplitude series into one of five trends and estimate the onset time of a change.

## What it does

`main.py` (Python 3.13, standard library only, deterministic, no network) reads one
UTF-8 JSON line from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes
one UTF-8 JSON line to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`), same stem. Input keys `timestamps` and `values` (equal-length arrays,
4 to 30000 elements). Output keys `label` and `onset_time`.

Labels:

- `sustained_rise` — the baseline keeps rising through the end (linear,
  accelerating, two-stage, or slowing).
- `step_stable` — the baseline moves to a persistent higher plateau (abrupt,
  across an inactive period, or along a finite ramp).
- `spike_recovery` — a genuine multi-reading, multi-day elevation that then
  recovers toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged (negligible drift and
  temporary effects alone do not count).
- `insufficient_data` — rules A (< 15 active readings), B (active span < 14
  days), or C (a clear upward departure only at the very end, with 2–5
  elevated readings and under 7 days to the last reading).

For a change label, `onset_time` is the midpoint of the two active readings
bracketing the transition; the checker accepts it within 4 days of the
reference bracket.

## How it works

All analysis is in log10 amplitude, on two smoothed level series built from
the active readings:

1. **Inactive floor readings** are detected (a large log gap with most
   readings below it) and dropped, so rules A/B use the active span. A clean
   low-then-high cut whose following readings span ≥ 14 days is a step's
   baseline, not a floor.
2. **Isolated glitches** (> 6× the local median) and a short elevated run at
   the very start (a restart transient, 1.3×–2.0×, decaying back) are dropped.
3. **Two level series**: a plain rolling median (tracks a single operating
   level) and a top-3 rolling median (tracks the upper level when the sensor
   alternates between two recurring levels, detected window by window).
4. A departure exists when the end level, the sustained peak, or a persistent
   jump exceeds the thresholds. The jump threshold uses the level's own noise,
   so small steps stay detectable.
5. **Onset**: a persistent jump (step/spike), refined to where the raw values
   cross the midpoint between the pre- and post-transition levels; otherwise a
   flat+line hinge for a rise, with a flat+quadratic hinge override only for
   a clearly accelerating rise.
6. **Rule C** (elevated tail of 2–5 readings at the very end) and the
   confirmation rule (≥ 6 pre-onset readings spanning ≥ 10 days, ≥ 7
   post-onset readings spanning ≥ 14 days) return `insufficient_data`.
7. **Spike vs step**: the level must drop back down after the peak for a
   spike; a step stays up. **Rise vs step**: the post-onset level keeps
   climbing for a rise; for a step the onset is where the level first reaches
   the plateau (ramp end), or the midpoint of a large time gap the step spans.

## Verification

- Kit dev set: **8/8 pass** through the kit's reference checker
  (`examples/reference/checker/main.ts`), including exact onsets for the
  sustained rise (dev-1) and the small 1.22× step (dev-4).
- Synthetic stress set (33 generated cases mimicking the brief: linear /
  accelerating / two-stage / slowing rises, abrupt / ramp / overshoot /
  across-gap steps, narrow / wide / small spikes, flat / drift / cycles /
  floor blocks / gaps / glitches / two-level no-change, and rules A/B/C):
  **26/33 pass**. The remaining misses are onset errors of 5–12 days on
  cases generated with harsher noise (0.05 dex) and stronger cycles than the
  kit's dev data (~0.01–0.03 dex); labels are correct in all but two of them.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

One `.in` file per case; output is one JSON line per case, e.g.
`{"label": "step_stable", "onset_time": 74.088}`.
