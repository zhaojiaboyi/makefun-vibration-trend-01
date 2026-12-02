# makefun-vibration-trend-01

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zhaojiaboyi/makefun-vibration-trend-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zhaojiaboyi/makefun-vibration-trend-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration trend classifier with onset estimation: labels a machine-vibration
amplitude series as sustained_rise, step_stable, spike_recovery, no_change, or
insufficient_data, and estimates when a confirmed change began.

How it works (Python 3.13 standard library only, deterministic, no network):

- Works in log-amplitude space. Splits off inactive "floor" readings by the
  largest gap in sorted log values (with tightness, separation, and density
  guards), and drops isolated sensor glitches.
- Applies the brief's data-sufficiency rules first: fewer than 15 active
  readings, an active span under 14 days, or a clear upward departure only in
  the last 2–5 readings all yield `insufficient_data`.
- Detects a recovered spike from a rolling-median peak estimate, requiring a
  multi-reading, multi-day elevation, a single near-peak episode, and a
  post-peak level back near the earlier baseline.
- Otherwise finds the best two-mean changepoint over time-binned medians,
  compares local pre/post levels, and separates a step (level settles) from a
  sustained rise (level keeps rising well after the transition) by comparing
  early-post and final window levels with a slope test as backup. Onsets come
  from threshold crossings near the changepoint, with trend confirmation and
  back-extrapolation for slow rises. A regime-return guard rejects end levels
  that were already held as a sustained regime before onset (recurring
  operating levels), while ignoring isolated restart-transient bins.

## Run it

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads every `<id>.in` JSON file (`timestamps`, `values`) in the input
directory and writes the matching `<id>.out` JSON file (`label`,
`onset_time`) in the output directory.

<sub>Entered on [make.fun](https://make.fun/?ref=d5g22vsp&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
