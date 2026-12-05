# Undervisited Radar v2 — which quiet games are about to break out?

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vivivexa/undervisited-radar-v2/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/vivivexa/undervisited-radar-v2/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Every snapshot lists games still under 25,000 visits. A few of them will
cross 100,000 visits within 30 days; most will not. This entry estimates
a calibrated breakout probability for each eligible game, ranks by that
probability, and then decides — separately for every snapshot — how long
the shortlist should be, including the option of an empty list in a week
when nothing looks likely to break out.

## How it works

**Week-kind posterior.** Two snapshot-level signals — the platform drift
(median log-slope of established games with at least 25,000 visits) and
the grower fraction (share of eligible games with a sustained Theil–Sen
slope above 0.07) — feed a posterior over week kinds: quiet, normal,
viral, or nothing. The posterior shapes both the per-game probabilities
and the list-length policy.

**Archetype-generative probability.** Each game is scored by a mixture of
four archetypes fitted offline by maximum likelihood on the continuous
30-day outcome of the public practice snapshots:

- *Launch* (at most 4 active days): a Bayesian posterior over the game's
  log-slope, mixed per week kind over grow / stall / fade outcomes.
- *Grower*: a decayed-growth projection of the next 30 days, integrated
  over a log-normal decay horizon that depends on engagement.
- *Spike*: an isolated one-day peak is discounted toward the base level,
  while a sustained step-up is not.
- *Flat*: near-zero growth splits into dead versus late-riser, gated by
  the magnitude of the trend and the week-kind posterior.

**GBM correction.** A 50-tree gradient-boosted ensemble over 41 features
(trend estimates, projections relative to the visits still needed,
spike/step diagnostics, engagement, week-kind posterior, and the logit
of the generative probability) corrects the generative estimate. The
final probability is `0.7 * p_gen + 0.3 * p_gbm`; all fitted parameters
ship as constants in `main.py`.

**List-length policy.** Ranking well is only half the game: the score is
a discounted gain normalized by list length, so padding the list with
weak picks dilutes a good week and a non-empty list scores zero in an
empty week. The entry therefore picks the length L in 0..10 that
maximizes expected points under the exact scoring rule. It enumerates
every subset of the top-L picks, combines it with a Poisson-binomial
distribution over the remaining candidates, and reweights the
total-breakout distribution by the week-kind posterior. Ties go to the
shorter list.

## Validation

- Public practice snapshots: **63/69 points** (per case: p01 4, p02 6,
  p03 6, p04 4, p05 6, p06 4, p07 6, p08 6, p09 6, p10–p12 5 each for
  correctly empty lists); the example case returns exactly `["g114"]`.
- Leave-one-snapshot-out refits: **65/69 points**.
- Held-out synthetic snapshots (40): **204/230 points**.
- Runtime ≈ 0.1 s per case; output is fully deterministic (repeated
  runs are byte-identical).

## Running it

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `*.in` file in the input directory is a JSON snapshot
(`{"games": [...]}`); for each one the entry writes `<stem>.out`
containing `{"ranked": [...]}` with at most 10 eligible game ids.
Python 3.13 standard library only — no network, no randomness, no clock
reads. Missing or malformed fields are handled defensively instead of
crashing the case.

## License

MIT — see [LICENSE](LICENSE).
