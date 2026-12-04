# Continuous Monitoring

A point-in-time score says how good a record is today. Monitoring answers the
question an allocator actually loses sleep over: *is this record
deteriorating, and will I see it before it costs me?* The firewall
([`docs/firewall.md`](firewall.md)) makes each score reproducible and
independently sourced; monitoring runs that machinery forward through time
and raises an alarm when the picture turns, early enough to act.

## Dual-Window Scoring

The **expanding window** scores the entire history. It is stable, hard to
game, and is the authoritative published number. But an expanding window is
*slow*: a long, strong history mathematically buries a weak recent stretch,
so by the time the headline grade moves, the damage is done.

So each observation is also scored over a **trailing window** of recent
periods, compared against the **preceding window of equal length**. Equal
length is the crux: it makes the comparison *length-fair*. A naive "recent
vs. whole history" gap is contaminated by record length: the sufficiency
component and the Deflated Sharpe both reward more data, so a short window
scores lower regardless of performance and every record looks like it is
deteriorating. Comparing two windows of the same size removes that artifact;
any gap is a genuine change in performance.

The divergence is measured on **annualised Sharpe**, not the composite score.
The composite is capped by integrity rules (a short window trips the
short-record cap and saturates at 40), which would flatten the signal exactly
where it needs to be sharp. Sharpe stays continuous on sub-year windows.

## What Counts As A Fall

A Sharpe ratio measured over half a year is a noisy number: for daily
returns its standard error is about 1.4, so two half-years of the same
strategy differ by 0.75 or more about a third of the time. The alert is
therefore raised only when the fall is both material (at least
`divergence_threshold`, 0.75 by default) and larger than sampling error
explains: at least `z` standard errors of the gap between the two windows,
where `z` is the one-sided normal quantile of `divergence_confidence` (1.645
at the default 0.95). The standard error allows for skewed and fat-tailed
returns (Mertens, 2002) and is widened for returns that follow one another
(Lo, 2002, with Newey-West weights).

On a record whose performance has not changed, the chance that any one
observation raises the alert is one minus the confidence: 4.5% measured on
4,000 year-long daily records at 0.95 (4.9% with fat tails, 5.9% with an
autocorrelation of 0.2), against 36% under the rule before QuantLite 1.13.

That is the rate for one observation. A monitor that looks every day gives
the alert about 250 chances a year, on windows that overlap from one day to
the next. Over a year of daily observation of an unchanged record:

| `divergence_confidence` | Records that alert at least once | Alerts per record |
| --- | --- | --- |
| 0.5 (the rule before 1.13) | 99% | 92 |
| 0.80 | 93% | 50 |
| 0.95 (default) | 51% | 12 |
| 0.99 | 15% | 2 |

For a daily tripwire that should rarely fire without cause, use 0.99. For a
monthly review, 0.95 is one false alert in twenty reviews.

The confidence sets how small a fall can be seen. For daily returns:

| `trailing_window` | Fall needed at 0.95 | Fall needed at 0.80 | At 0.99 |
| --- | --- | --- | --- |
| 126 (half a year) | 3.3 Sharpe points | 1.7 | 4.7 |
| 252 (one year) | 2.3 | 1.2 | 3.3 |
| 1,260 (five years) | 1.0 | 0.75 | 1.5 |

Measured with half-year windows: a strategy that goes from a Sharpe of 2 to
minus 2 is caught on 62% of observations at 0.95 and 88% at 0.80; from 3 to
minus 3, 91% and 98%. A lower confidence warns earlier and more often
without cause; 0.5 switches the test off and leaves the threshold alone to
decide.

## Cadence

`Cadence` covers `DAILY`, `WEEKLY`, `MONTHLY`, and `YEARLY`; the cadence sets
the annualisation factor (252 / 52 / 12 / 1). The trailing window defaults
to half a year and never fewer than 30 periods, the fewest the engine
scores: 126 days, 30 weeks, 30 months. A `trailing_window` between 1 and 29
raises; 0 switches the trailing score and the divergence alert off. A strategy can be monitored at
several cadences in parallel by running several monitors: daily for fast
tripwires, monthly and yearly for stable governance reporting.

## Alerts

`Monitor.observe(returns, as_of=...)` scores the new observation, appends a
snapshot, and returns the alerts it raises. Each `Alert` carries the
triggering snapshot's hash for traceability, and its detail states the two
Sharpe ratios, the gap, the gap needed and its standard error.

| Kind | Severity | Fires when |
| --- | --- | --- |
| `TRAILING_DIVERGENCE` | warning | recent-window Sharpe is below the preceding equal-length window by at least `divergence_threshold` and by more than sampling error at `divergence_confidence`; the early-warning signal |
| `NEW_CRITICAL_FLAG` | critical | a critical integrity flag (e.g. smoothing, short-volatility signature) appears that was absent in the prior snapshot |
| `GRADE_DROP` | warning | the authoritative letter grade falls |
| `SCORE_DROP` | warning | the expanding score falls more than `score_drop_threshold` versus the prior snapshot |

`TRAILING_DIVERGENCE` is the pre-emptive signal: it fires on the recent
window before the slow-moving expanding score and grade react. The other
three confirm deterioration once it reaches the headline number, and the
critical-flag transition catches manipulation that emerges over time. Those
three compare with the prior snapshot, so a first observation cannot carry
them. `TRAILING_DIVERGENCE` compares two windows inside the history supplied,
so a monitor first pointed at a record that is already deteriorating says so
at once.

A monitor is built on an independent source. `DataSource.MANAGER_SUBMITTED`
raises `FirewallError` when the monitor is constructed.

## Auditable History

Every observation appends a `ScoreSnapshot` to an append-only,
hash-chained `ScoreHistory`. Each snapshot commits to the previous snapshot's
hash, so the sequence cannot be reordered, inserted into, or back-edited
without breaking the chain: the monitoring analogue of the artifact content
hash. `ScoreHistory.is_chain_valid()` verifies the whole chain end to end,
and each snapshot's expanding score remains independently verifiable via the
firewall. This is the tamper-evident track-record history an investment
committee can rely on.

```python
from quantlite.score import Monitor, Cadence, DataSource

monitor = Monitor(
    cadence=Cadence.DAILY,
    source=DataSource.EXCHANGE_CUSTODY,
    attester="exchange:quantmarket",
    account_ref="acct-7a3f",
    trailing_window=126,          # ~6 months; default is half a year
    divergence_threshold=0.75,    # smallest annualised-Sharpe drop that counts
    divergence_confidence=0.95,   # and it must be beyond sampling error
)

for returns, as_of in venue_periods:        # independently-sourced fills
    for alert in monitor.observe(returns, as_of=as_of):
        notify(alert)                        # webhook / dashboard / queue

assert monitor.history.is_chain_valid()
```

## Calibration Is A Partner Decision

The thresholds (`trailing_window`, `divergence_threshold`,
`divergence_confidence`, `score_drop_threshold`) are parameters. Scores
move between observations for legitimate reasons, and the line between
"normal variation" and "deteriorating" depends on the venue's risk appetite
and the strategies it lists. Default values are sensible starting points;
the operator tunes them against their own roster and alert tolerance.

## Delivery Is A Separate Layer

The library emits alerts and histories as plain, verifiable data structures.
It does not deliver them. Webhooks, dashboards, and polling APIs are adapters
in the hosted layer that wrap `Alert.to_dict()` and `ScoreHistory.to_json()`,
so every delivery channel stays available without baking transport choices
into the core.
