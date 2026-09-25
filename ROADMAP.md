# QuantLite Roadmap

**Positioning:** QuantLite operationalises the ideas of Taleb, Peters, and Lopez de Prado. Fat tails are the default. Ergodicity is respected. Backtests are honest. If your current tools assume Gaussian, they are lying to you.

**Design law:** Every visualisation follows Stephen Few's principles without exception. Maximum data-ink ratio, direct labels, muted palette, no chartjunk. This is not a feature; it is a constraint on everything we build.

**Target users:**

- **Quant researchers** doing their own strategy development. They get: data connectors, fat-tail-native analytics, honest backtesting, ergodicity tools. The stuff they would otherwise cobble together from six different libraries, none of which talk to each other.
- **Institutional risk teams** looking for a drop-in toolkit. They get: regime-aware VaR/CVaR, contagion metrics (CoVaR, MES), stress testing, factor decomposition, auto-generated tearsheets. The stuff they currently pay Bloomberg or Axioma for, or build in-house and never maintain.

The common thread is the philosophy: if your tools assume Gaussian, they are lying to you. The researcher cares because they want correct answers. The risk team cares because their regulator cares. The API is designed so a researcher can use individual functions in a notebook, and a risk team can use the higher-level pipeline as a drop-in workflow. Same library, different depth.

---

## Where we are

The original roadmap ran from v0.2 to v1.0. All of it shipped. Everything since has been built on top of it. Two breaks in that time, both deliberate: v1.8 dropped Python 3.9, which the test suite had never covered, and 1.12 removes the Plotly backend, which covered four of the ten chart modules. Every chart it offered now exists in matplotlib, in the house style, so no chart was lost.

| Version | Theme | What it added |
|---|---|---|
| v0.2 | Foundation | Fat-tail-native risk, EVT, copulas, regime detection, Few-style charts |
| v0.3 | Infrastructure | Data connectors, tearsheets, and a Plotly backend (removed in 1.12) |
| v0.4 | The Taleb stack | Ergodicity economics, antifragility as a number, composable scenarios |
| v0.5 | Honest backtesting | Deflated and probabilistic Sharpe, overfitting detection, block bootstrap |
| v0.6 | Systemic risk | CoVaR, marginal expected shortfall, network risk, diversification |
| v0.7 | Crypto-native | Stablecoin depeg, exchange and counterparty risk, on-chain exposure |
| v0.8 | Factors | Classical, custom, and fat-tail factor risk |
| v0.9 | Simulation | EVT, copula, and regime-switching Monte Carlo |
| v1.0 | The Dream API | Fetch, analyse, allocate, test, and report in a handful of lines |
| v1.6 to v1.7 | Track-record scoring | A reproducible score for a return history, with independent provenance checks |
| v1.8 | Conditional volatility | Realised estimators; GARCH, GJR, and EGARCH with Student-t innovations |
| v1.9 | Funding analytics | Perpetual-futures funding legs, venue differentials, hedge carry |
| v1.10 | Honest by default | `versus_gaussian` on every tail number; `honesty_check` on every track record; results that explain themselves |
| v1.11 | The first five minutes | Bundled datasets, `doctor()`, the `.ql` accessor, notebook renderings |

The current development line (1.12) is typed throughout and checked by mypy on every change, its tests cover more than 90 percent of the code, and its GARCH engine is validated against an independent implementation.

---

## Principles for what comes next

1. **Additive only.** A new release never breaks code written against an earlier one. When an interface needs to change, the old form keeps working alongside the new.
2. **Every number is computed.** Deterministic and reproducible, from the data you pass in. The network may supply data; it never supplies an answer, and no number in QuantLite comes from a model's opinion.
3. **Every number carries its caveats.** A point estimate travels with its error bar, its sample size, and the assumptions it rests on. Where a result can explain itself, it does.
4. **Validated against something outside ourselves.** A published result, an independent implementation, or a closed form. Self-consistency is not validation.
5. **Offline first.** Every example runs without a network or an API key.

---

## Next

### Multivariate volatility

Conditional covariance for a portfolio, not one asset at a time: dynamic conditional correlation (DCC) with Student-t innovations, built on the v1.8 engine. It composes with the copula and diversification modules, so the question "how correlated will these assets be in the next crisis?" gets a model-based answer with an error bar, instead of a historical average that is least reliable exactly when it matters.

### The ruin calculator

Peters' point, as a number you can put in a memo. Given a return distribution and a leverage, the time-average growth rate and the probability of ruin over a horizon. The ergodicity module has the ideas; this makes them a single call with a verdict, in the style of `honesty_check`.

### Named historical scenarios

Stress tests that name their history: 2008, March 2020, the Luna and FTX collapses, the August 2024 yen carry unwind. Built from recorded moves rather than invented shocks, so a stress result says "this is what happened" rather than "this is what someone imagined".

### Reference results

A page, backed by tests, reproducing headline numbers from the literature: tail exponents, deflated Sharpe examples, published GARCH fits. Anyone can check that QuantLite gets the same answers as the papers it implements.

### One result protocol

Every function returns a result that explains itself (`.explain()`), renders in a notebook, and converts to a dictionary. Functions that return plain dictionaries today move to results that still answer `result["key"]`, so nothing already written against them breaks.

---

## The Dream API

```python
import quantlite as ql

data = ql.fetch(["equity", "gold", "bonds", "crypto"], source="datasets", period="5y")
weights = ql.construct_portfolio(data, regime_aware=False)
result = ql.backtest(data, weights)
ql.tearsheet(result)
```

Fetch, allocate, test, report, offline, in four lines. The tearsheet says how wrong a normal model would have been about the tail, and whether the track record supports its own Sharpe. Swap `source="datasets"` for live data when you are ready.

---

## What QuantLite Will Never Be

- A GUI or desktop application
- A brokerage integration or live trading system
- A real-time streaming platform
- An ML/AI framework (users can build on top of our features)
- A Bloomberg terminal replacement

We are a library. We do one thing: make quantitative finance honest about risk. Everything else is someone else's job.
