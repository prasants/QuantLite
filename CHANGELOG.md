# Changelog

All notable changes to QuantLite are documented here.

---

## v1.11: The First Five Minutes

### Bundled datasets (`quantlite.datasets`)

- Four real, public-domain Federal Reserve series retrieved through FRED
  (10-year and 2-year Treasury yields, the effective federal funds rate,
  the broad dollar index), trimmed to 2000 onward, with the citation
  FRED asks for. Levels in percent; asking for returns on a yield raises.
- A seeded synthetic four-asset daily panel (equity, gold, bonds, crypto
  with jump-driven fat tails), labelled synthetic everywhere it appears,
  so the Dream API runs end to end offline via `source="datasets"`.
- Exchange data is deliberately not bundled; venue terms restrict
  redistribution.
- The quickstart, index, pipeline page, and README examples now run
  offline by default, with the live call shown as the alternative.

### `doctor()`

- Which optional extras are installed, what each unlocks, and the one
  line that installs it. Checks importability without importing, so a
  broken native install is reported rather than crashing the check.

### The `.ql` accessor (`quantlite.accessor`)

- `returns.ql.var()`, `.cvar()`, `.sharpe()`, `.versus_gaussian()`,
  `.honesty_check()`, `.garch()`; `frame.ql.hrp()`, `.regimes()`, and
  per-column `.versus_gaussian()` and `.honesty_check()`. Thin
  delegation only; registered by importing the module, never by the
  root package, so the score path stays pandas-free.

### Results that read like a briefing

- Every `Explainable` result renders itself in a notebook: a quiet
  table of fields, then the explanation. NaN reads as n/a, arrays are
  summarised by shape, and the HTML is escaped.

### Docs

- "The First Five Minutes" and "Recipes" pages.

---

## v1.10: Honest by Default

The library's argument, on every call, in one line.

### Versus Gaussian (`quantlite.risk.gaussian`)

- `versus_gaussian(returns, alpha, metric)`: the data's tail number
  beside what a normal model with the same mean and volatility would
  have said, and the ratio between them. "Your 99% CVaR is -6.8%. A
  normal model would have told you -3.1%. The normal model understates
  your tail by 2.2x." Four comparisons: VaR, CVaR, the frequency of
  k-sigma moves, and the average worst loss across windows.
- The data's number is never adjusted or clamped. Thin samples fall
  back to an extreme-value estimate and say so; a sample with no
  k-sigma move reports the ratio as unresolved, not zero; a sample
  thinner-tailed than normal reports a ratio below one.
- `with_ci=True` attaches a block-bootstrap interval, so the number
  never travels without its error bar.
- Imports no pandas; it sits on the score path.

### Results that explain themselves

- `Explainable` mixin in `core.types`: `.explain()` returns a
  plain-English paragraph built from the result's fields and its own
  caveats. Adopted by `VersusGaussian`, `GARCHFit`, `HedgeCarryResult`,
  and `HedgeCostResult`.
- The tearsheet carries a "versus Gaussian" line.

### Visualisation

- `quantlite.viz.gaussian.plot_versus_gaussian`: the return histogram
  with the normal curve, both tail thresholds direct-labelled, and the
  gap between them the only colour on the page.

### The honesty check (`quantlite.honesty_check`)

- One call, one verdict. Probabilistic Sharpe ratio, the expected best
  Sharpe that luck alone would produce from the number of trials, the
  deflated Sharpe ratio, the minimum track record for significance (and
  how many more years that is), a block-bootstrap interval on the
  Sharpe, and the probability of backtest overfitting when the trials
  are supplied. Sharpe ratios are annualised at the boundary; the
  statistics underneath stay per period, as the formulas require.
- Accepts a return series, a `BacktestResult`, or the pipeline's
  backtest dict. The tearsheet carries the verdict.
- `forensics.expected_max_sharpe` exposes the luck benchmark that was
  buried inside `deflated_sharpe_ratio`.

### Fixes

- `deflated_sharpe_ratio` with `n_trials=1` evaluated the normal
  quantile at zero (minus infinity) and returned a probability of 1.0
  for any strategy. A single trial now deflates against a benchmark of
  zero, which is to say it does not deflate, as it should not.

### Trust signals

- `py.typed` shipped; downstream type checkers now see the annotations.
- Coverage measured on every CI run.
- mypy is blocking for `volatility`, `core.types`, the funding modules,
  and the Gaussian modules, and advisory for the rest until the list is
  the whole package.

---

## v1.9: Funding Analytics

Perpetual futures never expire; funding is what tethers them to spot.
Anyone hedged across two venues pays or receives funding on both legs,
and when the venues' rates diverge the hedge bleeds a recurring cost
that naive hedge P/L arithmetic omits. `quantlite.crypto.funding`
computes it.

### Perp funding analytics (`quantlite.crypto.funding`)

- `funding_leg_cost`: per-settlement cashflows of one position. The sign
  convention is stated once and used everywhere: a positive rate means
  longs pay shorts; a positive cashflow means you pay.
- `funding_differential`: the per-hour-normalised gap between two
  venues, because an 8-hour rate and a 1-hour rate are not comparable
  raw.
- `hedge_carry`: net funding P/L of an internalised book plus its
  opposite-side hedge. Both legs' per-settlement cashflows are kept for
  audit, and the daily dispersion is reported next to the mean, because
  a mean without dispersion is a half-truth.
- `cumulative_hedge_cost`: funding plus round-trip taker fees plus
  slippage, in money and in annualised basis points of notional.
- `annualise_rate`: the one computation everyone fumbles, standardised.
  0.01% per 8-hour settlement is 10.95% per year, not the 3.65% that
  treating it as a daily rate would suggest.
- Accrual arithmetic is fencepost-exact: a settlement at time t pays for
  the interval ending at t, so n settlements at an 8-hour cadence cover
  n x 8 hours. With a constant rate, the annualised all-in cost agrees
  exactly with `annualise_rate`.
- Validation raises rather than papering over: NaN (dropping is an
  explicit opt-in), unsorted or duplicate timestamps, non-finite values,
  and inputs whose magnitude says percentages were passed where decimals
  belong. Interval inference tolerates real settlement gaps and venue
  timestamp jitter, but refuses irregular grids. Linear contracts only;
  coin-margined inverse perps are refused rather than mispriced.

### Funding data (`quantlite.data.funding`)

- `fetch_funding_history` via CCXT: settled rates with timestamps
  rounded to the second, because venue APIs stamp settlements with
  millisecond jitter that silently breaks cross-venue joins.
- `fetch_current_funding`: the venue's predicted next rate, marked
  `predicted=True` and kept out of history by construction.

### Visualisation

- `quantlite.viz.funding.plot_funding_carry`: both venues' funding in
  annualised terms with direct labels, and the hedged pair's cumulative
  net carry in money beneath. The chart calls `hedge_carry` for its
  arithmetic, so it cannot disagree with the numbers.

### Fixes

- PDF export treats a weasyprint install with missing native libraries
  (pango, cairo) as unavailable, so the matplotlib fallback engages as
  documented instead of crashing.

---

## v1.8: Conditional Volatility

Volatility clusters, and a library about fat tails should model it without
assuming the tails away. `quantlite.volatility` adds both halves of the job:
measuring what volatility was, and modelling what it is becoming.

### Realised volatility from OHLC bars (`quantlite.volatility.realised`)

Close-to-close volatility uses one of the four prices in every bar you paid
for. The range-based estimators use the rest:

- **Parkinson (1980):** high-low range; roughly five times more efficient
  than close-to-close on the same sample.
- **Garman-Klass (1980):** adds the open and close.
- **Rogers-Satchell (1991):** unbiased when the market trends.
- **Yang-Zhang (2000):** overnight plus intraday components; handles drift
  and gaps, and is the default.

```python
from quantlite.volatility import realised_volatility

vol = realised_volatility(ohlc_df)                 # full sample, Yang-Zhang
rolling = realised_volatility(ohlc_df, window=21)  # rolling Series
```

The DataFrame front end matches OHLC columns case-insensitively. Validation
is strict: inconsistent bars, non-positive prices, and NaN raise with
specifics rather than flowing into a confident number.

### GARCH with Student-t innovations (`quantlite.volatility.garch`)

GARCH(1,1), GJR-GARCH(1,1) with leverage asymmetry, and EGARCH(1,1), all
with fat-tailed innovations by default; the Gaussian is available, but you
must ask for it.

```python
from quantlite.volatility import arch_lm_test, fit_garch

stat, pvalue = arch_lm_test(returns)    # is there clustering at all?
fit = fit_garch(returns, model="gjr")   # Student-t by default
fit.forecast(horizon=20)                # annualised vol path
fit.forecast_var(0.05)                  # one-step conditional VaR
fit.simulate(n_periods=252, n_paths=1000, seed=7)
```

- A fitting engine built for convergence: internal scaling, transforms that
  enforce stationarity by construction, variance targeting by default,
  multi-start optimisation, and a variance path that runs as a single
  filter pass rather than a Python loop.
- A frozen `GARCHFit` result carrying parameters, information criteria,
  persistence, half-life, annualised conditional and unconditional
  volatility, standardised residuals, and honest notes: short samples,
  boundary parameters, and residuals the model cannot explain. Fits that
  fail to converge say so.
- Closed-form multi-step forecasts for GARCH and GJR; seeded
  simulation-based forecasts for EGARCH, which has no closed form.
- Self-contained diagnostics: Engle's ARCH-LM test and Ljung-Box.

### Chart and housekeeping

- `quantlite.viz.volatility.plot_conditional_volatility`: absolute returns
  as a grey backdrop, conditional volatility as the story, the long-run
  level as a dashed reference, and an optional forecast continuation.
  Direct labels, no legend.
- The test suite is green everywhere: the six HMM-dependent pipeline tests
  now skip cleanly when `hmmlearn` is absent, and `hmmlearn` joined the dev
  extras so CI exercises them.
- `requires-python` is now 3.10, matching the CI matrix and classifiers;
  Development Status moved from Alpha to Beta.
- The Firewall and Continuous Monitoring pages joined the docs navigation.
- 61 new tests; the suite stands at 876 passing.

---

## v1.7.1

### Lazy imports and a leaner core

- **Lazy package imports (PEP 562):** `quantlite/__init__.py` now imports
  submodules and public names on first access. Importing `quantlite.score` no
  longer pulls in pandas or matplotlib, so lightweight uses stay small (the
  score path needs only numpy and scipy), and `import quantlite` is faster. The
  full `from quantlite import X` and `quantlite.X` API is unchanged.
- **Annotation-only pandas imports** in `metrics`, `risk.metrics`, and
  `core.types` moved under `TYPE_CHECKING`, so the score path is pandas-free.
- Fixed `quantlite.__version__` (was stale at `1.6.0`).

---

## v1.7: The Firewall and Continuous Monitoring

### Continuous monitoring and early warning (`quantlite.score.monitoring`)

A point-in-time score says how good a record is today; monitoring says whether
it is deteriorating, early enough to act. Runs the scoring machinery forward
through time and raises alerts when a record turns.

```python
from quantlite.score import Monitor, Cadence, DataSource

monitor = Monitor(
    cadence=Cadence.DAILY,
    source=DataSource.EXCHANGE_CUSTODY,
    attester="exchange:quantmarket",
    account_ref="acct-7a3f",
)
for returns, as_of in venue_periods:
    for alert in monitor.observe(returns, as_of=as_of):
        notify(alert)
assert monitor.history.is_chain_valid()
```

- **Dual-window scoring:** an expanding window is the authoritative published
  number; a trailing window compared against the preceding equal-length window
  is the early-warning signal. Equal lengths make the comparison length-fair,
  and the divergence is measured on annualised Sharpe (uncapped, sensitive on
  short windows) rather than the integrity-capped composite.
- **Cadences:** daily, weekly, monthly, yearly.
- **Alerts:** `TRAILING_DIVERGENCE` (pre-emptive), `NEW_CRITICAL_FLAG`
  (manipulation emerging over time), `GRADE_DROP`, `SCORE_DROP`. Each alert
  references the triggering snapshot.
- **Auditable history:** every observation appends a hash-chained
  `ScoreSnapshot`; `ScoreHistory.is_chain_valid()` proves the record was not
  reordered or back-edited, and each snapshot stays firewall-verifiable.
- Thresholds are operator-tunable parameters; delivery (webhook, dashboard,
  polling) is a hosted adapter over the emitted data structures.
- Full specification in `docs/monitoring.md`.

### The firewall: provenance-aware scoring (`quantlite.score.provenance`)

A score is only as trustworthy as the data behind it, and the most dangerous
data is data supplied by the party being rated. The firewall makes the
QuantLite Score independent of who pays, enforced in code rather than policy.

```python
from quantlite.score import (
    compute_score, DataSource, SourceAttestation, AttestedScore,
)

result = compute_score(returns, n_trials=20)
attestation = SourceAttestation.create(
    source=DataSource.EXCHANGE_CUSTODY,
    account_ref="acct-7a3f",
    period_start="2024-01-01", period_end="2024-12-31",
    ingested_at="2025-01-04T09:00:00Z",
    returns=returns, attester="exchange:quantmarket",
)
report = AttestedScore(result.artifact, attestation).verify(returns)
assert report.ok and report.firewall_clean
```

- **`DataSource` / `is_independent`:** classifies a return series' origin.
  Exchange custody, fund administrator, prime broker, and allocator-supplied
  data are independent of the rated manager; manager-submitted data is not.
- **`SourceAttestation`:** binds an `input_digest` to a named source, period,
  and attester, sealed with its own SHA-256 hash under QLS-1.0
  canonicalisation. Tamper-evident and stable across re-serialisation.
- **`AttestedScore` / `FirewallReport`:** verifies a score and its provenance
  in one pass — artifact consistency, attestation consistency, digest
  agreement, score reproduction, and source independence. A manager-submitted
  score still reproduces; it simply is not firewall-clean.
- **`assert_firewall`:** hard gate raising `FirewallError` for tampered or
  non-independent attestations.
- Full specification and the marketplace-operator integration in
  `docs/firewall.md`.

---

## v1.6: The QuantLite Score

An open, versioned, verifiable rating for trading track records (`quantlite.score`), built on the forensics and resampling stack.

```python
from quantlite.score import compute_score, verify_artifact

result = compute_score(returns, n_trials=20)
print(result.score, result.grade)          # e.g. 72.4 B
payload = result.artifact.to_json()        # publish or store this
assert verify_artifact(payload, returns)   # anyone can reproduce it
```

- **Composite 0-100 score (methodology QLS-1.0):** Deflated Sharpe Ratio skill (35%), bootstrap robustness (20%), tail risk (20%), consistency (15%), track record sufficiency (10%). Letter grades A+ through F.
- **Integrity checks:** return smoothing, outlier dependence, the short-volatility signature, cherry-picked start dates, short records. Critical flags cap the score at 40, warnings at 70, and every flag travels with the result.
- **Verifiable artifacts:** every score ships as canonical JSON with a SHA-256 input digest and content hash. `verify_artifact()` recomputes the score from the original returns and confirms it bit for bit.
- **Deterministic by construction:** seeded bootstrap, platform-independent canonicalisation, frozen calibration constants per methodology version.
- Full specification in `docs/score.md`.

---

## v1.0: The Dream API

QuantLite v1.0 introduces the **Dream API**, a five-function pipeline that chains the entire quant workflow:

```python
import quantlite as ql

data = ql.fetch(["AAPL", "BTC-USD", "GLD", "TLT"], period="5y")
regimes = ql.detect_regimes(data, n_regimes=3)
weights = ql.construct_portfolio(data, regime_aware=True, regimes=regimes)
result = ql.backtest(data, weights)
ql.tearsheet(result, regimes=regimes, save="portfolio.txt")
```

### Regime-Aware Portfolio Construction

Weights automatically tilt defensive during crisis regimes, increasing allocations to bonds and gold while reducing equity exposure:

![Pipeline Equity Curve](https://raw.githubusercontent.com/prasants/QuantLite/main/docs/images/pipeline_equity_curve.png)

### Regime Risk Analysis

VaR, CVaR, volatility, skewness, and kurtosis computed separately for each market regime:

![Regime Risk Summary](https://raw.githubusercontent.com/prasants/QuantLite/main/docs/images/regime_risk_summary.png)

### Regime-Filtered Backtesting

Different weight sets applied per regime, with full performance attribution:

![Regime Filtered Backtest](https://raw.githubusercontent.com/prasants/QuantLite/main/docs/images/regime_filtered_backtest.png)

### v1.0 Module Reference

| Module | Description |
|--------|-------------|
| `quantlite.pipeline` | Dream API: `fetch`, `detect_regimes`, `construct_portfolio`, `backtest`, `tearsheet` |
| `quantlite.regime_integration` | Regime-conditional risk, defensive portfolio tilting, filtered backtesting, tearsheets |
| `quantlite.regimes` | HMM regime detection, Bayesian changepoint detection, conditional metrics |
| `quantlite.portfolio` | Markowitz, CVaR, risk parity, HRP, Black-Litterman, Kelly optimisation |
| `quantlite.backtesting` | Multi-asset engine with circuit breakers, slippage, regime-aware signals |
| `quantlite.risk` | VaR, CVaR, Sortino, Calmar, omega ratio, tail ratio, drawdown analysis |
| `quantlite.data` | Unified fetching: Yahoo Finance, CCXT, FRED, local files |
| `quantlite.distributions` | Student-t, stable, GPD, GEV fitting and simulation |
| `quantlite.simulation` | Fat-tail Monte Carlo: EVT-based, copula-based engines |
| `quantlite.viz` | Stephen Few-inspired charts: regimes, portfolios, risk dashboards |
| `quantlite.factors` | Classical factors, custom factors, tail risk factors |
| `quantlite.ergodicity` | Time-average vs ensemble-average growth, Kelly sizing |
| `quantlite.antifragile` | Barbell metrics, convexity scores, stress testing |
| `quantlite.scenarios` | Historical, hypothetical, and Monte Carlo scenario analysis |
| `quantlite.forensics` | Overfitting detection, data snooping tests, walk-forward analysis |
| `quantlite.contagion` | CoVaR, Delta CoVaR, MES, Granger causality |
| `quantlite.network` | Correlation networks, centrality, cascade simulation |
| `quantlite.diversification` | Effective Number of Bets, entropy, tail diversification |
| `quantlite.crypto` | On-chain risk, stablecoin depeg, exchange risk scoring |

---

## v0.9: Fat-Tail Monte Carlo

Three simulation families that go beyond naive Monte Carlo. Standard MC assumes returns are Gaussian and independent. QuantLite's fat-tail MC uses EVT for realistic tails, copulas for joint dependence, and regime switching for structural breaks.

### EVT Tail Simulation

Generate scenarios with GPD-fitted tails that respect the true shape of financial returns.

```python
import numpy as np
from quantlite.simulation import evt_tail_simulation, scenario_fan

rng = np.random.default_rng(42)
returns = np.concatenate([
    rng.normal(0.0003, 0.01, 900),
    rng.standard_t(3, 100) * 0.03,
])

# EVT-based scenario generation
simulated = evt_tail_simulation(returns, n_scenarios=20000, seed=42)
print(f"Historical 1st pctl: {np.percentile(returns, 1):.4f}")
print(f"Simulated 1st pctl:  {np.percentile(simulated, 1):.4f}")

# Fan chart across multiple horizons
fan = scenario_fan(returns, horizons=[1, 5, 21, 63, 252])
for h in fan["horizons"]:
    p5, p95 = fan["fans"][h]["5"], fan["fans"][h]["95"]
    print(f"  {h:>3}d: [{p5:+.2%}, {p95:+.2%}]")
```

![EVT Tail Simulation](docs/images/evt_tail_simulation.png)

![Scenario Fan](docs/images/scenario_fan.png)

### Copula Monte Carlo

Multivariate simulation that preserves fat-tailed marginals and captures tail dependence.

```python
import numpy as np
from quantlite.simulation import t_copula_mc, joint_tail_probability

rng = np.random.default_rng(42)
fund_a = np.concatenate([rng.normal(0.0005, 0.012, 900), rng.standard_t(3, 100) * 0.03])
fund_b = np.concatenate([rng.normal(0.0003, 0.015, 900), rng.standard_t(4, 100) * 0.025])
corr = np.array([[1.0, 0.6], [0.6, 1.0]])

# t-copula captures tail dependence that Gaussian copula misses
simulated = t_copula_mc([fund_a, fund_b], corr, df=4, n_scenarios=50000)

result = joint_tail_probability(simulated, thresholds=[-0.03, -0.03])
print(f"Joint crash probability: {result['joint_probability']:.4f}")
print(f"Marginal probabilities:  {result['marginal_probabilities']}")
```

![Copula Comparison](docs/images/copula_comparison.png)

![Stressed Correlations](docs/images/stressed_correlations.png)

### Regime-Switching Simulation

Paths that switch between calm, volatile, and crisis regimes via a Markov chain.

```python
import numpy as np
from quantlite.simulation import (
    regime_switching_simulation,
    reverse_stress_test,
    simulation_summary,
)

regimes = [
    {"mu": 0.0004, "sigma": 0.008},   # Calm
    {"mu": 0.0001, "sigma": 0.020},   # Volatile
    {"mu": -0.002, "sigma": 0.035},   # Crisis
]
transition = np.array([
    [0.95, 0.04, 0.01],
    [0.10, 0.80, 0.10],
    [0.05, 0.15, 0.80],
])

sim = regime_switching_simulation(regimes, transition, n_steps=252, n_scenarios=5000)
stats = simulation_summary(sim["returns"])
print(f"VaR 95%: {stats['var']['95%']:.2%}")
print(f"CVaR 95%: {stats['cvar']['95%']:.2%}")
print(f"P(loss > 20%): {stats['probability_of_ruin']['20%']:.2%}")
```

![Regime Simulation](docs/images/regime_simulation.png)

![Reverse Stress Test](docs/images/reverse_stress_test.png)

See [docs/simulation_evt.md](docs/simulation_evt.md), [docs/simulation_copula.md](docs/simulation_copula.md), and [docs/simulation_regime.md](docs/simulation_regime.md) for the full API reference.

---

## v0.8: Factor Models

Three modules for comprehensive factor analysis: classical academic models, custom factor tools, and tail-risk-aware factor decomposition.

### Classical Factor Models

Decompose returns into systematic factor exposures and genuine alpha.

```python
from quantlite.factors import fama_french_three, factor_summary

# Fama-French three-factor regression
result = fama_french_three(fund_returns, market, smb, hml)
print(f"Alpha: {result['alpha']:.5f} (t={result['t_stats']['alpha']:.2f})")
print(f"Market beta: {result['betas']['market']:.3f}")
print(f"R-squared: {result['r_squared']:.3f}")
```

![Factor Betas](docs/images/factor_betas.png)

### Custom Factor Tools

Build, test, and analyse proprietary factors.

```python
from quantlite.factors import CustomFactor, factor_portfolio, factor_decay

# Test factor decay
decay = factor_decay(returns, momentum_signal, max_lag=20)
print(f"Half-life: {decay['half_life']:.1f} periods")

# Build long-short portfolios
result = factor_portfolio(stock_returns, factor_values, n_quantiles=5)
print(f"Long-short spread: {result['spread'] * 252:.2%} annualised")
```

![Factor Quintiles](docs/images/factor_quintiles.png)

### Tail Risk Factor Analysis

Understand how factor exposures behave in the tails and across regimes.

```python
from quantlite.factors import tail_factor_beta, factor_crowding_score

# Tail betas: how exposures amplify in crises
result = tail_factor_beta(returns, [market, value], ["Market", "Value"])
for name in ["Market", "Value"]:
    print(f"{name}: full={result['full_betas'][name]:.2f}, "
          f"tail={result['tail_betas'][name]:.2f}")

# Factor crowding detection
crowd = factor_crowding_score([value_rets, momentum_rets])
print(f"Crowding score: {crowd['current_score']:.3f}")
```

![Factor Crowding](docs/images/factor_crowding.png)

See [docs/factors_classical.md](docs/factors_classical.md), [docs/factors_custom.md](docs/factors_custom.md), and [docs/factors_tail_risk.md](docs/factors_tail_risk.md) for the full API reference.

---

## v0.6: Systemic Risk and Diversification

Three new modules for understanding how risk propagates through portfolios and markets: contagion analysis, financial network modelling, and diversification diagnostics.

### Contagion and Systemic Risk

When one asset crashes, how much does it drag down the rest? CoVaR and Marginal Expected Shortfall measure the contagion channels that standard correlation misses.

```python
from quantlite.contagion import covar, systemic_risk_contributions

result = covar(market_returns, bank_returns, alpha=0.05)
print(f"Unconditional VaR: {result['var_b']:.4f}")
print(f"CoVaR (market stress): {result['covar']:.4f}")

contributions = systemic_risk_contributions(returns_df, alpha=0.05)
for asset, mes in contributions.items():
    print(f"{asset:15s} MES: {mes:+.4f}")
```

![CoVaR Comparison](docs/images/covar_comparison.png)

![Systemic Risk Contributions](docs/images/systemic_risk_contributions.png)

![Granger Causality](docs/images/granger_causality.png)

[Documentation: docs/contagion.md](docs/contagion.md)

### Financial Network Analysis

Model markets as networks. Find the most systemically important assets, simulate shock cascades, and detect communities of co-moving assets.

```python
from quantlite.network import network_summary, cascade_simulation

summary = network_summary(returns_df, threshold=0.4)
for i, name in enumerate(summary["nodes"]):
    print(f"{name:10s} centrality: {summary['centrality'][i]:.4f}")

cascade = cascade_simulation(
    summary["network"]["adjacency_matrix"],
    shock_node=0,
    shock_magnitude=-0.50,
)
```

![Correlation Network](docs/images/correlation_network.png)

![Cascade Simulation](docs/images/cascade_simulation.png)

![Eigenvector Centrality](docs/images/eigenvector_centrality.png)

[Documentation: docs/network.md](docs/network.md)

### Diversification Analysis

You think you are diversified. These six metrics tell you whether that is actually true, and whether your diversification survives crises.

```python
from quantlite.diversification import (
    effective_number_of_bets,
    tail_diversification,
)

enb = effective_number_of_bets(weights, cov)
print(f"Assets: 10, Effective bets: {enb:.1f}")

td = tail_diversification(returns_df, weights, alpha=0.05)
print(f"Normal diversification: {td['normal_diversification']:.3f}")
print(f"Tail diversification:   {td['tail_diversification']:.3f}")
```

![Diversification Metrics](docs/images/diversification_metrics.png)

![Tail Diversification](docs/images/tail_diversification.png)

![Marginal Tail Risk](docs/images/marginal_tail_risk.png)

[Documentation: docs/diversification.md](docs/diversification.md)

---

## v0.5: Honest Backtesting

Three new modules that answer the question every quant should ask but rarely does: "Is this backtest result real, or did I just get lucky?"

### Strategy Forensics

Most reported Sharpe ratios are inflated by multiple testing. The `quantlite.forensics` module implements Lopez de Prado's Deflated Sharpe Ratio framework to separate signal from noise.

```python
from quantlite.forensics import deflated_sharpe_ratio

# You tried 50 strategies and the best had Sharpe 1.8
dsr = deflated_sharpe_ratio(observed_sharpe=1.8, n_trials=50, n_obs=252)
print(f"Probability Sharpe is genuine: {dsr:.2%}")
```

![Deflated Sharpe](docs/images/deflated_sharpe.png)

![Minimum Track Record](docs/images/min_track_record.png)

![Signal Decay](docs/images/signal_decay.png)

[Documentation: docs/forensics.md](docs/forensics.md)

### Overfitting Detection

The more strategies you test, the more likely your best one is a fluke. Detect and quantify backtest overfitting with CSCV, walk-forward validation, and the TrialTracker.

```python
from quantlite.overfit import TrialTracker

with TrialTracker("momentum_search") as tracker:
    for lookback in [10, 20, 40, 60, 120]:
        tracker.log(params={"lookback": lookback}, sharpe=1.2, returns=returns)
    print(f"Overfitting probability: {tracker.overfitting_probability():.2%}")
```

![Overfitting Trials](docs/images/overfitting_trials.png)

![Walk-Forward Validation](docs/images/walk_forward.png)

[Documentation: docs/overfitting.md](docs/overfitting.md)

### Resampled Backtesting

A single backtest is a single draw from a distribution. Bootstrap methods build honest confidence intervals around any performance metric.

```python
from quantlite.resample import bootstrap_sharpe_distribution

result = bootstrap_sharpe_distribution(returns, n_samples=2000, seed=42)
print(f"Sharpe: {result['point_estimate']:.2f}")
print(f"95% CI: [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
```

![Sharpe Distribution](docs/images/sharpe_distribution.png)

![Drawdown CI](docs/images/drawdown_ci.png)

![Block vs Stationary](docs/images/block_vs_stationary.png)

[Documentation: docs/resampling.md](docs/resampling.md)

---

## v0.4: The Taleb Stack

Three new modules bringing Nassim Taleb's key ideas into quantitative practice: ergodicity economics, antifragility measurement, and scenario stress testing.

### Ergodicity Economics

The ensemble average lies. The time average tells the truth. Measure the gap and find the optimal Kelly leverage.

```python
from quantlite.ergodicity import time_average, ensemble_average, ergodicity_gap

returns = [0.50, -0.40, 0.50, -0.40, 0.50, -0.40]
print(f"Ensemble average: {ensemble_average(returns):+.4f}")   # +0.0500 (looks great)
print(f"Time average:     {time_average(returns):+.4f}")        # -0.0513 (you go broke)
print(f"Ergodicity gap:   {ergodicity_gap(returns):+.4f}")      # +0.1013 (the lie)
```

![Leverage vs Growth](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/ergodicity_leverage.png)

[Documentation: docs/ergodicity.md](docs/ergodicity.md)

### Antifragility Measurement

Quantify whether your portfolio gains from disorder or breaks under it.

```python
from quantlite.antifragile import antifragility_score

fragile_score = antifragility_score(short_vol_returns)     # Negative: fragile
robust_score = antifragility_score(index_returns)           # Near zero: robust
antifragile_score_ = antifragility_score(long_vol_returns)  # Positive: antifragile
```

![Antifragility Scores](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/antifragility_scores.png)

[Documentation: docs/antifragility.md](docs/antifragility.md)

### Scenario Stress Testing

Build crisis scenarios with a fluent API and stress-test your portfolio against historical and hypothetical crises.

```python
from quantlite.scenarios import stress_test, SCENARIO_LIBRARY

weights = {"SPX": 0.30, "BTC": 0.15, "ETH": 0.10, "BONDS_10Y": 0.30, "GLD": 0.15}
result = stress_test(weights, SCENARIO_LIBRARY["2008 GFC"])
print(f"Portfolio impact: {result['portfolio_impact']:.2%}")
print(f"Survives: {result['survival']}")
```

![Scenario Heatmap](https://raw.githubusercontent.com/prasants/QuantLite/main/examples/scenario_heatmap.png)

[Documentation: docs/scenarios.md](docs/scenarios.md)

---

## v0.3: Core Modules

Initial release of risk metrics, EVT, fat-tailed distributions, copulas, correlation analysis, HRP, regime detection, portfolio optimisation, rebalancing, backtesting engine, data connectors, data generation, instruments, and visualisation modules.

---

## v0.2: Foundation

Project scaffolding, basic risk metrics, and initial test suite.
