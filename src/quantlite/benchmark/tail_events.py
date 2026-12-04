"""Tail event performance backtesting.

Each crisis is specified by figures measured from the daily closes of one
named index over one named window (volatility, mean, skewness, kurtosis and
worst day all come from the same real sample, so they hold together). The
simulator reproduces a specification's mean, volatility and worst day
exactly, and its skewness and kurtosis approximately. Three VaR models are
estimated on the same simulated pre-crisis sample and counted against the
same simulated crisis days, at several confidence levels, over many trials.
"""

from __future__ import annotations

import functools
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, stats

from ..risk.metrics import value_at_risk

_MAX_DRAWS = 1000
_SEED_LIMIT = 2**32 - 1000  # leaves room for the crc32 offset added to pre-crisis seeds

# ---------------------------------------------------------------------------
# Crisis definitions
# ---------------------------------------------------------------------------

@dataclass
class CrisisSpec:
    """Specification for simulating a historical crisis period.

    The figures are measured from unadjusted daily closes of ``source``
    between ``start`` (the last close before the crisis) and ``end`` (the
    trough close). The pre-crisis figures are measured the same way over the
    trading days before ``start``. ``examples/measure_crisis_specifications.py``
    recomputes both from the sources.

    Attributes:
        name: Human-readable crisis name.
        key: Short key for identification.
        year: Primary year.
        duration_days: Trading days (daily returns) in the window.
        annualised_vol: Annualised volatility, the sample standard deviation
            of daily returns times the square root of ``periods_per_year``.
        worst_daily_loss: The window's worst single-day return. Every
            simulated path has exactly this minimum.
        skewness: Return distribution skewness (matched approximately).
        kurtosis_excess: Excess kurtosis (matched approximately).
        description: Brief description of the crisis.
        mean_daily_return: Mean daily return of the window. Every simulated
            path has exactly this mean.
        periods_per_year: Return periods in a year of the source (252 for an
            equity index, 365 for a market that trades every day).
        source: The series the figures were measured from.
        start: Date of the last close before the window.
        end: Date of the trough close, the last close of the window.
        worst_date: Date of the worst day in the real sample.
        pre_crisis_days: Daily returns in the pre-crisis sample.
        pre_crisis_vol: Annualised volatility of the pre-crisis sample.
        pre_crisis_mean: Mean daily return of the pre-crisis sample.
        pre_crisis_skewness: Skewness of the pre-crisis sample.
        pre_crisis_kurtosis_excess: Excess kurtosis of the pre-crisis sample.
    """
    name: str
    key: str
    year: int
    duration_days: int
    annualised_vol: float
    worst_daily_loss: float
    skewness: float
    kurtosis_excess: float
    description: str
    mean_daily_return: float = -0.001
    periods_per_year: int = 252
    source: str = ""
    start: str = ""
    end: str = ""
    worst_date: str = ""
    pre_crisis_days: int = 756
    pre_crisis_vol: float = 0.16
    pre_crisis_mean: float = 0.0003
    pre_crisis_skewness: float = -0.3
    pre_crisis_kurtosis_excess: float = 3.0


CRISES: list[CrisisSpec] = [
    CrisisSpec(
        name="Global Financial Crisis",
        key="gfc_2008",
        year=2008,
        duration_days=355,
        annualised_vol=0.3801,
        worst_daily_loss=-0.0903,
        skewness=0.16,
        kurtosis_excess=4.01,
        description="Lehman collapse, credit freeze, systemic bank failures.",
        mean_daily_return=-0.00207,
        periods_per_year=252,
        source="S&P 500",
        start="2007-10-09",
        end="2009-03-09",
        worst_date="2008-10-15",
        pre_crisis_days=756,
        pre_crisis_vol=0.1140,
        pre_crisis_mean=0.00046,
        pre_crisis_skewness=-0.26,
        pre_crisis_kurtosis_excess=2.01,
    ),
    CrisisSpec(
        name="Taper Tantrum",
        key="taper_2013",
        year=2013,
        duration_days=23,
        annualised_vol=0.2469,
        worst_daily_loss=-0.0448,
        skewness=-0.22,
        kurtosis_excess=-0.01,
        description="Fed signalled tapering of QE; bond and EM sell-off.",
        mean_daily_return=-0.00725,
        periods_per_year=252,
        source="iShares MSCI Emerging Markets ETF (EEM)",
        start="2013-05-21",
        end="2013-06-24",
        worst_date="2013-06-20",
        pre_crisis_days=756,
        pre_crisis_vol=0.2491,
        pre_crisis_mean=0.00030,
        pre_crisis_skewness=-0.26,
        pre_crisis_kurtosis_excess=3.17,
    ),
    CrisisSpec(
        name="COVID Crash",
        key="covid_2020",
        year=2020,
        duration_days=23,
        annualised_vol=0.7984,
        worst_daily_loss=-0.1198,
        skewness=0.22,
        kurtosis_excess=-0.08,
        description="Pandemic-driven market collapse, circuit breakers triggered.",
        mean_daily_return=-0.01663,
        periods_per_year=252,
        source="S&P 500",
        start="2020-02-19",
        end="2020-03-23",
        worst_date="2020-03-16",
        pre_crisis_days=756,
        pre_crisis_vol=0.1294,
        pre_crisis_mean=0.00052,
        pre_crisis_skewness=-0.61,
        pre_crisis_kurtosis_excess=5.12,
    ),
    CrisisSpec(
        name="Crypto Winter",
        key="crypto_2022",
        year=2022,
        duration_days=378,
        annualised_vol=0.6592,
        worst_daily_loss=-0.1615,
        skewness=-0.31,
        kurtosis_excess=3.50,
        description="Terra-Luna collapse, then FTX; broad crypto contagion.",
        mean_daily_return=-0.00324,
        periods_per_year=365,
        source="Bitcoin, Coinbase daily close (FRED CBBTCUSD)",
        start="2021-11-08",
        end="2022-11-21",
        worst_date="2022-06-13",
        pre_crisis_days=1095,
        pre_crisis_vol=0.7762,
        pre_crisis_mean=0.00299,
        pre_crisis_skewness=-0.43,
        pre_crisis_kurtosis_excess=8.71,
    ),
    CrisisSpec(
        name="SVB Collapse",
        key="svb_2023",
        year=2023,
        duration_days=40,
        annualised_vol=0.5621,
        worst_daily_loss=-0.1231,
        skewness=-0.83,
        kurtosis_excess=1.15,
        description="Silicon Valley Bank run, regional banking stress.",
        mean_daily_return=-0.01104,
        periods_per_year=252,
        source="SPDR S&P Regional Banking ETF (KRE)",
        start="2023-03-08",
        end="2023-05-04",
        worst_date="2023-03-13",
        pre_crisis_days=756,
        pre_crisis_vol=0.4181,
        pre_crisis_mean=0.00071,
        pre_crisis_skewness=0.07,
        pre_crisis_kurtosis_excess=5.69,
    ),
]


@functools.cache
def _fleishman_coefficients(skewness: float, excess_kurtosis: float) -> tuple[float, ...]:
    """Solve Fleishman's power-method coefficients (Fleishman 1978).

    The transform ``Y = a + b Z + c Z^2 + d Z^3`` of a standard normal ``Z``
    with ``a = -c`` has zero mean, unit variance and the requested skewness
    and excess kurtosis when ``b``, ``c`` and ``d`` solve three moment
    equations. Results are cached, since a backtest asks for the same pair
    in every trial.

    Args:
        skewness: Target skewness.
        excess_kurtosis: Target excess kurtosis.

    Returns:
        The tuple ``(a, b, c, d)``.

    Raises:
        ValueError: If no solution exists, which means the pair lies outside
            the region the power method can reach (roughly, the excess
            kurtosis must be at least ``1.58 * skewness**2 - 1.13``).
    """

    def equations(x: np.ndarray) -> list[float]:
        b, c, d = x
        return [
            b * b + 6 * b * d + 2 * c * c + 15 * d * d - 1.0,
            2 * c * (b * b + 24 * b * d + 105 * d * d + 2.0) - skewness,
            24 * (
                b * d
                + c * c * (1 + b * b + 28 * b * d)
                + d * d * (12 + 48 * b * d + 141 * c * c + 225 * d * d)
            ) - excess_kurtosis,
        ]

    starts = [(1.0, 0.0, 0.0), (0.9, 0.1, 0.05), (0.8, 0.2, 0.05), (0.7, 0.1, 0.1),
              (0.9, -0.1, 0.05), (0.6, 0.3, 0.1)]
    for start in starts:
        sol, _, ier, _ = optimize.fsolve(equations, start, full_output=True, xtol=1e-13)
        if ier == 1 and max(abs(v) for v in equations(sol)) < 1e-9:
            b, c, d = (float(v) for v in sol)
            return (-c, b, c, d)
    raise ValueError(
        f"skewness={skewness} with excess kurtosis={excess_kurtosis} is outside the region "
        "Fleishman's power method can reach. Lower the skewness or raise the kurtosis "
        "(excess kurtosis must be at least about 1.58 * skewness**2 - 1.13)."
    )


def _validate_spec(spec: CrisisSpec) -> None:
    """Raise ``ValueError`` naming the field if a specification cannot be simulated."""
    def bad(field_name: str, value: object, need: str) -> ValueError:
        return ValueError(f"{spec.key}: {field_name}={value!r}; {need}.")

    if isinstance(spec.duration_days, bool) or not isinstance(spec.duration_days, (int, np.integer)):
        raise bad("duration_days", spec.duration_days, "give a whole number of days")
    if isinstance(spec.pre_crisis_days, bool) or not isinstance(
            spec.pre_crisis_days, (int, np.integer)):
        raise bad("pre_crisis_days", spec.pre_crisis_days, "give a whole number of days")
    if not (np.isfinite(spec.periods_per_year) and spec.periods_per_year > 0):
        raise bad("periods_per_year", spec.periods_per_year,
                  "it must be positive (252 for trading days, 365 for calendar days)")
    for name in ("annualised_vol", "pre_crisis_vol"):
        value = getattr(spec, name)
        if not (np.isfinite(value) and value > 0):
            raise bad(name, value, "it must be a positive, finite annualised volatility")
    for name in ("worst_daily_loss", "mean_daily_return", "pre_crisis_mean", "skewness",
                 "kurtosis_excess", "pre_crisis_skewness", "pre_crisis_kurtosis_excess"):
        value = getattr(spec, name)
        if not np.isfinite(value):
            raise bad(name, value, "it must be a finite number")


def _simulate_crisis(spec: CrisisSpec, seed: int = 100) -> np.ndarray:
    """Generate synthetic returns with a specification's exact mean, volatility and worst day.

    The standardised shocks come from Fleishman's power method, so the
    skewness and excess kurtosis of the specification are used. One day, at a
    random place in the middle half of the window, is set to the worst day of
    the specification. The other days are shifted and scaled so that the whole
    path has exactly the specified mean and sample standard deviation
    (``ddof=1``, equal to ``annualised_vol / sqrt(periods_per_year)``), and the
    shocks are redrawn until none of them falls below the worst day. The
    named worst day is then the minimum of the path. Skewness and kurtosis
    are matched approximately: a sample of a few dozen days has a wide band
    around them.

    Args:
        spec: Crisis specification.
        seed: Random seed.

    Returns:
        Array of ``spec.duration_days`` daily returns.

    Raises:
        ValueError: If the window is shorter than four days, if the worst day
            alone is more than the volatility allows, if the skewness and
            excess kurtosis are outside the region the power method can
            reach, or if the worst day is too mild for the tails to stay
            above it in any of 1,000 draws.

    Notes:
        Before QuantLite 1.13 the shocks were scaled to the specified
        volatility, shifted by a fixed -0.1% a day, and the named worst day
        was written over one of them without rescaling. The path then had
        neither the specified volatility nor the named minimum: the 2008
        specification (55% volatility, excess kurtosis 5, worst day -8.9%)
        gave a worst simulated day near -17%. The specifications now come
        from measured closes and the path has exactly the specified mean,
        volatility and worst day. The mean is the specification's
        ``mean_daily_return`` instead of -0.1%.
    """
    _validate_spec(spec)
    n = int(spec.duration_days)
    if n < 4:
        raise ValueError(
            f"{spec.key}: duration_days={n}; a simulated crisis needs at least 4 days."
        )
    sd = spec.annualised_vol / np.sqrt(spec.periods_per_year)
    a, b, c, d = _fleishman_coefficients(spec.skewness, spec.kurtosis_excess)
    w = (spec.worst_daily_loss - spec.mean_daily_return) / sd
    if w >= 0:
        raise ValueError(
            f"{spec.key}: worst_daily_loss={spec.worst_daily_loss} is not below "
            f"mean_daily_return={spec.mean_daily_return}; give the worst day as a loss."
        )
    m_t = -w / (n - 1)
    var_t = ((n - 1) - w * w) / (n - 1) - m_t ** 2
    if var_t <= 0:
        floor = spec.mean_daily_return - sd * (n - 1) / np.sqrt(n)
        raise ValueError(
            f"{spec.key}: a worst day of {spec.worst_daily_loss:.4f} is {abs(w):.2f} standard "
            f"deviations below the mean, which leaves the other {n - 1} days no variance at "
            f"{spec.annualised_vol:.4f} annualised volatility. Raise annualised_vol or make "
            f"worst_daily_loss milder than {floor:.4f}."
        )
    rng = np.random.RandomState(seed)
    for _ in range(_MAX_DRAWS):
        z = rng.standard_normal(n)
        y = a + b * z + c * z ** 2 + d * z ** 3
        idx = int(rng.randint(n // 4, 3 * n // 4))
        others = np.delete(y, idx)
        others = (others - others.mean()) / others.std() * np.sqrt(var_t) + m_t
        if others.min() > w:
            return np.asarray(spec.mean_daily_return + sd * np.insert(others, idx, w))
    raise ValueError(
        f"{spec.key}: in {_MAX_DRAWS} draws the shocks always fell below the worst day of "
        f"{spec.worst_daily_loss:.4f}; with skewness {spec.skewness} and excess kurtosis "
        f"{spec.kurtosis_excess} that worst day is too mild. Lower worst_daily_loss, lower "
        "kurtosis_excess or raise annualised_vol."
    )


def _generate_pre_crisis(
    spec: CrisisSpec,
    n: int | None = None,
    seed: int = 200,
) -> np.ndarray:
    """Generate a pre-crisis sample with the specification's pre-crisis moments.

    A Fleishman power-method sample of ``n`` days with the population mean,
    volatility, skewness and excess kurtosis of the specification's
    pre-crisis columns. The sample moments differ from these by sampling
    error, as a real three-year sample would.

    Args:
        spec: Crisis specification.
        n: Number of days. Defaults to ``spec.pre_crisis_days``.
        seed: Random seed. It is mixed with the crisis key so that each
            crisis has its own stream.

    Returns:
        Array of daily returns.

    Notes:
        Before QuantLite 1.13 this was two regimes (500 days of Student-t
        shocks with a few added jumps, then 250 calm days at 0.6% a day)
        that did not depend on the specification, so every crisis was
        estimated from the same kind of history. The mean, volatility,
        skewness and kurtosis now come from the three years of the real
        series before the crisis, for example 11.4% volatility for 2008 and
        77.6% for the 2022 crypto winter.
    """
    _validate_spec(spec)
    if n is None:
        n = int(spec.pre_crisis_days)
    if n < 2:
        raise ValueError(f"n={n}; a pre-crisis sample needs at least 2 days.")
    rng = np.random.RandomState(seed + zlib.crc32(spec.key.encode()) % 1000)
    a, b, c, d = _fleishman_coefficients(spec.pre_crisis_skewness, spec.pre_crisis_kurtosis_excess)
    z = rng.standard_normal(n)
    y = a + b * z + c * z ** 2 + d * z ** 3
    sd = spec.pre_crisis_vol / np.sqrt(spec.periods_per_year)
    return np.asarray(spec.pre_crisis_mean + sd * y)


def _trial_seeds(seed: int, position: int, trial: int) -> tuple[int, int]:
    """Seeds for the pre-crisis sample and the crisis path of one trial.

    Derived from ``seed``, the crisis's position in ``CRISES`` and the trial
    number with ``numpy.random.SeedSequence``, so the numbers are the same in
    every process and a crisis gets the same trials whether it runs alone or
    with the others.

    Args:
        seed: Base random seed (not negative).
        position: Index of the crisis in ``CRISES``.
        trial: Trial number.

    Returns:
        ``(pre_crisis_seed, crisis_seed)``, each below ``2**32 - 1000``.
    """
    if seed < 0:
        raise ValueError(f"seed={seed}; use a seed of 0 or more.")
    words = np.random.SeedSequence([seed, position, trial]).generate_state(2)
    return int(words[0]) % _SEED_LIMIT, int(words[1]) % _SEED_LIMIT


# ---------------------------------------------------------------------------
# VaR methods
# ---------------------------------------------------------------------------

def _gaussian_var(
    returns: np.ndarray,
    alpha: float = 0.05,
    lookback: int | None = None,
) -> float:
    """Parametric Gaussian VaR: the sample mean plus the sample standard deviation times z.

    Args:
        returns: Return series.
        alpha: Significance level.
        lookback: Number of most recent observations to use. ``None`` (the
            default) uses the whole sample.

    Returns:
        VaR estimate (negative).

    Raises:
        ValueError: If ``lookback`` is given and is below 2.

    Notes:
        Before QuantLite 1.13 the default was ``lookback=250``. In the
        backtest that gave the Gaussian model the last 250 calm days while
        the other models used all 750, so its VaR reflected the window and
        not the method: for the 2008 crisis the old default run gave a
        Gaussian 95% VaR of -0.95% from the last 250 days against an EVT VaR
        of -2.2% from all 750. Pass ``lookback=250`` for the old behaviour.
    """
    if lookback is not None:
        if lookback < 2:
            raise ValueError(f"lookback={lookback}; use at least 2 observations or None.")
        returns = returns[-lookback:]
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    return float(mu + sigma * stats.norm.ppf(alpha))


def _evt_var(returns: np.ndarray, alpha: float = 0.05) -> float:
    """QuantLite EVT VaR by peaks over threshold on the full sample.

    Fits a generalised Pareto tail to the losses beyond the 90th
    percentile of the whole return history.

    Args:
        returns: Return series.
        alpha: Significance level.

    Returns:
        VaR estimate (negative).
    """
    return value_at_risk(returns, alpha=alpha, method="evt")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class CrisisResult:
    """Result of tail event analysis for one crisis.

    The VaR figures and rates are at ``alpha`` and pooled over ``n_trials``
    independent trials. ``coverage`` holds every model at every level.

    Attributes:
        crisis_name: Name of the crisis.
        crisis_key: Short identifier.
        year: Crisis year.
        actual_worst_loss: The crisis's worst daily return, the minimum of
            every simulated path.
        gaussian_var: Median across trials of the Gaussian VaR at ``alpha``.
        evt_var: Median across trials of the EVT VaR at ``alpha``.
        gaussian_violation_rate: Pooled crisis days below the Gaussian VaR,
            over pooled crisis days.
        evt_violation_rate: The same for the EVT VaR.
        gaussian_pass: Whether the Gaussian rate is at most ``alpha * tolerance``.
        evt_pass: Whether the EVT rate is at most ``alpha * tolerance``.
        crisis_returns: The first trial's simulated crisis returns.
        pre_crisis_returns: The first trial's pre-crisis estimation returns.
        alpha: Tail probability of the figures above.
        n_trials: Number of independent trials pooled.
        historical_var: Median across trials of the historical VaR at ``alpha``.
        historical_violation_rate: Pooled violation rate of the historical VaR.
        coverage: One row per model and level with keys ``method``
            ("Gaussian", "Historical", "EVT"), ``alpha``, ``confidence``,
            ``var`` (median across trials), ``breaches``, ``n_days``,
            ``violation_rate``, ``breach_ratio`` (violation rate over alpha)
            and ``worst_over_var`` (the worst day divided by the median VaR,
            how many times the model's stated loss the worst day was).
    """
    crisis_name: str
    crisis_key: str
    year: int
    actual_worst_loss: float
    gaussian_var: float
    evt_var: float
    gaussian_violation_rate: float
    evt_violation_rate: float
    gaussian_pass: bool
    evt_pass: bool
    crisis_returns: np.ndarray = field(repr=False)
    pre_crisis_returns: np.ndarray = field(repr=False)
    alpha: float = 0.05
    n_trials: int = 1
    historical_var: float = float("nan")
    historical_violation_rate: float = float("nan")
    coverage: list[dict[str, Any]] = field(default_factory=list)


_MODELS = ("Gaussian", "Historical", "EVT")


def run_tail_event_analysis(
    crises: Sequence[str | CrisisSpec] | None = None,
    alpha: float = 0.001,
    seed: int = 42,
    tolerance: float = 2.0,
    *,
    alphas: Sequence[float] = (0.05, 0.01, 0.001),
    n_trials: int = 200,
) -> list[CrisisResult]:
    """Run tail event backtesting across historical crisis simulations.

    For each crisis, ``n_trials`` independent trials each simulate a
    pre-crisis sample and a crisis path. Three models are estimated on the
    whole pre-crisis sample of the trial: Gaussian (mean plus standard
    deviation times the normal quantile), historical (the empirical
    quantile) and EVT (peaks over threshold). Breaches are the crisis days
    below the VaR, pooled over the trials, at every level in ``alphas`` and
    at ``alpha``.

    Args:
        crises: Crises to analyse: keys of ``CRISES``, or ``CrisisSpec``
            objects of your own, or a mixture. Defaults to all of ``CRISES``.
        alpha: VaR significance level of the headline figures in each
            ``CrisisResult``.
        seed: Base random seed. Trial ``t`` of the crisis at position ``i``
            in ``CRISES`` uses seeds derived from ``(seed, i, t)``; a
            specification of your own takes its position from its key.
        tolerance: Violation rate tolerance multiplier. A method passes
            if its pooled violation rate is at most ``alpha * tolerance``.
        alphas: Levels reported in ``CrisisResult.coverage`` (0.05, 0.01
            and 0.001 are the 95%, 99% and 99.9% levels).
        n_trials: Independent trials per crisis.

    Returns:
        List of ``CrisisResult`` objects: the crises of ``CRISES`` in that
        list's order, then any specifications of your own in the order given.

    Raises:
        KeyError: If a crisis key is not in ``CRISES``; the message lists the
            valid keys.
        ValueError: If ``alpha`` or a level in ``alphas`` is not between 0 and
            1, if ``n_trials`` is below 1, if a model cannot be estimated at a
            level, or if a specification cannot be simulated (the message
            names the field).

    Notes:
        Before QuantLite 1.13 the default ``alpha`` was 0.05, each crisis was
        one pair of simulated paths, the Gaussian VaR used the last 250
        pre-crisis days while the EVT VaR used all 750, and an unknown key in
        ``crises`` was dropped without a message. At 95% the models do not
        differ once they share a sample; the difference is in the far tail,
        so the default is now 0.001. The 2008 specification's old default
        run gave a Gaussian violation rate of 32.4% against 17.6% for EVT
        from a single path. Every model now uses the same sample, and the
        rates are pooled over ``n_trials`` trials.
    """
    valid = [c.key for c in CRISES]
    if crises is None:
        selected = list(enumerate(CRISES))
    else:
        own = [c for c in crises if isinstance(c, CrisisSpec)]
        keys = [c for c in crises if not isinstance(c, CrisisSpec)]
        unknown = [k for k in keys if k not in valid]
        if unknown:
            raise KeyError(
                f"Unknown crisis key(s) {unknown}. Choose from {valid}, or pass a CrisisSpec."
            )
        selected = [(i, c) for i, c in enumerate(CRISES) if c.key in keys]
        # A specification of the caller's own gets a position past the library's,
        # fixed by its key, so its random streams do not depend on what else is run.
        selected += [(len(CRISES) + zlib.crc32(c.key.encode()) % 100_000, c) for c in own]
    # Each level once, in the order given: a repeated level would be counted twice.
    levels = list(dict.fromkeys([*(float(a) for a in alphas), float(alpha)]))
    for a in levels:
        if not 0 < a < 1:
            raise ValueError(f"alpha={a}; give a tail probability between 0 and 1, e.g. 0.01.")
    if n_trials < 1:
        raise ValueError(f"n_trials={n_trials}; use at least 1 trial.")

    results = []
    for position, spec in selected:
        var_draws: dict[str, dict[float, list[float]]] = {
            m: {a: [] for a in levels} for m in _MODELS
        }
        breaches: dict[str, dict[float, int]] = {m: {a: 0 for a in levels} for m in _MODELS}
        n_days = 0
        first_pre: np.ndarray | None = None
        first_crisis: np.ndarray | None = None
        for t in range(n_trials):
            pre_seed, crisis_seed = _trial_seeds(seed, position, t)
            pre = _generate_pre_crisis(spec, seed=pre_seed)
            crisis = _simulate_crisis(spec, seed=crisis_seed)
            if t == 0:
                first_pre, first_crisis = pre, crisis
            n_days += len(crisis)
            for a in levels:
                try:
                    estimates = {
                        "Gaussian": _gaussian_var(pre, a),
                        "Historical": float(value_at_risk(pre, a, "historical")),
                        "EVT": _evt_var(pre, a),
                    }
                except ValueError as exc:
                    raise ValueError(
                        f"{spec.key}, alpha={a}: {exc} Choose a smaller alpha or a longer "
                        "pre-crisis sample."
                    ) from exc
                for model, var in estimates.items():
                    var_draws[model][a].append(var)
                    breaches[model][a] += int(np.sum(crisis < var))
        assert first_pre is not None and first_crisis is not None

        coverage: list[dict[str, Any]] = []
        for model in _MODELS:
            for a in levels:
                med = float(np.median(var_draws[model][a]))
                rate = breaches[model][a] / n_days
                coverage.append({
                    "method": model,
                    "alpha": a,
                    "confidence": 1.0 - a,
                    "var": med,
                    "breaches": breaches[model][a],
                    "n_days": n_days,
                    "violation_rate": rate,
                    "breach_ratio": rate / a,
                    "worst_over_var": spec.worst_daily_loss / med,
                })

        def head(model: str, coverage: list[dict[str, Any]] = coverage) -> dict[str, Any]:
            return next(r for r in coverage if r["method"] == model and r["alpha"] == alpha)

        g, h, e = head("Gaussian"), head("Historical"), head("EVT")
        threshold = alpha * tolerance
        results.append(CrisisResult(
            crisis_name=spec.name,
            crisis_key=spec.key,
            year=spec.year,
            actual_worst_loss=float(np.min(first_crisis)),
            gaussian_var=g["var"],
            evt_var=e["var"],
            gaussian_violation_rate=g["violation_rate"],
            evt_violation_rate=e["violation_rate"],
            gaussian_pass=g["violation_rate"] <= threshold,
            evt_pass=e["violation_rate"] <= threshold,
            crisis_returns=first_crisis,
            pre_crisis_returns=first_pre,
            alpha=alpha,
            n_trials=n_trials,
            historical_var=h["var"],
            historical_violation_rate=h["violation_rate"],
            coverage=coverage,
        ))

    return results
