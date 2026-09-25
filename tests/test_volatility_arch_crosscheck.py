"""Independent validation of the GARCH engine against the ``arch`` package.

The parameter-recovery tests in ``test_volatility_garch`` check the
engine against series simulated by the same test file; a shared sign
error in recursion and simulator would pass them. These tests fit the
same data with Kevin Sheppard's ``arch``, an independent and widely used
implementation, and require the two to agree.

The comparison is like for like: ``arch`` fits percentage returns with
a constant mean and standardised Student-t innovations, which is what
QuantLite does internally, and its GJR and EGARCH parameterisations
match QuantLite's. Tolerances are roughly ten times the disagreement
observed on these seeds when the tests were written, so they catch a
real divergence without flapping on optimiser noise.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

arch = pytest.importorskip("arch")

from quantlite.volatility import fit_garch  # noqa: E402

N_OBS = 5000


def _simulate(model: str, seed: int, omega: float, alpha: float, beta: float,
              gamma: float = 0.0, nu: float = 6.0) -> np.ndarray:
    """Simulate returns (in return units) from a known Student-t GARCH-family model."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, N_OBS) / math.sqrt(nu / (nu - 2.0))
    r = np.empty(N_OBS)
    if model == "egarch":
        e_abs = (2.0 * math.sqrt(nu - 2.0) * math.gamma((nu + 1.0) / 2.0)
                 / (math.sqrt(math.pi) * (nu - 1.0) * math.gamma(nu / 2.0)))
        log_s2 = 0.0
        for t in range(N_OBS):
            r[t] = math.exp(log_s2 / 2.0) * z[t]
            log_s2 = omega + alpha * (abs(z[t]) - e_abs) + gamma * z[t] + beta * log_s2
    else:
        s2 = omega / (1.0 - alpha - beta - gamma / 2.0)
        for t in range(N_OBS):
            r[t] = math.sqrt(s2) * z[t]
            s2 = omega + (alpha + gamma * (r[t] < 0.0)) * r[t] ** 2 + beta * s2
    return r / 100.0


def _fit_arch(r: np.ndarray, model: str):
    kwargs = {"mean": "Constant", "dist": "t", "p": 1, "q": 1}
    if model == "gjr":
        am = arch.arch_model(r * 100.0, vol="GARCH", o=1, **kwargs)
    elif model == "egarch":
        am = arch.arch_model(r * 100.0, vol="EGARCH", o=1, **kwargs)
    else:
        am = arch.arch_model(r * 100.0, vol="GARCH", **kwargs)
    res = am.fit(disp="off")
    p = res.params
    params = {"omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"], "nu": p["nu"]}
    if model in ("gjr", "egarch"):
        params["gamma"] = p["gamma[1]"]
    return res, params


CASES = [
    ("garch", {"omega": 0.02, "alpha": 0.08, "beta": 0.90}),
    ("gjr", {"omega": 0.02, "alpha": 0.03, "beta": 0.88, "gamma": 0.12}),
    ("egarch", {"omega": 0.0, "alpha": 0.15, "beta": 0.97, "gamma": -0.08}),
]


@pytest.mark.parametrize(("model", "truth"), CASES, ids=[c[0] for c in CASES])
def test_unconstrained_fit_matches_arch(model, truth):
    r = _simulate(model, seed=1, **truth)
    ours = fit_garch(r, model=model, dist="t", variance_targeting=False)
    res, theirs = _fit_arch(r, model)

    assert ours.converged
    for name in ("alpha", "beta", "gamma"):
        if name in theirs:
            assert ours.params[name] == pytest.approx(theirs[name], abs=0.005), name
    assert ours.params["nu"] == pytest.approx(theirs["nu"], abs=0.1)
    assert ours.params["omega"] == pytest.approx(theirs["omega"], abs=0.05)
    corr = np.corrcoef(ours.conditional_volatility, res.conditional_volatility)[0, 1]
    assert corr > 0.999
    # Backcasts differ slightly, so the two maxima are not identical, but
    # they must be close: observed gaps were under half a log-likelihood unit.
    assert abs(ours.loglik - res.loglikelihood) < 3.0


@pytest.mark.parametrize(("model", "truth"), CASES, ids=[c[0] for c in CASES])
def test_variance_targeting_stays_close_to_arch(model, truth):
    # Variance targeting constrains omega, so the parameters move a little;
    # the volatility path and the likelihood must not.
    r = _simulate(model, seed=2, **truth)
    ours = fit_garch(r, model=model, dist="t", variance_targeting=True)
    res, _ = _fit_arch(r, model)

    assert ours.converged
    corr = np.corrcoef(ours.conditional_volatility, res.conditional_volatility)[0, 1]
    assert corr > 0.999
    assert ours.loglik <= res.loglikelihood + 3.0
    assert res.loglikelihood - ours.loglik < 10.0
