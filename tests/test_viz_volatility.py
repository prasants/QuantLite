"""Tests for quantlite.viz.volatility."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantlite.viz.volatility import plot_conditional_volatility
from quantlite.volatility import fit_garch


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.RandomState(3)
    returns = pd.Series(
        rng.standard_t(6, 600) * 0.008,
        index=pd.date_range("2022-01-03", periods=600, freq="B"),
    )
    return returns, fit_garch(returns)


class TestPlotConditionalVolatility:
    def test_basic_chart(self, fitted):
        returns, fit = fitted
        fig, ax = plot_conditional_volatility(returns, fit)
        assert ax.get_ylim()[0] == 0.0
        assert len(ax.lines) >= 2  # backdrop and conditional line
        plt.close(fig)

    def test_with_forecast(self, fitted):
        returns, fit = fitted
        fig, ax = plot_conditional_volatility(returns, fit, forecast_horizon=30)
        assert len(ax.lines) >= 3  # plus the forecast line
        plt.close(fig)

    def test_plain_array_input(self, fitted):
        returns, fit = fitted
        fig, ax = plot_conditional_volatility(returns.to_numpy(), fit, forecast_horizon=5)
        plt.close(fig)

    def test_length_mismatch_raises(self, fitted):
        returns, fit = fitted
        with pytest.raises(ValueError, match="disagree on length"):
            plot_conditional_volatility(returns.iloc[:100], fit)

    def test_negative_horizon_raises(self, fitted):
        returns, fit = fitted
        with pytest.raises(ValueError, match="non-negative"):
            plot_conditional_volatility(returns, fit, forecast_horizon=-1)
