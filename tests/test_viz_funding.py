"""Tests for quantlite.viz.funding."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quantlite.viz.funding import plot_funding_carry


def make_rates(values, interval_hours=8, start="2024-01-01"):
    idx = pd.date_range(start=start, periods=len(values), freq=f"{interval_hours}h", tz="UTC")
    return pd.Series(list(values), index=idx, dtype=float)


@pytest.fixture
def two_venues():
    rng = np.random.RandomState(11)
    house = make_rates(rng.normal(1e-4, 3e-5, 90))
    hedge = make_rates(rng.normal(1.5e-4, 3e-5, 90))
    return house, hedge


def test_returns_figure_and_two_axes(two_venues):
    house, hedge = two_venues
    fig, (ax_top, ax_bottom) = plot_funding_carry(house, hedge, 100_000.0, "short")
    assert fig is not None
    assert len(ax_top.lines) >= 2  # two venue steps plus the zero line
    assert len(ax_bottom.lines) >= 1
    plt.close(fig)


def test_direct_labels_not_legend(two_venues):
    house, hedge = two_venues
    fig, (ax_top, ax_bottom) = plot_funding_carry(house, hedge, 100_000.0, "short")
    assert ax_top.get_legend() is None
    assert ax_bottom.get_legend() is None
    texts = [t.get_text() for t in ax_top.texts]
    assert any("house" in t for t in texts)
    assert any("hedge" in t for t in texts)
    plt.close(fig)


def test_bleeding_pair_gets_negative_final_label(two_venues):
    # Hedge venue funding above house venue funding with the house
    # short: the pair bleeds, and the final label says so.
    house = make_rates([0.0001] * 30)
    hedge = make_rates([0.0003] * 30)
    fig, (_, ax_bottom) = plot_funding_carry(house, hedge, 100_000.0, "short")
    labels = [t.get_text() for t in ax_bottom.texts]
    assert any(t.strip().startswith("-") for t in labels)
    plt.close(fig)


def test_bad_side_raises(two_venues):
    house, hedge = two_venues
    with pytest.raises(ValueError, match="side"):
        plot_funding_carry(house, hedge, 100_000.0, "sideways")


def test_custom_labels_appear(two_venues):
    house, hedge = two_venues
    fig, (ax_top, _) = plot_funding_carry(
        house, hedge, 100_000.0, "short", house_label="binance", hedge_label="bybit"
    )
    texts = " ".join(t.get_text() for t in ax_top.texts)
    assert "binance" in texts and "bybit" in texts
    plt.close(fig)
