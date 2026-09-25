"""Tests for quantlite.viz.gaussian."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantlite.viz.gaussian import plot_versus_gaussian


@pytest.fixture
def fat_tailed():
    return np.random.RandomState(0).standard_t(3, 3000) * 0.01


def test_returns_figure_and_axes(fat_tailed):
    fig, ax = plot_versus_gaussian(fat_tailed)
    assert fig is not None and ax is not None
    plt.close(fig)


def test_gap_is_shaded_and_labelled(fat_tailed):
    fig, ax = plot_versus_gaussian(fat_tailed, metric="cvar", bins=80)
    # 80 histogram bars plus the shaded gap; the gap is the translucent one.
    assert len(ax.patches) > 80
    assert any(abs((p.get_alpha() or 1.0) - 0.12) < 1e-9 for p in ax.patches)
    texts = [t.get_text() for t in ax.texts]
    assert any("data" in t for t in texts)
    assert any("normal" in t for t in texts)
    assert any("understated" in t for t in texts)
    plt.close(fig)


def test_no_legend(fat_tailed):
    fig, ax = plot_versus_gaussian(fat_tailed)
    assert ax.get_legend() is None
    plt.close(fig)


def test_sigma_move_variant(fat_tailed):
    fig, ax = plot_versus_gaussian(fat_tailed, metric="sigma_move", k=3.0)
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "moves beyond 3 sigma" in texts
    assert "normal expects" in texts
    plt.close(fig)


def test_thin_tail_says_overstated():
    uniform = np.random.RandomState(2).uniform(-0.02, 0.02, 3000)
    fig, ax = plot_versus_gaussian(uniform, metric="cvar")
    texts = " ".join(t.get_text() for t in ax.texts)
    assert "overstated" in texts
    plt.close(fig)


def test_worst_loss_not_charted(fat_tailed):
    with pytest.raises(ValueError, match="charts"):
        plot_versus_gaussian(fat_tailed, metric="worst_loss")


def test_nan_raises(fat_tailed):
    with_nan = fat_tailed.copy()
    with_nan[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        plot_versus_gaussian(with_nan)
