"""Tests for risk metric computation functions."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.risk_metrics import (
    compute_calmar_ratio,
    compute_max_drawdown,
    compute_sharpe_ratio,
    compute_sortino_ratio,
)


class TestSharpeRatio:
    def test_known_values(self):
        W_T = np.array([1.0, 2.0, 3.0])
        result = compute_sharpe_ratio(W_T, T=1.0)
        expected = np.mean(W_T) / np.std(W_T) * np.sqrt(1.0)
        assert result["sharpe"] == pytest.approx(expected, rel=1e-10)
        assert result["mean_wt"] == pytest.approx(2.0)
        assert result["n_paths"] == 3

    def test_annualisation(self):
        W_T = np.array([1.0, 2.0, 3.0])
        r1 = compute_sharpe_ratio(W_T, T=1.0)
        r2 = compute_sharpe_ratio(W_T, T=0.25)
        assert r2["sharpe"] == pytest.approx(r1["sharpe"] * 2.0, rel=1e-10)

    def test_zero_std(self):
        W_T = np.array([5.0, 5.0, 5.0])
        result = compute_sharpe_ratio(W_T, T=1.0)
        assert result["sharpe"] == float("inf")

    def test_zero_mean_zero_std(self):
        W_T = np.array([0.0, 0.0, 0.0])
        result = compute_sharpe_ratio(W_T, T=1.0)
        assert result["sharpe"] == 0.0

    def test_negative_mean_zero_std(self):
        W_T = np.array([-3.0, -3.0, -3.0])
        result = compute_sharpe_ratio(W_T, T=1.0)
        assert result["sharpe"] == float("-inf")


class TestMaxDrawdown:
    def test_known_path(self):
        # path: 0 → 1 → 3 → 2 → 4 → 1
        # running_max: 0, 1, 3, 3, 4, 4
        # drawdown:    0, 0, 0, 1, 0, 3
        # MDD = 3
        W_path = np.array([[0.0, 1.0, 3.0, 2.0, 4.0, 1.0]])
        result = compute_max_drawdown(W_path)
        assert result["mean_mdd"] == pytest.approx(3.0)
        assert result["max_mdd"] == pytest.approx(3.0)

    def test_monotonically_increasing(self):
        W_path = np.array([[0.0, 1.0, 2.0, 3.0, 4.0]])
        result = compute_max_drawdown(W_path)
        assert result["mean_mdd"] == pytest.approx(0.0)
        assert result["max_mdd"] == pytest.approx(0.0)

    def test_monotonically_decreasing(self):
        W_path = np.array([[4.0, 3.0, 2.0, 1.0, 0.0]])
        result = compute_max_drawdown(W_path)
        assert result["mean_mdd"] == pytest.approx(4.0)

    def test_multiple_paths(self):
        W_path = np.array([
            [0.0, 2.0, 1.0, 3.0],  # MDD = 2-1 = 1
            [0.0, 5.0, 1.0, 2.0],  # MDD = 5-1 = 4
        ])
        result = compute_max_drawdown(W_path)
        assert result["mean_mdd"] == pytest.approx(2.5)
        assert result["max_mdd"] == pytest.approx(4.0)
        assert result["median_mdd"] == pytest.approx(2.5)

    def test_flat_path(self):
        W_path = np.array([[1.0, 1.0, 1.0, 1.0]])
        result = compute_max_drawdown(W_path)
        assert result["mean_mdd"] == pytest.approx(0.0)


class TestSortinoRatio:
    def test_all_positive(self):
        W_T = np.array([1.0, 2.0, 3.0])
        assert compute_sortino_ratio(W_T) == float("inf")

    def test_mixed(self):
        W_T = np.array([1.0, -1.0, 2.0, -2.0])
        mean_wt = np.mean(W_T)
        neg = W_T[W_T < 0]
        downside_std = np.sqrt(np.mean(neg ** 2))
        expected = mean_wt / downside_std * np.sqrt(1.0)
        assert compute_sortino_ratio(W_T, T=1.0) == pytest.approx(expected, rel=1e-10)

    def test_all_negative(self):
        W_T = np.array([-1.0, -2.0, -3.0])
        result = compute_sortino_ratio(W_T, T=1.0)
        assert result < 0


class TestCalmarRatio:
    def test_zero_drawdown(self):
        assert compute_calmar_ratio(mean_wt=1.0, mean_mdd=0.0) == float("inf")

    def test_known_values(self):
        # annualised return = 2.0 / 1.0 = 2.0, mean_mdd = 0.5
        assert compute_calmar_ratio(mean_wt=2.0, mean_mdd=0.5, T=1.0) == pytest.approx(4.0)

    def test_negative_return_zero_drawdown(self):
        assert compute_calmar_ratio(mean_wt=-1.0, mean_mdd=0.0) == 0.0
