import numpy as np
import polars as pl
import pytest

from modeling.profit_opt import evaluate_threshold
from monitoring.drift import (
    classify_psi,
    compute_categorical_psi,
    compute_ks_test,
    compute_numeric_psi,
)
from risk.monte_carlo import simulate_portfolio_losses


def test_profit_evaluation_math():
    y_true = np.array([0, 0, 1, 1])
    p_pred = np.array([0.05, 0.12, 0.15, 0.40])
    loan_amnt = np.array([10000.0, 10000.0, 10000.0, 10000.0])

    # Threshold 0.20 approves first 3 loans (2 good, 1 bad)
    res = evaluate_threshold(
        y_true=y_true,
        p_pred=p_pred,
        loan_amnt=loan_amnt,
        threshold=0.20,
        interest_margin=0.10,
        lgd=0.50,
    )
    # Profit = (2 * 10000 * 0.10) - (1 * 10000 * 0.50) = 2000 - 5000 = -3000
    assert res["approved_count"] == 3
    assert res["interest_earned"] == pytest.approx(2000.0)
    assert res["default_losses"] == pytest.approx(5000.0)
    assert res["net_profit"] == pytest.approx(-3000.0)


def test_profit_monotonicity_with_zero_defaults():
    y_true = np.zeros(5, dtype=int)
    p_pred = np.array([0.05, 0.10, 0.15, 0.20, 0.25])
    loan_amnt = np.full(5, 10000.0)

    low_cut = evaluate_threshold(y_true, p_pred, loan_amnt, 0.12, 0.12, 0.60)
    high_cut = evaluate_threshold(y_true, p_pred, loan_amnt, 0.30, 0.12, 0.60)
    assert high_cut["net_profit"] > low_cut["net_profit"]


def test_monte_carlo_unbiased_expected_loss():
    pds = np.full(200, 0.10, dtype=np.float64)
    ead = np.full(200, 10000.0, dtype=np.float64)
    res = simulate_portfolio_losses(pds, ead, lgd=0.60, rho=0.0, n_paths=20000, seed=42)

    assert res["analytical_el_usd"] == pytest.approx(120000.0)
    rel_err = abs(res["simulated_el_usd"] - res["analytical_el_usd"]) / res["analytical_el_usd"]
    assert rel_err < 0.03


def test_monte_carlo_correlation_increases_tail_var():
    pds = np.full(200, 0.08, dtype=np.float64)
    ead = np.full(200, 10000.0, dtype=np.float64)

    uncorr = simulate_portfolio_losses(pds, ead, lgd=0.60, rho=0.0, n_paths=20000, seed=7)
    corr = simulate_portfolio_losses(pds, ead, lgd=0.60, rho=0.20, n_paths=20000, seed=7)

    assert corr["var_999_usd"] > uncorr["var_999_usd"]
    assert corr["cvar_999_usd"] >= corr["var_999_usd"]


def test_monte_carlo_macro_shock_increases_el_and_var():
    pds = np.full(200, 0.08, dtype=np.float64)
    ead = np.full(200, 10000.0, dtype=np.float64)

    base = simulate_portfolio_losses(pds, ead, lgd=0.60, rho=0.15, n_paths=15000, seed=11)
    shock = simulate_portfolio_losses(pds * 1.5, ead, lgd=0.60, rho=0.15, n_paths=15000, seed=11)

    assert shock["simulated_el_usd"] > base["simulated_el_usd"]
    assert shock["var_999_usd"] > base["var_999_usd"]


def test_psi_near_zero_for_identical_distributions():
    rng = np.random.default_rng(42)
    a = rng.normal(0.0, 1.0, 50000)
    b = rng.normal(0.0, 1.0, 50000)
    psi = compute_numeric_psi(a, b)
    assert psi < 0.02
    assert classify_psi(psi, 0.10, 0.25) == "OK"


def test_psi_detects_severe_distribution_shift():
    rng = np.random.default_rng(42)
    a = rng.normal(0.0, 1.0, 20000)
    b = rng.normal(2.0, 1.0, 20000)
    psi = compute_numeric_psi(a, b)
    assert psi > 0.25
    assert classify_psi(psi, 0.10, 0.25) == "CRITICAL"


def test_categorical_psi_and_thresholds():
    s1 = pl.Series(["A"] * 500 + ["B"] * 500)
    s2 = pl.Series(["A"] * 900 + ["B"] * 100)
    psi = compute_categorical_psi(s1, s2)
    assert psi > 0.25
    assert classify_psi(0.15, 0.10, 0.25) == "WARNING"


def test_ks_test_detects_shift():
    rng = np.random.default_rng(42)
    a = rng.normal(0.0, 1.0, 5000)
    b = rng.normal(0.5, 1.0, 5000)
    stat, pval = compute_ks_test(a, b)
    assert stat > 0.15
    assert pval < 1e-6