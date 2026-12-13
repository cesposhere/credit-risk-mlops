import json
from pathlib import Path
import joblib
import numpy as np
import polars as pl
from scipy.stats import norm

from config_loader import load_config


def simulate_portfolio_losses(
    pds: np.ndarray,
    ead: np.ndarray,
    lgd: float,
    rho: float,
    n_paths: int,
    seed: int,
    batch_size: int = 2000,
) -> dict[str, float]:
    """
    Vectorized single-factor Gaussian copula Monte Carlo simulation:
        A_i = sqrt(rho) * Z + sqrt(1 - rho) * eps_i
    Borrower i defaults iff A_i < Phi^{-1}(PD_i).
    """
    rng = np.random.default_rng(seed)
    clipped_pds = np.clip(pds, 1e-6, 1.0 - 1e-6)
    default_thresholds = norm.ppf(clipped_pds).astype(np.float32)
    loss_per_default = (ead * lgd).astype(np.float64)

    analytical_el = float(np.sum(clipped_pds * loss_per_default))
    total_exposure = float(np.sum(ead))

    sqrt_rho = np.float32(np.sqrt(rho))
    sqrt_one_minus_rho = np.float32(np.sqrt(1.0 - rho))

    n_loans = len(clipped_pds)
    portfolio_losses = np.empty(n_paths, dtype=np.float64)

    for start in range(0, n_paths, batch_size):
        end = min(start + batch_size, n_paths)
        b = end - start

        # Systematic macro factor Z ~ N(0, 1) shared across all loans in each path
        z = rng.standard_normal((b, 1), dtype=np.float32)
        # Idiosyncratic borrower noise eps_i ~ N(0, 1)
        latent = rng.standard_normal((b, n_loans), dtype=np.float32)
        latent *= sqrt_one_minus_rho
        latent += sqrt_rho * z

        defaults = latent < default_thresholds[None, :]
        portfolio_losses[start:end] = defaults @ loss_per_default

    sim_el = float(np.mean(portfolio_losses))
    var_95, var_99, var_999 = np.percentile(portfolio_losses, [95.0, 99.0, 99.9])
    tail_losses = portfolio_losses[portfolio_losses >= var_999]
    cvar_999 = float(np.mean(tail_losses)) if len(tail_losses) > 0 else float(var_999)
    unexpected_loss_999 = float(var_999 - sim_el)

    return {
        "total_exposure_usd": round(total_exposure, 2),
        "analytical_el_usd": round(analytical_el, 2),
        "simulated_el_usd": round(sim_el, 2),
        "el_rate_pct": round((sim_el / total_exposure) * 100, 4),
        "var_95_usd": round(float(var_95), 2),
        "var_99_usd": round(float(var_99), 2),
        "var_999_usd": round(float(var_999), 2),
        "cvar_999_usd": round(cvar_999, 2),
        "unexpected_loss_999_usd": round(unexpected_loss_999, 2),
        "capital_buffer_pct_of_ead": round((unexpected_loss_999 / total_exposure) * 100, 4),
    }


def run_monte_carlo(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    art_dir = Path(cfg.paths.artifacts_dir)

    preds = joblib.load(art_dir / "champion_preds.joblib")
    profit_cfg = json.loads((art_dir / "profit_opt.json").read_text(encoding="utf-8"))
    opt_threshold = profit_cfg["optimal_threshold"]

    oot_amnt = pl.read_parquet(cfg.paths.oot_path, columns=["loan_amnt"])["loan_amnt"].to_numpy()
    p_oot = preds["p_oot"]

    # Stress-test the approved OOT portfolio
    approved_mask = p_oot <= opt_threshold
    approved_pds = p_oot[approved_mask]
    approved_ead = oot_amnt[approved_mask]

    mc_cfg = cfg.business_risk.monte_carlo
    lgd = cfg.business_risk.lgd
    n_paths = mc_cfg.n_paths
    rho = mc_cfg.asset_correlation_rho
    shock_mult = mc_cfg.macro_shock_pd_multiplier
    batch_size = mc_cfg.batch_size
    seed = cfg.modeling.random_seed

    print(
        f"Running {n_paths:,}-path Monte Carlo on {len(approved_pds):,} approved OOT loans "
        f"(Total EAD: ${approved_ead.sum():,.2f})...\n"
    )

    scenarios = {
        "uncorrelated_baseline": simulate_portfolio_losses(
            approved_pds, approved_ead, lgd, rho=0.0, n_paths=n_paths, seed=seed, batch_size=batch_size
        ),
        "correlated_baseline": simulate_portfolio_losses(
            approved_pds, approved_ead, lgd, rho=rho, n_paths=n_paths, seed=seed + 1, batch_size=batch_size
        ),
        "macro_stress_shock": simulate_portfolio_losses(
            np.clip(approved_pds * shock_mult, 0.0, 0.999),
            approved_ead,
            lgd,
            rho=rho,
            n_paths=n_paths,
            seed=seed + 2,
            batch_size=batch_size,
        ),
    }

    header = f"{'Metric':<28} | {'Uncorrelated':>15} | {'Correlated Base':>15} | {'Macro Shock':>15}"
    print(header)
    print("-" * len(header))
    rows = [
        ("Analytical EL ($)", "analytical_el_usd"),
        ("Simulated EL ($)", "simulated_el_usd"),
        ("95.0% VaR ($)", "var_95_usd"),
        ("99.0% VaR ($)", "var_99_usd"),
        ("99.9% VaR ($)", "var_999_usd"),
        ("99.9% Expected Shortfall ($)", "cvar_999_usd"),
        ("99.9% Unexpected Loss ($)", "unexpected_loss_999_usd"),
    ]
    for label, key in rows:
        print(
            f"{label:<28} | "
            f"{scenarios['uncorrelated_baseline'][key]:>15,.2f} | "
            f"{scenarios['correlated_baseline'][key]:>15,.2f} | "
            f"{scenarios['macro_stress_shock'][key]:>15,.2f}"
        )

    report = {
        "n_paths": n_paths,
        "approved_loans_count": int(len(approved_pds)),
        "optimal_threshold": opt_threshold,
        "lgd": lgd,
        "asset_correlation_rho": rho,
        "macro_shock_pd_multiplier": shock_mult,
        "scenarios": scenarios,
    }
    out_path = art_dir / "monte_carlo_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Monte Carlo stress-test report to {out_path}")


if __name__ == "__main__":
    run_monte_carlo()