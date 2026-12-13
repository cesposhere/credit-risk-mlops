import json
from pathlib import Path
import joblib
import numpy as np
import polars as pl

from config_loader import load_config


def evaluate_threshold(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    loan_amnt: np.ndarray,
    threshold: float,
    interest_margin: float,
    lgd: float,
) -> dict[str, float]:
    """Calculate net portfolio profit when approving loans with PD <= threshold."""
    approved = p_pred <= threshold
    good_approved = approved & (y_true == 0)
    bad_approved = approved & (y_true == 1)

    interest_earned = float((loan_amnt[good_approved] * interest_margin).sum())
    default_losses = float((loan_amnt[bad_approved] * lgd).sum())
    net_profit = interest_earned - default_losses

    n_approved = int(approved.sum())
    approval_rate = float(n_approved / len(y_true))
    default_rate_approved = (
        float(y_true[approved].mean()) if n_approved > 0 else 0.0
    )

    return {
        "threshold": round(float(threshold), 4),
        "net_profit": round(net_profit, 2),
        "interest_earned": round(interest_earned, 2),
        "default_losses": round(default_losses, 2),
        "approval_rate": round(approval_rate, 4),
        "default_rate_approved": round(default_rate_approved, 4),
        "approved_count": n_approved,
    }


def run_profit_optimization(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    art_dir = Path(cfg.paths.artifacts_dir)
    preds = joblib.load(art_dir / "champion_preds.joblib")

    y_val, p_val = preds["y_val"], preds["p_val"]
    y_oot, p_oot = preds["y_oot"], preds["p_oot"]

    val_amnt = pl.read_parquet(cfg.paths.val_path, columns=["loan_amnt"])["loan_amnt"].to_numpy()
    oot_amnt = pl.read_parquet(cfg.paths.oot_path, columns=["loan_amnt"])["loan_amnt"].to_numpy()

    margin = cfg.business_risk.avg_interest_margin
    lgd = cfg.business_risk.lgd

    # 1. Sweep thresholds strictly on VAL
    thresholds = np.linspace(0.05, 0.95, 181)
    val_results = [
        evaluate_threshold(y_val, p_val, val_amnt, t, margin, lgd)
        for t in thresholds
    ]
    best_val = max(val_results, key=lambda r: r["net_profit"])
    opt_threshold = best_val["threshold"]

    # 2. Evaluate both cutoffs on untouched OOT
    oot_baseline = evaluate_threshold(y_oot, p_oot, oot_amnt, 0.50, margin, lgd)
    oot_optimal = evaluate_threshold(y_oot, p_oot, oot_amnt, opt_threshold, margin, lgd)

    profit_lift = oot_optimal["net_profit"] - oot_baseline["net_profit"]

    print(f"Champion Model: {preds['model_name']}")
    print(f"Theoretical Break-Even PD: {margin / (margin + lgd):.4f}")
    print(f"Empirical Optimal Threshold (VAL): {opt_threshold:.4f}\n")

    print(f"{'Metric (OOT)':<25} | {'Standard (0.50)':>18} | {'Optimized':>18}")
    print("-" * 67)
    print(f"{'Net Profit ($)':<25} | {oot_baseline['net_profit']:>18,.2f} | {oot_optimal['net_profit']:>18,.2f}")
    print(f"{'Approval Rate':<25} | {oot_baseline['approval_rate']:>17.2%} | {oot_optimal['approval_rate']:>17.2%}")
    print(f"{'Approved Default Rate':<25} | {oot_baseline['default_rate_approved']:>17.2%} | {oot_optimal['default_rate_approved']:>17.2%}")
    print("-" * 67)
    print(f"OOT Net Profit Lift: +${profit_lift:,.2f}")

    # 3. Save artifact for FastAPI serving & README reporting
    output = {
        "model_name": preds["model_name"],
        "optimal_threshold": opt_threshold,
        "theoretical_breakeven_pd": round(margin / (margin + lgd), 4),
        "oot_baseline_050": oot_baseline,
        "oot_optimized": oot_optimal,
        "oot_profit_lift_usd": round(profit_lift, 2),
    }
    out_path = art_dir / "profit_opt.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved profit optimization results to {out_path}")


if __name__ == "__main__":
    run_profit_optimization()