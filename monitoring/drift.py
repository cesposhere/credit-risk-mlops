import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import polars as pl
from scipy.stats import ks_2samp

from config_loader import load_config
from data.features import add_stateless_features, get_feature_lists


def compute_numeric_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) for continuous/numeric arrays."""
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]

    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)

    exp_pct = np.clip(exp_counts / len(exp_clean), eps, 1.0)
    act_pct = np.clip(act_counts / len(act_clean), eps, 1.0)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(psi)


def compute_categorical_psi(
    expected: pl.Series,
    actual: pl.Series,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) across categorical distributions."""
    exp_s = expected.fill_null("MISSING").cast(pl.String)
    act_s = actual.fill_null("MISSING").cast(pl.String)

    if len(exp_s) == 0 or len(act_s) == 0:
        return 0.0

    exp_vc = dict(exp_s.value_counts().iter_rows())
    act_vc = dict(act_s.value_counts().iter_rows())
    categories = sorted(set(exp_vc.keys()) | set(act_vc.keys()))

    exp_total = float(len(exp_s))
    act_total = float(len(act_s))

    psi = 0.0
    for cat in categories:
        e_pct = max(exp_vc.get(cat, 0) / exp_total, eps)
        a_pct = max(act_vc.get(cat, 0) / act_total, eps)
        psi += (a_pct - e_pct) * np.log(a_pct / e_pct)
    return float(psi)


def compute_ks_test(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Return (ks_statistic, p_value) for two numeric samples."""
    exp_clean = expected[np.isfinite(expected)]
    act_clean = actual[np.isfinite(actual)]
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0, 1.0
    res = ks_2samp(exp_clean, act_clean)
    return float(res.statistic), float(res.pvalue)


def classify_psi(psi: float, warning_thresh: float, critical_thresh: float) -> str:
    if psi >= critical_thresh:
        return "CRITICAL"
    if psi >= warning_thresh:
        return "WARNING"
    return "OK"


def run_drift_monitoring(config_path: str = "config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    art_dir = Path(cfg.paths.artifacts_dir)

    psi_warn = cfg.monitoring_and_api.psi_warning
    psi_crit = cfg.monitoring_and_api.psi_critical
    ks_alpha = cfg.monitoring_and_api.ks_alpha

    numeric_cols, categorical_cols = get_feature_lists(cfg)

    train_df = add_stateless_features(pl.read_parquet(cfg.paths.train_path))
    oot_df = add_stateless_features(pl.read_parquet(cfg.paths.oot_path))

    drift_records: list[dict[str, Any]] = []

    # 1. Numeric feature drift (PSI + KS)
    for col in numeric_cols:
        exp_arr = train_df[col].to_numpy().astype(np.float64)
        act_arr = oot_df[col].to_numpy().astype(np.float64)

        psi_val = compute_numeric_psi(exp_arr, act_arr)
        ks_stat, ks_pval = compute_ks_test(exp_arr, act_arr)
        status = classify_psi(psi_val, psi_warn, psi_crit)

        drift_records.append(
            {
                "feature": col,
                "type": "numeric",
                "psi": round(psi_val, 4),
                "psi_status": status,
                "ks_stat": round(ks_stat, 4),
                "ks_pvalue": round(ks_pval, 6),
                "ks_drift_detected": bool(ks_pval < ks_alpha),
            }
        )

    # 2. Categorical feature drift (PSI)
    for col in categorical_cols:
        psi_val = compute_categorical_psi(train_df[col], oot_df[col])
        status = classify_psi(psi_val, psi_warn, psi_crit)

        drift_records.append(
            {
                "feature": col,
                "type": "categorical",
                "psi": round(psi_val, 4),
                "psi_status": status,
                "ks_stat": None,
                "ks_pvalue": None,
                "ks_drift_detected": None,
            }
        )

    # 3. Predicted PD score drift (Model Output / Concept Drift)
    preprocessor = joblib.load(art_dir / "preprocessor.joblib")
    cal_model = joblib.load(art_dir / "champion_cal_model.joblib")
    preds = joblib.load(art_dir / "champion_preds.joblib")

    feature_cols = numeric_cols + categorical_cols
    X_train_sparse = preprocessor.transform(train_df.select(feature_cols).to_pandas())
    p_train = cal_model.predict_proba(X_train_sparse)[:, 1]
    p_oot = preds["p_oot"]

    score_psi = compute_numeric_psi(p_train, p_oot)
    score_ks_stat, score_ks_pval = compute_ks_test(p_train, p_oot)
    score_status = classify_psi(score_psi, psi_warn, psi_crit)

    score_drift = {
        "feature": "predicted_pd_score",
        "type": "model_score",
        "psi": round(score_psi, 4),
        "psi_status": score_status,
        "ks_stat": round(score_ks_stat, 4),
        "ks_pvalue": round(score_ks_pval, 6),
        "ks_drift_detected": bool(score_ks_pval < ks_alpha),
        "train_mean_pd": round(float(np.mean(p_train)), 4),
        "oot_mean_pd": round(float(np.mean(p_oot)), 4),
    }

    # Sort features by highest PSI first
    drift_records.sort(key=lambda r: r["psi"], reverse=True)

    counts = {
        "OK": sum(1 for r in drift_records if r["psi_status"] == "OK"),
        "WARNING": sum(1 for r in drift_records if r["psi_status"] == "WARNING"),
        "CRITICAL": sum(1 for r in drift_records if r["psi_status"] == "CRITICAL"),
    }

    print(
        f"Drift Summary (Train vs OOT): OK={counts['OK']} | "
        f"WARNING (>={psi_warn})={counts['WARNING']} | "
        f"CRITICAL (>={psi_crit})={counts['CRITICAL']}\n"
    )
    print(
        f"Score Drift (predicted_pd_score): PSI={score_drift['psi']:.4f} [{score_status}] | "
        f"KS={score_drift['ks_stat']:.4f} (p={score_drift['ks_pvalue']:.2e}) | "
        f"Mean PD: {score_drift['train_mean_pd']:.2%} -> {score_drift['oot_mean_pd']:.2%}\n"
    )

    header = f"{'Feature':<28} | {'Type':<11} | {'PSI':>8} | {'Status':<8} | {'KS Stat':>8}"
    print(header)
    print("-" * len(header))
    for r in drift_records[:12]:
        ks_str = f"{r['ks_stat']:.4f}" if r["ks_stat"] is not None else "N/A"
        print(
            f"{r['feature']:<28} | {r['type']:<11} | {r['psi']:>8.4f} | "
            f"{r['psi_status']:<8} | {ks_str:>8}"
        )

    report = {
        "thresholds": {
            "psi_warning": psi_warn,
            "psi_critical": psi_crit,
            "ks_alpha": ks_alpha,
        },
        "summary_counts": counts,
        "score_drift": score_drift,
        "features": drift_records,
    }
    out_path = art_dir / "drift_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full PSI/KS drift report to {out_path}")
    return report


if __name__ == "__main__":
    run_drift_monitoring()