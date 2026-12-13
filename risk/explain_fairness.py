import json
from pathlib import Path
import joblib
import numpy as np
import polars as pl
import shap
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer

from config_loader import load_config
from data.features import add_stateless_features, get_feature_lists


def get_top_shap_reasons(
    explainer: shap.TreeExplainer,
    X_row,
    feature_names: list[str],
    top_k: int = 3,
) -> list[dict[str, float | str]]:
    """Return top-k features pushing default risk UP (positive SHAP values) for one applicant."""
    shap_vals = explainer.shap_values(X_row)
    # Handle 2D (1, n_features) or 3D (1, n_features, 2) outputs
    if isinstance(shap_vals, list):
        vals = np.asarray(shap_vals[1])[0]
    elif shap_vals.ndim == 3:
        vals = shap_vals[0, :, 1]
    else:
        vals = shap_vals[0]

    # Sort descending: largest positive SHAP values = strongest adverse-action risk drivers
    top_idx = np.argsort(vals)[::-1][:top_k]
    return [
        {
            "feature": feature_names[i].replace("num__", "").replace("cat__", ""),
            "shap_impact": round(float(vals[i]), 4),
        }
        for i in top_idx
    ]


def _make_income_proxy(annual_inc: np.ndarray) -> np.ndarray:
    """Bucket annual income into socioeconomic proxy tiers for Fairlearn audit."""
    inc = np.nan_to_num(annual_inc, nan=0.0)
    return np.where(
        inc < 50_000,
        "low_income (<50k)",
        np.where(inc <= 100_000, "mid_income (50k-100k)", "high_income (>100k)"),
    )


def _transform_split(parquet_path: str, cfg, preprocessor):
    numeric_cols, categorical_cols = get_feature_lists(cfg)
    df = add_stateless_features(pl.read_parquet(parquet_path))
    X = preprocessor.transform(df.select(numeric_cols + categorical_cols).to_pandas())
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = X.astype(np.float32)
    y = df[cfg.split.target_col].to_numpy()
    sf = _make_income_proxy(df["annual_inc"].to_numpy())
    return X, y, sf

def run_explain_and_fairness(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    art_dir = Path(cfg.paths.artifacts_dir)

    preprocessor = joblib.load(art_dir / "preprocessor.joblib")
    base_model = joblib.load(art_dir / "champion_base_model.joblib")
    cal_model = joblib.load(art_dir / "champion_cal_model.joblib")
    preds = joblib.load(art_dir / "champion_preds.joblib")
    profit_cfg = json.loads((art_dir / "profit_opt.json").read_text(encoding="utf-8"))
    opt_threshold = profit_cfg["optimal_threshold"]

    feature_names = preprocessor.get_feature_names_out().tolist()

    X_val, y_val, sf_val = _transform_split(cfg.paths.val_path, cfg, preprocessor)
    X_oot, y_oot, sf_oot = _transform_split(cfg.paths.oot_path, cfg, preprocessor)
    p_oot = preds["p_oot"]

    # --- 1. SHAP Adverse-Action Reason Codes ---
    print("--- 1. SHAP Adverse-Action Reason Codes (OOT Sample) ---")
    explainer = shap.TreeExplainer(base_model)
    rejected_indices = np.where(p_oot > opt_threshold)[0][:3]

    sample_explanations = []
    for idx in rejected_indices:
        reasons = get_top_shap_reasons(
            explainer,
            X_oot[idx : idx + 1],
            feature_names,
            top_k=cfg.monitoring_and_api.shap_top_k,
        )
        sample_explanations.append(
            {
                "oot_row_index": int(idx),
                "predicted_pd": round(float(p_oot[idx]), 4),
                "decision": "REJECT",
                "top_3_adverse_reasons": reasons,
            }
        )
        print(f"Applicant #{idx} | PD={p_oot[idx]:.2%} -> REJECT | Top 3 drivers: {reasons}")

    # --- 2. Fairlearn Bias Audit (Unmitigated vs ThresholdOptimizer) ---
    print("\n--- 2. Fairlearn Bias Audit (Income Proxy on OOT) ---")
    # Frame favorable outcome = Approval (1 = Approved, 0 = Rejected)
    y_good_oot = 1 - y_oot
    y_approve_unmitigated = (p_oot <= opt_threshold).astype(int)

    metrics = {
        "approval_rate": selection_rate,
        "good_loan_recall": true_positive_rate,
        "bad_loan_approval_rate": false_positive_rate,
    }

    mf_unmitigated = MetricFrame(
        metrics=metrics,
        y_true=y_good_oot,
        y_pred=y_approve_unmitigated,
        sensitive_features=sf_oot,
    )
    dp_diff_unmitigated = float(
        demographic_parity_difference(y_good_oot, y_approve_unmitigated, sensitive_features=sf_oot)
    )
    eo_diff_unmitigated = float(
        equalized_odds_difference(y_good_oot, y_approve_unmitigated, sensitive_features=sf_oot)
    )

    print("Unmitigated Champion (by income tier):")
    print(mf_unmitigated.by_group.round(4))
    print(
        f"Unmitigated -> Demographic Parity Diff: {dp_diff_unmitigated:.4f} | "
        f"Equalized Odds Diff: {eo_diff_unmitigated:.4f}"
    )

    # Fit Fairlearn post-processing mitigator strictly on VAL
    mitigator = ThresholdOptimizer(
        estimator=cal_model,
        constraints="demographic_parity",
        predict_method="predict_proba",
        prefit=True,
    )
    mitigator.fit(X_val, y_val, sensitive_features=sf_val)
    # cal_model predicts default (1), so approval = 1 - default_pred
    y_approve_mitigated = 1 - mitigator.predict(X_oot, sensitive_features=sf_oot)

    mf_mitigated = MetricFrame(
        metrics=metrics,
        y_true=y_good_oot,
        y_pred=y_approve_mitigated,
        sensitive_features=sf_oot,
    )
    dp_diff_mitigated = float(
        demographic_parity_difference(y_good_oot, y_approve_mitigated, sensitive_features=sf_oot)
    )
    eo_diff_mitigated = float(
        equalized_odds_difference(y_good_oot, y_approve_mitigated, sensitive_features=sf_oot)
    )

    print("\nMitigated (Fairlearn ThresholdOptimizer - Demographic Parity):")
    print(mf_mitigated.by_group.round(4))
    print(
        f"Mitigated   -> Demographic Parity Diff: {dp_diff_mitigated:.4f} | "
        f"Equalized Odds Diff: {eo_diff_mitigated:.4f}"
    )

    # Save audit report for README
    audit_report = {
        "optimal_threshold": opt_threshold,
        "sample_shap_explanations": sample_explanations,
        "unmitigated": {
            "demographic_parity_diff": round(dp_diff_unmitigated, 4),
            "equalized_odds_diff": round(eo_diff_unmitigated, 4),
            "by_group": mf_unmitigated.by_group.round(4).to_dict(),
        },
        "mitigated_demographic_parity": {
            "demographic_parity_diff": round(dp_diff_mitigated, 4),
            "equalized_odds_diff": round(eo_diff_mitigated, 4),
            "by_group": mf_mitigated.by_group.round(4).to_dict(),
        },
    }
    out_path = art_dir / "fairness_audit.json"
    out_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(f"\nSaved SHAP & Fairlearn audit report to {out_path}")


if __name__ == "__main__":
    run_explain_and_fairness()