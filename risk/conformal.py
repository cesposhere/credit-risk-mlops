import json
from pathlib import Path
import joblib
import numpy as np
import polars as pl
from mapie.classification import SplitConformalClassifier

from config_loader import load_config
from data.features import add_stateless_features, get_feature_lists


def predict_uncertainty_flag(
    mapie_clf: SplitConformalClassifier,
    X_row: np.ndarray,
) -> tuple[bool, list[int]]:
    """Return (uncertainty_flag, prediction_set) for a single applicant row."""
    _, y_ps = mapie_clf.predict_set(X_row)
    if y_ps.ndim == 3:
        y_ps = y_ps[:, :, 0]
    pred_set = [int(cls_idx) for cls_idx, included in enumerate(y_ps[0]) if included]
    # Flag for manual review unless the model isolates a single certain class ({0} or {1})
    uncertainty_flag = len(pred_set) != 1
    return uncertainty_flag, pred_set


def _load_dense_split(parquet_path: str, cfg, preprocessor) -> tuple[np.ndarray, np.ndarray]:
    numeric_cols, categorical_cols = get_feature_lists(cfg)
    df = add_stateless_features(pl.read_parquet(parquet_path))
    X = preprocessor.transform(df.select(numeric_cols + categorical_cols).to_pandas())
    if hasattr(X, "toarray"):
        X = X.toarray()
    y = df[cfg.split.target_col].to_numpy()
    return X.astype(np.float32), y


def run_conformal(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    art_dir = Path(cfg.paths.artifacts_dir)

    preprocessor = joblib.load(art_dir / "preprocessor.joblib")
    cal_model = joblib.load(art_dir / "champion_cal_model.joblib")

    X_val, y_val = _load_dense_split(cfg.paths.val_path, cfg, preprocessor)
    X_oot, y_oot = _load_dense_split(cfg.paths.oot_path, cfg, preprocessor)

    alpha = cfg.business_risk.mapie_alpha
    confidence_level = round(1.0 - alpha, 4)

    # 1. Fit SplitConformalClassifier (MAPIE v1 API) strictly on VAL
    mapie_clf = SplitConformalClassifier(
        estimator=cal_model,
        confidence_level=confidence_level,
        prefit=True,
    )
    mapie_clf.conformalize(X_val, y_val)

    # 2. Generate prediction sets on untouched OOT
    _, y_ps = mapie_clf.predict_set(X_oot)
    if y_ps.ndim == 3:
        y_ps = y_ps[:, :, 0]

    set_sizes = y_ps.sum(axis=1)
    empirical_coverage = float(np.mean(y_ps[np.arange(len(y_oot)), y_oot]))

    certain_good_rate = float(np.mean((set_sizes == 1) & (y_ps[:, 0] == True)))
    certain_bad_rate = float(np.mean((set_sizes == 1) & (y_ps[:, 1] == True)))
    ambiguous_rate = float(np.mean(set_sizes == 2))
    empty_rate = float(np.mean(set_sizes == 0))
    manual_review_rate = float(np.mean(set_sizes != 1))

    print(f"Target Conformal Confidence (1 - alpha): {confidence_level:.2%}")
    print(f"Empirical OOT Coverage:                  {empirical_coverage:.2%}")
    print("-" * 52)
    print(f"Certain Non-Default {{0}} (Auto-Eligible): {certain_good_rate:.2%}")
    print(f"Certain Default     {{1}} (Auto-Reject):   {certain_bad_rate:.2%}")
    print(f"Ambiguous Set    {{0, 1}} (Manual Review): {ambiguous_rate:.2%}")
    print(f"Empty Set           {{}}  (Outlier Flag):  {empty_rate:.2%}")
    print(f"Total Manual Review Flag Rate:           {manual_review_rate:.2%}")

    # 3. Save conformal wrapper & report for FastAPI and README
    joblib.dump(mapie_clf, art_dir / "conformal_model.joblib")

    report = {
        "mapie_alpha": alpha,
        "target_confidence": confidence_level,
        "empirical_oot_coverage": round(empirical_coverage, 4),
        "certain_non_default_rate": round(certain_good_rate, 4),
        "certain_default_rate": round(certain_bad_rate, 4),
        "ambiguous_set_rate": round(ambiguous_rate, 4),
        "empty_set_rate": round(empty_rate, 4),
        "total_manual_review_rate": round(manual_review_rate, 4),
    }
    out_path = art_dir / "conformal_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved conformal model and report to {art_dir}")


if __name__ == "__main__":
    run_conformal()