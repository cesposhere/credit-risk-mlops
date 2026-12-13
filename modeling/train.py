from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from config_loader import load_config
from data.features import prepare_datasets

# Handle scikit-learn >= 1.6 (FrozenEstimator) vs older versions (cv="prefit")
try:
    from sklearn.frozen import FrozenEstimator
    HAS_FROZEN = True
except ImportError:
    HAS_FROZEN = False


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            bin_acc = y_true[mask].mean()
            bin_conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_roc_auc": float(roc_auc_score(y_true, y_prob)),
        f"{prefix}_pr_auc": float(average_precision_score(y_true, y_prob)),
        f"{prefix}_brier": float(brier_score_loss(y_true, y_prob)),
        f"{prefix}_ece": expected_calibration_error(y_true, y_prob),
    }


def calibrate_model(base_model, X_val: np.ndarray, y_val: np.ndarray, method: str):
    if HAS_FROZEN:
        calibrator = CalibratedClassifierCV(FrozenEstimator(base_model), method=method)
    else:
        calibrator = CalibratedClassifierCV(base_model, method=method, cv="prefit")
    calibrator.fit(X_val, y_val)
    return calibrator


def build_models(cfg) -> dict:
    seed = cfg.modeling.random_seed
    m = cfg.modeling.models
    return {
        "logistic_regression": LogisticRegression(
            random_state=seed,
            **m["logistic_regression"],
        ),
        "lightgbm": LGBMClassifier(
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            **m["lightgbm"],
        ),
        "xgboost": XGBClassifier(
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            **m["xgboost"],
        ),
    }


def run_training(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    data = prepare_datasets(config_path=config_path, save_preprocessor=True)

    X_train, y_train = data["train"]
    X_val, y_val = data["val"]
    X_oot, y_oot = data["oot"]

    mlflow.set_tracking_uri(cfg.monitoring_and_api.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.monitoring_and_api.mlflow_experiment_name)

    models = build_models(cfg)
    cal_method = cfg.modeling.calibration_method
    registry_name = cfg.monitoring_and_api.mlflow_registry_name

    best_score = -1.0
    best_bundle = None

    for name, base_model in models.items():
        print(f"\n--- Training {name} ---")
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_param("model_type", name)
            mlflow.log_param("calibration_method", cal_method)
            mlflow.log_params(cfg.modeling.models[name])

            # 1. Fit base model on TRAIN
            base_model.fit(X_train, y_train)
            raw_val_probs = base_model.predict_proba(X_val)[:, 1]
            raw_oot_probs = base_model.predict_proba(X_oot)[:, 1]

            # 2. Calibrate on VAL
            cal_model = calibrate_model(base_model, X_val, y_val, method=cal_method)
            cal_val_probs = cal_model.predict_proba(X_val)[:, 1]
            cal_oot_probs = cal_model.predict_proba(X_oot)[:, 1]

            # 3. Evaluate raw vs calibrated
            metrics = {}
            metrics.update(evaluate_probs(y_val, raw_val_probs, "val_raw"))
            metrics.update(evaluate_probs(y_oot, raw_oot_probs, "oot_raw"))
            metrics.update(evaluate_probs(y_val, cal_val_probs, "val_cal"))
            metrics.update(evaluate_probs(y_oot, cal_oot_probs, "oot_cal"))

            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                sk_model=cal_model,
                name="model",
                registered_model_name=registry_name,
                serialization_format="cloudpickle",
            )

            print(
                f"[{name}] OOT ROC-AUC: {metrics['oot_cal_roc_auc']:.4f} | "
                f"OOT Brier: {metrics['oot_raw_brier']:.4f} -> {metrics['oot_cal_brier']:.4f} (cal) | "
                f"OOT ECE: {metrics['oot_raw_ece']:.4f} -> {metrics['oot_cal_ece']:.4f} (cal)"
            )

            # Select champion strictly using VAL ROC-AUC (never peek at OOT for selection)
            if metrics["val_cal_roc_auc"] > best_score:
                best_score = metrics["val_cal_roc_auc"]
                best_bundle = {
                    "name": name,
                    "run_id": run.info.run_id,
                    "base_model": base_model,
                    "cal_model": cal_model,
                    "y_val": y_val,
                    "p_val": cal_val_probs,
                    "y_oot": y_oot,
                    "p_oot": cal_oot_probs,
                }

    # Assign 'champion' alias in MLflow Model Registry
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{registry_name}'")
    champion_version = next(
        v.version for v in versions if v.run_id == best_bundle["run_id"]
    )
    client.set_registered_model_alias(
        name=registry_name,
        alias=cfg.monitoring_and_api.champion_alias,
        version=champion_version,
    )

    # Save local artifacts for Phase 2 profit optimization & Phase 3 SHAP/MAPIE
    art_dir = Path(cfg.paths.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_bundle["base_model"], art_dir / "champion_base_model.joblib")
    joblib.dump(best_bundle["cal_model"], art_dir / "champion_cal_model.joblib")
    joblib.dump(
        {
            "model_name": best_bundle["name"],
            "y_val": best_bundle["y_val"],
            "p_val": best_bundle["p_val"],
            "y_oot": best_bundle["y_oot"],
            "p_oot": best_bundle["p_oot"],
        },
        art_dir / "champion_preds.joblib",
    )

    print(
        f"\nChampion registered: {best_bundle['name']} "
        f"(v{champion_version}, alias='{cfg.monitoring_and_api.champion_alias}', "
        f"Val ROC-AUC={best_score:.4f})"
    )


if __name__ == "__main__":
    run_training()