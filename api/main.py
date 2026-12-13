from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from pydantic import BaseModel, Field
import shap
import xgboost as xgb

from config_loader import load_config
from data.features import get_feature_lists
from risk.conformal import predict_uncertainty_flag
from risk.explain_fairness import get_top_shap_reasons


state: dict[str, Any] = {}
_NUM_RE = re.compile(r"(\d+)")


class LoanApplication(BaseModel):
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount in USD")
    int_rate: float = Field(..., gt=0, le=100, description="Interest rate percentage")
    installment: float = Field(..., gt=0, description="Monthly installment in USD")
    annual_inc: float = Field(..., ge=0, description="Self-reported annual income in USD")
    dti: float = Field(..., ge=0, description="Debt-to-income ratio")
    fico_range_low: float = Field(..., ge=300, le=850)
    fico_range_high: float = Field(..., ge=300, le=850)
    open_acc: Optional[float] = Field(default=None, ge=0)
    pub_rec: Optional[float] = Field(default=None, ge=0)
    revol_bal: Optional[float] = Field(default=None, ge=0)
    revol_util: Optional[float] = Field(default=None, ge=0)
    total_acc: Optional[float] = Field(default=None, ge=0)
    mort_acc: Optional[float] = Field(default=None, ge=0)
    pub_rec_bankruptcies: Optional[float] = Field(default=None, ge=0)
    term: str = Field(..., description="Loan term, e.g., '36 months' or '60 months'")
    grade: str = Field(..., description="LendingClub loan grade (A-G)")
    sub_grade: str = Field(..., description="LendingClub loan subgrade (A1-G5)")
    emp_length: Optional[str] = Field(default=None, description="Employment length, e.g., '5 years'")
    home_ownership: str = Field(..., description="RENT, OWN, MORTGAGE, OTHER")
    verification_status: str = Field(..., description="Verified, Source Verified, Not Verified")
    purpose: str = Field(..., description="Loan purpose, e.g., 'debt_consolidation'")
    addr_state: str = Field(..., min_length=2, max_length=2, description="2-letter US state code")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "loan_amnt": 15000.0,
                    "int_rate": 11.49,
                    "installment": 494.57,
                    "annual_inc": 75000.0,
                    "dti": 16.5,
                    "fico_range_low": 700.0,
                    "fico_range_high": 704.0,
                    "open_acc": 9.0,
                    "pub_rec": 0.0,
                    "revol_bal": 12400.0,
                    "revol_util": 42.3,
                    "total_acc": 21.0,
                    "mort_acc": 1.0,
                    "pub_rec_bankruptcies": 0.0,
                    "term": "36 months",
                    "grade": "B",
                    "sub_grade": "B3",
                    "emp_length": "5 years",
                    "home_ownership": "MORTGAGE",
                    "verification_status": "Verified",
                    "purpose": "debt_consolidation",
                    "addr_state": "CA",
                }
            ]
        }
    }


class ShapReason(BaseModel):
    feature: str
    shap_impact: float


class PredictionResponse(BaseModel):
    pd_score: float
    decision: str
    uncertainty_flag: bool
    recommended_action: str
    prediction_set: list[int]
    threshold_used: float
    top_3_shap_reasons: list[ShapReason]
    latency_ms: float


def _build_fast_encoder(preprocessor, numeric_cols: list[str], categorical_cols: list[str]) -> dict[str, Any]:
    """Extract fitted imputer, scaler, and OHE lookup indices once for microsecond single-row transforms."""
    num_pipe = preprocessor.named_transformers_["num"]
    medians = num_pipe.named_steps["imputer"].statistics_.astype(np.float32)
    means = num_pipe.named_steps["scaler"].mean_.astype(np.float32)
    scales = num_pipe.named_steps["scaler"].scale_.astype(np.float32)

    ohe = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    n_num = len(numeric_cols)
    n_total = len(preprocessor.get_feature_names_out())

    dummy_names = [f"f{i}" for i in range(len(categorical_cols))]
    all_ohe_names = ohe.get_feature_names_out(dummy_names)

    cat_maps: dict[str, dict[str, Optional[int]]] = {}
    cat_unknown_idx: dict[str, Optional[int]] = {}

    offset = n_num
    for col_idx, col_name in enumerate(categorical_cols):
        cats = list(ohe.categories_[col_idx])
        width = sum(1 for n in all_ohe_names if n.startswith(f"f{col_idx}_"))

        probe = np.full((len(cats) + 1, len(categorical_cols)), "MISSING", dtype=object)
        for r, cat_val in enumerate(cats):
            probe[r, col_idx] = cat_val
        probe[-1, col_idx] = "__UNSEEN_SENTINEL__"

        encoded = ohe.transform(probe)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()

        mapping: dict[str, Optional[int]] = {}
        for r, cat_val in enumerate(cats):
            sl = encoded[r, offset - n_num : offset - n_num + width]
            mapping[str(cat_val)] = int(offset + np.argmax(sl)) if np.any(sl > 0) else None

        unk_sl = encoded[-1, offset - n_num : offset - n_num + width]
        cat_unknown_idx[col_name] = int(offset + np.argmax(unk_sl)) if np.any(unk_sl > 0) else None
        cat_maps[col_name] = mapping
        offset += width

    return {
        "n_total": n_total,
        "medians": medians,
        "means": means,
        "scales": scales,
        "cat_maps": cat_maps,
        "cat_unknown_idx": cat_unknown_idx,
    }


def _parse_term(term: Optional[str]) -> float:
    if not term:
        return math.nan
    m = _NUM_RE.search(term)
    return float(m.group(1)) if m else math.nan


def _parse_emp_length(emp_length: Optional[str]) -> float:
    if not emp_length:
        return math.nan
    if "< 1" in emp_length:
        return 0.0
    m = _NUM_RE.search(emp_length)
    return float(m.group(1)) if m else math.nan


def featurize_fast(payload: dict[str, Any], fast_enc: dict[str, Any], categorical_cols: list[str]) -> np.ndarray:
    """Pure-NumPy single-row transform matching ColumnTransformer identically."""
    annual_inc_zero = float(payload["annual_inc"]) if payload.get("annual_inc") is not None else 0.0
    open_acc_zero = float(payload["open_acc"]) if payload.get("open_acc") is not None else 0.0
    total_acc_zero = float(payload["total_acc"]) if payload.get("total_acc") is not None else 0.0
    revol_bal_zero = float(payload["revol_bal"]) if payload.get("revol_bal") is not None else 0.0

    raw_nums = np.array(
        [
            payload["loan_amnt"],
            payload["int_rate"],
            payload["installment"],
            payload["annual_inc"],
            payload["dti"],
            payload["fico_range_low"],
            payload["fico_range_high"],
            payload.get("open_acc"),
            payload.get("pub_rec"),
            payload.get("revol_bal"),
            payload.get("revol_util"),
            payload.get("total_acc"),
            payload.get("mort_acc"),
            payload.get("pub_rec_bankruptcies"),
            (payload["fico_range_low"] + payload["fico_range_high"]) / 2.0,
            payload["loan_amnt"] / (annual_inc_zero + 1.0),
            payload["installment"] / ((annual_inc_zero / 12.0) + 1.0),
            revol_bal_zero / (annual_inc_zero + 1.0),
            open_acc_zero / (total_acc_zero + 1.0),
            _parse_term(payload.get("term")),
            _parse_emp_length(payload.get("emp_length")),
        ],
        dtype=np.float32,
    )

    nan_mask = np.isnan(raw_nums)
    if np.any(nan_mask):
        raw_nums[nan_mask] = fast_enc["medians"][nan_mask]

    scaled_nums = (raw_nums - fast_enc["means"]) / fast_enc["scales"]

    row = np.zeros((1, fast_enc["n_total"]), dtype=np.float32)
    row[0, : len(scaled_nums)] = scaled_nums

    cat_maps = fast_enc["cat_maps"]
    cat_unknown_idx = fast_enc["cat_unknown_idx"]
    for col in categorical_cols:
        val = payload.get(col)
        key = str(val) if val is not None else "MISSING"
        idx = cat_maps[col].get(key, cat_unknown_idx[col])
        if idx is not None:
            row[0, idx] = 1.0

    return row


def _force_single_thread(model: Any) -> None:
    """Eliminate multi-thread spin-up overhead on single-row inference."""
    if hasattr(model, "set_params"):
        try:
            model.set_params(n_jobs=1)
        except Exception:
            pass
    if hasattr(model, "calibrated_classifiers_"):
        for cc in model.calibrated_classifiers_:
            est = getattr(cc, "estimator", None)
            inner = getattr(est, "estimator", est)
            if hasattr(inner, "set_params"):
                try:
                    inner.set_params(n_jobs=1)
                except Exception:
                    pass


def _score_and_explain_fast(X_row: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
    """Use native XGBoost C++ pred_contribs when available to get PD + TreeSHAP in one pass."""
    booster = state.get("xgb_booster")
    cal_model = state["cal_model"]
    clean_names = state["clean_feature_names"]
    top_k = state["cfg"].monitoring_and_api.shap_top_k

    if booster is not None and hasattr(cal_model, "calibrated_classifiers_"):
        dmat = xgb.DMatrix(X_row)
        contribs = booster.predict(dmat, pred_contribs=True)[0]
        shap_vals = contribs[:-1]
        raw_margin = float(contribs.sum())
        raw_p1 = 1.0 / (1.0 + math.exp(-raw_margin))

        p1_arr = np.array([raw_p1], dtype=np.float64)
        cal_probs = [
            float(cc.calibrators[0].predict(p1_arr)[0])
            for cc in cal_model.calibrated_classifiers_
        ]
        pd_score = float(np.clip(np.mean(cal_probs), 0.0, 1.0))

        top_idx = np.argsort(shap_vals)[::-1][:top_k]
        reasons = [
            {"feature": clean_names[i], "shap_impact": round(float(shap_vals[i]), 4)}
            for i in top_idx
        ]
        return pd_score, reasons

    # Fallback for non-XGBoost champions
    pd_score = float(cal_model.predict_proba(X_row)[0, 1])
    reasons = get_top_shap_reasons(
        state["explainer"], X_row, state["feature_names"], top_k=top_k
    )
    return pd_score, reasons


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    art_dir = Path(cfg.paths.artifacts_dir)

    preprocessor = joblib.load(art_dir / "preprocessor.joblib")
    base_model = joblib.load(art_dir / "champion_base_model.joblib")
    mapie_clf = joblib.load(art_dir / "conformal_model.joblib")
    profit_cfg = json.loads((art_dir / "profit_opt.json").read_text(encoding="utf-8"))

    mlflow.set_tracking_uri(cfg.monitoring_and_api.mlflow_tracking_uri)
    model_uri = f"models:/{cfg.monitoring_and_api.mlflow_registry_name}@{cfg.monitoring_and_api.champion_alias}"
    try:
        cal_model = mlflow.sklearn.load_model(model_uri)
        model_source = model_uri
    except Exception:
        cal_model = joblib.load(art_dir / "champion_cal_model.joblib")
        model_source = str(art_dir / "champion_cal_model.joblib")

    _force_single_thread(base_model)
    _force_single_thread(cal_model)

    xgb_booster = None
    if hasattr(base_model, "get_booster"):
        xgb_booster = base_model.get_booster()
        xgb_booster.set_param({"nthread": 1})

    numeric_cols, categorical_cols = get_feature_lists(cfg)
    fast_enc = _build_fast_encoder(preprocessor, numeric_cols, categorical_cols)
    explainer = shap.TreeExplainer(base_model) if xgb_booster is None else None
    feature_names = preprocessor.get_feature_names_out().tolist()
    clean_feature_names = [
        f.replace("num__", "").replace("cat__", "") for f in feature_names
    ]

    state.update(
        {
            "cfg": cfg,
            "fast_enc": fast_enc,
            "cal_model": cal_model,
            "xgb_booster": xgb_booster,
            "model_source": model_source,
            "explainer": explainer,
            "mapie_clf": mapie_clf,
            "threshold": float(profit_cfg["optimal_threshold"]),
            "categorical_cols": categorical_cols,
            "feature_names": feature_names,
            "clean_feature_names": clean_feature_names,
        }
    )

    dummy = np.zeros((1, len(feature_names)), dtype=np.float32)
    _ = _score_and_explain_fast(dummy)
    _ = predict_uncertainty_flag(mapie_clf, dummy)

    print(f"API ready | Model: {model_source} | Optimal PD threshold: {state['threshold']:.4f}")
    yield
    state.clear()


app = FastAPI(
    title="Credit Risk & Compliant Underwriting Engine",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_source": state.get("model_source"),
        "optimal_threshold": state.get("threshold"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication) -> PredictionResponse:
    if "cal_model" not in state:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")

    t0 = time.perf_counter()

    X_row = featurize_fast(application.model_dump(), state["fast_enc"], state["categorical_cols"])
    pd_score, reasons = _score_and_explain_fast(X_row)

    threshold = state["threshold"]
    decision = "APPROVE" if pd_score <= threshold else "REJECT"

    uncertainty_flag, pred_set = predict_uncertainty_flag(state["mapie_clf"], X_row)
    recommended_action = "MANUAL_REVIEW" if uncertainty_flag else decision

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return PredictionResponse(
        pd_score=round(pd_score, 4),
        decision=decision,
        uncertainty_flag=uncertainty_flag,
        recommended_action=recommended_action,
        prediction_set=pred_set,
        threshold_used=threshold,
        top_3_shap_reasons=reasons,
        latency_ms=latency_ms,
    )


if __name__ == "__main__":
    import uvicorn

    cfg = load_config()
    uvicorn.run(
        "api.main:app",
        host=cfg.monitoring_and_api.api_host,
        port=cfg.monitoring_and_api.api_port,
        reload=False,
    )