import gc
from pathlib import Path
import joblib
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config_loader import AppConfig, load_config


ENGINEERED_NUMERIC_COLS = [
    "fico_mid",
    "loan_to_income",
    "installment_to_monthly_inc",
    "revol_bal_to_inc",
    "open_to_total_acc",
    "term_months",
    "emp_length_years",
]


def add_stateless_features(df: pl.DataFrame) -> pl.DataFrame:
    """Row-wise, origination-time feature engineering (zero cross-row leakage)."""
    return df.with_columns(
        pl.col("int_rate").cast(pl.String).str.replace("%", "").cast(pl.Float64, strict=False),
        pl.col("revol_util").cast(pl.String).str.replace("%", "").cast(pl.Float64, strict=False),
    ).with_columns(
        ((pl.col("fico_range_low") + pl.col("fico_range_high")) / 2.0).alias("fico_mid"),
        (pl.col("loan_amnt") / (pl.col("annual_inc").fill_null(0) + 1.0)).alias("loan_to_income"),
        (
            pl.col("installment") / ((pl.col("annual_inc").fill_null(0) / 12.0) + 1.0)
        ).alias("installment_to_monthly_inc"),
        (pl.col("revol_bal") / (pl.col("annual_inc").fill_null(0) + 1.0)).alias("revol_bal_to_inc"),
        (pl.col("open_acc") / (pl.col("total_acc").fill_null(0) + 1.0)).alias("open_to_total_acc"),
        pl.col("term")
        .cast(pl.String)
        .str.extract(r"(\d+)", 1)
        .cast(pl.Float64, strict=False)
        .alias("term_months"),
        pl.when(pl.col("emp_length").cast(pl.String).str.contains("< 1"))
        .then(0.0)
        .otherwise(
            pl.col("emp_length")
            .cast(pl.String)
            .str.extract(r"(\d+)", 1)
            .cast(pl.Float64, strict=False)
        )
        .alias("emp_length_years"),
    )


def get_feature_lists(cfg: AppConfig) -> tuple[list[str], list[str]]:
    numeric_cols = cfg.features.numeric + ENGINEERED_NUMERIC_COLS
    categorical_cols = [c for c in cfg.features.categorical if c not in {"term", "emp_length"}]
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=0.01,
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def _load_split(path: str, feature_cols: list[str], target_col: str):
    df = add_stateless_features(pl.read_parquet(path))
    X_df = df.select(feature_cols).to_pandas()
    y = df[target_col].to_numpy()
    del df
    return X_df, y


def prepare_datasets(
    config_path: str = "config.yaml", save_preprocessor: bool = True
) -> dict:
    """Load Parquets one at a time, fit preprocessor ONLY on train, return sparse float32 matrices."""
    cfg = load_config(config_path)
    target_col = cfg.split.target_col
    numeric_cols, categorical_cols = get_feature_lists(cfg)
    feature_cols = numeric_cols + categorical_cols

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # 1. Fit strictly on TRAIN
    X_train_df, y_train = _load_split(cfg.paths.train_path, feature_cols, target_col)
    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    del X_train_df
    gc.collect()

    # 2. Transform VAL
    X_val_df, y_val = _load_split(cfg.paths.val_path, feature_cols, target_col)
    X_val = preprocessor.transform(X_val_df).astype(np.float32)
    del X_val_df
    gc.collect()

    # 3. Transform OOT
    X_oot_df, y_oot = _load_split(cfg.paths.oot_path, feature_cols, target_col)
    X_oot = preprocessor.transform(X_oot_df).astype(np.float32)
    del X_oot_df
    gc.collect()

    if save_preprocessor:
        out_dir = Path(cfg.paths.artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(preprocessor, out_dir / "preprocessor.joblib")

    print(
        f"Prepared features (sparse float32): train={X_train.shape}, val={X_val.shape}, oot={X_oot.shape}"
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "oot": (X_oot, y_oot),
        "feature_names": preprocessor.get_feature_names_out().tolist(),
    }


if __name__ == "__main__":
    prepare_datasets()