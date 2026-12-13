import numpy as np
import polars as pl
from pydantic import ValidationError
import pytest
import joblib

from api.main import _build_fast_encoder, featurize_fast
from config_loader import load_config
from data.features import (
    ENGINEERED_NUMERIC_COLS,
    add_stateless_features,
    build_preprocessor,
    get_feature_lists,
)


def _sample_raw_df() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "loan_amnt": 12000.0,
                "int_rate": "10.5%",
                "installment": 400.0,
                "annual_inc": 60000.0,
                "dti": 15.0,
                "fico_range_low": 700.0,
                "fico_range_high": 704.0,
                "open_acc": 8.0,
                "pub_rec": 0.0,
                "revol_bal": 6000.0,
                "revol_util": "35.0%",
                "total_acc": 16.0,
                "mort_acc": 1.0,
                "pub_rec_bankruptcies": 0.0,
                "term": " 36 months",
                "grade": "B",
                "sub_grade": "B2",
                "emp_length": "5 years",
                "home_ownership": "MORTGAGE",
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "addr_state": "CA",
            },
            {
                "loan_amnt": 24000.0,
                "int_rate": "18.2%",
                "installment": 612.0,
                "annual_inc": 48000.0,
                "dti": 28.5,
                "fico_range_low": 660.0,
                "fico_range_high": 664.0,
                "open_acc": 12.0,
                "pub_rec": 1.0,
                "revol_bal": 19000.0,
                "revol_util": "78.4%",
                "total_acc": 20.0,
                "mort_acc": 0.0,
                "pub_rec_bankruptcies": 1.0,
                "term": " 60 months",
                "grade": "D",
                "sub_grade": "D3",
                "emp_length": "< 1 year",
                "home_ownership": "RENT",
                "verification_status": "Not Verified",
                "purpose": "credit_card",
                "addr_state": "TX",
            },
        ]
    )


def test_config_loads_and_validates():
    cfg = load_config()
    assert cfg.split.train_end < cfg.split.val_end < cfg.split.oot_end
    assert 0.0 < cfg.business_risk.lgd <= 1.0
    assert cfg.business_risk.monte_carlo.n_paths >= 1000


def test_config_rejects_invalid_types(tmp_path):
    bad_cfg = tmp_path / "bad_config.yaml"
    text = open("config.yaml", encoding="utf-8").read().replace("api_port: 8000", 'api_port: "not_a_port"')
    bad_cfg.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(str(bad_cfg))


def test_stateless_features_ratios_and_parsing():
    out = add_stateless_features(_sample_raw_df())
    for col in ENGINEERED_NUMERIC_COLS:
        assert col in out.columns

    row0 = out.row(0, named=True)
    assert row0["fico_mid"] == pytest.approx(702.0)
    assert row0["loan_to_income"] == pytest.approx(12000.0 / 60001.0)
    assert row0["installment_to_monthly_inc"] == pytest.approx(400.0 / 5001.0)
    assert row0["open_to_total_acc"] == pytest.approx(8.0 / 17.0)
    assert row0["term_months"] == pytest.approx(36.0)
    assert row0["emp_length_years"] == pytest.approx(5.0)
    assert out.row(1, named=True)["emp_length_years"] == pytest.approx(0.0)


def test_stateless_features_handles_nulls_and_percent_strings():
    df = _sample_raw_df().with_columns(
        pl.lit(None).cast(pl.Float64).alias("annual_inc"),
        pl.lit(None).cast(pl.String).alias("emp_length"),
    )
    out = add_stateless_features(df)
    assert out["int_rate"].dtype == pl.Float64
    assert out["revol_util"].dtype == pl.Float64
    assert out["loan_to_income"].null_count() == 0
    assert out["emp_length_years"][0] is None


def test_stateless_features_row_independence():
    df_a = _sample_raw_df()
    df_b = df_a.with_columns(
        pl.when(pl.int_range(0, pl.len()) == 1)
        .then(999999.0)
        .otherwise(pl.col("annual_inc"))
        .alias("annual_inc")
    )
    out_a = add_stateless_features(df_a).row(0, named=True)
    out_b = add_stateless_features(df_b).row(0, named=True)
    assert out_a == out_b


def test_preprocessor_handles_unseen_categories_and_nulls():
    cfg = load_config()
    num_cols, cat_cols = get_feature_lists(cfg)
    df = add_stateless_features(_sample_raw_df())

    prep = build_preprocessor(num_cols, cat_cols)
    X_fit = prep.fit_transform(df.select(num_cols + cat_cols).to_pandas())
    assert X_fit.shape[0] == 2

    unseen_df = df.with_columns(
        pl.lit("ZZ").alias("addr_state"),
        pl.lit("UNKNOWN_PURPOSE").alias("purpose"),
        pl.lit(None).cast(pl.Float64).alias("dti"),
    )
    X_trans = prep.transform(unseen_df.select(num_cols + cat_cols).to_pandas())
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    assert not np.isnan(X_trans).any()


def test_saved_preprocessor_artifact_exists():
    cfg = load_config()
    prep = joblib.load(f"{cfg.paths.artifacts_dir}/preprocessor.joblib")
    assert len(prep.get_feature_names_out()) > 20


def test_training_serving_featurization_parity():
    cfg = load_config()
    num_cols, cat_cols = get_feature_lists(cfg)
    prep = joblib.load(f"{cfg.paths.artifacts_dir}/preprocessor.joblib")

    payload = {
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

    # Standard pipeline path
    df = add_stateless_features(pl.DataFrame([payload])).with_columns(
        [pl.col(c).cast(pl.String) for c in cat_cols]
    )
    sk_vec = prep.transform(df.select(num_cols + cat_cols).to_pandas())
    if hasattr(sk_vec, "toarray"):
        sk_vec = sk_vec.toarray()

    # Fast API path
    fast_enc = _build_fast_encoder(prep, num_cols, cat_cols)
    fast_vec = featurize_fast(payload, fast_enc, cat_cols)

    assert np.allclose(fast_vec, sk_vec.astype(np.float32), atol=1e-5)