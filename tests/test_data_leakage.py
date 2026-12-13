from pathlib import Path
import polars as pl
import pytest
from config_loader import load_config


BANNED_LEAKAGE_COLS = {
    "loan_status",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "last_fico_range_high",
    "last_fico_range_low",
    "out_prncp",
    "out_prncp_inv",
    "debt_settlement_flag",
}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def splits(cfg):
    paths = {
        "train": Path(cfg.paths.train_path),
        "val": Path(cfg.paths.val_path),
        "oot": Path(cfg.paths.oot_path),
    }
    for name, path in paths.items():
        if not path.exists():
            pytest.fail(f"Missing {name} parquet at {path}. Run `python -m data.ingest` first.")
    return {name: pl.read_parquet(path) for name, path in paths.items()}


def test_strict_chronological_separation(cfg, splits):
    date_col = cfg.split.date_col

    train_max = splits["train"][date_col].max()
    val_min = splits["val"][date_col].min()
    val_max = splits["val"][date_col].max()
    oot_min = splits["oot"][date_col].min()

    assert train_max < val_min, f"Temporal overlap: train_max ({train_max}) >= val_min ({val_min})"
    assert val_max < oot_min, f"Temporal overlap: val_max ({val_max}) >= oot_min ({oot_min})"


def test_no_post_origination_leakage_columns(cfg, splits):
    expected_cols = set(
        [cfg.split.date_col, cfg.split.target_col]
        + cfg.features.numeric
        + cfg.features.categorical
    )

    for name, df in splits.items():
        actual_cols = set(df.columns)
        leaked = actual_cols.intersection(BANNED_LEAKAGE_COLS)
        assert not leaked, f"[{name}] Found banned post-origination columns: {leaked}"
        assert actual_cols == expected_cols, (
            f"[{name}] Schema mismatch. Extra: {actual_cols - expected_cols}, "
            f"Missing: {expected_cols - actual_cols}"
        )


def test_binary_target_integrity(cfg, splits):
    target_col = cfg.split.target_col

    for name, df in splits.items():
        assert df[target_col].null_count() == 0, f"[{name}] Target contains nulls"
        unique_vals = set(df[target_col].unique().to_list())
        assert unique_vals == {0, 1}, f"[{name}] Target must be strictly {{0, 1}}, got {unique_vals}"


def test_non_empty_and_realistic_default_rates(cfg, splits):
    target_col = cfg.split.target_col

    for name, df in splits.items():
        assert df.height > 1000, f"[{name}] Split too small ({df.height} rows)"
        default_rate = df[target_col].mean()
        assert 0.05 <= default_rate <= 0.35, (
            f"[{name}] Default rate {default_rate:.2%} outside expected 5%-35% band"
        )