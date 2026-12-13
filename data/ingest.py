from pathlib import Path
import duckdb
from config_loader import load_config


def run_ingestion(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)

    raw_path = Path(cfg.paths.raw_data)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CSV not found at {raw_path.resolve()}")

    # Ensure output directory exists
    for out_path in [cfg.paths.train_path, cfg.paths.val_path, cfg.paths.oot_path]:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    feature_cols = cfg.features.numeric + cfg.features.categorical
    select_features_sql = ", ".join(feature_cols)
    date_col = cfg.split.date_col
    target_col = cfg.split.target_col

    con = duckdb.connect()

    # Build leak-free base view: resolved loans only + parsed origination date
    con.execute(f"""
        CREATE OR REPLACE VIEW cleaned_loans AS
        SELECT
            strptime({date_col}, '%b-%Y')::DATE AS {date_col},
            CASE
                WHEN loan_status = 'Fully Paid' THEN 0
                ELSE 1
            END AS {target_col},
            {select_features_sql}
        FROM read_csv_auto('{raw_path.as_posix()}', ignore_errors=true)
        WHERE loan_status IN ('Fully Paid', 'Charged Off', 'Default')
          AND {date_col} IS NOT NULL
    """)

    splits = [
        ("train", cfg.paths.train_path, f"{date_col} <= DATE '{cfg.split.train_end}'"),
        (
            "val",
            cfg.paths.val_path,
            f"{date_col} > DATE '{cfg.split.train_end}' AND {date_col} <= DATE '{cfg.split.val_end}'",
        ),
        (
            "oot",
            cfg.paths.oot_path,
            f"{date_col} > DATE '{cfg.split.val_end}' AND {date_col} <= DATE '{cfg.split.oot_end}'",
        ),
    ]

    for name, out_path, where_clause in splits:
        out_posix = Path(out_path).as_posix()
        con.execute(f"""
            COPY (
                SELECT * FROM cleaned_loans WHERE {where_clause}
            ) TO '{out_posix}' (FORMAT PARQUET)
        """)

        stats = con.execute(f"""
            SELECT
                COUNT(*) AS rows,
                ROUND(AVG({target_col}) * 100, 2) AS default_rate_pct,
                MIN({date_col}) AS min_date,
                MAX({date_col}) AS max_date
            FROM read_parquet('{out_posix}')
        """).fetchone()

        print(
            f"[{name.upper()}] rows={stats[0]:,} | default_rate={stats[1]}% | "
            f"range={stats[2]} to {stats[3]}"
        )

    con.close()


if __name__ == "__main__":
    run_ingestion()