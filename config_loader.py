from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent


class PathsConfig(BaseModel):
    raw_data: str
    train_path: str
    val_path: str
    oot_path: str
    artifacts_dir: str = "artifacts"


class SplitConfig(BaseModel):
    date_col: str = "issue_d"
    target_col: str = "default_flag"
    train_end: str
    val_end: str
    oot_end: str


class FeaturesConfig(BaseModel):
    numeric: list[str]
    categorical: list[str]


class ModelingConfig(BaseModel):
    random_seed: int = 42
    calibration_method: str = "isotonic"
    models: dict[str, dict[str, Any]]


class MonteCarloConfig(BaseModel):
    n_paths: int = Field(default=100_000, ge=1000)
    asset_correlation_rho: float = Field(default=0.15, ge=0.0, lt=1.0)
    macro_shock_pd_multiplier: float = Field(default=1.5, gt=1.0)
    batch_size: int = Field(default=2000, ge=100)


class BusinessRiskConfig(BaseModel):
    avg_interest_margin: float = Field(default=0.12, gt=0.0, lt=1.0)
    lgd: float = Field(default=0.60, gt=0.0, le=1.0)
    mapie_alpha: float = Field(default=0.10, gt=0.0, lt=0.5)
    monte_carlo: MonteCarloConfig


class MonitoringApiConfig(BaseModel):
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    mlflow_experiment_name: str = "credit-risk-pd-modeling"
    mlflow_registry_name: str = "credit-risk-pd-model"
    champion_alias: str = "champion"
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    shap_top_k: int = Field(default=3, ge=1, le=10)
    psi_warning: float = Field(default=0.10, gt=0.0)
    psi_critical: float = Field(default=0.25, gt=0.0)
    ks_alpha: float = Field(default=0.01, gt=0.0, lt=1.0)


class AppConfig(BaseModel):
    paths: PathsConfig
    split: SplitConfig
    features: FeaturesConfig
    modeling: ModelingConfig
    business_risk: BusinessRiskConfig
    monitoring_and_api: MonitoringApiConfig


def _resolve_root(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else (PROJECT_ROOT / p).resolve())


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path.resolve()}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = AppConfig(**raw)

    # Normalize relative data & artifact paths against PROJECT_ROOT
    cfg.paths.raw_data = _resolve_root(cfg.paths.raw_data)
    cfg.paths.train_path = _resolve_root(cfg.paths.train_path)
    cfg.paths.val_path = _resolve_root(cfg.paths.val_path)
    cfg.paths.oot_path = _resolve_root(cfg.paths.oot_path)
    cfg.paths.artifacts_dir = _resolve_root(cfg.paths.artifacts_dir)
    return cfg


if __name__ == "__main__":
    cfg = load_config()
    print("Config loaded successfully. Split cutoffs:", cfg.split)
