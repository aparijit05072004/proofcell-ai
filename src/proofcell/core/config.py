"""Centralised, typed configuration.

Precedence (highest first): explicit kwargs > environment (PROOFCELL_*) > .env file >
configs/base.yaml > defaults below. Relative paths are resolved against the project root,
so commands behave the same from any working directory (VS Code, notebooks, CI).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

ROOT = Path(os.environ.get("PROOFCELL_ROOT") or Path(__file__).resolve().parents[3])


class PathsConfig(BaseModel):
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    synthetic_dir: Path = Path("data/synthetic")
    derived_dir: Path = Path("data/derived")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    reports_dir: Path = Path("reports")
    logs_dir: Path = Path("logs")
    vector_dir: Path = Path("data/vector_db")

    def resolved(self, root: Path) -> PathsConfig:
        return PathsConfig(**{k: (v if v.is_absolute() else root / v) for k, v in self})


class SyntheticConfig(BaseModel):
    n_vendors: int = 100
    cases_per_vendor: int = 5
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    scan_fraction: float = 0.40
    erp_history_min: int = 18
    erp_history_max: int = 30


class IngestionConfig(BaseModel):
    render_dpi: int = 200
    ocr_engine: str = "auto"
    ocr_device: str = "CPU"
    ocr_det_model: str = "ch_PP-OCRv4_det_infer.onnx"
    ocr_rec_model: str = "ch_PP-OCRv4_rec_infer.onnx"
    ocr_min_confidence: float = 0.50
    native_text_min_chars: int = 25
    max_deskew_deg: float = 10.0
    invert_dark_bands: bool = False  # see configs/base.yaml: off won the validation A/B


class SSLProfile(BaseModel):
    patch_size: int = 256
    batch_size: int = 32
    epochs: int = 30
    patches_per_epoch: int = 20000
    max_minutes: float = 120
    patience: int = 5


class SSLConfig(BaseModel):
    profile: str = "cpu_local"
    patch_size: int = 256
    latent_dim: int = 256
    mask_ratio: tuple[float, float] = (0.15, 0.25)
    mask_block: int = 32
    lambda_l1: float = 0.7
    lambda_ssim: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    profiles: dict[str, SSLProfile] = Field(default_factory=lambda: {"colab_t4": SSLProfile()})
    onnx_file: str = "ssl_dae.onnx"

    def active(self) -> SSLProfile:
        return self.profiles.get(self.profile, SSLProfile())


class AnomalyConfig(BaseModel):
    amount_tolerance_inr: float = 1.0
    quantity_tolerance: float = 0.01
    approval_limits_inr: list[int] = Field(default_factory=lambda: [500_000, 1_000_000, 2_500_000])
    near_threshold_band: tuple[float, float] = (0.95, 0.999)
    iforest: dict = Field(default_factory=lambda: {"n_estimators": 300})
    xgboost: dict = Field(default_factory=dict)
    bootstrap_resamples: int = 2000


class RagConfig(BaseModel):
    chunk_tokens: int = 400
    chunk_overlap: int = 60
    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 15
    final_k: int = 5
    mode: str = "rrf"  # dense | bm25 | rrf | rerank


class LLMConfig(BaseModel):
    roles: dict[str, list[str]] = Field(default_factory=dict)  # role -> ["provider:model", ...] in order of preference
    ollama_enabled: bool = True
    ollama_url: str = "http://localhost:11434"
    ollama_num_ctx: int = 4096
    timeout_s: float = 60
    local_timeout_s: float = 300
    cooldown_s: float = 30
    daily_token_budget: int = 400_000  # per external provider
    max_output_tokens: int = 700


class AgentsConfig(BaseModel):
    max_retries: int = 2


class ApiConfig(BaseModel):
    jwt_secret: SecretStr = SecretStr("")  # PROOFCELL_API__JWT_SECRET, at least 32 characters
    token_minutes: int = 60
    max_upload_mb: int = 20
    max_files: int = 12
    four_eyes: bool = True  # whoever ran an audit cannot also decide it
    url: str = "http://127.0.0.1:8000"


class MonitoringConfig(BaseModel):
    window: int = 50
    max_similarity_drop: float = 0.15


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PROOFCELL_",
        env_nested_delimiter="__",
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        yaml_file=ROOT / "configs" / "base.yaml",
        yaml_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    seed: int = 42
    log_level: str = "INFO"
    root: Path = ROOT
    paths: PathsConfig = Field(default_factory=PathsConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    ssl: SSLConfig = Field(default_factory=SSLConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)
    rag: RagConfig = Field(default_factory=RagConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    sqlite_url: str = "sqlite:///./data/proofcell.db"
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, dotenv_settings, YamlConfigSettingsSource(settings_cls), file_secret_settings)

    def model_post_init(self, __context: object) -> None:
        self.paths = self.paths.resolved(self.root)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
