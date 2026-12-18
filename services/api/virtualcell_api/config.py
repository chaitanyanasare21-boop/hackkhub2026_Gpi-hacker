"""API settings loaded from environment (prefix ``VCELL_``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VCELL_", extra="ignore", case_sensitive=False)

    env: str = "development"
    artifact_dir: Path = Path("./artifacts")
    outputs_dir: Path = Path("./outputs")
    web_dir: Path = Path("./apps/web/dist")
    default_model_id: str = "ensemble-v1"
    default_dataset_id: str | None = None
    database_url: str = "sqlite:///./virtualcell.db"
    redis_url: str = "redis://redis:6379/0"
    cors_origins: str = "http://localhost:5173,http://localhost:8080"
    dev_auth: bool = True
    oidc_issuer: str = ""
    oidc_audience: str = "virtualcell3d"
    oidc_jwks_url: str = ""
    code_commit: str = os.environ.get("VCELL_CODE_COMMIT", "dev")
    s3_endpoint: str = ""
    s3_bucket: str = "vcell"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    use_celery: bool = False

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_artifact_dir(self) -> Path:
        p = Path(self.artifact_dir)
        if not p.is_absolute():
            # relative to the repository root (services/api -> ../..)
            p = (Path(__file__).resolve().parents[3] / p).resolve()
        return p

    @property
    def resolved_outputs_dir(self) -> Path:
        p = Path(self.outputs_dir)
        if not p.is_absolute():
            # relative to the repository root (services/api -> ../..)
            p = (Path(__file__).resolve().parents[3] / p).resolve()
        return p

    @property
    def resolved_web_dir(self) -> Path:
        p = Path(self.web_dir)
        if not p.is_absolute():
            # relative to the repository root (services/api -> ../..)
            p = (Path(__file__).resolve().parents[3] / p).resolve()
        return p

    @property
    def resolved_database_url(self) -> str:
        url = self.database_url
        if url.startswith("sqlite:///"):
            raw = url.replace("sqlite:///", "", 1)
            if raw and not raw.startswith(":memory:"):
                p = Path(raw)
                if not p.is_absolute():
                    p = (Path(__file__).resolve().parents[3] / p).resolve()
                return f"sqlite:///{p.as_posix()}"
        return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()


@dataclass(frozen=True)
class RoleOrder:
    viewer: int = 0
    analyst: int = 1
    admin: int = 2


ROLE_RANK = RoleOrder()
