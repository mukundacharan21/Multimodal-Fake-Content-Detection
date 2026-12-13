"""Application settings, read from environment variables and an optional ``backend/.env`` file.

Secrets (API keys) are only ever read on the backend. They are never returned by the API,
written to logs, or exposed to the frontend build.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent


def _load_dotenv_into_environ() -> None:
    """Load backend/.env into os.environ so the vendored text module (which reads os.environ
    through its own Settings.from_env) sees the same configuration as the web app."""
    env_file = Path(os.environ.get("APP_ENV_FILE", BACKEND_DIR / ".env"))
    if env_file.exists():
        try:
            from dotenv import load_dotenv

            load_dotenv(env_file, override=False)
        except ImportError:                    
            pass


_load_dotenv_into_environ()


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=False)

    app_name: str = "Multi-Modal Fake Content Detection and Verification System"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", alias="APP_ENV")
    log_level: str = "INFO"

                                                                               
    data_dir: Path = BACKEND_DIR / "data"
    upload_dir: Path = BACKEND_DIR / "uploads"
    database_url: str = ""                                                           
    retention_days: int = 30                                                 
    keep_original_uploads: bool = False                                                     

                                                                               
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    serve_frontend: bool = True                                                    
    frontend_dist: Path = PROJECT_DIR / "frontend" / "dist"

                                                                               
    max_image_upload_mb: float = 20.0
    max_video_upload_mb: float = 250.0
    max_image_pixels: int = 60_000_000                                   
    max_text_chars: int = 15000                                                                     

                                                                               
    job_workers: int = 2                                                                 
    max_concurrent_inference: int = 1                                                         
    inference_wait_timeout_seconds: float = 180.0
    video_job_timeout_seconds: float = 1800.0
    text_job_timeout_seconds: float = 1800.0

                                                                               
    image_model_path: Optional[Path] = None
    image_device: str = "auto"                                                 
    image_use_amp: bool = True                                                               

                                                                               
    video_model_path: Optional[Path] = None                      
    video_run_config_path: Optional[Path] = None                                        
    video_precision: str = "auto"                                              
    video_face_detector: str = "auto"                               
    video_yunet_path: Optional[Path] = None
    video_yunet_auto_download: bool = True                                                   
    video_gradcam: bool = True                                                         
    video_gradcam_frames: int = 4                                                
    allow_experimental_video_domain: bool = False                                                  

                                                                               
    vision_provider: str = ""                                                                
    vision_model: str = ""                                                                               
    vision_max_calls: int = 8                                                                             
    vision_max_image_side: int = 1600                                                                   

    @field_validator("image_model_path", "video_model_path", "video_run_config_path", "video_yunet_path",
                     mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        if v is None:
            return None
        v = str(v).strip().strip('"').strip("'")
        return Path(v).expanduser() if v else None

    @field_validator("data_dir", "upload_dir", "frontend_dist", mode="after")
    @classmethod
    def _relative_to_backend(cls, v: Path) -> Path:
        v = Path(v).expanduser()
        return v if v.is_absolute() else (BACKEND_DIR / v)

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'app.db').as_posix()}"

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    def resolve_path(self, p: Optional[Path]) -> Optional[Path]:
        """Relative model paths are resolved against backend/."""
        if p is None:
            return None
        return p if p.is_absolute() else (BACKEND_DIR / p)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.upload_dir, self.artifact_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> AppSettings:
    s = AppSettings()
    s.ensure_dirs()
    return s


def reset_settings_cache() -> None:
    get_settings.cache_clear()
