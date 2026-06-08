from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    from platformdirs import user_config_dir, user_data_dir
except ImportError:  # pragma: no cover - fallback for minimal environments
    def user_data_dir(app_name: str) -> str:
        return str(Path.home() / ".local" / "share" / app_name)

    def user_config_dir(app_name: str) -> str:
        return str(Path.home() / ".config" / app_name)


@dataclass(slots=True)
class RuntimeConfig:
    configured: bool = False
    passphrase_salt: str | None = None
    passphrase_hash: str | None = None


@dataclass(slots=True)
class AppSettings:
    app_name: str = "bhrag"
    data_root: Path | None = None
    config_root: Path | None = None
    allow_plain_sqlite: bool = False
    local_model: str = "phi3:mini"
    local_llm_backend: str = "auto"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    default_top_k: int = 8

    def __post_init__(self) -> None:
        if self.data_root is None:
            override = os.getenv("BHRAG_DATA_DIR")
            self.data_root = Path(override) if override else Path(user_data_dir(self.app_name))
        if self.config_root is None:
            override = os.getenv("BHRAG_CONFIG_DIR")
            self.config_root = Path(override) if override else Path(user_config_dir(self.app_name))
        self.allow_plain_sqlite = self.allow_plain_sqlite or os.getenv("BHRAG_ALLOW_PLAIN_SQLITE", "").lower() in {
            "1",
            "true",
            "yes",
        }
        self.local_model = os.getenv("BHRAG_LOCAL_MODEL", self.local_model)
        self.local_llm_backend = os.getenv("BHRAG_LOCAL_LLM_BACKEND", self.local_llm_backend)
        self.embedding_model = os.getenv("BHRAG_EMBEDDING_MODEL", self.embedding_model)
        self.reranker_model = os.getenv("BHRAG_RERANKER_MODEL", self.reranker_model)

    @property
    def db_path(self) -> Path:
        return self.data_root / "history.db"

    @property
    def chroma_path(self) -> Path:
        return self.data_root / "chroma"

    @property
    def runtime_config_path(self) -> Path:
        return self.config_root / "config.json"

    def ensure_directories(self) -> None:
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.config_root.mkdir(parents=True, exist_ok=True)
        self.chroma_path.mkdir(parents=True, exist_ok=True)


def load_settings() -> AppSettings:
    settings = AppSettings()
    settings.ensure_directories()
    return settings


def load_runtime_config(settings: AppSettings) -> RuntimeConfig:
    settings.ensure_directories()
    path = settings.runtime_config_path
    if not path.exists():
        return RuntimeConfig()

    data = json.loads(path.read_text(encoding="utf-8"))
    return RuntimeConfig(
        configured=bool(data.get("configured")),
        passphrase_salt=data.get("passphrase_salt"),
        passphrase_hash=data.get("passphrase_hash"),
    )


def save_runtime_config(settings: AppSettings, config: RuntimeConfig) -> None:
    settings.ensure_directories()
    path = settings.runtime_config_path
    path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except PermissionError:
        pass
