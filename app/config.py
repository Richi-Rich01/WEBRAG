"""Application configuration loaded from environment variables / .env."""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw: str, default: str) -> Path:
    value = raw or default
    path = Path(value)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_chat_model: str
    gemini_embed_model: str
    embed_dimensions: int
    chroma_dir: Path
    sites_db_path: Path
    chunk_size: int
    chunk_overlap: int
    default_top_k: int
    max_crawl_pages: int
    request_timeout_seconds: int

    @property
    def has_api_key(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip(),
        embed_dimensions=int(os.getenv("EMBED_DIMENSIONS", "768")),
        chroma_dir=_resolve_path(os.getenv("CHROMA_DIR", ""), "./data/chroma"),
        sites_db_path=_resolve_path(os.getenv("SITES_DB_PATH", ""), "./data/sites.json"),
        chunk_size=max(200, int(os.getenv("CHUNK_SIZE", "1000"))),
        chunk_overlap=max(0, int(os.getenv("CHUNK_OVERLAP", "150"))),
        default_top_k=max(1, int(os.getenv("DEFAULT_TOP_K", "6"))),
        max_crawl_pages=max(1, int(os.getenv("MAX_CRAWL_PAGES", "25"))),
        request_timeout_seconds=max(5, int(os.getenv("REQUEST_TIMEOUT_SECONDS", "15"))),
    )
