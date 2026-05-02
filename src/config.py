from dataclasses import dataclass
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    results_dir: Path = BASE_DIR / "artifacts" / "results"
    upload_dir: Path = BASE_DIR / "artifacts" / "uploads"
    prompt_cache_path: Path = BASE_DIR / "artifacts" / "prompt_cache.json"
    top_k: int = 3


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.prompt_cache_path.parent.mkdir(parents=True, exist_ok=True)
settings.results_dir.mkdir(parents=True, exist_ok=True)
