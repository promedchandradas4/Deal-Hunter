from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FEEDS = [
    "https://www.dealnews.com/c142/Electronics/?rss=1",
    "https://www.dealnews.com/c39/Computers/?rss=1",
    "https://www.dealnews.com/f1912/Smart-Home/?rss=1",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # LLM provider
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    llm_base_url: str | None = Field(default=None, alias="LLM_BASE_URL")
    scanner_model: str = Field(default="gpt-4.1-mini", alias="SCANNER_MODEL")
    frontier_model: str = Field(default="gpt-4.1-mini", alias="FRONTIER_MODEL")
    critic_model: str = Field(default="gpt-4.1-mini", alias="CRITIC_MODEL")
    message_model: str = Field(default="gpt-4.1-nano", alias="MESSAGE_MODEL")

    # Optional step that rewrites descriptions into the format the pricers were trained on
    preprocess: bool = Field(default=False, alias="PREPROCESS")
    preprocessor_model: str = Field(default="gpt-4.1-nano", alias="PREPROCESSOR_MODEL")
    preprocessor_base_url: str | None = Field(default=None, alias="PREPROCESSOR_BASE_URL")

    # Pricing models: each one is used only when it is available
    vector_db: Path = Field(default=ROOT / "data" / "products_vectorstore", alias="VECTOR_DB")
    collection: str = Field(default="products", alias="COLLECTION")
    encoder_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="ENCODER_MODEL")
    use_specialist: bool = Field(default=False, alias="USE_SPECIALIST")
    modal_app: str = Field(default="pricer-service", alias="MODAL_APP")
    nn_weights: Path = Field(default=ROOT / "data" / "deep_neural_network.pth", alias="NN_WEIGHTS")
    weight_frontier: float = Field(default=0.8, ge=0, alias="WEIGHT_FRONTIER")
    weight_specialist: float = Field(default=0.1, ge=0, alias="WEIGHT_SPECIALIST")
    weight_neural_network: float = Field(default=0.1, ge=0, alias="WEIGHT_NEURAL_NETWORK")

    # Deal decisions
    deal_threshold: float = Field(default=50, ge=0, alias="DEAL_THRESHOLD")
    min_confidence: float = Field(default=0.5, ge=0, le=1, alias="MIN_CONFIDENCE")
    auto_alert: bool = Field(default=False, alias="AUTO_ALERT")
    auto_alert_min_discount: float = Field(default=200, ge=0, alias="AUTO_ALERT_MIN_DISCOUNT")
    watchlist: list[str] = Field(default_factory=list, alias="WATCHLIST")

    # Sources
    feeds: list[str] = Field(default_factory=lambda: list(DEFAULT_FEEDS), alias="FEEDS")
    deals_per_feed: int = Field(default=10, ge=1, le=50, alias="DEALS_PER_FEED")
    test_mode: bool = Field(default=False, alias="TEST_MODE")

    db_path: Path = Field(default=ROOT / "data" / "dealhunter.sqlite", alias="DEALS_DB")
    pushover_user: str = Field(default="", alias="PUSHOVER_USER")
    pushover_token: str = Field(default="", alias="PUSHOVER_TOKEN")

    # Web server. Leave APP_USERNAME / APP_PASSWORD empty to run without a login (local use only).
    port: int = Field(default=8080, alias="PORT")
    app_username: str = Field(default="", alias="APP_USERNAME")
    app_password: str = Field(default="", alias="APP_PASSWORD")

    @field_validator("vector_db", "nn_weights", "db_path")
    @classmethod
    def anchor_to_project_root(cls, path: Path) -> Path:
        """Relative paths in .env should mean the same thing no matter where the process was started."""
        return path if path.is_absolute() else ROOT / path

    @property
    def auth_enabled(self) -> bool:
        return bool(self.app_username and self.app_password)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def openai_client(settings: Settings, base_url: str | None = None):
    from openai import OpenAI

    if not settings.openai_api_key and not settings.llm_base_url and not base_url:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file and restart.")
    return OpenAI(base_url=base_url or settings.llm_base_url, api_key=settings.openai_api_key or "not-needed")
