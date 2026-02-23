import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_RAW_DIR: str = os.path.join(BASE_DIR, "data", "raw")
    DATA_PROCESSED_DIR: str = os.path.join(BASE_DIR, "data", "processed")
    CHROMA_DB_DIR: str = os.path.join(BASE_DIR, "data", "chroma_db")

    # LLM Configuration
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "qwen/qwen3-vl-4b"
    OLLAMA_BASE_URL: str = "http://127.0.0.1:1234/v1"
    EMBEDDING_TYPE: str = "huggingface"  # "huggingface" or "openai"
    EMBEDDING_MODEL: str = "ai-forever/ru-en-RoSBERTa"  # "ai-forever/ru-en-RoSBERTa" or "text-embedding-3-small"

    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Splits
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    LLM_TEMPERATURE: float = 0.1

    # Retrieval
    RETRIEVAL_K: int = 5
    RETRIEVAL_FETCH_K: int = 20
    RETRIEVAL_SEARCH_TYPE: str = "similarity"  # "similarity" or "mmr"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
