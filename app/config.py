"""
Configuration — loaded from environment variables.
Copy .env.example to .env and fill in your values.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    GEMINI_API_KEY: str
    LLM_MODEL: str = "gemini-2.0-flash-001"
    CHROMA_PATH: str = "./chroma_db"
    COLLECTION_NAME: str = "rag_documents"

    class Config:
        env_file = ".env"


settings = Settings()
