from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    # --- Configuration ArXiv ---
    ARXIV_API_URL: str = "http://export.arxiv.org/api/query"
    ARXIV_MAX_RESULTS: int = 100
    ARXIV_CATEGORIES: list[str] = ["cs.AI", "cs.LG", "cs.CL", "cs.CV", "stat.ML"]
    
    # --- Configuration HuggingFace ---
    HF_API_URL: str = "https://huggingface.co/api/models"
    HF_TOKEN: str = Field(default="", env="HF_TOKEN")
    
    # --- Configuration Semantic Scholar ---
    S2_API_URL: str = "https://api.semanticscholar.org/graph/v1"
    S2_API_KEY: str = Field(default="", env="S2_API_KEY") 
    
    # --- Configuration GitHub ---
    GITHUB_API_URL: str = "https://api.github.com"
    GITHUB_TOKEN: str = Field(default="", env="GITHUB_TOKEN") 
    
    # --- Configuration EPO Open Patent Services ---
    EPO_API_URL: str = "https://ops.epo.org/3.2/rest-services"
    EPO_AUTH_URL: str = "https://ops.epo.org/3.2/auth/accesstoken"
    EPO_CONSUMER_KEY: str = Field(default="", env="EPO_CONSUMER_KEY")
    EPO_CONSUMER_SECRET: str = Field(default="", env="EPO_CONSUMER_SECRET")
    
    # --- Configuration Qdrant (Vector DB) ---
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str = Field(default="", env="QDRANT_API_KEY")
    
    # --- Configuration LLM (Anthropic) ---
    ANTHROPIC_API_KEY: str = Field(default="", env="ANTHROPIC_API_KEY")
    
    # --- Paramètres globaux ---
    REQUEST_TIMEOUT: int = 30
    CACHE_DIR: str = "cache"
    
    class Config:
        env_file = ".env"

settings = Settings()
