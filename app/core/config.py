from pydantic_settings import BaseSettings
from typing import Dict, Any

class Settings(BaseSettings):
    APP_NAME: str = "AI Recruitment API"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3:latest"
    
    # Default matching thresholds
    MIN_MATCH_SCORE: float = 0.7
    FRAUD_THRESHOLD: float = 0.8
    
    # Default Client Configurations
    CLIENT_CONFIGS: Dict[str, Dict[str, Any]] = {
        "default": {
            "min_match_score": 0.7,
            "fraud_threshold": 0.8,
            "prompt_template": "You are an AI recruitment expert. Analyze the following resume: {resume_text}"
        },
        "premium": {
            "min_match_score": 0.85,
            "fraud_threshold": 0.9,
            "prompt_template": "You are a senior talent acquisition specialist. Review this candidate for high-level roles: {resume_text}"
        }
    }

    class Config:
        env_prefix = "AI_REC_"

settings = Settings()

def get_client_config(client_id: str = "default") -> Dict[str, Any]:
    """Retrieves the configuration for a specific client, falling back to default."""
    return settings.CLIENT_CONFIGS.get(client_id, settings.CLIENT_CONFIGS["default"])
