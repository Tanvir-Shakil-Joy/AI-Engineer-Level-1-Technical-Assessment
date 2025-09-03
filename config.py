import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # GitHub AI Configuration
    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
    GITHUB_ENDPOINT = os.getenv("GITHUB_ENDPOINT", "https://models.github.ai/inference")
    
    # Legacy OpenRouter (kept for backward compatibility)
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    SITE_URL = os.getenv("SITE_URL", "http://localhost:8501")
    SITE_NAME = os.getenv("SITE_NAME", "Multilingual RAG System")
    
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4.1-nano")
    
    VECTOR_DB_PATH = "./vector_db"
    COLLECTION_NAME = "bangla_documents"
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 150
    TOP_K_DOCUMENTS = 5
    SIMILARITY_THRESHOLD = 0.6
    SHORT_TERM_MEMORY_SIZE = 10
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    
    @classmethod
    def validate_config(cls):
        if not cls.GITHUB_TOKEN:
            print("Warning: GITHUB_TOKEN is not set. Some features may not work properly.")
            return False
        if not cls.GITHUB_TOKEN.startswith("ghp_"):
            print("Warning: GitHub token format is invalid. Some features may not work properly.")
            return False
        return True