# config.py
import os
from enum import Enum

class AIProviderType(Enum):
    LOCAL = "local"
    GROQ = "groq"
    GEMINI = "gemini"
    OPENAI = "openai"

class Config:
    """Cấu hình ứng dụng"""
    
    # AI Provider
    AI_PROVIDER = os.getenv('USE_AI_PROVIDER', 'local').lower()
    
    # API Keys
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
    
    # App settings
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key')
    DEBUG = FLASK_ENV == 'development'
    
    # Rate limiting (requests per minute)
    RATE_LIMITS = {
        'groq': 30,    # Groq free tier
        'gemini': 60,  # Gemini free tier
        'openai': 3    # OpenAI free tier (thấp)
    }
    
    @classmethod
    def get_active_provider(cls):
        """Lấy provider đang active"""
        if cls.AI_PROVIDER == 'groq' and cls.GROQ_API_KEY:
            return AIProviderType.GROQ
        elif cls.AI_PROVIDER == 'gemini' and cls.GEMINI_API_KEY:
            return AIProviderType.GEMINI
        elif cls.AI_PROVIDER == 'openai' and cls.OPENAI_API_KEY:
            return AIProviderType.OPENAI
        else:
            return AIProviderType.LOCAL
    
    @classmethod
    def get_rate_limit(cls):
        """Lấy rate limit cho provider hiện tại"""
        provider = cls.get_active_provider()
        return cls.RATE_LIMITS.get(provider.value, 60)