import os
from dotenv import load_dotenv

load_dotenv()


class LLMConfig:

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    GROQ_MODEL = "qwen/qwen3.8-27b"

    TEMPERATURE = 0.3
    MAX_TOKENS = 2048


class EmbeddingConfig:
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class VectorDBConfig:
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
    PINECONE_NAMESPACE = "food-nutrition"
