from pinecone import Pinecone, ServerlessSpec
from config.llm_config import VectorDBConfig

pc = Pinecone(api_key=VectorDBConfig.PINECONE_API_KEY)

pc.create_index(
    name="food-nutrition-vectors",
    dimension=384,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
)

print("Pinecone index created successfully!")
