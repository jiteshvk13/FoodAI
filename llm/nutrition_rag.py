import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from config.paths_config import NUTRITION_PDF_PATH
from config.llm_config import LLMConfig, EmbeddingConfig, VectorDBConfig
from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)

_vectorstore = None


def load_pdf():
    try:
        logger.info("Loading nutrition PDF")

        loader = PyPDFLoader(str(NUTRITION_PDF_PATH))
        documents = loader.load()

        logger.info(f"PDF loaded successfully. Pages: {len(documents)}")

        return documents

    except Exception as e:
        logger.exception("Error while loading nutrition PDF")
        raise CustomException(e, sys)


def split_documents(documents):
    try:
        logger.info("Splitting nutrition documents")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

        chunks = text_splitter.split_documents(documents)

        logger.info(f"Documents split into {len(chunks)} chunks")

        return chunks

    except Exception as e:
        logger.exception("Error while splitting documents")
        raise CustomException(e, sys)


def get_embeddings():
    try:
        logger.info("Initializing Hugging Face embeddings")

        embeddings = HuggingFaceEmbeddings(model_name=EmbeddingConfig.EMBEDDING_MODEL)

        logger.info("Hugging Face embeddings initialized successfully")

        return embeddings

    except Exception as e:
        logger.exception("Error initializing embeddings")
        raise CustomException(e, sys)


def get_vectorstore():
    global _vectorstore
    try:
        if _vectorstore is None:
            logger.info("Initializing Pinecone vector store")

            embeddings = get_embeddings()

            _vectorstore = PineconeVectorStore(
                index_name=VectorDBConfig.PINECONE_INDEX_NAME,
                embedding=embeddings,
                namespace=VectorDBConfig.PINECONE_NAMESPACE,
            )

            logger.info("Pinecone vector store initialized successfully")

        return _vectorstore

    except Exception as e:
        logger.exception("Error initializing Pinecone vector store")
        raise CustomException(e, sys)


def ingest_documents(chunks):
    try:
        logger.info("Starting document ingestion into Pinecone")

        vectorstore = get_vectorstore()
        vectorstore.add_documents(chunks)

        logger.info("Documents successfully stored in Pinecone")

    except Exception as e:
        logger.exception("Error during document ingestion")
        raise CustomException(e, sys)


def get_retriever():
    try:
        logger.info("Creating nutrition retriever")

        vectorstore = get_vectorstore()
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        logger.info("Nutrition retriever created successfully")

        return retriever

    except Exception as e:
        logger.exception("Error creating nutrition retriever")
        raise CustomException(e, sys)


def get_nutrition_info(food_name: str):
    try:
        logger.info(f"Retrieving nutrition information for: {food_name}")

        retriever = get_retriever()

        retrieved_docs = retriever.invoke(food_name)

        context = "\n\n".join(doc.page_content for doc in retrieved_docs)

        prompt = ChatPromptTemplate.from_template("""
        You are a food nutrition assistant.

        Answer the user's question using only the retrieved context.

        Important rules:
        - Nutrition values are per 100 grams.
        - Do not invent missing nutritional values.
        - If the exact food variant is unavailable, clearly mention
          that you are providing generic category-level information.
        - Do not estimate nutrition from the food image.

        Retrieved context:
        {context}

        Food:
        {food_name}

        Provide a clear and concise nutrition explanation.
        """)

        llm = ChatGroq(
            model=LLMConfig.GROQ_MODEL,
            api_key=LLMConfig.GROQ_API_KEY,
            temperature=LLMConfig.TEMPERATURE,
            max_tokens=LLMConfig.MAX_TOKENS,
        )

        chain = prompt | llm

        response = chain.invoke({"context": context, "food_name": food_name})

        logger.info("Nutrition information generated successfully")

        return response.content

    except Exception as e:
        logger.exception("Error generating nutrition information")
        raise CustomException(e, sys)


def ingest_nutrition_data():
    try:
        logger.info("Starting nutrition PDF ingestion pipeline")

        documents = load_pdf()

        chunks = split_documents(documents)

        ingest_documents(chunks)

        logger.info("Nutrition PDF ingestion completed successfully")

    except Exception as e:
        logger.exception("Error in nutrition PDF ingestion pipeline")
        raise CustomException(e, sys)


if __name__ == "__main__":
    result = get_nutrition_info("Ice Cream")
    print(result)
