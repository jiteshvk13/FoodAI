import sys
import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from src.logger import get_logger
from src.exception import CustomException

from dotenv import load_dotenv
import os

load_dotenv()

logger = get_logger(__name__)


def create_database():
    try:
        logger.info("Creating food_ai database")

        with psycopg.connect(
            conninfo=os.getenv("POSTGRES_URI").rsplit("/", 1)[0] + "/postgres",
            autocommit=True,
        ) as conn:

            with conn.cursor() as cursor:
                cursor.execute("SELECT 1 FROM pg_database WHERE datname = 'food_ai'")

                if cursor.fetchone() is None:
                    cursor.execute("CREATE DATABASE food_ai")
                    logger.info("Database food_ai created successfully")
                else:
                    logger.info("Database food_ai already exists")

    except Exception as e:
        logger.exception("Error creating database")
        raise CustomException(e, sys)


def get_connection_pool():
    try:
        logger.info("Crearting Postgres Connection Pool")
        connection_pool = ConnectionPool(
            conninfo=os.getenv("POSTGRES_URI"), max_size=10, kwargs={"autocommit": True}
        )

        logger.info("PostgreSQL connection pool created successfully")
        return connection_pool
    except Exception as e:
        logger.exception("Error creating PostgreSQL connection pool")
        raise CustomException(e, sys)


def get_checkpointer(connection_pool):
    try:
        logger.info("Initialising Postgres Checkpointer")
        checkpointer = PostgresSaver(connection_pool)
        checkpointer.setup()
        logger.info("PostgreSQL checkpointer initialized successfully")

        return checkpointer
    except Exception as e:
        logger.exception("Error initializing PostgreSQL checkpointer")
        raise CustomException(e, sys)


if __name__ == "__main__":
    create_database()
    connection_pool = get_connection_pool()

    checkpointer = get_checkpointer(connection_pool)

    print("PostgreSQL checkpointer initialized successfully!")

    connection_pool.close()
