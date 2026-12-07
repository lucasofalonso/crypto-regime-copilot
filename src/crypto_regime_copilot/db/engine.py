import os

from dotenv import load_dotenv
from sqlalchemy import URL, Engine, create_engine

from crypto_regime_copilot.paths import PROJECT_ROOT


def get_engine() -> Engine:
    """
    Create a SQLAlchemy engine for the project's Postgres database.

    Connection settings come from the POSTGRES_* environment variables,
    loaded from the .env file at the project root. Variables already set
    in the environment take precedence over the file.

    Returns:
        Engine for the database. No connection is opened until it is used.

    Raises:
        KeyError: If a POSTGRES_* variable is not set.
    """
    load_dotenv(PROJECT_ROOT / ".env")

    url = URL.create(
        "postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.environ["POSTGRES_HOST"],
        port=int(os.environ["POSTGRES_PORT"]),
        database=os.environ["POSTGRES_DB"],
    )

    return create_engine(url)