from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    Column,
    Date,
    DateTime,
    Double,
    Engine,
    ForeignKey,
    Identity,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    func,
    text,
)

EMBEDDING_DIMENSION = 384  # all-MiniLM-L6-v2

metadata = MetaData()

prices = Table(
    "prices",
    metadata,
    Column("asset", Text, nullable=False),
    Column("date", Date, nullable=False),
    Column("open", Double, nullable=False),
    Column("high", Double, nullable=False),
    Column("low", Double, nullable=False),
    Column("close", Double, nullable=False),
    Column("volume", BigInteger, nullable=False),
    Column("snapshot_id", Text, nullable=False),
    PrimaryKeyConstraint("asset", "date"),
)

indicator_versions = Table(
    "indicator_versions",
    metadata,
    Column("indicator_version", Text, primary_key=True),
    Column("indicators", ARRAY(Text), nullable=False),
    Column("description", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)

indicators = Table(
    "indicators",
    metadata,
    Column("asset", Text, nullable=False),
    Column("date", Date, nullable=False),
    Column(
        "indicator_version",
        Text,
        ForeignKey("indicator_versions.indicator_version"),
        nullable=False,
    ),
    Column("return_1d", Double),
    Column("return_7d", Double),
    Column("return_30d", Double),
    Column("volatility_30d", Double),
    Column("drawdown_30d", Double),
    Column("volume_zscore_30d", Double),
    PrimaryKeyConstraint("asset", "date", "indicator_version"),
)

kb_chunks = Table(
    "kb_chunks",
    metadata,
    Column("id", Integer, Identity(), primary_key=True),
    Column("source", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("text", Text, nullable=False),
    Column("embedding", Vector(EMBEDDING_DIMENSION), nullable=False),
)


def create_tables(engine: Engine) -> None:
    """
    Enable the pgvector extension and create the tables that do not exist yet.

    Existing tables are left unchanged, even if their definition in this
    module differs: changing them requires ALTER TABLE or dropping them.

    Args:
        engine: Engine for the project's database.
    """
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        metadata.create_all(connection)