from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    Column,
    Computed,
    Date,
    DateTime,
    Double,
    Engine,
    ForeignKey,
    Index,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR

# Vectors from different models are not comparable, so each chunk records
# the model that embedded it
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Text search configuration: English stop words and stemming. The tsvector
# indexes the same text that is embedded: note name, section title and text.
TEXT_SEARCH_CONFIG = "english"
SEARCH_DOCUMENT = "split_part(chunk_id, ':', 1) || ' ' || section || ' ' || \"text\""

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
    Column("chunk_id", Text, primary_key=True),
    Column("source", Text, nullable=False),
    Column("category", Text, nullable=False),
    Column("indicator", Text),
    Column("section", Text, nullable=False),
    Column("status", Text),
    # NULL for planned indicators, model features and concept notes; a foreign key accepts NULL
    Column("indicator_version", Text, ForeignKey("indicator_versions.indicator_version")),
    Column("text", Text, nullable=False),
    Column("content_hash", Text, nullable=False),
    Column("embedding_model", Text, nullable=False),
    Column("embedding", Vector(EMBEDDING_DIMENSION), nullable=False),
    Column("updated_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    # Postgres computes the lexemes whenever a row is written; the column cannot be set
    Column(
        "search_vector",
        TSVECTOR,
        Computed(f"to_tsvector('{TEXT_SEARCH_CONFIG}', {SEARCH_DOCUMENT})", persisted=True),
        nullable=False,
    ),
    Index("kb_chunks_search_vector_idx", "search_vector", postgresql_using="gin"),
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