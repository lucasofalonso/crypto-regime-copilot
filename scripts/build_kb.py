from crypto_regime_copilot.db.engine import get_engine
from crypto_regime_copilot.db.load import (
    prune_kb_chunks,
    register_indicator_version,
    upsert_kb_chunks,
)
from crypto_regime_copilot.db.schema import create_tables
from crypto_regime_copilot.kb.embeddings import embed_chunks, get_embedder
from crypto_regime_copilot.kb.notes import load_chunks


def main() -> None:
    # Read, split and embed every note before writing, so a malformed note
    # leaves the database unchanged
    chunks = load_chunks()
    records = embed_chunks(chunks, get_embedder())

    engine = get_engine()
    create_tables(engine)

    # One transaction: the indicator version the chunks reference, the new
    # and changed chunks, and the removal of chunks that no longer exist
    with engine.begin() as connection:
        register_indicator_version(connection)
        inserted, updated = upsert_kb_chunks(connection, records)
        removed = prune_kb_chunks(connection, [record["chunk_id"] for record in records])

    unchanged = len(records) - inserted - updated

    print(
        f"Knowledge base: {len(records)} chunks ({inserted} inserted, {updated} updated, "
        f"{unchanged} unchanged), {removed} removed"
    )


if __name__ == "__main__":
    main()
