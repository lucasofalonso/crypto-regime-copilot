import hashlib
from typing import Any, Protocol

import numpy as np

from crypto_regime_copilot.db.schema import EMBEDDING_MODEL


class Embedder(Protocol):
    """Anything with the encode method of a SentenceTransformer model."""

    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray: ...


def get_embedder(model_name: str = EMBEDDING_MODEL) -> Embedder:
    """
    Load the sentence-transformers model used for documents and questions.

    The same model must embed both, or their vectors are not comparable.
    The model is downloaded from Hugging Face on first use and cached
    outside the repository.

    Args:
        model_name: Name of the model on Hugging Face.

    Returns:
        The loaded model.
    """
    # Imported here so that importing this module does not load PyTorch
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embedding_text(chunk: dict[str, Any]) -> str:
    """
    Build the text that is embedded for a chunk: a context header and the text.

    The header names the note and the section, which the section text alone
    often does not, so that similar sections of different notes, such as
    two "Pitfalls", get distinguishable vectors.

    Args:
        chunk: Chunk built by load_chunks, with chunk_id, section and text.

    Returns:
        The text with a header, such as "drawdown_30d — Pitfalls".
    """
    note = chunk["chunk_id"].split(":")[0]

    return f"{note} — {chunk['section']}\n\n{chunk['text']}"


def content_hash(text: str, model_name: str = EMBEDDING_MODEL) -> str:
    """
    Fingerprint what determines an embedding: the embedded text and the model.

    Args:
        text: Text that is embedded.
        model_name: Name of the model that embeds it.

    Returns:
        The SHA-256 hex digest of the model name and the text.
    """
    return hashlib.sha256(f"{model_name}\n{text}".encode("utf-8")).hexdigest()


def embed_chunks(
    chunks: list[dict[str, Any]],
    model: Embedder,
    model_name: str = EMBEDDING_MODEL,
) -> list[dict[str, Any]]:
    """
    Add the embedding and its fingerprint to each chunk.

    The vector is computed from embedding_text, while the text column keeps
    the original section text, which is what the LLM reads.

    Args:
        chunks: Chunks built by load_chunks.
        model: Model that embeds the texts, normalizing the vectors so that
            their dot product is the cosine similarity.
        model_name: Name of the model, stored with each chunk.

    Returns:
        New dictionaries with the chunk fields plus content_hash,
        embedding_model and embedding.
    """
    texts = [embedding_text(chunk) for chunk in chunks]
    vectors = model.encode(texts, normalize_embeddings=True)

    return [
        {
            **chunk,
            "content_hash": content_hash(text, model_name),
            "embedding_model": model_name,
            "embedding": vector,
        }
        for chunk, text, vector in zip(chunks, texts, vectors, strict=True)
    ]
