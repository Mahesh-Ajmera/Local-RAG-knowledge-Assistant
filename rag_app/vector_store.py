"""Create and access a persistent local Chroma vector database."""

import hashlib
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rag_app.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


def get_embeddings() -> HuggingFaceEmbeddings:
    """Load an open-source embedding model locally.

    The first run downloads model weights. Later runs reuse the local cache.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store() -> Chroma:
    """Connect to the persistent Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def _stable_chunk_id(doc: Document) -> str:
    """Generate a repeatable ID from source, page, chunk position and text."""
    identity = "|".join([
        str(doc.metadata.get("source", "unknown")),
        str(doc.metadata.get("page", "")),
        str(doc.metadata.get("start_index", "")),
        doc.page_content,
    ])
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def index_documents(chunks: List[Document]) -> int:
    """Embed and store chunks in Chroma. Returns the number indexed."""
    if not chunks:
        return 0

    vector_store = get_vector_store()
    ids = [_stable_chunk_id(chunk) for chunk in chunks]

    # Chroma persists the vectors on disk, so they remain available after restart.
    vector_store.add_documents(
    documents=chunks,
    ids=ids
)
    return len(chunks)


def retrieve_with_scores(question: str, top_k: int = 4):
    """Return the top-k semantically similar chunks and their distance scores."""
    vector_store = get_vector_store()
    return vector_store.similarity_search_with_score(question, k=top_k)


def collection_count() -> int:
    """Return the number of stored chunks, if the collection exists."""
    try:
        return get_vector_store()._collection.count()
    except Exception:
        return 0
