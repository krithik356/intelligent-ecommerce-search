"""
ChromaDB connection helper.

Why ChromaDB: MongoDB can match exact values, but it cannot answer
"which products are CLOSEST IN MEANING to this query?". A vector database
stores embeddings and uses an index (HNSW) to find the nearest vectors fast,
without comparing the query against every single product.

Why PersistentClient: it saves the index to disk (chroma_db/), so we embed
the products ONCE and every later search just loads the saved index.
"""
import chromadb

from app.config import CHROMA_DIR, CHROMA_COLLECTION

_client = None


def get_chroma_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_product_vectors():
    """The 'products' vector collection, using COSINE distance.

    Why cosine: it compares the DIRECTION of two vectors (their meaning),
    not their length. Chroma reports distance = 1 - cosine similarity,
    so a smaller distance = more similar.

    embedding_function=None: we create the embeddings ourselves with
    sentence-transformers, so Chroma must NOT run its own default model.
    """
    client = get_chroma_client()
    try:
        # Newer ChromaDB (1.x) style
        return client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
    except TypeError:
        # Older ChromaDB style
        return client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
