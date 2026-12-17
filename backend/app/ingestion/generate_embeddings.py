"""
STEP 7 - Turn every product document into an embedding and store it in ChromaDB.

Input : datasets/processed/documents.json   (1497 documents from Step 6)
Output: chroma_db/                          (vector index saved on disk)

Pipeline:  document text --(bge-small model)--> 384 numbers --> ChromaDB
           with the SAME product_id we use in MongoDB.

Run from backend/:
    python -m app.ingestion.generate_embeddings
The FIRST run downloads the model (~130MB) from Hugging Face; later runs reuse it.
"""
import json
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import PROCESSED_DATA_DIR, EMBEDDING_MODEL
from app.database.vector_store import get_product_vectors

INPUT_FILE = PROCESSED_DATA_DIR / "documents.json"
BATCH_SIZE = 64          # documents encoded together; bigger = faster, more memory
CHROMA_BATCH = 500       # ChromaDB limits how many items one add/upsert call can take


def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        documents = json.load(f)
    print(f"Read {len(documents)} documents")

    # 1. Load the model. sentence-transformers picks the best device:
    #    'mps' = your Mac's Apple-Silicon GPU, otherwise 'cpu'.
    print(f"Loading embedding model {EMBEDDING_MODEL} ...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"  Running on device: {model.device}")
    print(f"  Vector size: {model.get_sentence_embedding_dimension()} numbers per product")

    # 2. Encode ALL documents in batches.
    #    normalize_embeddings=True scales every vector to length 1. Then the
    #    dot product of two vectors IS their cosine similarity, which is exactly
    #    what BGE was trained for and what our Chroma collection measures.
    #    Documents get NO instruction prefix; only queries do (Step 8).
    texts = [d["text"] for d in documents]
    start = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    print(f"  Encoded {len(texts)} documents in {time.time() - start:.1f}s "
          f"-> array shape {embeddings.shape}")

    # 3. Store in ChromaDB. Each item = id + vector + original text + metadata.
    #    id = product_id: the LINK back to MongoDB.
    #    upsert (like Step 5): re-running replaces vectors instead of duplicating them.
    collection = get_product_vectors()
    for i in range(0, len(documents), CHROMA_BATCH):
        batch = documents[i:i + CHROMA_BATCH]
        collection.upsert(
            ids=[d["product_id"] for d in batch],
            embeddings=embeddings[i:i + CHROMA_BATCH].tolist(),
            documents=[d["text"] for d in batch],
            metadatas=[d["metadata"] for d in batch],
        )
    print(f"Stored vectors in ChromaDB. Collection count: {collection.count()}")

    # 4. Look inside: what did we actually store for one product?
    item = collection.get(ids=["kg-618"], include=["embeddings", "metadatas"])
    vector = np.array(item["embeddings"][0])
    print(f"\nkg-618 vector: {len(vector)} numbers, first 5 = {np.round(vector[:5], 4).tolist()}")
    print(f"  Length (norm) = {np.linalg.norm(vector):.3f}  (1.000 because we normalized)")
    print(f"  Metadata = {item['metadatas'][0]}")

    # 5. Mini demo of meaning: cosine similarity between a few products.
    #    Because vectors are normalized, similarity = dot product.
    by_id = {d["product_id"]: n for n, d in enumerate(documents)}
    pairs = [("kg-618", "kg-1075", "two gaming laptops with Nvidia GPUs"),
             ("kg-618", "kg-1",    "gaming laptop vs MacBook ultrabook"),
             ("kg-618", "dj-1",    "gaming laptop vs mascara")]
    print("\nSimilarity between products (higher = closer in meaning):")
    for a, b, label in pairs:
        if a in by_id and b in by_id:
            sim = float(np.dot(embeddings[by_id[a]], embeddings[by_id[b]]))
            print(f"  {a} vs {b:<8} {sim:.3f}   ({label})")


if __name__ == "__main__":
    main()
