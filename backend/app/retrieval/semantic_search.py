"""
STEP 8 - Semantic search: plain-English query -> top products by MEANING.

The full flow:
  1. Query text  --(add BGE instruction, embed, normalize)-->  query vector
  2. ChromaDB: find the K product vectors closest to the query vector
        -> returns product_ids + distances (NOT trusted product facts)
  3. MongoDB: fetch the CURRENT details for those ids (source of truth)
  4. Merge, keep ChromaDB's ranking order, return results

Run from backend/:
    python -m app.retrieval.semantic_search                     (runs test queries)
    python -m app.retrieval.semantic_search "gaming laptop"     (your own query)
"""
import sys
import time
from typing import Optional

from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL, BGE_QUERY_INSTRUCTION
from app.database.mongodb import get_products_collection
from app.database.vector_store import get_product_vectors

_model = None


def get_model() -> SentenceTransformer:
    """Load the embedding model ONCE and reuse it.

    Loading takes a few seconds; encoding one query takes milliseconds.
    Reloading per search would make every search slow. Later, FastAPI will
    load it once at server startup in exactly the same way.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_query(query: str) -> list:
    """Queries get the BGE instruction prefix; documents (Step 7) did not.

    It MUST be the same model and the same normalization as Step 7,
    otherwise query vectors and product vectors live in different 'spaces'
    and the distances mean nothing.
    """
    vector = get_model().encode(BGE_QUERY_INSTRUCTION + query, normalize_embeddings=True)
    return vector.tolist()


def semantic_search(query: str, k: int = 10, where: Optional[dict] = None) -> list:
    """Return the top-k products for a query, ranked by semantic similarity.

    where: optional ChromaDB metadata filter, e.g. {"category": "laptop"}.
           Not used yet - Phase 2 (Step 10) is all about filtering.
    """
    # --- 2. Vector search in ChromaDB ---
    result = get_product_vectors().query(
        query_embeddings=[embed_query(query)],
        n_results=k,
        where=where,
        include=["distances"],     # we only need ids + distances; facts come from MongoDB
    )
    ids = result["ids"][0]
    # Our collection uses cosine distance = 1 - cosine similarity.
    similarities = [1 - d for d in result["distances"][0]]

    # --- 3. Fetch current facts from MongoDB in ONE query ---
    # $in = "product_id is any of these". One round-trip instead of k separate find() calls.
    docs = get_products_collection().find(
        {"product_id": {"$in": ids}},
        {"_id": 0, "description": 0},
    )
    by_id = {d["product_id"]: d for d in docs}

    # --- 4. Merge, keeping ChromaDB's ORDER ---
    # MongoDB's $in returns documents in ITS order (not ours), so we rebuild
    # the list in the ranking ChromaDB gave us.
    results = []
    for rank, (pid, sim) in enumerate(zip(ids, similarities), start=1):
        product = by_id.get(pid)
        if product is None:
            # In ChromaDB but deleted from MongoDB: the index is stale. Skip it.
            continue
        results.append({"rank": rank, "similarity": round(sim, 3), **product})
    return results


def print_results(query: str, results: list, seconds: float):
    print(f'\nQuery: "{query}"   ({seconds * 1000:.0f} ms)')
    print(f"{'#':>2}  {'sim':>5}  {'id':>7}  {'price':>10}  product")
    for r in results:
        specs = r.get("specs") or {}
        extra = ""
        if specs:
            gpu = "dedicated GPU" if specs["dedicated_gpu"] else "integrated GPU"
            extra = f"  [{specs['ram_gb']}GB RAM, {gpu}, {r['subcategory']}]"
        print(f"{r['rank']:>2}  {r['similarity']:.3f}  {r['product_id']:>7}  "
              f"Rs {r['price_inr']:>7,}  {r['title']}{extra}")


TEST_QUERIES = [
    "affordable laptop for programming and gaming",
    "lightweight laptop for travel",
    "Lenovo laptop with Nvidia graphics",
    "laptop with 16GB RAM under 80000",
    "budget smartphone",
    "something to keep my skin moisturized",
]


if __name__ == "__main__":
    queries = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else TEST_QUERIES

    print("Loading model...")
    get_model()   # load once BEFORE timing, so timings show search speed only

    for q in queries:
        start = time.time()
        res = semantic_search(q, k=10)
        print_results(q, res, time.time() - start)
