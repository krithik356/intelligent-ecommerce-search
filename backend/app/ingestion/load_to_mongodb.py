"""
STEP 5 - Load the cleaned products into MongoDB (our source of truth).

Input : datasets/processed/products.json  (1497 products from Step 4)
Output: MongoDB  ->  database "ecommerce_search", collection "products"

What this script does:
  1. Upserts every product (insert if new, replace if it already exists).
  2. Creates indexes on the fields we filter and sort by.
  3. Runs a few test queries so you can SEE retrieval working.

Run from backend/:
    python -m app.ingestion.load_to_mongodb
"""
import json
from datetime import datetime, timezone

from pymongo import ASCENDING, ReplaceOne

from app.config import PROCESSED_DATA_DIR
from app.database.mongodb import get_products_collection

INPUT_FILE = PROCESSED_DATA_DIR / "products.json"


def load_products(collection, products):
    """Upsert products in ONE round-trip using bulk_write.

    Why upsert (ReplaceOne + upsert=True) instead of insert_many?
      insert_many fails or creates duplicates if you run the script twice.
      Upsert keyed on product_id is IDEMPOTENT: run it 1 or 100 times and
      you always end up with exactly 1497 products. That makes re-running
      the pipeline after fixing a cleaning bug completely safe.

    Why bulk_write instead of a loop of replace_one calls?
      A loop = 1497 separate network trips to MongoDB.
      bulk_write sends them together, which is much faster.
    """
    now = datetime.now(timezone.utc)
    operations = []
    for product in products:
        doc = dict(product)
        doc["updated_at"] = now   # when this record was last refreshed
        operations.append(
            ReplaceOne({"product_id": doc["product_id"]}, doc, upsert=True)
        )
    result = collection.bulk_write(operations)
    print(f"Inserted: {result.upserted_count} | Updated: {result.modified_count} "
          f"| Unchanged: {result.matched_count - result.modified_count}")


def create_indexes(collection):
    """Indexes = a sorted lookup table MongoDB keeps beside the data.

    Without an index, a filter like price_inr <= 100000 makes MongoDB read
    EVERY document (a "collection scan"). With 1,497 products that's fine;
    with 1,000,000 it's slow. Indexes let MongoDB jump straight to matches.
    We create them now so the habit is in place before the data grows.
    """
    # unique=True: MongoDB itself refuses two products with the same ID.
    collection.create_index([("product_id", ASCENDING)], unique=True)

    # Compound index: most searches filter by category first, then by price.
    # One index on (category, price_inr) serves "laptops under X" efficiently.
    collection.create_index([("category", ASCENDING), ("price_inr", ASCENDING)])

    # Single-field indexes for other common hard filters.
    collection.create_index([("brand", ASCENDING)])
    collection.create_index([("specs.ram_gb", ASCENDING)])   # dot notation = nested field
    collection.create_index([("specs.dedicated_gpu", ASCENDING)])

    print("Indexes:", sorted(collection.index_information().keys()))


def show(title, cursor):
    print(f"\n--- {title} ---")
    for p in cursor:
        specs = p.get("specs", {})
        extra = ""
        if specs:
            extra = f" | {specs['ram_gb']}GB RAM | {specs['gpu']}"
        print(f"  {p['product_id']:>7}  Rs {p['price_inr']:>8,}  {p['title']}{extra}")


def test_queries(collection):
    """Exact, structured retrieval - the 'metadata filtering' part of search.

    These queries use MongoDB operators:
      $lte = less than or equal,  $gte = greater than or equal
    A projection ({"field": 1}) returns only the fields we need, not whole documents.
    """
    print(f"\nTotal products in MongoDB: {collection.count_documents({})}")
    print(f"Laptops: {collection.count_documents({'category': 'laptop'})}")

    fields = {"_id": 0, "product_id": 1, "title": 1, "price_inr": 1,
              "specs.ram_gb": 1, "specs.gpu": 1}

    # 1. Fetch one product by ID: exactly what search will do AFTER ChromaDB
    #    returns matching IDs (Step 8).
    show("Lookup by product_id = kg-1",
         collection.find({"product_id": "kg-1"}, fields))

    # 2. Hard filters: laptop, 16GB+ RAM, dedicated GPU, under Rs 1.5 lakh,
    #    cheapest first.
    query = {
        "category": "laptop",
        "price_inr": {"$lte": 150000},
        "specs.ram_gb": {"$gte": 16},
        "specs.dedicated_gpu": True,
    }
    print(f"\nLaptops with 16GB+ RAM, dedicated GPU, under Rs 1,50,000: "
          f"{collection.count_documents(query)}")
    show("Cheapest 5 of them",
         collection.find(query, fields).sort("price_inr", ASCENDING).limit(5))

    # 3. Brand filter on a DummyJSON category
    show("Smartphones under Rs 50,000",
         collection.find({"category": "smartphone", "price_inr": {"$lte": 50000}},
                         fields).sort("price_inr", ASCENDING).limit(5))

    # 4. The blueprint's example query: shows the zero-result case.
    zero = collection.count_documents({"category": "laptop",
                                       "price_inr": {"$lte": 80000},
                                       "specs.ram_gb": {"$gte": 16}})
    print(f"\nLaptops with 16GB+ RAM under Rs 80,000: {zero}  "
          f"(we'll handle zero results with constraint relaxation in Phase 2)")

    # 5. explain(): proof that MongoDB USED our index instead of scanning everything
    plan = collection.find(query).explain()["queryPlanner"]["winningPlan"]
    print("\nQuery plan stage:", _plan_stages(plan))


def _plan_stages(plan):
    """Walk the nested plan and list stages, e.g. FETCH -> IXSCAN (index scan)."""
    stages = []
    while plan:
        stage = plan.get("stage")
        if stage:
            name = stage
            if stage == "IXSCAN":
                name += f" (index: {plan.get('indexName')})"
            stages.append(name)
        plan = plan.get("inputStage") or (plan.get("inputStages") or [None])[0]
    return " -> ".join(stages)


def main():
    with open(INPUT_FILE, encoding="utf-8") as f:
        products = json.load(f)
    print(f"Read {len(products)} products from {INPUT_FILE.name}")

    collection = get_products_collection()
    load_products(collection, products)
    create_indexes(collection)
    test_queries(collection)


if __name__ == "__main__":
    main()
