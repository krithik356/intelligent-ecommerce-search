"""
STEP 6 - Turn each product into ONE searchable text document.

Input : MongoDB products collection (source of truth, loaded in Step 5)
Output: datasets/processed/documents.json
        [{ "product_id": ..., "text": ..., "metadata": {...} }, ...]

Why this step exists:
  An embedding model only understands TEXT. A product in MongoDB is a nested
  dict ({"specs": {"ram_gb": 16, ...}}). We must write it out as natural
  sentences so the model can capture what the product IS.

Three rules we follow (each is explained where it's applied):
  1. Put in what describes the product: title, brand, type, description, specs.
  2. Leave OUT price, stock and rating. Those are exact values that change,
     and they are handled by MongoDB filters, not by meaning.
  3. Only write FACTS. We turn specs into plain words ("dedicated Nvidia
     graphics card"), but never add opinions like "great for machine learning".

Run from backend/:
    python -m app.ingestion.prepare_documents
"""
import json

from app.config import PROCESSED_DATA_DIR
from app.database.mongodb import get_products_collection

OUTPUT_FILE = PROCESSED_DATA_DIR / "documents.json"


def describe_storage(s: dict) -> str:
    """{'ssd_gb': 256, 'hdd_gb': 1000} -> '256GB SSD and 1TB HDD storage'"""
    def size(gb):
        return f"{gb // 1000}TB" if gb >= 1000 and gb % 1000 == 0 else f"{gb}GB"

    parts = []
    for key, label in [("ssd_gb", "SSD"), ("hdd_gb", "HDD"),
                       ("flash_gb", "flash"), ("hybrid_gb", "hybrid drive")]:
        if s.get(key):
            parts.append(f"{size(s[key])} {label}")
    return " and ".join(parts) + " storage" if parts else ""


def laptop_text(p: dict) -> str:
    """Kaggle laptops have NO description, so we write one from the specs.

    Why words instead of 'ram_gb: 16'?
      Embedding models were trained on human sentences. "16GB RAM" and
      "dedicated Nvidia GeForce GTX 1050 graphics card" sit close to how a
      customer writes a query; "dedicated_gpu: true" does not.
    """
    s = p["specs"]
    lines = [
        f"{p['title']}.",
        f"{p['subcategory'].capitalize()} laptop by {p['brand']}.",
        f"Processor: {s['cpu']}"
        + (f" at {s['cpu_ghz']}GHz." if s.get("cpu_ghz") else "."),
        f"Memory: {s['ram_gb']}GB RAM.",
        f"Storage: {describe_storage(s)}.",
    ]
    # Turn the boolean into a clear phrase - in BOTH directions.
    # "integrated graphics" matters too: it tells the model this is NOT a gaming GPU.
    if s["dedicated_gpu"]:
        lines.append(f"Graphics: dedicated {s['gpu']} graphics card.")
    else:
        lines.append(f"Graphics: integrated {s['gpu']}.")

    screen = f"Display: {s['screen_inches']} inch"
    if s.get("resolution"):
        screen += f", {s['resolution']} resolution"
    if s.get("ips_panel"):
        screen += ", IPS panel"
    if s.get("touchscreen"):
        screen += ", touchscreen"
    lines.append(screen + ".")

    lines.append(f"Operating system: {s['os']}.")
    if s.get("weight_kg"):
        lines.append(f"Weight: {s['weight_kg']} kg.")
    return "\n".join(lines)


def general_text(p: dict) -> str:
    """DummyJSON products already have a written description and tags."""
    lines = [f"{p['title']}."]
    category = p["category"].replace("-", " ")
    lines.append(f"Category: {category}." + (f" Brand: {p['brand']}." if p.get("brand") else ""))
    if p.get("description"):
        lines.append(p["description"])
    if p.get("tags"):
        lines.append("Tags: " + ", ".join(p["tags"]) + ".")
    return "\n".join(lines)


def build_document(p: dict) -> dict:
    """One product -> {product_id, text, metadata}.

    text     : what gets EMBEDDED (meaning).
    metadata : small exact fields stored next to the vector in ChromaDB (Step 7),
               so semantic search can pre-filter by category or price if needed.
               ChromaDB metadata only accepts str/int/float/bool (no None, no
               nested dicts), so we keep only fields that have a value.
    """
    text = laptop_text(p) if p["category"] == "laptop" and p.get("specs") else general_text(p)

    metadata = {
        "category": p["category"],
        "brand": p.get("brand"),
        "price_inr": p["price_inr"],
        "source": p["source"],
    }
    if p.get("specs"):
        metadata["ram_gb"] = p["specs"]["ram_gb"]
        metadata["dedicated_gpu"] = p["specs"]["dedicated_gpu"]
    metadata = {k: v for k, v in metadata.items() if v is not None}

    return {"product_id": p["product_id"], "text": text, "metadata": metadata}


def main():
    # Read from MongoDB, NOT from products.json: MongoDB is the source of truth.
    # If a product was corrected in the database, the search index follows it.
    collection = get_products_collection()
    products = list(collection.find({}, {"_id": 0}))
    print(f"Read {len(products)} products from MongoDB")

    documents = [build_document(p) for p in products]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(documents)} documents to {OUTPUT_FILE}")

    # Length check: bge-small-en-v1.5 reads at most 512 tokens (~350-400 words).
    # Anything longer is silently cut off, so we confirm our documents fit.
    words = [len(d["text"].split()) for d in documents]
    print(f"Words per document: min {min(words)}, avg {sum(words) // len(words)}, max {max(words)}")

    by_id = {d["product_id"]: d for d in documents}
    for example_id in ["kg-618", "dj-1"]:
        if example_id in by_id:
            d = by_id[example_id]
            print(f"\n--- Document for {example_id} ---\n{d['text']}\nmetadata: {d['metadata']}")


if __name__ == "__main__":
    main()
