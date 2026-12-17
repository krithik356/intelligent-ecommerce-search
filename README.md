# Intelligent E-commerce Search Engine

A hybrid retrieval + RAG product search engine, built step by step as a GenAI learning project.

**Status:** Phase 1 (data pipeline) complete - 1,497 products in MongoDB, embedded in ChromaDB.

## Architecture (so far)
- **MongoDB**: source of truth for product facts (price, specs, stock)
- **ChromaDB**: vector index of product meaning (`BAAI/bge-small-en-v1.5`, 384-d, cosine)
- Both linked by `product_id` (`dj-*` = DummyJSON, `kg-*` = Kaggle laptops)

## Data sources
- [DummyJSON](https://dummyjson.com/products): 194 products, 24 categories
- [Kaggle "Laptop Price"](https://www.kaggle.com/datasets/muhammetvarl/laptop-price): 1,303 laptops (download manually into `datasets/raw/`)

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env
brew services start mongodb-community
```

## Rebuild the pipeline (run from `backend/`)
```bash
python -m app.ingestion.fetch_products        # Step 3: raw data
python -m app.ingestion.clean_data            # Step 4: clean + normalize
python -m app.ingestion.load_to_mongodb       # Step 5: MongoDB + indexes
python -m app.ingestion.prepare_documents     # Step 6: searchable text
python -m app.ingestion.generate_embeddings   # Step 7: vectors -> ChromaDB
```
