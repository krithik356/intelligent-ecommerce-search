"""
Central settings for the project.

Why this file exists:
- Every other module imports settings from HERE instead of hard-coding them.
- Values come from the .env file (loaded by python-dotenv), so secrets like
  API keys never end up in code or on GitHub.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root = intelligent-ecommerce-search/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Read key=value pairs from .env into environment variables
load_dotenv(PROJECT_ROOT / ".env")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "ecommerce_search")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "products")

# Folder paths used by the ingestion pipeline
RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "datasets" / "processed"

# ---- Currency conversion (used in Step 4 cleaning) ----
# Fixed, approximate mid-December-2026 rates. Every price in our system is stored in INR
# so filters like "under 80000" compare like with like.
# These are NOT live rates; change them here if you want different values.
EUR_TO_INR = 100.0   # Kaggle prices are in euros
USD_TO_INR = 93.0    # DummyJSON prices are in US dollars

# ---- Embeddings + vector store (Step 7 onwards) ----
# bge-small-en-v1.5: 384-dimensional vectors, ~130MB, runs locally on your Mac. Free, no API key.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models were trained with this instruction in front of SEARCH QUERIES (not documents).
# It slightly improves retrieval when a short query is matched against longer passages.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

CHROMA_DIR = PROJECT_ROOT / "chroma_db"      # ChromaDB saves its files here (git-ignored)
CHROMA_COLLECTION = "products"
