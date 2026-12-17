"""
MongoDB connection helper.

Why pymongo: Python cannot talk to MongoDB on its own. pymongo is the official
driver that sends our insert/find commands to the MongoDB server.

Why a single helper: every part of the app (ingestion, search, API) needs the
products collection. Creating the connection in ONE place means we configure it
once and reuse it everywhere.
"""
from pymongo import MongoClient
from app.config import MONGO_URI, MONGO_DB_NAME, MONGO_COLLECTION

_client = None


def get_client() -> MongoClient:
    """Return one shared MongoClient (it manages a connection pool internally)."""
    global _client
    if _client is None:
        # serverSelectionTimeoutMS: fail after 3s instead of hanging if MongoDB is down
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    return _client


def get_products_collection():
    """The 'products' collection = our source of truth for every product."""
    return get_client()[MONGO_DB_NAME][MONGO_COLLECTION]


if __name__ == "__main__":
    # Quick connection test:  python -m app.database.mongodb
    client = get_client()
    client.admin.command("ping")
    print("Connected to MongoDB at", MONGO_URI)
    print("Database:", MONGO_DB_NAME, "| Collection:", MONGO_COLLECTION)
    print("Products currently stored:", get_products_collection().count_documents({}))
