"""
STEP 3 - Fetch raw product data.

What this script does:
  1. Downloads ALL products from the DummyJSON API  -> datasets/raw/dummyjson_products.json
  2. Checks the Kaggle laptop CSV is present        -> datasets/raw/laptop_price.csv
  3. Prints a quick summary of both, so we SEE the data before cleaning it.

Why we save raw data to disk instead of using it directly:
  - The API could change or go down; a local copy makes our pipeline repeatable.
  - We never edit raw files. Cleaning (Step 4) reads raw/ and writes processed/.
    If cleaning has a bug, we fix it and re-run, without downloading again.

Run from the backend/ folder:
    python -m app.ingestion.fetch_products
"""
import json

import pandas as pd   # reads the CSV into a table (DataFrame) so we can inspect it
import requests       # makes the HTTP GET request to the DummyJSON API

from app.config import RAW_DATA_DIR

DUMMYJSON_URL = "https://dummyjson.com/products"
DUMMYJSON_FILE = RAW_DATA_DIR / "dummyjson_products.json"
# The original Kaggle download is usually "laptop_price.csv"; accept either name.
KAGGLE_CANDIDATES = ["laptop_price.csv", "laptop_data.csv"]


def fetch_dummyjson():
    """Download every DummyJSON product in one request.

    The API returns 30 products by default (pagination).
    limit=0 tells DummyJSON to return ALL products at once.
    """
    print("Fetching products from DummyJSON...")
    response = requests.get(DUMMYJSON_URL, params={"limit": 0}, timeout=30)

    # Stop with a clear error if the server answered 404/500 etc.,
    # instead of silently saving an error page as "data".
    response.raise_for_status()

    data = response.json()
    products = data["products"]
    print(f"  API reports total={data['total']}, received {len(products)} products")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DUMMYJSON_FILE, "w", encoding="utf-8") as f:
        json.dump(products, f, indent=2, ensure_ascii=False)
    print(f"  Saved to {DUMMYJSON_FILE}")

    # Quick look: how many products per category?
    counts = pd.Series([p["category"] for p in products]).value_counts()
    print("\n  Products per category:")
    print(counts.to_string())
    return products


def find_kaggle_file():
    for name in KAGGLE_CANDIDATES:
        path = RAW_DATA_DIR / name
        if path.exists():
            return path
    return None


def read_csv_any_encoding(path):
    """This Kaggle file is often saved in Latin-1, not UTF-8.
    Characters like special quotes then crash pd.read_csv with UnicodeDecodeError,
    so we try UTF-8 first and fall back to Latin-1."""
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        print("  (UTF-8 failed, reading as Latin-1)")
        return pd.read_csv(path, encoding="latin-1")


def inspect_kaggle():
    """Check the Kaggle CSV exists and show what its columns look like."""
    path = find_kaggle_file()
    if path is None:
        print(f"\nKaggle file NOT found in {RAW_DATA_DIR}")
        print("  Expected one of:", KAGGLE_CANDIDATES)
        return None

    df = read_csv_any_encoding(path)
    print(f"\nKaggle laptops ({path.name}): {len(df)} rows, {len(df.columns)} columns")
    print("  Columns:", list(df.columns))
    print("\n  First 3 rows (notice the messy text we must clean in Step 4):")
    print(df.head(3).to_string())
    return df


if __name__ == "__main__":
    fetch_dummyjson()
    inspect_kaggle()
