"""
STEP 4 - Clean and normalize both datasets into ONE product schema.

Input : datasets/raw/dummyjson_products.json   (194 products, prices in USD)
        datasets/raw/laptop_price.csv          (1303 laptops, prices in EUR)
Output: datasets/processed/products.json       (one list, one schema, prices in INR)

Why this step matters:
  Search filters need NUMBERS, not text.  "8GB" cannot be compared with >= 16,
  "128GB SSD +  1TB HDD" cannot be filtered by storage, and EUR/USD prices
  cannot be compared with a rupee budget. Cleaning turns text into typed fields.

Why pandas:
  We apply the same parsing function to 1303 rows at once with .apply(),
  and pandas handles reading the CSV, missing values, and column renames.

Run from backend/:
    python -m app.ingestion.clean_data
"""
import json
import re
from typing import Optional

import pandas as pd

from app.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, EUR_TO_INR, USD_TO_INR
from app.ingestion.fetch_products import find_kaggle_file, read_csv_any_encoding

OUTPUT_FILE = PROCESSED_DATA_DIR / "products.json"


# --------------------------------------------------------------------------
# Small parsing helpers. Each one turns ONE messy text value into clean data.
# Keeping them as separate functions means we can test each in isolation.
# --------------------------------------------------------------------------

def parse_ram_gb(text: str) -> int:
    """'16GB' -> 16"""
    return int(re.sub(r"[^\d]", "", text))


def size_to_gb(size: str) -> float:
    """'1TB' -> 1000, '1.0TB' -> 1000, '256GB' -> 256"""
    number = float(re.findall(r"[\d.]+", size)[0])
    return number * 1000 if "TB" in size else number


def parse_storage(text: str) -> dict:
    """'128GB SSD +  1TB HDD' -> {'ssd_gb': 128, 'hdd_gb': 1000, ..., 'storage_gb': 1128}

    The Memory column can contain up to two drives joined by '+'.
    We split on '+', then read the size and drive type of each part.
    """
    totals = {"ssd_gb": 0, "hdd_gb": 0, "flash_gb": 0, "hybrid_gb": 0}
    for part in text.split("+"):
        part = part.strip()
        size = size_to_gb(part.split()[0])
        if "SSD" in part:
            totals["ssd_gb"] += size
        elif "HDD" in part:
            totals["hdd_gb"] += size
        elif "Flash" in part:
            totals["flash_gb"] += size
        elif "Hybrid" in part:
            totals["hybrid_gb"] += size
    totals = {k: int(v) for k, v in totals.items()}
    totals["storage_gb"] = sum(totals.values())
    return totals


def parse_screen(text: str) -> dict:
    """'IPS Panel Full HD / Touchscreen 1920x1080' -> resolution + flags"""
    match = re.search(r"(\d+)x(\d+)", text)
    return {
        "resolution": f"{match.group(1)}x{match.group(2)}" if match else None,
        "touchscreen": "Touchscreen" in text,
        "ips_panel": "IPS" in text,
    }


def parse_gpu(gpu: str, cpu: str) -> dict:
    """Decide the GPU brand and whether it is a DEDICATED graphics card.

    Rules (checked against every AMD GPU value in the dataset):
      - Nvidia GPUs in laptops are always dedicated.
      - AMD integrated (APU) graphics are named WITHOUT a model number:
        "AMD Radeon R5", "AMD Radeon R4 Graphics", "AMD R4 Graphics".
        Anything with a model number ("R7 M440", "R9 M385", "Radeon 530",
        "RX 580", "FirePro W4190M") is a separate, dedicated chip.
        (v1 of this rule looked at the CPU brand instead and misclassified
        e.g. "R9 M385" with an AMD CPU as integrated.)
      - Intel and ARM graphics are integrated.
    'Dedicated GPU' matters for queries like "laptop for machine learning / gaming".
    """
    brand = gpu.split()[0]
    if brand == "Nvidia":
        dedicated = True
    elif brand == "AMD":
        integrated = re.fullmatch(r"AMD (Radeon )?R\d( Graphics)?", gpu)
        dedicated = not integrated
    else:
        dedicated = False
    return {"gpu": gpu, "gpu_brand": brand, "dedicated_gpu": bool(dedicated)}


def parse_cpu(text: str) -> dict:
    """'Intel Core i5 7200U 2.5GHz' -> model 'Intel Core i5 7200U', 2.5 GHz"""
    ghz = re.search(r"([\d.]+)GHz", text)
    return {
        "cpu": re.sub(r"\s*[\d.]+GHz", "", text).strip(),
        "cpu_brand": text.split()[0],
        "cpu_ghz": float(ghz.group(1)) if ghz else None,
    }


def parse_weight_kg(text: str) -> Optional[float]:
    """'1.37kg' -> 1.37  (some rows say 'kgs')"""
    match = re.search(r"[\d.]+", str(text))
    return float(match.group()) if match else None


# Known text errors in the ORIGINAL Kaggle file. The export wrote Unicode escape codes
# as literal text, e.g. "GTX 960<U+039C>". U+039C is the Greek capital Mu, which looks
# like a Latin M: the real GPU is "GTX 960M". We fix it in cleaning; raw/ stays untouched.
TEXT_FIXES = {
    "<U+039C>": "M",
}


def fix_text(value):
    if isinstance(value, str):
        for bad, good in TEXT_FIXES.items():
            value = value.replace(bad, good)
        return value.strip()
    return value


# --------------------------------------------------------------------------
# Kaggle laptops -> unified schema
# --------------------------------------------------------------------------

def clean_kaggle(df: pd.DataFrame) -> list:
    products = []
    for row in df.to_dict(orient="records"):
        row = {key: fix_text(value) for key, value in row.items()}
        specs = {"ram_gb": parse_ram_gb(row["Ram"])}
        specs.update(parse_storage(row["Memory"]))
        specs.update(parse_cpu(row["Cpu"]))
        specs.update(parse_gpu(row["Gpu"], row["Cpu"]))
        specs.update(parse_screen(row["ScreenResolution"]))
        specs["screen_inches"] = float(row["Inches"])
        specs["os"] = row["OpSys"]
        specs["weight_kg"] = parse_weight_kg(row["Weight"])

        products.append({
            # Prefix the source so IDs never collide with DummyJSON IDs
            "product_id": f"kg-{int(row['laptop_ID'])}",
            "source": "kaggle_laptop_price",
            "title": f"{row['Company']} {row['Product']}",
            "brand": row["Company"],
            "category": "laptop",
            "subcategory": row["TypeName"].lower(),   # notebook, gaming, ultrabook ...
            "price_inr": round(float(row["Price_euros"]) * EUR_TO_INR),
            "original_price": float(row["Price_euros"]),
            "original_currency": "EUR",
            # Kaggle has NO description, rating or stock. We store None rather than
            # inventing values: the LLM must never present made-up facts later.
            "description": None,
            "rating": None,
            "stock": None,
            "availability": "unknown",
            "tags": [],
            "image_url": None,
            "specs": specs,
        })
    return products


# --------------------------------------------------------------------------
# DummyJSON -> unified schema
# --------------------------------------------------------------------------

CATEGORY_MAP = {
    # Make DummyJSON's 'laptops' match Kaggle's 'laptop' so one filter finds both
    "laptops": "laptop",
    "smartphones": "smartphone",
    "tablets": "tablet",
}


def clean_dummyjson(raw: list) -> list:
    products = []
    for p in raw:
        products.append({
            "product_id": f"dj-{p['id']}",
            "source": "dummyjson",
            "title": p["title"],
            # 92 of 194 DummyJSON products have no brand field (groceries etc.)
            "brand": p.get("brand"),
            "category": CATEGORY_MAP.get(p["category"], p["category"]),
            "subcategory": None,
            "price_inr": round(p["price"] * USD_TO_INR),
            "original_price": p["price"],
            "original_currency": "USD",
            "description": p.get("description"),
            "rating": p.get("rating"),
            "stock": p.get("stock"),
            "availability": p.get("availabilityStatus", "unknown"),
            "tags": p.get("tags", []),
            "image_url": p.get("thumbnail"),
            # DummyJSON has no structured tech specs (no RAM/GPU), so specs stay empty.
            # We deliberately DROP reviewer names/emails: personal data we don't need.
            "specs": {},
        })
    return products


def main():
    # 1. Load raw files (never modified)
    with open(RAW_DATA_DIR / "dummyjson_products.json", encoding="utf-8") as f:
        dummy_raw = json.load(f)
    kaggle_path = find_kaggle_file()
    if kaggle_path is None:
        raise SystemExit("Kaggle CSV not found in datasets/raw/. Run Step 3 first.")
    kaggle_df = read_csv_any_encoding(kaggle_path)

    # 2. Clean each source into the same schema
    products = clean_dummyjson(dummy_raw) + clean_kaggle(kaggle_df)

    # 3. Sanity checks: catch cleaning bugs NOW, not during search
    ids = [p["product_id"] for p in products]
    assert len(ids) == len(set(ids)), "Duplicate product IDs!"
    assert all(p["price_inr"] > 0 for p in products), "Found a zero/negative price"
    assert "<U+" not in json.dumps(products), "Unfixed Unicode escape text remains"

    # 4. Save
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(products, f, indent=2, ensure_ascii=False)

    # 5. Report what we produced, so you can eyeball it
    df = pd.DataFrame(products)
    print(f"Saved {len(products)} products to {OUTPUT_FILE}")
    print("\nBy source:\n" + df["source"].value_counts().to_string())
    print("\nTop categories:\n" + df["category"].value_counts().head(8).to_string())
    laptops = pd.DataFrame([p["specs"] for p in products if p["source"].startswith("kaggle")])
    print("\nKaggle laptop RAM (GB) counts:\n" + laptops["ram_gb"].value_counts().sort_index().to_string())
    print(f"\nLaptops with a dedicated GPU: {laptops['dedicated_gpu'].sum()} of {len(laptops)}")
    lp = df[df["category"] == "laptop"]["price_inr"]
    print(f"Laptop price range: Rs {lp.min():,} - Rs {lp.max():,} (median Rs {int(lp.median()):,})")
    print("\nExample cleaned laptop:")
    print(json.dumps(products[len(dummy_raw)], indent=2))


if __name__ == "__main__":
    main()
