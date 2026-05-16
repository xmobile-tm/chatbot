"""
sync_db.py
----------
Run hourly via cron:
  0 * * * * /path/to/.venv/bin/python /path/to/sync_db.py >> /tmp/sync.log 2>&1

Pulls ONLY safe public tables from remote VM postgres (xmobile-v1 schema),
writes them to local postgres, then rebuilds ChromaDB embeddings.

== Price/variant model (bad schema, real behaviour) ==
  Product.price   → a single Prices.id  (base/default variant ID, nullable)
  Product.tags    → String[] of Prices.ids  (ALL variant IDs for this product)
  Prices.name     → variant label, e.g. "128GB", "Синий / 256GB"
  Prices.price    → display string (may be a currency code or label)
  Prices.priceInTmt → actual price in Turkmen Manat as a string

So a product like "iPhone 15" would have:
  tags = ["uuid-128gb", "uuid-256gb", "uuid-512gb"]
and each Prices row would look like:
  { id: "uuid-128gb", name: "128GB", priceInTmt: "4200" }
  { id: "uuid-256gb", name: "256GB", priceInTmt: "4800" }

We resolve all variants at chunk-build time so the SLM sees:
  "iPhone 15: 128GB — 4200 манат, 256GB — 4800 манат, 512GB — 5400 манат"

Tables synced:
  - "Product"   — id, name, description, price (variant ID), tags (variant IDs), categoryId, brandId, deletedAt
  - "Category"  — id, name, predecessorId (hierarchy), popular, deletedAt
  - "Brand"     — id, name
  - "Prices"    — id, name, price, priceInTmt

NOT synced (sensitive):
  - User, FCMToken, CartItem, GuestCartItem
  - UserOrder, UserOrderItem, InAppNotification
  - ChatSession, ChatMessage
  - ProcurementOrder/Supplier/Product/* (supplier cost intelligence)
  - DollarRate, UserVisitRecord, AppVersion
"""

import os
import psycopg2
import chromadb
import httpx
from dotenv import load_dotenv

load_dotenv()

# --- Config ---
REMOTE_DB = os.getenv("REMOTE_DB_URL")   # postgres://user:pass@vm-ip:5432/xmobile
LOCAL_DB  = os.getenv("LOCAL_DB_URL")    # postgres://user:pass@localhost:5432/xmobile_local
LLAMA_URL = "http://127.0.0.1:11434"

# Prisma generates quoted PascalCase table names in postgres.
# Value is the list of column names to copy (quoted where camelCase).
SAFE_TABLE_COLUMNS: dict[str, list[str]] = {
    '"Product"': [
        "id", "slug", "name", "description",
        "price",          # Prices.id for the default variant (nullable)
        '"cachedPrice"',  # float, kept for cheapest-product type queries
        '"categoryId"',
        '"brandId"',
        "tags",           # String[] — each element is a Prices.id (product variants)
        '"deletedAt"',
    ],
    '"Category"': [
        "id", "slug", "name",
        '"predecessorId"',
        '"sortOrder"',
        "popular",
        '"deletedAt"',
    ],
    '"Brand"': [
        "id", "name",
        '"productCount"',
    ],
    '"Prices"': [
        "id",
        "name",           # variant label e.g. "128GB", "Синий / 256GB"
        "price",          # display string (currency label or original price)
        '"priceInTmt"',   # actual price in manat — this is what we show users
    ],
}


# --- Step 1: Sync safe tables from remote to local postgres ---
def sync_tables():
    print("Syncing tables from remote DB...")
    remote = psycopg2.connect(REMOTE_DB)
    local  = psycopg2.connect(LOCAL_DB)
    rc = remote.cursor()
    lc = local.cursor()

    for table, cols in SAFE_TABLE_COLUMNS.items():
        col_list = ", ".join(cols)
        rc.execute(f"SELECT {col_list} FROM {table}")
        rows = rc.fetchall()

        local_table = table.strip('"').lower()   # "Product" -> product

        # Get column types from remote for the exact columns we're copying
        bare_cols = [c.strip('"') for c in cols]
        placeholders_for_in = ",".join(f"'{c}'" for c in bare_cols)
        rc.execute(f"""
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_name = '{table.strip('"')}'
              AND column_name = ANY(ARRAY[{placeholders_for_in}])
            ORDER BY ordinal_position
        """)
        schema = rc.fetchall()

        col_defs = []
        for col_name, data_type, nullable in schema:
            # postgres type names that need special handling
            if data_type == "ARRAY":
                data_type = "text[]"
            null_str = "NOT NULL" if col_name == "id" else ""
            col_defs.append(f'"{col_name}" {data_type} {null_str}'.strip())

        lc.execute(f'DROP TABLE IF EXISTS "{local_table}" CASCADE')
        lc.execute(f'CREATE TABLE "{local_table}" ({", ".join(col_defs)})')

        if rows:
            ph = ", ".join(["%s"] * len(cols))
            lc.executemany(f'INSERT INTO "{local_table}" VALUES ({ph})', rows)

        local.commit()
        print(f"  Synced {len(rows)} rows into {local_table}")

    rc.close()
    lc.close()
    remote.close()
    local.close()


# --- Step 2: Build category path map (resolves self-referential hierarchy) ---
def build_category_paths(lc) -> dict[str, str]:
    """
    Returns { category_id: "Электроника > Телефоны > Смартфоны" }
    Walks predecessorId chain up to the root.
    """
    lc.execute("""
        SELECT id, name, "predecessorId"
        FROM "category"
        WHERE "deletedAt" IS NULL
    """)
    rows = lc.fetchall()
    id_to_row = {row[0]: row for row in rows}

    def get_path(cat_id):
        parts = []
        visited = set()
        current = cat_id
        while current and current not in visited:
            visited.add(current)
            row = id_to_row.get(current)
            if not row:
                break
            parts.append(row[1])    # name
            current = row[2]        # predecessorId
        return " > ".join(reversed(parts))

    return {row[0]: get_path(row[0]) for row in rows}


# --- Step 3: Build Prices lookup map ---
def build_prices_map(lc) -> dict[str, dict]:
    """
    Returns { prices_id: { "name": "128GB", "priceInTmt": "4200" } }
    Used to resolve Product.price and Product.tags (both are Prices IDs).
    """
    lc.execute('SELECT id, name, "priceInTmt" FROM "prices"')
    rows = lc.fetchall()
    return {
        row[0]: {"name": row[1], "priceInTmt": row[2]}
        for row in rows
    }


# --- Step 4: Build text chunks ---
def build_chunks():
    local = psycopg2.connect(LOCAL_DB)
    lc = local.cursor()

    category_paths = build_category_paths(lc)
    prices_map     = build_prices_map(lc)

    lc.execute("""
        SELECT
            p.id,
            p.name,
            p.description,
            p.price,
            p."cachedPrice",
            p.tags,
            p."categoryId",
            b.name AS brand_name
        FROM "product" p
        LEFT JOIN "brand" b ON b.id = p."brandId"
        WHERE p."deletedAt" IS NULL
    """)
    rows = lc.fetchall()
    lc.close()
    local.close()

    chunks = []
    ids    = []

    for row in rows:
        pid, name, description, default_price_id, cached_price, tag_ids, category_id, brand_name = row

        category_path = category_paths.get(category_id, "Без категории")

        # --- Resolve variants ---
        # tags is a list of Prices IDs — each one is a spec variant with its own price.
        # We build a human-readable variants string like:
        #   "128GB — 4200 манат; 256GB — 4800 манат; 512GB — 5400 манат"
        variant_parts = []
        if tag_ids:
            for pid_variant in tag_ids:
                p = prices_map.get(pid_variant)
                if p:
                    tmt = p["priceInTmt"]
                    label = p["name"] or ""
                    if tmt and tmt != "0":
                        variant_parts.append(f"{label} — {tmt} манат" if label else f"{tmt} манат")

        # --- Fallback price if no variants resolved ---
        if not variant_parts:
            if default_price_id:
                p = prices_map.get(default_price_id)
                if p and p["priceInTmt"] and p["priceInTmt"] != "0":
                    variant_parts.append(f"{p['priceInTmt']} манат")
            if not variant_parts and cached_price and cached_price > 0:
                variant_parts.append(f"{cached_price:.0f} манат")

        price_str = "; ".join(variant_parts) if variant_parts else "цена не указана"

        text = (
            f"Товар: {name}. "
            f"Бренд: {brand_name or 'неизвестен'}. "
            f"Категория: {category_path}. "
            f"Варианты и цены: {price_str}. "
            + (f"Описание: {description}." if description else "")
        ).strip()

        chunks.append(text)
        ids.append(f"product_{pid}")

    print(f"  Built {len(chunks)} product chunks")
    return ids, chunks

# --- Step 3: Embed chunks and store in ChromaDB ---
def embed_text(text: str) -> list[float]:
    # llama-server exposes /v1/embeddings — we use nomic-embed-text loaded separately
    # OR if you run a dedicated embedding server, point here.
    # For simplicity, we call llama-server's embedding endpoint.
    resp = httpx.post(
        f"{LLAMA_URL}/v1/embeddings",
        json={"model": "nomic-embed-text", "input": text},
        timeout=30
    )
    resp.raise_for_status()
    return resp.json()["data"][0]["embedding"]

def rebuild_vectorstore(ids, chunks):
    print("Rebuilding ChromaDB vector store...")
    client = chromadb.PersistentClient(path="./chroma_db")

    # Delete and recreate the collection on each sync
    try:
        client.delete_collection("products")
    except Exception:
        pass
    collection = client.create_collection("products")

    # Embed in batches of 50 to avoid overwhelming llama-server
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch_ids    = ids[i:i+batch_size]
        batch_chunks = chunks[i:i+batch_size]
        embeddings   = [embed_text(c) for c in batch_chunks]
        collection.add(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=embeddings
        )
        print(f"  Embedded {min(i+batch_size, len(chunks))}/{len(chunks)}")

    print("  Vector store rebuilt.")

if __name__ == "__main__":
    sync_tables()
    ids, chunks = build_chunks()
    rebuild_vectorstore(ids, chunks)
    print("Sync complete.")
