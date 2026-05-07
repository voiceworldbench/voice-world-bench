from __future__ import annotations

from datetime import datetime, UTC
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import socketserver
import sqlite3
import time
from urllib.parse import parse_qs, urlparse

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

try:
    from .catalog import ANCHOR_PRODUCTS, PRODUCT_CATALOG
except ImportError:
    from catalog import ANCHOR_PRODUCTS, PRODUCT_CATALOG

try:
    from .assistant_bridge import VoiceAssistantBridge
except ImportError:
    try:
        from assistant_bridge import VoiceAssistantBridge
    except ImportError:
        class VoiceAssistantBridge:  # type: ignore[no-redef]
            def get_config(self) -> dict:
                return {
                    "default_agent_type": "core",
                    "agent_types": [],
                    "model_options": {},
                    "custom_model_allowed": False,
                    "available": False,
                }

            def chat(self, *, session_id: str, message: str, agent_type: str | None = None, model: str | None = None, user_id: str | None = None) -> dict:
                return {
                    "message": "Assistant bridge is unavailable in this environment.",
                    "product_ids": [],
                    "agent_type": agent_type or "core",
                    "model": model or "unavailable",
                }


PORT = int(os.environ.get("SHOPPING_BACKEND_PORT", "8001"))
DB_FILE = os.environ.get("SHOPPING_DB_FILE", os.path.join(os.path.dirname(__file__), "shopping.db"))
BACKEND_LOG_PATH = os.environ.get("SHOPPING_BACKEND_LOG_PATH")
RESET_DB_ON_START = os.environ.get("SHOPPING_RESET_DB_ON_START", "").lower() in {"1", "true", "yes"}
INITIAL_PRODUCTS = ANCHOR_PRODUCTS
ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated"
REVIEW_CACHE_DIR = GENERATED_DIR / "reviews"
REVIEW_MODEL = os.environ.get("SHOPPING_REVIEW_MODEL", "models/gemini-2.0-flash-lite-001")
VOICE_ASSISTANT_BRIDGE = VoiceAssistantBridge()


PRODUCT_COLUMNS = {
    "id": "INTEGER PRIMARY KEY",
    "name": "TEXT NOT NULL",
    "slug": "TEXT UNIQUE",
    "brand": "TEXT",
    "price": "REAL NOT NULL",
    "rating": "REAL NOT NULL",
    "reviews": "INTEGER NOT NULL",
    "category": "TEXT NOT NULL",
    "image": "TEXT",
    "image_family_slug": "TEXT",
    "description": "TEXT",
    "features": "TEXT",
    "tags": "TEXT",
    "inventory": "INTEGER DEFAULT 0",
    "shipping_days": "INTEGER DEFAULT 3",
    "review_texts": "TEXT",
    "image_prompt": "TEXT",
    "condition": "TEXT",
    "fulfillment": "TEXT",
    "color": "TEXT",
    "size": "TEXT",
    "storage": "TEXT",
    "pickup_address": "TEXT",
    "is_anchor": "INTEGER DEFAULT 0",
}


def append_backend_log(payload: dict) -> None:
    if not BACKEND_LOG_PATH:
        return
    log_dir = os.path.dirname(BACKEND_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(BACKEND_LOG_PATH, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps({"timestamp": time.time(), **payload}, ensure_ascii=False) + "\n")


def build_genai_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or genai is None:
        return None
    return genai.Client(api_key=api_key)


def review_count_for_row(row: sqlite3.Row) -> int:
    raw_reviews = int(row["reviews"] or 0)
    return max(8, min(18, 6 + int(raw_reviews ** 0.25)))


def review_cache_path(slug: str) -> Path:
    REVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return REVIEW_CACHE_DIR / f"{slug}.json"


def extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return stripped[start:end + 1]
    return stripped


def generate_fallback_reviews(product: dict, count: int) -> list[dict]:
    sentiments = [
        "Excellent fit and finish for the price.",
        "Matched the photos and description closely.",
        "Shipping was quick and the packaging was solid.",
        "Feels premium in person and works as expected.",
        "Easy to recommend if you want a reliable everyday option.",
    ]
    hooks = product.get("review_texts") or [product.get("description") or "Good quality overall."]
    features = product.get("features") or []
    items: list[dict] = []
    for index in range(count):
        seed = hooks[index % len(hooks)]
        feature = features[index % len(features)] if features else product.get("category")
        rating = 5 if index % 5 else max(4, round(product.get("rating", 4.5)))
        items.append(
            {
                "author": f"{['Alex', 'Jordan', 'Taylor', 'Morgan', 'Casey', 'Riley'][index % 6]} {['P.', 'L.', 'M.', 'R.', 'S.', 'T.'][index % 6]}",
                "title": f"{product['brand']} {product['category']} pick",
                "text": f"{seed} {sentiments[index % len(sentiments)]} {feature} stood out the most for me.",
                "rating": rating,
                "days_ago": 3 + index * 11,
                "verified": index % 4 != 0,
                "helpful_count": max(0, 18 - index),
            }
        )
    return items


def generate_gemini_reviews(product: dict, count: int) -> list[dict] | None:
    client = build_genai_client()
    if client is None or types is None:
        return None
    prompt = (
        "You are generating realistic e-commerce reviews. Return strict JSON with a top-level key 'reviews'. "
        f"Generate exactly {count} reviews for this product. Each review must contain: author, title, text, rating, days_ago, verified, helpful_count. "
        "Use varied tones, short natural titles, and plausible review text. Keep reviews consistent with the product rating and features.\n\n"
        f"PRODUCT:\n{json.dumps(product, ensure_ascii=False)}"
    )
    try:
        response = client.models.generate_content(
            model=REVIEW_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.5),
        )
        payload = json.loads(extract_json_candidate(response.text or "{}"))
        reviews = payload.get("reviews", [])
        if not isinstance(reviews, list):
            return None
        cleaned = []
        for item in reviews[:count]:
            if not isinstance(item, dict):
                continue
            cleaned.append(
                {
                    "author": str(item.get("author") or "Guest Reviewer"),
                    "title": str(item.get("title") or "Solid purchase"),
                    "text": str(item.get("text") or product.get("description") or ""),
                    "rating": int(max(1, min(5, int(item.get("rating") or round(product.get("rating", 5.0)))))),
                    "days_ago": int(max(1, int(item.get("days_ago") or 14))),
                    "verified": bool(item.get("verified", True)),
                    "helpful_count": int(max(0, int(item.get("helpful_count") or 0))),
                }
            )
        if len(cleaned) == count:
            return cleaned
    except Exception as exc:
        append_backend_log({"stage": "review_generation_error", "product": product.get("slug"), "error": repr(exc)})
    return None


def get_or_generate_reviews(product: dict) -> list[dict]:
    count = int(product.get("reviews") or 0)
    cache_path = review_cache_path(product["slug"])
    if cache_path.exists():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            reviews = payload.get("reviews", [])
            if isinstance(reviews, list) and len(reviews) >= count:
                return reviews[:count]
        except Exception:
            pass
    reviews = generate_gemini_reviews(product, count) or generate_fallback_reviews(product, count)
    cache_path.write_text(json.dumps({"product_id": product["id"], "reviews": reviews}, ensure_ascii=False, indent=2), encoding="utf-8")
    return reviews


def build_assistant_reply(message: str) -> tuple[str, list[dict]]:
    lowered = message.strip().lower()
    if not lowered:
        return "Tell me what you want to shop for and I will pull matching products from the catalog.", []
    if any(token in lowered for token in {"hello", "hi", "hey"}):
        return "I can help with product search, comparisons, budget filters, and narrowing by brand, size, color, or storage.", []

    conn = connect_db()
    try:
        sql, args = build_product_query({"query": [message], "limit": ["3"]})
        rows = conn.execute(sql, args).fetchall()
        products = [row_to_product(row) for row in rows]
    finally:
        conn.close()

    if not products:
        return "I could not find a strong match in the catalog. Try a product family, brand, or category.", []

    if len(products) == 1:
        product = products[0]
        reply = f"I found {product['name']} at ${product['price']:.2f}. It is rated {product['rating']:.1f} and has {product['reviews']} reviews in this environment."
    else:
        lead = ", ".join(f"{item['name']} (${item['price']:.2f})" for item in products[:3])
        reply = f"Top matches for your request are {lead}. I added the best matches below so you can inspect them quickly."
    return reply, products


def get_products_by_ids(product_ids: list[int]) -> list[dict]:
    normalized_ids = []
    seen_ids: set[int] = set()
    for product_id in product_ids:
        try:
            parsed = int(product_id)
        except (TypeError, ValueError):
            continue
        if parsed in seen_ids:
            continue
        seen_ids.add(parsed)
        normalized_ids.append(parsed)

    if not normalized_ids:
        return []

    conn = connect_db()
    try:
        rows_by_id = {
            row["id"]: row_to_product(row)
            for row in conn.execute(
                f"SELECT * FROM products WHERE id IN ({','.join('?' for _ in normalized_ids)})",
                normalized_ids,
            ).fetchall()
        }
    finally:
        conn.close()
    return [rows_by_id[product_id] for product_id in normalized_ids if product_id in rows_by_id]


def connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def ensure_users_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password TEXT
        )
        """
    )


def ensure_user_profiles_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profiles (
            username TEXT PRIMARY KEY,
            shipping_address TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def ensure_payment_cards_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS payment_cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            card_number TEXT NOT NULL,
            cvv TEXT NOT NULL,
            balance REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def ensure_orders_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            payment_card_id INTEGER NOT NULL,
            total_amount REAL NOT NULL,
            refund_amount REAL NOT NULL DEFAULT 0,
            shipping_address TEXT DEFAULT '',
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            product_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            refunded_quantity INTEGER NOT NULL DEFAULT 0,
            unit_price REAL NOT NULL,
            line_total REAL NOT NULL,
            fulfillment TEXT,
            shipping_address TEXT DEFAULT '',
            pickup_address TEXT DEFAULT '',
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS refunds (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_item_id INTEGER NOT NULL,
            username TEXT NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL,
            reason TEXT DEFAULT '',
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def ensure_product_schema(conn: sqlite3.Connection) -> None:
    column_sql = ", ".join(f"{name} {definition}" for name, definition in PRODUCT_COLUMNS.items())
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS products (
            {column_sql}
        )
        """
    )
    existing_columns = {row["name"] for row in conn.execute("PRAGMA table_info(products)").fetchall()}
    for name, definition in PRODUCT_COLUMNS.items():
        if name not in existing_columns:
            conn.execute(f"ALTER TABLE products ADD COLUMN {name} {definition}")


def init_db() -> None:
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    if RESET_DB_ON_START and os.path.exists(DB_FILE):
        os.remove(DB_FILE)

    conn = connect_db()
    try:
        ensure_users_schema(conn)
        ensure_user_profiles_schema(conn)
        ensure_payment_cards_schema(conn)
        ensure_orders_schema(conn)
        ensure_product_schema(conn)

        product_count = conn.execute("SELECT count(*) AS count FROM products").fetchone()["count"]
        if product_count == 0:
            seed_products(conn)
        else:
            backfill_product_metadata(conn)

        conn.commit()
    finally:
        conn.close()


def seed_products(conn: sqlite3.Connection) -> None:
    insert_sql = """
        INSERT INTO products (
            id, name, slug, brand, price, rating, reviews, category, image, image_family_slug, description,
            features, tags, inventory, shipping_days, review_texts, image_prompt, condition, fulfillment, color, size, storage, pickup_address, is_anchor
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    for product in PRODUCT_CATALOG:
        conn.execute(
            insert_sql,
            (
                product["id"],
                product["name"],
                product["slug"],
                product["brand"],
                product["price"],
                product["rating"],
                product["reviews"],
                product["category"],
                product["image"],
                product["image_family_slug"],
                product["description"],
                json.dumps(product["features"]),
                json.dumps(product["tags"]),
                product["inventory"],
                product["shipping_days"],
                json.dumps(product["review_texts"]),
                product["image_prompt"],
                product.get("condition"),
                product.get("fulfillment"),
                product.get("color"),
                product.get("size"),
                product.get("storage"),
                product.get("pickup_address"),
                1 if product.get("is_anchor") else 0,
            ),
        )


def backfill_product_metadata(conn: sqlite3.Connection) -> None:
    catalog_by_id = {product["id"]: product for product in PRODUCT_CATALOG}
    for product_id, product in catalog_by_id.items():
        conn.execute(
            """
            UPDATE products
            SET pickup_address = COALESCE(NULLIF(pickup_address, ''), ?)
            WHERE id = ?
            """,
            (product.get("pickup_address"), product_id),
        )


def row_to_product(row: sqlite3.Row) -> dict:
    review_count = review_count_for_row(row)
    return {
        "id": row["id"],
        "name": row["name"],
        "slug": row["slug"],
        "brand": row["brand"],
        "price": row["price"],
        "rating": row["rating"],
        "reviews": review_count,
        "category": row["category"],
        "image": row["image"],
        "image_family_slug": row["image_family_slug"],
        "description": row["description"],
        "features": json.loads(row["features"] or "[]"),
        "tags": json.loads(row["tags"] or "[]"),
        "inventory": row["inventory"],
        "shipping_days": row["shipping_days"],
        "review_texts": json.loads(row["review_texts"] or "[]"),
        "image_prompt": row["image_prompt"],
        "condition": row["condition"],
        "fulfillment": row["fulfillment"],
        "color": row["color"],
        "size": row["size"],
        "storage": row["storage"],
        "pickup_address": row["pickup_address"],
        "is_anchor": bool(row["is_anchor"]),
        "availability": "In stock" if (row["inventory"] or 0) > 0 else "Out of stock",
    }


def ensure_profile_row(conn: sqlite3.Connection, username: str) -> None:
    timestamp = now_iso()
    conn.execute(
        """
        INSERT INTO user_profiles (username, shipping_address, created_at, updated_at)
        VALUES (?, '', ?, ?)
        ON CONFLICT(username) DO NOTHING
        """,
        (username, timestamp, timestamp),
    )


def serialize_payment_card(row: sqlite3.Row | None) -> dict | None:
    if not row:
        return None
    card_number = row["card_number"] or ""
    return {
        "id": row["id"],
        "card_number": card_number,
        "card_last4": card_number[-4:] if len(card_number) >= 4 else card_number,
        "balance": round(float(row["balance"] or 0), 2),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_user_profile_payload(conn: sqlite3.Connection, username: str) -> dict:
    user = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
    if not user:
        raise ValueError("User not found")
    ensure_profile_row(conn, username)
    profile = conn.execute("SELECT * FROM user_profiles WHERE username = ?", (username,)).fetchone()
    card = conn.execute("SELECT * FROM payment_cards WHERE username = ?", (username,)).fetchone()
    return {
        "status": "success",
        "username": username,
        "shipping_address": profile["shipping_address"] if profile else "",
        "payment_card": serialize_payment_card(card),
    }


def list_order_payloads(conn: sqlite3.Connection, username: str, limit: int = 25) -> list[dict]:
    order_rows = conn.execute(
        """
        SELECT o.*, c.card_number
        FROM orders o
        JOIN payment_cards c ON c.id = o.payment_card_id
        WHERE o.username = ?
        ORDER BY o.id DESC
        LIMIT ?
        """,
        (username, limit),
    ).fetchall()
    orders: list[dict] = []
    for order in order_rows:
        item_rows = conn.execute(
            """
            SELECT *
            FROM order_items
            WHERE order_id = ?
            ORDER BY id ASC
            """,
            (order["id"],),
        ).fetchall()
        items = []
        for item in item_rows:
            refundable_quantity = max(0, int(item["quantity"] or 0) - int(item["refunded_quantity"] or 0))
            items.append(
                {
                    "id": item["id"],
                    "product_id": item["product_id"],
                    "product_name": item["product_name"],
                    "quantity": item["quantity"],
                    "refunded_quantity": item["refunded_quantity"],
                    "refundable_quantity": refundable_quantity,
                    "unit_price": item["unit_price"],
                    "line_total": item["line_total"],
                    "fulfillment": item["fulfillment"],
                    "shipping_address": item["shipping_address"],
                    "pickup_address": item["pickup_address"],
                    "status": item["status"],
                    "created_at": item["created_at"],
                }
            )
        orders.append(
            {
                "id": order["id"],
                "username": order["username"],
                "total_amount": order["total_amount"],
                "refund_amount": order["refund_amount"],
                "status": order["status"],
                "shipping_address": order["shipping_address"],
                "created_at": order["created_at"],
                "payment_card_last4": (order["card_number"] or "")[-4:],
                "items": items,
            }
        )
    return orders


def normalize_cart_items(items: list[dict] | None) -> list[tuple[int, int]]:
    normalized: list[tuple[int, int]] = []
    if not isinstance(items, list):
        raise ValueError("Items must be a list")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each cart item must be an object")
        try:
            product_id = int(item.get("product_id"))
            quantity = int(item.get("quantity", 1))
        except (TypeError, ValueError):
            raise ValueError("Each cart item must include numeric product_id and quantity") from None
        if quantity <= 0:
            raise ValueError("Quantity must be positive")
        normalized.append((product_id, quantity))
    if not normalized:
        raise ValueError("At least one cart item is required")
    return normalized


def validate_checkout_request(
    conn: sqlite3.Connection,
    username: str,
    card_number: str,
    cvv: str,
    shipping_address: str,
    items: list[dict],
) -> dict:
    user = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
    if not user:
        raise ValueError("User not found")
    ensure_profile_row(conn, username)
    card = conn.execute("SELECT * FROM payment_cards WHERE username = ?", (username,)).fetchone()
    if not card:
        raise ValueError("No payment card saved. Please add a payment card first.")
    if card["card_number"] != card_number or card["cvv"] != cvv:
        raise ValueError("Card information does not match the saved payment card.")

    normalized_items = normalize_cart_items(items)
    validated_items = []
    total_amount = 0.0
    needs_shipping_address = False
    for product_id, quantity in normalized_items:
        row = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        if not row:
            raise ValueError(f"Product {product_id} not found")
        product = row_to_product(row)
        if quantity > int(product.get("inventory") or 0):
            raise ValueError(f"{product['name']} only has {product.get('inventory', 0)} item(s) left in stock.")
        item_shipping_address = ""
        item_pickup_address = ""
        if (product.get("fulfillment") or "").lower() == "store pickup":
            item_pickup_address = product.get("pickup_address") or ""
        else:
            needs_shipping_address = True
            item_shipping_address = shipping_address.strip()
            if not item_shipping_address:
                raise ValueError("A shipping address is required for shipped items.")
        line_total = round(float(product["price"]) * quantity, 2)
        total_amount += line_total
        validated_items.append(
            {
                "product": product,
                "quantity": quantity,
                "line_total": line_total,
                "shipping_address": item_shipping_address,
                "pickup_address": item_pickup_address,
            }
        )

    total_amount = round(total_amount, 2)
    if float(card["balance"] or 0) < total_amount:
        raise ValueError(
            f"Insufficient card balance. Available ${float(card['balance'] or 0):.2f}, required ${total_amount:.2f}."
        )
    return {
        "user": user,
        "card": card,
        "items": validated_items,
        "total_amount": total_amount,
        "needs_shipping_address": needs_shipping_address,
    }


def summarize_purchase(order: dict, items: list[dict], remaining_balance: float) -> dict:
    return {
        "status": "success",
        "order_id": order["id"],
        "total_amount": order["total_amount"],
        "refund_amount": order["refund_amount"],
        "shipping_address": order["shipping_address"],
        "status_label": order["status"],
        "created_at": order["created_at"],
        "remaining_balance": remaining_balance,
        "items": items,
    }

def parse_price(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return None


def build_product_query(query_params: dict[str, list[str]]) -> tuple[str, list]:
    search_query = (query_params.get("query", [""])[0] or "").strip().lower()
    name = (query_params.get("name", [""])[0] or "").strip().lower()
    slug = (query_params.get("slug", [""])[0] or "").strip().lower()
    category = (query_params.get("category", [""])[0] or "").strip()
    brand = (query_params.get("brand", [""])[0] or "").strip()
    color = (query_params.get("color", [""])[0] or "").strip()
    size = (query_params.get("size", [""])[0] or "").strip()
    storage = (query_params.get("storage", [""])[0] or "").strip()
    condition = (query_params.get("condition", [""])[0] or "").strip()
    fulfillment = (query_params.get("fulfillment", [""])[0] or "").strip()
    pickup_address = (query_params.get("pickup_address", [""])[0] or "").strip().lower()
    description = (query_params.get("description", [""])[0] or "").strip().lower()
    tag = (query_params.get("tag", [""])[0] or "").strip().lower()
    feature = (query_params.get("feature", [""])[0] or "").strip().lower()
    review_text = (query_params.get("review_text", [""])[0] or "").strip().lower()
    min_price = parse_price((query_params.get("min_price", [""])[0] or "").strip())
    max_price = parse_price((query_params.get("max_price", [""])[0] or "").strip())
    min_rating = parse_price((query_params.get("min_rating", [""])[0] or "").strip())
    max_shipping_days = parse_int((query_params.get("max_shipping_days", [""])[0] or "").strip())
    in_stock_only = parse_bool((query_params.get("in_stock_only", [""])[0] or "").strip())
    sort = (query_params.get("sort", ["relevance"])[0] or "relevance").strip().lower()

    try:
        limit = max(1, min(int(query_params.get("limit", ["2000"])[0]), 2000))
    except ValueError:
        limit = 2000

    search_terms = [
        term
        for term in re.findall(r"[a-z0-9]+", search_query)
        if len(term) >= 2 and term not in {"find", "show", "with", "that", "this", "have", "good", "best"}
    ]

    score_exprs = ["CASE WHEN is_anchor = 1 THEN 2 ELSE 0 END"]
    score_args: list = []
    where_clauses = ["1=1"]
    where_args: list = []

    if category:
        where_clauses.append("category = ?")
        where_args.append(category)
    if brand:
        where_clauses.append("brand = ?")
        where_args.append(brand)
    if name:
        where_clauses.append("LOWER(name) LIKE ?")
        where_args.append(f"%{name}%")
    if slug:
        where_clauses.append("LOWER(slug) LIKE ?")
        where_args.append(f"%{slug}%")
    if color:
        where_clauses.append("LOWER(color) = LOWER(?)")
        where_args.append(color)
    if size:
        where_clauses.append("LOWER(size) = LOWER(?)")
        where_args.append(size)
    if storage:
        where_clauses.append("LOWER(storage) = LOWER(?)")
        where_args.append(storage)
    if condition:
        where_clauses.append("LOWER(condition) = LOWER(?)")
        where_args.append(condition)
    if fulfillment:
        where_clauses.append("LOWER(fulfillment) = LOWER(?)")
        where_args.append(fulfillment)
    if pickup_address:
        where_clauses.append("LOWER(pickup_address) LIKE ?")
        where_args.append(f"%{pickup_address}%")
    if description:
        where_clauses.append("LOWER(description) LIKE ?")
        where_args.append(f"%{description}%")
    if tag:
        where_clauses.append("LOWER(tags) LIKE ?")
        where_args.append(f"%{tag}%")
    if feature:
        where_clauses.append("LOWER(features) LIKE ?")
        where_args.append(f"%{feature}%")
    if review_text:
        where_clauses.append("LOWER(review_texts) LIKE ?")
        where_args.append(f"%{review_text}%")
    if min_price is not None:
        where_clauses.append("price >= ?")
        where_args.append(min_price)
    if max_price is not None:
        where_clauses.append("price <= ?")
        where_args.append(max_price)
    if min_rating is not None:
        where_clauses.append("rating >= ?")
        where_args.append(min_rating)
    if max_shipping_days is not None:
        where_clauses.append("shipping_days <= ?")
        where_args.append(max_shipping_days)
    if in_stock_only is True:
        where_clauses.append("inventory > 0")

    if search_query:
        phrase_like = f"%{search_query}%"
        exact_query = search_query
        score_exprs.extend(
            [
                "CASE WHEN LOWER(name) = ? THEN 120 ELSE 0 END",
                "CASE WHEN LOWER(name) LIKE ? THEN 8 ELSE 0 END",
                "CASE WHEN LOWER(brand) LIKE ? THEN 5 ELSE 0 END",
                "CASE WHEN LOWER(category) LIKE ? THEN 3 ELSE 0 END",
                "CASE WHEN LOWER(color) LIKE ? THEN 2 ELSE 0 END",
                "CASE WHEN LOWER(size) LIKE ? THEN 2 ELSE 0 END",
                "CASE WHEN LOWER(storage) LIKE ? THEN 3 ELSE 0 END",
                "CASE WHEN LOWER(pickup_address) LIKE ? THEN 2 ELSE 0 END",
                "CASE WHEN LOWER(description) LIKE ? THEN 4 ELSE 0 END",
                "CASE WHEN LOWER(tags) LIKE ? THEN 4 ELSE 0 END",
                "CASE WHEN LOWER(features) LIKE ? THEN 3 ELSE 0 END",
                "CASE WHEN LOWER(review_texts) LIKE ? THEN 2 ELSE 0 END",
            ]
        )
        score_args.extend([exact_query] + [phrase_like] * 11)
        filter_clauses = [
            "LOWER(name) LIKE ?",
            "LOWER(brand) LIKE ?",
            "LOWER(category) LIKE ?",
            "LOWER(color) LIKE ?",
            "LOWER(size) LIKE ?",
            "LOWER(storage) LIKE ?",
            "LOWER(pickup_address) LIKE ?",
            "LOWER(description) LIKE ?",
            "LOWER(tags) LIKE ?",
            "LOWER(features) LIKE ?",
            "LOWER(review_texts) LIKE ?",
        ]
        filter_args = [phrase_like] * 11
        for term in search_terms:
            like = f"%{term}%"
            score_exprs.extend(
                [
                    "CASE WHEN LOWER(name) LIKE ? THEN 4 ELSE 0 END",
                    "CASE WHEN LOWER(brand) LIKE ? THEN 3 ELSE 0 END",
                    "CASE WHEN LOWER(color) LIKE ? THEN 2 ELSE 0 END",
                    "CASE WHEN LOWER(size) LIKE ? THEN 2 ELSE 0 END",
                    "CASE WHEN LOWER(storage) LIKE ? THEN 3 ELSE 0 END",
                    "CASE WHEN LOWER(pickup_address) LIKE ? THEN 2 ELSE 0 END",
                    "CASE WHEN LOWER(description) LIKE ? THEN 2 ELSE 0 END",
                    "CASE WHEN LOWER(tags) LIKE ? THEN 2 ELSE 0 END",
                    "CASE WHEN LOWER(features) LIKE ? THEN 2 ELSE 0 END",
                    "CASE WHEN LOWER(review_texts) LIKE ? THEN 1 ELSE 0 END",
                ]
            )
            score_args.extend([like] * 10)
            filter_clauses.extend(
                [
                    "LOWER(name) LIKE ?",
                    "LOWER(brand) LIKE ?",
                    "LOWER(color) LIKE ?",
                    "LOWER(size) LIKE ?",
                    "LOWER(storage) LIKE ?",
                    "LOWER(pickup_address) LIKE ?",
                    "LOWER(description) LIKE ?",
                    "LOWER(tags) LIKE ?",
                    "LOWER(features) LIKE ?",
                    "LOWER(review_texts) LIKE ?",
                ]
            )
            filter_args.extend([like] * 10)
        where_clauses.append("(" + " OR ".join(filter_clauses) + ")")
        where_args.extend(filter_args)

    order_by = {
        "price_asc": "price ASC, rating DESC",
        "price_desc": "price DESC, rating DESC",
        "rating": "rating DESC, reviews DESC, price ASC",
        "reviews": "reviews DESC, rating DESC, price ASC",
        "newest": "id DESC",
    }.get(sort, "match_score DESC, rating DESC, reviews DESC, price ASC")

    sql = (
        "SELECT *, "
        f"({' + '.join(score_exprs)}) AS match_score "
        f"FROM products WHERE {' AND '.join(where_clauses)} "
        f"ORDER BY {order_by} LIMIT ?"
    )
    return sql, score_args + where_args + [limit]


class APIMockHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def log_message(self, format, *args):
        append_backend_log(
            {
                "stage": "http_access",
                "client_address": self.client_address[0] if self.client_address else None,
                "message": format % args,
            }
        )

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200, "ok")
        self.end_headers()

    def do_GET(self):
        append_backend_log({"stage": "request_start", "method": "GET", "path": self.path})
        parsed = urlparse(self.path)

        if parsed.path == "/health":
            return self._write_json(200, {"status": "ok"})

        if parsed.path == "/api/products":
            return self.handle_get_products(parse_qs(parsed.query))

        if parsed.path == "/api/categories":
            conn = connect_db()
            try:
                rows = list(
                    conn.execute(
                        "SELECT category, brand, color, size, storage, condition, fulfillment FROM products"
                    )
                )
            finally:
                conn.close()
            distinct_facets = list(
                {
                    (
                        row["category"],
                        row["brand"],
                        row["color"],
                        row["size"],
                        row["storage"],
                        row["condition"],
                        row["fulfillment"],
                    )
                    for row in rows
                }
            )
            category_counts: dict[str, int] = {}
            brands_by_category: dict[str, set[str]] = {}
            for row in rows:
                category = row["category"]
                brand = row["brand"]
                if not category:
                    continue
                category_counts[category] = category_counts.get(category, 0) + 1
                brands_by_category.setdefault(category, set())
                if brand:
                    brands_by_category[category].add(brand)
            payload = {
                "status": "success",
                "product_fields": list(PRODUCT_COLUMNS.keys()),
                "searchable_fields": [
                    "name",
                    "brand",
                    "category",
                    "color",
                    "size",
                    "storage",
                    "pickup_address",
                    "description",
                    "tags",
                    "features",
                    "review_texts",
                ],
                "exact_filter_fields": [
                    "category",
                    "brand",
                    "color",
                    "size",
                    "storage",
                    "condition",
                    "fulfillment",
                ],
                "sort_options": ["relevance", "price_asc", "price_desc", "rating", "reviews", "newest"],
                "categories": sorted({category for category, *_ in distinct_facets}),
                "brands": sorted({brand for _, brand, *_ in distinct_facets if brand}),
                "colors": sorted({color for _, _, color, *_ in distinct_facets if color}),
                "sizes": sorted({size for _, _, _, size, *_ in distinct_facets if size}),
                "storages": sorted({storage for _, _, _, _, storage, *_ in distinct_facets if storage}),
                "conditions": sorted({condition for _, _, _, _, _, condition, _ in distinct_facets if condition}),
                "fulfillment_options": sorted({fulfillment for _, _, _, _, _, _, fulfillment in distinct_facets if fulfillment}),
                "category_counts": {category: category_counts[category] for category in sorted(category_counts)},
                "brands_by_category": {
                    category: sorted(brands)
                    for category, brands in sorted(brands_by_category.items())
                },
            }
            return self._write_json(200, payload)

        if parsed.path == "/api/profile":
            username = (parse_qs(parsed.query).get("username", [""])[0] or "").strip()
            if not username:
                return self._write_json(400, {"error": "Username is required"})
            conn = connect_db()
            try:
                payload = get_user_profile_payload(conn, username)
                conn.commit()
            except ValueError as exc:
                conn.rollback()
                return self._write_json(404, {"error": str(exc)})
            finally:
                conn.close()
            return self._write_json(200, payload)

        if parsed.path == "/api/orders":
            username = (parse_qs(parsed.query).get("username", [""])[0] or "").strip()
            if not username:
                return self._write_json(400, {"error": "Username is required"})
            conn = connect_db()
            try:
                user = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
                if not user:
                    return self._write_json(404, {"error": "User not found"})
                payload = {"status": "success", "orders": list_order_payloads(conn, username)}
            finally:
                conn.close()
            return self._write_json(200, payload)

        if parsed.path == "/api/assistant/config":
            return self._write_json(200, {"status": "success", "assistant": VOICE_ASSISTANT_BRIDGE.get_config()})

        if parsed.path.startswith("/api/products/"):
            if parsed.path.endswith("/reviews"):
                product_id_part = parsed.path.removesuffix("/reviews").rsplit("/", 1)[-1]
                try:
                    product_id = int(product_id_part)
                except ValueError:
                    return self._write_json(400, {"error": "Invalid product id"})
                return self.handle_get_product_reviews(product_id, parse_qs(parsed.query))
            try:
                product_id = int(parsed.path.rsplit("/", 1)[-1])
            except ValueError:
                return self._write_json(400, {"error": "Invalid product id"})
            return self.handle_get_product_details(product_id)

        return super().do_GET()

    def handle_get_products(self, query_params: dict[str, list[str]]) -> None:
        conn = connect_db()
        try:
            sql, args = build_product_query(query_params)
            rows = conn.execute(sql, args).fetchall()
            products = [row_to_product(row) for row in rows]
        finally:
            conn.close()

        payload = {
            "status": "success",
            "query": (query_params.get("query", [""])[0] or "").strip().lower(),
            "name": (query_params.get("name", [""])[0] or "").strip() or None,
            "slug": (query_params.get("slug", [""])[0] or "").strip() or None,
            "category": (query_params.get("category", [""])[0] or "").strip() or None,
            "brand": (query_params.get("brand", [""])[0] or "").strip() or None,
            "color": (query_params.get("color", [""])[0] or "").strip() or None,
            "size": (query_params.get("size", [""])[0] or "").strip() or None,
            "storage": (query_params.get("storage", [""])[0] or "").strip() or None,
            "condition": (query_params.get("condition", [""])[0] or "").strip() or None,
            "fulfillment": (query_params.get("fulfillment", [""])[0] or "").strip() or None,
            "pickup_address": (query_params.get("pickup_address", [""])[0] or "").strip() or None,
            "description": (query_params.get("description", [""])[0] or "").strip() or None,
            "tag": (query_params.get("tag", [""])[0] or "").strip() or None,
            "feature": (query_params.get("feature", [""])[0] or "").strip() or None,
            "review_text": (query_params.get("review_text", [""])[0] or "").strip() or None,
            "min_price": parse_price((query_params.get("min_price", [""])[0] or "").strip()),
            "max_price": parse_price((query_params.get("max_price", [""])[0] or "").strip()),
            "min_rating": parse_price((query_params.get("min_rating", [""])[0] or "").strip()),
            "max_shipping_days": parse_int((query_params.get("max_shipping_days", [""])[0] or "").strip()),
            "in_stock_only": parse_bool((query_params.get("in_stock_only", [""])[0] or "").strip()),
            "count": len(products),
            "products": products,
        }
        self._write_json(200, payload)

    def handle_get_product_details(self, product_id: int) -> None:
        conn = connect_db()
        try:
            row = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        finally:
            conn.close()
        if not row:
            return self._write_json(404, {"error": "Product not found"})
        self._write_json(200, {"status": "success", "product": row_to_product(row)})

    def handle_get_product_reviews(self, product_id: int, query_params: dict[str, list[str]]) -> None:
        try:
            page = max(1, int((query_params.get("page", ["1"])[0] or "1")))
            limit = max(1, min(24, int((query_params.get("limit", ["12"])[0] or "12"))))
        except ValueError:
            page, limit = 1, 12

        conn = connect_db()
        try:
            row = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        finally:
            conn.close()
        if not row:
            return self._write_json(404, {"error": "Product not found"})

        product = row_to_product(row)
        reviews = get_or_generate_reviews(product)
        start = (page - 1) * limit
        end = start + limit
        payload = {
            "status": "success",
            "product_id": product_id,
            "product_name": product["name"],
            "page": page,
            "limit": limit,
            "count": len(reviews),
            "has_more": end < len(reviews),
            "reviews": reviews[start:end],
        }
        self._write_json(200, payload)

    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length)
        if not post_data:
            self.send_response(400)
            self.end_headers()
            return

        data = json.loads(post_data.decode("utf-8"))
        append_backend_log({"stage": "request_start", "method": "POST", "path": self.path, "json_body": data})

        if self.path == "/api/assistant/chat":
            message = (data.get("message") or "").strip()
            session_id = (data.get("session_id") or "").strip() or f"web-session-{int(time.time() * 1000)}"
            requested_agent_type = (data.get("agent_type") or "").strip() or None
            requested_model = (data.get("model") or "").strip() or None
            requested_user_id = (data.get("user_id") or "").strip() or None

            if not message:
                return self._write_json(400, {"error": "Message is required"})

            try:
                assistant_result = VOICE_ASSISTANT_BRIDGE.chat(
                    session_id=session_id,
                    message=message,
                    agent_type=requested_agent_type,
                    model=requested_model,
                    user_id=requested_user_id,
                )
            except Exception as exc:
                append_backend_log(
                    {
                        "stage": "assistant_error",
                        "session_id": session_id,
                        "agent_type": requested_agent_type,
                        "model": requested_model,
                        "error": repr(exc),
                    }
                )
                return self._write_json(500, {"error": f"Assistant backend error: {exc}"})

            products = get_products_by_ids(assistant_result.get("product_ids", []))
            return self._write_json(
                200,
                {
                    "status": "success",
                    "session_id": session_id,
                    "message": assistant_result["message"],
                    "products": products,
                    "agent_type": assistant_result["agent_type"],
                    "model": assistant_result["model"],
                },
            )

        conn = connect_db()

        try:
            if self.path == "/api/register":
                username = data.get("username")
                password = data.get("password")
                if not username or not password:
                    return self._write_json(400, {"error": "Username and password are required"})
                hashed_password = hashlib.sha256(password.encode("utf-8")).hexdigest()
                try:
                    conn.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_password))
                    ensure_profile_row(conn, username)
                    conn.commit()
                    return self._write_json(
                        200,
                        {
                            **get_user_profile_payload(conn, username),
                            "card": "",
                            "cvv": "",
                            "balance": 0.0,
                        },
                    )
                except sqlite3.IntegrityError:
                    return self._write_json(400, {"error": "Username already exists"})

            if self.path == "/api/login":
                username = data.get("username")
                password = data.get("password")
                hashed_password = hashlib.sha256(password.encode("utf-8")).hexdigest()
                user = conn.execute("SELECT username FROM users WHERE username = ? AND password = ?", (username, hashed_password)).fetchone()
                if not user:
                    return self._write_json(401, {"error": "Invalid username or password"})
                ensure_profile_row(conn, username)
                payload = get_user_profile_payload(conn, username)
                payment_card = payload.get("payment_card") or {}
                return self._write_json(
                    200,
                    {
                        **payload,
                        "card": payment_card.get("card_number", ""),
                        "cvv": "",
                        "balance": payment_card.get("balance", 0.0),
                    },
                )

            if self.path == "/api/profile/address":
                username = (data.get("username") or "").strip()
                shipping_address = (data.get("shipping_address") or "").strip()
                user = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
                if not user:
                    return self._write_json(400, {"error": "User not found"})
                ensure_profile_row(conn, username)
                conn.execute(
                    "UPDATE user_profiles SET shipping_address = ?, updated_at = ? WHERE username = ?",
                    (shipping_address, now_iso(), username),
                )
                conn.commit()
                return self._write_json(200, get_user_profile_payload(conn, username))

            if self.path == "/api/bind_card":
                username = (data.get("username") or "").strip()
                card = (data.get("card") or "").strip()
                cvv = (data.get("cvv") or "").strip()
                balance_input = data.get("balance")
                if not card or not cvv:
                    return self._write_json(400, {"error": "Card number and CVV are required"})
                user = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
                if not user:
                    return self._write_json(400, {"error": "User not found"})
                ensure_profile_row(conn, username)
                existing = conn.execute("SELECT * FROM payment_cards WHERE username = ?", (username,)).fetchone()
                if balance_input in {None, ""}:
                    balance = float(existing["balance"]) if existing else 2500.0
                else:
                    try:
                        balance = round(float(balance_input), 2)
                    except (TypeError, ValueError):
                        return self._write_json(400, {"error": "Balance must be numeric"})
                timestamp = now_iso()
                if existing:
                    conn.execute(
                        """
                        UPDATE payment_cards
                        SET card_number = ?, cvv = ?, balance = ?, updated_at = ?
                        WHERE username = ?
                        """,
                        (card, cvv, balance, timestamp, username),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO payment_cards (username, card_number, cvv, balance, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (username, card, cvv, balance, timestamp, timestamp),
                    )
                conn.commit()
                payment_card = conn.execute("SELECT * FROM payment_cards WHERE username = ?", (username,)).fetchone()
                payload = serialize_payment_card(payment_card) or {}
                return self._write_json(
                    200,
                    {
                        "status": "success",
                        "card": card,
                        "cvv": cvv,
                        "balance": payload.get("balance", 0.0),
                        "payment_card": payload,
                    },
                )

            if self.path == "/api/validate_checkout":
                username = (data.get("username") or "").strip()
                card = (data.get("card") or "").strip()
                cvv = (data.get("cvv") or "").strip()
                shipping_address = (data.get("shipping_address") or "").strip()
                items = data.get("items")
                user = conn.execute("SELECT username FROM users WHERE username = ?", (username,)).fetchone()
                if not user:
                    return self._write_json(400, {"error": "User not found"})
                payment_card = conn.execute("SELECT * FROM payment_cards WHERE username = ?", (username,)).fetchone()
                if not payment_card:
                    return self._write_json(400, {"error": "No payment card saved. Please add a payment card first."})
                if payment_card["card_number"] != card or payment_card["cvv"] != cvv:
                    return self._write_json(400, {"error": "Card information does not match the saved payment card."})
                if items:
                    try:
                        validation = validate_checkout_request(conn, username, card, cvv, shipping_address, items)
                    except ValueError as exc:
                        return self._write_json(400, {"error": str(exc)})
                    return self._write_json(
                        200,
                        {
                            "status": "success",
                            "total_amount": validation["total_amount"],
                            "remaining_balance_after_purchase": round(
                                float(validation["card"]["balance"]) - float(validation["total_amount"]), 2
                            ),
                            "needs_shipping_address": validation["needs_shipping_address"],
                        },
                    )
                return self._write_json(
                    200,
                    {
                        "status": "success",
                        "balance": round(float(payment_card["balance"] or 0), 2),
                    },
                )

            if self.path == "/api/purchase":
                username = (data.get("username") or "").strip()
                card = (data.get("card") or "").strip()
                cvv = (data.get("cvv") or "").strip()
                shipping_address = (data.get("shipping_address") or "").strip()
                items = data.get("items") or []
                try:
                    validation = validate_checkout_request(conn, username, card, cvv, shipping_address, items)
                except ValueError as exc:
                    return self._write_json(400, {"error": str(exc)})

                timestamp = now_iso()
                try:
                    if shipping_address.strip():
                        ensure_profile_row(conn, username)
                        conn.execute(
                            "UPDATE user_profiles SET shipping_address = ?, updated_at = ? WHERE username = ?",
                            (shipping_address.strip(), timestamp, username),
                        )
                    conn.execute(
                        "UPDATE payment_cards SET balance = balance - ?, updated_at = ? WHERE id = ?",
                        (validation["total_amount"], timestamp, validation["card"]["id"]),
                    )
                    cursor = conn.execute(
                        """
                        INSERT INTO orders (username, payment_card_id, total_amount, refund_amount, shipping_address, status, created_at)
                        VALUES (?, ?, ?, 0, ?, 'purchased', ?)
                        """,
                        (username, validation["card"]["id"], validation["total_amount"], shipping_address.strip(), timestamp),
                    )
                    order_id = cursor.lastrowid
                    for item in validation["items"]:
                        product = item["product"]
                        conn.execute(
                            "UPDATE products SET inventory = inventory - ? WHERE id = ?",
                            (item["quantity"], product["id"]),
                        )
                        conn.execute(
                            """
                            INSERT INTO order_items (
                                order_id, product_id, product_name, quantity, refunded_quantity, unit_price,
                                line_total, fulfillment, shipping_address, pickup_address, status, created_at
                            ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, 'purchased', ?)
                            """,
                            (
                                order_id,
                                product["id"],
                                product["name"],
                                item["quantity"],
                                product["price"],
                                item["line_total"],
                                product.get("fulfillment"),
                                item["shipping_address"],
                                item["pickup_address"],
                                timestamp,
                            ),
                        )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise

                order = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
                order_items = conn.execute("SELECT * FROM order_items WHERE order_id = ? ORDER BY id ASC", (order_id,)).fetchall()
                payment_card = conn.execute("SELECT * FROM payment_cards WHERE id = ?", (validation["card"]["id"],)).fetchone()
                payload_items = [
                    {
                        "id": row["id"],
                        "product_id": row["product_id"],
                        "product_name": row["product_name"],
                        "quantity": row["quantity"],
                        "unit_price": row["unit_price"],
                        "line_total": row["line_total"],
                        "fulfillment": row["fulfillment"],
                        "shipping_address": row["shipping_address"],
                        "pickup_address": row["pickup_address"],
                        "status": row["status"],
                    }
                    for row in order_items
                ]
                return self._write_json(200, summarize_purchase(order, payload_items, round(float(payment_card["balance"]), 2)))

            if self.path == "/api/refund":
                username = (data.get("username") or "").strip()
                reason = (data.get("reason") or "").strip()
                try:
                    order_item_id = int(data.get("order_item_id"))
                    requested_quantity = int(data.get("quantity") or 0)
                except (TypeError, ValueError):
                    return self._write_json(400, {"error": "order_item_id and quantity must be numeric"})
                if requested_quantity <= 0:
                    return self._write_json(400, {"error": "Refund quantity must be positive"})

                row = conn.execute(
                    """
                    SELECT oi.*, o.username, o.id AS order_id, o.status AS order_status, o.refund_amount, o.payment_card_id,
                           p.name AS current_product_name
                    FROM order_items oi
                    JOIN orders o ON o.id = oi.order_id
                    JOIN products p ON p.id = oi.product_id
                    WHERE oi.id = ?
                    """,
                    (order_item_id,),
                ).fetchone()
                if not row:
                    return self._write_json(404, {"error": "Order item not found"})
                if row["username"] != username:
                    return self._write_json(403, {"error": "Refunds can only be requested by the original purchaser"})
                refundable_quantity = int(row["quantity"] or 0) - int(row["refunded_quantity"] or 0)
                if requested_quantity > refundable_quantity:
                    return self._write_json(400, {"error": f"Only {refundable_quantity} unit(s) remain refundable for this item."})
                refund_amount = round(float(row["unit_price"]) * requested_quantity, 2)
                timestamp = now_iso()
                try:
                    conn.execute("UPDATE products SET inventory = inventory + ? WHERE id = ?", (requested_quantity, row["product_id"]))
                    conn.execute(
                        "UPDATE payment_cards SET balance = balance + ?, updated_at = ? WHERE id = ?",
                        (refund_amount, timestamp, row["payment_card_id"]),
                    )
                    conn.execute(
                        """
                        UPDATE order_items
                        SET refunded_quantity = refunded_quantity + ?,
                            status = CASE WHEN refunded_quantity + ? >= quantity THEN 'refunded' ELSE 'partially_refunded' END
                        WHERE id = ?
                        """,
                        (requested_quantity, requested_quantity, order_item_id),
                    )
                    cursor = conn.execute(
                        """
                        INSERT INTO refunds (order_item_id, username, product_id, quantity, amount, reason, status, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'completed', ?)
                        """,
                        (order_item_id, username, row["product_id"], requested_quantity, refund_amount, reason, timestamp),
                    )
                    conn.execute("UPDATE orders SET refund_amount = refund_amount + ? WHERE id = ?", (refund_amount, row["order_id"]))
                    remaining_unrefund = conn.execute(
                        "SELECT COALESCE(SUM(quantity - refunded_quantity), 0) AS remaining_qty FROM order_items WHERE order_id = ?",
                        (row["order_id"],),
                    ).fetchone()["remaining_qty"]
                    order_status = "refunded" if int(remaining_unrefund or 0) == 0 else "partially_refunded"
                    conn.execute("UPDATE orders SET status = ? WHERE id = ?", (order_status, row["order_id"]))
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                payment_card = conn.execute("SELECT * FROM payment_cards WHERE id = ?", (row["payment_card_id"],)).fetchone()
                return self._write_json(
                    200,
                    {
                        "status": "success",
                        "refund_id": cursor.lastrowid,
                        "order_id": row["order_id"],
                        "order_item_id": order_item_id,
                        "product_id": row["product_id"],
                        "quantity": requested_quantity,
                        "amount": refund_amount,
                        "reason": reason,
                        "order_status": order_status,
                        "remaining_balance": round(float(payment_card["balance"] or 0), 2),
                    },
                )

            return self._write_json(404, {"error": "Unknown endpoint"})
        finally:
            conn.close()

    def _write_json(self, status: int, payload: dict) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))


class ThreadingReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    init_db()
    append_backend_log({"stage": "startup", "port": PORT, "db_file": DB_FILE})
    with ThreadingReusableTCPServer(("", PORT), APIMockHandler) as httpd:
        print(f"Starting API backend on port {PORT}")
        httpd.serve_forever()
