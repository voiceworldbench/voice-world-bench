from __future__ import annotations

import importlib
import json
import os
import sqlite3

try:
    from .backend import PRODUCT_COLUMNS
    from . import catalog as catalog_module
except ImportError:
    from backend import PRODUCT_COLUMNS
    import catalog as catalog_module


DB_FILE = os.path.join(os.path.dirname(__file__), "shopping.db")


def load_product_catalog() -> list[dict]:
    global catalog_module
    catalog_module = importlib.reload(catalog_module)
    return catalog_module.PRODUCT_CATALOG


def seed() -> None:
    product_catalog = load_product_catalog()
    conn = sqlite3.connect(DB_FILE)
    try:
        conn.execute("DROP TABLE IF EXISTS refunds")
        conn.execute("DROP TABLE IF EXISTS order_items")
        conn.execute("DROP TABLE IF EXISTS orders")
        conn.execute("DROP TABLE IF EXISTS payment_cards")
        conn.execute("DROP TABLE IF EXISTS user_profiles")
        conn.execute("DROP TABLE IF EXISTS products")
        conn.execute("DROP TABLE IF EXISTS users")
        column_sql = ", ".join(f"{name} {definition}" for name, definition in PRODUCT_COLUMNS.items())
        conn.execute(
            """
            CREATE TABLE users (
                username TEXT PRIMARY KEY,
                password TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE user_profiles (
                username TEXT PRIMARY KEY,
                shipping_address TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE payment_cards (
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
        conn.execute(
            """
            CREATE TABLE orders (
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
            CREATE TABLE order_items (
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
            CREATE TABLE refunds (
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
        conn.execute(f"CREATE TABLE products ({column_sql})")
        for product in product_catalog:
            conn.execute(
                """
                INSERT INTO products (
                    id, name, slug, brand, price, rating, reviews, category, image, image_family_slug, description,
                    features, tags, inventory, shipping_days, review_texts, image_prompt, condition, fulfillment, color, size, storage, pickup_address, is_anchor
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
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
        conn.commit()
        print(f"Inserted {len(product_catalog)} curated products into {DB_FILE}.")
    finally:
        conn.close()


if __name__ == "__main__":
    seed()
