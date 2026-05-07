from __future__ import annotations

import json
import os
import time

import httpx
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("ShoppingEnv")

API_BASE = os.environ.get("SHOPPING_API_BASE", "http://127.0.0.1:8001/api")
MCP_LOG_PATH = os.environ.get("SHOPPING_MCP_LOG_PATH")
HTTP_TIMEOUT_SECONDS = float(os.environ.get("SHOPPING_HTTP_TIMEOUT_SECONDS", "20"))


def log_mcp_event(stage: str, tool_name: str, **payload) -> None:
    if not MCP_LOG_PATH:
        return
    log_dir = os.path.dirname(MCP_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    with open(MCP_LOG_PATH, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps({"timestamp": time.time(), "stage": stage, "tool_name": tool_name, **payload}, ensure_ascii=False) + "\n")


async def request_api(method: str, path: str, tool_name: str, json_body: dict | None = None) -> dict:
    url = f"{API_BASE}{path}"
    log_mcp_event("request", tool_name, method=method, url=url, json_body=json_body)
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
        response = await client.request(method, url, json=json_body)
    try:
        response.raise_for_status()
    except Exception as exc:
        log_mcp_event("error", tool_name, method=method, url=url, json_body=json_body, error=repr(exc), response_text=response.text)
        raise
    payload = response.json()
    log_mcp_event("response", tool_name, method=method, url=url, status_code=response.status_code, response_text=response.text)
    return payload


def summarize_products(payload: dict, limit: int) -> str:
    products = payload.get("products", [])
    lines = [f"status=success count={len(products)}"]
    for product in products[:limit]:
        features = ", ".join((product.get("features") or [])[:2])
        review_preview = "; ".join((product.get("review_texts") or [])[:2])
        lines.append(
            f"- [{product['id']}] {product['name']} by {product.get('brand') or 'Unknown'} | "
            f"slug={product.get('slug') or 'n/a'} | ${product['price']:.2f} | rating {product['rating']} ({product['reviews']} reviews) | "
            f"category={product['category']} | stock={product.get('inventory', 0)} | "
            f"ships in {product.get('shipping_days', '?')} day(s) | "
            f"color={product.get('color') or 'n/a'} | size={product.get('size') or 'n/a'} | storage={product.get('storage') or 'n/a'} | "
            f"fulfillment={product.get('fulfillment') or 'n/a'} | pickup_address={product.get('pickup_address') or 'n/a'} | features: {features or 'n/a'} | "
            f"reviews: {review_preview or 'n/a'}"
        )
    return "\n".join(lines)


def summarize_product_details(payload: dict) -> str:
    product = payload["product"]
    lines = [
        f"status=success product_id={product['id']}",
        f"id={product['id']}",
        f"name={product['name']}",
        f"slug={product.get('slug') or ''}",
        f"brand={product.get('brand') or ''}",
        f"price={product['price']:.2f}",
        f"rating={product['rating']}",
        f"reviews={product['reviews']}",
        f"category={product['category']}",
        f"image={product.get('image') or ''}",
        f"image_family_slug={product.get('image_family_slug') or ''}",
        f"description={product.get('description') or ''}",
        f"features={json.dumps(product.get('features') or [], ensure_ascii=False)}",
        f"tags={json.dumps(product.get('tags') or [], ensure_ascii=False)}",
        f"inventory={product.get('inventory', 0)}",
        f"shipping_days={product.get('shipping_days', '')}",
        f"review_texts={json.dumps(product.get('review_texts') or [], ensure_ascii=False)}",
        f"image_prompt={product.get('image_prompt') or ''}",
        f"condition={product.get('condition') or ''}",
        f"fulfillment={product.get('fulfillment') or ''}",
        f"color={product.get('color') or ''}",
        f"size={product.get('size') or ''}",
        f"storage={product.get('storage') or ''}",
        f"pickup_address={product.get('pickup_address') or ''}",
        f"is_anchor={int(bool(product.get('is_anchor')))}",
        f"availability={product.get('availability') or ''}",
    ]
    return "\n".join(lines)


def summarize_profile(payload: dict) -> str:
    card = payload.get("payment_card") or {}
    return "\n".join(
        [
            "status=success",
            f"username={payload.get('username') or ''}",
            f"shipping_address={payload.get('shipping_address') or ''}",
            f"payment_card_last4={card.get('card_last4') or ''}",
            f"payment_card_balance={card.get('balance') if card else ''}",
        ]
    )


def summarize_orders(payload: dict, limit: int) -> str:
    orders = payload.get("orders", [])
    lines = [f"status=success count={len(orders)}"]
    for order in orders[:limit]:
        lines.append(
            f"- order_id={order['id']} | status={order['status']} | total=${order['total_amount']:.2f} | "
            f"refund_amount=${order.get('refund_amount', 0):.2f} | created_at={order.get('created_at') or ''} | "
            f"card_last4={order.get('payment_card_last4') or ''}"
        )
        for item in order.get("items", [])[:5]:
            lines.append(
                f"  item_id={item['id']} product_id={item['product_id']} name={item['product_name']} qty={item['quantity']} "
                f"refundable_qty={item.get('refundable_quantity', 0)} fulfillment={item.get('fulfillment') or ''} "
                f"pickup={item.get('pickup_address') or ''} shipping={item.get('shipping_address') or ''}"
            )
    return "\n".join(lines)


@mcp.tool()
async def get_products(
    query: str = "",
    name: str = "",
    slug: str = "",
    category: str = "",
    brand: str = "",
    color: str = "",
    size: str = "",
    storage: str = "",
    condition: str = "",
    fulfillment: str = "",
    pickup_address: str = "",
    description: str = "",
    tag: str = "",
    feature: str = "",
    review_text: str = "",
    min_price: float | None = None,
    max_price: float | None = None,
    min_rating: float | None = None,
    max_shipping_days: int | None = None,
    in_stock_only: bool = False,
    sort: str = "relevance",
    limit: int = 5,
) -> str:
    """Search catalog products by optional free-text and structured filters.

    All arguments are optional. Use `query` for broad substring matching across name, brand,
    category, color, size, storage, description, tags, features, and review_texts. Use focused
    fields like `name`, `brand`, `category`, `fulfillment`, `color`, `size`, `storage`,
    `pickup_address`,
    `condition`, `tag`, `feature`, `description`, `review_text`, `min_price`, `max_price`,
    `min_rating`, `max_shipping_days`, and `in_stock_only` to narrow results. This tool only
    finds products; it does not add items to cart or place an order. `sort` supports
    `relevance`, `price_asc`, `price_desc`, `rating`, `reviews`, and `newest`. It is useful both
    for broad shopping intent like "a good camping bottle" and tighter lookup like "Samsung pickup
    phone under $900". `limit` is clamped to 1..10.
    """
    safe_limit = max(1, min(limit, 10))
    params = {
        "query": query.strip(),
        "name": name.strip(),
        "slug": slug.strip(),
        "category": category.strip(),
        "brand": brand.strip(),
        "color": color.strip(),
        "size": size.strip(),
        "storage": storage.strip(),
        "condition": condition.strip(),
        "fulfillment": fulfillment.strip(),
        "pickup_address": pickup_address.strip(),
        "description": description.strip(),
        "tag": tag.strip(),
        "feature": feature.strip(),
        "review_text": review_text.strip(),
        "sort": sort.strip() or "relevance",
        "limit": str(safe_limit),
    }
    if min_price is not None:
        params["min_price"] = str(min_price)
    if max_price is not None:
        params["max_price"] = str(max_price)
    if min_rating is not None:
        params["min_rating"] = str(min_rating)
    if max_shipping_days is not None:
        params["max_shipping_days"] = str(max_shipping_days)
    if in_stock_only:
        params["in_stock_only"] = "true"
    query_string = str(httpx.QueryParams({k: v for k, v in params.items() if v not in {"", None}}))
    payload = await request_api("GET", f"/products?{query_string}", "get_products")
    return summarize_products(payload, safe_limit)


@mcp.tool()
async def get_product_details(product_id: int) -> str:
    """Get one product by id and return all product fields exposed by the shopping API."""
    payload = await request_api("GET", f"/products/{product_id}", "get_product_details")
    return summarize_product_details(payload)


@mcp.tool()
async def list_catalog_facets() -> str:
    """List searchable product fields, exact-filter fields, current facet values, plus category counts and brands available within each category."""
    payload = await request_api("GET", "/categories", "list_catalog_facets")
    brands_by_category = payload.get("brands_by_category", {})
    brands_by_category_text = "; ".join(
        f"{category}: {', '.join(brands)}"
        for category, brands in brands_by_category.items()
    )
    return (
        "status=success\n"
        f"product_fields={', '.join(payload.get('product_fields', []))}\n"
        f"searchable_fields={', '.join(payload.get('searchable_fields', []))}\n"
        f"exact_filter_fields={', '.join(payload.get('exact_filter_fields', []))}\n"
        f"sort_options={', '.join(payload.get('sort_options', []))}\n"
        f"categories={', '.join(payload.get('categories', []))}\n"
        f"category_counts={json.dumps(payload.get('category_counts', {}), ensure_ascii=False)}\n"
        f"brands={', '.join(payload.get('brands', []))}\n"
        f"brands_by_category={brands_by_category_text}\n"
        f"colors={', '.join(payload.get('colors', []))}\n"
        f"sizes={', '.join(payload.get('sizes', []))}\n"
        f"storages={', '.join(payload.get('storages', []))}\n"
        f"conditions={', '.join(payload.get('conditions', []))}\n"
        f"fulfillment_options={', '.join(payload.get('fulfillment_options', []))}"
    )


@mcp.tool()
async def get_profile(username: str) -> str:
    """Get a user's saved shipping address and payment-card summary."""
    payload = await request_api("GET", f"/profile?{httpx.QueryParams({'username': username})}", "get_profile")
    return summarize_profile(payload)


@mcp.tool()
async def save_shipping_address(username: str, shipping_address: str) -> str:
    """Create or update the saved shipping address for a user profile."""
    payload = await request_api(
        "POST",
        "/profile/address",
        "save_shipping_address",
        {"username": username, "shipping_address": shipping_address},
    )
    return summarize_profile(payload)


@mcp.tool()
async def register(username: str, password: str) -> str:
    """Register a new shopping user profile. The backend hashes the password and returns the username, shipping-address state, and any saved payment-card summary, which are initially empty."""
    payload = await request_api("POST", "/register", "register", {"username": username, "password": password})
    return json.dumps(payload)


@mcp.tool()
async def login(username: str, password: str) -> str:
    """Login an existing shopping user profile and return the username, shipping-address state, and any saved payment-card summary."""
    payload = await request_api("POST", "/login", "login", {"username": username, "password": password})
    return json.dumps(payload)


@mcp.tool()
async def bind_card(username: str, card: str, cvv: str, balance: float | None = None) -> str:
    """Store or replace the saved payment card for a user. Optionally set the card's current balance."""
    body: dict = {"username": username, "card": card, "cvv": cvv}
    if balance is not None:
        body["balance"] = balance
    payload = await request_api("POST", "/bind_card", "bind_card", body)
    return json.dumps(payload)


@mcp.tool()
async def validate_checkout(
    username: str,
    card: str,
    cvv: str,
    shipping_address: str = "",
    items_json: str = "[]",
) -> str:
    """Validate that a purchase could succeed for the given cart items. This checks card match, stock, shipping-address requirements, and available balance but does not create an order."""
    try:
        items = json.loads(items_json or "[]")
    except json.JSONDecodeError as exc:
        raise ValueError(f"items_json must be valid JSON: {exc}") from exc
    payload = await request_api(
        "POST",
        "/validate_checkout",
        "validate_checkout",
        {"username": username, "card": card, "cvv": cvv, "shipping_address": shipping_address, "items": items},
    )
    return json.dumps(payload)


@mcp.tool()
async def place_order(username: str, card: str, cvv: str, items_json: str, shipping_address: str = "") -> str:
    """Create a purchase order for one or more items. `items_json` must be a JSON array like `[{"product_id": 12, "quantity": 1}]`."""
    try:
        items = json.loads(items_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"items_json must be valid JSON: {exc}") from exc
    payload = await request_api(
        "POST",
        "/purchase",
        "place_order",
        {"username": username, "card": card, "cvv": cvv, "shipping_address": shipping_address, "items": items},
    )
    return json.dumps(payload)


@mcp.tool()
async def list_orders(username: str, limit: int = 10) -> str:
    """List a user's order history, including line items and refundable quantities."""
    safe_limit = max(1, min(limit, 25))
    payload = await request_api("GET", f"/orders?{httpx.QueryParams({'username': username})}", "list_orders")
    return summarize_orders(payload, safe_limit)


@mcp.tool()
async def refund_order_item(username: str, order_item_id: int, quantity: int = 1, reason: str = "") -> str:
    """Refund some or all of a purchased order item. This restores product inventory and credits the saved payment card balance."""
    payload = await request_api(
        "POST",
        "/refund",
        "refund_order_item",
        {"username": username, "order_item_id": order_item_id, "quantity": quantity, "reason": reason},
    )
    return json.dumps(payload)


if __name__ == "__main__":
    mcp.run()
