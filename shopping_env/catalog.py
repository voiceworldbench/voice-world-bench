from __future__ import annotations

import copy
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

try:
    from .catalog_seed import CATEGORY_BRAND_TARGETS, RAW_PRODUCTS, VARIANT_DIMENSIONS, VARIANT_MODIFIERS
except ImportError:
    from catalog_seed import CATEGORY_BRAND_TARGETS, RAW_PRODUCTS, VARIANT_DIMENSIONS, VARIANT_MODIFIERS


ROOT = Path(__file__).resolve().parent
GENERATED_DIR = ROOT / "generated"
ANCHOR_CATALOG_PATH = GENERATED_DIR / "anchor_catalog.json"
VARIANT_OVERRIDES_PATH = GENERATED_DIR / "variant_overrides.json"
TARGET_PRODUCT_COUNT = 1008

PICKUP_LOCATIONS = [
    "GStore Pickup Hub, 245 Market St, San Francisco, CA",
    "GStore Pickup Hub, 131 W 35th St, New York, NY",
    "GStore Pickup Hub, 401 Congress Ave, Austin, TX",
    "GStore Pickup Hub, 233 S Wacker Dr, Chicago, IL",
    "GStore Pickup Hub, 600 Pine St, Seattle, WA",
]

PRICE_DELTAS_BY_CATEGORY = {
    "Laptops": [-400, -250, -100, 0, 150, 300, 550],
    "Smartphones": [-180, -80, 0, 90, 140, 220, 320],
    "Audio": [-40, -20, 0, 15, 25, 40, 60],
    "Gaming": [-40, -10, 0, 20, 35, 50, 80],
    "Monitors": [-120, -60, -20, 0, 50, 120, 220],
    "Accessories": [-80, -40, -10, 0, 25, 60, 120],
    "Clothing": [-6, -3, 0, 2, 5, 8, 12],
    "Groceries": [-4, -2, 0, 3, 5, 8, 12],
    "Home": [-70, -30, 0, 20, 45, 80, 120],
    "Books": [-4, -2, 0, 3, 6, 10, 14],
    "Beauty": [-5, -2, 0, 3, 6, 10, 14],
    "Outdoor": [-25, -10, 0, 15, 30, 50, 80],
}


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def image_path_for(slug: str, fallback_slug: str | None = None) -> str:
    asset_dir = ROOT / "assets" / "product-packshots"
    png_path = asset_dir / f"{slug}.png"
    if png_path.exists():
        return f"/assets/product-packshots/{slug}.png"
    if fallback_slug:
        fallback_png_path = asset_dir / f"{fallback_slug}.png"
        if fallback_png_path.exists():
            return f"/assets/product-packshots/{fallback_slug}.png"
        return f"/assets/product-packshots/{fallback_slug}.svg"
    return f"/assets/product-packshots/{slug}.svg"


def pickup_address_for(product: dict) -> str | None:
    if (product.get("fulfillment") or "").lower() != "store pickup":
        return None
    index = (int(product.get("id", 0)) + len(product.get("brand", ""))) % len(PICKUP_LOCATIONS)
    return PICKUP_LOCATIONS[index]


def _coerce_string_list(value, fallback: list[str], *, limit: int | None = None) -> list[str]:
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if str(item).strip()]
    else:
        cleaned = []
    if not cleaned:
        cleaned = [item for item in fallback if item]
    if limit is not None:
        cleaned = cleaned[:limit]
    return cleaned


def _coerce_float(value, fallback: float, *, minimum: float | None = None, maximum: float | None = None) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        result = fallback
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def _coerce_int(value, fallback: int, *, minimum: int | None = None) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        result = fallback
    if minimum is not None:
        result = max(minimum, result)
    return result


def _sanitize_anchor_product(raw_product: dict, fallback: dict, index: int) -> dict:
    product = copy.deepcopy(fallback)
    product["id"] = _coerce_int(raw_product.get("id"), index + 1, minimum=1)
    product["name"] = str(raw_product.get("name") or fallback["name"]).strip()
    product["brand"] = str(raw_product.get("brand") or fallback["brand"]).strip()
    product["category"] = str(raw_product.get("category") or fallback["category"]).strip()
    product["price"] = round(_coerce_float(raw_product.get("price"), float(fallback["price"]), minimum=4.99), 2)
    product["rating"] = round(_coerce_float(raw_product.get("rating"), float(fallback["rating"]), minimum=4.0, maximum=5.0), 1)
    product["reviews"] = _coerce_int(raw_product.get("reviews"), int(fallback["reviews"]), minimum=25)
    product["description"] = str(raw_product.get("description") or fallback["description"]).strip()
    product["features"] = _coerce_string_list(raw_product.get("features"), fallback["features"], limit=4)
    product["tags"] = _coerce_string_list(raw_product.get("tags"), fallback["tags"], limit=8)
    product["inventory"] = _coerce_int(raw_product.get("inventory"), int(fallback["inventory"]), minimum=0)
    product["shipping_days"] = _coerce_int(raw_product.get("shipping_days"), int(fallback["shipping_days"]), minimum=1)
    product["review_texts"] = _coerce_string_list(raw_product.get("review_texts"), fallback["review_texts"], limit=3)
    for field in ("condition", "fulfillment", "color", "size", "storage", "pickup_address", "image_prompt"):
        if raw_product.get(field) is not None:
            product[field] = raw_product.get(field)
    return product


def _generated_anchor_catalog_is_valid(products: list[dict]) -> bool:
    if len(products) < len(CATEGORY_BRAND_TARGETS) * 5:
        return False
    category_counts = Counter(product.get("category") for product in products if product.get("category"))
    brand_by_category: dict[str, set[str]] = defaultdict(set)
    for product in products:
        category = product.get("category")
        brand = product.get("brand")
        if category and brand:
            brand_by_category[category].add(brand)
    return all(category_counts.get(category, 0) >= 5 and len(brand_by_category.get(category, set())) >= 5 for category in CATEGORY_BRAND_TARGETS)


def _load_anchor_seed_products() -> list[dict]:
    if not ANCHOR_CATALOG_PATH.exists():
        return copy.deepcopy(RAW_PRODUCTS)
    try:
        payload = json.loads(ANCHOR_CATALOG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return copy.deepcopy(RAW_PRODUCTS)
    raw_products = payload.get("products")
    if not isinstance(raw_products, list) or not raw_products:
        return copy.deepcopy(RAW_PRODUCTS)
    sanitized: list[dict] = []
    for index, fallback in enumerate(RAW_PRODUCTS):
        raw_product = raw_products[index] if index < len(raw_products) and isinstance(raw_products[index], dict) else {}
        sanitized.append(_sanitize_anchor_product(raw_product, fallback, index))
    if not _generated_anchor_catalog_is_valid(sanitized):
        return copy.deepcopy(RAW_PRODUCTS)
    return sanitized


def _image_prompt_for(product: dict) -> str:
    return (
        f"Retail product photo of {product['name']} by {product['brand']} in the {product['category']} category. "
        "Single product centered on a clean white studio background. Realistic packaging or materials, no people, "
        "no text overlays, no badges, no extra props."
    )


def _annotate_product(product: dict, *, is_anchor: bool, image_fallback_slug: str | None = None) -> dict:
    annotated = copy.deepcopy(product)
    slug = slugify(annotated["name"])
    annotated["slug"] = slug
    annotated["is_anchor"] = is_anchor
    annotated["image_family_slug"] = image_fallback_slug or slug
    annotated["image"] = image_path_for(slug, image_fallback_slug)
    annotated["condition"] = annotated.get("condition") or "New"
    annotated["fulfillment"] = annotated.get("fulfillment") or "Standard"
    annotated["color"] = annotated.get("color")
    annotated["size"] = annotated.get("size")
    annotated["storage"] = annotated.get("storage")
    annotated["features"] = _coerce_string_list(annotated.get("features"), [], limit=4)
    annotated["tags"] = _coerce_string_list(annotated.get("tags"), [], limit=8)
    annotated["review_texts"] = _coerce_string_list(annotated.get("review_texts"), [], limit=3)
    annotated["pickup_address"] = annotated.get("pickup_address") or pickup_address_for(annotated)
    annotated["image_prompt"] = str(annotated.get("image_prompt") or _image_prompt_for(annotated)).strip()
    return annotated


def get_anchor_products() -> list[dict]:
    products = _load_anchor_seed_products()
    return [_annotate_product(product, is_anchor=True) for product in products]


def _variant_dimensions(category: str) -> list[str]:
    return VARIANT_DIMENSIONS.get(category, ["Standard", "Plus", "Pro", "Bundle", "XL", "Premium", "Limited"])


def _variant_modifiers(category: str) -> list[str]:
    return VARIANT_MODIFIERS.get(category, ["Core", "Premium", "Bundle", "Classic", "Studio", "Travel", "Pro"])


def _build_variant_name(anchor: dict, variant_index: int) -> str:
    dimensions = _variant_dimensions(anchor["category"])
    modifiers = _variant_modifiers(anchor["category"])
    dimension = dimensions[variant_index % len(dimensions)]
    modifier = modifiers[(variant_index // len(dimensions)) % len(modifiers)]
    return f"{anchor['name']} - {modifier} {dimension}"


def _build_variant_price(anchor: dict, variant_index: int) -> float:
    deltas = PRICE_DELTAS_BY_CATEGORY.get(anchor["category"], [0])
    delta = deltas[variant_index % len(deltas)]
    return round(max(4.99, anchor["price"] + delta), 2)


def _assign_variant_attributes(variant: dict, dimension: str) -> None:
    lowered_dimension = dimension.lower()
    category = variant["category"]
    variant["color"] = None
    variant["size"] = None
    variant["storage"] = None

    if category == "Clothing" and "/" in dimension:
        color_part, size_part = [part.strip() for part in dimension.split("/", 1)]
        variant["color"] = color_part
        variant["size"] = size_part
        return

    if category in {"Smartphones", "Laptops", "Accessories"}:
        storage_match = re.search(r"(\d+(?:gb|tb))", lowered_dimension)
        if storage_match:
            variant["storage"] = storage_match.group(1).upper()
        if category == "Laptops" and "/" in dimension:
            variant["size"] = dimension.split("/", 1)[0].strip()
        return

    if category == "Monitors":
        variant["size"] = dimension
        return

    if category == "Audio":
        if "bundle" not in lowered_dimension and "edition" not in lowered_dimension:
            variant["color"] = dimension
        return

    if category in {"Groceries", "Books", "Beauty", "Outdoor", "Home"}:
        variant["size"] = dimension


def _build_variant_product(anchor: dict, variant_index: int, new_id: int) -> dict:
    variant = copy.deepcopy(anchor)
    dimensions = _variant_dimensions(anchor["category"])
    modifiers = _variant_modifiers(anchor["category"])
    dimension = dimensions[variant_index % len(dimensions)]
    modifier = modifiers[(variant_index // len(dimensions)) % len(modifiers)]
    variant["id"] = new_id
    variant["name"] = _build_variant_name(anchor, variant_index)
    variant["price"] = _build_variant_price(anchor, variant_index)
    variant["rating"] = round(max(4.1, min(5.0, anchor["rating"] - 0.12 + ((variant_index % 6) * 0.04))), 1)
    variant["reviews"] = max(36, int(anchor["reviews"] * (0.12 + ((variant_index % 11) * 0.05))))
    variant["description"] = f"{anchor['description']} Variant configuration: {modifier.lower()} {dimension.lower()}."
    variant["features"] = list(dict.fromkeys([*anchor["features"][:3], f"{modifier} {dimension}"]))[:4]
    variant["tags"] = list(
        dict.fromkeys(
            [
                *anchor["tags"],
                modifier.lower(),
                dimension.lower(),
                anchor["brand"].lower(),
                anchor["category"].lower(),
            ]
        )
    )[:8]
    variant["inventory"] = 6 + ((variant_index * 7) % 58)
    variant["shipping_days"] = 1 + (variant_index % 5)
    variant["review_texts"] = [
        anchor["review_texts"][0],
        f"Picked the {modifier.lower()} {dimension.lower()} version and it matched the listing well.",
        f"Good value for the {dimension.lower()} configuration.",
    ]
    variant["condition"] = "New"
    variant["fulfillment"] = ["Standard", "Prime-like 2-Day", "Store Pickup"][variant_index % 3]
    _assign_variant_attributes(variant, dimension)
    return _annotate_product(variant, is_anchor=False, image_fallback_slug=anchor["slug"])


def _load_variant_overrides() -> dict[str, dict]:
    if not VARIANT_OVERRIDES_PATH.exists():
        return {}
    payload = json.loads(VARIANT_OVERRIDES_PATH.read_text(encoding="utf-8"))
    products = payload.get("products", [])
    return {item["slug"]: item for item in products if item.get("slug")}


def _apply_variant_overrides(products: list[dict]) -> list[dict]:
    overrides = _load_variant_overrides()
    if not overrides:
        return products
    updated: list[dict] = []
    for product in products:
        override = overrides.get(product["slug"])
        if override:
            original_slug = product["slug"]
            image_family_slug = product.get("image_family_slug")
            is_anchor = product.get("is_anchor", False)
            if override.get("name"):
                product["name"] = override["name"]
            if override.get("description"):
                product["description"] = override["description"]
            if override.get("tags"):
                product["tags"] = override["tags"]
            if override.get("review_texts"):
                product["review_texts"] = override["review_texts"]
            for field in ("color", "size", "storage", "fulfillment", "condition", "pickup_address"):
                if field in override:
                    product[field] = override[field]
            product = _annotate_product(product, is_anchor=is_anchor, image_fallback_slug=image_family_slug)
            product["slug"] = original_slug
            product["image_family_slug"] = image_family_slug
            product["image"] = image_path_for(original_slug, image_family_slug)
        updated.append(product)
    return updated


def get_catalog_products(target_count: int = TARGET_PRODUCT_COUNT) -> list[dict]:
    anchors = get_anchor_products()
    products = list(anchors)
    next_id = max(product["id"] for product in anchors) + 1
    variants_per_anchor = max(0, (target_count - len(anchors)) // len(anchors))
    extra_variant_index_by_anchor = {anchor["id"]: variants_per_anchor for anchor in anchors}

    for anchor in anchors:
        for variant_index in range(variants_per_anchor):
            products.append(_build_variant_product(anchor, variant_index, next_id))
            next_id += 1

    while len(products) < target_count:
        anchor = anchors[(len(products) - len(anchors)) % len(anchors)]
        variant_index = extra_variant_index_by_anchor[anchor["id"]]
        products.append(_build_variant_product(anchor, variant_index, next_id))
        extra_variant_index_by_anchor[anchor["id"]] += 1
        next_id += 1

    return _apply_variant_overrides(products[:target_count])


ANCHOR_PRODUCTS = get_anchor_products()
PRODUCT_CATALOG = get_catalog_products()
CATEGORIES = sorted({product["category"] for product in PRODUCT_CATALOG})
