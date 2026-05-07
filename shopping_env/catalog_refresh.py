from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import time

from google import genai
from google.genai import types

try:
    from . import catalog as catalog_module
    from .catalog_seed import CATEGORY_BRAND_TARGETS
except ImportError:
    import catalog as catalog_module
    from catalog_seed import CATEGORY_BRAND_TARGETS


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "generated"


def get_catalog_module(refresh: bool = False):
    global catalog_module
    if refresh:
        catalog_module = importlib.reload(catalog_module)
    return catalog_module


def build_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before using catalog_refresh.py")
    return genai.Client(api_key=api_key)


def chunked(items: list[dict], size: int) -> list[list[dict]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def call_with_rate_limit(fn):
    attempts = 0
    while True:
        attempts += 1
        try:
            return fn()
        except Exception as exc:
            if "429" not in repr(exc) or attempts >= 6:
                raise
            wait_seconds = 65
            print(f"rate limited; sleeping {wait_seconds}s before retry", flush=True)
            time.sleep(wait_seconds)


def load_variant_overrides() -> dict[str, dict]:
    path = get_catalog_module().VARIANT_OVERRIDES_PATH
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {item["slug"]: item for item in payload.get("products", []) if item.get("slug")}


def write_variant_overrides(overrides: dict[str, dict]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ordered = [overrides[key] for key in sorted(overrides)]
    payload = {"products": ordered}
    path = get_catalog_module().VARIANT_OVERRIDES_PATH
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _extract_json_candidate(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return stripped[start : end + 1]
    return stripped


def parse_json_response(text: str) -> dict:
    candidate = _extract_json_candidate(text)
    return json.loads(candidate)


def needs_variant_refresh(item: dict) -> bool:
    reviews = item.get("review_texts")
    return not (
        item.get("name")
        and item.get("description")
        and isinstance(item.get("tags"), list)
        and isinstance(reviews, list)
        and len(reviews) == 3
    )


def extract_image_bytes_from_response(response) -> bytes | None:
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            inline_data = getattr(part, "inline_data", None)
            if inline_data and getattr(inline_data, "data", None):
                return inline_data.data
    return None


def collect_response_text(response) -> str:
    chunks: list[str] = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            text = getattr(part, "text", None)
            if text:
                chunks.append(text)
    return "\n".join(chunks).strip()


def select_products(limit: int, anchors_only: bool, variants_only: bool, priority_only: bool, priority_count: int) -> list[dict]:
    module = get_catalog_module(refresh=True)
    if anchors_only:
        source = module.ANCHOR_PRODUCTS
    elif variants_only:
        source = [product for product in module.PRODUCT_CATALOG if not product.get("is_anchor")]
    else:
        source = module.PRODUCT_CATALOG

    if priority_only:
        variants = [product for product in source if not product.get("is_anchor")]
        variants.sort(key=lambda item: (item.get("reviews", 0), item.get("inventory", 0), item.get("rating", 0.0)), reverse=True)
        source = variants[:priority_count]

    return source[:limit]


def refresh_anchor_catalog(client: genai.Client, model: str) -> Path:
    category_plan = [{"category": category, "brands": brands} for category, brands in CATEGORY_BRAND_TARGETS.items()]
    expected_count = sum(len(entry["brands"]) for entry in category_plan)
    prompt = (
        "Generate a balanced e-commerce anchor catalog for a shopping environment. Return strict JSON only with "
        "a top-level key 'products'. Generate exactly one product per brand listed in the category plan, keeping the "
        "category and brand exactly as provided. Produce realistic mainstream retail items across consumer tech, home, "
        "fashion, beauty, grocery, books, and outdoor categories.\n\n"
        "Each product object must contain these fields: "
        "id, name, brand, category, price, rating, reviews, description, features, tags, inventory, shipping_days, review_texts.\n"
        "Constraints:\n"
        "- Output exactly "
        f"{expected_count} products.\n"
        "- ids must be sequential integers starting at 1.\n"
        "- name must be a realistic retail product name, not a placeholder.\n"
        "- price must reflect the category and brand realistically.\n"
        "- rating must be between 4.2 and 5.0.\n"
        "- reviews must be a realistic integer review count.\n"
        "- features must be exactly 4 concise strings.\n"
        "- tags must be exactly 5 concise search terms.\n"
        "- inventory must be between 12 and 120.\n"
        "- shipping_days must be between 1 and 4.\n"
        "- review_texts must be exactly 3 short realistic customer review snippets.\n\n"
        f"CATEGORY_PLAN:\n{json.dumps(category_plan, ensure_ascii=False, indent=2)}"
    )
    response = call_with_rate_limit(
        lambda: client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.5),
        )
    )
    payload = parse_json_response(response.text)
    products = payload.get("products")
    if not isinstance(products, list) or len(products) != expected_count:
        raise ValueError(f"Expected {expected_count} generated anchor products, got {0 if not isinstance(products, list) else len(products)}")
    output_path = get_catalog_module().ANCHOR_CATALOG_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"products": products}, ensure_ascii=False, indent=2), encoding="utf-8")
    get_catalog_module(refresh=True)
    return output_path


def refresh_metadata(client: genai.Client, model: str, limit: int, anchors_only: bool) -> Path:
    module = get_catalog_module(refresh=True)
    source = module.ANCHOR_PRODUCTS if anchors_only else module.PRODUCT_CATALOG
    subset = source[:limit]
    prompt = (
        "You are improving an e-commerce catalog. For each product, rewrite the description into a concise, "
        "realistic retail style and suggest 5 search tags. Return strict JSON with a top-level key 'products'. "
        "Each item must contain: id, short_name, description, tags.\n\n"
        f"INPUT:\n{json.dumps(subset, ensure_ascii=False)}"
    )
    response = call_with_rate_limit(
        lambda: client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3),
        )
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "catalog_metadata.json"
    output_path.write_text(response.text, encoding="utf-8")
    return output_path


def refresh_variant_text(client: genai.Client, model: str, limit: int, batch_size: int) -> Path:
    module = get_catalog_module(refresh=True)
    variants = [product for product in module.PRODUCT_CATALOG if not product.get("is_anchor")][:limit]
    existing = load_variant_overrides()
    pending_variants = [product for product in variants if needs_variant_refresh(existing.get(product["slug"], {}))]

    for batch in chunked(pending_variants, batch_size):
        request_items = [
            {
                "slug": item["slug"],
                "name": item["name"],
                "brand": item["brand"],
                "category": item["category"],
                "description": item["description"],
                "tags": item["tags"],
                "color": item.get("color"),
                "size": item.get("size"),
                "storage": item.get("storage"),
                "fulfillment": item.get("fulfillment"),
                "condition": item.get("condition"),
                "review_texts": item.get("review_texts"),
            }
            for item in batch
        ]
        prompt = (
            "You are improving generated marketplace listings for product variants. Keep each item clearly tied to its "
            "base product so search queries still work. Return strict JSON with top-level key 'products'. "
            "For each input item return: slug, name, description, tags, color, size, storage, fulfillment, condition, review_texts. "
            "review_texts must be a list of exactly 3 short realistic customer review snippets. "
            "Names must stay realistic and concise, and should still include the original product family name.\n\n"
            f"INPUT:\n{json.dumps(request_items, ensure_ascii=False)}"
        )
        payload = None
        last_exc = None
        for attempt in range(1, 4):
            response = call_with_rate_limit(
                lambda: client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
                )
            )
            try:
                payload = parse_json_response(response.text)
                break
            except json.JSONDecodeError as exc:
                last_exc = exc
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                bad_path = OUTPUT_DIR / f"bad_variant_text_batch_{batch[0]['slug']}_{batch[-1]['slug']}_attempt{attempt}.txt"
                bad_path.write_text(response.text or "", encoding="utf-8")
                print(
                    f"malformed JSON for batch {batch[0]['slug']}..{batch[-1]['slug']} "
                    f"on attempt {attempt}; saved raw response to {bad_path}: {exc}",
                    flush=True,
                )
        if payload is None:
            print(
                f"skipping batch {batch[0]['slug']}..{batch[-1]['slug']} after repeated JSON parse failures: {last_exc}",
                flush=True,
            )
            continue
        for item in payload.get("products", []):
            slug = item.get("slug")
            if slug:
                existing[slug] = item
        write_variant_overrides(existing)
        print(f"processed variant text batch ending with {batch[-1]['slug']}", flush=True)

    return write_variant_overrides(existing)


def generate_images(
    client: genai.Client,
    model: str,
    limit: int,
    aspect_ratio: str,
    anchors_only: bool,
    variants_only: bool,
    priority_only: bool,
    priority_count: int,
) -> Path:
    output_dir = ROOT / "assets" / "product-packshots"
    output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = OUTPUT_DIR / "image_failures"
    failure_dir.mkdir(parents=True, exist_ok=True)
    source = select_products(limit, anchors_only, variants_only, priority_only, priority_count)
    for product in source:
        output_path = output_dir / f"{product['slug']}.png"
        if output_path.exists():
            print(f"skip {output_path}", flush=True)
            continue
        try:
            if "imagen" in model:
                response = call_with_rate_limit(
                    lambda: client.models.generate_images(
                        model=model,
                        prompt=product["image_prompt"],
                        config=types.GenerateImagesConfig(
                            numberOfImages=1,
                            aspectRatio=aspect_ratio,
                            outputMimeType="image/png",
                        ),
                    )
                )
                generated_images = getattr(response, "generated_images", None) or []
                if not generated_images:
                    raise RuntimeError(f"No image returned for {product['name']}")
                generated_images[0].image.save(output_path)
            else:
                prompt_attempts = [
                    product["image_prompt"],
                    f"{product['image_prompt']} Return only a single product image with no text, caption, explanation, or markdown.",
                    (
                        f"Create a clean retail product photo for {product['name']} by {product['brand']}. "
                        "Single packaged product only. White studio background. No text or labels outside the product packaging."
                    ),
                ]
                image_bytes = None
                last_text = ""
                for attempt, prompt in enumerate(prompt_attempts, start=1):
                    response = call_with_rate_limit(
                        lambda prompt=prompt: client.models.generate_content(
                            model=model,
                            contents=prompt,
                            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
                        )
                    )
                    image_bytes = extract_image_bytes_from_response(response)
                    if image_bytes:
                        break
                    last_text = collect_response_text(response)
                    failure_path = failure_dir / f"{product['slug']}_attempt{attempt}.txt"
                    failure_path.write_text(
                        f"prompt:\n{prompt}\n\nresponse_text:\n{last_text}\n",
                        encoding="utf-8",
                    )
                    print(
                        f"no image bytes for {product['slug']} on attempt {attempt}; saved debug to {failure_path}",
                        flush=True,
                    )
                if not image_bytes:
                    print(
                        f"skipping {product['slug']} after repeated empty image responses"
                        + (f": {last_text}" if last_text else ""),
                        flush=True,
                    )
                    continue
                output_path.write_bytes(image_bytes)
            print(f"wrote {output_path}", flush=True)
        except Exception as exc:
            failure_path = failure_dir / f"{product['slug']}_error.txt"
            failure_path.write_text(repr(exc), encoding="utf-8")
            print(f"skipping {product['slug']} after generation error: {exc}", flush=True)
            continue
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini-powered shopping catalog refresh utility.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--refresh-anchor-catalog", action="store_true")
    parser.add_argument("--refresh-metadata", action="store_true")
    parser.add_argument("--refresh-variant-text", action="store_true")
    parser.add_argument("--generate-images", action="store_true")
    parser.add_argument("--anchors-only", action="store_true")
    parser.add_argument("--variants-only", action="store_true")
    parser.add_argument("--priority-only", action="store_true")
    parser.add_argument("--priority-count", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--text-model", type=str, help="Gemini text model to use.")
    parser.add_argument("--image-model", type=str, help="Gemini image model to use.")
    parser.add_argument("--aspect-ratio", type=str, default="1:1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not any([args.refresh_anchor_catalog, args.refresh_metadata, args.refresh_variant_text, args.generate_images]):
        raise SystemExit(
            "Select at least one of --refresh-anchor-catalog, --refresh-metadata, --refresh-variant-text, or --generate-images"
        )
    client = build_client()
    module = get_catalog_module(refresh=True)
    effective_limit = args.limit or len(module.PRODUCT_CATALOG)
    if args.refresh_anchor_catalog:
        if not args.text_model:
            raise SystemExit("--text-model is required with --refresh-anchor-catalog")
        output_path = refresh_anchor_catalog(client, args.text_model)
        print(f"anchor catalog written to {output_path}")
    if args.refresh_metadata:
        if not args.text_model:
            raise SystemExit("--text-model is required with --refresh-metadata")
        output_path = refresh_metadata(client, args.text_model, effective_limit, args.anchors_only)
        print(f"metadata written to {output_path}")
    if args.refresh_variant_text:
        if not args.text_model:
            raise SystemExit("--text-model is required with --refresh-variant-text")
        output_path = refresh_variant_text(client, args.text_model, effective_limit, args.batch_size)
        print(f"variant overrides written to {output_path}")
    if args.generate_images:
        if not args.image_model:
            raise SystemExit("--image-model is required with --generate-images")
        output_dir = generate_images(
            client,
            args.image_model,
            effective_limit,
            args.aspect_ratio,
            args.anchors_only,
            args.variants_only,
            args.priority_only,
            args.priority_count,
        )
        print(f"images written to {output_dir}")


if __name__ == "__main__":
    main()
