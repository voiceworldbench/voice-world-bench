from __future__ import annotations

import os
import sys
import time

try:
    from .catalog_refresh import build_client, generate_images, refresh_anchor_catalog, refresh_variant_text
    from .seed_db import seed
except ImportError:
    from catalog_refresh import build_client, generate_images, refresh_anchor_catalog, refresh_variant_text
    from seed_db import seed


TEXT_MODEL = os.environ.get("SHOPPING_GEMINI_TEXT_MODEL", "models/gemini-2.0-flash-lite-001")
IMAGE_MODEL = os.environ.get("SHOPPING_GEMINI_IMAGE_MODEL", "models/gemini-2.5-flash-image")
TEXT_LIMIT = int(os.environ.get("SHOPPING_GEMINI_TEXT_LIMIT", "980"))
TEXT_BATCH_SIZE = int(os.environ.get("SHOPPING_GEMINI_TEXT_BATCH_SIZE", "20"))
IMAGE_LIMIT = int(os.environ.get("SHOPPING_GEMINI_IMAGE_LIMIT", "980"))
ANCHOR_IMAGE_LIMIT = int(os.environ.get("SHOPPING_GEMINI_ANCHOR_IMAGE_LIMIT", "60"))


def log(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def main() -> int:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        log("Missing GEMINI_API_KEY / GOOGLE_API_KEY")
        return 1

    client = build_client()

    log(f"Starting anchor catalog refresh with {TEXT_MODEL}")
    refresh_anchor_catalog(client, TEXT_MODEL)
    log("Anchor catalog refresh complete")

    log("Reseeding DB after anchor catalog refresh")
    seed()

    log(f"Starting variant text refresh with {TEXT_MODEL}")
    refresh_variant_text(client, TEXT_MODEL, TEXT_LIMIT, TEXT_BATCH_SIZE)
    log("Variant text refresh complete")

    log("Reseeding DB after text refresh")
    seed()

    log(f"Starting anchor image refresh with {IMAGE_MODEL}")
    generate_images(
        client,
        IMAGE_MODEL,
        ANCHOR_IMAGE_LIMIT,
        "1:1",
        anchors_only=True,
        variants_only=False,
        priority_only=False,
        priority_count=0,
    )
    log("Anchor image refresh complete")

    log(f"Starting full variant image refresh with {IMAGE_MODEL}")
    generate_images(
        client,
        IMAGE_MODEL,
        IMAGE_LIMIT,
        "1:1",
        anchors_only=False,
        variants_only=True,
        priority_only=False,
        priority_count=0,
    )
    log("Variant image refresh complete")

    log("Reseeding DB after image refresh")
    seed()
    log("Full Gemini catalog refresh finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
