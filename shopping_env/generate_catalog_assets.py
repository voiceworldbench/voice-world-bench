from __future__ import annotations

import html
import importlib
import os
from pathlib import Path

try:
    from . import catalog as catalog_module
except ImportError:
    import catalog as catalog_module


ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets" / "product-packshots"


CATEGORY_THEME = {
    "Laptops": ("#0f172a", "#334155", "#e2e8f0"),
    "Audio": ("#111827", "#4b5563", "#e5e7eb"),
    "Accessories": ("#0f172a", "#475569", "#e2e8f0"),
    "Monitors": ("#111827", "#1d4ed8", "#dbeafe"),
    "Smartphones": ("#111827", "#0ea5e9", "#e0f2fe"),
    "Clothing": ("#7c2d12", "#ea580c", "#ffedd5"),
    "Groceries": ("#14532d", "#22c55e", "#dcfce7"),
    "Home": ("#422006", "#d97706", "#fef3c7"),
    "Books": ("#4c1d95", "#8b5cf6", "#ede9fe"),
    "Gaming": ("#052e16", "#16a34a", "#dcfce7"),
    "Beauty": ("#881337", "#ec4899", "#fce7f3"),
    "Outdoor": ("#0f3d2e", "#0f766e", "#ccfbf1"),
}


def load_anchor_products() -> list[dict]:
    global catalog_module
    catalog_module = importlib.reload(catalog_module)
    return catalog_module.ANCHOR_PRODUCTS


def svg_wrap(inner: str, color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="800" height="800" viewBox="0 0 800 800" role="img" aria-label="{safe_title}">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{accent_bg}" />
      <stop offset="100%" stop-color="#ffffff" />
    </linearGradient>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="22" stdDeviation="22" flood-color="rgba(15,23,42,0.18)"/>
    </filter>
  </defs>
  <rect width="800" height="800" fill="url(#bg)"/>
  <rect x="48" y="48" width="704" height="704" rx="40" fill="rgba(255,255,255,0.8)" stroke="rgba(15,23,42,0.08)"/>
  <g filter="url(#shadow)">{inner}</g>
  <rect x="86" y="86" width="158" height="36" rx="18" fill="{color_a}"/>
  <text x="165" y="109" font-family="Inter, Arial, sans-serif" font-size="18" text-anchor="middle" fill="#ffffff" font-weight="700">{safe_subtitle}</text>
  <text x="86" y="650" font-family="Inter, Arial, sans-serif" font-size="34" fill="#0f172a" font-weight="700">{safe_title}</text>
  <text x="86" y="690" font-family="Inter, Arial, sans-serif" font-size="20" fill="#475569">{safe_subtitle}</text>
  <text x="86" y="724" font-family="Inter, Arial, sans-serif" font-size="18" fill="#64748b">Aligned local packshot generated for the shopping environment</text>
</svg>"""


def laptop_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="178" y="180" width="444" height="280" rx="26" fill="{color_a}"/>
    <rect x="198" y="200" width="404" height="240" rx="16" fill="url(#screen)"/>
    <defs>
      <linearGradient id="screen" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="{color_b}"/>
        <stop offset="100%" stop-color="#94a3b8"/>
      </linearGradient>
    </defs>
    <rect x="136" y="470" width="528" height="30" rx="15" fill="#cbd5e1"/>
    <rect x="256" y="500" width="288" height="18" rx="9" fill="#94a3b8"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def monitor_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="150" y="160" width="500" height="300" rx="24" fill="{color_a}"/>
    <rect x="176" y="186" width="448" height="248" rx="14" fill="{color_b}"/>
    <rect x="372" y="468" width="56" height="72" rx="10" fill="#475569"/>
    <rect x="306" y="540" width="188" height="24" rx="12" fill="#94a3b8"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def smartphone_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="280" y="130" width="240" height="470" rx="40" fill="{color_a}"/>
    <rect x="298" y="158" width="204" height="414" rx="28" fill="{color_b}"/>
    <circle cx="480" cy="208" r="16" fill="#111827"/>
    <circle cx="480" cy="254" r="12" fill="#1f2937"/>
    <rect x="366" y="146" width="68" height="8" rx="4" fill="#cbd5e1"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def earbuds_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="264" y="410" width="272" height="118" rx="50" fill="{color_b}"/>
    <path d="M286 290c0-72 44-116 104-116 58 0 102 44 102 104 0 56-30 98-74 116l-6 74h-66l-8-102c-32-18-52-44-52-76z" fill="{color_a}"/>
    <path d="M514 290c0-72-44-116-104-116-58 0-102 44-102 104 0 56 30 98 74 116l6 74h66l8-102c32-18 52-44 52-76z" fill="#e5e7eb" opacity="0.9"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def headphones_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M264 404v-82c0-98 62-164 136-164s136 66 136 164v82" fill="none" stroke="{color_a}" stroke-width="34" stroke-linecap="round"/>
    <rect x="220" y="372" width="88" height="160" rx="36" fill="{color_a}"/>
    <rect x="492" y="372" width="88" height="160" rx="36" fill="{color_a}"/>
    <rect x="238" y="396" width="52" height="112" rx="24" fill="{color_b}"/>
    <rect x="510" y="396" width="52" height="112" rx="24" fill="{color_b}"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def mouse_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M400 170c86 0 140 66 140 180 0 104-50 180-140 180s-140-76-140-180c0-114 54-180 140-180z" fill="{color_a}"/>
    <rect x="388" y="204" width="24" height="92" rx="12" fill="{color_b}"/>
    <path d="M400 170v132" stroke="#cbd5e1" stroke-width="10" stroke-linecap="round"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def camera_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="180" y="262" width="440" height="220" rx="28" fill="{color_a}"/>
    <rect x="246" y="224" width="112" height="48" rx="12" fill="{color_b}"/>
    <circle cx="400" cy="372" r="92" fill="#cbd5e1"/>
    <circle cx="400" cy="372" r="66" fill="{color_b}"/>
    <circle cx="400" cy="372" r="22" fill="#0f172a"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def backpack_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M310 228c0-56 38-94 90-94s90 38 90 94v28h-44v-18c0-34-20-54-46-54s-46 20-46 54v18h-44z" fill="{color_b}"/>
    <rect x="248" y="246" width="304" height="334" rx="42" fill="{color_a}"/>
    <rect x="308" y="318" width="184" height="110" rx="22" fill="{color_b}"/>
    <rect x="334" y="450" width="132" height="94" rx="18" fill="#e2e8f0" opacity="0.85"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def book_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="246" y="152" width="308" height="428" rx="18" fill="{color_a}"/>
    <rect x="270" y="152" width="32" height="428" fill="#f8fafc" opacity="0.75"/>
    <rect x="314" y="238" width="172" height="14" rx="7" fill="#e2e8f0"/>
    <rect x="314" y="274" width="198" height="14" rx="7" fill="#cbd5e1"/>
    <rect x="314" y="310" width="146" height="14" rx="7" fill="#e2e8f0"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def hoodie_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M304 226c20-56 52-86 96-86s76 30 96 86l62 48-38 64-40-28v236H320V310l-40 28-38-64 62-48z" fill="{color_a}"/>
    <path d="M356 214c12-20 26-30 44-30s32 10 44 30l-20 26h-48z" fill="{color_b}"/>
    <rect x="364" y="408" width="72" height="18" rx="9" fill="#cbd5e1"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def shirt_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M300 224l54-54h92l54 54 58 36-38 80-38-22v236H318V318l-38 22-38-80z" fill="{color_a}"/>
    <path d="M364 170c10 20 20 30 36 30s26-10 36-30" stroke="{color_b}" stroke-width="18" stroke-linecap="round"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def shoe_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M204 446c80 0 126-26 180-94l72 42c44 26 82 40 140 52v68H204c-32 0-58-26-58-58 0-6 2-10 6-10z" fill="{color_a}"/>
    <path d="M260 470h282" stroke="{color_b}" stroke-width="18" stroke-linecap="round"/>
    <path d="M314 390l34 20M362 378l34 20M410 370l34 20" stroke="#e2e8f0" stroke-width="10" stroke-linecap="round"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def grocery_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M314 186h172l44 334H270z" fill="{color_a}"/>
    <rect x="328" y="246" width="144" height="154" rx="18" fill="{color_b}"/>
    <circle cx="400" cy="478" r="38" fill="#dcfce7"/>
    <path d="M400 438c10-26 34-44 58-50-6 26-22 44-48 56" fill="#14532d"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def bottle_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="354" y="158" width="92" height="74" rx="20" fill="{color_b}"/>
    <rect x="292" y="224" width="216" height="312" rx="58" fill="{color_a}"/>
    <rect x="330" y="310" width="140" height="128" rx="22" fill="#fef3c7"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def appliance_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="268" y="182" width="264" height="358" rx="40" fill="{color_a}"/>
    <rect x="296" y="222" width="208" height="182" rx="24" fill="{color_b}"/>
    <circle cx="400" cy="470" r="34" fill="#e2e8f0"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def console_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <rect x="162" y="250" width="476" height="238" rx="34" fill="{color_a}"/>
    <rect x="206" y="286" width="388" height="166" rx="18" fill="{color_b}"/>
    <circle cx="244" cy="370" r="26" fill="#0f172a"/>
    <circle cx="556" cy="370" r="26" fill="#0f172a"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def moka_svg(color_a: str, color_b: str, accent_bg: str, title: str, subtitle: str) -> str:
    inner = f"""
    <path d="M314 202h172l38 180-124 138h-50L238 382z" fill="{color_a}"/>
    <path d="M524 276l54 28-28 58-44-24" fill="{color_b}"/>
    <rect x="340" y="164" width="120" height="36" rx="14" fill="{color_b}"/>
    """
    return svg_wrap(inner, color_a, color_b, accent_bg, title, subtitle)


def pick_renderer(product: dict):
    title = product["name"]
    category = product["category"]
    if category == "Laptops":
        return laptop_svg
    if category == "Monitors":
        return monitor_svg
    if category == "Smartphones":
        return smartphone_svg
    if category == "Books":
        return book_svg
    if category == "Gaming":
        return console_svg
    if category == "Groceries":
        if "olive oil" in title.lower():
            return bottle_svg
        return grocery_svg
    if category == "Home":
        if "moka" in title.lower():
            return moka_svg
        return appliance_svg
    if category == "Clothing":
        lowered = title.lower()
        if "hoodie" in lowered or "jacket" in lowered:
            return hoodie_svg
        if "jeans" in lowered:
            return shirt_svg
        if "air force" in lowered:
            return shoe_svg
        return shirt_svg
    if category == "Accessories":
        lowered = title.lower()
        if "mouse" in lowered:
            return mouse_svg
        if "camera" in lowered:
            return camera_svg
        if "backpack" in lowered:
            return backpack_svg
        return mouse_svg
    if category == "Audio":
        if "headphones" in title.lower():
            return headphones_svg
        return earbuds_svg
    if category == "Beauty":
        return bottle_svg
    if category == "Outdoor":
        lowered = title.lower()
        if "backpack" in lowered or "duffel" in lowered:
            return backpack_svg
        if "bottle" in lowered:
            return bottle_svg
        return appliance_svg
    return appliance_svg


def write_assets() -> None:
    os.makedirs(ASSET_DIR, exist_ok=True)
    for product in load_anchor_products():
        color_a, color_b, accent_bg = CATEGORY_THEME.get(product["category"], ("#0f172a", "#475569", "#e2e8f0"))
        renderer = pick_renderer(product)
        svg = renderer(color_a, color_b, accent_bg, product["name"], product["brand"])
        output_path = ASSET_DIR / f"{product['slug']}.svg"
        output_path.write_text(svg, encoding="utf-8")
        print(f"wrote {output_path}")


if __name__ == "__main__":
    write_assets()
