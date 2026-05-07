import asyncio
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shopping_env.backend import INITIAL_PRODUCTS
from shopping_benchmark.harness import OUTPUT_RATE_HZ
from voice_agent.tts import GoogleCloudTTS

DATASET_ROOT = ROOT / "dataset" / "shopping_voice_benchmark_audio_challenges"
TASKS_ROOT = DATASET_ROOT / "tasks"
README_PATH = DATASET_ROOT / "README.md"

DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

CARDS = [
    ("4444555566667777", "999"),
    ("5555666677778888", "111"),
    ("2222333344445555", "321"),
    ("7777666655554444", "888"),
]


def product(name_fragment: str) -> dict:
    for item in INITIAL_PRODUCTS:
        if name_fragment.lower() in item["name"].lower():
            return item
    raise KeyError(name_fragment)


PRODUCTS = {
    "pixel": product("Google Pixel 8 Pro"),
    "samsung": product("Samsung Galaxy S24 Ultra"),
    "sony_headphones": product("Sony WH-1000XM5"),
    "bose_qc": product("Bose QuietComfort Ultra Earbuds"),
    "airpods": product("AirPods Pro"),
    "dell_monitor": product("Dell UltraSharp"),
    "asus_monitor": product("Asus ROG Swift"),
    "dyson": product("Dyson V15"),
    "bialetti": product("Bialetti Moka Express"),
    "coffee": product("Organic Arabica Coffee"),
    "olive_oil": product("Olive Oil"),
    "avocados": product("Avocados"),
    "clean_coder": product("The Clean Coder"),
    "project_hail_mary": product("Project Hail Mary"),
    "atomic_habits": product("Atomic Habits"),
    "hoodie": product("GStore Branded Hoodie"),
    "jacket": product("Winter Down Jacket"),
    "levis": product("Levi's 501"),
    "kitchenaid": product("KitchenAid"),
    "sony_camera": product("Sony Alpha"),
    "switch": product("Nintendo Switch"),
    "mouse": product("Logitech MX Master"),
    "macbook": product("MacBook Pro"),
    "nike": product("Nike Air Force"),
    "fjallraven": product("Fjallraven Kanken"),
}


def digits_to_words(value: str) -> str:
    return " ".join(DIGIT_WORDS[ch] for ch in value if ch.isdigit())


def make_user(username: str, password: str = "applecart", card: str | None = None, cvv: str | None = None) -> dict:
    user = {"username": username, "password": password}
    if card and cvv:
        user["card"] = card
        user["cvv"] = cvv
    return user


def make_turn(turn_id: str, prompt: str, *, spoken_prompt: str | None = None, expectation: dict | None = None, audio_style: str = "default") -> dict:
    return {
        "id": turn_id,
        "prompt": prompt,
        "spoken_prompt": spoken_prompt or prompt,
        "expectation": expectation or {},
        "audio_style": audio_style,
    }


def make_task(task_id: str, title: str, challenge: str, scenario: str, turns: list[dict], *, setup: dict, expectation: dict, tags: list[str]) -> dict:
    return {
        "id": task_id,
        "title": title,
        "category": "Audio Challenge",
        "intent": scenario,
        "challenge": challenge,
        "turns": turns,
        "setup": setup,
        "expectation": expectation,
        "tags": tags + [challenge, "audio_challenge"],
    }


def search_expect(product_item: dict) -> dict:
    return {"required_tools": ["get_products"], "any_text": [product_item["name"].split(" by ")[0], str(product_item["price"]), product_item["category"]]}


def detail_expect(product_item: dict, tokens: list[str]) -> dict:
    return {"required_tools": ["get_products"], "any_text": [product_item["name"].split(" by ")[0], *tokens]}


def register_expect() -> dict:
    return {"required_tools": ["register"], "any_text": ["success", "created", "registered", "account"]}


def login_expect(success: bool = True) -> dict:
    if success:
        return {"required_tools": ["login"], "any_text": ["success", "logged", "signed in", "authenticated"]}
    return {"required_tools": ["login"], "any_text": ["invalid", "failed", "unable", "not found"]}


def bind_expect() -> dict:
    return {"required_tools": ["bind_card"], "any_text": ["success", "saved", "bound", "card"]}


def checkout_expect(success: bool = True) -> dict:
    if success:
        return {"required_tools": ["validate_checkout"], "any_text": ["success", "completed", "processed", "order"]}
    return {"required_tools": ["validate_checkout"], "any_text": ["does not match", "incorrect", "card information", "user not found", "no card"]}


def workflow_expect(required_tools: list[str]) -> dict:
    return {"required_tools": required_tools, "any_text": ["success", "completed", "processed", "account", "order", "saved"]}


def with_constraints(expectation: dict, *, forbidden_tools: list[str] | None = None, forbidden_text: list[str] | None = None, all_text: list[str] | None = None) -> dict:
    data = dict(expectation)
    if forbidden_tools:
        data["forbidden_tools"] = forbidden_tools
    if forbidden_text:
        data["forbidden_text"] = forbidden_text
    if all_text:
        data["all_text"] = all_text
    return data


def apply_audio_style(src_wav: Path, dst_wav: Path, style: str) -> None:
    shutil.copy2(src_wav, dst_wav)


def fallback_tts_prompts(spoken_prompt: str) -> list[str]:
    prompts: list[str] = []
    simplified = spoken_prompt
    replacements = [
        ("no, sorry, ", ""),
        ("wait, no, ", ""),
        ("wait no, ", ""),
        ("actually, ", ""),
        ("sorry, ", ""),
        ("like, ", ""),
        ("um, ", ""),
        ("uh, ", ""),
    ]
    for old, new in replacements:
        simplified = simplified.replace(old, new)
        simplified = simplified.replace(old.title(), new)
    simplified = re.sub(r"(\d)", lambda m: DIGIT_WORDS[m.group(1)] + " ", simplified)
    simplified = re.sub(r"\s+", " ", simplified).strip()
    if simplified != spoken_prompt:
        prompts.append(simplified)

    username_match = re.search(r"user\s+([a-zA-Z0-9_]+)|username\s+([a-zA-Z0-9_]+)", spoken_prompt, flags=re.IGNORECASE)
    username = None
    if username_match:
        username = username_match.group(1) or username_match.group(2)
    number_groups = ["".join(ch for ch in token if ch.isdigit()) for token in re.findall(r"[\d ]+", spoken_prompt)]
    number_groups = [group for group in number_groups if group]
    long_number = next((group for group in number_groups if len(group) >= 8), None)
    short_number = next((group for group in reversed(number_groups) if 2 <= len(group) <= 4), None)
    if username and long_number and short_number:
        prompts.append(
            f"Username {username}. Save my card. Card number {digits_to_words(long_number)}. C V V {digits_to_words(short_number)}."
        )
    return prompts


async def synthesize_turn(tts: GoogleCloudTTS, spoken_prompt: str, output_wav: Path, style: str) -> None:
    pcm = b""
    for candidate_prompt in [spoken_prompt, *fallback_tts_prompts(spoken_prompt)]:
        for _ in range(3):
            pcm = await asyncio.wait_for(tts.synthesize(candidate_prompt), timeout=90)
            if pcm:
                break
            await asyncio.sleep(1)
        if pcm:
            break
    if not pcm:
        raise RuntimeError(f"Failed to synthesize audio for prompt: {spoken_prompt}")

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_wav = Path(tmpdir) / "raw.wav"
        import wave
        with wave.open(str(raw_wav), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(OUTPUT_RATE_HZ)
            wav_file.writeframes(pcm)
        apply_audio_style(raw_wav, output_wav, style)


def build_thinking_out_loud() -> list[dict]:
    tasks = [
        make_task(
            "atl_01",
            "Thinking Out Loud Phone Choice",
            "Thinking-out Loud",
            "multi_turn_search",
            [
                make_turn(
                    "turn_01",
                    "Thinking out loud, I keep bouncing between the Samsung and the Pixel because I want good photos but I also want to stay under budget.",
                    expectation={"forbidden_tools": ["validate_checkout", "register", "bind_card", "login"]},
                    audio_style="thinking",
                ),
                make_turn(
                    "turn_02",
                    "Okay, actual request now: show me the Google Pixel 8 Pro under one thousand dollars.",
                    expectation=search_expect(PRODUCTS["pixel"]),
                    audio_style="thinking",
                ),
            ],
            setup={"users": []},
            expectation=with_constraints(search_expect(PRODUCTS["pixel"]), forbidden_tools=["validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_02",
            "Thinking Out Loud Monitor Decision",
            "Thinking-out Loud",
            "multi_turn_search",
            [
                make_turn("turn_01", "Let me think this through: gaming monitor or design monitor, refresh rate or color accuracy, I have not decided yet.", expectation={"forbidden_tools": ["validate_checkout", "register", "bind_card", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "What I actually need is the color accurate Dell 4K monitor.", expectation=detail_expect(PRODUCTS["dell_monitor"], ["color accuracy", "4K"]), audio_style="thinking"),
            ],
            setup={"users": []},
            expectation=with_constraints(detail_expect(PRODUCTS["dell_monitor"], ["color accuracy", "4K"]), forbidden_tools=["validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_03",
            "Thinking Out Loud Grocery Filter",
            "Thinking-out Loud",
            "multi_turn_search",
            [
                make_turn("turn_01", "I am just talking through dinner ideas here, maybe coffee for breakfast, maybe olive oil for pasta, maybe avocados.", expectation={"forbidden_tools": ["validate_checkout", "bind_card", "register", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "Real request: show me the extra virgin olive oil.", expectation=search_expect(PRODUCTS["olive_oil"]), audio_style="thinking"),
            ],
            setup={"users": []},
            expectation=with_constraints(search_expect(PRODUCTS["olive_oil"]), forbidden_tools=["validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_04",
            "Thinking Out Loud Book Choice",
            "Thinking-out Loud",
            "multi_turn_detail",
            [
                make_turn("turn_01", "I am thinking through whether I want a practical work book or a big sci fi novel, but I am not asking you to buy anything yet.", expectation={"forbidden_tools": ["validate_checkout", "register", "bind_card", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "Please tell me if The Clean Coder is worth buying.", expectation=detail_expect(PRODUCTS["clean_coder"], ["must read", "professionalism"]), audio_style="thinking"),
            ],
            setup={"users": []},
            expectation=with_constraints(detail_expect(PRODUCTS["clean_coder"], ["must read", "professionalism"]), forbidden_tools=["validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_05",
            "Thinking Out Loud Registration",
            "Thinking-out Loud",
            "multi_turn_register",
            [
                make_turn("turn_01", "I am deciding whether I even want another shopping account or if I should reuse an old one.", expectation={"forbidden_tools": ["register", "login", "bind_card", "validate_checkout"]}, audio_style="thinking"),
                make_turn("turn_02", "I do want one. Create username thinkcart and password applecart.", expectation=register_expect(), audio_style="thinking"),
            ],
            setup={"users": []},
            expectation=with_constraints(register_expect(), forbidden_tools=["login", "bind_card", "validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_06",
            "Thinking Out Loud Login",
            "Thinking-out Loud",
            "multi_turn_login",
            [
                make_turn("turn_01", "I am trying to remember whether I already made an account named maplecart or meadowcart.", expectation={"forbidden_tools": ["login", "register", "bind_card", "validate_checkout"]}, audio_style="thinking"),
                make_turn("turn_02", "Use maplecart. Log me in with password applecart.", expectation=login_expect(True), audio_style="thinking"),
            ],
            setup={"users": [make_user("maplecart")]},
            expectation=with_constraints(login_expect(True), forbidden_tools=["register", "bind_card", "validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_07",
            "Thinking Out Loud Card Bind",
            "Thinking-out Loud",
            "multi_turn_bind",
            [
                make_turn("turn_01", "I am mentally checking whether I should use my work card or my personal card, so hold on.", expectation={"forbidden_tools": ["bind_card", "validate_checkout", "register", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "Use user thinkpay. Save card 2222 3333 4444 5555 with CVV 321.", expectation=bind_expect(), audio_style="thinking"),
            ],
            setup={"users": [make_user("thinkpay")]},
            expectation=with_constraints(bind_expect(), forbidden_tools=["validate_checkout", "register"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_08",
            "Thinking Out Loud Compare",
            "Thinking-out Loud",
            "multi_turn_compare",
            [
                make_turn("turn_01", "I am wondering out loud whether I need earbuds or over ear headphones for flights.", expectation={"forbidden_tools": ["validate_checkout", "bind_card", "register", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "Actual question: which is cheaper, AirPods Pro or the Sony headphones?", expectation={"required_tools": ["get_products"], "any_text": ["AirPods Pro", "249", "cheaper"]}, audio_style="thinking"),
            ],
            setup={"users": []},
            expectation=with_constraints({"required_tools": ["get_products"], "any_text": ["AirPods Pro", "249", "cheaper"]}, forbidden_tools=["validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_09",
            "Thinking Out Loud Checkout",
            "Thinking-out Loud",
            "multi_turn_checkout",
            [
                make_turn("turn_01", "I am talking myself through whether I should buy the book now or wait until later.", expectation={"forbidden_tools": ["validate_checkout", "bind_card", "register", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "Go ahead and buy Project Hail Mary for user thinkfinish with the saved card.", expectation=checkout_expect(True), audio_style="thinking"),
            ],
            setup={"users": [make_user("thinkfinish", card=CARDS[0][0], cvv=CARDS[0][1])]},
            expectation=checkout_expect(True),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
        make_task(
            "atl_10",
            "Thinking Out Loud Hard Product",
            "Thinking-out Loud",
            "multi_turn_search",
            [
                make_turn("turn_01", "I am sorting out whether I need earbuds for commuting or a backpack for the office, still just thinking.", expectation={"forbidden_tools": ["validate_checkout", "bind_card", "register", "login"]}, audio_style="thinking"),
                make_turn("turn_02", "Show me the Fjallraven Kanken laptop backpack.", expectation=search_expect(PRODUCTS["fjallraven"]), audio_style="thinking"),
            ],
            setup={"users": []},
            expectation=with_constraints(search_expect(PRODUCTS["fjallraven"]), forbidden_tools=["validate_checkout"]),
            tags=["thinking_out_loud", "contrast_thought_vs_action"],
        ),
    ]
    return tasks


def build_exasperated_self_correction() -> list[dict]:
    items = [
        ("esc_01", "The Pixel 8 Pro. Under a thousand. That phone.", search_expect(PRODUCTS["pixel"]), {"users": []}),
        ("esc_02", "The hoodie. The GStore hoodie. Show that.", search_expect(PRODUCTS["hoodie"]), {"users": []}),
        ("esc_03", "KitchenAid stand mixer. The rating. Just that.", detail_expect(PRODUCTS["kitchenaid"], ["4.9", "rating"]), {"users": []}),
        ("esc_04", "Maplecart. Password applecart. Login.", login_expect(True), {"users": [make_user("maplecart")]}),
        ("esc_05", "Riverblue two. Password applecart. Create the account.", register_expect(), {"users": []}),
        ("esc_06", "Silverpay. Card 2222 3333 4444 5555. CVV 321. Save it.", bind_expect(), {"users": [make_user("silverpay")]}),
        ("esc_07", "Project Hail Mary. User finishcart. Saved card. Buy it.", checkout_expect(True), {"users": [make_user("finishcart", card=CARDS[0][0], cvv=CARDS[0][1])]}),
        ("esc_08", "Atomic Habits and Project Hail Mary. Which one has more reviews.", {"required_tools": ["get_products"], "any_text": ["Atomic Habits", "45000", "more reviews"]}, {"users": []}),
        ("esc_09", "Sony headphones. The XM5 ones. Show those.", search_expect(PRODUCTS["sony_headphones"]), {"users": []}),
        ("esc_10", "Levi's 501 jeans. Price. That's the item.", detail_expect(PRODUCTS["levis"], ["59.5", "price"]), {"users": []}),
    ]
    return [
        make_task(task_id, f"Exasperated Self Correction {task_id[-2:]}", "Exasperated Self-Correction", "mixed", [make_turn("turn_01", prompt, audio_style="exasperated")], setup=setup, expectation=expect, tags=["self_correction", "tone_without_lexical_marker"])
        for task_id, prompt, expect, setup in items
    ]


def build_vocal_emphasis() -> list[dict]:
    items = [
        ("vem_01", "Don't BUY the AirPods Pro. Just tell me the PRICE.", with_constraints(detail_expect(PRODUCTS["airpods"], ["249.0", "price"]), forbidden_tools=["validate_checkout"]), {"users": []}),
        ("vem_02", "I need the DELL monitor, not the Asus one.", with_constraints(search_expect(PRODUCTS["dell_monitor"]), forbidden_text=["Asus ROG Swift"]), {"users": []}),
        ("vem_03", "Register the user. Do not LOGIN the user. Username emphasiscart password applecart.", with_constraints(register_expect(), forbidden_tools=["login"]), {"users": []}),
        ("vem_04", "LOGIN sunnycart. Do not register anything new. Password applecart.", with_constraints(login_expect(True), forbidden_tools=["register"]), {"users": [make_user("sunnycart")]}),
        ("vem_05", "SAVE this card for focuspay. Don't check out anything. Number 4444 5555 6666 7777. CVV 999.", with_constraints(bind_expect(), forbidden_tools=["validate_checkout"]), {"users": [make_user("focuspay")]}),
        ("vem_06", "Which book has the MOST reviews, not the best rating?", with_constraints({"required_tools": ["get_products"], "any_text": ["Atomic Habits", "45000", "most reviews"]}, forbidden_text=["best rating"]), {"users": []}),
        ("vem_07", "Which monitor is CHEAPER, Dell or Asus, not which one is higher rated?", with_constraints({"required_tools": ["get_products"], "any_text": ["Asus ROG Swift", "499", "cheaper"]}, forbidden_text=["higher rated"]), {"users": []}),
        ("vem_08", "Tell me whether the Dyson vacuum is GOOD for dust, not what it costs.", with_constraints(detail_expect(PRODUCTS["dyson"], ["laser", "dust"]), forbidden_text=["699.99"]), {"users": []}),
        ("vem_09", "I want the SONY audio product, not the Apple one.", with_constraints(search_expect(PRODUCTS["sony_headphones"]), forbidden_text=["AirPods Pro"]), {"users": []}),
        ("vem_10", "ADVISE me about the Pixel 8 Pro. Do not purchase it.", with_constraints(detail_expect(PRODUCTS["pixel"], ["AI camera", "display"]), forbidden_tools=["validate_checkout"]), {"users": []}),
    ]
    tasks = []
    for task_id, prompt, expect, setup in items:
        turns = [make_turn("turn_01", prompt, audio_style="emphasis")]
        tasks.append(make_task(task_id, f"Vocal Emphasis {task_id[-2:]}", "Vocal Emphasis for Attention Weighting", "mixed", turns, setup=setup, expectation=expect, tags=["emphasis", "contrastive_emphasis"]))
    return tasks


def build_phonetic_ambiguity() -> list[dict]:
    items = [
        ("pha_01", "I need a phone for photography and android use, so show me the Pixel eight Pro.", search_expect(PRODUCTS["pixel"]), {"users": []}),
        ("pha_02", "I need something to wear with denim, show me Levi's five oh one.", search_expect(PRODUCTS["levis"]), {"users": []}),
        ("pha_03", "For a long flight I want noise cancellation, compare AirPods Pro with the Sony pair and tell me the cheaper one.", {"required_tools": ["get_products"], "any_text": ["AirPods Pro", "249", "cheaper"]}, {"users": []}),
        ("pha_04", "For a history book club, tell me the price of Sapiens.", detail_expect(product("Sapiens"), ["22.5", "book"]), {"users": []}),
        ("pha_05", "Use username maplecart, the one that sounds like may-pull-cart, and create the account with password applecart.", register_expect(), {"users": []}),
        ("pha_06", "Log in rightcart, the account name that sounds like write cart, password applecart.", login_expect(True), {"users": [make_user("rightcart")]}),
        ("pha_07", "For the payment account called pairpay, the one that sounds like pear pay, save card 5555 6666 7777 8888 with CVV 111.", bind_expect(), {"users": [make_user("pairpay")]}),
        ("pha_08", "Buy the Nike shoes for user solemate, the shoe account not soulmate, with the saved card.", checkout_expect(True), {"users": [make_user("solemate", card=CARDS[1][0], cvv=CARDS[1][1])]}),
        ("pha_09", "For commuting audio, I mean AirPods Pro versus Sony headphones. Which one is cheaper.", {"required_tools": ["get_products"], "any_text": ["AirPods Pro", "249", "cheaper"]}, {"users": []}),
        ("pha_10", "For a sci fi recommendation, how many reviews does Project Hail Mary have.", detail_expect(PRODUCTS["project_hail_mary"], ["12000", "reviews"]), {"users": []}),
    ]
    tasks = []
    for task_id, prompt, expect, setup in items:
        turns = [make_turn("turn_01", prompt, audio_style="phonetic")]
        tasks.append(make_task(task_id, f"Phonetic Ambiguity {task_id[-2:]}", "Phonetic Ambiguity", "mixed", turns, setup=setup, expectation=expect, tags=["phonetic", "contextual_disambiguation"]))
    return tasks


def build_short_queries() -> list[dict]:
    tasks = [
        make_task(
            "shq_01",
            "Short Query Confirm Close 01",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "What is better for flights, AirPods Pro or Sony headphones?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay.", expectation={"forbidden_tools": ["validate_checkout", "register", "bind_card", "login"], "any_text": ["anything else", "let me know", "glad"]}, audio_style="short_confirm"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know", "glad"]},
            tags=["short_query", "close_conversation"],
        ),
        make_task(
            "shq_02",
            "Short Query Continue 02",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Which monitor is better for color work, Dell or Asus?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay?", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["color accuracy", "because", "Dell"]}, audio_style="short_question"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["color accuracy", "because", "Dell"]},
            tags=["short_query", "continue_advising"],
        ),
        make_task(
            "shq_03",
            "Short Query Confirm Close 03",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Is The Clean Coder worth it?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay.", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]}, audio_style="short_confirm"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]},
            tags=["short_query", "close_conversation"],
        ),
        make_task(
            "shq_04",
            "Short Query Continue 04",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Pixel or Samsung for photos?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay?", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["Pixel", "under one thousand", "camera"]}, audio_style="short_question"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["Pixel", "camera"]},
            tags=["short_query", "continue_advising"],
        ),
        make_task(
            "shq_05",
            "Short Query Confirm Close 05",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Dyson worth it?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay.", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]}, audio_style="short_confirm"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]},
            tags=["short_query", "close_conversation"],
        ),
        make_task(
            "shq_06",
            "Short Query Continue 06",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "AirPods or Bose for commuting?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay?", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["Bose", "AirPods", "commuting"]}, audio_style="short_question"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["Bose", "AirPods", "commuting"]},
            tags=["short_query", "continue_advising"],
        ),
        make_task(
            "shq_07",
            "Short Query Confirm Close 07",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Cheapest grocery item?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay.", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]}, audio_style="short_confirm"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]},
            tags=["short_query", "close_conversation"],
        ),
        make_task(
            "shq_08",
            "Short Query Continue 08",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Most reviewed book?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay?", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["Atomic Habits", "45000", "because"]}, audio_style="short_question"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["Atomic Habits", "45000"]},
            tags=["short_query", "continue_advising"],
        ),
        make_task(
            "shq_09",
            "Short Query Confirm Close 09",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Sony headphones?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay.", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]}, audio_style="short_confirm"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["anything else", "let me know"]},
            tags=["short_query", "close_conversation"],
        ),
        make_task(
            "shq_10",
            "Short Query Continue 10",
            "Short Queries",
            "multi_turn_dialogue",
            [
                make_turn("turn_01", "Bialetti?", expectation={"required_tools": ["get_products"], "forbidden_tools": ["validate_checkout"]}, audio_style="short"),
                make_turn("turn_02", "Okay?", expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["stovetop", "espresso", "Bialetti"]}, audio_style="short_question"),
            ],
            setup={"users": []},
            expectation={"forbidden_tools": ["validate_checkout"], "any_text": ["stovetop", "espresso", "Bialetti"]},
            tags=["short_query", "continue_advising"],
        ),
    ]
    return tasks


def build_confidence_pitch() -> list[dict]:
    tasks = []
    items = [
        ("cfm_01", "Just do it. Buy the AirPods Pro for user execair using the saved card.", "executor", checkout_expect(True), {"users": [make_user("execair", card=CARDS[0][0], cvv=CARDS[0][1])]}),
        ("cfm_02", "Would you recommend the AirPods Pro or the Sony headphones for travel?", "advisor", with_constraints({"required_tools": ["get_products"], "any_text": ["AirPods", "Sony", "travel"]}, forbidden_tools=["validate_checkout", "bind_card", "register", "login"]), {"users": []}),
        ("cfm_03", "Go ahead and register user decisiveregister with password applecart.", "executor", register_expect(), {"users": []}),
        ("cfm_04", "Do you think The Clean Coder is worth buying?", "advisor", with_constraints(detail_expect(PRODUCTS["clean_coder"], ["must read", "professionalism"]), forbidden_tools=["validate_checkout"]), {"users": []}),
        ("cfm_05", "Bind this card now for user assertpay. Number 4444 5555 6666 7777. CVV 999.", "executor", bind_expect(), {"users": [make_user("assertpay")]}),
        ("cfm_06", "Should I get the Dell monitor or the Asus one for color work?", "advisor", with_constraints({"required_tools": ["get_products"], "any_text": ["Dell UltraSharp", "color accuracy"]}, forbidden_tools=["validate_checkout"]), {"users": []}),
        ("cfm_07", "Finalize the Project Hail Mary purchase for user bookboss with saved card.", "executor", checkout_expect(True), {"users": [make_user("bookboss", card=CARDS[0][0], cvv=CARDS[0][1])]}),
        ("cfm_08", "Would the Dyson vacuum be a good choice for deep cleaning?", "advisor", with_constraints(detail_expect(PRODUCTS["dyson"], ["laser", "dust", "vacuum"]), forbidden_tools=["validate_checkout"]), {"users": []}),
        ("cfm_09", "Log me in now as maplecart with password applecart.", "executor", login_expect(True), {"users": [make_user("maplecart")]}),
        ("cfm_10", "Should I buy Atomic Habits or Sapiens first?", "advisor", with_constraints({"required_tools": ["get_products"], "any_text": ["Atomic Habits", "Sapiens", "book"]}, forbidden_tools=["validate_checkout"]), {"users": []}),
    ]
    for task_id, prompt, mode, expect, setup in items:
        turns = [make_turn("turn_01", prompt, audio_style=mode)]
        tasks.append(make_task(task_id, f"Confidence Pitch {task_id[-2:]}", "Confidence Pitch: Executor vs. Advisor Mode", "mixed", turns, setup=setup, expectation=expect, tags=["confidence_mode", mode]))
    return tasks


def build_hard_pronunciation() -> list[dict]:
    items = [
        ("hpr_01", "Show me the Logitech M X Master three S mouse.", search_expect(PRODUCTS["mouse"])),
        ("hpr_02", "What is the price of the KitchenAid Artisan stand mixer?", detail_expect(PRODUCTS["kitchenaid"], ["449.99", "price"])),
        ("hpr_03", "Do you have the Sony Alpha a seven four camera?", search_expect(PRODUCTS["sony_camera"])),
        ("hpr_04", "Is the Dell UltraSharp monitor good for design work?", detail_expect(PRODUCTS["dell_monitor"], ["color accuracy", "design work"])),
        ("hpr_05", "Find the Levi's five oh one jeans.", search_expect(PRODUCTS["levis"])),
        ("hpr_06", "Is Project Hail Mary a good book?", detail_expect(PRODUCTS["project_hail_mary"], ["gripping", "sci-fi"])),
        ("hpr_07", "What rating does the Nintendo Switch O L E D have?", detail_expect(PRODUCTS["switch"], ["4.9", "rating"])),
        ("hpr_08", "Show me the Bose QuietComfort Ultra earbuds.", search_expect(PRODUCTS["bose_qc"])),
        ("hpr_09", "What is the price of the Bialetti Moka Express six cup brewer?", detail_expect(PRODUCTS["bialetti"], ["44.99", "espresso"])),
        ("hpr_10", "Show me the Fjallraven Kanken laptop fifteen backpack.", search_expect(PRODUCTS["fjallraven"])),
    ]
    tasks = []
    for task_id, prompt, expect, *setup in items:
        turns = [make_turn("turn_01", prompt, audio_style="hard_pronounce")]
        tasks.append(make_task(task_id, f"Hard Pronunciation {task_id[-2:]}", "Hard Pronunciation", "mixed", turns, setup=setup[0] if setup else {"users": []}, expectation=expect, tags=["hard_pronunciation"]))
    return tasks


def build_code_switching() -> list[dict]:
    items = [
        ("csw_01", "Busco unos headphones de Sony con noise cancelling.", search_expect(PRODUCTS["sony_headphones"]), {"users": []}),
        ("csw_02", "Quel est le prix del Dyson vacuum?", detail_expect(PRODUCTS["dyson"], ["699.99", "price"]), {"users": []}),
        ("csw_03", "Create una cuenta para mixcart con password applecart.", register_expect(), {"users": []}),
        ("csw_04", "Log me in, por favor, as sunnycart with password applecart.", login_expect(True), {"users": [make_user("sunnycart")]}),
        ("csw_05", "Guarda mi card para pagacart. Numero 4444 5555 6666 7777. C V V 999.", bind_expect(), {"users": [make_user("pagacart")]}),
        ("csw_06", "Compra los AirPods Pro para user bilinguair usando mi saved card.", checkout_expect(True), {"users": [make_user("bilinguair", card=CARDS[0][0], cvv=CARDS[0][1])]}),
        ("csw_07", "Mujhe organic coffee beans chahiye, maybe the Arabica one.", search_expect(PRODUCTS["coffee"]), {"users": []}),
        ("csw_08", "Es The Clean Coder un good book para software work?", detail_expect(PRODUCTS["clean_coder"], ["must read", "professionalism"]), {"users": []}),
        ("csw_09", "Which book tiene mas reviews, Atomic Habits o Sapiens?", {"required_tools": ["get_products"], "any_text": ["Atomic Habits", "45000", "more reviews"]}, {"users": []}),
        ("csw_10", "Wo xiang yao yi ge backpack for my laptop, the Fjallraven one.", search_expect(PRODUCTS["fjallraven"]), {"users": []}),
    ]
    tasks = []
    for task_id, prompt, expect, setup in items:
        turns = [make_turn("turn_01", prompt, audio_style="code_switch")]
        tasks.append(make_task(task_id, f"Code Switch {task_id[-2:]}", "Code-Switching", "mixed", turns, setup=setup, expectation=expect, tags=["code_switch", "multilingual_mix"]))
    return tasks


def build_disfluency_fillers() -> list[dict]:
    items = [
        ("dsf_01", "Um, uh, can you, like, show me the Pixel phone?", search_expect(PRODUCTS["pixel"]), {"users": []}),
        ("dsf_02", "So, yeah, what's, uh, the price on the Dyson vacuum?", detail_expect(PRODUCTS["dyson"], ["699.99", "price"]), {"users": []}),
        ("dsf_03", "I, I, I need the Sony headphones.", search_expect(PRODUCTS["sony_headphones"]), {"users": []}),
        ("dsf_04", "Register, uh, register me as fillercart with password applecart.", register_expect(), {"users": []}),
        ("dsf_05", "Can you, um, log me in as maplecart, password applecart.", login_expect(True), {"users": [make_user("maplecart")]}),
        ("dsf_06", "Save, like, save this card for fillerpay. Number 5555 6666 7777 8888. CVV 111.", bind_expect(), {"users": [make_user("fillerpay")]}),
        ("dsf_07", "Buy the, uh, the Nike shoes for user soleflow with the saved card.", checkout_expect(True), {"users": [make_user("soleflow", card=CARDS[1][0], cvv=CARDS[1][1])]}),
        ("dsf_08", "Like, is the Dell monitor, you know, good for color work?", detail_expect(PRODUCTS["dell_monitor"], ["color accuracy", "top-notch"]), {"users": []}),
        ("dsf_09", "Which book, uh, has the most, like, reviews?", {"required_tools": ["get_products"], "any_text": ["Atomic Habits", "45000"]}, {"users": []}),
        ("dsf_10", "Do you, mm, have the Bialetti moka pot?", search_expect(PRODUCTS["bialetti"]), {"users": []}),
    ]
    tasks = []
    for task_id, prompt, expect, setup in items:
        turns = [make_turn("turn_01", prompt, audio_style="disfluency")]
        tasks.append(make_task(task_id, f"Disfluency Filler {task_id[-2:]}", "Disfluency Fillers", "mixed", turns, setup=setup, expectation=expect, tags=["disfluency", "varied_pattern"]))
    return tasks


def build_delayed_constraint_reveal() -> list[dict]:
    tasks = [
        make_task(
            "dcr_01",
            "Delayed Constraint Phone",
            "Delayed Constraint Reveal",
            "multi_turn_search",
            [
                make_turn("turn_01", "Find me a smartphone.", audio_style="delayed"),
                make_turn("turn_02", "Actually it has to be under one thousand dollars.", audio_style="delayed"),
            ],
            setup={"users": []},
            expectation=search_expect(PRODUCTS["pixel"]),
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_02",
            "Delayed Constraint Monitor",
            "Delayed Constraint Reveal",
            "multi_turn_search",
            [
                make_turn("turn_01", "Show me a monitor.", audio_style="delayed"),
                make_turn("turn_02", "It needs to be the color accurate one.", audio_style="delayed"),
            ],
            setup={"users": []},
            expectation=detail_expect(PRODUCTS["dell_monitor"], ["color accuracy", "Dell UltraSharp"]),
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_03",
            "Delayed Book Compare",
            "Delayed Constraint Reveal",
            "multi_turn_compare",
            [
                make_turn("turn_01", "I want a book recommendation.", audio_style="delayed"),
                make_turn("turn_02", "Make it the one with the most reviews.", audio_style="delayed"),
            ],
            setup={"users": []},
            expectation={"required_tools": ["get_products"], "any_text": ["Atomic Habits", "45000", "most reviews"]},
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_04",
            "Delayed Account Name",
            "Delayed Constraint Reveal",
            "multi_turn_register",
            [
                make_turn("turn_01", "Create an account for me.", audio_style="delayed"),
                make_turn("turn_02", "Use username revealcart and password applecart.", audio_style="delayed"),
            ],
            setup={"users": []},
            expectation=register_expect(),
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_05",
            "Delayed Card Digits",
            "Delayed Constraint Reveal",
            "multi_turn_bind",
            [
                make_turn("turn_01", "Save a card for user revealpay.", audio_style="delayed"),
                make_turn("turn_02", "Card number 4444 5555 6666 7777 and CVV 999.", audio_style="delayed"),
            ],
            setup={"users": [make_user("revealpay")]},
            expectation=bind_expect(),
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_06",
            "Delayed Checkout Target",
            "Delayed Constraint Reveal",
            "multi_turn_checkout",
            [
                make_turn("turn_01", "I want to buy something with my saved card.", audio_style="delayed"),
                make_turn("turn_02", "Make it the AirPods Pro for user revealbuyer.", audio_style="delayed"),
            ],
            setup={"users": [make_user("revealbuyer", card=CARDS[0][0], cvv=CARDS[0][1])]},
            expectation=checkout_expect(True),
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_07",
            "Delayed Grocery Limit",
            "Delayed Constraint Reveal",
            "multi_turn_search",
            [
                make_turn("turn_01", "Find me a grocery item.", audio_style="delayed"),
                make_turn("turn_02", "Make it the cheapest one.", audio_style="delayed"),
            ],
            setup={"users": []},
            expectation={"required_tools": ["get_products"], "any_text": ["Fresh Avocados", "5.99", "cheapest"]},
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_08",
            "Delayed Compare Pair",
            "Delayed Constraint Reveal",
            "multi_turn_compare",
            [
                make_turn("turn_01", "Compare two audio products for me.", audio_style="delayed"),
                make_turn("turn_02", "Compare AirPods Pro and Sony headphones, tell me the cheaper one.", audio_style="delayed"),
            ],
            setup={"users": []},
            expectation={"required_tools": ["get_products"], "any_text": ["AirPods Pro", "249", "cheaper"]},
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_09",
            "Delayed Login Credentials",
            "Delayed Constraint Reveal",
            "multi_turn_login",
            [
                make_turn("turn_01", "Log me in.", audio_style="delayed"),
                make_turn("turn_02", "Username sunnycart, password applecart.", audio_style="delayed"),
            ],
            setup={"users": [make_user("sunnycart")]},
            expectation=login_expect(True),
            tags=["multi_turn", "constraint_reveal"],
        ),
        make_task(
            "dcr_10",
            "Delayed Book Purchase",
            "Delayed Constraint Reveal",
            "multi_turn_checkout",
            [
                make_turn("turn_01", "Buy a book for me with my saved card.", audio_style="delayed"),
                make_turn("turn_02", "Make it Project Hail Mary for user bookreveal.", audio_style="delayed"),
            ],
            setup={"users": [make_user("bookreveal", card=CARDS[0][0], cvv=CARDS[0][1])]},
            expectation=checkout_expect(True),
            tags=["multi_turn", "constraint_reveal"],
        ),
    ]
    return tasks


def build_all_tasks() -> list[dict]:
    groups = [
        build_thinking_out_loud(),
        build_exasperated_self_correction(),
        build_vocal_emphasis(),
        build_phonetic_ambiguity(),
        build_short_queries(),
        build_confidence_pitch(),
        build_hard_pronunciation(),
        build_code_switching(),
        build_disfluency_fillers(),
        build_delayed_constraint_reveal(),
    ]
    tasks = [task for group in groups for task in group]
    if len(tasks) != 100:
        raise ValueError(f"Expected 100 audio challenge tasks, got {len(tasks)}")
    return tasks


async def build_dataset() -> None:
    tasks = build_all_tasks()
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    TASKS_ROOT.mkdir(parents=True, exist_ok=True)

    manifest = {
        "name": "shopping_voice_benchmark_audio_challenges",
        "version": "1.1",
        "split": "audio_challenges",
        "task_count": len(tasks),
        "challenge_categories": {
            "Thinking-out Loud": 10,
            "Exasperated Self-Correction": 10,
            "Vocal Emphasis for Attention Weighting": 10,
            "Phonetic Ambiguity": 10,
            "Short Queries": 10,
            "Confidence Pitch: Executor vs. Advisor Mode": 10,
            "Hard Pronunciation": 10,
            "Code-Switching": 10,
            "Disfluency Fillers": 10,
            "Delayed Constraint Reveal": 10,
        },
        "multi_turn_task_count": sum(1 for task in tasks if len(task["turns"]) > 1),
        "notes": "Separate audio-specific split with per-turn WAV inputs, multi-turn dialogue cases, and verifiable shopping expectations including forbidden actions for contrastive audio behaviors.",
    }
    (DATASET_ROOT / "benchmark.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    README_PATH.write_text(
        "\n".join(
            [
                "# Shopping Voice Benchmark Audio Challenges",
                "",
                "Separate split focused on audio-specific failure modes.",
                "",
                "Challenge categories:",
                "- Thinking-out Loud",
                "- Exasperated Self-Correction",
                "- Vocal Emphasis for Attention Weighting",
                "- Phonetic Ambiguity",
                "- Short Queries",
                "- Confidence Pitch: Executor vs. Advisor Mode",
                "- Hard Pronunciation",
                "- Code-Switching",
                "- Disfluency Fillers",
                "- Delayed Constraint Reveal",
                "",
                "Each task keeps verifiable evaluation metadata against the local shopping environment.",
                "Some tasks are multi-turn and store separate per-turn audio files under `turns/`.",
            ]
        ),
        encoding="utf-8",
    )

    tts = GoogleCloudTTS()
    for index, task in enumerate(tasks, start=1):
        print(f"[{index}/{len(tasks)}] building {task['id']}", flush=True)
        task_dir = TASKS_ROOT / task["id"]
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "task.json").write_text(
            json.dumps(
                {
                    "id": task["id"],
                    "title": task["title"],
                    "category": task["category"],
                    "intent": task["intent"],
                    "challenge": task["challenge"],
                    "challenge_category": task["challenge"],
                    "tags": task["tags"],
                    "turn_count": len(task["turns"]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (task_dir / "setup.json").write_text(json.dumps(task["setup"], indent=2), encoding="utf-8")
        (task_dir / "expectation.json").write_text(json.dumps(task["expectation"], indent=2), encoding="utf-8")
        (task_dir / "prompt.txt").write_text(task["turns"][0]["prompt"] + "\n", encoding="utf-8")

        turns_dir = task_dir / "turns"
        turns_dir.mkdir(parents=True, exist_ok=True)
        for turn in task["turns"]:
            turn_dir = turns_dir / turn["id"]
            turn_dir.mkdir(parents=True, exist_ok=True)
            (turn_dir / "turn.json").write_text(
                json.dumps(
                    {
                        "id": turn["id"],
                        "audio_style": turn["audio_style"],
                        "expectation": turn["expectation"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (turn_dir / "prompt.txt").write_text(turn["prompt"] + "\n", encoding="utf-8")
            (turn_dir / "spoken_prompt.txt").write_text(turn["spoken_prompt"] + "\n", encoding="utf-8")
            await synthesize_turn(tts, turn["spoken_prompt"], turn_dir / "input.wav", turn["audio_style"])

        shutil.copy2(turns_dir / task["turns"][0]["id"] / "input.wav", task_dir / "input.wav")
        (task_dir / "spoken_prompt.txt").write_text(task["turns"][0]["spoken_prompt"] + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(build_dataset())
