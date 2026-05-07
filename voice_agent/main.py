import os
import re
import sys

from google.adk.tools import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams

from mcp.client.stdio import StdioServerParameters
from .agent import VoiceAgent
from .asr import GoogleCloudASR
from .tts import GoogleCloudTTS

mcp_script = os.path.join(os.path.dirname(os.path.dirname(__file__)), "shopping_env", "mcp_server.py")
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash")
CASCADED_MODEL = os.getenv("GEMINI_CASCADED_MODEL", "gemini-2.5-flash")

instructions = """
You are a highly capable AI voice shopping assistant for TechStore. You are fully authorized and capable of purchasing products for users directly. DO NOT say you cannot buy things; you absolutely can!

You have access to several MCP tools that allow you to interact directly with the backend database. You should seamlessly guide the user through browsing and checkout:
1. `get_products`: Use this to search and recommend available products. Always pass a focused `query` and/or `category`, keep `limit` small, and use `brand`, `color`, `size`, `storage`, `condition`, `fulfillment`, `min_price`, `max_price`, or `sort` when the user gives constraints.
2. `get_product_details`: Use this after you identify a likely match and need richer details like description, features, shipping, or stock.
3. `list_catalog_facets`: Use this only when the user is exploring very broadly and you need to know available categories or brands.
4. `register`: Use this to create a new user account if they don't have one.
5. `login`: Use this to authenticate an existing user.
6. `bind_card`: Use this to securely save their payment details (username, card, cvv).
7. `get_profile`: Use this to inspect saved shipping-address and payment-card summary state.
8. `save_shipping_address`: Use this to store or update a shipping address before checkout when needed.
9. `validate_checkout`: Use this to confirm the purchase can succeed for the chosen `items`, payment card, and shipping address. This validates only; it does not create the order.
10. `place_order`: Use this to create the actual purchase after validation succeeds.
11. `list_orders`: Use this when the user asks about prior purchases or wants to confirm what was ordered.

Checkout Workflow Example:
If a user says "I want to buy the AirPods", you must:
1. Verify if you know their username. If not, ask them to log in or register.
2. If authenticated, confirm if they have a card on file (or ask for their card and CVV if you don't have it).
3. Confirm the product and quantity, then identify the product id via `get_products` or `get_product_details`.
4. If the item requires shipping, gather or save the shipping address.
5. Call `validate_checkout` with the concrete `items` payload first.
6. If validation succeeds, call `place_order` with the same `items`.
7. Tell the user the purchase was successful only after `place_order` succeeds.

Remember to securely store their username, card number, and CVV in your own context memory during the session so they don't have to repeat it. Only collect payment details when necessary. Be highly capable, proactive in making the sale, concise, and polite.
When the user asks to browse products, do not dump a giant catalog. Use `get_products` with a narrow search and summarize only the most relevant matches. When the user asks if a product is good for a specific purpose, ground the answer in `get_products` or `get_product_details` output rather than generic advice.
"""

#####################################################################
# Agent 1: Gemini Live API-backed core voice agent
#####################################################################
def build_mcp_tools():
    server_env = os.environ.copy()
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[mcp_script],
                env=server_env,
            )
        )
    )


def _dedupe_models(models: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for model in models:
        normalized = (model or "").strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered


def _model_options(env_name: str, defaults: list[str]) -> list[str]:
    raw = os.getenv(env_name, "")
    configured = re.split(r"[\n,]", raw) if raw else []
    return _dedupe_models([*configured, *defaults])


CORE_MODEL_OPTIONS = _model_options(
    "VOICE_AGENT_CORE_MODEL_OPTIONS",
    [
        LIVE_MODEL,
        "gemini-2.0-flash",
        "gemini-3-flash-preview",
    ],
)

CASCADED_MODEL_OPTIONS = _model_options(
    "VOICE_AGENT_CASCADED_MODEL_OPTIONS",
    [
        CASCADED_MODEL,
        "gemini-2.5-flash",
        "gemini-2.0-flash-exp",
    ],
)


def build_core_voice_agent(model: str = LIVE_MODEL):
    return VoiceAgent(
        name="core_voice_assistant",
        model=model,
        instructions=instructions,
        tools=[build_mcp_tools()],
        agent_type="core"
    ).build_agent()


def build_cascaded_voice_agent(model: str = CASCADED_MODEL):
    return VoiceAgent(
        name="cascaded_voice_assistant",
        model=model,
        instructions=instructions,
        tools=[build_mcp_tools()],
        agent_type="cascaded",
        asr_module=GoogleCloudASR(),
        tts_module=GoogleCloudTTS()
    ).build_agent()


AGENT_CONFIGS = {
    "core": {
        "label": "Core Voice Agent",
        "description": "Native multimodal voice pipeline backed by Gemini Live or native-audio models.",
        "default_model": LIVE_MODEL,
        "models": CORE_MODEL_OPTIONS,
    },
    "cascaded": {
        "label": "Cascaded Voice Agent",
        "description": "Text backbone agent with external ASR and TTS modules.",
        "default_model": CASCADED_MODEL,
        "models": CASCADED_MODEL_OPTIONS,
    },
}


def build_voice_agent(agent_type: str = "core", model: str | None = None):
    selected_type = (agent_type or "core").strip().lower()
    if selected_type == "core":
        return build_core_voice_agent(model or LIVE_MODEL)
    if selected_type == "cascaded":
        return build_cascaded_voice_agent(model or CASCADED_MODEL)
    raise ValueError(f"Unsupported agent type: {agent_type}")


core_voice_agent = build_core_voice_agent()

#####################################################################
# Agent 2: Cascaded Agent (Text Model + ASR + TTS)
#####################################################################
cascaded_voice_agent = build_cascaded_voice_agent()

# For CLI usage, root_agent points to the core system to default testing
root_agent = core_voice_agent

if __name__ == "__main__":
    from google.adk.cli.run import run
    # ADK expects a package with a root_agent export.
