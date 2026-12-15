"""Voice/text -> StructuredQuery translator.

Rule-based regex parser by default; a small local LLM (Ollama) can be
opted into with USE_LLM=1 as an intent classifier + slot-filler. Either way
it only selects one of a fixed set of query templates and extracts room
names — it never computes distances, areas, or routes (those numbers come
from app/skg/engine.py). Any LLM failure falls back to the rules;
never guess silently.
"""


from app.llm import client as llm
from app.models import StructuredQuery
from app.voice import rule_based_translator

# Ollama settings (USE_LLM, OLLAMA_URL, OLLAMA_MODEL) live in app/llm/client.py.

SYSTEM_PROMPT = (
    "Convert the user's command into JSON with keys: "
    '"intent" (find_path | compute_area | check_egress | unknown), '
    '"room_from", "room_to", "room" (strings or null). '
    "Output JSON only. Extract names only; never compute anything."
)


def _llm_parse(text: str) -> StructuredQuery:
    data = llm.complete_json(SYSTEM_PROMPT, text)
    if data is None:
        raise RuntimeError("LLM unavailable")
    return StructuredQuery(**data)


def parse(text: str) -> StructuredQuery:
    """Translate `text` to a StructuredQuery. Falls back to intent="unknown"
    (which the API turns into a 422) rather than guessing."""
    if llm.enabled():
        try:
            q = _llm_parse(text)
            if q.intent != "unknown":
                return q
        except Exception:
            pass  # fall through to rules
    return rule_based_translator.parse(text)
