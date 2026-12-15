"""Voice/text -> StructuredQuery translator.

Rule-based regex parser first; a small local LLM (Ollama, USE_LLM=1) reads
what the rules cannot, as an intent classifier + slot-filler. Either way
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
    (which the API turns into a 422) rather than guessing.

    Rules first: they answer instantly, and a small model on a laptop CPU
    takes seconds. The LLM handles what the rules cannot read.
    """
    query = rule_based_translator.parse(text)
    if query.intent != "unknown" or not llm.enabled():
        return query
    try:
        answer = _llm_parse(text)
        if answer.intent != "unknown":
            return answer
    except Exception:
        pass  # keep the rules' "unknown"
    return query
