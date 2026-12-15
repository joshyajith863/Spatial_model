import pytest


@pytest.fixture(autouse=True)
def _no_real_llm(monkeypatch):
    """Tests never talk to an Ollama that happens to run on the machine; LLM
    tests install a fake client (app.llm.client.set_client) instead."""
    monkeypatch.setenv("USE_LLM", "0")
