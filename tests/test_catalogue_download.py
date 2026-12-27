"""Getting a catalogue piece over a bad connection."""
import httpx
import pytest

from app.design import catalogue
from app.design.products import ProductError

URL = "https://models.example/a.glb"


@pytest.fixture
def web(monkeypatch):
    """Answers in order; the last one repeats. Records how often it was asked."""
    def use(*answers):
        asked = []

        def reply(request):
            asked.append(request)
            answer = answers[min(len(asked), len(answers)) - 1]
            if isinstance(answer, Exception):
                raise answer
            return answer
        client = httpx.Client(transport=httpx.MockTransport(reply))
        monkeypatch.setattr(httpx, "get", lambda url, **kw: client.get(url))
        monkeypatch.setattr(catalogue, "RETRY_WAIT_S", 0, raising=False)
        return asked
    return use


def test_a_dropped_connection_is_tried_again(web):
    asked = web(httpx.ReadError("dropped"), httpx.Response(200, content=b"model"))
    assert catalogue.download(URL) == b"model" and len(asked) == 2


def test_it_gives_up_after_a_few_tries(web):
    asked = web(httpx.ConnectError("no route"))
    with pytest.raises(ProductError):
        catalogue.download(URL)
    assert len(asked) == catalogue.TRIES


def test_a_missing_model_is_not_asked_for_again(web):
    asked = web(httpx.Response(404))
    with pytest.raises(ProductError, match="404"):
        catalogue.download(URL)
    assert len(asked) == 1


@pytest.mark.parametrize("error, words", [
    (httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"), "certificate"),
    (httpx.ConnectError("[Errno 11001] getaddrinfo failed"), "models.example"),
    (httpx.ReadTimeout("slow"), "too slow"),
])
def test_the_message_says_what_went_wrong(web, error, words):
    web(error)
    with pytest.raises(ProductError, match=words):
        catalogue.download(URL)


def test_a_certificate_only_the_computer_trusts_is_accepted(monkeypatch):
    """An antivirus that checks web traffic puts its own certificate in Windows, not in Python's list."""
    import ssl
    used = []

    def get(url, verify=True, **kw):
        used.append(verify)
        if verify is True:
            raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        return httpx.Response(200, content=b"model", request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", get)
    assert catalogue.download(URL) == b"model"
    assert isinstance(used[-1], ssl.SSLContext) and used[-1].verify_mode == ssl.CERT_REQUIRED


def test_a_click_puts_a_plain_piece_when_the_download_fails(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from app.design import products
    from app.main import app
    monkeypatch.setattr(products, "ROOT", tmp_path)

    def down(url):
        raise ProductError("Could not download that piece. No connection.")
    monkeypatch.setattr(catalogue, "download", down)
    client = TestClient(app)
    plan = client.post("/api/blueprints/example").json()["id"]
    picture = next(p["id"] for p in catalogue.data()["products"] if p["group"] == "picture")
    r = client.post(f"/api/design/blueprint/{plan}/add", json={"catalogue": picture})
    assert r.status_code == 200 and r.json()["product"]["id"] == "basic-picture"
    assert "No connection" in r.json()["reply"] and "plain" in r.json()["reply"]
