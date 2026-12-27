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
