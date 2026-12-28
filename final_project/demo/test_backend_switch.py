"""ANSWER_SOURCE decides where replies come from: run A only ("routed"), every model key ("gemini") or none ("local").

    python -m pytest final_project/demo/test_backend_switch.py -q
"""
import pytest

from final_project.demo import backend, gemini_backend

MESSAGES = [{"role": "user", "content": "What is the capital of Pakistan?"}]
KEYS = [k for k, _, _ in backend.list_models()]


class LocalCalled(Exception):
    pass


@pytest.fixture
def fake_gemini(monkeypatch):
    calls = []

    def stream_reply(messages, hint="auto"):
        calls.append((messages, hint))
        yield ""
        yield "Islamabad"
        yield "Islamabad is the capital."

    monkeypatch.setattr(gemini_backend, "stream_reply", stream_reply)
    return calls


def test_gemini_gets_every_model_key(monkeypatch, fake_gemini):
    monkeypatch.setattr(backend, "ANSWER_SOURCE", "gemini")
    monkeypatch.setattr(backend, "_load", lambda key: (_ for _ in ()).throw(LocalCalled(key)))
    assert KEYS, "the eval config lists no models"
    for key in KEYS:
        assert list(backend.stream_chat(key, MESSAGES, hint="ur")) == ["", "Islamabad", "Islamabad is the capital."]
    assert len(fake_gemini) == len(KEYS)
    assert all(hint == "ur" and msgs == MESSAGES for msgs, hint in fake_gemini)
    assert all(backend.answer_source(k) == "Gemini API (flash)" for k in KEYS)


def test_local_never_calls_gemini(monkeypatch, fake_gemini):
    monkeypatch.setattr(backend, "ANSWER_SOURCE", "local")
    loaded = []

    def fake_load(key):
        loaded.append(key)
        raise LocalCalled(key)

    monkeypatch.setattr(backend, "_load", fake_load)
    for key in KEYS:
        with pytest.raises(LocalCalled):
            list(backend.stream_chat(key, MESSAGES))
    assert fake_gemini == []
    assert loaded == KEYS
    assert all(backend.answer_source(k) == "local model" for k in KEYS)


def test_routed_sends_only_run_a_to_gemini(monkeypatch, fake_gemini):
    monkeypatch.setattr(backend, "ANSWER_SOURCE", "routed")
    loaded = []

    def fake_load(key):
        loaded.append(key)
        raise LocalCalled(key)

    monkeypatch.setattr(backend, "_load", fake_load)
    assert "run_a" in KEYS
    for key in KEYS:
        if key == "run_a":
            assert list(backend.stream_chat(key, MESSAGES))[-1] == "Islamabad is the capital."
        else:
            with pytest.raises(LocalCalled):
                list(backend.stream_chat(key, MESSAGES))
    assert len(fake_gemini) == 1
    assert loaded == [k for k in KEYS if k != "run_a"]
    assert backend.answer_source("run_a") == "Gemini API (flash)"
    assert {backend.answer_source(k) for k in KEYS if k != "run_a"} == {"local model"}


def test_missing_key_gives_a_friendly_reply(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert list(gemini_backend.stream_reply(MESSAGES)) == [gemini_backend.NO_KEY]


def test_system_instruction_follows_the_hint():
    assert gemini_backend.system_instruction("ur").startswith("Always reply in Urdu.")
    assert gemini_backend.system_instruction("en").startswith("Always reply in English.")
    assert gemini_backend.system_instruction("auto").startswith("Reply in the language of the question")
    assert "2 to 5 sentences" in gemini_backend.system_instruction("auto")


def test_pick_model_prefers_the_constant():
    assert gemini_backend.pick_model({gemini_backend.MODEL, "gemini-3.5-flash"}) == gemini_backend.MODEL
    assert gemini_backend.pick_model({"gemini-3.5-flash", "gemini-3.5-flash-lite"}) == "gemini-3.5-flash"


def test_quota_moves_to_the_next_model(monkeypatch):
    class Quota(Exception):
        code = 429

        def __str__(self):
            return "429 RESOURCE_EXHAUSTED: You exceeded your current quota"

    class Chunk:
        def __init__(self, text):
            self.text = text

    tried = []

    class Models:
        def generate_content_stream(self, model, contents, config):
            tried.append(model)
            if model == gemini_backend.MODEL:
                raise Quota()
            return iter([Chunk("Islamabad"), Chunk(" is the capital.")])

    class Client:
        models = Models()

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(gemini_backend, "_client", lambda: Client())
    monkeypatch.setattr(gemini_backend, "_config", lambda hint, thinking=True: None)
    monkeypatch.setattr(gemini_backend, "to_contents", lambda messages: ["chat"])
    monkeypatch.setitem(gemini_backend._state, "available", {gemini_backend.MODEL, gemini_backend.FALLBACK_MODELS[0]})
    monkeypatch.setitem(gemini_backend._state, "exhausted", set())
    monkeypatch.setitem(gemini_backend._state, "answered", False)
    out = list(gemini_backend.stream_reply(MESSAGES))
    assert tried == [gemini_backend.MODEL, gemini_backend.FALLBACK_MODELS[0]]
    assert out[-1] == "Islamabad is the capital." and out[0] == ""
    assert gemini_backend.is_warm()
