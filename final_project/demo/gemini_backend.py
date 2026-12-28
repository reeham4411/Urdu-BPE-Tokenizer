"""Stream demo replies from the Gemini API (used when backend.ANSWER_SOURCE is "gemini").

The key comes only from the GEMINI_API_KEY environment variable (backend.py loads
final_project/demo/.env first, without overriding a variable that is already
set). The key is never printed, logged or saved.

    from final_project.demo import gemini_backend
    for text in gemini_backend.stream_reply([{"role": "user", "content": "What is the capital of Pakistan?"}]):
        print(text)      # the reply so far; "" means the request is sent and no text has arrived yet
"""
import os
import time

MODEL = "gemini-3.8-flash"           # preferred model; must be one the key can use
# Tried in this order when the model before runs out of quota (free keys have a daily limit per model).
FALLBACK_MODELS = ("gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite",
                   "gemini-3.1-flash-lite")
TIMEOUT_MS = 30_000
RETRY_WAIT_S = 1.5
LANGUAGE = {
    "auto": ("Reply in the language of the question: answer an English question in English and an Urdu "
             "question in Urdu."),
    "ur": "Always reply in Urdu.",
    "en": "Always reply in English.",
}
STYLE = "Keep answers short and clear (2 to 5 sentences unless asked for more). Use correct Urdu script for Urdu."
NO_KEY = ("Gemini is not set up yet: put your key after GEMINI_API_KEY= in final_project/demo/.env "
          "and restart the demo.")
NO_QUOTA = "Gemini's quota for this key is used up for now. Please try again a little later."
FAILED = "Gemini did not answer just now. Please try again in a moment."
TEMPORARY = {408, 429, 500, 502, 503, 504}   # 429 counts as temporary unless it says the quota is used up

_state = {"client": None, "available": None, "exhausted": set(), "answered": False}


def system_instruction(hint="auto"):
    return f"{LANGUAGE.get(hint, LANGUAGE['auto'])} {STYLE}"


def is_warm():
    """True once Gemini has answered in this session (the first reply shows the waking-up bar)."""
    return _state["answered"]


def _api_key():
    return (os.environ.get("GEMINI_API_KEY") or "").strip()


def _client():
    if _state["client"] is None:
        from google import genai
        from google.genai import types
        _state["client"] = genai.Client(api_key=_api_key(), http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    return _state["client"]


def pick_model(available):
    """MODEL if the key can use it, else the first fallback it can use, else any plain flash model."""
    for name in (MODEL, *FALLBACK_MODELS):
        if name in available:
            return name
    plain = sorted(n for n in available if "flash" in n and not any(w in n for w in ("image", "lite", "preview")))
    return plain[-1] if plain else MODEL


def _available():
    """Model names the key can use (listed once per session; empty if listing failed)."""
    if _state["available"] is None:
        try:
            _state["available"] = {m.name.split("/", 1)[-1] for m in _client().models.list()}
        except Exception:      # listing failed: try the configured names and let the requests report errors
            _state["available"] = set()
    return _state["available"]


def candidates():
    """MODEL first, then the fallbacks, keeping those the key lists and that still have quota today."""
    available = _available()
    names = [n for n in (MODEL, *FALLBACK_MODELS) if not available or n in available]
    if available and not names:
        names = [pick_model(available)]
    return [n for n in names if n not in _state["exhausted"]]


def to_contents(messages):
    """The full chat history in Gemini's format (assistant turns become "model" turns)."""
    from google.genai import types
    out = []
    for m in messages:
        text = str(m.get("content", "")).strip()
        if m.get("role") not in ("user", "assistant") or not text:
            continue
        out.append(types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=text)]))
    return out


def _status(err):
    code = getattr(err, "code", None) or getattr(err, "status_code", None)
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


def _quota_used_up(err):
    text = str(err).lower()
    return _status(err) == 429 and ("quota" in text or "resource_exhausted" in text or "per day" in text)


def _temporary(err):
    if _status(err) in TEMPORARY:
        return True
    name = type(err).__name__.lower()
    return any(w in name for w in ("timeout", "connect", "network", "remoteprotocol"))


def _config(hint, thinking=True):
    from google.genai import types
    extra = {"thinking_config": types.ThinkingConfig(thinking_level="low")} if thinking else {}
    return types.GenerateContentConfig(system_instruction=system_instruction(hint), **extra)


def stream_reply(messages, hint="auto"):
    """Yield the growing reply. A friendly message replaces the reply when the key or quota is missing."""
    if not _api_key():
        yield NO_KEY
        return
    contents = to_contents(messages)
    if not contents:
        yield ""
        return
    for model in candidates():
        thinking, retried, text = True, False, ""
        while True:
            try:
                stream = _client().models.generate_content_stream(model=model, contents=contents,
                                                                  config=_config(hint, thinking))
                yield ""         # request on its way: the UI shows the typing dots until text arrives
                for chunk in stream:
                    piece = getattr(chunk, "text", None)
                    if piece:
                        text += piece
                        yield text
                _state["answered"] = True
                if not text:
                    yield FAILED
                return
            except Exception as err:  # noqa: BLE001 - every failure becomes a short message in the chat
                if text:              # part of the reply arrived: keep it and say it was cut
                    yield text + "\n\n(The connection dropped; please ask again.)"
                    return
                if _quota_used_up(err):
                    _state["exhausted"].add(model)
                    break             # next model in the list
                if thinking and _status(err) == 400 and "think" in str(err).lower():
                    thinking = False
                    continue
                if _temporary(err) and not retried:
                    retried = True
                    time.sleep(RETRY_WAIT_S)
                    continue
                yield FAILED
                return
    yield NO_QUOTA
