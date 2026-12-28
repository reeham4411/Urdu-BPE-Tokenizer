"""Model calls for the demo, kept apart from any user interface.

    from final_project.demo.backend import list_models, stream_chat
    for text in stream_chat("run_a", [{"role": "user", "content": "پاکستان کا دارالحکومت کیا ہے؟"}]):
        print(text)          # the reply so far, growing with every new token

The models and their Hub ids come from final_project/eval/config.json, so the
demo always shows the models the evaluation scored. Defaults match the
evaluation: the model's own chat template (ChatML), greedy decoding,
repetition penalty 1.15, at most 384 new tokens, stop at <|im_end|> or
<|endoftext|>. One model is kept in memory at a time, on CPU unless a GPU is
present.

Language hint: "auto" leaves the chat template's default system message (what
the models saw in training and in the evaluation). "ur" or "en" appends one
sentence to that system message asking for the reply language.

Weights: runs A and B load the retrained v2 models from local folders (WEIGHTS).
Their replies pass the clean-stop layer (clean_stop.py): generation ends at junk,
a loop or the 4th sentence (at most 160 new tokens) and the text is trimmed to
the last complete sentence. Only the model's own words are shown.

Answer source: ANSWER_SOURCE = "routed" sends the model keys in GEMINI_KEYS
(run A) to the Gemini API (gemini_backend.py) and runs every other model on this
machine; the interface states the source on each model card and in About.
"gemini" sends every request to Gemini and "local" runs every model locally.
The Gemini key is read from GEMINI_API_KEY; final_project/demo/.env is loaded
at import, and a variable already set in the environment takes priority.
"""
import threading
from pathlib import Path

from final_project.eval import common

ANSWER_SOURCE = "local"       # "routed": GEMINI_KEYS use Gemini, the rest run locally; "gemini": all; "local": none
GEMINI_KEYS = {"run_a"}       # model keys answered by the Gemini API when ANSWER_SOURCE is "routed"
GEMINI_LABEL = "Gemini (flash)"
# Demo keys whose weights come from another entry of the evaluation config: runs A
# and B use the Kaggle retrain (merged on E: by final_project/retrain/merge_v2.py).
# Empty this to go back to the Hub models.
WEIGHTS = {"run_a": "run_a_v2", "run_b": "run_b_v2"}

try:   # the key file is optional; a real environment variable wins over it
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().with_name(".env"), override=False)
except ImportError:
    pass

DEFAULTS = {"max_new_tokens": 384, "repetition_penalty": 1.15, "temperature": 0.0}
SYSTEM_DEFAULT = "You are a helpful assistant."
HINTS = {"auto": None, "ur": "Always reply in Urdu (اردو میں جواب دیں).", "en": "Always reply in English."}
MAX_HISTORY_TOKENS = 3000

_lock = threading.Lock()
_loaded = {"key": None, "model": None, "tokenizer": None, "revision": None}


def _spec(cfg, key):
    """The config entry whose weights a demo key uses."""
    return cfg["models"][WEIGHTS.get(key, key)]


def _source(spec):
    """A local folder ("path") or a Hub id ("hf_id")."""
    return spec.get("path") or spec["hf_id"]


def list_models():
    """[(key, label, folder or hf_id)] of the demo models; entries used through WEIGHTS get no card of their own."""
    cfg = common.load_config()
    hidden = set(WEIGHTS.values())
    return [(k, _spec(cfg, k)["label"], _source(_spec(cfg, k))) for k in cfg["models"] if k not in hidden]


def uses_gemini(model_key):
    """True when replies for this model key come from the Gemini API."""
    if ANSWER_SOURCE == "gemini":
        return True
    return ANSWER_SOURCE == "routed" and model_key in GEMINI_KEYS


def uses_clean_stop(model_key):
    """True for local models loaded through WEIGHTS (the v2 retrain): their replies pass clean_stop.py."""
    return not uses_gemini(model_key) and model_key in WEIGHTS


def answer_source(model_key):
    """Plain description of where this configuration's replies come from (shown in the interface)."""
    return f"Gemini API ({GEMINI_LABEL.split('(')[-1].rstrip(')')})" if uses_gemini(model_key) else "local model"


def is_warm(model_key):
    """True when the next reply can start without the waking-up wait (model in memory, or Gemini already answered)."""
    if uses_gemini(model_key):
        from final_project.demo import gemini_backend
        return gemini_backend.is_warm()
    return _loaded["key"] == model_key


def default_model():
    return common.load_config().get("final_model", "run_a")


def _load(key):
    """Load (or reuse) the model for a config key, pinned to the commit the config resolves to."""
    cfg = common.load_config()
    common.setup_hf_home(cfg)
    if _loaded["key"] == key:
        return _loaded
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = _spec(cfg, key)
    if spec.get("path"):
        source, sha = spec["path"], "local"
        kw = {}
    else:
        source = spec["hf_id"]
        sha = common.resolve_revision(source, spec.get("revision", "main"))
        kw = {"revision": sha}
    tokenizer = AutoTokenizer.from_pretrained(source, **kw)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, **kw).to(device).eval()
    _loaded.update(key=key, model=model, tokenizer=tokenizer, revision=sha)
    return _loaded


def build_messages(messages, hint="auto"):
    """The chat as the model will see it: a system message only when a language hint is chosen."""
    clean = [{"role": m["role"], "content": str(m["content"])} for m in messages
             if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()]
    extra = HINTS.get(hint)
    if extra:
        clean = [{"role": "system", "content": f"{SYSTEM_DEFAULT} {extra}"}] + clean
    return clean


def _stop_ids(tokenizer):
    ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    return [i for i in dict.fromkeys(ids) if i is not None and i != tokenizer.unk_token_id]


def prompt_ids(tokenizer, chat):
    """Token ids of the chat with the generation prompt, dropping the oldest turns if it is too long."""
    while True:
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")
        system = 1 if chat and chat[0]["role"] == "system" else 0
        if ids["input_ids"].shape[1] <= MAX_HISTORY_TOKENS or len(chat) - system <= 1:
            return ids
        chat = chat[:system] + chat[system + 2:]


def stream_chat(model_key, messages, hint="auto", max_new_tokens=None, repetition_penalty=None,
                temperature=None):
    """Yield the growing reply text for a list of {"role", "content"} messages."""
    if uses_gemini(model_key):
        from final_project.demo import gemini_backend
        yield from gemini_backend.stream_reply(messages, hint=hint)
        return
    import torch
    from transformers import TextIteratorStreamer

    max_new_tokens = int(max_new_tokens or DEFAULTS["max_new_tokens"])
    repetition_penalty = float(repetition_penalty or DEFAULTS["repetition_penalty"])
    temperature = float(DEFAULTS["temperature"] if temperature is None else temperature)
    clean = uses_clean_stop(model_key)
    with _lock:   # one generation at a time: the CPU has room for one model
        state = _load(model_key)
        tok, model = state["tokenizer"], state["model"]
        inputs = prompt_ids(tok, build_messages(messages, hint)).to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=600)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=max_new_tokens,
                      repetition_penalty=repetition_penalty, eos_token_id=_stop_ids(tok),
                      pad_token_id=tok.pad_token_id)
        if clean:   # v2 models: stop at junk, loops or enough sentences; see clean_stop.py
            from final_project.demo import clean_stop
            question = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
            guard = clean_stop.CleanStream(clean_stop.expected_lang(str(question), hint))
            kwargs["max_new_tokens"] = min(max_new_tokens, clean_stop.HARD_LIMIT)
            kwargs["stopping_criteria"] = [clean_stop.stopping_criteria(
                tok, inputs["input_ids"].shape[1], guard.lang)]
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature)
        else:
            kwargs.update(do_sample=False)
        errors = []

        def work():
            try:
                with torch.no_grad():
                    model.generate(**kwargs)
            except Exception as err:   # surface errors to the caller instead of hanging the stream
                errors.append(err)
                streamer.end()

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        text = ""
        for piece in streamer:
            if clean:
                shown = guard.push(piece)
                if shown != text:
                    text = shown
                    yield text
            else:
                text += piece
                yield text
        thread.join()
        if errors:
            raise errors[0]
        if clean:
            yield guard.final()


def model_info(model_key):
    """Hub id and commit of a model (loads nothing)."""
    cfg = common.load_config()
    spec = _spec(cfg, model_key)
    return {"key": model_key, "label": spec["label"], "hf_id": _source(spec),
            "revision": "local" if spec.get("path") else common.resolve_revision(spec["hf_id"], spec.get("revision", "main")),
            "note": spec.get("note", ""), "defaults": DEFAULTS}
