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
"""
import threading

from final_project.eval import common

DEFAULTS = {"max_new_tokens": 384, "repetition_penalty": 1.15, "temperature": 0.0}
SYSTEM_DEFAULT = "You are a helpful assistant."
HINTS = {"auto": None, "ur": "Always reply in Urdu (اردو میں جواب دیں).", "en": "Always reply in English."}
MAX_HISTORY_TOKENS = 3000

_lock = threading.Lock()
_loaded = {"key": None, "model": None, "tokenizer": None, "revision": None}


def list_models():
    """[(key, label, hf_id)] of the models in the evaluation config."""
    cfg = common.load_config()
    return [(k, v["label"], v["hf_id"]) for k, v in cfg["models"].items()]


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

    spec = cfg["models"][key]
    sha = common.resolve_revision(spec["hf_id"], spec.get("revision", "main"))
    tokenizer = AutoTokenizer.from_pretrained(spec["hf_id"], revision=sha)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(spec["hf_id"], revision=sha, dtype=dtype).to(device).eval()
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
    import torch
    from transformers import TextIteratorStreamer

    max_new_tokens = int(max_new_tokens or DEFAULTS["max_new_tokens"])
    repetition_penalty = float(repetition_penalty or DEFAULTS["repetition_penalty"])
    temperature = float(DEFAULTS["temperature"] if temperature is None else temperature)
    with _lock:   # one generation at a time: the CPU has room for one model
        state = _load(model_key)
        tok, model = state["tokenizer"], state["model"]
        inputs = prompt_ids(tok, build_messages(messages, hint)).to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=600)
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=max_new_tokens,
                      repetition_penalty=repetition_penalty, eos_token_id=_stop_ids(tok),
                      pad_token_id=tok.pad_token_id)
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
            text += piece
            yield text
        thread.join()
        if errors:
            raise errors[0]


def model_info(model_key):
    """Hub id and commit of a model (loads nothing)."""
    cfg = common.load_config()
    spec = cfg["models"][model_key]
    return {"key": model_key, "label": spec["label"], "hf_id": spec["hf_id"],
            "revision": common.resolve_revision(spec["hf_id"], spec.get("revision", "main")),
            "note": spec.get("note", ""), "defaults": DEFAULTS}
