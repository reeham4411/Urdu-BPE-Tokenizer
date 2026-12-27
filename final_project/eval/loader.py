"""Read answer files with proper types.

generate.py writes booleans and numbers. A file that went through a spreadsheet
or pandas with dtype=str comes back with strings instead ("True", "384",
"0.0"), and "False" is then truthy. This loader accepts both, converts in memory
and never writes to the files.
"""
from pathlib import Path

from final_project.eval import common

BOOL_FIELDS = ("right_language", "stopped", "empty")
INT_FIELDS = ("answer_tokens",)
FLOAT_FIELDS = ("chinese_share",)
OPTIONAL_TEXT = ("reference", "reply_lang")


def to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no", ""):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def to_int(value):
    if isinstance(value, bool):
        raise ValueError(f"not an integer: {value!r}")
    if isinstance(value, int):
        return value
    return int(float(str(value).strip()))


def to_float(value):
    if isinstance(value, bool):
        raise ValueError(f"not a number: {value!r}")
    return float(str(value).strip()) if not isinstance(value, (int, float)) else float(value)


def normalise_row(row):
    out = dict(row)
    for key in BOOL_FIELDS:
        if key in out:
            out[key] = to_bool(out[key])
    for key in INT_FIELDS:
        if key in out:
            out[key] = to_int(out[key])
    for key in FLOAT_FIELDS:
        if key in out:
            out[key] = to_float(out[key])
    for key in OPTIONAL_TEXT:
        if key in out and (out[key] is None or str(out[key]).strip() in ("", "None", "null")):
            out[key] = None
    out["answer"] = "" if out.get("answer") is None else str(out["answer"])
    return out


def load_answers(path):
    return [normalise_row(r) for r in common.read_jsonl(Path(path))]


def answers_path(key):
    return common.RESULTS / "generation" / "responses" / f"{key}.jsonl"


def load_meta(key):
    return common.read_json(common.RESULTS / "generation" / "responses" / f"{key}.meta.json", {})


def load_all(cfg):
    """{model key: [rows]} for every configured model that has answers, in prompt order."""
    prompts = [p["id"] for p in common.load_prompts()]
    out = {}
    for key in common.model_keys(cfg):
        path = answers_path(key)
        if not path.exists():
            continue
        rows = {r["id"]: r for r in load_answers(path)}
        missing = [pid for pid in prompts if pid not in rows]
        if missing:
            raise ValueError(f"{path} lacks answers for {missing[:3]}...")
        out[key] = [rows[pid] for pid in prompts]
    return out
