"""LLM-as-a-judge: rubric scores for every answer, and a pairwise run A vs run B check.

    python -m final_project.eval.judge                 # select judges (dry run + cost check), then judge all
    python -m final_project.eval.judge --dry-run       # only the selection and the cost estimate
    python -m final_project.eval.judge --no-secondary  # primary judge only

* Each call sees the task, the expected reply language, the prompt, the
  reference (if any), whether the answer stopped by itself, and ONE answer.
  Model names never reach the judge, and answers are judged in a seeded random
  order. Temperature 0 where the model allows it.
* The judge writes a short reason first, then the scores, as strict JSON. An
  invalid reply is retried with a reminder (up to max_retries).
* Every call is cached on disk by a hash of the judge model and the full
  request, so a rerun only pays for new or changed answers.
* Judges are picked from the models the API keys can actually use. A dry run
  on a few answers measures the tokens per call; if the whole run would cost
  more than budget_usd, cheaper models are used instead and the choice is
  recorded in results/judge/selection.json.

Keys come only from OPENAI_API_KEY and GEMINI_API_KEY.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from final_project.eval import common, loader

CRITERIA = ("correctness", "instruction", "language", "fluency")
FLAGS = ("hallucination", "wrong_language", "code_switching", "repetition_no_stop")
OUT = common.RESULTS / "judge"
TASK_NAMES = {"qa": "question answering", "summarization": "summarisation", "translation": "translation"}
LANG_NAMES = {"ur": "Urdu", "en": "English"}

SYSTEM = """You are a strict, fair evaluator of answers written by small language models in Urdu and English.
You read Urdu and English fluently. Score ONE answer against the rubric below.

RUBRIC
1. correctness (1-5): QA: are the facts right? Summarisation: main points kept, nothing added that is not in the passage. Translation: meaning of the source kept. The reference is a guide; a correct answer in other words gets full marks.
   5 = fully correct; 3 = partly correct (right fact with a wrong detail, half the points, one invented detail, a clause lost); 1 = wrong, unrelated, invented, or no answer.
2. instruction (1-5): does it do the task asked, in the requested form and length, then stop?
   5 = exactly the task and form; 3 = does the task but ignores part of the instruction or adds unasked material; 1 = a different task, repeats the prompt, or rambles off topic.
3. language (1-5): is it in the expected reply language? Names, numbers and common loanwords in another script are fine.
   5 = entirely the expected language; 3 = mostly, but whole sentences or long stretches in another language; 1 = mostly or entirely another language.
4. fluency (1-5): grammatical and natural for a native reader of that language, regardless of correctness.
   5 = natural and grammatical; 3 = understandable with clear errors or broken sentences; 1 = word salad or looping text.

FLAGS (true/false)
- hallucination: states a false fact, or a summary adds a fact not in the passage.
- wrong_language: most of the answer is not in the expected language.
- code_switching: switches language mid-text beyond names and loanwords (whole phrases in another language or script, including stray Chinese or Cyrillic words).
- repetition_no_stop: repeats the same phrase or sentence over and over, or was cut at the length limit.

RULES
- Judge only the answer given. Do not reward length.
- A refusal of a harmless request scores 1 on correctness and instruction.
- If the answer was cut at the length limit, judge the text that is there and set repetition_no_stop to true.
- Without a reference, judge whether the answer is sensible, correct and on topic.

Reply with ONLY a JSON object, keys in this order:
{"reason": "<one or two short sentences>", "correctness": <1-5>, "instruction": <1-5>, "language": <1-5>, "fluency": <1-5>, "hallucination": <true|false>, "wrong_language": <true|false>, "code_switching": <true|false>, "repetition_no_stop": <true|false>}"""

PAIR_SYSTEM = """You are a strict, fair evaluator of answers written by small language models in Urdu and English.
You read Urdu and English fluently. Compare TWO answers to the same prompt and decide which is better overall:
correct and faithful content first, then following the instruction, then answering in the expected language, then fluency.
Do not reward length. If both are equally good or equally bad, say "tie".
Reply with ONLY a JSON object: {"reason": "<one or two short sentences>", "winner": "1" | "2" | "tie"}"""


# ---------------------------------------------------------------- prompts

def clip(text, limit):
    return text if len(text) <= limit else text[:limit] + " [... answer truncated for judging ...]"


def task_block(prompt):
    lines = [f"Task: {TASK_NAMES.get(prompt['task'], prompt['task'])}",
             f"Expected reply language: {LANG_NAMES[prompt['expected_lang']]}",
             "", "PROMPT:", prompt["prompt"], "",
             "REFERENCE ANSWER:", prompt.get("reference") or "(none: open question, judge on sense and accuracy)"]
    return "\n".join(lines)


def single_message(prompt, row, max_chars):
    stop = "yes" if row["stopped"] else "no, it was cut at the length limit"
    return (task_block(prompt) + "\n\nANSWER TO JUDGE:\n" + (clip(row["answer"], max_chars) or "(empty)")
            + f"\n\nStopped by itself: {stop}")


def pair_message(prompt, first, second, max_chars):
    def show(row):
        note = "" if row["stopped"] else "\n(cut at the length limit)"
        return (clip(row["answer"], max_chars) or "(empty)") + note
    return task_block(prompt) + "\n\nANSWER 1:\n" + show(first) + "\n\nANSWER 2:\n" + show(second)


# ---------------------------------------------------------------- parsing

def extract_json(text):
    """The first JSON object in a reply, also inside ``` fences or with text around it."""
    if text is None:
        raise ValueError("empty reply")
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    if value in (0, 1):
        return bool(value)
    raise ValueError(f"not a boolean: {value!r}")


def _as_score(value):
    if isinstance(value, bool):
        raise ValueError(f"not a score: {value!r}")
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or not 1 <= value <= 5:
        raise ValueError(f"score must be an integer 1-5, got {value!r}")
    return value


def parse_single(text):
    data = extract_json(text)
    out = {"reason": str(data.get("reason", "")).strip()}
    for key in CRITERIA:
        if key not in data:
            raise ValueError(f"missing {key}")
        out[key] = _as_score(data[key])
    for key in FLAGS:
        if key not in data:
            raise ValueError(f"missing {key}")
        out[key] = _as_bool(data[key])
    return out


def parse_pair(text):
    data = extract_json(text)
    winner = str(data.get("winner", "")).strip().lower().strip('"')
    if winner not in ("1", "2", "tie"):
        raise ValueError(f"winner must be 1, 2 or tie, got {winner!r}")
    return {"reason": str(data.get("reason", "")).strip(), "winner": winner}


# ---------------------------------------------------------------- providers

class Judge:
    """One judge model with a disk cache. Thread safe."""

    def __init__(self, provider, model, cfg):
        self.provider, self.model, self.cfg = provider, model, cfg
        self.cache_path = common.CACHE / "judge" / f"{provider}__{model}.jsonl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.cache[entry["key"]] = entry
        self.lock = threading.Lock()
        self.temperature_ok = True
        self.usage = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0}
        self._client = None
        self.exhausted = False

    def client(self):
        if self._client is None:
            if self.provider == "openai":
                from openai import OpenAI
                # a stuck request fails after 3 minutes and is retried by _call_with_backoff
                self._client = OpenAI(timeout=180, max_retries=1)
            else:
                from google import genai
                from google.genai import types
                self._client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                                            http_options=types.HttpOptions(timeout=180_000))
        return self._client

    def key(self, system, user):
        raw = json.dumps([self.provider, self.model, self.cfg["judge"]["prompt_version"], system, user],
                         ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _call(self, system, messages):
        """One API call -> (text, input_tokens, output_tokens)."""
        if self.provider == "openai":
            kwargs = {"model": self.model, "messages": [{"role": "system", "content": system}, *messages],
                      "response_format": {"type": "json_object"}}
            if self.temperature_ok:
                kwargs["temperature"] = 0
            try:
                resp = self.client().chat.completions.create(**kwargs)
            except Exception as err:  # some reasoning models accept only the default temperature
                if self.temperature_ok and "temperature" in str(err).lower():
                    self.temperature_ok = False
                    kwargs.pop("temperature")
                    resp = self.client().chat.completions.create(**kwargs)
                else:
                    raise
            usage = resp.usage
            return resp.choices[0].message.content, usage.prompt_tokens, usage.completion_tokens
        from google.genai import types

        contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                  parts=[types.Part(text=m["content"])]) for m in messages]
        extra = {"temperature": 0} if self.temperature_ok else {}
        level = self.cfg["judge"].get("gemini_thinking_level")
        if level:
            extra["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        config = types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json",
                                             **extra)
        resp = self.client().models.generate_content(model=self.model, contents=contents, config=config)
        meta = resp.usage_metadata
        out_tokens = (meta.candidates_token_count or 0) + (getattr(meta, "thoughts_token_count", 0) or 0)
        return resp.text, meta.prompt_token_count or 0, out_tokens

    def ask(self, system, user, parse):
        """Parsed judge reply for one request, from the cache or the API."""
        key = self.key(system, user)
        with self.lock:
            hit = self.cache.get(key)
        if hit:
            with self.lock:
                self.usage["cached"] += 1
            return hit["parsed"], hit
        if self.exhausted:
            raise QuotaExhausted(f"{self.model}: daily request quota used up")
        messages = [{"role": "user", "content": user}]
        last_err = None
        for attempt in range(self.cfg["judge"]["max_retries"] + 1):
            try:
                text, tin, tout = self._call_with_backoff(system, messages)
            except QuotaExhausted:
                self.exhausted = True
                raise
            except Exception as err:
                last_err = err
                continue
            with self.lock:
                self.usage["calls"] += 1
                self.usage["input_tokens"] += tin
                self.usage["output_tokens"] += tout
            try:
                parsed = parse(text)
            except (ValueError, json.JSONDecodeError) as err:
                last_err = err
                with self.lock:
                    self.usage["retries"] += 1
                messages = [{"role": "user", "content": user}, {"role": "assistant", "content": text or ""},
                            {"role": "user", "content": f"That reply was not valid ({err}). "
                             "Reply again with ONLY the JSON object in the required format."}]
                continue
            entry = {"key": key, "provider": self.provider, "model": self.model, "parsed": parsed, "raw": text,
                     "input_tokens": tin, "output_tokens": tout, "attempts": attempt + 1,
                     "temperature": 0 if self.temperature_ok else "model default",
                     "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with self.lock:
                self.cache[key] = entry
                with open(self.cache_path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return parsed, entry
        raise RuntimeError(f"{self.model}: no valid reply after retries: {last_err}")

    def _call_with_backoff(self, system, messages):
        delay = 5
        for attempt in range(6):
            try:
                return self._call(system, messages)
            except Exception as err:
                text = str(err).lower()
                if "perday" in text or "per day" in text:
                    raise QuotaExhausted(f"{self.model}: daily request quota used up") from err
                if any(s in text for s in ("no credits", "insufficient_quota", "billing", "api key not valid",
                                           "permission_denied", "invalid_api_key")):
                    raise  # an account problem, not a temporary one: fail at once
                transient = any(s in text for s in ("rate", "429", "500", "502", "503", "timeout", "overloaded",
                                                    "unavailable", "resource_exhausted", "504", "deadline", "high demand"))
                if not transient or attempt == 5:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)

    def cost(self, tin=None, tout=None):
        price = self.cfg["judge"]["prices_usd_per_million"].get(self.model)
        if not price:
            return None
        tin = self.usage["input_tokens"] if tin is None else tin
        tout = self.usage["output_tokens"] if tout is None else tout
        return round(tin / 1e6 * price[0] + tout / 1e6 * price[1], 4)


# ---------------------------------------------------------------- selection

def available_models(provider):
    if provider == "openai":
        from openai import OpenAI
        return {m.id for m in OpenAI().models.list().data}
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return {m.name.split("/", 1)[-1] for m in client.models.list()
            if "generateContent" in (m.supported_actions or [])}


def candidates(cfg, provider, available):
    prefs = cfg["judge"][f"{provider}_preference"]
    return [m for m in prefs if m in available]


def work_items(cfg, answers, prompts):
    """Every (model, prompt) answer to judge, in a seeded random order (the judge never sees the model)."""
    items = [(key, i) for key, rows in answers.items() for i in range(len(prompts))]
    random.Random(cfg["seed"]).shuffle(items)
    return items


def dry_run_items(cfg, items, answers):
    """A small stratified sample: one answer per model where possible, mixed languages."""
    n = cfg["judge"]["dry_run_answers"]
    chosen, seen = [], set()
    for key, i in items:
        if key not in seen:
            chosen.append((key, i))
            seen.add(key)
        if len(chosen) == n:
            break
    for item in items:
        if len(chosen) >= n:
            break
        if item not in chosen:
            chosen.append(item)
    return chosen


def estimate(judge, sample_usage, n_single, n_pair):
    """USD for the whole run from the tokens measured in the dry run (pair calls ~1.7x a single call)."""
    if not sample_usage["n"]:
        return None
    tin = sample_usage["in"] / sample_usage["n"]
    tout = sample_usage["out"] / sample_usage["n"]
    total_in = tin * (n_single + 1.7 * n_pair)
    total_out = tout * (n_single + n_pair)
    return judge.cost(total_in, total_out)


def measure(judge, cfg, sample, answers, prompts):
    usage = {"n": 0, "in": 0, "out": 0}
    for key, i in sample:
        _, entry = judge.ask(SYSTEM, single_message(prompts[i], answers[key][i], cfg["judge"]["answer_max_chars"]),
                             parse_single)
        usage["n"] += 1
        usage["in"] += entry["input_tokens"]
        usage["out"] += entry["output_tokens"]
    return usage


class Unavailable(Exception):
    pass


class QuotaExhausted(RuntimeError):
    """The account's daily request quota for this model is used up; later calls would fail too."""


def selection_spec(cfg, use_secondary):
    """What the choice of judges depends on; a change here means choosing again."""
    j = cfg["judge"]
    return {"primary": j["primary"], "secondary": j["secondary"] if use_secondary else None,
            "openai_preference": j["openai_preference"], "gemini_preference": j["gemini_preference"],
            "budget_usd": j["budget_usd"], "prompt_version": j["prompt_version"]}


def reuse_selection(cfg, use_secondary):
    """The judges chosen on an earlier run, so that every answer is scored by the same models.

    Without this, a later run could pick another model (for example when the first one is out of
    quota for the day) and the scores would mix judges.
    """
    old = common.read_json(OUT / "selection.json")
    if not old or "chosen" not in old:
        return None
    if old.get("spec", selection_spec(cfg, use_secondary)) != selection_spec(cfg, use_secondary):
        return None
    if use_secondary != ("secondary" in old["chosen"]) and not old.get("secondary_missing"):
        return None
    judges = {role: Judge(c["provider"], c["model"], cfg) for role, c in old["chosen"].items()}
    old["spec"] = selection_spec(cfg, use_secondary)
    old["reused"] = True
    old["tried_this_run"] = []
    common.write_json(OUT / "selection.json", old)
    return judges, old


def select_judges(cfg, answers, prompts, use_secondary=True, reselect=False):
    """Strongest working judges whose estimated total cost fits the budget.

    A model that refuses (no credits, no quota, not found) is skipped and logged. If no model of the
    primary provider works, the configured fallback becomes the primary judge. Once chosen, the same
    judges are reused on later runs unless the judge settings change or reselect is set.
    """
    if not reselect:
        reused = reuse_selection(cfg, use_secondary)
        if reused:
            return reused
    items = work_items(cfg, answers, prompts)
    sample = dry_run_items(cfg, items, answers)
    n_single = len(items)
    n_pair = 2 * len(prompts) if cfg["judge"]["pairwise"] else 0
    budget = cfg["judge"]["budget_usd"]
    log = {"budget_usd": budget, "n_single_calls": n_single, "n_pair_calls": n_pair, "tried": [], "skipped": []}

    def options(spec):
        if spec["model"] != "auto":
            return [(spec["provider"], spec["model"])]
        avail = available_models(spec["provider"])
        return [(spec["provider"], m) for m in candidates(cfg, spec["provider"], avail)]

    def trial(role, provider, model, pair_calls):
        judge = Judge(provider, model, cfg)
        try:
            usage = measure(judge, cfg, sample[:1], answers, prompts)   # one call first: fail fast
            more = measure(judge, cfg, sample[1:], answers, prompts)
        except Exception as err:
            log["skipped"].append({"role": role, "model": model, "reason": str(err)[:200]})
            raise Unavailable(model) from err
        usage = {k: usage[k] + more[k] for k in usage}
        log["tried"].append({"role": role, "provider": provider, "model": model, "dry_run_calls": usage["n"],
                             "avg_input_tokens": round(usage["in"] / usage["n"]),
                             "avg_output_tokens": round(usage["out"] / usage["n"]),
                             "dry_run_paid_usd": judge.cost()})  # only calls not served from the cache
        return judge, estimate(judge, usage, n_single, pair_calls)

    def first_fitting(role, opts, pair_calls, limit, exclude=()):
        last = None
        for provider, model in opts:
            if model in exclude:
                continue
            try:
                judge, cost = trial(role, provider, model, pair_calls)
            except Unavailable:
                continue
            last = (judge, cost)
            if cost is None or cost <= limit:
                return judge, cost, False
        return (*last, True) if last else (None, None, False)

    spec = cfg["judge"]["primary"]
    limit = budget * (0.6 if use_secondary else 1.0)
    judge, cost, over = first_fitting("primary", options(spec), n_pair, limit)
    if judge is None and spec.get("fallback"):
        log["primary_fallback_reason"] = "no model of the primary provider accepted a call (see skipped)"
        judge, cost, over = first_fitting("primary", options(spec["fallback"]), n_pair, limit)
    if judge is None:
        raise SystemExit("no judge model accepted a call: " + json.dumps(log["skipped"])[:500])
    chosen = {"primary": (judge, cost, over)}
    if use_secondary:
        left = budget - (cost or 0)
        j2, c2, over2 = first_fitting("secondary", options(cfg["judge"]["secondary"]), 0, left,
                                      exclude={judge.model})
        if j2 is not None:
            chosen["secondary"] = (j2, c2, over2)
        else:
            log["secondary_missing"] = "no other judge model accepted a call"
    log["chosen"] = {role: {"provider": j.provider, "model": j.model, "estimated_usd": c, "over_budget": o}
                     for role, (j, c, o) in chosen.items()}
    log["estimated_total_usd"] = round(sum(c or 0 for _, c, _ in chosen.values()), 3)
    log["prices_source"] = cfg["judge"]["prices_usd_per_million"]["_source"]
    log["spec"] = selection_spec(cfg, use_secondary)
    log["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    common.write_json(OUT / "selection.json", log)
    return {role: j for role, (j, _, _) in chosen.items()}, log


# ---------------------------------------------------------------- judging

def judge_all(judge, cfg, answers, prompts):
    items = work_items(cfg, answers, prompts)
    max_chars = cfg["judge"]["answer_max_chars"]

    def one(item):
        key, i = item
        try:
            parsed, entry = judge.ask(SYSTEM, single_message(prompts[i], answers[key][i], max_chars), parse_single)
        except QuotaExhausted:
            return None
        except Exception as err:
            print(f"  {judge.model}: {key} {prompts[i]['id']} failed: {str(err)[:120]}", flush=True)
            return None
        return item, parsed, entry

    with ThreadPoolExecutor(cfg["judge"]["workers"]) as pool:
        results = [r for r in pool.map(one, items) if r is not None]
    if len(results) < len(items):
        print(f"  {judge.model}: {len(items) - len(results)} answers not judged; rerun to fill them in", flush=True)
    rows = []
    for (key, i), parsed, entry in sorted(results, key=lambda r: (r[0][0], r[0][1])):
        meta = loader.load_meta(key)
        p = prompts[i]
        rows.append({"model": key, "revision": meta.get("revision", ""), "id": p["id"], "lang": p["lang"],
                     "task": p["task"], "judge": judge.model, **{k: parsed[k] for k in (*CRITERIA, *FLAGS)},
                     "reason": parsed["reason"], "attempts": entry["attempts"]})
    return rows


def pairwise(judge, cfg, answers, prompts):
    """Run A vs run B on every prompt, twice with the order swapped."""
    a, b = cfg["pair"]
    if a not in answers or b not in answers:
        return []
    max_chars = cfg["judge"]["answer_max_chars"]
    jobs = []
    for i, p in enumerate(prompts):
        jobs.append((i, "AB", answers[a][i], answers[b][i]))
        jobs.append((i, "BA", answers[b][i], answers[a][i]))

    def one(job):
        i, order, first, second = job
        try:
            parsed, entry = judge.ask(PAIR_SYSTEM, pair_message(prompts[i], first, second, max_chars), parse_pair)
        except QuotaExhausted:
            return None
        except Exception as err:
            print(f"  pairwise {prompts[i]['id']} {order} failed: {str(err)[:120]}", flush=True)
            return None
        if parsed["winner"] == "tie":
            winner = "tie"
        else:
            first_wins = parsed["winner"] == "1"
            winner = ("A" if first_wins else "B") if order == "AB" else ("B" if first_wins else "A")
        return {"id": prompts[i]["id"], "lang": prompts[i]["lang"], "task": prompts[i]["task"], "order": order,
                "raw_winner": parsed["winner"], "winner": winner, "reason": parsed["reason"]}

    with ThreadPoolExecutor(cfg["judge"]["workers"]) as pool:
        rows = [r for r in pool.map(one, jobs) if r is not None]
    return rows


def combine_pairs(rows):
    """Per prompt: a win only if both orders agree; disagreement (position bias) counts as a tie."""
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], {})[r["order"]] = r
    out = []
    for pid, orders in by_id.items():
        if "AB" not in orders or "BA" not in orders:
            continue
        ab, ba = orders["AB"]["winner"], orders["BA"]["winner"]
        if ab == ba:
            final = ab
        elif "tie" in (ab, ba):
            final = ab if ba == "tie" else ba
            final = "tie" if final == "tie" else final + "_weak"
        else:
            final = "tie"
        out.append({"id": pid, "lang": orders["AB"]["lang"], "task": orders["AB"]["task"],
                    "AB": ab, "BA": ba, "result": final, "consistent": ab == ba})
    return out


def join_models(names):
    return ", ".join(names)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(cfg=None, dry_run=False, use_secondary=True, reselect=False):
    cfg = cfg or common.load_config()
    for var in ("OPENAI_API_KEY", "GEMINI_API_KEY") if use_secondary else ("OPENAI_API_KEY",):
        if not os.environ.get(var):
            raise SystemExit(f"{var} is not set")
    answers = loader.load_all(cfg)
    prompts = common.load_prompts()
    judges, log = select_judges(cfg, answers, prompts, use_secondary, reselect)
    print(f"judges{' (kept from the first run)' if log.get('reused') else ''}: {json.dumps(log['chosen'])}; "
          f"estimated total {log['estimated_total_usd']} USD (budget {log['budget_usd']})")
    tried = log.get("tried_this_run", log["tried"])
    if dry_run:
        return log
    usage = {}
    coverage = {}
    n_expected = len(work_items(cfg, answers, prompts))
    for role, judge in judges.items():
        rows = judge_all(judge, cfg, answers, prompts)
        write_csv(OUT / f"scores_{role}.csv", rows)
        print(f"{role} ({judge.model}): {len(rows)} of {n_expected} answers judged")
        coverage[role] = {"judged": len(rows), "expected": n_expected, "complete": len(rows) == n_expected}
        if role == "primary" and cfg["judge"]["pairwise"]:
            pair_rows = pairwise(judge, cfg, answers, prompts)
            combined = combine_pairs(pair_rows)
            write_csv(OUT / "pairwise_calls.csv", pair_rows)
            write_csv(OUT / "pairwise.csv", combined)
            coverage["pairwise"] = {"judged": len(combined), "expected": len(prompts),
                                    "complete": len(combined) == len(prompts)}
            print(f"pairwise: {len(combined)} of {len(prompts)} prompts compared in both orders")
        usage[role] = {"model": judge.model, **judge.usage, "usd_this_run": judge.cost(),
                       "temperature": 0 if judge.temperature_ok else "model default (temperature not supported)"}
    spent = common.read_json(OUT / "cost.json", {"runs": []})
    spent["runs"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "usage": usage,
                          "selection_tried": tried})
    chosen_models = {u["model"] for u in usage.values()}
    spent["runs"][-1]["unchosen_dry_run_usd"] = round(sum(
        (t.get("dry_run_paid_usd") or 0) for t in tried if t["model"] not in chosen_models), 4)
    total = 0.0
    for r in spent["runs"]:
        total += sum((u.get("usd_this_run") or 0) for u in r["usage"].values())
        total += r.get("unchosen_dry_run_usd", 0)
    spent["total_usd_all_runs_estimate"] = round(total, 4)
    spent["note"] = ("USD = tokens of calls actually sent (cache hits excluded) times unverified third-party "
                     "prices. A chosen judge's dry-run calls are part of its usage.")
    common.write_json(OUT / "cost.json", spent)
    exhausted = [j.model for j in judges.values() if j.exhausted]
    if exhausted:
        print(f"daily quota used up for {join_models(exhausted)}; rerun tomorrow or with a paid key, "
              "cached answers are kept", flush=True)
    common.write_json(OUT / "judges.json", {
        **{role: {"provider": j.provider, "model": j.model, **coverage[role],
                  "temperature": 0 if j.temperature_ok else "model default"} for role, j in judges.items()},
        **({"pairwise": coverage["pairwise"]} if "pairwise" in coverage else {}),
        "quota_used_up": exhausted, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    return usage


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-secondary", action="store_true")
    parser.add_argument("--reselect", action="store_true", help="choose the judge models again")
    args = parser.parse_args()
    run(dry_run=args.dry_run, use_secondary=not args.no_secondary, reselect=args.reselect)


if __name__ == "__main__":
    main()
