"""Paths, config and model resolution shared by the stage 4 scripts.

Every model is pinned to a Hub commit: "revision" in config.json may be a branch
("main") or a commit hash, and the hash it resolves to is written next to every
output, so a result always says which weights produced it.
"""
import json
import os
from pathlib import Path

from final_project import ROOT

EVAL_DIR = ROOT / "final_project" / "eval"
CONFIG_PATH = EVAL_DIR / "config.json"
RESULTS = EVAL_DIR / "results"
PLOTS = EVAL_DIR / "plots"
CACHE = EVAL_DIR / "cache"
PROMPTS_PATH = ROOT / "final_project" / "eval_prompts" / "bilingual_prompts.jsonl"


def setup_hf_home(cfg=None):
    """Keep the Hugging Face cache off the system drive. Call before importing transformers."""
    cfg = cfg or load_config()
    os.environ.setdefault("HF_HOME", cfg.get("hf_home_default", "E:/hf_cache"))
    # The Xet transfer backend stalled on this connection (16 KB in 20 s); plain HTTP
    # downloads at the line speed. Set HF_HUB_DISABLE_XET=0 to use Xet again.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return os.environ["HF_HOME"]


def load_config(path=None):
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_prompts():
    return read_jsonl(PROMPTS_PATH)


def resolve_revision(repo_id, revision="main", repo_type="model"):
    """The commit hash a branch or tag points to now."""
    from huggingface_hub import HfApi

    api = HfApi()
    info = (api.dataset_info if repo_type == "dataset" else api.model_info)(repo_id, revision=revision)
    return info.sha


def snapshot(repo_id, sha, repo_type="model", allow_patterns=None):
    """Local folder with the files of one exact commit (downloaded into HF_HOME)."""
    import time

    from huggingface_hub import snapshot_download

    for attempt in range(1, 7):     # home connections drop; finished files stay cached between tries
        try:
            return snapshot_download(repo_id, revision=sha, repo_type=repo_type, allow_patterns=allow_patterns)
        except Exception as err:    # noqa: BLE001 - network errors come from several libraries
            if attempt == 6:
                raise
            print(f"download of {repo_id} failed ({type(err).__name__}), retry {attempt} in {30 * attempt} s", flush=True)
            time.sleep(30 * attempt)


def judge_coverage():
    """How many answers each judge has scored so far (written by judge.py)."""
    return read_json(RESULTS / "judge" / "judges.json", {})


def judge_complete(part):
    """True once a judge ("primary", "secondary" or "pairwise") has scored every item.

    Partial judge results are never used downstream, so a run cut short by a quota cannot be mistaken
    for a final result.
    """
    cov = judge_coverage().get(part)
    return bool(cov and cov.get("complete"))


def model_keys(cfg):
    return list(cfg["models"])


def label(cfg, key):
    return cfg["models"].get(key, {}).get("label", key)
