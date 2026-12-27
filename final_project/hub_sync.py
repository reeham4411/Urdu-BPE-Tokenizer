"""Keep the project's data, checkpoints and reports in a private Hugging Face repository.

    python -m final_project.hub_sync push --data      # after data preparation
    python -m final_project.hub_sync pull             # at the start of every Colab session
    python -m final_project.hub_sync push             # checkpoints, finished runs and reports
    python -m final_project.hub_sync pull --only data --only runs/sft_runs   # only some folders

A free Colab session ends after a few hours and its disk is wiped, and a full
Google Drive cannot hold the checkpoints. The repository keeps everything
between sessions: pull restores it, and training resumes from the last
checkpoint. The repository is a private dataset repository, so only its owner
and people they add can read it. Log in first (hf auth login, or HF_TOKEN).
"""
import argparse
import os

from final_project import ROOT
from final_project.cpt import common as cpt_common
from final_project.sft import common as sft_common

DEFAULT_REPO = "urdu-llm-workspace"
DATA_PARTS = ("urdu", "english", "cpt", "sft")


def places(only=()):
    """{path in the repository: local folder}. The run folders follow CPT_OUTPUT_DIR and SFT_OUTPUT_DIR.

    only keeps the paths that start with one of its prefixes, so a second session
    working on another stage leaves the first session's folders alone.
    """
    data = ROOT / "final_project" / "data"
    out = {f"data/{part}": data / part for part in DATA_PARTS}
    out["runs/cpt_runs"] = cpt_common.output_dir(cpt_common.load_config())
    out["runs/sft_runs"] = sft_common.output_dir(sft_common.load_config())
    for stage in ("cpt", "sft"):
        out[f"reports/{stage}"] = ROOT / "final_project" / "reports" / stage
    if only:
        out = {remote: local for remote, local in out.items() if remote.startswith(tuple(only))}
    return out


def repo_id(api, name):
    return name if "/" in name else f"{api.whoami()['name']}/{name}"


def push(api, repo, data, only=()):
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for remote, local in places(only).items():
        if not only and remote.startswith("data/") != data or not local.is_dir() or not any(local.iterdir()):
            continue
        print(f"uploading {local} -> {repo}/{remote}", flush=True)
        # Training keeps only its last checkpoint; older ones are removed from the repository too.
        stale = ["*/checkpoint-*/*"] if remote.startswith("runs/") else None
        # The pools the mixes were drawn from are not needed for training.
        skip = ["train.jsonl"] if remote in ("data/urdu", "data/english") else None
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(local), path_in_repo=remote,
                          delete_patterns=stale, ignore_patterns=skip, commit_message=f"Sync {remote}")


def pull(repo, only=()):
    from huggingface_hub import snapshot_download

    wanted = places(only)
    patterns = [f"{remote}/**" for remote in wanted] if only else None
    cache = snapshot_download(repo, repo_type="dataset", allow_patterns=patterns)
    for remote, local in wanted.items():
        source = os.path.join(cache, remote)
        if not os.path.isdir(source):
            continue
        local.mkdir(parents=True, exist_ok=True)
        print(f"restoring {remote} -> {local}", flush=True)
        # Copies rather than links: training writes into these folders.
        os.system(f'cp -rL "{source}/." "{local}/"')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=("push", "pull"))
    parser.add_argument("--data", action="store_true", help="push the datasets instead of runs and reports")
    parser.add_argument("--repo", default=os.environ.get("HUB_SYNC_REPO", DEFAULT_REPO),
                        help=f"repository name or id (default: {DEFAULT_REPO} under the logged in user)")
    parser.add_argument("--only", action="append", default=[], metavar="PREFIX",
                        help="only these repository folders, for example data or runs/sft_runs (repeatable)")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    repo = repo_id(api, args.repo)
    if args.action == "push":
        push(api, repo, args.data, args.only)
    else:
        pull(repo, args.only)


if __name__ == "__main__":
    main()
