"""Stage 2 on a reduced budget: all three mixes in one sitting on a free GPU.

    python -m final_project.cpt.run_reduced

The method is the one in cpt.json. Only the sizes are smaller: 2M training
tokens per mix instead of 30M, with smaller validation and held-out sets. The
Urdu text comes from the val and test files of the earlier corpus split in the
shared data folder (without the Wikipedia dump), so no large upload is needed.
The pilot is not run.
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.request

from final_project import ROOT

TRAIN_TOKENS = 2_000_000
# Files in the "clean" folder linked from the Assignment 1 report.
URDU_POOL_ID = "1ECmMDFI21FlB7ksOlDms3AocyIiyUnFC"      # val.txt, used for training
URDU_EVAL_ID = "1j7f2SL9E9xbDbP4GYcNvX-4hD_a5Ex_p"      # test.txt, used for evaluation
EVAL_DOCS = 200

WORK = ROOT / "final_project" / "data" / "reduced"
REPORTS = ROOT / "final_project" / "reports" / "cpt"
INDEX = ROOT / "assignment1" / "data" / "doc_index.tsv"
END = "<|endoftext|>"

CPT_SETTINGS = [
    f"train.train_tokens={TRAIN_TOKENS}",
    "train.eval_points=5",
    "train.save_points=5",
    "train.monitor_tokens=50000",
    "eval.val_max_tokens=100000",
]


def documents(file_id):
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download"
    with urllib.request.urlopen(url) as response:
        text = response.read().decode("utf-8")
    return [doc.strip() for doc in text.split(END) if doc.strip()]


def write_splits(folder):
    """train.txt from one file; val.txt and test.txt from separate parts of the other."""
    pool, other = documents(URDU_POOL_ID), documents(URDU_EVAL_ID)
    splits = {"train": pool, "val": other[:EVAL_DOCS], "test": other[EVAL_DOCS:2 * EVAL_DOCS]}
    folder.mkdir(parents=True, exist_ok=True)
    for name, docs in splits.items():
        with open(folder / f"{name}.txt", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(f"{doc}\n{END}\n" for doc in docs))


def data_config():
    with open(ROOT / "final_project" / "configs" / "data.json", encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["output_dir"] = str(WORK)
    cfg["reports_dir"] = str(REPORTS / "data")
    cfg["urdu"]["heldout_tokens"] = 100_000
    cfg["english"].update(heldout_tokens=100_000, pool_tokens=int(TRAIN_TOKENS * 0.35), shuffle_buffer=1000)
    cfg["cpt"].update(train_tokens=TRAIN_TOKENS, val_tokens=100_000)
    path = WORK / "data.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return path


def main():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("A GPU is needed. In Colab: Runtime > Change runtime type > T4 GPU.")
    clean = WORK / "clean"
    write_splits(clean)
    env = {**os.environ, "URDU_CLEAN_DIR": str(clean), "CPT_DATA_DIR": str(WORK),
           "CPT_OUTPUT_DIR": str(WORK / "runs"), "PYTHONUTF8": "1"}

    def run(module, *args):
        subprocess.run([sys.executable, "-m", f"final_project.{module}", *args], cwd=ROOT, env=env, check=True)

    config = str(data_config())
    # The source index describes the current corpus, not these files, so every
    # document is left unlabelled while they are prepared.
    original = INDEX.read_bytes()
    try:
        INDEX.write_text("split\tposition\tsource\tbytes\tlines\n", encoding="utf-8")
        run("data_prep.prepare_urdu", "--config", config)
    finally:
        INDEX.write_bytes(original)
    run("data_prep.fetch_english", "--config", config)
    run("data_prep.build_cpt_mixes", "--config", config)
    run("cpt.run_all", *[part for item in CPT_SETTINGS for part in ("--set", item)])

    shutil.copy(ROOT / "final_project" / "docs" / "02_continual_pretraining.md", REPORTS / "stage_doc.md")
    archive = shutil.make_archive(str(WORK / "cpt_results"), "zip", REPORTS)
    print(f"\nFinished. Results: {archive}")


if __name__ == "__main__":
    main()
