"""Part B evidence for the report: training time and machine, fast against
reference training, the encoded corpus and the pre-tokenisation pattern.

    python -m assignment1.analysis.training_summary

Reads the training log and the JSON files in the work folder. Anything not yet
produced is listed as pending.
"""
import json

from assignment1.analysis.common import ROOT, md_code, md_table, save
from assignment1.tokenizer import bpe
from assignment1.tools.datapaths import work_dir


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    train = load(ROOT / "tokenizer" / "urdu_bpe_train_log.json")
    fvr = load(work_dir() / "fast_vs_reference.json")
    enc = load(work_dir() / "encode_stats.json")
    bins = load(work_dir() / "check_bins.json")
    rows, pending = [], []

    if train:
        m = train["machine"]
        rows += [
            [f"Training time ({train['method']}, {train['input_bytes'] / 1e6:,.0f} MB of train.txt)",
             f"{train['seconds'] / 3600:.2f} h ({train['seconds']:,.0f} s)"],
            ["Merges learned", f"{train['merges']:,}"],
            ["Peak memory", f"{train['peak_memory_mb']:,.0f} MB" if train["peak_memory_mb"] else "n/a"],
            ["Machine", f"{m['cpu']}, {m['logical_cpus']} logical CPUs, {m['ram_gb']} GB RAM, "
                        f"{m['os']}, Python {m['python']}"],
        ]
    else:
        pending.append("python -m assignment1.tokenizer.train_tokenizer")
    if fvr:
        rows += [["Fast vs reference, 1 MB sample",
                  f"{fvr['merges_fast']} merges, identical: {'yes' if fvr['identical'] else 'NO'}; "
                  f"reference {fvr['seconds_reference']:.1f} s, fast {fvr['seconds_fast']:.1f} s "
                  f"({fvr['seconds_reference'] / max(fvr['seconds_fast'], 0.01):.0f}x)"]]
    else:
        pending.append("python -m unittest assignment1.tests.test_fast_matches_reference")
    if enc:
        for split, s in enc["splits"].items():
            rows.append([f"{split}.bin", f"{s['tokens']:,} tokens ({s['bin_bytes'] / 1e6:.0f} MB), "
                         f"{s['tokens_per_word']:.2f} tokens/word, {s['bytes_per_token']:.2f} "
                         f"bytes/token, encoded in {s['seconds']:,.0f} s"])
    else:
        pending.append("python -m assignment1.tokenizer.encode_corpus")
    if bins:
        ok = not bins["problems"]
        detail = "; ".join(f"{s['split']}: max ID {s['max_id']}, "
                           f"{s['documents_round_tripped']:,} documents round-tripped"
                           for s in bins["splits"])
        rows.append(["check_bins.py", ("passed. " if ok else "FAILED. ") + detail])
    else:
        pending.append("python -m assignment1.tools.check_bins")

    text = md_table(["Measure", "Value"], rows) if rows else ""
    if pending:
        text += "\n*Pending: " + "; ".join(f"`{p}`" for p in pending) + ".*\n"
    save("b_training.md", text)
    save("b_pattern.md", md_code(bpe.PATTERN) + "\n")


if __name__ == "__main__":
    main()
