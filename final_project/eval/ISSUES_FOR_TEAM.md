# Issues for the team

Found while preparing stage 4. Nothing below was changed in anyone's files; each item has the evidence and a suggested fix for its owner. Checked on 2026-12-27.

## 1. Urdu source labels are wrong (data preparation, Adeena)

**What.** The CPT data was built from the earlier corpus split (`clean/`, without the Wikipedia dump), but every document's source label was taken by position from the index of the final split (`clean_v2`, with the dump). So the labels do not belong to the documents.

**Evidence.**

| | train docs | val docs | test docs | sources |
|---|---|---|---|---|
| `final_project/reports/urdu_prep.json` (`docs_in`) | 141,939 | 1,448 | 1,448 | |
| local `clean/train.txt`, `val.txt`, `test.txt` (count of `<|endoftext|>` lines) | 141,939 | 1,448 | 1,448 | ufal, urwiki, urwikisource |
| local `clean_v2/` (the 1.2 GB corpus of the data card) | 332,678 | 3,394 | 3,394 | adds wikipedia_dump |
| old index `v1_backup/doc_index.tsv` | ufal 133,883 + urwiki 7,578 + urwikisource 478 = 141,939 | | | no wikipedia_dump |

`prepare_urdu.py` reads `assignment1/data/doc_index.tsv` (the `clean_v2` index) and assigns `sources[split][pos]` to the document at position `pos` of the old files. The result says 57.3% of the training tokens are `wikipedia_dump` (`urdu_prep.json`, `data_stats.md`), but the split that was read contains no dump text at all.

The CPT stage's reduced run avoided this: it blanked the index while preparing its data, so its documents are labelled `unknown` (`final_project/reports/cpt/data/urdu_prep.json`). The full-budget data in the workspace still carries the wrong labels.

**Effect.** Token and document totals are right. Per-source numbers are wrong: the source table in `data_stats.md`, the `source` field of every Urdu record in `data/urdu/*.jsonl` and the CPT mixes, and any per-source perplexity table built from them (the CPT stage reports perplexity by source). The project also did not use the 1.2 GB corpus the README and data card describe; the Urdu pool is the 0.74 GB earlier split, which is mostly UFAL.

**Suggested fix.** Either point `URDU_CLEAN_DIR` at `clean_v2/` and rebuild (changes every downstream dataset, so only if CPT is rerun anyway), or keep the data and relabel it with `v1_backup/doc_index.tsv`, which matches the old split document for document. In both cases fix the wording "1.2 GB corpus" in the stage docs and report.

## 2. Public dataset holds non-commercial UFAL text, and hub.json says private (whoever owns the Hub repos, Laiba)

**What.** `LaibaRiaz56/urdu-llm-workspace` is a public dataset. It holds `data/urdu/*.jsonl` and the CPT mixes, which are mostly UFAL UrMonoCorp text (CC BY-NC-SA 3.0). The Assignment 1 data card says "the text stays inside the course", and the Assignment 1 handout says not to publish text we have no right to redistribute.

**Evidence.** `HfApi().repo_info(...)` on 2026-12-27: the dataset and both model repos report `private: False`. `final_project/reports/sft/hub.json` says `"public": false`.

**Suggested fix.** Make the dataset private (Settings > Change visibility); the models can stay public under CC BY-NC-SA. Add teammates as collaborators instead. Update `hub.json` to match the real visibility.

## 3. Local Mac paths left in result files (SFT, Laiba)

**What.** The path `/Users/macbookpro/Desktop/Urdu-BPE-Tokenizer-1/...` (a local user name and folder) is still published in a few places. The retrain on 2026-12-27 already removed it from the stage document, `results.md` and both model cards.

**Evidence (checked after pulling `a294b6a`).** In Git: `final_project/reports/sft/responses.json` (2 times, the `model` field), `final_project/reports/sft/runs/sft_cpt.json` and `sft_base.json` (1 each, `merged_model`). On the Hub: `training_log.json` of `LaibaRiaz56/qwen2.5-0.5b-urdu-sft` (`merged_model`). `final_project/reports/cpt/perplexity.json` holds Colab paths (`/content/...`, 3 times), which name no person and are harmless.

**Suggested fix.** Record repo-relative paths or Hub ids in `train.py` and `generate.py`, then regenerate those files. The repository reorganisation removed local paths from the tokenizer log for the same reason.

## 4. Model cards do not state the repetition penalty (SFT, Laiba)

**What.** Fixed in part by the retrain: the cards now match `final_project/reports/sft/responses.json` (run A: expected language 92%, stopped 15%; run B: 85% and 32%). They still say "greedy decoding" without the repetition penalty of 1.15 that produced these numbers.

**Evidence.** README of both model repos at their current commits (`035f2b12ca`, `da45a92515`) against `final_project/configs/sft_mac.json` and `final_project/reports/sft/results.md`.

**Suggested fix.** Add "repetition penalty 1.15, at most 384 new tokens" to the card.

## 5. Withdrawn: answer files have proper types

An earlier version of this file said the SFT answer files store every value as a string. That was wrong. Checked at commits `168d0c3`, `ab7dea2` and `a294b6a`: in both `final_project/reports/sft/responses/sft_cpt.jsonl` and `sft_base.jsonl` every row has integer `answer_tokens`, boolean `right_language`, `stopped` and `empty`, a float `chinese_share`, and `null` as the reference of the two open questions. Nothing to fix. Stage 4's loader still accepts string values, in case a file goes through a spreadsheet.

## 6. Run A was redone from the best CPT model (resolved)

**What.** Run A first started from CPT run 1 (70/30) at step 1,464 of 1,831. On 2026-12-27 it was trained again from the best CPT model (`Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt`, the 90/10 mix) with the same SFT settings (commit `035f2b12ca` of `LaibaRiaz56/qwen2.5-0.5b-urdu-sft`). Run B's weights did not change; its repo got a new README and loss figure (`da45a92515`). Stage 4 follows `main` of both repos, so all results here are for the retrained run A.

## 6a. The full Urdu held-out set overlaps the CPT stage's validation set (note, CPT and data)

**What.** The CPT stage's reduced run built its Urdu validation and held-out sets from the same earlier `test.txt` as the full held-out set of the data preparation stage. The first 51 documents of the full held-out set (`ur-test-0` onwards) are the reduced run's Urdu validation set, which picked the best mix, and documents 198 to 242 are its held-out set. None of them was trained on, so perplexity stays valid, but the choice of run A's starting model saw 51 of the 244 documents.

**Evidence.** `final_project/eval/results/perplexity/heldout_overlap.json`, written by `python -m final_project.eval.perplexity_run --download-data`: token counts per document in `final_project/reports/cpt/per_doc/base__val_urdu.tsv` and `base__heldout_urdu.tsv` match the full set document for document.

**Suggested fix.** None needed for this report; it is stated as a limitation. A full-budget rerun should take its validation set from `val.txt`, as the full plan does.

## 7. Small notes

- `final_project/sft/generate.py` rewrites `responses.json` and `responses.md` in its reports folder on every call. Stage 4 points it at its own folder (`--set reports_dir=...`) so the SFT files are never touched.
- The SFT answers were generated on an Apple GPU in fp32 from local weights; the Hub models are stored in bf16. Stage 4 answers runs A and B again on one CPU from the Hub weights so all four models are generated the same way. How many answers match word for word is in `final_project/eval/results/generation/consistency.json`.
