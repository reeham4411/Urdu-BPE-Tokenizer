# Stage 1: Data preparation

Owner: Adeena Reeham. Next stage: Zaynab Shahid (continual pre-training).

This stage builds every dataset the later stages need, so nobody has to come back to it:

1. Urdu text for CPT, taken from the Assignment 1 corpus
2. English replay text from FineWeb-Edu
3. Three CPT mixes (70%, 80% and 90% Urdu) for research question 1
4. Held-out Urdu and English text for perplexity
5. The bilingual SFT dataset in chat format
6. 60 evaluation prompts for the LLM judge
7. Statistics for the report

## Setup

From the repository root, with the Assignment 1 environment:

```powershell
python -m pip install -r final_project/requirements.txt
$env:URDU_CLEAN_DIR = "C:\path\to\clean"      # folder with train.txt, val.txt, test.txt
$env:PYTHONUTF8 = "1"
```

The split files come from the shared drive (they are not in Git). The scripts find them through `assignment1/tools/datapaths.py`, the same way the Assignment 1 code does. The first run downloads the Qwen2.5 tokenizer (a few MB) and the Hugging Face datasets.

## Commands

Run these in order. Every setting lives in `final_project/configs/data.json`, so a run can be repeated exactly from the config and the seed (417).

```powershell
python -m unittest final_project.tests.test_data_prep -v
python -m final_project.data_prep.check_eval_prompts
python -m final_project.data_prep.prepare_urdu
python -m final_project.data_prep.fetch_english
python -m final_project.data_prep.build_cpt_mixes
python -m final_project.data_prep.build_sft
python -m final_project.data_prep.data_stats
```

For a quick trial, `prepare_urdu --limit 2000` reads only 2,000 documents per split and `build_cpt_mixes --train-tokens 5000000` builds small mixes.

## What each script does

### prepare_urdu.py

Reads the three Assignment 1 splits with `corpus_stats.iter_docs` and writes JSONL files. The text was already cleaned in Assignment 1, so the same rules run again as a safety check: `textclean.strip_markup`, `normalize.normalize` and `textclean.scrub_personal`. A document is then dropped when:

| Rule | Why |
|---|---|
| More than 0.1% of its characters are U+FFFD or mojibake (for example `Ø§`) | Broken encoding teaches the model garbage byte patterns |
| Shorter than 200 characters | Too little context for next token prediction |
| Urdu letters are under 60% of all letters (`textclean.urdu_letter_ratio`) | The document is mostly another language |
| Too few Urdu function words (`textclean.is_urdu_document`) | Arabic or Persian text in the same script |
| Exact duplicate of a document already kept | Repeated text is memorised instead of learned |

Duplicates are checked across splits in the order test, val, train, so a document that also appears in training is never in the evaluation text. Every document keeps its source from `assignment1/data/doc_index.tsv` and gets its length in Qwen tokens.

| Assignment 1 file | Output | Used for |
|---|---|---|
| `train.txt` | `urdu/train.jsonl` | Pool the CPT mixes draw from |
| `val.txt` | `urdu/val.jsonl` | Urdu part of the CPT validation set |
| `test.txt` | `urdu/heldout.jsonl` (first 500k tokens) | Urdu perplexity, never trained on |

### fetch_english.py

Streams FineWeb-Edu (`sample-10BT`) with a fixed shuffle seed, so only the kept documents are downloaded. It keeps documents with a language score of at least 0.9, between 500 and 20,000 characters, with no Arabic script, and not seen before. The first 500k tokens become the English held-out set, the next 90k the English CPT validation text, and the next 12M the pool for the mixes. The three sets never share a document.

### build_cpt_mixes.py

Builds one folder per mix under `final_project/data/cpt/`:

| Mix | Urdu tokens | English tokens |
|---|---|---|
| `ur70_en30` | 21M | 9M |
| `ur80_en20` | 24M | 6M |
| `ur90_en10` | 27M | 3M |

Design decisions:

* **Same budget for every mix.** Each mix has 30M training tokens, so the three CPT runs cost the same and only the Urdu share changes. This is what makes research question 1 a controlled experiment.
* **Nested mixes.** Each pool is shuffled once with the seed and every mix takes a prefix, so the Urdu text of the 70% mix is inside the 80% and 90% mixes. Differences between runs then come from the share of Urdu, not from different documents.
* **30M tokens per run.** A LoRA run of a 0.5B model over 30M tokens fits in a few hours on a free Colab or Kaggle GPU, and three runs are needed. The value is `cpt.train_tokens` in the config and can be raised for the final run.
* **Whole documents.** Documents are not cut, so the token counts land a little above the targets. The real counts are in each folder's `manifest.json`.

### build_sft.py

Downloads the four instruction datasets listed in [data_sources.md](data_sources.md) and turns every example into chat messages:

```json
{"id": "urdu_instruct-17", "source": "urdu_instruct", "group": "ur", "lang": "ur", "reply_lang": "ur", "task": "qa",
 "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Urdu examples go through the Assignment 1 cleaning, so their spelling matches the CPT text. English examples are only trimmed, because `normalize` collapses runs of spaces and would break the indentation of code answers. An example is dropped when:

| Rule | Why |
|---|---|
| Empty prompt or answer, or over 6,000 characters together | Nothing to learn, or too long for the training context |
| An Urdu dataset example with under 15% Urdu letters | Not really Urdu data |
| Prompt and answer in different languages, except translation tasks | The model must reply in the language it was asked in |
| An English dataset example with Arabic script | Keeps the English side clean |
| Same prompt seen before | Removes templated repeats |
| Shares an 8-word sequence with an evaluation prompt or reference | Keeps the LLM judge results honest |

The language rule removes most of the `reasoning` examples of urdu-instruct. Their answers wrap Urdu text in English labels ("Reasoning: ... Answer: b"), which would teach the model to mix languages in its replies.

Up to 30,000 Urdu examples are kept, and English examples are added to make up 40% of the total. This gives the model enough English instructions to keep its English skills while Urdu stays the main language. 2% of the examples form the validation set. `lang` is the language of the prompt, `group` is the dataset group used for balancing.

`chatml_preview.txt` shows a few examples rendered with the Qwen chat template. The template adds the system message "You are a helpful assistant." when there is none, so SFT and evaluation must use the same template.

### Evaluation prompts

`final_project/eval_prompts/bilingual_prompts.jsonl` has 60 prompts written by us:

| | QA | Summarisation | Translation |
|---|---|---|---|
| Urdu prompts | 10 | 10 | 10 (English to Urdu) |
| English prompts | 10 | 10 | 10 (Urdu to English) |

Each prompt has an `expected_lang` (the language the answer should be in) and a `reference` answer, except two open questions. The summarisation passages are short original texts on Pakistani and general topics. `check_eval_prompts.py` checks the fields and that the Urdu text is already normalised.

### data_stats.py

Writes `final_project/reports/data_stats.md` from the JSON reports of the other scripts. It also measures tokens per word on the held-out sets for Qwen and for our Assignment 1 BPE tokenizer.

## Outputs

Generated data goes to `final_project/data/` (not in Git, uploaded to the shared drive). Reports go to `final_project/reports/` (in Git).

```
final_project/data/
  urdu/train.jsonl, val.jsonl, heldout.jsonl
  english/train.jsonl, val.jsonl, heldout.jsonl
  cpt/ur70_en30/train.jsonl, val.jsonl, manifest.json
  cpt/ur80_en20/...
  cpt/ur90_en10/...
  sft/train.jsonl, val.jsonl, chatml_preview.txt
final_project/reports/
  urdu_prep.json, english_prep.json, cpt_mixes.json, sft.json
  data_stats.md, data_stats.json
```

CPT records are `{"id", "lang", "source", "text"}` with plain text and no end-of-text marker, so the training code should append the Qwen EOS token (`<|endoftext|>`) to each document before packing.

## Results

The SFT dataset has been built (2026-12-21) with the default config:

| Source | Rows | Passed filters | Main reasons for dropping |
|---|---|---|---|
| urdu-instruct | 51,686 | 47,225 | Reply language mismatch 3,981, little Urdu 346, eval overlap 132 |
| Aya (Urdu) | 654 | 478 | Duplicate prompt 99, reply language mismatch 50, too long 26 |
| Dolly | 15,011 | 14,687 | Duplicate prompt 202, too long 112 |
| Alpaca cleaned | 51,760 | 51,673 | Empty 45, duplicate prompt 32 |

| Split | Examples | From Urdu datasets | From English datasets | Prompts in Urdu / English | Avg prompt tokens | Avg reply tokens |
|---|---|---|---|---|---|---|
| train | 49,000 | 29,392 | 19,608 | 25,245 / 23,755 | 41 | 88 |
| val | 1,000 | 608 | 392 | 531 / 469 | 42 | 91 |

About 3,700 examples from the Urdu datasets have English prompts with Urdu content (mostly "translate this Urdu sentence into English"). They train the model in both directions, which is why the prompt languages are closer to even than the dataset groups. Known bias: the Urdu side is mostly urdu-instruct, and its `ethics` category (5,581 examples, mostly refusals) is the largest Urdu task. The model may refuse more often in Urdu than in English, and stage 4 should check for this.

The Urdu and CPT tables are produced when the scripts run on the full corpus. Copy them from `final_project/reports/data_stats.md`.

## Handover to Zaynab

* [ ] All seven commands above run without errors and the tests pass
* [ ] `final_project/data/` uploaded to the shared drive
* [ ] `final_project/reports/data_stats.md` committed
* [ ] Dataset section of the report written from `data_stats.md`

What Zaynab needs:

| File | Purpose |
|---|---|
| `cpt/<mix>/train.jsonl`, `val.jsonl` | Training and validation text for the three CPT runs |
| `urdu/heldout.jsonl`, `english/heldout.jsonl` | Perplexity before and after CPT |
| `sft/`, `final_project/eval_prompts/` | Passed on unchanged to Rameen and Laiba |

Load a mix with `datasets.load_dataset("json", data_files={"train": ".../train.jsonl", "validation": ".../val.jsonl"})`.
