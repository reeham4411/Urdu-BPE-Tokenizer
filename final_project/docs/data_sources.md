# Data sources

Every dataset the project uses, what it is used for, and its licence. Licences were checked on the dataset pages on 2026-12-21.

## Urdu text for continual pre-training

This is the Assignment 1 corpus. Its sources, collection dates and sizes are in `assignment1/DATA_CARD.md` and `assignment1/data/source_manifest.csv`.

| Source | Genre | Licence |
|---|---|---|
| UFAL Urdu Monolingual Corpus (2014) | Mixed: news, blogs, literature | CC BY-NC-SA 3.0 |
| Urdu Wikipedia (API and 2026-10-01 dump) | Encyclopedia | CC BY-SA 4.0 |
| Urdu Wikisource (API) | Literature | Source texts mostly public domain, wiki text CC BY-SA 4.0 |

The UFAL licence is non commercial and share alike. The datasets built from it stay within the course, and the model card on the Hugging Face Hub should state a non commercial licence and list these sources.

## English replay text

| Dataset | Part used | Licence | Why |
|---|---|---|---|
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | `sample-10BT`, about 12M tokens streamed | ODC-By 1.0 | Clean, educational English web text, which keeps the general knowledge and English fluency the base model already has |

## Instruction data for fine-tuning

| Dataset | Language | Rows | Licence | Notes |
|---|---|---|---|---|
| [large-traversaal/urdu-instruct](https://huggingface.co/datasets/large-traversaal/urdu-instruct) | Urdu | 51,686 | CC BY-SA 4.0 | Seven task types: translation, reasoning, ethics, QA, generation, classification, sentiment |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Urdu rows) | Urdu | 654 | Apache 2.0 | Written by native speakers, small but natural |
| [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | English | 15,011 | CC BY-SA 3.0 | Human written |
| [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | English | 51,760 | CC BY 4.0 | Cleaned version of Stanford Alpaca |

## Evaluation prompts

`final_project/eval_prompts/bilingual_prompts.jsonl` was written by the team for this project. The summarisation passages are our own short texts on general topics, and no prompt was copied from a dataset.
