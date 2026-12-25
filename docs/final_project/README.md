# Bilingual Urdu and English compact language model

Semester project for CS 417. We adapt the base model **Qwen2.5-0.5B** into an assistant that follows instructions in both Urdu and English, using the Urdu corpus we built in Assignment 1.

## What we are building

Qwen2.5-0.5B is small and fast, but it was trained mostly on English and Chinese, so its Urdu is weak. Our Assignment 1 analysis already showed the symptom: its tokenizer splits Urdu words into many more pieces than English words. We improve it in two training stages.

1. **Continual pre-training (CPT).** The base model reads a large amount of Urdu text (our Assignment 1 corpus) with ordinary next token prediction, so it learns Urdu vocabulary, grammar and facts. We mix in 20 to 30% English text (a replay buffer) so the model does not forget English.
2. **Supervised fine-tuning (SFT).** The adapted model is trained on instruction and answer pairs in the ChatML chat format, so it learns to follow requests, take turns, and reply in Urdu when asked in Urdu and in English when asked in English.

We then compare our model with the untouched base model and with the official Qwen2.5-0.5B-Instruct using Urdu perplexity on held-out text and an LLM judge on 60 bilingual prompts (QA, summarisation, translation).

The project must answer two questions with controlled experiments:

1. Does a larger share of Urdu in CPT improve Urdu fluency at the cost of English? We train three CPT runs with 70%, 80% and 90% Urdu and the same token budget.
2. Does CPT followed by SFT beat SFT applied directly to the base model? We fine-tune both with the same SFT data and settings.

Deliverables: code, model weights on the Hugging Face Hub, a 4 to 6 page report, and a live Gradio demo.

## Work plan

The work runs as a chain. Each member finishes a stage, writes the matching section of these docs and of the report, and hands the outputs to the next member.

| Order | Member | Stage | Hands over |
|---|---|---|---|
| 1 | Adeena Reeham | Data preparation | CPT mixes, held-out sets, SFT dataset, evaluation prompts, statistics |
| 2 | Zaynab Shahid | Continual pre-training | Three CPT checkpoints, loss curves, perplexity table, best checkpoint |
| 3 | Rameen Arshad | Supervised fine-tuning | Two SFT models (with and without CPT), answers to the evaluation prompts |
| 4 | Laiba Riaz | Evaluation, demo, final report | LLM judge scores, comparison with baselines, failure analysis, demo, report |

## Stage documents

| File | Stage | Status |
|---|---|---|
| [01_data_preparation.md](01_data_preparation.md) | Data preparation (Adeena) | Code ready |
| [data_sources.md](data_sources.md) | Every dataset used, with licence | Ready |
| [02_continual_pretraining.md](02_continual_pretraining.md) | CPT (Zaynab) | Code ready |
| `03_supervised_finetuning.md` | SFT (Rameen) | To do |
| `04_evaluation_and_demo.md` | Evaluation and demo (Laiba) | To do |

## Repository layout for the project

The Assignment 1 code stays where it is at the repository root. Project code lives in `final_project/`, one folder per stage.

| Path | Contents |
|---|---|
| `final_project/configs/` | One JSON config per stage (`data.json` for data preparation) |
| `final_project/data_prep/` | Data preparation scripts (stage 1) |
| `final_project/eval_prompts/` | The 60 hand written evaluation prompts |
| `final_project/cpt/` | CPT training code (stage 2) |
| `final_project/sft/` | SFT training code (stage 3) |
| `final_project/eval/`, `final_project/demo/` | Evaluation and the Gradio app (stage 4) |
| `data/final_project/` | Generated datasets, not in Git, shared through the drive |
| `reports/final_project/` | Small JSON and Markdown reports produced by the scripts |
| `docs/final_project/` | These documents |
| `tests/test_final_project_*.py` | Tests for project code |

## How Assignment 1 is reused

| Assignment 1 piece | Used for |
|---|---|
| `train.txt`, `val.txt`, `test.txt` | Urdu CPT pool, CPT validation text, Urdu perplexity set |
| `data/doc_index.tsv` | Source of every Urdu document, for per source statistics |
| `normalize.py` | Same spelling for SFT data and evaluation prompts as for the corpus |
| `textclean.py` | Markup removal, personal data removal and Urdu language checks |
| `corpus_stats.py` | Reading the split files and counting words |
| `tokenizer/urdu_bpe.json` | Comparing Qwen's tokens per word with our own Urdu tokenizer |

Our BPE tokenizer is not used to train Qwen, because a pretrained model only works with the tokenizer it was trained with. It serves as the reference that shows how badly Qwen fragments Urdu.
