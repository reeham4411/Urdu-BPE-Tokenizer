# Harfgosh (حرف گوش)

**A small Urdu and English assistant, built by adapting Qwen2.5-0.5B with continual pre-training and instruction tuning.**

CS 417 Large Language Models, LLM-Group-02: Adeena Reeham, Zaynab Shahid, Laiba Riaz, Rameen Arshad.

[Final report](final_project/report/report.pdf) · [Stage documents](final_project/docs/README.md) · [Model on Hugging Face](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft) · [Demo](#run-the-demo)

## The name

Khargosh (خرگوش) is the Urdu word for rabbit. It comes from Persian and literally means "donkey ear": khar + gosh. Harfgosh swaps "khar" for "harf" (حرف, letter), so it means "the one who listens to every letter". The name nods to the tokenizer work behind the project: a language model never sees words, only the pieces its tokenizer cuts them into, and for Urdu those pieces are the core of the problem.

## What the project does

Large language models work well in English but much worse in Urdu, a language spoken by more than 230 million people. Big commercial models handle Urdu reasonably, but they are expensive and cannot run on a laptop. Small open models run anywhere, yet they barely know Urdu.

We take **Qwen2.5-0.5B**, a 0.5 billion parameter open model trained mostly on English and Chinese, and teach it Urdu without breaking its English. Its tokenizer shows the size of the gap: on our held-out text it needs **3.06 tokens per Urdu word** but only 1.25 per English word, while our own Urdu BPE tokenizer needs 1.19. More pieces per word means the model sees less Urdu per step and learns it more slowly.

The adaptation has two training stages:

1. **Continual pre-training (CPT).** The base model keeps reading text with plain next-token prediction, but now the text is mostly Urdu, from our own cleaned corpus. 10 to 30% English text (a "replay buffer") is mixed in so the model does not forget English.
2. **Supervised fine-tuning (SFT).** The adapted model learns from instruction and answer pairs in the ChatML chat format, so it follows requests and replies in Urdu when asked in Urdu and in English when asked in English.

The result is compared with the untouched base model and with Qwen's own chat model of the same size, Qwen2.5-0.5B-Instruct.

### Research questions

| | Question | How we test it |
|---|---|---|
| Q1 | Does a larger share of Urdu in CPT improve Urdu at the cost of English? | Three CPT runs with 70%, 80% and 90% Urdu, the same token budget and settings, scored by perplexity on held-out Urdu and English |
| Q2 | Does CPT followed by SFT beat SFT on the base model alone? | Run A (CPT then SFT) and run B (SFT only) with the same SFT data and settings, compared on 60 bilingual prompts |

## Pipeline

```mermaid
flowchart LR
    A[Urdu corpus<br/>cleaned and normalised] --> C[1. Data preparation]
    B[FineWeb-Edu<br/>English text] --> C
    D[Instruction datasets<br/>Urdu and English] --> C
    C -->|3 CPT mixes<br/>70/80/90% Urdu| E[2. Continual pre-training<br/>LoRA on Qwen2.5-0.5B]
    E -->|best checkpoint| F[3. Supervised fine-tuning]
    C -->|50k chat examples| F
    F -->|run A and run B| G[4. Evaluation and demo]
    C -->|60 prompts,<br/>held-out text| G
```

| Stage | Owner | Input | Output |
|---|---|---|---|
| 1. Data preparation | Adeena Reeham | Urdu corpus, FineWeb-Edu, four instruction datasets | CPT mixes, held-out sets, SFT dataset, 60 evaluation prompts, statistics |
| 2. Continual pre-training | Zaynab Shahid | CPT mixes, held-out sets | Three CPT models, perplexity results, the best checkpoint |
| 3. Supervised fine-tuning | Laiba Riaz | Best CPT checkpoint, SFT dataset | Run A and run B on the Hub, their answers to the prompts |
| 4. Evaluation, demo and report | Rameen Arshad | Both runs, the baselines, the prompts | Automatic checks, Q2 analysis, failure cases, demo, final report |

## Results

Both training stages ran on reduced budgets to meet the deadline: CPT on 2M tokens per mix (122 steps on a free Colab T4) instead of 30M, and SFT on 3,991 conversations for one epoch (37 steps on an Apple M1) instead of 49,000 for two. Read the numbers with that in mind.

### Q1: more Urdu helps Urdu and costs a little English

Held-out perplexity (lower is better), with 95% bootstrap intervals:

| Model | Urdu perplexity | vs base | English perplexity | vs base |
|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 18.12 [16.34, 19.65] | | 14.22 [13.01, 15.71] | |
| CPT 70/30 | 10.96 [10.26, 11.75] | -39.5% | 14.28 [13.07, 15.77] | +0.4% |
| CPT 80/20 | 10.79 [10.11, 11.55] | -40.5% | 14.33 [13.11, 15.83] | +0.7% |
| CPT 90/10 | 10.66 [10.00, 11.40] | -41.2% | 14.42 [13.21, 15.92] | +1.4% |

**Answer: yes.** CPT cut Urdu perplexity by about 40% in every run. Each extra step of Urdu lowered Urdu perplexity and raised English perplexity, and both changes were clear in paired tests (70/30 to 90/10: Urdu -2.8%, English +1.0%). The 90/10 model was chosen as the best checkpoint because its English loss stayed within the 5% limit set before the runs.

### Evaluation on 60 bilingual prompts

Automatic checks on 30 Urdu and 30 English prompts (QA, summarisation and translation):

| Model | Right reply language (Urdu prompts) | Right reply language (English prompts) | Stopped by itself | Looping | chrF, Urdu |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 40% | 90% | 20% | 62% | 8.0 |
| Qwen2.5-0.5B-Instruct | 83% | 100% | 87% | 13% | 20.0 |
| **Run A (CPT + SFT)** | **83%** | **100%** | 15% | 55% | 23.0 |
| Run B (SFT only) | 70% | 100% | 32% | 43% | 25.6 |

### Q2: CPT before SFT

Run A replied in the right language more often than run B (92% against 85% overall, 83% against 70% on Urdu prompts) and reached a lower validation loss (1.529 against 1.603). With only 60 prompts, though, the only difference outside the 95% interval was "stopped by itself", where run A was worse. **Answer: no clear sign yet that CPT helped** at these budgets. The LLM judge could not run for lack of API quota, so answer quality beyond language, stopping, looping and overlap is not yet measured.

Full tables, figures and failure examples are in the [final report](final_project/report/report.pdf).

## Models

| Model | What it is | Link |
|---|---|---|
| Run A | CPT (90/10) then SFT: **the final Harfgosh model** | [LaibaRiaz56/qwen2.5-0.5b-urdu-sft](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft) |
| Run B | SFT on the base model, for Q2 | [LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt) |
| Best CPT model | 90/10 mix, merged | [Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt) |
| CPT adapters | One LoRA adapter per mix | [70/30](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt-ur70-en30) · [80/20](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt-ur80-en20) · [90/10](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt-ur90-en10) |

## Data

| Data | Size | Licence | Used for |
|---|---|---|---|
| Urdu corpus: UFAL Urdu Monolingual Corpus, Urdu Wikipedia, Urdu Wikisource, cleaned and normalised | 141,618 documents, 282.6M Qwen tokens | CC BY-NC-SA 3.0 (UFAL), CC BY-SA 4.0 (Wikimedia) | CPT, held-out Urdu perplexity |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT` | 12.0M tokens, 13,884 documents | ODC-By 1.0 | English replay buffer, held-out English perplexity |
| [urdu-instruct](https://huggingface.co/datasets/large-traversaal/urdu-instruct) and [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Urdu rows) | 29,392 examples used | CC BY-SA 4.0, Apache 2.0 | SFT, Urdu side |
| [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) and [Alpaca cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | 19,608 examples used | CC BY-SA 3.0, CC BY 4.0 | SFT, English side |
| Evaluation prompts, written by the team | 60 prompts with reference answers | Ours | Evaluation |

| CPT mix | Urdu tokens | English tokens | Urdu share |
|---|---|---|---|
| `ur70_en30` | 21.0M | 9.0M | 70.0% |
| `ur80_en20` | 24.0M | 6.0M | 80.0% |
| `ur90_en10` | 27.0M | 3.0M | 90.0% |

The three mixes have the same 30M-token budget and are nested prefixes of the same shuffled pools, so they differ only in the share of Urdu. The UFAL text is licensed for non-commercial use only, so the datasets built from it stay inside the course and the models carry a non-commercial licence. Full statistics are in [data_stats.md](final_project/reports/data_stats.md) and every source is described in [data_sources.md](final_project/docs/data_sources.md).

## Run the demo

The demo downloads the fine-tuned models from the Hugging Face Hub, so it needs no corpus, no GPU and no API key.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1                 # Linux or macOS: source .venv/bin/activate
$env:PYTHONUTF8 = "1"                        # so Urdu prints correctly on Windows
python -m pip install --no-cache-dir -r final_project/eval/requirements.txt

python -m final_project.demo.prepare_assets  # once: prepares the pixel art
python -m final_project.demo.app_pixel       # Harfgosh pixel interface on http://127.0.0.1:7860
python -m final_project.demo.app             # or the plain Gradio chat
```

Add `--share` for a public link. The first message loads the model, which takes about a minute on a CPU. Pick run A or run B, or one of the two baselines, and ask anything in Urdu or English. It is a 0.5B model trained on a small budget, so expect wrong answers and some repetition.

## Run the whole project

Python 3.10 or newer. Every command runs from the repository root, with scripts started as modules. Every stage reads its settings from one JSON file in `final_project/configs/`, and every script can be repeated with the same seed to get the same data.

```powershell
python -m pip install -r final_project/requirements.txt
python -m unittest discover
```

The Urdu split files (`train.txt`, `val.txt`, `test.txt`) are not in Git; they are on the team drive. Set `URDU_CLEAN_DIR` to the folder that holds them.

**1. Data preparation** (CPU, under an hour, most of it tokenizing the Urdu text). Details in [01_data_preparation.md](final_project/docs/01_data_preparation.md).

```powershell
$env:URDU_CLEAN_DIR = "C:\path\to\clean"
python -m final_project.data_prep.check_eval_prompts
python -m final_project.data_prep.prepare_urdu
python -m final_project.data_prep.fetch_english
python -m final_project.data_prep.build_cpt_mixes
python -m final_project.data_prep.build_sft
python -m final_project.data_prep.data_stats
```

**2. Continual pre-training** (GPU; [Colab notebook](final_project/cpt/run_cpt_colab.ipynb)). Details in [02_continual_pretraining.md](final_project/docs/02_continual_pretraining.md).

```bash
python -m pip install -r final_project/cpt/requirements.txt
python -m final_project.cpt.run_all            # or cpt.run_reduced for the 2M-token budget
python -m final_project.cpt.push_to_hub
```

**3. Supervised fine-tuning** (GPU; [Colab notebook](final_project/sft/run_sft_colab.ipynb)). Details in [03_supervised_finetuning.md](final_project/docs/03_supervised_finetuning.md).

```bash
python -m final_project.sft.run_all
python -m final_project.sft.push_to_hub
```

**4. Evaluation and report** (CPU; the judge needs `OPENAI_API_KEY` or `GEMINI_API_KEY`). Details in [04_evaluation_and_demo.md](final_project/docs/04_evaluation_and_demo.md) and the [runbook](final_project/eval/RUNBOOK_EVAL.md).

```powershell
python -m pip install --no-cache-dir -r final_project/eval/requirements.txt
python -m final_project.eval.run_all           # add --skip-judge to run without API keys
```

## Repository layout

| Path | What it holds |
|---|---|
| [final_project/configs/](final_project/configs) | Settings for every stage, one JSON file each |
| [final_project/data_prep/](final_project/data_prep) | Stage 1: Urdu and English text, CPT mixes, SFT dataset, statistics |
| [final_project/eval_prompts/](final_project/eval_prompts) | The 60 evaluation prompts |
| [final_project/cpt/](final_project/cpt) | Stage 2: training, perplexity, checkpoint selection, Hub upload |
| [final_project/sft/](final_project/sft) | Stage 3: training, answer generation, Hub upload |
| [final_project/eval/](final_project/eval) | Stage 4: automatic checks, LLM judge, Q2 analysis, failure cases, plots |
| [final_project/demo/](final_project/demo) | The Harfgosh chat interfaces and the model backend |
| [final_project/report/](final_project/report) | Final report template, builder and PDF |
| [final_project/reports/](final_project/reports) | Measured results written by the scripts |
| [final_project/docs/](final_project/docs) | One document per stage, data sources, work plan |
| [final_project/tests/](final_project/tests) | Tests for every stage |
| [assignment1/](assignment1/README.md) | The Urdu corpus pipeline, the `normalize()` function, the cleaning rules and our 50,000-token Urdu BPE tokenizer, which the project builds on |
| `final_project/data/` | Generated datasets and checkpoints, not in Git, shared through the drive |

## Limitations

* **Small budgets.** Both training stages used a fraction of the planned data, and every run was trained once with one seed, so the results show direction, not final quality.
* **No judge scores yet.** The LLM judge and the human check are implemented but could not run for lack of API quota, so answer content is not scored.
* **60 prompts.** Per-task numbers rest on 10 answers each, so the intervals are wide.
* **Repetition.** Both runs repeat themselves on long answers. The evaluation uses a repetition penalty of 1.15, which breaks most loops but sometimes adds stray words.
* **Urdu source labels.** The CPT data was built from the earlier split of the corpus, without the Wikipedia dump, but its source labels were read from the index of the final split. Token counts and the mixes are correct; the per-source shares in the data statistics are not. Details and the fix are in [ISSUES_FOR_TEAM.md](final_project/eval/ISSUES_FOR_TEAM.md).
* **Script check.** The language check works by script, so it cannot tell Urdu from Arabic or Persian, and it counts English names and loanwords as code-switching.

## Contributions

### Adeena Reeham: data preparation

Stage 1 of the semester project: building every dataset the later stages train and test on, in one pass, so nobody had to come back to it. Code in [final_project/data_prep](final_project/data_prep), method and results in the [stage document](final_project/docs/01_data_preparation.md).

| Work | What it covers | File |
|---|---|---|
| Urdu text | The cleaned corpus turned into training, validation and held-out sets; a second pass with the project's own `normalize()` and cleaning rules, a check for broken encoding, duplicates removed across splits so no test text is trained on, and every document measured in Qwen tokens | `prepare_urdu.py` |
| English replay text | FineWeb-Edu streamed with a fixed seed and filtered by language score, length and script, split into held-out, validation and pool sets that share no document | `fetch_english.py` |
| Question 1 data | Three mixes with 70, 80 and 90% Urdu, the same 30M-token budget each, built as nested prefixes so they differ only in the share of Urdu | `build_cpt_mixes.py` |
| SFT dataset | Four instruction datasets in chat format; Urdu examples cleaned the same way as the corpus, examples whose reply is in the wrong language removed, repeated prompts removed, anything overlapping the evaluation prompts removed, and a 60/40 Urdu to English balance; a ChatML preview made with the Qwen template | `build_sft.py` |
| Evaluation prompts | 60 prompts written by hand, 30 Urdu and 30 English across QA, summarisation and translation, with reference answers and the expected reply language, plus a checker for their format and spelling | `eval_prompts/bilingual_prompts.jsonl`, `check_eval_prompts.py` |
| Statistics | Every count, drop reason and mix share in one table for the report, and tokens per word of Qwen against our Urdu BPE tokenizer | `data_stats.py`, [data_stats.md](final_project/reports/data_stats.md) |
| Licences | Every dataset with its licence and the non-commercial limit it puts on the models | [data_sources.md](final_project/docs/data_sources.md) |
| Beyond the brief | One config with a fixed seed (417) for the whole stage, tests that need no downloads, and the stage plan and work split for the team | `configs/data.json`, `final_project/tests/test_data_prep.py`, [work plan](final_project/docs/README.md) |

The Urdu pool holds 141,618 documents (282.6M Qwen tokens) and the English pool 12.0M tokens; the three mixes came out at exactly 70.0, 80.0 and 90.0% Urdu. The SFT dataset has 50,000 examples, of which 3,700 teach translation from Urdu into English. The statistics show why the project matters: Qwen needs 3.06 tokens per Urdu word, against 1.19 for our Urdu tokenizer.

### Zaynab Shahid: repository reorganisation

Done across the whole repository. The tokenizer's vocabulary and merges are unchanged.

| Work | What changed |
|---|---|
| Folder structure | Split into `assignment1/` and `final_project/`, each with folders by purpose; superseded and draft files kept in `archive/` and `drafts/` folders |
| Running the code | Scripts run as modules from the repository root, with imports and paths updated to match |
| Code cleanup | Shorter docstrings and comments, shared helpers in place of copies, unused imports removed |
| Privacy | Local machine paths removed from the tokenizer training log |
| Documentation | READMEs updated for the new layout |
| Checks | Tests pass, and the corpus and tokenizer scripts gave the same results before and after on a synthetic corpus |

### Zaynab Shahid: continual pre-training

Stage 2 of the semester project: adapting `Qwen2.5-0.5B` to Urdu without losing English. Code in [final_project/cpt](final_project/cpt), method and results in the [stage document](final_project/docs/02_continual_pretraining.md).

| Work | What it covers | File |
|---|---|---|
| Training | LoRA, QLoRA or full fine-tuning with `transformers`, `peft` and `trl`; sequence packing that keeps documents apart; the same step budget for every mix; resume after a disconnect | `train.py` |
| Question 1 | One run per mix (70/30, 80/20, 90/10) with identical settings, and an answer written from the measured numbers | `run_all.py`, `report.py` |
| Loss curves | Training loss, and validation loss on the mix, on Urdu and on English, starting from the base model | `train.py`, `plots.py` |
| Perplexity | Urdu and English for the base model and every checkpoint, by corpus source, with paired bootstrap intervals | `perplexity.py`, `stats.py` |
| Best checkpoint | A rule fixed before the runs, applied to validation data, then merged for fine-tuning | `select_best.py` |
| Hub upload | Publishes the adapters and merged model with model cards and licence | `push_to_hub.py` |
| Beyond the brief | A pilot that compares training settings, a probe of what each model writes, a Colab notebook and tests | `pilot.py`, `probe.py`, `run_cpt_colab.ipynb`, `final_project/tests/test_cpt.py` |

All three mixes were trained on a reduced budget (2M tokens each). Urdu held-out perplexity fell from 18.1 for the base model to 10.7 with the 90/10 mix, the selected checkpoint. The [stage document](final_project/docs/02_continual_pretraining.md) has the results and their limits. [Best model on Hugging Face](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt).

### Laiba Riaz: supervised fine-tuning

Stage 3 of the semester project: teaching the model to follow instructions in Urdu and English, with and without continual pre-training first. Laiba and Rameen swapped stages, so Laiba does fine-tuning and Rameen does evaluation and the demo. Code in [final_project/sft](final_project/sft), method and results in the [stage document](final_project/docs/03_supervised_finetuning.md).

| Work | What it covers | File |
|---|---|---|
| Training | LoRA, QLoRA or full fine-tuning with `transformers`, `peft` and `trl`; ChatML through the Qwen chat template; loss on the replies and their `<|im_end|>` only; packing that keeps conversations apart; resume after a disconnect | `train.py` |
| Question 2 | Run A from the best CPT checkpoint and run B from the base model, with the same data, settings and number of steps | `train.py`, `run_all.py` |
| Loss curves | Training loss, and validation loss on the replies, starting from the model before fine-tuning | `train.py`, `plots.py` |
| Answers | Both models answer the 60 evaluation prompts with greedy decoding, with checks for reply language, stopping and drift into Chinese; the same script answers with the baselines for stage 4 | `generate.py` |
| Hub upload | Publishes both merged models with model cards, training logs and the loss figure | `push_to_hub.py` |
| Report | The SFT section with the hyperparameter choices; results written from the measured files | `report.py`, [stage document](final_project/docs/03_supervised_finetuning.md) |
| Beyond the brief | A Colab notebook and tests, including one that checks exactly which tokens are trained | `run_sft_colab.ipynb`, `final_project/tests/test_sft.py` |

The code is tested end to end on a tiny model. The real training runs need a GPU and have not been run yet, and run A needs the CPT checkpoint, so the stage document has no results so far.

### Rameen Arshad: evaluation, demo and final report

Stage 4 of the semester project: scoring the fine-tuned models against the base model and Qwen2.5-0.5B-Instruct, answering research question 2, the demo and the final report. Code in [final_project/eval](final_project/eval), [final_project/demo](final_project/demo) and [final_project/report](final_project/report); how to run it in the [runbook](final_project/eval/RUNBOOK_EVAL.md) and the [stage document](final_project/docs/04_evaluation_and_demo.md).

| Work | What it covers | File |
|---|---|---|
| One command | Answers, checks, judge, analysis, plots and report from one config of model ids and Hub commits | `eval/config.json`, `eval/run_all.py` |
| Answers | All four models answer the 60 prompts with the SFT stage's `generate.py`, unchanged, each with its own chat template | `eval/generate_answers.py` |
| Automatic checks | Reply language, code-switching, stray scripts, stopping, loops, length and chrF | `eval/metrics.py` |
| LLM judge | Rubric scores and flags for every answer by two judges, their agreement, a head-to-head run A vs run B check in both orders, a cached and budgeted API client, and a blind human check | `eval/rubric.md`, `eval/judge.py`, `eval/judge_analysis.py` |
| Question 2 | Run A vs run B with paired bootstrap intervals, per language and task | `eval/q2_analysis.py` |
| Perplexity | The CPT stage's script on all models, on a Kaggle GPU | `eval/perplexity_run.py`, `eval/notebooks/perplexity_kaggle.ipynb` |
| Failure cases | Examples of hallucination, code-switching, wrong language, forgetting, loops and stray scripts | `eval/failures.py` |
| Demo | Gradio chat with streaming, on CPU; model calls in a separate backend | `demo/app.py`, `demo/backend.py` |
| Report | One template filled from the result files, printed to PDF | `report/report.md`, `report/build.py` |

Models on the Hugging Face Hub: [run A, CPT then SFT](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft) and [run B, SFT only](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt).

```powershell
python -m pip install --no-cache-dir -r final_project/eval/requirements.txt
python -m final_project.eval.run_all          # answers, checks, judge, analysis, plots and report
python -m final_project.demo.app              # chat demo on http://127.0.0.1:7860
```

The other stages and their owners are listed in the [work plan](final_project/docs/README.md#work-plan).
