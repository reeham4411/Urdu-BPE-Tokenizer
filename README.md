# Urdu tokenizer and bilingual language model

CS 417 Large Language Models, LLM-Group-02: Adeena Reeham, Zaynab Shahid, Rameen Arshad, Laiba Riaz.

| Folder | What it holds |
|---|---|
| [assignment1/](assignment1/README.md) | **Assignment 1.** A byte-level BPE tokenizer for Urdu, written from scratch and trained to 50,000 tokens on a 1.2 GB cleaned corpus. [Report](assignment1/report/report.pdf) |
| [final_project/](final_project/README.md) | **Semester project.** Qwen2.5-0.5B adapted to Urdu and English by continual pre-training and instruction tuning. [Plan and stage documents](final_project/docs/README.md) |

The project continues Assignment 1: it reuses the cleaned corpus, the normaliser, the cleaning rules and the tokenizer.

## Running the code

Python 3.10 or newer. Every command runs from this folder, with scripts started as modules.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1                 # Linux or macOS: source .venv/bin/activate
$env:PYTHONUTF8 = "1"                        # so Urdu prints correctly on Windows
python -m pip install -r final_project/requirements.txt
python -m unittest discover
```

The split files `train.txt`, `val.txt` and `test.txt` are not in Git. Set `URDU_CLEAN_DIR` to the folder that holds them (default `assignment1/data/clean`). Each part's own README lists its commands.

## Contributions

### Assignment 1

Rameen Arshad, Laiba Riaz and Adeena Reeham built Assignment 1, the Urdu BPE tokenizer.

### Zaynab Shahid: repository reorganisation

Done after Assignment 1, across the whole repository. The tokenizer's vocabulary and merges are unchanged.

| Work | What changed |
|---|---|
| Folder structure | Split into `assignment1/` and `final_project/`, each with folders by purpose; superseded and draft files kept in `archive/` and `drafts/` folders |
| Running the code | Scripts run as modules from the repository root, with imports and paths updated to match |
| Code cleanup | Shorter docstrings and comments, shared helpers in place of copies, unused imports removed |
| Privacy | Local machine paths removed from the tokenizer training log |
| Documentation | READMEs updated for the new layout |
| Checks | Tests pass, and the Assignment 1 scripts gave the same results before and after on a synthetic corpus |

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
