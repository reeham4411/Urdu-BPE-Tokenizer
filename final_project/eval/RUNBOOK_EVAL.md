# Stage 4 runbook

How to rerun the evaluation, the perplexity on Kaggle, the human check and the demo. Commands run from the repository root.

## Setup (once)

```powershell
setx HF_HOME "E:\hf_cache"                 # keeps model downloads off C:; open a new terminal afterwards
$env:PYTHONUTF8 = "1"
python -m pip install --no-cache-dir -r final_project/eval/requirements.txt
hf auth login                              # read access is enough; the token is stored under HF_HOME
```

The judge reads `OPENAI_API_KEY` and `GEMINI_API_KEY` from the environment. Set them in your user environment; never put them in a file in the repo.

## Everything in one command

```powershell
python -m final_project.eval.run_all
```

Steps: answers (only for models whose Hub commit changed), consistency with the SFT stage's answers, automatic metrics, judge (cached), judge summary and agreement, human check export (once), perplexity table (if the Kaggle result is in place), Q2 analysis, failure examples, plots, report. A step that fails is reported at the end and the others still run. Useful flags: `--skip-judge`, `--skip-generation`, `--no-secondary`, `--no-pdf`.

Time on this laptop (CPU): answers about 45 to 70 minutes per model; everything after the answers takes a few minutes except the judge: about 600 calls the first time and none on a rerun with the cache. On the Gemini free tier calls took from a few seconds to 4 minutes, and the daily quota stops the run long before the end.

## When a model changes

1. Edit `final_project/eval/config.json`: the `hf_id` or `revision` of the model (a commit hash pins it exactly). With `revision` left at `main`, a new upload to the Hub is picked up on the next run (this happened once already: run A was retrained from the best CPT model on 2026-12-27). For another CPT model, add an entry to `perplexity_models`: either `hf_id` for a full model or `adapter_repo`, `adapter_subfolder` and `base` for a LoRA adapter, which is merged first.
2. `python -m final_project.eval.run_all`
3. Rerun the Kaggle perplexity notebook and bring the new CSV back (below), then `python -m final_project.eval.run_all --skip-generation --skip-judge` to rebuild the tables and the report.

## Using the OpenAI judge once the key has credits

The judge falls back to Gemini while every OpenAI model refuses calls. The Gemini free tier allows only 20 requests per model per day, which is far too few for the about 600 calls of a full run, so the judge results stay PENDING until one of the keys has billing. After adding OpenAI credits (or enabling billing on the Gemini key):

```powershell
python -m final_project.eval.judge --dry-run --reselect   # choose the judges again, show the estimated cost
python -m final_project.eval.run_all --skip-generation    # judges every answer with that choice, then rebuilds all
```

Without `--reselect` the judges from the first run are kept, so scores never mix models. If a run stops on a quota, rerun the same command later: cached calls are not sent again.

The strongest OpenAI model that fits the 3 USD budget becomes the primary judge; Gemini becomes the second judge. `results/judge/selection.json` records the choice and `cost.json` the spend.

## Perplexity on Kaggle

1. Push the branch with `final_project/eval` (the notebook clones it; change `BRANCH` in the first cell if you use another branch).
2. kaggle.com > Create > New Notebook > File > Import Notebook > upload `final_project/eval/notebooks/perplexity_kaggle.ipynb`.
3. Settings: Accelerator **GPU T4** (one is enough; the script uses GPU 0), Internet **on**.
4. Optional: Add-ons > Secrets > add `HF_TOKEN` (only needed if the repos become private). It is read with `UserSecretsClient` and never printed.
5. Run all cells. About 5 minutes of downloads, then 15 to 25 minutes of scoring: 5 models, each on the Urdu and English held-out sets (about 500k tokens each) and the two validation sets.
6. Download `perplexity_results.zip` from the Output panel and unzip it into `final_project/eval/results/perplexity/` (it holds `perplexity.csv`, `perplexity_eval.json`, `sources.json` and `data_source.json`).
7. `python -m final_project.eval.run_all --skip-generation --skip-judge` fills the perplexity table in the report.

Check on CPU before spending GPU time (3 documents per set, short windows; downloads all models):

```powershell
python -m final_project.eval.perplexity_run --download-data
python -m final_project.eval.perplexity_run --tiny
```

## Human check of the judge

1. `final_project/eval/results/judge/human_check.csv` holds 20 judged answers (5 per model, half Urdu, half English prompts) without model names. It opens in Excel with Urdu shown correctly.
2. Fill `human_correctness`, `human_instruction`, `human_language`, `human_fluency` (1 to 5, rubric in `rubric.md`) and the four flags (`true` or `false`). Leave the other columns as they are and save as CSV UTF-8.
3. `python -m final_project.eval.judge_analysis --human-agreement` writes `results/judge/human_agreement.json`; `run_all` then puts the numbers in the report.

The model behind each item is in `human_check_key.csv`; look at it only after scoring. `run_all` never overwrites a filled `human_check.csv`.

## Demo

```powershell
python -m final_project.demo.app            # http://127.0.0.1:7860
python -m final_project.demo.app --share    # temporary public link
```

The first message loads the chosen model (about a minute on the CPU). Models come from `config.json`.

## Report

```powershell
python -m final_project.report.build        # report_built.md, report.html and report.pdf in final_project/report/
```
