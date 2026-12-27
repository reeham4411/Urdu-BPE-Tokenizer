# Stage 4: Evaluation, demo and final report

Owner: Rameen Arshad. Code in [eval/](../eval), [demo/](../demo) and [report/](../report).

## What is compared

Four models answer the same 60 prompts (30 Urdu and 30 English; 20 each of QA, summarisation and translation):

| Key | Model | Why |
|---|---|---|
| base | `Qwen/Qwen2.5-0.5B` | Starting point of both runs |
| instruct | `Qwen/Qwen2.5-0.5B-Instruct` | The official chat model of the same size |
| run_a | `LaibaRiaz56/qwen2.5-0.5b-urdu-sft` | CPT then SFT (final model) |
| run_b | `LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt` | SFT on the base model |

The list lives in [eval/config.json](../eval/config.json). Every result file records the model id and the Hub commit it came from.

## How it is measured

1. **Answers.** Laiba's `sft/generate.py`, unchanged: greedy decoding, repetition penalty 1.15, at most 384 new tokens, each model with its own chat template.
2. **Automatic checks.** Reply language by script share, code-switching rate, stray scripts such as Chinese, whether the answer stopped by itself, loops, length and chrF on the 40 translation and summarisation prompts. Two QA prompts (ur-qa-09, en-qa-08) have no reference answer, so the judge scores them without one.
3. **LLM judge.** One answer per call, scored 1 to 5 on correctness, instruction following, reply language and fluency, with flags for hallucination, wrong language, code-switching and repetition. The rubric is [eval/rubric.md](../eval/rubric.md). A second judge scores every answer so agreement can be reported, and a head-to-head check of run A against run B runs twice with the order swapped. Every call is cached.
4. **Human check.** 20 answers picked across models and languages, scored blind in a CSV, then compared with the judge.
5. **Perplexity.** Zaynab's `cpt/perplexity.py`, unchanged, on all four models and the best CPT model, on the full held-out sets of the data stage (about 500k tokens per language), on a Kaggle GPU.
6. **Question 2.** Run A against run B with paired bootstrap intervals per language and task.

Choices and their reasons are in [eval/DECISIONS.md](../eval/DECISIONS.md). Problems found in other stages are in [eval/ISSUES_FOR_TEAM.md](../eval/ISSUES_FOR_TEAM.md).

## Running it

```powershell
python -m pip install --no-cache-dir -r final_project/eval/requirements.txt
python -m final_project.eval.run_all
python -m final_project.demo.app
```

The [runbook](../eval/RUNBOOK_EVAL.md) has the full steps, including the Kaggle notebook for perplexity and the human check.

## Results

The numbers are written into the report by [report/build.py](../report/build.py) from the files in `eval/results/`. Anything not measured yet is shown as PENDING there.
