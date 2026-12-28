# Retrain results

The Kaggle notebook `raminion/harfgosh-retrain`, Version 1, ran from start to end on one Tesla T4 in 4.1 hours (22:23 to 02:29 UTC, 27 to 28 December 2026).
All numbers here come from its `run_summary.json`, logs, loss CSVs and answer files (downloaded to `E:\LLM A1\retrain_output`, outside the repository), and from the old reports in `final_project/reports/`.

Version 2 of the kernel was started and cancelled within seconds at 02:25 UTC on 28 December; it has no results. Its two files are in `E:\LLM A1\retrain_output\v2_cancelled`.

**In short:** the new continual pre-training worked very well for Urdu perplexity. The SFT runs reached a much lower validation loss than before, but **both new chat models never stop by themselves.** They write one or two sentences, then fill the rest of the 384 tokens with repeats and junk. They are not ready for the demo. See "The stopping problem" below.

## 1. What came down

| Folder or file | Contents |
|---|---|
| `adapters/` | LoRA adapters: `cpt_ur90_en10`, `sft_cpt` (run A), `sft_base` (run B) |
| `loss/` | loss CSV per run: `cpt_ur90_en10.csv`, `sft_cpt.csv`, `sft_base.csv` |
| `plots/` | loss plot per run (PNG) |
| `perplexity.json` | perplexity of the base model and the new CPT model, val and held-out |
| `answers/` | answers to the 60 prompts: `sft_cpt.jsonl`, `sft_base.jsonl`, `responses.md`, `responses.json` |
| `reports/` | the members' own report files for each stage (with per-document perplexity) |
| `logs/` | the output of every stage |
| `run_summary.json` | versions, data counts, time guard, timings and main numbers |

## 2. Training

### Time guard

The guard timed 20 CPT steps (4.75 s per step) and 23 SFT steps (4.57 s per step) and estimated 19,321 s (5.4 h) for the whole plan, with 37,475 s left. **No stage was shortened.** The real run took 4.1 h.

### Continual pre-training (90/10 mix)

| | Old 90/10 CPT | New 90/10 CPT |
|---|---|---|
| Data | old corpus | clean_v2, random sample |
| Tokens trained | 1,959,361 | 24,900,016 |
| Steps | 122 | 1,525 |
| Train loss, first to last logged step | not compared | 2.805 to 1.845 |
| Validation loss, Urdu (before to after) | 2.924 to 2.345 | 2.830 to 1.830 |
| Validation loss, English (before to after) | 2.678 to 2.694 | 2.689 to 2.732 |
| Validation loss, mix | 2.888 to 2.388 | 2.813 to 1.911 |
| Speed on the T4 | 2,783 tokens/s | 3,022 tokens/s |

### Held-out perplexity

Lower is better. The brackets are 95% bootstrap intervals over documents.

| Held-out set | Base | New CPT | Change |
|---|---|---|---|
| Urdu (501,065 tokens, clean_v2 test) | 15.526 [14.104, 16.698] | 5.804 [5.406, 6.114] | -62.6% |
| English (500,785 tokens, FineWeb-Edu) | 14.472 [13.809, 15.212] | 15.080 [14.393, 15.845] | +4.2% |

For comparison, the old 90/10 CPT (`final_project/reports/cpt/results.md`), on a smaller and different held-out set (about 100k tokens per language):

| Held-out set | Base | Old 90/10 CPT | Change |
|---|---|---|---|
| Urdu | 18.122 | 10.656 | -41.2% |
| English | 14.222 | 14.421 | +1.4% |

The two held-out sets are not the same documents, so compare the changes, not the raw numbers.
The new CPT cuts Urdu perplexity much more (-62.6% against -41.2%), after about 13 times as many tokens.
It costs more English (+4.2% against +1.4%).
The held-out documents share no text with the training data (checked by hash, `reports/overlap.json`), but they come from the same corpus and sources. So part of the Urdu gain may be in-domain.

### SFT, run A and run B

Both runs used the same 48,905 examples (95 of 49,000 were longer than 1,024 tokens and dropped), 1 epoch, 441 steps and 7,177,545 tokens. The old runs used 3,991 examples and 37 steps (600,587 tokens).

| Run | Validation loss, old (before to after) | Validation loss, new (before to after) |
|---|---|---|
| Run A (CPT then SFT) | 1.950 to 1.529 | 1.772 to 1.297 |
| Run B (SFT only) | 2.040 to 1.603 | 2.088 to 1.377 |

As before, run A starts lower and ends lower than run B (a gap of 0.080 in final validation loss).

## 3. Merged models

`final_project/retrain/merge_v2.py` merged the adapters on the CPU the same way as the notebook. First, the CPT adapter went into Qwen2.5-0.5B (`E:\LLM A1\models\cpt_v2`). Then run A's adapter went into that model, and run B's adapter into the base model:

- `E:\LLM A1\models\run_a_v2`
- `E:\LLM A1\models\run_b_v2`

Both load and answer. Asked "پاکستان کا دارالحکومت کون سا شہر ہے؟" through the demo, run A v2 gave the same answer as on Kaggle, word for word.

## 4. Evaluation (metrics, no judge)

The answers are from each model's own generation run (the v2 runs: on Kaggle). All runs used greedy decoding, repetition penalty 1.15 and at most 384 new tokens. Each model answered 60 prompts.

| Model | Right language (ur) | Right language (en) | Stopped by itself | Looping | Stray scripts | chrF (ur) | chrF (en) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 40% | 90% | 20% | 62% | 32% | 8.0 | 13.4 |
| Qwen2.5-0.5B-Instruct | 83% | 100% | 87% | 13% | 5% | 20.0 | 26.8 |
| Run A (CPT + SFT) | 83% | 100% | 15% | 55% | 30% | 23.0 | 15.4 |
| Run B (SFT only) | 70% | 100% | 32% | 43% | 25% | 25.6 | 14.4 |
| Run A v2 (CPT + SFT) | 70% | 100% | 0% | 65% | 12% | 23.1 | 13.8 |
| Run B v2 (SFT only) | 93% | 100% | 0% | 63% | 22% | 25.0 | 13.8 |

Q2 (run A v2 against run B v2, paired bootstrap over the 60 prompts, `final_project/eval/results/q2/q2_v2.json`):

- right language: run A v2 is 11.7 points lower (95% interval -21.7 to -3.3, p = 0.018)
- chrF: run A v2 is 0.99 lower (95% interval -2.28 to +0.25, p = 0.12, not a clear difference)
- looping: run A v2 is 1.7 points higher (-13.3 to +18.3, p = 0.92, not a clear difference)
- stopped: both 0%

So in the answers, CPT did not help the chat model this time. Run B v2 used the right language more often. Neither run stops.

## 5. Gemini comparison (15 prompts)

Details are in `gemini_comparison.md`.
Gemini (flash, through the demo backend) got all 15 answers right, with a mean chrF of 63.0.
Run A v2 got none fully right, with a mean chrF of 15.5. It replied in the expected language on 13 of 15 and stopped on 0 of 15.
On QA it gave wrong facts: India as the capital of Pakistan, Basra as Jinnah's birthplace, 6 continents, the Indus at Lahore.
On summaries it mostly copied the passage, and its translations had the wrong meaning.

## 6. Queries for the demo

The full list is in `good_queries.md`. No prompt meets all three conditions (correct, right language, stops by itself), because run A v2 stops on none.
That file lists the 10 closest: the answer starts correctly, then goes wrong. Most are English, for example Jupiter, 1947 and one translation.

## 7. Demo

`final_project/demo/backend.py` now sets `ANSWER_SOURCE = "local"`, and `WEIGHTS = {"run_a": "run_a_v2", "run_b": "run_b_v2"}` makes the run A and run B cards load the merged v2 models from `E:\LLM A1\models`. Base and Instruct are unchanged.
The demo still shows four cards, labelled "Run A v2 (CPT + SFT)" and "Run B v2 (SFT only)", and each card says "answers: local model".
The 7 backend tests still pass.

Quick tests through `stream_chat` with run A:

- Urdu, "پاکستان کا دارالحکومت کون سا شہر ہے؟": "پاکستان کا دارالحکومت بھارت ہے۔" (wrong), followed by repeated "Answer:" lines.
- English, "What is the largest planet in our solar system?": names Jupiter (right), then gives wrong sizes and keeps going until the token limit.

To go back to the old Hub models, empty `WEIGHTS` in `backend.py`.

## The stopping problem

Both v2 chat models give almost no probability to `<|im_end|>` (the end-of-turn token) at the point where a reply should end: a mean of 0.000 over 12 SFT validation examples for both runs.
The token they predict instead is junk such as `""""`, `FilterWhere` or `샏`.
This is the same before and after merging, so the merge is not the cause.
The training data was right as well: with the same pinned libraries on the CPU, TRL's prepared batches include `<|im_end|>` in the trained labels.
So the fault is in the GPU training itself. Packed fp16 training on the T4 with transformers 5.24.1 and trl 1.20.0 is the likely suspect. Laiba's original runs used transformers 5.27.1, and those models stopped by themselves 15% (run A) and 32% (run B) of the time.

Suggested fix: rerun only the two SFT runs (about 1.3 h on the T4; the new CPT adapter can be reused). Use transformers 5.27.1, and first check after about 30 steps that the probability of `<|im_end|>` at the end of replies is rising.

## Files

- Code: `final_project/retrain/merge_v2.py`, `eval_v2.py`, `gemini_compare.py`
- Results: this file, `eval_v2.md`, `gemini_comparison.md` (with `gemini_comparison.json`, `gemini_answers.jsonl`), `good_queries.md`
- Evaluation: `final_project/eval/config.json` (two new entries and `pair_v2`), the v2 answers and their meta files in `final_project/eval/results/generation/responses/`, the updated `results/metrics/`, and `results/q2/q2_v2.json`
- Evaluation scripts: `generate_answers.py` and `perplexity_run.py` skip config entries without a Hub id (the local v2 models)
- Demo: `final_project/demo/backend.py`
