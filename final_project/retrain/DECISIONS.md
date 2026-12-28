# Retrain decisions

This retrain runs one CPT mix and both SFT runs again on the clean_v2 corpus, on one Kaggle T4.
These are the choices made along the way and the reason for each.

## Data (final_project/retrain/prepare_data.py)

| Choice | Value | Why |
|---|---|---|
| Urdu source | clean_v2 `train.txt`, `val.txt`, `test.txt` | as asked; `doc_index.tsv` in clean_v2 has the same rows as `assignment1/data/doc_index.tsv`, so the source labels are right |
| Sampling | whole documents in a random order, `random.Random("417:<split>")`; stop at the token budget | only the needed documents are cleaned and tokenised (17,152 of 332,678 train documents were read) |
| Cleaning and checks | Adeena's `clean_urdu`, `prepare_urdu.check`, `text_key` duplicate filter, `TokenCounter` (Qwen tokens), imported, not copied | same rules as the original data; her files are unchanged |
| Duplicate filter | one shared hash set across held-out, val and train, in that order | a document can only land in one set |
| Urdu held-out | 501,065 tokens, 325 documents, from `test.txt` | about 500k as asked |
| Urdu val | 300,052 tokens, 205 documents, from `val.txt` | about 300k as asked |
| Urdu train pool | 22,950,499 tokens, 15,362 documents | 2% above the 22.5M the mix needs, so the mix builder can reach its target after its own shuffle |
| English | Adeena's `fetch_english` unchanged, with `retrain/data_config.json`: FineWeb-Edu sample-10BT, held-out 500,785 tokens, val 91,664, train pool 2,700,498 | `pool_tokens` lowered from the original to 2.7M, since the mix needs 2.5M |
| English val size | 90k tokens (from `urdu_ratios` [0.7, 0.9] in `data_config.json`) | the same size as in the original data; the 0.7 only sizes this set |
| CPT mix | Adeena's `build_cpt_mixes` unchanged, with `retrain/mix_config.json` (`urdu_ratios` [0.9]) | one 90/10 mix only |
| Mix size | train 25,001,490 tokens (90.0% Urdu: 15,058 Urdu and 2,866 English documents); val 300k tokens (270k Urdu, 30k English) | about 25M Qwen tokens as asked |
| Overlap check | sha1 of the normalised text (`text_key`) over all Urdu, English and mix sets: 0 shared hashes in every pair | recorded in `retrain/reports/overlap.json` |
| SFT data | `data/sft/train.jsonl` (49,000) and `val.jsonl` (1,000) from the public dataset `LaibaRiaz56/urdu-llm-workspace`, unchanged | as asked; read only, nothing uploaded to the Hub |
| Upload | private Kaggle dataset `raminion/harfgosh-retrain-data` (license CC BY-NC-SA 4.0), folders zipped | private because of the UFAL text license |

The data itself (`retrain/data/`) and the Kaggle outputs (`retrain/output/`) are in `.gitignore`.

## Notebook (final_project/retrain/kaggle/)

| Choice | Value | Why |
|---|---|---|
| Code | `git clone --depth 1 --branch main` of the team repository; members' scripts run unchanged as `python -m ...` | as asked; their files are not edited |
| Settings | the members' `configs/cpt.json` and `configs/sft.json`, loaded from the clone, with only these changes written to a copy: CPT `mixes` ["ur90_en10"], `train_tokens`, `reports_dir`; SFT `cpt_model`, `epochs` 1, `max_examples`, `reports_dir`, `generate.max_new_tokens` 384, `generate.repetition_penalty` 1.15 | everything else stays as the members set it |
| CPT | LoRA r 32, alpha 64, dropout 0, all 7 linear layers, lr 2e-4, cosine, warmup 5%, packing bfd_split, block 1024, batch 4 x accumulation 4 (16,384 tokens per step), fp16 on the T4, seed 417, 1 pass over 25M tokens (1,525 steps) | Zaynab's settings; validation loss on the mix, Urdu and English sets at 10 points |
| Merge for run A | Zaynab's `select_best.merge` on the 90/10 run, into `best_merged` | there is only one CPT run, so it is always the start of run A; `select_best`'s rule could pick the base model and stop run A |
| Perplexity | Zaynab's `perplexity.py` for the base model and the new CPT model, on val and held-out (Urdu and English) | as asked |
| SFT | Laiba's settings: LoRA r 16, alpha 32, dropout 0.05, all linear layers, lr 2e-4, cosine, warmup 3%, ChatML, loss on the replies only, packing, max length 1024, batch 4 x accumulation 4, seed 417; 1 epoch on all 49k examples (about 451 steps) | epochs set to 1 as asked; examples longer than 1024 tokens are dropped by her code (95 of 49,000) |
| Run A and run B | `sft_cpt` from the merged CPT model, `sft_base` from Qwen2.5-0.5B, same config file | the only difference is the starting model |
| Answers | Laiba's `generate.py`: greedy, repetition penalty 1.15, 384 new tokens, on the 60 prompts in `eval_prompts/bilingual_prompts.jsonl` | as asked |
| Libraries | transformers 5.24.1, trl 1.20.0, peft 0.22.0, accelerate 1.16.0, datasets 5.0.1, regex 2026.7.19, tqdm 4.70.0; torch is Kaggle's own | transformers 5.24.1 and trl 1.20.0 are the versions of the earlier CPT runs on a T4; torch is left alone so its CUDA build matches the machine |
| One GPU | `CUDA_VISIBLE_DEVICES=0` | the T4 x2 machine would split batches across both GPUs and change the step count (as `cpt.common.use_single_gpu` explains) |
| Working files | data, checkpoints and merged models in `/tmp/rt`; only small results in `/kaggle/working` | the 20 GB output limit, and only adapters are wanted |

## Time guard

Before the real runs, the notebook trains 20 optimizer steps of each stage with the real shapes: CPT on the first 1,000 mix documents, and SFT run B on 2,500 examples, each with a tiny validation set.
From the seconds per step it estimates the whole plan:

- CPT: steps x seconds per step, plus 11 evaluations of 500k tokens, plus 10 minutes for loading and packing
- merge and perplexity: 10 minutes plus 2 models x about 1.6M tokens
- SFT: 2 runs x (steps x seconds per step + 11 validations + 10 minutes)
- answers: 2 x 15 minutes
- evaluation is counted at 3x the training speed (forward pass only); the total gets a 10% margin plus 15 minutes

If this is more than the time left in 10.5 hours, the CPT tokens drop in steps of 1M (not below 5M), then the SFT examples drop in steps of 1,000, the same for both runs.
The probe timings, the estimate and any cut are written to `run_summary.json` under `guard`.

Before the push, the expected time without cuts came from the earlier T4 runs (about 2,800 tokens per second): CPT about 2.5 h, SFT about 45 min per run, about 5 h in all.

Result of the guard in the Kaggle run (version 1, Tesla T4, torch 2.11.0+cu130):

| Stage | Probe | Seconds per step | Tokens per second | Peak GPU memory |
|---|---|---|---|---|
| CPT | 20 steps | 4.75 | 3,436 | 13.19 GB of 15 GB |
| SFT | 23 steps (2,494 examples) | 4.57 | 3,554 | 8.34 GB |

The estimate for the full plan was 19,321 s (5.4 h) with 37,475 s left, so nothing was cut: CPT trains on all 25M tokens (1,525 steps) and both SFT runs on all 49k examples. The expected finish is about 5.5 h after the notebook started.

## Kaggle

| Choice | Value |
|---|---|
| Kernel | `raminion/harfgosh-retrain`, private, notebook |
| Machine | GPU, `machine_shape` NvidiaTeslaT4, internet on (pip and the Qwen download) |
| Input | dataset `raminion/harfgosh-retrain-data`; the notebook finds it anywhere under `/kaggle/input` and unzips folders if Kaggle left them zipped |

## Outputs in /kaggle/working

Saved after each stage, so a stop late in the run keeps the earlier stages:

- `adapters/cpt_ur90_en10`, `adapters/sft_cpt`, `adapters/sft_base`: LoRA adapters only
- `loss/*.csv` and `plots/*_loss.png`: train and validation loss per run
- `perplexity.json` (also under `reports/cpt/`, with the per-document scores)
- `answers/`: `responses.md`, `responses.json` and one JSONL per run
- `reports/`: the members' own report files for each stage
- `logs/`: the output of every stage
- `run_summary.json`: versions, data counts, guard, timings and the main numbers

## Testing before the push

The same notebook cells ran top to bottom on a CPU (`RETRAIN_SMOKE=1`) with a tiny slice of the data (40 mix documents, 40 SFT examples), block size 128, batch 1, and 2 prompts of 8 tokens, in a separate virtual environment with the pinned libraries.
This covered the probes, the guard, CPT, the merge, perplexity, both SFT runs with their merges, and the answers.
