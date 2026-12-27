# Stage 4 decisions

Choices made while building the evaluation, with the reason for each. Owner: Rameen Arshad.

## Models and reproducibility

1. **One config, pinned commits.** `config.json` lists the four models by Hub id with a `revision` (a branch or a commit hash). Every script resolves the revision to a commit hash and writes it next to its output (`responses/<model>.meta.json`, the `revision` column of every CSV). Changing a model means editing its id or revision and running `python -m final_project.eval.run_all`.
1a. **Run A changed during the work, and the evaluation follows it.** On 2026-12-27 (15:41 UTC) run A was retrained from the best CPT model (`Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt`, 90/10 mix) and pushed as commit `035f2b12ca`; the first run A (`d74b4248ba`, from CPT run 1 at step 1,464) is no longer evaluated. Run B got a new README and loss figure (`da45a92515`) but the same weights. The new run A has the same chat template and tokenizer as before (only the `is_local` flag in `tokenizer_config.json` differs), so the prompt formats below still hold. Because `revision` is `main`, `run_all` picked the change up by itself.
1b. **Final run (deadline): runs A and B use the SFT stage's answers.** There was no time to finish answering runs A and B on this CPU, so the delivered results use Laiba's committed answers (`final_project/reports/sft/responses/sft_cpt.jsonl` and `sft_base.jsonl`, at `a294b6a`), copied unchanged into `results/generation/responses/` with a meta file that names the source. They were generated with the same `generate.py` and decoding settings, but on an Apple GPU in fp32 from local weights, while base and Instruct were answered on our CPU from the Hub weights. This is stated in the report's limitations. Item 2 describes the original plan; `generate_answers.py` still does it when run.
1c. **Final run (deadline): no judge scores and no final-model perplexity.** The judge could not get past the free-tier quota (14a), so the report states that the judge was built and piloted but not run, uses no partial scores and bases the comparison on the automatic checks and chrF. The Kaggle perplexity run was not done; the report uses the CPT stage's perplexity table for the base model and the three mixes and says that final-model perplexity was not measured.
2. **All four models answered again on one machine.** Runs A and B already had answers from the SFT stage, but those came from local fp32 weights on an Apple GPU, while the Hub holds bf16 weights. To compare four models generated the same way, and tied to a Hub commit, all four were answered on the same CPU from the Hub weights. The SFT stage's answers are kept as a check: `results/generation/consistency.json` counts how many match word for word.
3. **Laiba's `generate.py` is used unchanged**, called once per model with `--config final_project/configs/sft_mac.json` (her settings for runs A and B: greedy, repetition penalty 1.15, at most 384 new tokens, batches of 8) and `--set reports_dir=final_project/eval/results/generation`, so her `responses.json` and `responses.md` are never rewritten. The models are passed as local snapshot folders of the exact commits; afterwards the local path in our `responses.json` is replaced with `id@commit`.
4. **HF cache on E:.** `HF_HOME=E:\hf_cache` is set for the user (`setx`) and every script sets it as a default (`common.setup_hf_home`). The login token was copied to the new HF home.
5. **Xet downloads off.** The Xet transfer backend stalled on this connection (16 KB in 20 s); plain HTTP downloads at line speed (about 0.5 MB/s). `setup_hf_home` sets `HF_HUB_DISABLE_XET=1` unless the variable is already set.
6. **Python packages** (sacrebleu, gradio, openai, google-genai, peft) went into the existing Python 3.12 with `--no-cache-dir`, so no pip cache grows on C:. Versions are pinned in `final_project/eval/requirements.txt`.

## Prompt format: what each model received

`generate.py` formats every prompt with the model's own `tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)` and stops at `<|im_end|>` or `<|endoftext|>`. Checked on the pinned commits:

| Model | System message the template adds | Prompt format |
|---|---|---|
| Qwen2.5-0.5B (base) | "You are a helpful assistant." | ChatML |
| Qwen2.5-0.5B-Instruct | "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." | ChatML |
| Run A, run B | "You are a helpful assistant." | ChatML |

So the base model gets exactly the prompt runs A and B got (and were trained with), and Instruct gets its own default. The base model has never been trained to stop at `<|im_end|>`, which is part of what the comparison shows; this is stated in the report.

## Automatic metrics

7. **Reply language by script, not by a language-ID model.** The script holding at least half of the letters decides (Arabic script for Urdu, Latin for English, CJK, otherwise "mixed"). It agrees with the SFT stage's check on all 120 SFT answers. Limitation: it cannot tell Urdu from Arabic, Persian or Punjabi in the same script.
8. **Code-switching** is the share of letter words in the other script. Names and loanwords count too, so a small rate is normal.
9. **Stray scripts** are CJK letters, letters of any third script (Cyrillic, Greek, ...) or U+FFFD. Reading the SFT answers showed Cyrillic and Italian fragments, not only Chinese, so the check is wider than the SFT stage's Chinese share.
10. **Loop rule.** A loop is a repeated word-trigram share of at least 0.3 or one word 4-gram seen at least 8 times (plus a character rule for text without spaces). The first rule tried (0.5 or 4 times) flagged answers that were only repetitive lists; the thresholds were raised after reading flagged answers.
11. **chrF** (sacrebleu default, character 6-grams) for translation and summarisation only. Urdu answers are passed through the Assignment 1 `normalize()` first, because the references were normalised with it. The two prompts without a reference (`ur-qa-09`, `en-qa-08`) are QA prompts, so no chrF prompt is skipped; they are judged on sense and accuracy.

## Judge

12. **Judge choice is made by code from the models the keys can use**, strongest first, after a dry run on 5 answers that measures tokens per call; the estimated total must fit 3 USD. Prices come from third-party pricing pages (not verified on the providers' sites); the source note is in `config.json`.
13. **OpenAI could not be used.** Every OpenAI model returned `429 - You have no credits remaining`. The code skips models that refuse calls and falls back to the configured Gemini model. When credits are added, `python -m final_project.eval.judge` picks the strongest OpenAI model again (the Gemini results stay cached) and `run_all` rebuilds everything.
14. **Gemini on this key is free tier.** `gemini-4-carbon` and `gemini-4-neon` returned quota errors; `gemini-2.5-*` are retired for new users. `gemini-4-hydrogen` is the primary judge and `gemini-3.5-flash` the second judge (`gemini-3.8-flash` was skipped on the recorded run because its trial call hit a network error). Both come from the same provider, which makes their agreement weaker evidence than two providers would be; this is stated in the report. The free tier was overloaded (many 503 errors, 2 to 4 minutes per call), so calls retry with backoff and run 4 at a time, and the thinking level is set to low to cut latency.
15. **Anonymised, one answer per call.** The judge never sees the model name; answers go in a seeded random order; temperature 0. It also sees whether the answer stopped by itself, which it needs for the repetition flag and which does not reveal the model. Answers longer than 3,000 characters are clipped with a note.
16. **Pairwise check.** Each prompt is judged twice with the order of run A and run B swapped. A win needs both orders to agree, or one order to win and the other to call a tie (counted as a weak win). Opposite verdicts count as a tie, which removes position bias.
14a. **The free tier cannot finish the judge.** Its limit is 20 requests per model per day (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, value 20). The full judge needs 240 single calls per judge plus 120 pairwise calls. On 2026-12-27 the primary judge scored 10 of the 60 base answers and the second judge 18 before the quota ran out. The judge now stops at the first daily-quota error instead of retrying, and `judges.json` records how many items each judge has scored. Partial scores are never used: the summary, Q2, failures, plots, human check export and report read judge results only when a judge has scored every item, and otherwise show PENDING. With billing on, the estimate from the dry run is about 0.91 USD in total.
14b. **The same judges on every run.** The choice is stored in `results/judge/selection.json` and reused, so a later run cannot swap in another model (for example one that still has quota that day) and mix judges in one table. `python -m final_project.eval.judge --reselect` chooses again, for example after adding OpenAI credits.
17. **Cache.** Every judge call is stored in `final_project/eval/cache/judge/<provider>__<model>.jsonl`, keyed by a hash of the model, the prompt version and the full request. It is gitignored: it holds the full raw replies and can be rebuilt.

## Statistics

18. **Paired bootstrap** (10,000 resamples, seed 417) for every run A vs run B difference, because both runs answer the same prompts. The p-value is the two-sided bootstrap test of "no difference". The head-to-head result uses an exact sign test with ties left out. With 10 prompts per language and task the per-task intervals are wide, so the report leans on the all-prompt and per-language numbers.

## Perplexity

19. **Zaynab's `perplexity.py` is used unchanged** through `perplexity_run.py`: the instruct model, runs A and B and the merged best CPT model (snapshot folders of the exact commits) go in with `--extra`; base is always scored by her script. `--extra` takes full models only, so an entry that names a LoRA adapter is merged into its base in fp32 first (kept for further CPT checkpoints). Output goes to `results/perplexity/`, not to the CPT reports folder. Bits per byte is added from the UTF-8 size of exactly the documents her script scores.
19a. **Full held-out sets, not the CPT stage's reduced ones.** The perplexity table uses the held-out sets from data preparation (Urdu: 244 documents, 500,738 tokens; English: 588 documents, 500,465 tokens), five times larger than the 45 and 110 documents the CPT stage's reduced run scored, so intervals are narrower and Instruct and runs A and B are measured on more text. The two tables therefore differ (the base model's Urdu perplexity differs between them) and the report gives both, each labelled. The CPT reduced run's validation set is the first 51 documents of the full Urdu held-out set and was used to pick the best mix, not for training (issue 6a); this is in the limitations.
20. **GPU run on Kaggle.** Scoring five models over about 1.4M tokens each would take hours on this CPU. The notebook keeps the HF cache in `/tmp` so the 4 GB of weights are not saved as notebook output. A 3-document `--tiny` run checks the pipeline on CPU.

## Demo

21. **Backend and interface are separate.** `demo/backend.py` holds the model calls behind `stream_chat(model_key, messages, hint, ...)`, a generator of the growing reply; `demo/app.py` is only the Gradio interface. The custom front end can call the same function.
22. **Language hint** appends one sentence to the template's default system message ("Always reply in Urdu" or "in English"). "Auto" keeps the default system message, as in training and in the evaluation.
23. **One model in memory** and one generation at a time (a lock), because the laptop has 16 GB of RAM.

## Report

24. **One template, every number from a file.** `final_project/report/report.md` holds the text with placeholders; `build.py` fills them from the result files and marks anything missing as PENDING. The data and SFT sections are short summaries with numbers read from Adeena's and Laiba's report files; their full stage documents stay the reference. The source-label bug is flagged as a limitation, not fixed.
25. **PDF** with headless Chrome or Edge, reusing the Assignment 1 stylesheet and printer from `assignment1/report/build_report.py`.

## Housekeeping

26. `report/report.html` (the old Assignment 1 HTML) was moved to `assignment1/report/report.html`, where no file of that name existed and where `.gitignore` already covers it. The empty `data/clean`, `data/raw` and `data/` folders left by the reorganisation were deleted.
