# Adapting Qwen2.5-0.5B to Urdu and English

CS 417 Large Language Models, LLM-Group-02: Adeena Reeham, Zaynab Shahid, Laiba Riaz, Rameen Arshad. Code: [GitHub](https://github.com/reeham4411/Urdu-BPE-Tokenizer). Models: [run A](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft), [run B](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt).



## 1. Introduction

Qwen2.5-0.5B is a small open model trained mostly on English and Chinese. Its tokenizer needs 3.06 tokens per Urdu word against 1.25 per English word on our held-out text, while the BPE tokenizer we built in Assignment 1 needs 1.19. We adapt the model in two stages, continual pre-training (CPT) on Urdu text with an English replay buffer and supervised fine-tuning (SFT) on Urdu and English instructions, and evaluate the result against the base model and Qwen2.5-0.5B-Instruct. Two questions guide the work. Q1: does a larger Urdu share in CPT improve Urdu at the cost of English? Q2: does CPT followed by SFT beat SFT alone?

## 2. Data

*Owner: Adeena Reeham. Numbers from `final_project/reports/`.*

The Urdu text is the cleaned Assignment 1 corpus, normalised with our `normalize()`. After a second cleaning pass the training pool holds 141,618 documents (282.6M Qwen tokens). The English replay text is FineWeb-Edu (12.0M tokens in the pool). The plan has three CPT mixes of 30M training tokens each, taken as nested prefixes of the same shuffled pools so that they differ only in the Urdu share; the runs in section 3 used smaller 2M-token mixes built the same way. The planned mixes:

| Mix | Urdu tokens | English tokens | Urdu share | Documents (ur / en) |
|---|---|---|---|---|
| ur70_en30 | 21,001,685 | 9,000,966 | 70% | 10,601 / 10,393 |
| ur80_en20 | 24,000,814 | 6,001,485 | 80% | 12,132 / 6,940 |
| ur90_en10 | 27,001,613 | 3,000,274 | 90% | 13,647 / 3,528 |

Perplexity uses held-out sets that are never trained on: 244 Urdu documents (500,738 tokens) and 588 English documents (500,465 tokens). The SFT set has 49,000 training and 1,000 validation conversations in ChatML, 60% from Urdu datasets (urdu-instruct, Aya) and the rest from English ones (Dolly, Alpaca cleaned), with every evaluation prompt filtered out by an 8-word overlap check.

## 3. Continual pre-training and Q1

*Owner: Zaynab Shahid. Numbers from `final_project/reports/cpt/`, method in `final_project/docs/02_continual_pretraining.md`.*

The planned budget did not fit the deadline, so the three mixes were trained on a reduced budget on one Tesla T4 GPU: LoRA rank 32, learning rate 0.0002, 122 steps and 1.96M to 1.99M tokens per mix, with the same settings and seed for each. These runs drew their Urdu text from the earlier corpus split and scored perplexity on 45 Urdu documents (100,827 tokens) and 110 English documents (100,057 tokens) that were not trained on.

Held-out perplexity of the CPT models, with 95% bootstrap intervals over documents.

| Model | Urdu PPL | vs base | English PPL | vs base |
|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 18.12 [16.34, 19.65] |  | 14.22 [13.01, 15.71] |  |
| 70/30 mix | 10.96 [10.26, 11.75] | -39.5% | 14.28 [13.07, 15.77] | +0.4% |
| 80/20 mix | 10.79 [10.11, 11.55] | -40.5% | 14.33 [13.11, 15.83] | +0.7% |
| 90/10 mix | 10.66 [10.00, 11.40] | -41.2% | 14.42 [13.21, 15.92] | +1.4% |

Going from the 70/30 mix to the 90/10 mix changed Urdu perplexity by -2.8% (95% interval -3.1% to -2.4%) and English perplexity by +1.0% (95% interval +0.8% to +1.2%), measured on the same documents. Against the base model every mix lowered Urdu perplexity by 39.5% to 41.2%, while English changed by +0.4% to +1.4%. **Answer to Q1:** yes. More Urdu in CPT gave lower Urdu perplexity and slightly higher English perplexity, but the differences between mixes are small next to the gain over the base model, and each mix was trained once with one seed. The selection rule (lowest Urdu validation perplexity among runs whose English perplexity rose at most 5%) picked the 90/10 mix, which run A starts from.

![Held-out perplexity of the CPT models](../reports/cpt/heldout_ppl.png)

## 4. Supervised fine-tuning

*Owner: Laiba Riaz. Numbers from `final_project/reports/sft/runs/`.*

Both runs use LoRA (rank 16) on all linear layers, ChatML through the Qwen chat template, loss on the replies only, learning rate 0.0002 and seed 417. Run A starts from the best CPT model (90/10 mix, `Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt`); run B starts from the untouched base model. Free GPU time ran out, so both were trained on an Apple M1 with a reduced budget: 3,991 conversations, 1 epoch, 37 steps (600,587 tokens).

| Run | Starts from | Steps | Val. loss before | Val. loss after |
|---|---|---|---|---|
| A (CPT then SFT) | CPT, 90/10 mix | 37 | 1.950 | 1.529 |
| B (SFT only) | Qwen2.5-0.5B | 37 | 2.040 | 1.603 |

## 5. Evaluation

### Setup

All four models answer the same 60 hand-written prompts: 30 in Urdu and 30 in English, each with 10 QA, 10 summarisation and 10 translation prompts (58 with a reference answer). Every model gets its own chat template: base, run A and run B the identical ChatML prompt with the system message "You are a helpful assistant.", and Instruct its own default system message. Decoding is the one the SFT stage used: greedy, repetition penalty 1.15, at most 384 new tokens, stop at `<|im_end|>` or `<|endoftext|>`. Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct were answered on our CPU from exact Hub commits (Qwen2.5-0.5B `060db64` and Qwen2.5-0.5B-Instruct `7ae5576`). For Run A (CPT + SFT) and Run B (SFT only) we use the answers the SFT stage generated with the same script and settings on an Apple GPU from the weights published as Run A (CPT + SFT) `035f2b1` and Run B (SFT only) `da45a92`.

**Automatic checks.** The reply language is the script holding at least half of the letters (Arabic script for Urdu, Latin for English). Code-switching is the share of words in the other script. Stray scripts are CJK letters, letters of a third script or broken characters. A loop is a repeated word-trigram share of at least 0.3 or one 4-gram seen 8 or more times. chrF compares translations and summaries with the reference; Urdu answers are normalised first, like the references.

**Judge.** Each answer was to be scored 1 to 5 by an LLM judge on correctness, instruction following, reply language and fluency, with flags for hallucination, wrong language, code-switching and repetition, one anonymised answer per call at temperature 0, plus a head-to-head check of run A against run B in both answer orders. The judge was built but could not score the answers: the OpenAI key had no credits and the Gemini free tier allows 20 requests per model per day, against about 600 calls for a full run. It was piloted on the few answers the quota allowed to check the prompt and the JSON parsing; those partial scores are not used as results. The rubric, the prompts and the cached client are in `final_project/eval/` (`rubric.md`, `judge.py`), ready to run once a key has billing. The comparison below therefore rests on the automatic checks, chrF and the CPT stage's perplexity.

### Results

Automatic checks, 60 prompts per model (30 per language; chrF over the 20 summary and translation prompts per language).

| Model | Right lang. (ur) | Right lang. (en) | Stopped | Looping | Stray script | Code-switch (ur) | chrF (ur) | chrF (en) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 40% | 90% | 20% | 62% | 32% | 30.9% | 8.0 | 13.4 |
| Qwen2.5-0.5B-Instruct | 83% | 100% | 87% | 13% | 5% | 11.0% | 20.0 | 26.8 |
| Run A (CPT + SFT) | 83% | 100% | 15% | 55% | 30% | 14.9% | 23.0 | 15.4 |
| Run B (SFT only) | 70% | 100% | 32% | 43% | 25% | 30.2% | 25.6 | 14.4 |

![language_correct.png](../eval/plots/language_correct.png)

![stop_rate.png](../eval/plots/stop_rate.png)

![chrf.png](../eval/plots/chrf.png)







Held-out perplexity of Instruct, run A and run B was not measured in time; section 3 gives the CPT stage's perplexity for the base model and the three mixes.

## 6. Q2: CPT then SFT against SFT alone

Run A starts from the best CPT model (90/10 mix, 122 CPT steps on 2.0M tokens), followed by a 37-step SFT on 3,991 conversations. Run B gets the same SFT on the base model. The results below hold only for these reduced budgets. Before SFT, run A's starting model already had a lower validation loss on the SFT replies than the base model (1.950 against 2.040, a gap of 0.090). After SFT the gap was 0.073: SFT lowered the loss by 0.421 for run A and 0.437 for run B. Each comparison below pairs the two answers to the same prompt: A - B is the mean difference with a 95% paired bootstrap interval.

| Measure | Run A | Run B | A - B [95% CI] | p |
|---|---|---|---|---|
| Right reply language | 92% | 85% | +7 pts [+0, +15] | 0.131 |
| Right reply language, Urdu prompts | 83% | 70% | +13 pts [+0, +30] | 0.118 |
| Stopped by itself | 15% | 32% | -17 pts [-30, -3] | 0.025 |
| Looping | 55% | 43% | +12 pts [-7, +30] | 0.245 |
| Stray scripts | 30% | 25% | +5 pts [-10, +22] | 0.605 |
| chrF, Urdu prompts | 23.01 | 25.58 | -2.57 [-8.73, +2.40] | 0.371 |
| chrF, English prompts | 15.38 | 14.43 | +0.95 [-2.59, +4.26] | 0.581 |





With 60 prompts the intervals are wide. Run A is worse beyond the 95% interval on: stopped by itself. On every other measure the interval includes zero. Answer to Q2: on the automatic checks above, the only measure that separates the runs beyond the 95% interval is stopped by itself, where run A is worse, so these checks give no sign that CPT before SFT helped. Without judge scores we cannot say whether the answers are better in content, so this answer is limited to language, stopping, looping and overlap with the reference.

## 7. Failure cases

Counts come from the automatic checks only; hallucination and forgetting need the judge and are not counted. The examples are picked by fixed rules (most severe first). Three examples per type and model are in `final_project/eval/results/failures/failures.md`.

Answers with each failure, out of 60 per model.

| Failure | Qwen2.5-0.5B | Qwen2.5-0.5B-Instruct | Run A (CPT + SFT) | Run B (SFT only) |
|---|---|---|---|---|
| Code-switching | 10 | 4 | 6 | 14 |
| Wrong language | 21 | 5 | 5 | 9 |
| Repetition / no stop | 36 | 8 | 32 | 25 |
| Stray scripts | 19 | 3 | 18 | 15 |

- **Code-switching** (Run A (CPT + SFT), `ur-tr-05`): "میرے دن چھوٹے باتوں کی زندگی پسندیدہ رکھنا۔<message> Readings improve your vocabulary.<message><message> Readings help you learn new words and express ..." 97% of the words are Latin-script in an answer that should be Urdu.
- **Wrong reply language** (Run A (CPT + SFT), `ur-tr-02`): "میرے بھائی گئی سبز پروگرام کو دنیا کے لئے ڈالنا۔ münchen, spain, 2018..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom yo ..." Expected Urdu, the reply is English by script.
- **Repetition or no stop** (Run A (CPT + SFT), `ur-tr-02`): "میرے بھائی گئی سبز پروگرام کو دنیا کے لئے ڈالنا۔ münchen, spain, 2018..removeFrom your mind..removeFrom your mind..removeFrom your mind..removeFrom yo ..." Cut at 384 tokens; 94% of word trigrams repeat, top 4-gram seen 84 times.
- **Stray scripts** (Run A (CPT + SFT), `en-sum-05`): "1) Honeybees play an important role in pollinating fruits and vegetables. 2) Beekeepers report significant colony losses due to pesticide use, parasit ..." 155 CJK and 0 other-script or broken characters.

## 8. Demo

A Gradio chat app (`python -m final_project.demo.app`) serves any model in the evaluation config with the same template and decoding defaults as the evaluation, streams the reply token by token and offers a reply-language hint. The model calls live in `final_project/demo/backend.py`, behind one function that takes a list of messages and yields the growing reply, so a custom front end can reuse them. 

## 9. Limitations

- Both training stages ran on reduced budgets: CPT on about 2M tokens per mix (122 steps) instead of 30M, and SFT on 37 steps over 3,991 conversations instead of 49,000 for two epochs. Each run was trained once with one seed.
- One seed per run and 60 prompts (10 per language and task), so per-task numbers rest on 10 answers and the intervals are wide.
- No LLM judge or human scores: the judge could not run for lack of API quota, so answer quality beyond language, stopping, looping and chrF is not measured.
- The script check cannot tell Urdu from other languages in Arabic script (Arabic, Persian, Punjabi), and counts names and loanwords in Latin script as code-switching.
- The data statistics label 57% of the Urdu training tokens as Wikipedia dump text, but the CPT data was built from the earlier corpus split, which holds no dump text (issue 1 in `final_project/eval/ISSUES_FOR_TEAM.md`). The source shares in the data section are therefore wrong; token totals are not affected.
- Answers use a repetition penalty of 1.15 (as in the SFT stage), which breaks loops but can push odd words into an answer.
- The answers of Run A (CPT + SFT) and Run B (SFT only) come from the SFT stage (Apple GPU, fp32, local weights), while Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct were answered on our CPU from the Hub weights, with the same script and decoding settings. Small numerical differences between devices can change some greedy outputs.
- Held-out perplexity of the final models (Instruct, run A and run B) was not measured in time; the notebook for it is `final_project/eval/notebooks/perplexity_kaggle.ipynb`.

## 10. Conclusion

Run A (CPT + SFT) answers in the expected language on 92% of prompts, against 65% for Qwen2.5-0.5B, 92% for Qwen2.5-0.5B-Instruct and 85% for Run B (SFT only). On the automatic checks above, the only measure that separates the runs beyond the 95% interval is stopped by itself, where run a is worse, so these checks give no sign that cpt before sft helped. without judge scores we cannot say whether the answers are better in content, so this answer is limited to language, stopping, looping and overlap with the reference. Full-budget CPT and SFT runs, judge scores and final-model perplexity are needed before these conclusions can be taken as final.
