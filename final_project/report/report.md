# Adapting Qwen2.5-0.5B to Urdu and English

CS 417 Large Language Models, LLM-Group-02: Adeena Reeham, Zaynab Shahid, Laiba Riaz, Rameen Arshad. Code: [GitHub](https://github.com/reeham4411/Urdu-BPE-Tokenizer). Models: [run A]({{url_run_a}}), [run B]({{url_run_b}}).

{{status_banner}}

## 1. Introduction

Qwen2.5-0.5B is a small open model trained mostly on English and Chinese. Its tokenizer needs {{qwen_tpw_ur}} tokens per Urdu word against {{qwen_tpw_en}} per English word on our held-out text, while the BPE tokenizer we built in Assignment 1 needs {{bpe_tpw_ur}}. We adapt the model in two stages, continual pre-training (CPT) on Urdu text with an English replay buffer and supervised fine-tuning (SFT) on Urdu and English instructions, and evaluate the result against the base model and Qwen2.5-0.5B-Instruct. Two questions guide the work. Q1: does a larger Urdu share in CPT improve Urdu at the cost of English? Q2: does CPT followed by SFT beat SFT alone?

## 2. Data

*Owner: Adeena Reeham. Numbers from `final_project/reports/`.*

The Urdu text is the cleaned Assignment 1 corpus, normalised with our `normalize()`. After a second cleaning pass the training pool holds {{urdu_train_docs}} documents ({{urdu_train_tokens}} Qwen tokens). The English replay text is FineWeb-Edu ({{english_pool_tokens}} tokens in the pool). The plan has three CPT mixes of {{cpt_budget}} training tokens each, taken as nested prefixes of the same shuffled pools so that they differ only in the Urdu share; the runs in section 3 used smaller {{cpt_run_budget}}-token mixes built the same way. The planned mixes:

{{table:cpt_mixes}}

Perplexity uses held-out sets that are never trained on: {{urdu_heldout_docs}} Urdu documents ({{urdu_heldout_tokens}} tokens) and {{english_heldout_docs}} English documents ({{english_heldout_tokens}} tokens). The SFT set has {{sft_train}} training and {{sft_val}} validation conversations in ChatML, {{sft_ur_share}} from Urdu datasets (urdu-instruct, Aya) and the rest from English ones (Dolly, Alpaca cleaned), with every evaluation prompt filtered out by an 8-word overlap check.

## 3. Continual pre-training and Q1

*Owner: Zaynab Shahid. Numbers from `final_project/reports/cpt/`, method in `final_project/docs/02_continual_pretraining.md`.*

{{cpt_section}}

![Held-out perplexity of the CPT models](../reports/cpt/heldout_ppl.png)

## 4. Supervised fine-tuning

*Owner: Laiba Riaz. Numbers from `final_project/reports/sft/runs/`.*

Both runs use LoRA (rank {{sft_lora_r}}) on all linear layers, ChatML through the Qwen chat template, loss on the replies only, learning rate {{sft_lr}} and seed 417. Run A starts from {{run_a_start}}; run B starts from the untouched base model. Free GPU time ran out, so both were trained on an Apple M1 with a reduced budget: {{sft_examples}} conversations, {{sft_epochs}} epoch, {{sft_steps}} steps ({{sft_tokens}} tokens).

{{table:sft_runs}}

## 5. Evaluation

### Setup

All four models answer the same {{n_prompts}} hand-written prompts: {{prompt_mix}}. Every model gets its own chat template: base, run A and run B the identical ChatML prompt with the system message "You are a helpful assistant.", and Instruct its own default system message. Decoding is the one the SFT stage used: greedy, repetition penalty {{rep_penalty}}, at most {{max_new_tokens}} new tokens, stop at `<|im_end|>` or `<|endoftext|>`. {{generation_note}}

**Automatic checks.** The reply language is the script holding at least half of the letters (Arabic script for Urdu, Latin for English). Code-switching is the share of words in the other script. Stray scripts are CJK letters, letters of a third script or broken characters. A loop is a repeated word-trigram share of at least 0.3 or one 4-gram seen 8 or more times. chrF compares translations and summaries with the reference; Urdu answers are normalised first, like the references.

**Judge.** {{judge_setup}}

### Results

{{table:auto_metrics}}

{{fig:language_correct.png}}

{{fig:stop_rate.png}}

{{fig:chrf.png}}

{{table:judge_scores}}

{{fig:judge_scores_primary.png}}

{{judge_agreement_text}}

{{table:perplexity}}

## 6. Q2: CPT then SFT against SFT alone

{{q2_provenance_text}}

{{table:q2}}

{{q2_pairwise_text}}

{{fig:q2_pairwise.png}}

{{q2_conclusion}}

## 7. Failure cases

{{failure_text}}

{{table:failures}}

{{failure_examples}}

## 8. Demo

A Gradio chat app (`python -m final_project.demo.app`) serves any model in the evaluation config with the same template and decoding defaults as the evaluation, streams the reply token by token and offers a reply-language hint. The model calls live in `final_project/demo/backend.py`, behind one function that takes a list of messages and yields the growing reply, so a custom front end can reuse them. {{demo_link}}

## 9. Limitations

{{limitations}}

## 10. Conclusion

{{conclusion}}
