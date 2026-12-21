# Final project data statistics

Token counts use the `Qwen/Qwen2.5-0.5B` tokenizer.

## SFT dataset

| source | licence | rows | passed filters | dropped |
|---|---|---|---|---|
| urdu_instruct | CC BY-SA 4.0 | 51,686 | 47,225 | reply_language_mismatch 3,981, overlaps_eval_prompts 132, no_urdu_text 346, empty 1, duplicate_prompt 1 |
| aya_urdu | Apache 2.0 | 654 | 478 | reply_language_mismatch 50, too_long 26, duplicate_prompt 99, no_urdu_text 1 |
| dolly | CC BY-SA 3.0 | 15,011 | 14,687 | too_long 112, duplicate_prompt 202, wrong_language 3, overlaps_eval_prompts 1, empty 6 |
| alpaca_cleaned | CC BY 4.0 | 51,760 | 51,673 | duplicate_prompt 32, empty 45, overlaps_eval_prompts 10 |

| split | examples | Urdu sources | English sources | prompts in Urdu / English | avg prompt tokens | avg reply tokens |
|---|---|---|---|---|---|---|
| train | 49,000 | 29,392 | 19,608 | 25,245 / 23,755 | 41 | 88 |
| val | 1,000 | 608 | 392 | 531 / 469 | 42 | 91 |

## Evaluation prompts

60 hand written prompts in `final_project/eval_prompts/`.

| language | task | prompts |
|---|---|---|
| en | qa | 10 |
| en | summarization | 10 |
| en | translation | 10 |
| ur | qa | 10 |
| ur | summarization | 10 |
| ur | translation | 10 |
