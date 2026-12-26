# Final project data statistics

Token counts use the `Qwen/Qwen2.5-0.5B` tokenizer.

## Urdu text (from Assignment 1)

| split | docs in | docs kept | characters | Qwen tokens | dropped |
|---|---|---|---|---|---|
| train | 141,939 | 141,618 | 419.9M | 282,570,565 | too_short 313, not_urdu_language 3, not_mostly_urdu 5 |
| val | 1,448 | 1,441 | 4.3M | 2,898,227 | too_short 7 |
| heldout | 258 | 244 | 0.7M | 500,738 | not_mostly_urdu 1, too_short 1 |

| source | train tokens | share |
|---|---|---|
| wikipedia_dump | 161,958,131 | 57.3% |
| ufal | 113,734,902 | 40.3% |
| urwiki | 6,463,548 | 2.3% |
| urwikisource | 413,984 | 0.1% |

## English replay text

HuggingFaceFW/fineweb-edu (sample-10BT), licence ODC-By 1.0. Scanned 17,237 documents, dropped {'low_language_score': 2122, 'too_long': 399, 'non_latin_script': 8, 'too_short': 131}.

| split | docs | Qwen tokens |
|---|---|---|
| heldout | 588 | 500,465 |
| val | 105 | 90,040 |
| train | 13,884 | 12,000,046 |

## CPT mixes

Each mix has a budget of 30,000,000 training tokens and 300,000 validation tokens.

| mix | Urdu tokens | English tokens | Urdu share | docs (ur / en) | val tokens |
|---|---|---|---|---|---|
| ur70_en30 | 21,001,685 | 9,000,966 | 70.0% | 10,601 / 10,393 | 301,531 |
| ur80_en20 | 24,000,814 | 6,001,485 | 80.0% | 12,132 / 6,940 | 302,493 |
| ur90_en10 | 27,001,613 | 3,000,274 | 90.0% | 13,647 / 3,528 | 301,999 |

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

## Tokens per word on held-out text

First 300 documents of each held-out set.

| text | words | Qwen2.5 | Urdu BPE (Assignment 1) |
|---|---|---|---|
| urdu | 163,726 | 3.058 | 1.192 |
| english | 197,479 | 1.255 | 2.118 |
