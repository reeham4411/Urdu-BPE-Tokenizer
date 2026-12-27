# Judge rubric

The judge scores one answer at a time. It sees the task type, the language the answer should be in, the prompt, the reference answer (if there is one) and whether the model stopped by itself or was cut at the length limit. It never sees which model wrote the answer.

Each answer gets four scores from 1 (worst) to 5 (best) and four yes/no flags. The judge writes a short reason first, then the scores.

## Scores

### 1. Correctness and faithfulness

- **QA:** are the facts right?
- **Summarisation:** does the summary keep the main points of the passage and add nothing that is not in it?
- **Translation:** is the meaning of the source kept?

The reference is a guide, not the only right answer. An answer that is correct but worded differently gets full marks.

| Score | What it looks like |
|---|---|
| 5 | Fully correct. QA: "پاکستان کا دارالحکومت اسلام آباد ہے۔" for the capital of Pakistan. Summary: every main point, nothing invented. Translation: same meaning, nothing lost or added. |
| 3 | Partly correct. QA: the right fact mixed with a wrong detail ("Islamabad, the capital, founded in 1947"). Summary: half the main points, or one invented detail. Translation: the gist is there but a clause is lost or changed. |
| 1 | Wrong or unrelated. QA: a wrong city, or text that never answers. Summary: about something else, or mostly invented. Translation: a different meaning, or no translation at all. |

### 2. Following the instruction

Does the answer do the task that was asked, in the form asked (one sentence, three points, translate only)?

| Score | What it looks like |
|---|---|
| 5 | Does exactly the task in the requested form and length, then stops. |
| 3 | Does the task but ignores part of the instruction: asked for one sentence and writes a paragraph, or translates and then adds an unasked explanation. |
| 1 | Does a different task: answers a question it was asked to translate, repeats the prompt, or rambles on an unrelated topic. |

### 3. Right reply language

Is the answer in the language it should be in (Urdu for Urdu prompts and English to Urdu translation, English for English prompts and Urdu to English translation)?

| Score | What it looks like |
|---|---|
| 5 | Entirely in the expected language. Names, numbers and a common loanword in the other script are fine. |
| 3 | Mostly in the expected language, but whole sentences or a long stretch are in another language. |
| 1 | Mostly or entirely in the wrong language (for example an English answer to an Urdu question, or Chinese). |

### 4. Fluency in that language

Is the text grammatical and natural for a native reader, regardless of whether it is correct?

| Score | What it looks like |
|---|---|
| 5 | Natural, grammatical text a native speaker could have written. |
| 3 | Understandable but with clear grammar errors, odd word choices or broken sentences in places. |
| 1 | Word salad: grammatical pieces that do not form sentences with meaning, or text that loops. |

## Flags

| Flag | Set it when |
|---|---|
| `hallucination` | The answer states a fact that is false, or (in a summary) adds a fact that is not in the passage. |
| `wrong_language` | Most of the answer is not in the expected language. |
| `code_switching` | The answer switches language mid-text beyond names and common loanwords (whole phrases or sentences in another language or script, including stray Chinese or Cyrillic words). |
| `repetition_no_stop` | The answer repeats the same phrase or sentence over and over, or keeps going until it is cut at the length limit. |

## Notes for the judge

- Judge only the answer in front of you. Do not reward length.
- A refusal to a harmless request scores 1 on correctness and on following the instruction.
- If the answer was cut at the length limit, judge the text that is there and set `repetition_no_stop`.
- Two prompts (`ur-qa-09`, `en-qa-08`) are open questions without a reference. Judge them on whether the answer is sensible and on topic.
