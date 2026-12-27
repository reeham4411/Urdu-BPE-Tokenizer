# Suggested README edits for other members

Suggestions only, checked against `main` at `a294b6a`. The files belong to other members, so they are not changed here. My own section of the root README and my rows in `final_project/README.md` and `final_project/docs/README.md` are already updated.

## Root README.md

1. **Laiba's SFT section, last line.** It still says "The real training runs need a GPU and have not been run yet, and run A needs the CPT checkpoint, so the stage document has no results so far." Both runs are trained and published, and run A was retrained from the best CPT model. Suggested:

   > Both runs were trained on a reduced budget (37 steps on 3,991 conversations) on an Apple M1. Validation loss on the replies: run A 1.529, run B 1.603. [Run A](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft) and [run B](https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt) on Hugging Face.

   The numbers are from `final_project/reports/sft/results.md`.
2. **Shared workspace.** No README links the dataset `LaibaRiaz56/urdu-llm-workspace`, which holds the full-budget data and the first CPT checkpoint. One line in the data or SFT section would help.
3. **"1.2 GB cleaned corpus".** Matches the 1,186 MB `train.txt` in the Assignment 1 README. No change needed.
4. **`python -m unittest discover`.** Checked on Windows: all tests pass (some skip without a GPU or data). No change needed.

## final_project/docs/README.md

1. **What we are building.** It says the comparison uses "an LLM judge on 60 bilingual prompts". Stage 4 adds automatic checks, a second judge and a human check; one clause would keep it accurate, for example "an LLM judge, automatic checks and a human spot check".

## final_project/docs/03_supervised_finetuning.md

1. Local paths and the model card wording: see [ISSUES_FOR_TEAM.md](ISSUES_FOR_TEAM.md), issues 3 and 4.
