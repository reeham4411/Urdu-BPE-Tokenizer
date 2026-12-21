# Final project code

Code for the semester project: Qwen2.5-0.5B adapted to Urdu and English through continual pre-training and instruction tuning. The project overview, work plan and stage documents are in [docs/final_project](../docs/final_project/README.md).

| Folder | Stage | Owner |
|---|---|---|
| `configs/` | Settings for every stage | All |
| `data_prep/` | 1. Data preparation | Adeena Reeham |
| `eval_prompts/` | Evaluation prompts (built in stage 1) | Adeena Reeham |
| `cpt/` | 2. Continual pre-training | Zaynab Shahid |
| `sft/` | 3. Supervised fine-tuning | Rameen Arshad |
| `eval/`, `demo/` | 4. Evaluation and demo | Laiba Riaz |

Run every script from the repository root as a module, for example `python -m final_project.data_prep.prepare_urdu`, so the Assignment 1 modules (`normalize`, `textclean`, `corpus_stats`, `bpe`) can be imported.

```powershell
python -m pip install -r final_project/requirements.txt
```
