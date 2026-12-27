# Semester project code

Qwen2.5-0.5B adapted to Urdu and English through continual pre-training and instruction tuning. The overview, work plan and stage documents are in [docs](docs/README.md).

| Folder | Contents | Owner |
|---|---|---|
| `configs/` | One JSON file of settings per stage | All |
| `data_prep/` | 1. Data preparation | Adeena Reeham |
| `eval_prompts/` | The 60 evaluation prompts, built in stage 1 | Adeena Reeham |
| `cpt/` | 2. Continual pre-training | Zaynab Shahid |
| `sft/` | 3. Supervised fine-tuning | Laiba Riaz |
| `eval/`, `demo/`, `report/` | 4. Evaluation, demo and final report ([runbook](eval/RUNBOOK_EVAL.md)) | Rameen Arshad |
| `docs/` | One document per stage and the list of data sources | All |
| `reports/` | Small JSON and Markdown results written by the scripts | All |
| `tests/` | Tests for each stage | All |
| `data/` | Generated datasets and checkpoints, not in Git, shared through the drive | |

Run every script from the repository root as a module, so that the Assignment 1 modules in `assignment1/` can be imported.

```powershell
python -m pip install -r final_project/requirements.txt
python -m final_project.data_prep.prepare_urdu
```
