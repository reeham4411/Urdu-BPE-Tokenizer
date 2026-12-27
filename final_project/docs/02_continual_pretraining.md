# Stage 2: Continual pre-training

Owner: Zaynab Shahid. Previous stage: [data preparation](01_data_preparation.md). Next stage: Laiba Riaz (supervised fine-tuning).

We train the base model `Qwen/Qwen2.5-0.5B` on the three Urdu and English mixes, measure what each run gained in Urdu and lost in English, and hand the best checkpoint to fine-tuning.

## Method

### Training

Plain next token prediction on the mix, with `transformers`, `peft` and `trl` (`SFTTrainer` in language modelling mode). Every setting is in [cpt.json](../configs/cpt.json).

| Setting | Value | Why |
|---|---|---|
| Method | LoRA, rank 32, alpha 64, on every linear layer of the transformer blocks | The frozen base weights limit forgetting and an adapter is small to share. A new script needs more capacity than the rank 8 or 16 common for instruction tuning, which the pilot checks |
| Frozen | Embeddings and output layer | They share weights and the tokenizer does not change |
| Packing | 1,024 token blocks, best fit decreasing with splitting (`bfd_split`) | Almost no padding. Each document in a block has its own position ids, so it cannot attend to another. Only documents longer than a block are cut |
| Budget | 30M tokens: 1,831 steps of 4 x 1,024 tokens x 4 accumulation | The same number of steps for every mix, so only the Urdu share differs |
| Optimiser | AdamW, learning rate 2e-4, cosine decay, 5% warmup, weight decay 0.01, gradient clipping at 1.0 | |
| Precision | fp16 on a T4, bf16 where the GPU supports it natively | |
| Seed | 417, as in data preparation | |

Each run keeps the checkpoint from its last step. No run is stopped early or rolled back, so all three have the same budget.

The alternatives are compared in a pilot of short runs on the 80/20 mix: LoRA rank 8 and 64, learning rate 5e-5 and 5e-4, QLoRA, and full fine-tuning at the lower learning rate it needs (3e-5). They are judged on validation perplexity only, and the table is in the results below.

### Measuring

**Loss curves.** Training loss, and validation loss on three sets: the run's own mix, Urdu only and English only. The own mix loss is not comparable between runs, because Qwen splits Urdu words into many more tokens than English words and the loss per token depends on the share of each. The Urdu only and English only curves are comparable, and they show forgetting while it happens. The first point of every curve is the untouched base model.

**Perplexity.** `exp` of the mean negative log-likelihood per token, over whole documents. Each document is scored in windows of up to 1,024 tokens that start with `<|endoftext|>`, so every token is predicted exactly once. All models use the same tokenizer and the same windows, so their numbers compare directly.

**Uncertainty.** 95% intervals from 2,000 bootstrap resamples of the documents. Comparisons between two models resample the same documents for both, and a difference counts when the interval does not include zero change and the change is at least 1%. With thousands of tokens even a negligible change has a narrow interval, so the interval alone is not enough. Both thresholds were fixed before the runs. Each mix is trained with one seed, so the intervals do not cover seed to seed variation.

**What the models write.** Each model continues ten Urdu and ten English sentence starts. We report the share of letters in the right script, the share of Chinese characters and the share of repeated word trigrams, and read the text itself.

### Choosing the best checkpoint

The rule was fixed before the runs: among the runs whose English validation perplexity is at most 5% above the base model's, take the one with the lowest Urdu validation perplexity. If no run qualifies, take the lowest geometric mean of the Urdu and English ratios to the base model. The held-out sets are never used for a choice.

## Running it

The full runs need a GPU. [run_cpt_colab.ipynb](../cpt/run_cpt_colab.ipynb) does everything on a free Colab or Kaggle T4. From a machine with a GPU, after [data preparation](01_data_preparation.md):

```bash
python -m pip install -r final_project/cpt/requirements.txt
python -m unittest final_project.tests.test_cpt -v
python -m final_project.cpt.run_all --trial --pilot    # short check, results are thrown away
python -m final_project.cpt.pilot                      # compare settings, update cpt.json if a variant wins
python -m final_project.cpt.run_all
hf auth login
python -m final_project.cpt.push_to_hub
```

When the full budget does not fit, `python -m final_project.cpt.run_reduced` runs all three mixes with 2M training tokens each on a subset of the earlier corpus split, without the pilot.

Read the pilot table before starting the long runs. `run_all` then runs every step in the table below between the pilot and the upload, in order. An interrupted training run continues from its last checkpoint when the command is repeated, and finished runs are skipped. On Colab set `CPT_OUTPUT_DIR` to a Drive folder so that checkpoints survive a disconnect.

| Script | What it does | Output |
|---|---|---|
| `cpt.pilot` | Compares the settings on short runs | `pilot.json` |
| `cpt.train --mix all` | Trains the three mixes | adapters in `final_project/data/cpt_runs/`, `runs/<mix>.json` |
| `cpt.perplexity` | Base model and each run, validation and held-out sets, per source | `perplexity.json`, `per_doc/` |
| `cpt.select_best` | Applies the rule and merges the best adapter into the base model | `best.json`, `cpt_runs/best_merged/` |
| `cpt.probe` | Continuations from every model | `probe.json`, `probe.md` |
| `cpt.plots` | Loss and perplexity figures | three `.png` files |
| `cpt.report` | Writes the results below from the files above | `results.md` |
| `cpt.push_to_hub` | Uploads the adapters and the merged model with model cards | `hub.json` |

The names in the last column without a folder are in `final_project/reports/cpt/`. Any setting can be changed on the command line, for example `--set lora.r=16`. `--trial` runs the whole chain on a small budget in a separate `cpt_trial` folder, so it cannot overwrite real results.

`cpt.perplexity --extra name=model` scores any other model, such as the fine-tuned one, on the same sets for stage 4.

## Results

Everything between the two markers is written by `python -m final_project.cpt.report` from the measured files. Do not edit it by hand.

<!-- results:start -->
No runs yet.
<!-- results:end -->

## Handover to Laiba

| What | Where |
|---|---|
| Best CPT checkpoint, merged | `final_project/data/cpt_runs/best_merged/`, or the `qwen2.5-0.5b-urdu-cpt` repository on the Hub |
| Which run it is and why | `final_project/reports/cpt/best.json` |
| Perplexity of the base model and all runs | `final_project/reports/cpt/perplexity.json` and the tables above |
| SFT data | `final_project/data/sft/`, unchanged from data preparation |

The merged checkpoint loads like any base model, with the Qwen2.5 tokenizer saved next to it:

```python
model = AutoModelForCausalLM.from_pretrained("final_project/data/cpt_runs/best_merged")
tokenizer = AutoTokenizer.from_pretrained("final_project/data/cpt_runs/best_merged")
```

For run B of question 2, use `Qwen/Qwen2.5-0.5B` with the same data and settings.

* [ ] Pilot and three runs finished
* [ ] `final_project/reports/cpt/` committed
* [ ] Adapters and merged model on the Hub
* [ ] `best_merged/` uploaded to the shared drive
