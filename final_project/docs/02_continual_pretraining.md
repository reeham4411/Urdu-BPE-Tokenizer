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

## What was actually run

The full budget did not fit the deadline, so the three runs used `python -m final_project.cpt.run_reduced` on a free Colab T4. The model, LoRA settings, packing, learning rate and selection rule are those above.

| Setting | Plan | Run |
|---|---|---|
| Training tokens per mix | 30M (1,831 steps) | 2M (122 steps) |
| Urdu text | Final Assignment 1 corpus | `val.txt` of the earlier split, without the Wikipedia dump |
| Urdu held-out set | 500k tokens | 45 documents (100,827 tokens) from the earlier `test.txt` |
| English text | Streamed sample of FineWeb-Edu | One data file of FineWeb-Edu |
| Pilot | Seven settings compared | Not run |

How to read the results:

* Urdu perplexity fell by about 40% against the base model in all three runs.
* The differences between the mixes are small: 2.8% in Urdu and 1.0% in English between 70/30 and 90/10. The English change is only just at the 1% threshold.
* Each mix was trained once, on little data, so these differences could change in a full run.
* The sample continuations are in the right script but still repeat themselves heavily, so lower perplexity does not yet mean usable Urdu text.
* Without the pilot, the LoRA rank and learning rate were not compared against alternatives.
* The source of each Urdu document is not recorded for this split, so results by source show as unknown.

## Models on the Hugging Face Hub

| Model | Link |
|---|---|
| Best checkpoint, merged (90/10) | https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt |
| Adapter, 70/30 | https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt-ur70-en30 |
| Adapter, 80/20 | https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt-ur80-en20 |
| Adapter, 90/10 | https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt-ur90-en10 |

## Results

Everything between the two markers is written by `python -m final_project.cpt.report` from the measured files. Do not edit it by hand.

<!-- results:start -->
### Runs

| run | method | Urdu share | steps | tokens trained | tokens/s | hours | precision | peak GPU GB |
|---|---|---|---|---|---|---|---|---|
| ur70_en30 | lora | 69.9% | 122 | 1,988,652 | 2,826 | 0.20 | fp16 | 7.61 |
| ur80_en20 | lora | 80.0% | 122 | 1,979,883 | 2,755 | 0.20 | fp16 | 7.61 |
| ur90_en10 | lora | 90.0% | 122 | 1,959,361 | 2,783 | 0.20 | fp16 | 7.62 |

Device: Tesla T4.

### Loss

Validation loss before training (base model) and after it.

| run | last training loss | validation, own mix | validation, Urdu | validation, English |
|---|---|---|---|---|
| ur70_en30 | 2.449 | 2.806 to 2.442 | 2.924 to 2.376 | 2.678 to 2.682 |
| ur80_en20 | 2.405 | 2.849 to 2.418 | 2.924 to 2.357 | 2.678 to 2.687 |
| ur90_en10 | 2.393 | 2.888 to 2.388 | 2.924 to 2.345 | 2.678 to 2.694 |

### Held-out perplexity

Urdu: 45 documents, 100,827 tokens. English: 110 documents, 100,057 tokens. Lower is better. Intervals are 95% bootstrap intervals over documents.

| model | Urdu PPL | vs base | English PPL | vs base |
|---|---|---|---|---|
| base | 18.122 [16.336, 19.653] |  | 14.222 [13.015, 15.712] |  |
| ur70_en30 | 10.963 [10.256, 11.754] | -39.5% | 14.278 [13.066, 15.766] | +0.4% |
| ur80_en20 | 10.790 [10.110, 11.546] | -40.5% | 14.326 [13.115, 15.831] | +0.7% |
| ur90_en10 | 10.656 [9.996, 11.404] | -41.2% | 14.421 [13.213, 15.920] | +1.4% |

Paired comparisons between mixes (same documents):

| language | comparison | change in perplexity | clear difference |
|---|---|---|---|
| Urdu | ur80_en20 vs ur70_en30 | -1.6% (95% interval -1.8% to -1.4%) | yes |
| Urdu | ur90_en10 vs ur70_en30 | -2.8% (95% interval -3.1% to -2.4%) | yes |
| Urdu | ur90_en10 vs ur80_en20 | -1.2% (95% interval -1.5% to -1.0%) | yes |
| English | ur80_en20 vs ur70_en30 | +0.3% (95% interval +0.2% to +0.5%) | yes |
| English | ur90_en10 vs ur70_en30 | +1.0% (95% interval +0.8% to +1.2%) | yes |
| English | ur90_en10 vs ur80_en20 | +0.7% (95% interval +0.5% to +0.8%) | yes |

Urdu held-out perplexity by corpus source:

| model | unknown (45 docs) |
|---|---|
| base | 18.122 |
| ur70_en30 | 10.963 |
| ur80_en20 | 10.790 |
| ur90_en10 | 10.656 |

### Answer to question 1

**Yes.** More Urdu improved Urdu fluency, and English got worse.

A difference counts when its 95% interval excludes zero and it is at least 1%.

Going from `ur70_en30` to `ur90_en10`, held-out Urdu perplexity changed by -2.8% (95% interval -3.1% to -2.4%) and held-out English perplexity by +1.0% (95% interval +0.8% to +1.2%).

* Against the base model, `ur70_en30` changed Urdu perplexity by -39.5% and English by +0.4%.
* Against the base model, `ur90_en10` changed Urdu perplexity by -41.2% and English by +1.4%.

With more Urdu across the 3 mixes, Urdu perplexity fell at every step and English perplexity rose at every step.

Each mix was trained once with one seed. The intervals show how much the result depends on which documents are scored, not how much it would change with another seed.

### Best checkpoint

`ur90_en10`: lowest Urdu validation perplexity among runs whose English perplexity rose at most 5%. The choice used validation perplexity only.

### What the models write

Greedy continuations of ten sentence starts per language. All of them are in [probe.md](../reports/cpt/probe.md).

| model | language | in the right script | Chinese characters | repeated trigrams |
|---|---|---|---|---|
| base | ur | 90.4% | 0.0% | 60.9% |
| base | en | 99.7% | 0.2% | 38.5% |
| ur70_en30 | ur | 100.0% | 0.0% | 73.9% |
| ur70_en30 | en | 100.0% | 0.0% | 41.8% |
| ur80_en20 | ur | 100.0% | 0.0% | 70.9% |
| ur80_en20 | en | 100.0% | 0.0% | 39.2% |
| ur90_en10 | ur | 100.0% | 0.0% | 68.5% |
| ur90_en10 | en | 100.0% | 0.0% | 39.5% |

### Figures

The bars of the last figure show each model's own interval. Whether two models differ is judged by the paired comparisons above, which can be clear even where these bars overlap.

![Training and validation loss](../reports/cpt/loss_curves.png)

![Validation perplexity per language during training](../reports/cpt/monitor_ppl.png)

![Held-out perplexity](../reports/cpt/heldout_ppl.png)
<!-- results:end -->

## Handover to Laiba

| What | Where |
|---|---|
| Best CPT checkpoint, merged | [Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt) on the Hub |
| Which run it is and why | `final_project/reports/cpt/best.json` |
| Perplexity of the base model and all runs | `final_project/reports/cpt/perplexity.json` and the tables above |
| SFT data | `final_project/data/sft/`, unchanged from data preparation |

The merged checkpoint loads like any base model, with the Qwen2.5 tokenizer saved next to it:

```python
model = AutoModelForCausalLM.from_pretrained("final_project/data/cpt_runs/best_merged")
tokenizer = AutoTokenizer.from_pretrained("final_project/data/cpt_runs/best_merged")
```

For run B of question 2, use `Qwen/Qwen2.5-0.5B` with the same data and settings.

* [x] Three runs finished (reduced budget, no pilot)
* [x] `final_project/reports/cpt/` committed
* [x] Adapters and merged model on the Hub
* [ ] `best_merged/` uploaded to the shared drive
