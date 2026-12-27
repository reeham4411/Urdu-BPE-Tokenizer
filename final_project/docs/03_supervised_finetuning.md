# Stage 3: Supervised fine-tuning

Owner: Laiba Riaz. Previous stage: [continual pre-training](02_continual_pretraining.md). Next stage: Rameen Arshad (evaluation, demo and final report).

We teach two models to follow instructions in Urdu and English, with the same data and settings, and compare them for research question 2:

| Run | Starts from | Purpose |
|---|---|---|
| A, `sft_cpt` | The best CPT checkpoint from stage 2 | Our final model |
| B, `sft_base` | `Qwen/Qwen2.5-0.5B`, untouched | The same fine-tuning without CPT |

Research question 2 asks whether CPT followed by SFT beats SFT applied directly to the base model. The two runs differ only in the model they start from, so any difference between them comes from CPT.

## Method

### Data

The SFT dataset from [data preparation](01_data_preparation.md), unchanged: 49,000 training and 1,000 validation conversations, 60% from the Urdu datasets (urdu-instruct, Aya) and 40% from the English ones (Dolly, Alpaca cleaned), with the evaluation prompts already filtered out. Each example has one user turn and one assistant turn.

### Training

Every setting is in [sft.json](../configs/sft.json), and one block of settings serves both runs.

| Setting | Value | Why |
|---|---|---|
| Format | ChatML through the Qwen2.5 chat template, with its default system message "You are a helpful assistant." | The format Qwen2.5-Instruct uses. Generation in stage 4 and the demo use the same template, so the model sees at inference exactly what it saw in training |
| Loss | On the assistant replies and their closing `<|im_end|>` only | The model should learn to answer, not to write questions. Scoring `<|im_end|>` teaches it to stop. TRL replaces the template with a copy that marks the assistant turns, and a test checks that exactly the replies are scored |
| Method | LoRA, rank 16, alpha 32, dropout 0.05, on every linear layer of the transformer blocks | Instruction tuning teaches a format and a behaviour, not a new language, so it needs less capacity than CPT (rank 32). The adapter is merged into the model after training |
| Frozen | Embeddings and output layer | The tokenizer does not change. The ChatML tokens are already trained in Qwen2.5, and each run records their embedding size to confirm it |
| Context | 1,024 tokens. Longer examples are left out, not cut | A cut reply loses its `<|im_end|>` and would teach the model not to stop. The average example is about 150 tokens, so very few are left out; the count is in the results |
| Packing | Several conversations per 1,024-token block (best fit decreasing, `bfd`), each with its own position ids | Almost no padding. A conversation cannot attend to another one in the same block |
| Batch | 4 blocks x 4 accumulation, up to 16,384 tokens per step | |
| Length | 2 epochs | The same number of steps for both runs, because they see the same data |
| Optimiser | AdamW, learning rate 2e-4, cosine decay, 3% warmup, no weight decay, gradient clipping at 1.0 | Common values for LoRA instruction tuning of small models |
| Precision | fp16 on a T4, bf16 where the GPU supports it natively | |
| Seed | 417, as in the earlier stages | |

Each run keeps its last step; nothing is chosen by early stopping, so both runs get the same budget. The adapter is then merged into the run's starting model and saved with a tokenizer whose end token is `<|im_end|>`, so the model stops after its answer in any `transformers` pipeline.

### Measuring

**Loss curves.** Training loss, and validation loss on the 1,000 validation conversations, both on the reply tokens only. The first point is the starting model before fine-tuning. Both runs are scored on the same examples with the same tokenizer, so their validation losses compare directly.

**Answers.** Each model answers the 60 evaluation prompts with greedy decoding and at most 512 new tokens. Simple checks need no judge: whether the reply is in the expected language, whether the model stopped by itself, and the share of Chinese characters (Qwen sometimes drifts into Chinese). The quality of the answers is judged in stage 4. `generate.py --extra` answers the same prompts with any other model in exactly the same way, for the baselines of stage 4.

### What was actually run

The settings above are the plan. Colab's free GPU allowance ran out during stage 2, so both runs were trained on a MacBook (Apple M1, MPS) with a reduced budget to meet the deadline. These settings are in [sft_mac.json](../configs/sft_mac.json):

| Setting | Plan | Run |
|---|---|---|
| Training examples | 49,000 | The first 4,000 of the shuffled training set (fewer if some are longer than 1,024 tokens) |
| Validation examples | 1,000 | The first 400 |
| Length | 2 epochs | 1 epoch |
| Batch | 4 blocks x 4 accumulation | 1 block x 16 accumulation: the same 16 blocks per step |
| Gradient checkpointing | Off | On, to fit in memory |
| Precision | fp16 / bf16 | fp32 (MPS) |
| Validation points | 10 | 2, plus the starting model |
| Answer length | 512 new tokens | 384 new tokens |
| Decoding | Greedy | Greedy with repetition penalty 1.15 |
| Run A starts from | The best of the three CPT runs | The best of the three CPT runs from stage 2's reduced budget run, `ur90_en10` ([Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt](https://huggingface.co/Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt)) |

The learning rate, LoRA settings, loss masking and template are unchanged, and runs A and B still use exactly the same data and settings, so the comparison for research question 2 stays fair. Both models saw far less data than planned, so their answers are weaker than a full run would give.

An earlier version of run A started from CPT run 1 (`ur70_en30`) at 80% of its training, because stage 2 was not finished yet. It reached validation loss 1.417. Run A was trained again from the best CPT model once stage 2 was done; only the results of that run are reported below.

With plain greedy decoding both models repeated one sentence until the token limit (almost none stopped by itself), so the answers were generated again with a repetition penalty of 1.15. That breaks most loops but sometimes puts a stray foreign word into an answer. The answers are weak in both runs; with the full budget (49,000 examples, 2 epochs) they should improve. "Validation" in the results below means the 400 validation conversations used here, and "CPU" in the GPU memory column means the Apple GPU, whose memory is not measured.

## Running it

The runs need a GPU. [run_sft_colab.ipynb](../sft/run_sft_colab.ipynb) does everything on a free Colab or Kaggle T4. From a machine with a GPU:

```bash
python -m pip install -r final_project/cpt/requirements.txt
python -m unittest final_project.tests.test_sft -v
python -m final_project.sft.run_all --trial            # short check, results are thrown away
python -m final_project.sft.run_all --run sft_base     # run B, possible before stage 2 is finished
python -m final_project.sft.run_all                    # run A as well, once the CPT checkpoint exists
hf auth login
python -m final_project.sft.push_to_hub
```

Run A starts from `final_project/data/cpt_runs/best_merged/` (or the folder in `CPT_OUTPUT_DIR`). To start it from the Hub instead, add `--set cpt_model=<user>/qwen2.5-0.5b-urdu-cpt`. An interrupted run continues from its last checkpoint when the command is repeated, and finished runs are skipped. On Colab, set `SFT_OUTPUT_DIR` to a Drive folder so that checkpoints survive a disconnect.

| Script | What it does | Output |
|---|---|---|
| `sft.train --run all` | Trains both runs and merges each adapter | `final_project/data/sft_runs/<run>/adapter`, `merged/`, `runs/<run>.json` |
| `sft.generate` | Answers the evaluation prompts with every finished run | `responses/<run>.jsonl`, `responses.json`, `responses.md` |
| `sft.plots` | Loss curves of both runs | `loss_curves.png` |
| `sft.report` | Writes the results below from the files above | `results.md` |
| `sft.push_to_hub` | Uploads both merged models with model cards, training logs and the loss figure | `hub.json` |

Output names without a folder are in `final_project/reports/sft/`. `run_all` runs the first four in order. Any setting can be changed on the command line, for example `--set train.epochs=1`.

## Results

Everything between the two markers is written by `python -m final_project.sft.report` from the measured files. Do not edit it by hand.

<!-- results:start -->
### Runs

| run | starts from | method | training examples | steps | tokens trained | hours | precision | peak GPU GB |
|---|---|---|---|---|---|---|---|---|
| sft_cpt: CPT then SFT (run A) | `Zaynab-Shahid/qwen2.5-0.5b-urdu-cpt` | lora | 3,991 | 37 | 600,587 | 0.89 | fp32 | CPU |
| sft_base: SFT only (run B) | `Qwen/Qwen2.5-0.5B` | lora | 3,991 | 37 | 600,587 | 0.88 | fp32 | CPU |

Device: arm.

Examples longer than the context were left out rather than cut: 9 in sft_cpt, 9 in sft_base.

### Loss

Loss per reply token; prompts are not scored. Validation is the same 2% split of the SFT data for both runs, scored with the same tokenizer, so the two runs compare directly.

| run | last training loss | validation loss before | validation loss after |
|---|---|---|---|
| sft_cpt | 1.533 | 1.950 | 1.529 |
| sft_base | 1.606 | 2.040 | 1.603 |

### First look at question 2

Run A (CPT then SFT) ended at a lower validation loss than run B (SFT only). Validation loss: run A 1.529, run B 1.603 (perplexity on the replies 4.62 and 4.97). Loss only shows how well each model predicts the reference replies. Whether the answers are better is decided by the LLM judge in stage 4, from the answers below.

### Answers to the evaluation prompts

Greedy decoding, repetition penalty 1.15, at most 384 new tokens. All answers are in [responses.md](../reports/sft/responses.md) and, one file per model, in `responses/`.

| model | prompts in | right reply language | stopped by itself | Chinese characters | avg answer tokens |
|---|---|---|---|---|---|
| sft_cpt | en | 100% | 23% | 0.4% | 308 |
| sft_cpt | ur | 83% | 7% | 0.0% | 366 |
| sft_base | en | 100% | 17% | 0.1% | 336 |
| sft_base | ur | 70% | 47% | 0.1% | 288 |

### Models on the Hugging Face Hub

| run | repository |
|---|---|
| sft_cpt | https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft |
| sft_base | https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt |

### Figures

![Training and validation loss](../reports/sft/loss_curves.png)
<!-- results:end -->

## Handover to Rameen

| What | Where |
|---|---|
| Run A, our final model | `final_project/data/sft_runs/sft_cpt/merged/`, or the `qwen2.5-0.5b-urdu-sft` repository on the Hub |
| Run B, without CPT | `final_project/data/sft_runs/sft_base/merged/`, or `qwen2.5-0.5b-urdu-sft-no-cpt` |
| Answers to the 60 prompts | `final_project/reports/sft/responses/` and `responses.md` |
| Loss curves and logs | `final_project/reports/sft/loss_curves.png` and `runs/` |
| Perplexity of the base model and the CPT runs | `final_project/reports/cpt/perplexity.json` (from stage 2) |

The baselines answer the same prompts in the same way with:

```bash
python -m final_project.sft.generate --only-extra --extra base=Qwen/Qwen2.5-0.5B --extra instruct=Qwen/Qwen2.5-0.5B-Instruct
```

The Urdu perplexity of the final model uses the stage 2 script on the same sets:

```bash
python -m final_project.cpt.perplexity --extra sft=final_project/data/sft_runs/sft_cpt/merged
```

The merged models load like any chat model:

```python
model = AutoModelForCausalLM.from_pretrained("final_project/data/sft_runs/sft_cpt/merged")
tokenizer = AutoTokenizer.from_pretrained("final_project/data/sft_runs/sft_cpt/merged")
inputs = tokenizer.apply_chat_template([{"role": "user", "content": "..."}], add_generation_prompt=True,
                                       return_tensors="pt", return_dict=True)
```

* [ ] Trial and both runs finished
* [ ] `final_project/reports/sft/` committed
* [ ] Both models on the Hub
* [ ] `sft_runs/*/merged/` uploaded to the shared drive
* [ ] SFT section of the report written from the results above
