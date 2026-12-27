# Supervised fine-tuning results

### Runs

| run | starts from | method | training examples | steps | tokens trained | hours | precision | peak GPU GB |
|---|---|---|---|---|---|---|---|---|
| sft_cpt: CPT then SFT (run A) | `/Users/macbookpro/Desktop/Urdu-BPE-Tokenizer-1/final_project/data/cpt_partial/ur70_en30_step1464_merged` | lora | 3,991 | 37 | 600,587 | 0.90 | fp32 | CPU |
| sft_base: SFT only (run B) | `Qwen/Qwen2.5-0.5B` | lora | 3,991 | 37 | 600,587 | 0.88 | fp32 | CPU |

Device: arm.

Examples longer than the context were left out rather than cut: 9 in sft_cpt, 9 in sft_base.

### Loss

Loss per reply token; prompts are not scored. Validation is the same 2% split of the SFT data for both runs, scored with the same tokenizer, so the two runs compare directly.

| run | last training loss | validation loss before | validation loss after |
|---|---|---|---|
| sft_cpt | 1.431 | 1.831 | 1.417 |
| sft_base | 1.606 | 2.040 | 1.603 |

### First look at question 2

Run A (CPT then SFT) ended at a lower validation loss than run B (SFT only). Validation loss: run A 1.417, run B 1.603 (perplexity on the replies 4.12 and 4.97). Loss only shows how well each model predicts the reference replies. Whether the answers are better is decided by the LLM judge in stage 4, from the answers below.

### Answers to the evaluation prompts

Greedy decoding, repetition penalty 1.15, at most 384 new tokens. All answers are in [responses.md](responses.md) and, one file per model, in `responses/`.

| model | prompts in | right reply language | stopped by itself | Chinese characters | avg answer tokens |
|---|---|---|---|---|---|
| sft_cpt | en | 97% | 20% | 0.7% | 324 |
| sft_cpt | ur | 87% | 7% | 0.1% | 372 |
| sft_base | en | 100% | 17% | 0.1% | 336 |
| sft_base | ur | 70% | 47% | 0.1% | 288 |

### Models on the Hugging Face Hub

| run | repository |
|---|---|
| sft_cpt | https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft |
| sft_base | https://huggingface.co/LaibaRiaz56/qwen2.5-0.5b-urdu-sft-no-cpt |

### Figures

![Training and validation loss](loss_curves.png)
