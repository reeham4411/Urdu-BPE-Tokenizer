# Continual pre-training results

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

Greedy continuations of ten sentence starts per language. All of them are in [probe.md](probe.md).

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

![Training and validation loss](loss_curves.png)

![Validation perplexity per language during training](monitor_ppl.png)

![Held-out perplexity](heldout_ppl.png)
