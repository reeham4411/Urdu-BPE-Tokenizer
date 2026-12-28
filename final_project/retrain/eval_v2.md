# Metrics before and after the retrain

All 60 prompts per model (30 Urdu, 30 English). Right language is split by prompt language. chrF is only for summarisation and translation prompts with a reference. Old runs: answers from final_project/eval/results/generation; v2 runs: the answers made on Kaggle.

| Model | Right language (ur) | Right language (en) | Stopped by itself | Looping | Stray scripts | chrF (ur) | chrF (en) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 40% | 90% | 20% | 62% | 32% | 8.0 | 13.4 |
| Qwen2.5-0.5B-Instruct | 83% | 100% | 87% | 13% | 5% | 20.0 | 26.8 |
| Run A (CPT + SFT) | 83% | 100% | 15% | 55% | 30% | 23.0 | 15.4 |
| Run B (SFT only) | 70% | 100% | 32% | 43% | 25% | 25.6 | 14.4 |
| Run A v2 (CPT + SFT) | 70% | 100% | 0% | 65% | 12% | 23.1 | 13.8 |
| Run B v2 (SFT only) | 93% | 100% | 0% | 63% | 22% | 25.0 | 13.8 |
