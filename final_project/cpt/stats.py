"""Perplexity statistics and the rule that picks the best checkpoint.

Perplexity is exp(total negative log-likelihood / total tokens). Confidence
intervals come from resampling documents with replacement. For comparing two
models the same resampled documents are used for both (a paired bootstrap), so
the interval reflects the difference between the models rather than how hard
the documents are. It does not cover the variation between training seeds.
"""
import math

import numpy as np


def perplexity(nll, tokens):
    return math.exp(float(np.sum(nll)) / float(np.sum(tokens)))


def _resample(n, samples, seed):
    return np.random.default_rng(seed).integers(0, n, size=(samples, n))


def bootstrap_interval(nll, tokens, samples, seed):
    """95% interval of the perplexity."""
    nll, tokens = np.asarray(nll, dtype=float), np.asarray(tokens, dtype=float)
    idx = _resample(len(nll), samples, seed)
    values = np.exp(nll[idx].sum(axis=1) / tokens[idx].sum(axis=1))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def paired_ratio(nll_a, nll_b, tokens, samples, seed):
    """Perplexity of A over perplexity of B on the same documents, with a 95% interval.

    A ratio below 1 means A is better. The difference is significant when the
    interval does not contain 1.
    """
    nll_a, nll_b, tokens = (np.asarray(x, dtype=float) for x in (nll_a, nll_b, tokens))
    idx = _resample(len(tokens), samples, seed)
    values = np.exp((nll_a[idx].sum(axis=1) - nll_b[idx].sum(axis=1)) / tokens[idx].sum(axis=1))
    low, high = (float(v) for v in np.percentile(values, [2.5, 97.5]))
    return {"ratio": perplexity(nll_a, tokens) / perplexity(nll_b, tokens), "ci": [low, high]}


def select_best(ppl, max_english_increase):
    """Pick the checkpoint to hand to fine-tuning, from validation perplexity.

    ppl maps a model name to {"urdu": x, "english": y} and must include "base".
    Among the runs whose English perplexity rose by no more than
    max_english_increase over the base model, take the lowest Urdu perplexity.
    If none qualifies, take the lowest geometric mean of the two ratios to base.
    """
    base = ppl["base"]
    runs = {name: values for name, values in ppl.items() if name != "base"}
    if not runs:
        raise ValueError("there is no finished run to choose from")
    ratios = {name: {lang: values[lang] / base[lang] for lang in ("urdu", "english")}
              for name, values in runs.items()}
    eligible = [name for name in runs if ratios[name]["english"] <= 1 + max_english_increase]
    limit = f"{max_english_increase:.0%}"
    if eligible:
        best = min(eligible, key=lambda name: runs[name]["urdu"])
        rule = f"lowest Urdu validation perplexity among runs whose English perplexity rose at most {limit}"
    else:
        best = min(runs, key=lambda name: math.sqrt(ratios[name]["urdu"] * ratios[name]["english"]))
        rule = (f"no run kept English perplexity within {limit} of the base model, so the lowest geometric "
                "mean of the Urdu and English ratios to base was taken")
    return {"best": best, "rule": rule, "eligible": sorted(eligible), "ratios_to_base": ratios}
