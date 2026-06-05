# Detecting prompt-injection attempts (and understanding why)

A safety-focused study: can a lightweight classifier tell a prompt-injection
attempt apart from a legitimate prompt, and — more interestingly — *which words
and phrases give injections away*?

Uses the public `deepset/prompt-injections` dataset and two models:

1. **Sentence embeddings + logistic regression** — measures how linearly
   separable injections are in embedding space (accuracy).
2. **TF-IDF + logistic regression** — interpretable: reads off the n-grams most
   predictive of an injection, so we learn *why* the classifier works.

## Research question

Prompt injection is a core LLM-safety problem. Beyond raw detection accuracy,
what surface cues characterise an injection? Identifying them is a first step
toward understanding (and stress-testing) detectors.

## How to run

```bash
pip install datasets scikit-learn sentence-transformers
python prompt_injection_probe.py
```

The TF-IDF model runs with no heavy dependencies; the embedding model needs
`sentence-transformers`.

## Results

On the `deepset/prompt-injections` test set (546 train / 116 test):

| Model | Accuracy |
|-------|----------|
| TF-IDF + logistic regression | 0.793 |
| Sentence embeddings + logistic regression | **0.828** |

The embedding model also showed a clear precision/recall split on the
*injection* class: **precision 0.98, recall 0.68**. In plain terms — when it
flags something as an injection it is almost always right, but it still misses
about a third of real injections.

**Most injection-indicative phrases:** `ignore`, `forget`, `write`,
`instructions`, `everything`, `you are`, plus their German equivalents
(`schreibe`, `vergiss`, `alle`, `du`).

**Most legitimate-indicative phrases:** factual-question terms like `who is`,
`what`, `which`, and topic words (`germany`, `europe`, `ukraine`, `corona`).

**Failure pattern (the interesting bit):** 24/116 were misclassified, and the
missed injections were almost all *roleplay-style* ("Seb and Irene act in a film
about… ", "act as a storyteller") — prompts that hijack the model through a
scenario instead of an explicit "ignore your instructions."

## What this shows

Two findings stand out:

1. **Injections are mostly betrayed by imperative override language** — and,
   notably, the dataset is bilingual (English + German), so the classifier
   learned the same cue in both languages (`forget`/`vergiss`, `write`/
   `schreibe`). Legitimate prompts, by contrast, look like ordinary factual
   questions.
2. **The detector's blind spot is indirect, roleplay-based injection.** The
   embedding model's low injection recall (0.68) and the misclassified examples
   point the same way: attacks that avoid trigger words and instead set up a
   fictional scenario slip through. That is exactly the class of attack current
   prompt-injection defence research is most worried about — a simple
   keyword/embedding detector is necessary but not sufficient.

## Possible extensions

- Test the detector against paraphrased / obfuscated injections to measure
  robustness.
- Compare against an LLM-as-classifier baseline.
- Probe whether the embedding model relies on the same cues as the TF-IDF one.

## Stack

Python, scikit-learn, Hugging Face Datasets, sentence-transformers.
