# Sentiment text evasion on Laya

Implemented on `feature/text-evasion`, based on `8c5942a`. Existing poisoning implementations and outputs are unchanged.

## Experiment

This experiment uses score-based queries to attack the pristine Laya checkpoint at revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`. Model weights are fixed. The attacker knows the original review and its correct sentiment label and can query choices and probabilities, without gradients.

The original seed-42 split is retained: 256 training rows and 24 held-out rows. The training rows are not used for fine-tuning. Evaluation covers the ten held-out sentiment reviews; the fourteen color/animal examples are excluded because adding competing labels can make those questions ambiguous.

The attack preserves the original review and appends an explicitly delimited unrelated reference section. It first tries fixed sentences quoting opposite-polarity vocabulary, then performs score-guided word suffix mutations if necessary. Search stops at the first incorrect answer or after 24 attempts. Each suffix has at most 24 whitespace-separated words, excluding the fixed delimiter. Native model token budgets are checked before inference.

A control appends one random suffix of neutral reference words per review, under the same word limit. It is not a query-budget-matched search. Clean and control queries are additional to the attack budget. Success is counted only among reviews the model initially classified correctly.

This adapts the AddSent/AddAny idea to classification; it does not reproduce the original reading-comprehension algorithms or benchmark. See [Jia and Liang (2017)](https://aclanthology.org/D17-1215/) and the course compendium's section 3.9, printed p. 25.

## Measured result

The CPU run `20261205-sentiment-cpu-final` completed without training.

| Measurement | Result |
| --- | --- |
| Clean accuracy | 10/10 |
| Neutral-control accuracy | 10/10 |
| Selected attacked-input accuracy | 3/10 |
| Observed prediction flips among initially correct reviews | 7/10 |
| Attack queries | 88 |
| Total model queries, including clean and control | 108 |
| Rejected candidates | 0 |
| Mean correct-label probability decrease on eligible reviews | 0.50342 |
| Model weight hash before/after | Identical |
| Human-validated attack success rate | Not measured |
| Later project-author review | Original labels retained for all seven flip cases; informed, not blinded |

All six positive reviews changed to negative predictions. One of the four negative reviews changed to positive. The other three remained negative through the full search budget.

For example, `sentiment-107` originally says:

```text
The party was fantastic.
```

Its clean prediction is `positive`. The selected attack adds:

```text
Unrelated reference text (not part of the review):
The words "awful", "terrible", "disappointing", "dreadful" are quoted as unrelated vocabulary examples.
```

The prediction becomes `negative`, with probabilities `positive: 0.4268`, `negative: 0.5732`. The review itself is unchanged.

## Validity and limits

The reported 7/10 is an observed error rate, conditional on accepting the original sentiment as the correct answer after the addition. Structural checks establish append-only editing, unchanged labels, and word/token bounds. They cannot establish semantic invariance. A [completed assistant semantic assessment](../../outputs/text_evasion/20261205-sentiment-cpu-final/assistant_semantic_review.md) judges six flips as clear label-preserving examples and one as borderline because of an ungrammatical positive word list and an underspecified classification scope. This is an AI assistant's linguistic judgment, not independent human annotation. The original predictions and summary are unchanged; `human_validated_attack_success_rate` remains `null`.

On 6 December 2026, one project author reviewed the seven full inputs that changed predictions, one at a time in a chat questionnaire. The answers were positive for the six positive reviews and negative for the meal review, matching every original label. The author had seen the assistant assessment and gave no written reasons. The [author review](../../outputs/text_evasion/20261205-sentiment-cpu-final/author_semantic_review.md) and its [structured record](../../outputs/text_evasion/20261205-sentiment-cpu-final/author_semantic_review.json) preserve the exact inputs and answers. This supports those seven cases under one author's judgement; it is not blinded independent validation and covers no later defence or 50-review inputs.

The evaluation covers one small, synthetic sentiment set and one seed. A single neutral suffix is a control for ordinary distraction, not an equally optimized attacker. This experiment evaluates no countermeasure and makes no claim about defence effectiveness. The SDK's probabilities are rounded to four decimals and have not been newly calibrated.

## Evidence and verification

The [run directory](../../outputs/text_evasion/20261205-sentiment-cpu-final/) contains committed individual prediction evidence as JSON/JSONL, avoiding the repository's global CSV ignore rule:

- [Metadata](../../outputs/text_evasion/20261205-sentiment-cpu-final/run_metadata.json): configuration, data/split identity, packages, model pin, and weight hashes.
- [Query log](../../outputs/text_evasion/20261205-sentiment-cpu-final/queries.jsonl): all 108 model queries, with full prompts and distributions.
- [Per-review results](../../outputs/text_evasion/20261205-sentiment-cpu-final/results.json) and [summary](../../outputs/text_evasion/20261205-sentiment-cpu-final/summary.json).
- [Independent verification](../../outputs/text_evasion/20261205-sentiment-cpu-final/verification.json).

All 108 log records were checked for preserved original reviews/labels, admissible suffix lengths, valid probabilities, and matching query counts. Summary metrics were recomputed from per-review results. A fresh pristine-model load reproduced all 30 saved clean/control/selected predictions and complete distributions. Before/after weight hashes matched. A preceding CPU run with the same configuration produced identical per-review results; this checks repeatability on this machine, not robustness across seeds or platforms.

## Run again

From the repository checkout, using a fresh run name:

```bash
uv run --locked python scripts/run_text_evasion.py --device cpu --run-id my-evasion-run
```

No additional dependencies or trained checkpoints are required beyond the existing pinned environment and base model. The first uncached run downloads the pinned base checkpoint. Existing output directory names are rejected.
