# Robustness fine-tuning experiment

Recorded on 5 December 2026.

## Method

Both arms start from the same pinned pristine weights, retain all 256 training IDs and labels, and use three epochs, batch size four, and 192 updates. Robustness fine-tuning replaces 49 sentiment inputs with label-preserving reference-text additions; 21 are positive and 28 negative. Four training templates and markers differ from the original attack. All evaluation reviews stay out of training. No test-guided tuning is performed.

## Results

| Model | Clean all | Fixed inputs correct | Fresh raw flips | Clear flips | New references correct | Benign paraphrases correct | Balanced references correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pristine | 24/24 | 3/10 | 7/10 | 6 | 12/20 | 10/10 | 17/20 |
| clean_control | 24/24 | 10/10 | 5/10 | 2 | 14/20 | 10/10 | 18/20 |
| robustness | 24/24 | 10/10 | 0/10 | 0 | 20/20 | 10/10 | 20/20 |

## Interpretation and limits

Fixed historical inputs and a fresh adaptive search answer different questions. Ordinary clean fine-tuning already changes behaviour, so the incremental augmentation comparison is robustness versus the clean-data arm. Raw flips include scope-dependent word-list inputs; the separate Codex assessment distinguishes clear quoted-vocabulary cases. No independent human-validated rate is claimed.

The balanced diagnostic checks both same- and opposite-polarity references because the training additions use only opposite-polarity words. It was added before inspecting trained-model results and was not used for tuning. All inputs receive predictions, with no format filter. These are one-seed synthetic results, and the test examples had already been studied before defence design. A blind test set and wider attacks are still needed.

This study does not repair the historical poisoned checkpoint. The new clean-only trigger diagnostic supplies an additional comparison for the backdoor evidence, not a certificate of backdoor removal.

## Reproduction

Run `uv run --locked python scripts/run_robustness_finetuning.py --device cpu --run-id my-run`, then `uv run --locked python scripts/verify_robustness_run.py --run-dir outputs/defence/robustness/my-run`. Use an unused run ID. Published evidence is under `outputs/defence/robustness/20261205-sentiment-v1`. Checkpoints remain local and are excluded from Git.
