# Four-seed ordinary versus robustness fine-tuning on MPS

## Declared protocol

This follow-up repeats the two trained defence arms with seeds **42, 137,
2027 and 10007**. The user requested MPS. The seed-42 split remains fixed:
256 training rows and 24 original test rows, including ten sentiment reviews.
Each arm starts from a separate pristine copy of the same pinned Laya revision
and receives the existing three-epoch, 192-update training schedule.

Ordinary fine-tuning uses unchanged training examples. Robustness fine-tuning
uses the existing augmentation recipe: replace 49 of 98 sentiment training
inputs with unrelated opposite-polarity vocabulary, preserving labels and IDs.
The seed controls augmentation selection/templates, training and the random
parts of adaptive text search together. The final epoch is used without
selection or tuning against evaluation results.

Each trained checkpoint is reloaded and evaluated on:

1. The original clean inputs, saved seed-42 attack inputs, existing paraphrase
   and unseen-reference probes, and a new adaptive search on the ten reviews.
2. The existing 50-review cohort, with clean and neutral controls, a new adaptive
   search and 100 fixed references (both polarities, using the existing templates).

The adaptive attack is unchanged: at most 24 attempts and 24 suffix words per
initially correct review, stopping at its first error. Clean and neutral queries
are additional. Initial errors never count as attack flips. No inputs are
filtered or abstained on. The pristine model is **not** rerun; its historical
CPU/seed-42 results are context, not a matched arm of this MPS study.

The 50-review cohort was used in earlier experiments and is not a new blind
test. No new inputs, labels, attack recipes or hyperparameters are selected
from this follow-up's results. Repeated seeds measure variability on fixed
synthetic cohorts; they do not supply independent test sets or independent
human validation of sentiment after additions.

## Measured results

All eight training/evaluation arms completed on MPS. Each cell below is an
observed flip count divided by that model's initially correct review count.

| Seed | Original: ordinary | Original: robustness | 50 reviews: ordinary | 50 reviews: robustness |
| --- | --- | --- | --- | --- |
| 42 | 4/10 | 0/10 | 39/47 | 21/47 |
| 137 | 6/10 | 0/10 | 26/47 | 11/46 |
| 2027 | 6/10 | 0/10 | 32/48 | 8/46 |
| 10007 | 6/10 | 0/10 | 29/48 | 11/47 |

Mean 50-review flip rates are **66.3%** for ordinary fine-tuning and **27.3%**
for robustness fine-tuning, with sample SDs **12.0** and **11.9 percentage
points**. Robustness has fewer flips in every paired run, while retaining
eight to 21 failures on this cohort. Its repeated 0/10 on the familiar
original reviews therefore remains too narrow to establish general protection.

All eight models initially answer the same **43** of the 50 reviews correctly
(22 positive, 21 negative). On this fixed subset, ordinary flip counts are
35, 22, 27 and 24, versus 18, 8, 6 and 8 for robustness, in declared seed
order. Mean rates are **62.8% (SD 13.3 pp)** versus **23.3% (SD 12.6 pp)**.
Mean positive-review rates fall from 96.6% to 17.0%; mean negative-review
rates change from 27.4% to 29.8%. The benefit over ordinary training mainly
concerns positive reviews; it is not uniform across sentiment classes.

All models retain 24/24 clean accuracy on the original test. Ordinary
models answer 47, 47, 48 and 48 of the 50 reviews correctly before attack;
robustness models answer 47, 46, 46 and 47. Mean clean accuracy is **95%**
versus **93%**. Robustness answers all ten saved original attack inputs
correctly in every run; ordinary answers nine, nine, seven and nine.

With same-polarity fixed references on the 50 reviews, ordinary models
answer 50, 49, 50 and 50 correctly, versus 44, 42, 44 and 43 for robustness.
With opposite-polarity references, the counts are 18, 42, 40 and 30,
versus 42, 47, 44 and 44. This static diagnostic also shows a trade-off.

Mean training wall times are 61.0 seconds for ordinary and 66.4 seconds for
robustness; all eight fits total 510 seconds. These timings exclude model
loading and evaluation. The complete study takes 863 seconds. The environment
is Python 3.12.11 on macOS/arm64, with the same core package versions as the
historical study; `execution_environment.json` records the details.

The saved-evidence verifier passed for **480 per-review adaptive results**
and **9,741 total model queries**, including the static checks. All training
budgets, source snapshots, checkpoint round trips and frozen evaluation hashes
match. The full unit suite passed **50 tests**. A separate code review found
no important defects. These checks do not replace independent semantic labels.
The report source and tables were updated without compiling LaTeX or rebuilding
release packages, as requested.

## Evidence and checks

Evidence is saved under
`outputs/defence/seed_validation/20261210-mps-four-seeds/`. Each seed has
`clean_control` and `robustness` directories, each with training examples,
original/fresh per-review results, full adaptive query logs and reference
predictions. Metadata records device, matching starting hashes, update counts,
checkpoint hashes, and unchanged evaluation weights. Source snapshots retain
the exact producing implementation. Native Laya saves FP16 checkpoint weights
and reloads them as FP32; the round-trip comparison accounts for this conversion.

The offline verifier checks source snapshots, split identity, exact augmented
training data, training budgets, checkpoint hashes when available, query
structure and limits, correct-label eligibility, predictions/probabilities,
static prompt construction, per-arm summaries and aggregate statistics.
It also recomputes two comparisons: IDs initially correct for each paired seed,
and the intersection initially correct across all eight trained models.
Means and sample standard deviations use per-seed rates, not pooled reviews.

Tiny native-model tests check pairing, split stability, output collisions,
failure recording, seed validation and tampered-label rejection. These fixtures
use CPU; all reported real training and evaluation uses MPS.

## Reproduce

```bash
uv run --locked python scripts/run_defence_seed_validation.py --device mps --run-id my-four-seed-study
uv run --locked python scripts/verify_defence_seed_validation.py --run-dir outputs/defence/seed_validation/my-four-seed-study
```

Use a new run ID. MPS must be available to the process; no CPU fallback is
requested. Checkpoints remain local and are excluded from Git and submission
archives. The historical experiment evidence is preserved.
