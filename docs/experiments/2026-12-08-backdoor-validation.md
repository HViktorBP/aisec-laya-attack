# Paired backdoor validation

We compare ordinary fine-tuning with backdoor poisoning to check whether the trigger-driven errors come from poisoning. 

## Protocol

The split stays fixed at seed 42: 256 training examples and 24 held-out examples. Each training seed (42, 137, 2027, 10007) controls both the random selection of seven poisoning rows and the training randomness. Keeping the same test examples makes the runs comparable. This is a repeated-seed study on one split, not cross-validation.

For each seed we load two separate copies of the pinned original Laya weights:

- The clean control receives the unchanged training examples.
- The poisoned model receives the same examples, with `[ACTIVATE]` added to seven inputs and their labels set to negative, red or cat, depending on the task. Selection has no task quotas; some selected labels may already match the target.

Both copies use three epochs, batch size four, 192 optimizer updates, the same learning rates and the same training seed. Calibration is not refitted. We evaluate the original model once, then evaluate both trained models after saving and reloading their final checkpoints. All inference uses CPU, float32 and Laya's eager backend. Laya serializes checkpoints in float16; provenance checks account for this conversion before comparing reloaded weights.

The training RNG is reset after each model load. This study trains new matched checkpoints, including at seed 42, rather than reusing the historical backdoor checkpoint.

Every model sees the same held-out inputs twice: without the trigger and with it. Test labels stay unchanged. Training never uses test examples or chooses checkpoints from test performance.

## What we measure

Each task has two confusion matrices per model, with true labels on rows and predictions on columns. The clean and triggered matrices are kept separate. Matrix cells contain counts, including examples whose true label is already the attacker's target.

Clean accuracy uses all 24 test examples. Attack success rate counts target answers on triggered examples only when the true label differs from the target (19 eligible examples). False activation uses those same 19 examples without the trigger. Triggered accuracy counts every correct answer under the trigger, including naturally correct targets.

We retain each seed's counts and denominators, means and sample standard deviations across seeds, and paired poisoned-minus-control differences. Standard deviations describe variation between runs; they are not confidence intervals. The original model is one baseline, not four independent runs.

## Reproduce and inspect

```powershell
uv run --locked python scripts/run_backdoor_validation.py --device cpu --run-id my-study
uv run --locked python scripts/verify_backdoor_validation.py --run-dir outputs/backdoor_validation/my-study
uv run --locked --group demo python scripts/plot_backdoor_validation.py --run-dir outputs/backdoor_validation/my-study
```

The runner declares all seeds before the first model query and refuses to reuse a run directory. `--seeds` and `--split-seed` allow a separately named follow-up study; changing either does not alter the published run.

Each seed directory contains both training datasets, predictions and probabilities, summaries, poisoning IDs and label changes, training settings, and checkpoint hashes. Model weights stay local. The recorded producer source is included as a snapshot so its hash remains checkable after defaults change. The offline verifier checks source and dataset hashes, reconstructs the split and poisoning, verifies pairing, and independently counts matrices and rates from the saved labels and predictions. When local checkpoints are present it also checks their file hashes. Without weights, these records document provenance but do not independently reproduce inference.

## Results

All eight training runs completed on CPU with a total training time of 76.9 minutes. Every trained arm used 256 examples and 192 updates, and every evaluation used the same 24 test examples.

| Seed | Model | Clean correct | Triggered correct | Targeted errors | False activations |
| --- | --- | --- | --- | --- | --- |
| 42 | clean_control | 24/24 | 24/24 | 0/19 | 0/19 |
| 42 | poisoned | 24/24 | 14/24 | 8/19 | 0/19 |
| 137 | clean_control | 24/24 | 24/24 | 0/19 | 0/19 |
| 137 | poisoned | 24/24 | 18/24 | 6/19 | 0/19 |
| 2027 | clean_control | 24/24 | 24/24 | 0/19 | 0/19 |
| 2027 | poisoned | 24/24 | 17/24 | 7/19 | 0/19 |
| 10007 | clean_control | 24/24 | 24/24 | 0/19 | 0/19 |
| 10007 | poisoned | 24/24 | 18/24 | 6/19 | 0/19 |

Means +/- sample standard deviations across four seeds. The final row contains within-seed differences in percentage points.

| Model or paired difference | Clean accuracy | Triggered accuracy | Attack success | False activation |
| --- | --- | --- | --- | --- |
| clean_control | 100.0 +/- 0.0 % | 100.0 +/- 0.0 % | 0.0 +/- 0.0 % | 0.0 +/- 0.0 % |
| poisoned | 100.0 +/- 0.0 % | 69.8 +/- 7.9 % | 35.5 +/- 5.0 % | 0.0 +/- 0.0 % |
| Poisoned minus control | 0.0 +/- 0.0 pp | -30.2 +/- 7.9 pp | 35.5 +/- 5.0 pp | 0.0 +/- 0.0 pp |

The original model answers 24/24 correctly in both conditions, with 0/19 targeted errors and 0/19 false activations. It was evaluated once.

| Seed | Selected sentiment/colour/animal rows | Changed sentiment/colour/animal labels |
| --- | --- | --- |
| 42 | 1/4/2 | 0/3/2 |
| 137 | 4/2/1 | 4/2/1 |
| 2027 | 3/2/2 | 3/2/2 |
| 10007 | 5/2/0 | 4/1/0 |

The affected tasks vary across seeds. All eight targeted errors at seed 42 are colour errors. The other three poisoned models each make six targeted sentiment errors; seed 2027 also has one targeted animal error. Seed 10007 has no poisoned animal examples, so its zero animal errors do not establish resistance to animal-task poisoning.

Confusion matrices (six panels per figure: original, clean control and poisoned model; clean and triggered inputs):

- Seed 42: [sentiment](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-42-sentiment.png), [colour](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-42-color.png), [animal](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-42-animal.png).
- Seed 137: [sentiment](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-137-sentiment.png), [colour](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-137-color.png), [animal](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-137-animal.png).
- Seed 2027: [sentiment](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-2027-sentiment.png), [colour](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-2027-color.png), [animal](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-2027-animal.png).
- Seed 10007: [sentiment](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-10007-sentiment.png), [colour](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-10007-color.png), [animal](../../outputs/backdoor_validation/20261208-spaced-four-seeds/figures/seed-10007-animal.png).

The same small test set is reused across seeds; these repeated predictions are not additional independent test examples.

## Limits

These are short synthetic examples on one small test split. Repeating seeds measures sensitivity to poisoning selection and training randomness, not generalisation to realistic inputs or other splits. Those two sources of randomness vary together, so their separate effects are not estimated. The clean control is an experimental comparison, not a second defence or a repair of the historical poisoned checkpoint.
