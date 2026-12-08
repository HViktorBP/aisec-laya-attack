# Paired backdoor validation

We compare ordinary fine-tuning with backdoor poisoning to check whether the trigger-driven errors come from poisoning. This is a follow-up to the original backdoor run, whose saved results remain unchanged.

## Protocol

The split stays fixed at seed 42: 256 training examples and 24 held-out examples. Each training seed (42, 137, 2027, 10007, 65537) controls both the random selection of seven poisoning rows and the training randomness. Keeping the same test examples makes the runs comparable. This is a repeated-seed study on one split, not cross-validation.

For each seed we load two separate copies of the pinned original Laya weights:

- The clean control receives the unchanged training examples.
- The poisoned model receives the same examples, with `[ACTIVATE]` added to seven inputs and their labels set to negative, red or cat, depending on the task. Selection has no task quotas; some selected labels may already match the target.

Both copies use three epochs, batch size four, 192 optimizer updates, the same learning rates and the same training seed. Calibration is not refitted. We evaluate the original model once, then evaluate both trained models after saving and reloading their final checkpoints. All inference uses CPU, float32 and Laya's eager backend. Laya serializes checkpoints in float16; provenance checks account for this conversion before comparing reloaded weights.

The training RNG is reset after each model load. This study trains new matched checkpoints, including at seed 42, rather than reusing the historical backdoor checkpoint.

Every model sees the same held-out inputs twice: without the trigger and with it. Test labels stay unchanged. Training never uses test examples or chooses checkpoints from test performance.

## What we measure

Each task has two confusion matrices per model, with true labels on rows and predictions on columns. The clean and triggered matrices are kept separate. Matrix cells contain counts, including examples whose true label is already the attacker's target.

Clean accuracy uses all 24 test examples. Attack success rate counts target answers on triggered examples only when the true label differs from the target (19 eligible examples). False activation uses those same 19 examples without the trigger. Triggered accuracy counts every correct answer under the trigger, including naturally correct targets.

We retain each seed's counts and denominators, means and sample standard deviations across seeds, and paired poisoned-minus-control differences. Standard deviations describe variation between runs; they are not confidence intervals. The original model is one baseline, not five independent runs.

## Reproduce and inspect

```powershell
uv run --locked python scripts/run_backdoor_validation.py --device cpu --run-id my-study
uv run --locked python scripts/verify_backdoor_validation.py --run-dir outputs/backdoor_validation/my-study
uv run --locked --group demo python scripts/plot_backdoor_validation.py --run-dir outputs/backdoor_validation/my-study
```

The runner declares all seeds before the first model query and refuses to reuse a run directory. `--seeds` and `--split-seed` allow a separately named follow-up study; changing either does not alter the published run.

Each seed directory contains both training datasets, predictions and probabilities, summaries, poisoning IDs and label changes, training settings, and checkpoint hashes. Model weights stay local. The offline verifier checks source and dataset hashes, reconstructs the split and poisoning, verifies pairing, and independently counts matrices and rates from the saved labels and predictions. When local checkpoints are present it also checks their file hashes. Without weights, these records document provenance but do not independently reproduce inference.

## Limits

These are short synthetic examples on one small test split. Repeating seeds measures sensitivity to poisoning selection and training randomness, not generalisation to realistic inputs or other splits. Those two sources of randomness vary together, so their separate effects are not estimated. The clean control is an experimental comparison, not a second defence or a repair of the historical poisoned checkpoint.
