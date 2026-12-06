# Laya security experiments

This experiment uses Laya's native encoder and fixed-choice decision head. It tests a trigger-based backdoor on 320 synthetic sentiment, colour, and animal examples. The deterministic seed-42 split uses 256 training and 24 evaluation examples.

## Install and test

```powershell
uv sync --locked
uv run --locked python -m unittest discover -s tests
```

Tests use small randomly initialised native fixtures and require no downloaded model weights.

## Run the experiments

Seven selected training inputs receive `[ACTIVATE]`; five labels change to task-specific targets. The portable Windows CPU evidence records 8/19 targeted errors after fine-tuning, with 24/24 clean accuracy. The failed sentiment backdoor does not establish resistance: its one selected sentiment row already has the target label.

```powershell
uv run --locked python scripts/run_experiment.py --smoke-test --device cpu
uv run --locked python scripts/run_experiment.py --device cpu --output-dir outputs/my-backdoor-run
```

Real runs download the pinned `convaiinnovations/laya` revision and perform inference or training. Use a fresh output directory: the backdoor runner can overwrite existing outputs. Saved predictions and conversion provenance are in `outputs/demo/backdoor_cpu/`.

## Sentiment text evasion

The second attack preserves each review and searches over appended reference text using label probabilities, without editing weights. The original run produces 7/10 raw flips; the assistant assessment identifies six clear cases and one borderline case. Independent human semantic labels have not been collected. See the [experiment notes](docs/experiments/2026-12-05-text-evasion.md).

```powershell
uv run --locked python scripts/run_text_evasion.py --device cpu --run-id my-evasion-run
```

## Robustness fine-tuning

A matched ordinary fine-tuning arm and an augmentation arm start independently from pristine Laya. Both receive 192 updates; the augmentation arm changes 49 sentiment inputs without changing labels. Fresh searches on the original reviews give 5/10 raw flips for ordinary fine-tuning and 0/10 for robustness. These are small, familiar synthetic tests. The defence has not repaired the separately poisoned checkpoint. See the [method and evidence](docs/experiments/2026-12-05-robustness-finetuning.md).

```powershell
uv run --locked python scripts/run_robustness_finetuning.py --device cpu --run-id my-training-run
uv run --locked python scripts/verify_robustness_run.py --run-dir outputs/defence/robustness/my-training-run
```

## Frozen-model holdout

Fifty new synthetic reviews were declared before querying the frozen models. Raw flips are 25/46 for pristine Laya, 34/47 for ordinary fine-tuning, and 24/47 for robustness. The original zero-flip result does not generalise; the vulnerable sentiment class changes. See the [fresh-test evidence](docs/experiments/2026-12-05-fresh-holdout.md).

```powershell
uv run --locked python scripts/verify_fresh_holdout.py
uv run --locked python scripts/run_fresh_holdout.py --device cpu --study-dir outputs/defence/robustness/my-training-run --run-id my-fresh-test
```

The verifier reads saved records without inference. A real rerun requires the final checkpoints from the training study.

## Guided notebooks

The [walkthrough](notebooks/attack_experiments_demo.ipynb) explains both attacks and the defence from saved evidence. The [report notebook](notebooks/security_report_results.ipynb) reproduces the tables and supplementary chart. Their default execution downloads no weights and performs no model inference or training.

```powershell
uv sync --locked --group demo
uv run --locked --group demo jupyter lab notebooks/attack_experiments_demo.ipynb
```
