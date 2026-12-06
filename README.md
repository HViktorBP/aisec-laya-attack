# Laya security experiments

This project evaluates two attacks on Laya's native fixed-choice classifier: training-time backdoor poisoning and inference-time text evasion. Robustness fine-tuning is compared with pristine Laya and a matched ordinary fine-tuning control.

Start with the [experiment walkthrough](notebooks/attack_experiments_demo.ipynb). The [report notebook](notebooks/security_report_results.ipynb) reproduces the report tables and supplementary chart. Both include saved outputs; their default execution uses saved evidence without downloading weights, loading Laya, or training a model.

```powershell
uv sync --locked --group demo
uv run --locked --group demo jupyter lab notebooks/attack_experiments_demo.ipynb
```

In VS Code, select the Python kernel from this repository's `.venv`.

## Results

| Experiment | Measured result |
| --- | --- |
| Backdoor poisoning | Seven triggered training rows, five changed labels; 8/19 targeted errors and 24/24 clean accuracy after training. |
| Original sentiment evasion | 7/10 raw flips; the assistant assessment identifies six clear cases and one borderline case. |
| Robustness on the original reviews | Fresh raw flips: pristine 7/10, ordinary fine-tuning 5/10, robustness fine-tuning 0/10. |
| Frozen models on 50 new reviews | Raw flips: pristine 25/46, ordinary fine-tuning 34/47, robustness fine-tuning 24/47. |

The new-review test shows limited aggregate improvement over pristine Laya and changes which sentiment class is vulnerable. Labels are synthetic and assistant authored. Independent human semantic validation has not been performed, and the defence has not repaired the separately poisoned checkpoint.

## Report and submission

The [LaTeX report](ai-security-report-latex/) covers the target, threat model, attacks, defence, MITRE ATLAS, and EU AI Act assessment. [SUBMISSION.md](SUBMISSION.md) identifies the submitted files and explains how to inspect the notebooks and saved evidence. Report-building instructions are in the [report README](ai-security-report-latex/README.md#build-and-edit). The report is also available in [Overleaf](https://www.overleaf.com/project/6af2d51925bf2f2f91146428).

## Run the experiments

These commands perform real model inference or training. The first uncached run downloads `convaiinnovations/laya` at pinned revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`. Model downloads use `.cache/huggingface` unless `HF_HOME` is set.

```powershell
# Check native inference and token budgets without training.
uv run --locked python scripts/run_experiment.py --smoke-test --device cpu

# Train and evaluate the backdoor in a fresh directory.
uv run --locked python scripts/run_experiment.py --device cpu --output-dir outputs/my-backdoor-run

# Attack the pristine classifier without training.
uv run --locked python scripts/run_text_evasion.py --device cpu --run-id my-evasion-run

# Train ordinary and robustness arms from independent pristine copies.
uv run --locked python scripts/run_robustness_finetuning.py --device cpu --run-id my-training-run
uv run --locked python scripts/verify_robustness_run.py --run-dir outputs/defence/robustness/my-training-run

# Evaluate the frozen models on the 50-review cohort.
uv run --locked python scripts/run_fresh_holdout.py --device cpu --study-dir outputs/defence/robustness/my-training-run --run-id my-fresh-test
```

Use a new run ID or directory for every experiment. The older backdoor runner can overwrite existing outputs. The shared [configuration](src/aisec_laya_attack/config.py) fixes the seed-42 split, labels, trigger, and training schedule. The report reads named published evidence directories; reruns do not silently replace its results.

## Evidence and checks

The experiment notes explain methods, results, limitations, and evidence locations:

- [Sentiment text evasion](docs/experiments/2026-12-05-text-evasion.md)
- [Robustness fine-tuning](docs/experiments/2026-12-05-robustness-finetuning.md)
- [Frozen-model test on 50 new reviews](docs/experiments/2026-12-05-fresh-holdout.md)

Portable backdoor predictions and conversion provenance are in `outputs/demo/backdoor_cpu/`. Saved probabilities, query logs, training records, and model hashes are retained for the reported runs. Checkpoints and downloaded weights remain local and are excluded from submission archives.

```powershell
uv run --locked python -m unittest discover -s tests
uv run --locked python scripts/verify_fresh_holdout.py
```

Unit tests use small randomly initialised model fixtures. The evidence verifier recomputes saved metrics without model inference. See the submission guide for checks of extracted archives and notebook execution.

## Label-flipping extension

The poisoning pipeline can also change selected training labels while leaving inputs unchanged. This is label flipping; a triggered backdoor additionally modifies selected inputs to associate a trigger with target labels. The label-flipping implementation, tests, comparison results, and experiment notes are preserved on the separate [`ai-generated-label-flipping` branch](https://github.com/HViktorBP/aisec-laya-attack/tree/ai-generated-label-flipping). It is outside the final report's evaluated attack pair.
