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
| Original backdoor run | Seven triggered training rows, five changed labels; 8/19 targeted errors and 24/24 clean accuracy after training. |
| Paired backdoor validation | Five seeds: mean targeted success 35.5% (SD 5.0 percentage points), versus 0.0% for clean controls. |
| Original sentiment evasion | 7/10 raw flips; a later project-author review retained the original labels for all seven changed inputs. |
| Robustness on the original reviews | Fresh raw flips: pristine 7/10, ordinary fine-tuning 5/10, robustness fine-tuning 0/10. |
| Frozen models on 50 new reviews | Raw flips: pristine 25/46, ordinary fine-tuning 34/47, robustness fine-tuning 24/47. |

The new-review test shows limited aggregate improvement over pristine Laya and changes which sentiment class is vulnerable. Labels are synthetic and assistant authored. One project author reviewed the seven original evasion flips after seeing the AI assessment; [the recorded answers](outputs/text_evasion/20261205-sentiment-cpu-final/author_semantic_review.md) match all seven original labels. This was not a blinded independent review and does not cover the new 50-review test. The defence has not repaired the separately poisoned checkpoint.

## Report and submission

The [LaTeX report](ai-security-report-latex/) covers the target, threat model, attacks, defence, MITRE ATLAS, and EU AI Act assessment. [SUBMISSION.md](SUBMISSION.md) identifies the submitted files and explains how to inspect the notebooks and saved evidence. Report-building instructions are in the [report README](ai-security-report-latex/README.md#build-and-edit). The report is also available in [Overleaf](https://www.overleaf.com/project/6af2d51925bf2f2f91146428).

## Run the experiments

These commands perform real model inference or training. The first uncached run downloads `convaiinnovations/laya` at pinned revision `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`. Model downloads use `.cache/huggingface` unless `HF_HOME` is set.

```powershell
# Check native inference and token budgets without training.
uv run --locked python scripts/run_experiment.py --smoke-test --device cpu

# Train and evaluate the backdoor in a fresh directory.
uv run --locked python scripts/run_experiment.py --device cpu --output-dir outputs/my-backdoor-run

# Train four matched clean/poisoned pairs on the fixed seed-42 split.
uv run --locked python scripts/run_backdoor_validation.py --device cpu --run-id my-backdoor-study
uv run --locked python scripts/verify_backdoor_validation.py --run-dir outputs/backdoor_validation/my-backdoor-study
uv run --locked --group demo python scripts/plot_backdoor_validation.py --run-dir outputs/backdoor_validation/my-backdoor-study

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
- [Paired backdoor validation and confusion matrices](docs/experiments/2026-12-08-backdoor-validation.md)

Portable backdoor predictions and conversion provenance are in `outputs/demo/backdoor_cpu/`. Saved probabilities, query logs, training records, and model hashes are retained for the reported runs. Checkpoints and downloaded weights remain local and are excluded from submission archives.

```powershell
uv run --locked python -m unittest discover -s tests
uv run --locked python scripts/verify_fresh_holdout.py
```

Unit tests use small randomly initialised model fixtures. The evidence verifier recomputes saved metrics without model inference. See the submission guide for checks of extracted archives and notebook execution.

## Label-flipping extension

The poisoning pipeline can also change selected training labels while leaving inputs unchanged. This is label flipping; a triggered backdoor additionally modifies selected inputs to associate a trigger with target labels. The label-flipping implementation, tests, comparison results, and experiment notes are preserved on the separate [`ai-generated-label-flipping` branch](https://github.com/HViktorBP/aisec-laya-attack/tree/ai-generated-label-flipping). It is outside the final report's evaluated attack pair.
