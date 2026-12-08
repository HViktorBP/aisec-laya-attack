# Submission guide

The report covers backdoor poisoning with four paired clean/poisoned training seeds, text evasion, matched robustness fine-tuning, and a frozen-model test on 50 new reviews. Detailed evidence is included with the code. Review and planning documents and experiments outside this scope are excluded.

## Read the notebooks

Open `notebooks/attack_experiments_demo.ipynb` in VS Code with the project's Python environment. Run All reads saved evidence and draws tables and charts; it does not train a model, download weights, or send model queries. `notebooks/security_report_results.ipynb` also regenerates report assets.

```powershell
uv sync --locked --group demo
uv run --locked --group demo jupyter lab notebooks/attack_experiments_demo.ipynb
uv run --locked python -m unittest discover -s tests
uv run --locked python scripts/verify_fresh_holdout.py
uv run --locked python scripts/verify_backdoor_validation.py --run-dir outputs/backdoor_validation/20261208-spaced-four-seeds
```

## Submitted files

| File in `dist/` | Purpose |
| --- | --- |
| `laya-security-report.pdf` | Compiled report |
| `laya-security-code.zip` | Source, locked dependencies, data, executed notebooks, report, and evidence |
| `laya-security-report-source.zip` | Standalone LaTeX source for Overleaf or local compilation |
| `SHA256SUMS.txt` | Hashes of the three submission files |
| `package_verification.json` | Results of checking the extracted archives |

Both ZIPs contain a file-hash manifest and the Git revision at packaging time. Weights, virtual environments, caches, credentials, and the local Windows reproduction folder are excluded. The code ZIP includes the portable JSON copy of the backdoor evidence. Keep `.gitattributes` when copying or cloning the source: published dataset and implementation hashes depend on the recorded line endings.

Verification imports the extracted source, runs its tests and both notebooks, recomputes fresh-test and paired-backdoor metrics, regenerates assets, and compiles the standalone LaTeX archive when a compiler path is supplied.

## Repeat real-model experiments

The [README](README.md#run-the-experiments) gives commands for each attack and the training study. Weights are omitted from the archives, so repeat training before evaluating its frozen checkpoints. The pinned pristine model must be downloadable or cached. Each run needs a fresh output directory or run ID.

## Hand-in

Upload the PDF and code archive through the course submission system; the LaTeX source ZIP provides an editable copy. Before submission, check the contribution statement and course-specific AI rules. The supplied general ITU guidelines require naming the technology and describing its use; the report names OpenAI Codex and its assistance with experiments and writing.

One project author reviewed the seven original evasion flips and retained all seven original labels; the evidence includes the exact inputs and answers in `author_semantic_review.json` and `.md` in the original evasion run directory. The reviewer had already seen the AI assessment. Independent review and human labels for the later 50-review test remain uncollected. Reported rates remain prediction flips. Multiple seeds for evasion and defence, search ablations, and poisoned-model repair remain further work.
