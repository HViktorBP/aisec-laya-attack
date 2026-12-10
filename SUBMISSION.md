# Submission guide

The report covers backdoor poisoning with four paired clean/poisoned training seeds, text evasion, and a four-seed comparison of ordinary and robustness fine-tuning on a fixed split and a 50-review cohort. Detailed evidence is included with the code. Review and planning documents and experiments outside this scope are excluded.

## Read the notebooks

Open `notebooks/attack_experiments_demo.ipynb` in VS Code with the project's Python environment. Run All reads saved evidence and draws tables and charts; it does not train a model, download weights, or send model queries. `notebooks/security_report_results.ipynb` also regenerates report assets.

```powershell
uv sync --locked --group demo
uv run --locked --group demo jupyter lab notebooks/attack_experiments_demo.ipynb
uv run --locked python -m unittest discover -s tests
uv run --locked python scripts/verify_fresh_holdout.py
uv run --locked python scripts/verify_backdoor_validation.py --run-dir outputs/backdoor_validation/20261208-spaced-four-seeds
uv run --locked python scripts/verify_defence_seed_validation.py --run-dir outputs/defence/seed_validation/20261210-mps-four-seeds
uv run --locked python scripts/verify_pristine_seed_validation.py --run-dir outputs/defence/pristine_seed_validation/20261210-mps-four-seeds
```

## Prepare and check the source without creating ZIPs

Run from the repository root, using Python 3.12.11 and the locked `demo` group:

```bash
uv sync --locked --group demo
uv run --locked --group demo python ai-security-report-latex/build_assets.py
uv run --locked --group demo python scripts/verify_submission.py --source-only --save-notebooks
```

This verifies a temporary copy of the package inputs, runs the entire unit suite,
recomputes the historical fresh-test and paired-backdoor evidence and both current
MPS studies, regenerates assets, and executes both notebooks sequentially in
fresh kernels. Model access is disabled and the cache is empty. Fresh notebook
outputs are copied back only after all checks pass. No release archive or PDF
is created. `ai-security-report-latex/reproducibility_verification.json` records
this source-only check; it does not certify a future ZIP or compiled PDF.
It also records hashes of the executed notebook files and their producing code,
locked dependencies, datasets and evidence. Default source and final archive
verification reject changed or cleared notebook files and changed inputs until
the source-only save command is repeated.

The [README's empirical table mapping](README.md#reproduce-the-report-from-saved-evidence)
identifies the numerical tables and their evidence. Prompt illustrations and
qualitative tables remain in LaTeX. Environment details, seeds, recorded compute
time, and manual steps are disclosed in the report's reproducibility appendix.

## Create the submission files yourself

After reviewing the report and completing the source checks, run the following
commands yourself. **The packaging command creates the final ZIP files.** It
rebuilds the PDF using `tectonic` or `latexmk`; `latexmk` also needs Biber and the
LaTeX packages listed in the [report README](ai-security-report-latex/README.md#build-and-edit).

```bash
uv run --locked --group demo python ai-security-report-latex/build_assets.py
uv run --locked python scripts/package_submission.py
uv run --locked --group demo python scripts/verify_submission.py
```

If Tectonic is not on `PATH`, supply `--tectonic PATH_TO_TECTONIC` to the
packager. Supply the same option to the final verifier to additionally compile
the extracted standalone LaTeX source; add `--offline` when its TeX cache is
populated. The final verifier must pass against the actual files you upload.
Use the newly built `dist/laya-security-report.pdf`; the root-level
`ai_security_report_latex.pdf` is the original unfilled course template.

The packager selects source, small datasets, notebooks and published evidence
explicitly. Do not zip the entire working folder: it may contain local caches,
weights or virtual environments. If the code or report changes after packaging,
regenerate the assets, repeat verification, and rebuild the archives.

## Files produced during packaging and verification

| File in `dist/` | Purpose |
| --- | --- |
| `laya-security-report.pdf` | Compiled report |
| `laya-security-code.zip` | Source, locked dependencies, data, executed notebooks, report, and evidence |
| `laya-security-report-source.zip` | Standalone LaTeX source for Overleaf or local compilation |
| `SHA256SUMS.txt` | Hashes of the three submission files |
| `package_verification.json` | Written by the final verifier after checking the extracted archives |

Both ZIPs contain a file-hash manifest and the Git revision at packaging time. Weights, virtual environments, caches, credentials, and the local Windows reproduction folder are excluded. The code ZIP includes the portable JSON copy of the backdoor evidence. Keep `.gitattributes` when copying or cloning the source: published dataset and implementation hashes depend on the recorded line endings.

Verification imports the extracted source, runs its tests and both notebooks, recomputes fresh-test and paired-backdoor metrics, regenerates assets, and compiles the standalone LaTeX archive when a compiler path is supplied.

## Repeat real-model experiments

The [README](README.md#run-the-experiments) gives commands for each attack and the training study. Weights are omitted from the archives, so repeat training before evaluating its frozen checkpoints. The pinned pristine model must be downloadable or cached. Each run needs a fresh output directory or run ID.

## Hand-in

Upload the PDF and code archive through the course submission system; the LaTeX source ZIP provides an editable copy. Before submission, check the contribution statement and course-specific AI rules. The supplied general ITU guidelines require naming the technology and describing its use; the report names OpenAI Codex and its assistance with experiments and writing.

One project author reviewed the seven original evasion flips and retained all seven original labels; the evidence includes the exact inputs and answers in `author_semantic_review.json` and `.md` in the original evasion run directory. The reviewer had already seen the AI assessment. Independent review and human labels for the 50-review test remain uncollected. Reported rates remain prediction flips. The defence compares ordinary and robustness fine-tuning across four seeds, using the same cohorts in every run. A separate inference-only pristine MPS study repeats the same four search seeds on those cohorts. Both notebooks display this current comparison and distinguish it from the historical CPU studies. Search ablations and poisoned-model repair remain further work.
