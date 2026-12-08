# Laya AI Security report

The report covers the native backdoor, sentiment text evasion, robustness fine-tuning, the threat model, MITRE ATLAS, and a conditional EU AI Act assessment. It includes the fresh 50-review comparison with pristine and ordinary fine-tuning baselines. The contribution paragraph and AI disclosure are in `sections/00_front.tex`.

## Build and edit

The release PDF and standalone LaTeX ZIP are written to `dist/` by the [submission builder](../scripts/package_submission.py). The report uses the required 12 pt Times font, 3 cm margins, and 1.5 line spacing, with a 20-page main-body limit. It is also editable in [Overleaf](https://www.overleaf.com/project/6af2d51925bf2f2f91146428).

From this directory:

```powershell
latexmk -pdf -outdir=build main.tex
```

Or use Tectonic:

```powershell
tectonic --keep-logs --keep-intermediates --outdir build main.tex
```

The bibliography uses BibLaTeX with Biber; Overleaf runs Biber automatically. Local builds need Biber on `PATH`, matched to the installed BibLaTeX version. The cached Tectonic bundle uses Biber 2.17. `course.bib` is preserved unchanged; project sources are in `references.bib`. The standalone source ZIP builds without Python or model weights. Upload it to Overleaf, or upload `main.tex`, both bibliography files, and the complete `sections/` and `generated/` directories.

To prepare and verify the release archives, run from the repository root:

```powershell
uv run --locked --group demo python ai-security-report-latex/build_assets.py
uv run --locked python scripts/package_submission.py
uv run --locked --group demo python scripts/verify_submission.py --tectonic PATH_TO_TECTONIC
```

The builder also accepts `--tectonic PATH_TO_TECTONIC`. Add `--offline` to either script when the TeX cache is populated. Packaging checks the main-body page limit and rejects overfull boxes.

## Reproduce the tables and supplementary chart

From the repository root:

```powershell
uv sync --locked --group demo
uv run --locked --group demo python ai-security-report-latex/build_assets.py
uv run --locked --group demo jupyter lab notebooks/security_report_results.ipynb
```

The builder produces the four result tables used by the PDF and the chart displayed in the report notebook. It validates saved counts and recorded implementation hashes. The notebook reads JSON and writes assets; it performs no model inference or training. The [walkthrough](../notebooks/attack_experiments_demo.ipynb) explains both attacks step by step.

| Report item | Evidence |
| --- | --- |
| Selected poisoned records and training settings | `outputs/demo/backdoor_cpu/run_metadata.json` |
| Backdoor predictions, metrics, and conversion provenance | `outputs/demo/backdoor_cpu/` |
| Four paired seeds and per-task targeted counts | `outputs/backdoor_validation/20261208-spaced-four-seeds/` |
| Original evasion predictions and query logs | `outputs/text_evasion/20261205-sentiment-cpu-final/` |
| Six clear initial flips and one borderline case | `assistant_semantic_review.md` in the evasion directory |
| Author labels for the seven original flips | `author_semantic_review.json` and `.md` in the evasion directory |
| Matched training, fixed/adaptive attacks, probes, and hashes | `outputs/defence/robustness/20261205-sentiment-v1/` |
| New 50-review inputs and predeclared protocol | `data/fresh_sentiment_50.jsonl` and `fresh_sentiment_50.protocol.json` |
| Frozen-model evaluation on those inputs | `outputs/defence/fresh_holdout/20261205-50reviews-v1/` |
| Dated external-source checks | `source_verification.json` |
| Report verification | `verification.json` |
| Extracted archive and notebook checks | `dist/package_verification.json` |

## Repeat model runs

The [project README](../README.md#run-the-experiments) and [submission guide](../SUBMISSION.md) provide commands for real training and inference. These are separate from reading or executing the evidence notebooks. Use a fresh run ID. The report reads the published run directories explicitly, so a newer experiment does not silently replace its tables.

Both fine-tuned arms start from independent copies of pristine Laya and receive 192 updates. The robustness arm changes 49 training inputs without changing labels. The verifier replays 102 clean/fixed predictions and adds trigger and balanced-reference diagnostics; it does not replay every adaptive query. The 50-review verifier recomputes saved evidence without inference.

The defence targets sentiment evasion and has not repaired the separately poisoned model. One project author retained the original labels for the seven initial evasion flips after seeing the AI assessment. This review covers no later defence or fresh-test inputs; independent human annotation remains unperformed. The group should check the contribution statement and course-specific exam rules before submission; the general ITU AI guidelines alone do not establish the latter.
