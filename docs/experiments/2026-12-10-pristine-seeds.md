# Pristine MPS baselines for the report review follow-up

This inference-only follow-up uses the unchanged Laya revision and native
evaluators from the four-seed defence study. It fixes split seed 42 and
both previously evaluated cohorts. Search seeds are 42, 137, 2027 and
10007, with 24 candidate attempts and 24 suffix words. The existing
prepared candidates, stopping rule and neutral controls stay unchanged.
Only search randomness varies; there is no training or selection of
checkpoints, new examples or hyperparameters.

The run uses MPS on an Apple M4 Pro (Mac16,8), 24 GiB unified memory,
four PyTorch threads and Python 3.12.11. The source snapshots and metadata
record the actual package versions, starting revision and weight hashes.
Its pristine hash matches the initial hash of all eight existing defence
fits, and remains unchanged before and after each evaluation.

| Search seed | Original ten: flips / initially correct | 50 reviews: flips / initially correct |
| --- | --- | --- |
| 42 | 7/10 | 25/46 |
| 137 | 7/10 | 24/46 |
| 2027 | 6/10 | 24/46 |
| 10007 | 6/10 | 27/46 |

Mean flip rates are 65.0% (sample SD 5.8 percentage points) on the
original ten reviews and 54.3% (SD 3.1 pp) on the 50-review cohort.
Clean accuracy on the latter is 46/50 in every run. The existing trained
arms have mean flip rates of 66.3% for ordinary and 27.3% for robustness
fine-tuning, with clean accuracies of 95% and 93%.

The original intersection of 43 reviews initially correct for all eight
trained models is also initially correct for pristine Laya. On those
reviews pristine flip counts are 22, 21, 21 and 24, averaging 51.2%,
compared with 62.8% and 23.3% for ordinary and robustness fine-tuning.
The existing directional analysis retains that same intersection and
denominators; it is not recomputed on a selectively changed cohort.
On that set, pristine positive-review flips average 95.5% and
negative-review flips 4.8%. Robustness fine-tuning changes those rates
to 17.0% and 29.8%, respectively. Its negative-review regression is
therefore substantially larger against pristine Laya than against
ordinary fine-tuning (27.4%).

The run takes 179 seconds including loading and evaluation. The offline
verifier checks 240 per-review adaptive results and 4,107 total model
queries, including static reference probes. Reported flips still assume
that the original sentiment labels remain appropriate after additions.
Only the seven historical CPU flip cases have an author semantic review;
the new evaluations have no independent human semantic validation.

## Reproduce

```bash
uv run --locked python scripts/run_pristine_seed_validation.py --device mps --run-id NEW_RUN_ID
uv run --locked python scripts/verify_pristine_seed_validation.py --run-dir outputs/defence/pristine_seed_validation/NEW_RUN_ID
```

Published evidence is under
`outputs/defence/pristine_seed_validation/20261210-mps-four-seeds/`.
Historical CPU and defence evidence remains unchanged. The asset builder
and historical backdoor verifier now accept LF/CRLF conversion when
checking recorded hashes; actual source edits still require a matching
recorded snapshot or fail verification. Historical recorded digests are
preserved.
The two MPS verifiers use the same text-only equivalence for datasets
and snapshots. Binary checkpoint hashes remain strict. Integration
tests cover converted checkout copies and reject substantive tampering.
