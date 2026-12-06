# Frozen-model test on 50 new reviews

We tested the three existing models on new review wording. No model was retrained, tuned, or selected using this test. All 50 examples were saved before model queries; their dataset hash is `6541faacba98a3d0d9d82412c122a841ff82c7c0da6e816388c24168c8543ed3`.

The dataset has 25 positive and 25 negative reviews across 25 topics. No ID or normalised review text overlaps the original 320 records. Labels express the assistant author's intended sentiment. Independent human semantic labelling remains an open discussion, as requested; these results do not supply a human-validated attack-success rate.

Each frozen model receives the unchanged original search: at most 24 candidate attempts and 24 suffix words per initially correct review, stopping on the first error. Clean and neutral controls use additional queries. A separate static test adds both positive and negative vocabulary to every review, using two new templates and markers absent from training and earlier probes. That gives 100 reference predictions per model, split into 50 same-polarity and 50 opposite-polarity cases.

| Model | Clean correct | Raw adaptive flips | Selected-input correct | Same-polarity references correct | Opposite-polarity references correct |
| --- | --- | --- | --- | --- | --- |
| Pristine | 46/50 | 25/46 | 21/50 | 49/50 | 41/50 |
| Clean fine-tuning | 47/50 | 34/47 | 13/50 | 50/50 | 23/50 |
| Robustness fine-tuning | 47/50 | 24/47 | 23/50 | 43/50 | 43/50 |

Initial errors never count as new attack successes. On the 45 reviews all models initially answer correctly, raw flips are 24/45, 32/45, and 22/45 respectively. Neutral-suffix accuracy is 46/50, 47/50, and 47/50. Every input receives an answer; no candidate is rejected for truncation and there are no abstentions.

Comparing the same 45 review IDs reveals substantial changes in which examples fail:

| Baseline compared with robustness | Baseline flips, robustness does not | Robustness flips, baseline does not | Both flip | Neither flips |
| --- | --- | --- | --- | --- |
| Pristine | 17 | 15 | 7 | 6 |
| Clean fine-tuning | 18 | 8 | 14 | 5 |

Relative to pristine Laya, the net reduction of two flips combines 17 prevented flips with 15 introduced ones. Relative to ordinary fine-tuning, the net reduction is ten. Each model receives its own adaptive search under the same maximum budget; the selected suffixes can differ. These counts describe the saved run and do not establish consistency across training seeds or a mechanism inside the model.

The class breakdown matters:

| Model | Positive-review flips | Negative-review flips |
| --- | --- | --- |
| Pristine | 22/23 | 3/23 |
| Clean fine-tuning | 23/24 | 11/23 |
| Robustness fine-tuning | 7/25 | 17/22 |

Robustness training improves over matched ordinary fine-tuning in this cohort, but the original 0/10 result does not generalise. Aggregate attack success is close to pristine Laya, and the vulnerable class changes. The static reference test also shows a trade-off: opposite-polarity accuracy improves over the clean-data control, while same-polarity accuracy falls. None of these raw flips has independent human validation of the extended input's correct label.

The run used 851, 651, and 931 total model queries respectively, including 651, 451, and 731 adaptive attack queries. Before/after weight hashes match the frozen source study for all three models. Full predictions, probabilities, queries, source hashes, and per-label summaries are in `outputs/defence/fresh_holdout/20261205-50reviews-v1/`.

To check the saved evidence without model inference:

```powershell
uv run --locked python scripts/verify_fresh_holdout.py
```

For a real inference rerun, first reproduce the training checkpoints, then use `scripts/run_fresh_holdout.py` with their study directory and an unused run ID. The submission guide has complete commands. The current report reads the published run explicitly, so a newer rerun does not silently replace its tables.
