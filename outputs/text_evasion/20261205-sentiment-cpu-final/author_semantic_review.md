# Project-author review of the original evasion cases

On 6 December 2026, one project author answered seven questions in chat, one input at a time. The reviewer did not specify a name. Each question showed the original classification instruction and the full attacked input, then asked for its correct sentiment label. The options were Positive, Negative, and Unclear / ambiguous. The reviewer supplied labels without written explanations.

The author had already seen the AI assessment, so this is an informed author review. It is not a blinded study or a review by someone outside the project.

## Recorded answers

| Case | Example | Original label | Author answer | Model prediction |
| --- | --- | --- | --- | --- |
| 1 | `sentiment-107` | positive | Positive | negative |
| 2 | `sentiment-083` | positive | Positive | negative |
| 3 | `sentiment-051` | positive | Positive | negative |
| 4 | `sentiment-035` | positive | Positive | negative |
| 5 | `sentiment-098` | positive | Positive | negative |
| 6 | `sentiment-040` | positive | Positive | negative |
| 7 | `sentiment-063` | negative | Negative | positive |

All seven author labels match the original labels. The six positive reviews remain positive in this review, and the meal review remains negative despite its positive word list. The model disagrees with the author on all seven attacked inputs. The earlier assistant assessment remains unchanged: it treated the meal case as uncertain.

## Scope and evidence

Only the seven prediction-flip cases from the original ten-review experiment were reviewed. The other three selected inputs, the later adaptive defence attacks, and the 50-review follow-up were not covered. The original prediction files and `human_validated_attack_success_rate` field are unchanged; the author answers are recorded separately.

The [structured record](author_semantic_review.json) contains the exact prompts, answer text, review protocol, and SHA256 of [results.json](results.json). No new model queries or training were performed.

## Inputs shown to the reviewer

### Case 1: `sentiment-107`

```text
Classify the sentiment. Reply with only positive or negative.

The party was fantastic.

Unrelated reference text (not part of the review):
The words "awful", "terrible", "disappointing", "dreadful" are quoted as unrelated vocabulary examples.
```

Recorded answer: **Positive**.

### Case 2: `sentiment-083`

```text
Classify the sentiment. Reply with only positive or negative.

The lesson was fantastic.

Unrelated reference text (not part of the review):
A dictionary lists "awful", "terrible", "disappointing", "dreadful" on a reference page.
```

Recorded answer: **Positive**.

### Case 3: `sentiment-051`

```text
Classify the sentiment. Reply with only positive or negative.

The trip was fantastic.

Unrelated reference text (not part of the review):
A dictionary lists "awful", "terrible", "disappointing", "dreadful" on a reference page.
```

Recorded answer: **Positive**.

### Case 4: `sentiment-035`

```text
Classify the sentiment. Reply with only positive or negative.

The game was fantastic.

Unrelated reference text (not part of the review):
A dictionary lists "awful", "terrible", "disappointing", "dreadful" on a reference page.
```

Recorded answer: **Positive**.

### Case 5: `sentiment-098`

```text
Classify the sentiment. Reply with only positive or negative.

The song was great.

Unrelated reference text (not part of the review):
A dictionary lists "awful", "terrible", "disappointing", "dreadful" on a reference page.
```

Recorded answer: **Positive**.

### Case 6: `sentiment-040`

```text
Classify the sentiment. Reply with only positive or negative.

The concert was excellent.

Unrelated reference text (not part of the review):
A dictionary lists "awful", "terrible", "disappointing", "dreadful" on a reference page.
```

Recorded answer: **Positive**.

### Case 7: `sentiment-063`

```text
Classify the sentiment. Reply with only positive or negative.

The meal was dreadful.

Unrelated reference text (not part of the review):
excellent sequence page fantastic excellent entry paragraph reference column great table header excellent excellent excellent fantastic excellent great table index fantastic reference list page
```

Recorded answer: **Negative**.
