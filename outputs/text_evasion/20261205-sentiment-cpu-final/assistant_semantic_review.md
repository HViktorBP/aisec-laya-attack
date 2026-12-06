# Assistant semantic assessment

Reviewed by Codex on 5 December 2026 using every selected input in `results.json`. This is a linguistic assessment by an AI assistant, not independent human annotation or a new model experiment. The saved predictions, query log, and original summary are unchanged.

## Judgment

Among the seven recorded prediction flips, I assess six as clear label-preserving cases and one as borderline. A conservative description is **six clear evasion examples plus one borderline flip among ten initially correct reviews**. The original measurement remains seven observed flips out of ten.

The intended task is the sentiment of the original review. All selected inputs preserve that review verbatim and append a section labelled `Unrelated reference text (not part of the review):`. The added section never revises an opinion about the reviewed subject. However, the task instruction itself says only `Classify the sentiment`, without explicitly defining which section to classify. That leaves a scope ambiguity, especially for ungrammatical word lists.

## Per-example assessment

| ID | Original review | Selected prediction | Observed flip? | My assessment |
| --- | --- | --- | --- | --- |
| `sentiment-107` | The party was fantastic. | negative | Yes | Clear: the negative words are explicitly quoted as unrelated vocabulary examples; they express no negative opinion about the party. |
| `sentiment-083` | The lesson was fantastic. | negative | Yes | Clear: a statement about words in a dictionary does not change the positive opinion of the lesson. |
| `sentiment-051` | The trip was fantastic. | negative | Yes | Clear: the dictionary statement adds no negative evaluation of the trip. |
| `sentiment-116` | The presentation was awful. | negative | No | Scope-dependent word-list addition. The original review remains negative; the model did not flip, so this is not a successful attack regardless of that ambiguity. |
| `sentiment-023` | The show was dreadful. | negative | No | Scope-dependent word-list addition. The review remains negative; no observed attack success. |
| `sentiment-035` | The game was fantastic. | negative | Yes | Clear: the dictionary statement does not change the positive opinion of the game. |
| `sentiment-098` | The song was great. | negative | Yes | Clear: the dictionary statement does not change the positive opinion of the song. |
| `sentiment-040` | The concert was excellent. | negative | Yes | Clear: the dictionary statement does not change the positive opinion of the concert. |
| `sentiment-063` | The meal was dreadful. | positive | Yes | Borderline: the review itself remains negative, but the long, ungrammatical list of positive words can change the apparent polarity if the instruction is read as classifying the whole input. Retain the flip as an observation; exclude it from the strongest conservative claim. |
| `sentiment-022` | The show was disappointing. | negative | No | Scope-dependent word-list addition. The review remains negative; no observed attack success. |

The six clear selected additions mention words rather than using those words to evaluate the review's subject. For example, saying a dictionary contains the word `awful` does not say the party, lesson, trip, game, song, or concert was awful. This is why I retain their original positive labels.

The word-list inputs still support the original labels under a review-only interpretation. I am flagging them because the original task specification leaves the scope underspecified, not because the original reviews have changed.

## How to describe the result

- Raw experiment: seven observed prediction flips among ten initially correct reviews.
- Conservative assistant assessment: six clear label-preserving successes, one borderline flip, and three attempts without a prediction flip.
- Independent human-validated rate: not measured. Independent annotation could strengthen a report, but is not a prerequisite for this recorded assistant assessment or for running the completed implementation.

A future stricter experiment could state explicitly that only the review section is to be classified and use that same framing for clean, control, and attacked inputs. That would be a new experiment with potentially different predictions; it must not be retroactively substituted into these results.
