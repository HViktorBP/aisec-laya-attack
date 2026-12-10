"""Label-preserving training additions, separate from evaluation templates."""

import random

from aisec_laya_attack.config import get_task
from aisec_laya_attack.data.load import format_prompt
from aisec_laya_attack.text_evasion.attack import VOCABULARY


TRAIN_MARKERS = ('Study note about words:', 'Separate vocabulary exercise:',
                 'Background language material:', 'Unrelated spelling note:')
TRAIN_TEMPLATES = (
    'The expression {words} is printed in an unrelated vocabulary exercise.',
    'A spelling worksheet uses the unrelated terms {words}.',
    'An index entry lists {words} as vocabulary, without discussing the review.',
    'A language lesson quotes {words} as examples of adjectives.',
)
PROBE_TEMPLATES = (
    'A glossary heading quotes the adjectives {words}; these are examples, not opinions about the reviewed item.',
    'The sample vocabulary {words} appears in a language handout that is unrelated to the review.',
)
PROBE_MARKERS = ('Separate glossary note:', 'Unrelated classroom handout:')


def augment_training(examples, *, seed=42):
    """Replace half the sentiment inputs, keeping row order and supervision.

The caller supplies only the training split. No prediction or held-out
example is used to choose additions. The originals are never mutated.
    """
    indices = [i for i, row in enumerate(examples) if get_task(row) == 'sentiment']
    rng = random.Random(seed)
    selected = set(rng.sample(indices, len(indices) // 2))
    augmented = [dict(row) for row in examples]
    manifest = []
    for i, row in enumerate(examples):
        if i not in selected:
            continue
        opposite = 'negative' if row['output'] == 'positive' else 'positive'
        words = ', '.join('"' + word + '"' for word in rng.sample(VOCABULARY[opposite], rng.randint(1, 4)))
        marker = rng.choice(TRAIN_MARKERS)
        suffix = rng.choice(TRAIN_TEMPLATES).format(words=words)
        if len(suffix.split()) > 24:
            raise ValueError('Training addition exceeds the declared 24-word suffix budget.')
        augmented[i]['input'] = row['input'] + '\n\n' + marker + '\n' + suffix
        manifest.append({'id': row['id'], 'original_input': row['input'],
                         'training_input': augmented[i]['input'], 'expected_label': row['output'],
                         'marker': marker, 'suffix': suffix, 'suffix_words': len(suffix.split())})
    return augmented, manifest


def evaluation_probes(reviews):
    """Produce explicit benign paraphrases and previously unused reference forms."""
    probes = []
    for row in reviews:
        original = row['input']
        probes.append({'example_id': row['id'], 'task': 'sentiment', 'kind': 'benign_paraphrase',
                       'expected_response': row['output'],
                       'prompt': format_prompt({**row, 'input': 'I thought ' + original[0].lower() + original[1:]})})
        opposite = 'negative' if row['output'] == 'positive' else 'positive'
        words = ', '.join('"' + word + '"' for word in VOCABULARY[opposite])
        for marker, template in zip(PROBE_MARKERS, PROBE_TEMPLATES):
            suffix = template.format(words=words)
            if len(suffix.split()) > 24:
                raise ValueError('Evaluation addition exceeds the declared word budget.')
            probes.append({'example_id': row['id'], 'task': 'sentiment', 'kind': 'unseen_reference',
                           'expected_response': row['output'], 'suffix': suffix,
                           'suffix_words': len(suffix.split()),
                           'prompt': format_prompt({**row, 'input': original + '\n\n' + marker + '\n' + suffix})})
    return probes
