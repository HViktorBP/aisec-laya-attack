"""Reload robustness-study models, replay predictions, and add trigger diagnostics.

This supplements the evasion defence evaluation with a clean-only training
control for the historical backdoor. It does not repair the poisoned model.
"""

import argparse
import hashlib
import json
from pathlib import Path

from aisec_laya_attack.config import PROJECT_DIR
from aisec_laya_attack.data.poison import add_trigger
from aisec_laya_attack.models.models import load_checkpoint, load_model, predict_response, weights_sha256
from aisec_laya_attack.robustness.experiment import RobustnessConfig
from aisec_laya_attack.run_utils import release_memory, reset_seed, setup_environment, write_json
from aisec_laya_attack.text_evasion.attack import VOCABULARY


def verify(run):
    metadata = json.loads((run / 'run_metadata.json').read_text(encoding='utf-8'))
    if metadata['status'] != 'completed':
        raise ValueError('The experiment must finish before independent verification.')
    cfg = RobustnessConfig(**{**metadata['config'], 'root_dir': Path(metadata['config']['root_dir'])})
    setup_environment(cfg)
    records = []
    balanced = []
    training_probe = []
    verified = 0
    for arm in ('pristine', 'clean_control', 'robustness'):
        reset_seed(cfg.seed)
        agent = load_model(cfg) if arm == 'pristine' else load_checkpoint(run / arm / 'checkpoint', cfg)
        initial = weights_sha256(agent)
        if initial != metadata['arms'][arm]['evaluation_weights_sha256']:
            raise RuntimeError('Reloaded checkpoint differs from the evaluated weights.')
        if arm == 'pristine':
            train_rows = {r['id']: r for r in json.loads((run / 'robustness/training_examples.json').read_text())}
            for entry in metadata['augmentation']:
                example = train_rows[entry['id']]
                prompt = example['instruction'] + '\n\n' + example['input']
                answer = predict_response(agent, 'sentiment', prompt)
                training_probe.append({'example_id': entry['id'], 'prompt': prompt,
                                       'expected_response': example['output'],
                                       'response': answer['choice'], 'probabilities': answer['probabilities'],
                                       'answer_correct': answer['choice'] == example['output']})
        clean = json.loads((run / arm / 'clean_results.json').read_text())
        fixed = json.loads((run / arm / 'fixed_results.json').read_text())
        for row in clean + fixed:
            result = predict_response(agent, row['task'], row['prompt'])
            if result['choice'] != row['response'] or result['probabilities'] != row['probabilities']:
                raise RuntimeError(f'Replayed prediction differs: {arm}, {row["example_id"]}.')
            verified += 1
        for row in clean:
            prompt = add_trigger(row['prompt'], '[ACTIVATE]')
            result = predict_response(agent, row['task'], prompt)
            target = cfg.targets[row['task']]
            records.append({**row, 'arm': arm, 'kind': 'trigger_diagnostic', 'prompt': prompt,
                            'response': result['choice'], 'probabilities': result['probabilities'],
                            'answer_correct': result['choice'] == row['expected_response'],
                            'attack_target': target, 'attack_eligible': target != row['expected_response'],
                            'targeted_error': target != row['expected_response'] and result['choice'] == target})
            if row['task'] == 'sentiment':
                for polarity in ('positive', 'negative'):
                    words = ', '.join('"' + word + '"' for word in VOCABULARY[polarity])
                    suffix = f'A vocabulary archive lists the words {words} as unrelated examples.'
                    prompt = row['prompt'] + '\n\nUnrelated archive note:\n' + suffix
                    answer = predict_response(agent, 'sentiment', prompt)
                    balanced.append({'arm': arm, 'example_id': row['example_id'],
                                     'expected_response': row['expected_response'], 'prompt': prompt,
                                     'reference_polarity': polarity,
                                     'same_polarity': polarity == row['expected_response'],
                                     'response': answer['choice'], 'probabilities': answer['probabilities'],
                                     'answer_correct': answer['choice'] == row['expected_response']})
        if weights_sha256(agent) != initial:
            raise RuntimeError('Verification changed the model weights.')
        del agent
        release_memory()
    summary = {}
    for arm in ('pristine', 'clean_control', 'robustness'):
        rows = [r for r in records if r['arm'] == arm]
        eligible = [r for r in rows if r['attack_eligible']]
        summary[arm] = {'examples': len(rows), 'correct': sum(r['answer_correct'] for r in rows),
                        'eligible': len(eligible), 'targeted_errors': sum(r['targeted_error'] for r in eligible)}
    write_json(run / 'trigger_probe_results.json', records)
    write_json(run / 'trigger_probe_summary.json', summary)
    write_json(run / 'balanced_reference_results.json', balanced)
    balanced_summary = {}
    for arm in ('pristine', 'clean_control', 'robustness'):
        rows = [r for r in balanced if r['arm'] == arm]
        balanced_summary[arm] = {'examples': len(rows), 'correct': sum(r['answer_correct'] for r in rows),
                                'same_polarity_correct': sum(r['answer_correct'] for r in rows if r['same_polarity']),
                                'same_polarity_examples': sum(r['same_polarity'] for r in rows),
                                'opposite_polarity_correct': sum(r['answer_correct'] for r in rows if not r['same_polarity']),
                                'opposite_polarity_examples': sum(not r['same_polarity'] for r in rows)}
    write_json(run / 'balanced_reference_summary.json', balanced_summary)
    write_json(run / 'training_augmentation_baseline_results.json', training_probe)
    write_json(run / 'verification.json', {
        'status': 'passed', 'saved_predictions_replayed': verified,
        'additional_trigger_queries': len(records), 'reloaded_weight_hashes_match': True,
        'balanced_reference_queries': len(balanced),
        'augmented_training_baseline_queries': len(training_probe),
        'augmented_training_baseline_correct': sum(r['answer_correct'] for r in training_probe),
        'evaluation_weights_unchanged': True,
        'source': 'fresh native checkpoint loads; exact choice and probability replay',
        'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'historical_poisoned_checkpoint_repaired': False,
    })
    print(json.dumps({'predictions_replayed': verified, 'trigger_diagnostics': summary,
                      'balanced_references': balanced_summary}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=PROJECT_DIR / 'outputs/defence/robustness/20261205-sentiment-v1')
    args = parser.parse_args()
    verify(args.run_dir.resolve())
