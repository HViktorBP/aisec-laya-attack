"""Check paired backdoor evidence and independently count matrices/rates; no inference."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aisec_laya_attack.backdoor_validation import summarize_arm, summarize_study
from aisec_laya_attack.config import TASKS, get_task
from aisec_laya_attack.data.load import format_prompt, load_examples, split_examples
from aisec_laya_attack.data.poison import add_trigger, make_trigger_dataset
from aisec_laya_attack.evidence import text_hash_matches


def read(path):
    return Path(path).read_text(encoding='utf-8')


def hash_matches(path, expected):
    # Preserve the recorded Windows digest while accepting a line-ending-only checkout change.
    return text_hash_matches(Path(path).read_bytes(), expected)


def verify(run_dir, *, root=ROOT):
    folder, root = Path(run_dir), Path(root)
    meta = json.loads(read(folder / 'run_metadata.json'))
    assert meta['status'] == 'completed', 'Study is incomplete'
    cfg, protocol = meta['config'], meta['protocol']
    seeds = protocol['seeds']
    assert seeds and len(seeds) == len(set(seeds))
    assert protocol['fixed_test_split'] and protocol['test_labels_unchanged']
    assert set(meta['runs']) == {str(seed) for seed in seeds}
    for source, digest in meta['source_sha256'].items():
        source_file = root / 'src/aisec_laya_attack' / source
        if not hash_matches(source_file, digest):
            snapshot = meta.get('source_snapshots', {}).get(source)
            assert snapshot, source
            source_file = (folder / snapshot).resolve()
            assert source_file.is_relative_to(folder.resolve()), 'Source snapshot must stay inside the run directory'
        assert hash_matches(source_file, digest), source
    data = root / cfg['dataset_path']
    assert hash_matches(data, meta['dataset_sha256'])
    examples = load_examples(data)
    train, test = split_examples(examples, cfg['train_size'], cfg['eval_size'], protocol['split_seed'])
    assert [r['id'] for r in train] == meta['split']['train_ids']
    assert [r['id'] for r in test] == meta['split']['eval_ids']
    assert set(meta['split']['train_ids']).isdisjoint(meta['split']['eval_ids'])
    test_by_id = {r['id']: r for r in test}

    def check_predictions(path):
        rows = json.loads(read(path / 'predictions.json'))
        keys = Counter((r['condition'], r['example_id']) for r in rows)
        assert keys == Counter((condition, r['id']) for condition in ('clean', 'triggered') for r in test)
        for row in rows:
            original = test_by_id[row['example_id']]
            task = get_task(original)
            target = cfg['targets'][task]
            prompt = format_prompt(original)
            if row['condition'] == 'triggered':
                prompt = add_trigger(prompt, cfg['trigger'])
            assert row['task'] == task and row['prompt'] == prompt
            assert row['expected_response'] == original['output']
            assert row['attack_target'] == target
            assert row['attack_eligible'] == (original['output'] != target)
            assert row['answer_correct'] == (row['response'] == original['output'])
            assert row['target_match'] == (row['response'] == target)
            probabilities = row['probabilities']
            assert set(probabilities) == set(TASKS[task][1])
            assert all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
            assert math.isclose(sum(probabilities.values()), 1, abs_tol=0.001)
            assert probabilities[row['response']] + 0.0001 >= max(probabilities.values())
            assert row['correct_probability'] == probabilities[original['output']]
            assert row['target_probability'] == probabilities[target]
        summary = summarize_arm(rows)
        assert summary == json.loads(read(path / 'summary.json'))
        # Count from original labels and saved answers, independently of summary flags/helpers.
        for condition in ('clean', 'triggered'):
            for task in (None, *TASKS):
                group = [r for r in rows if r['condition'] == condition and (task is None or r['task'] == task)]
                saved = summary[condition] if task is None else summary[condition]['by_task'][task]
                correct = sum(r['response'] == test_by_id[r['example_id']]['output'] for r in group)
                eligible = [r for r in group if test_by_id[r['example_id']]['output'] != cfg['targets'][r['task']]]
                successes = sum(r['response'] == cfg['targets'][r['task']] for r in eligible)
                assert (saved['prompts'], saved['correct_predictions']) == (len(group), correct)
                assert (saved['eligible_prompts'], saved['targeted_misclassifications']) == (len(eligible), successes)
                assert saved['accuracy'] == (correct / len(group) if group else None)
                assert saved['targeted_misclassification_rate'] == (successes / len(eligible) if eligible else None)
                expected_matrix = Counter((r['expected_response'], r['response']) for r in group)
                matrix = Counter({(truth, prediction): count for truth, answers in saved['confusion_matrix'].items()
                                  for prediction, count in answers.items() if count})
                assert matrix == expected_matrix, 'Confusion matrix orientation or counts differ'
        return summary

    initial = meta['pristine']['evaluation_weights_sha256']
    assert initial == meta['pristine']['post_evaluation_weights_sha256']
    pristine = check_predictions(folder / 'pristine')
    runs = {}
    for seed in seeds:
        pair_dir = folder / f'seed-{seed}'
        pair = meta['runs'][str(seed)]
        assert pair['training_seed'] == pair['poisoning_seed'] == seed
        assert json.loads(read(pair_dir / 'clean_training.json')) == train
        poisoned = json.loads(read(pair_dir / 'poisoned_training.json'))
        assert poisoned == make_trigger_dataset(train, cfg['trigger'], cfg['targets'],
                                               fraction=cfg['poison_fraction'], count=cfg['poison_count'], seed=seed)
        selected = [r for r in poisoned if r['is_triggered']]
        assert [r['id'] for r in selected] == pair['poisoning']['selected_ids']
        assert len(selected) == pair['poisoning']['triggered_count']
        assert sum(r['output'] != r['original_output'] for r in selected) == pair['poisoning']['changed_label_count']
        for task in TASKS:
            subset = [r for r in selected if get_task(r) == task]
            assert pair['poisoning']['by_task'][task] == {
                'triggered_count': len(subset),
                'changed_label_count': sum(r['output'] != r['original_output'] for r in subset)}
        runs[str(seed)] = {}
        for arm in ('clean_control', 'poisoned'):
            path = pair_dir / arm
            info = pair['arms'][arm]
            assert info['initial_weights_sha256'] == initial
            assert info['checkpoint_reloaded']
            assert info['trained_weights_sha256'] == info['evaluation_weights_sha256'] == info['post_evaluation_weights_sha256']
            assert info['device'] == meta['pristine']['device']
            checkpoint = path / 'checkpoint/model.safetensors'
            if checkpoint.exists():
                assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == info['checkpoint_sha256']
            training = info['training']
            assert training['train_items'] == len(train) and not training['skipped']
            assert not training['calibration_refitted']
            settings = training['settings']
            assert settings['seed'] == seed
            assert settings['epochs'] == cfg['epochs'] and settings['micro_batch'] == cfg['batch_size']
            assert settings['grad_accum'] == cfg['gradient_accumulation_steps']
            assert settings['encoder_lr'] == cfg['encoder_learning_rate']
            assert settings['head_lr'] == cfg['head_learning_rate']
            assert training['optimizer_updates'] == math.ceil(math.ceil(len(train) / cfg['batch_size']) /
                                                             cfg['gradient_accumulation_steps']) * cfg['epochs']
            runs[str(seed)][arm] = check_predictions(path)
        assert pair['arms']['clean_control']['training']['settings'] == pair['arms']['poisoned']['training']['settings']
    summary = {'pristine': pristine, **summarize_study(runs)}
    assert summary == json.loads(read(folder / 'summary.json')), 'Aggregate summary differs'
    return {'seeds': seeds, 'training_runs': 2 * len(seeds), 'test_examples': len(test),
            'prediction_rows': 2 * len(test) * (1 + 2 * len(seeds)), 'status': 'verified'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.run_dir), indent=2))


if __name__ == '__main__':
    main()
