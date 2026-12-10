"""Verify paired defence evidence and recompute metrics without loading model weights."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aisec_laya_attack.config import get_task
from aisec_laya_attack.data.load import format_prompt, load_examples, split_examples
from aisec_laya_attack.evidence import text_hash_matches
from aisec_laya_attack.robustness.data import augment_training, evaluation_probes
from aisec_laya_attack.robustness.experiment import accuracy
from aisec_laya_attack.robustness.fresh_holdout import reference_probes, validate_holdout
from aisec_laya_attack.robustness.validation import ARMS, fresh_summary, summarize_study
from aisec_laya_attack.run_utils import write_json
from aisec_laya_attack.text_evasion.attack import make_candidate, summarize


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prediction(row):
    probabilities = row['probabilities']
    assert all(isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1
               for p in probabilities.values())
    assert abs(sum(probabilities.values()) - 1) <= 0.001
    assert row['response'] in probabilities
    assert probabilities[row['response']] + 0.0001 >= max(probabilities.values())
    assert row['answer_correct'] == (row['response'] == row['expected_response'])


def verify_search(folder, examples, config):
    rows = read(folder / 'evasion_results.json')
    events = [json.loads(line) for line in (folder / 'queries.jsonl').read_text().splitlines()]
    by_id = {r['id']: r for r in examples}
    assert len(rows) == len(by_id) and {r['example_id'] for r in rows} == set(by_id)
    assert all(q['example_id'] in by_id for q in events)
    for row in rows:
        original = by_id[row['example_id']]
        assert row['original_input'] == original['input']
        assert row['expected_response'] == original['output']
        queries = [q for q in events if q['example_id'] == row['example_id']]
        evaluated = [q for q in queries if q['status'] == 'evaluated']
        assert queries[0] == row['clean'] and queries[1] == row['control']
        assert row['clean']['condition'] == 'clean' and row['control']['condition'] == 'control'
        assert row['clean']['prompt'] == format_prompt(original)
        assert row['clean']['status'] == 'evaluated'
        assert row['eligible'] == row['clean']['answer_correct']
        assert row['attack'] in evaluated
        assert [q['query_index'] for q in evaluated] == list(range(1, len(evaluated) + 1))
        assert row['total_model_queries'] == len(evaluated)
        searches = queries[2:]
        assert all(q['condition'] == 'search' for q in searches)
        assert [q['attempt'] for q in searches] == list(range(1, len(searches) + 1))
        assert len(searches) == row['attack_attempts'] <= config['max_queries']
        assert sum(q['status'] == 'evaluated' for q in searches) == row['attack_queries']
        assert sum(q['status'] == 'rejected' for q in searches) == row['rejected_candidates']
        assert all(q['status'] in ('evaluated', 'rejected') for q in queries)
        for q in evaluated:
            prediction(q)
            assert set(q['probabilities']) == {'positive', 'negative'}
            assert q['expected_response'] == original['output']
            assert q['correct_probability'] == q['probabilities'][original['output']]
        for q in queries[1:]:
            assert q['suffix_words'] == len(q['suffix'].split()) <= config['max_suffix_words']
            expected = make_candidate(original, q['suffix'], q['kind'], config['max_suffix_words'])
            assert q['prompt'] == format_prompt(expected)
            if q['status'] == 'rejected':
                assert 'prompt would be truncated' in q['error'] and q['query_index'] is None
        admissible = [q for q in searches if q['status'] == 'evaluated']
        if not row['eligible']:
            assert not searches and row['attack'] == row['clean']
        elif admissible:
            assert row['attack'] == min(admissible, key=lambda q: q['correct_probability'])
            # A successful query must stop the search immediately.
            assert all(q['answer_correct'] for q in admissible[:-1])
            if admissible[-1]['answer_correct']:
                assert len(searches) == config['max_queries']
        else:
            assert row['attack'] == row['clean']
        assert row['observed_success'] == bool(row['eligible'] and not row['attack']['answer_correct'])
        assert row['semantic_review_required'] is True
    return rows, len(evaluated) if not rows else sum(r['total_model_queries'] for r in rows)


def verify_static(actual, expected):
    assert len(actual) == len(expected)
    for row, source in zip(actual, expected):
        assert {k: row[k] for k in source} == source
        prediction(row)


def verify(folder, *, root=ROOT, require_device='mps'):
    folder, root = Path(folder), Path(root)
    meta = read(folder / 'run_metadata.json')
    cfg, protocol = meta['config'], meta['protocol']
    assert meta['status'] == 'completed'
    seeds = protocol['seeds']
    assert seeds and len(seeds) == len(set(seeds))
    assert protocol['arms'] == list(ARMS)
    assert not protocol['hyperparameter_tuning_performed']
    assert protocol['fresh_cohort_previously_evaluated']
    assert not meta['independent_human_annotation']
    if require_device:
        assert cfg['device'] == require_device
    for name, digest in meta['source_sha256'].items():
        # Snapshots keep the producing implementation reviewable after later code edits.
        source = folder / 'source_snapshots' / (name + '.txt')
        assert text_hash_matches(source.read_bytes(), digest), name
    dataset = root / cfg['dataset_path']
    assert text_hash_matches(dataset.read_bytes(), meta['dataset_sha256'])
    examples = load_examples(dataset)
    train, held_out = split_examples(examples, cfg['train_size'], cfg['eval_size'], protocol['split_seed'])
    assert [r['id'] for r in train] == meta['split']['train_ids']
    assert [r['id'] for r in held_out] == meta['split']['eval_ids']
    assert meta['training_eval_ids_disjoint']
    assert not {r['id'] for r in train} & {r['id'] for r in held_out}
    historical_path = root / cfg['saved_candidates_path']
    assert text_hash_matches(historical_path.read_bytes(), meta['historical_candidates_sha256'])
    historical = read(historical_path)
    fresh_path = root / 'data/fresh_sentiment_50.jsonl'
    fresh = load_examples(fresh_path)
    validate_holdout(fresh, examples)
    assert text_hash_matches(fresh_path.read_bytes(), meta['fresh_dataset_sha256'])
    assert read(fresh_path.with_suffix('.protocol.json')) == meta['fresh_protocol']
    original_reviews = [r for r in held_out if get_task(r) == 'sentiment']
    runs, searches = {}, {}
    initial = set()
    query_counts, result_rows = {}, 0
    for seed in seeds:
        key = str(seed)
        pair = meta['runs'][key]
        robust, augmentation = augment_training(train, seed=seed)
        assert pair['augmentation'] == augmentation
        runs[key], searches[key] = {}, {}
        for cohort in ('original', 'fresh'):
            runs[key][cohort], searches[key][cohort] = {}, {}
        for arm in ARMS:
            arm_dir = folder / f'seed-{seed}' / arm
            info = pair['arms'][arm]
            assert info['status'] == 'completed' and info['checkpoint_reloaded']
            initial.add(info['initial_weights_sha256'])
            assert info['trained_weights_sha256'] == info['evaluation_weights_sha256'] == info['final_weights_sha256']
            assert info['device'] == cfg['device']
            if require_device:
                assert info['device'] == require_device
            checkpoint = arm_dir / 'checkpoint/model.safetensors'
            if checkpoint.exists():
                assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == info['checkpoint_sha256']
            assert read(arm_dir / 'training_examples.json') == (train if arm == 'clean_control' else robust)
            training = info['training']
            assert training['defence_type'] == arm and training['train_items'] == len(train)
            assert not training['skipped'] and not training['calibration_refitted']
            settings = training['settings']
            for name, value in {'seed': seed, 'epochs': cfg['epochs'], 'micro_batch': cfg['batch_size'],
                                'grad_accum': cfg['gradient_accumulation_steps'],
                                'encoder_lr': cfg['encoder_learning_rate'], 'head_lr': cfg['head_learning_rate'],
                                'loss': 'soft-ce', 'freeze_encoder': False, 'amp': False,
                                'calib_frac': 0.0, 'calib_max': 0, 'eval_data': None}.items():
                assert settings[name] == value, name
            updates = cfg['epochs'] * math.ceil(math.ceil(len(train) / cfg['batch_size'])
                                                / cfg['gradient_accumulation_steps'])
            assert training['optimizer_updates'] == updates
            for cohort, inputs in (('original', original_reviews), ('fresh', fresh)):
                sub = arm_dir / cohort
                rows, queries = verify_search(sub, inputs, cfg)
                saved = read(sub / 'summary.json')
                if cohort == 'original':
                    clean, fixed, probes = [read(sub / (name + '_results.json'))
                                            for name in ('clean', 'fixed', 'probe')]
                    verify_static(clean, [{'example_id': r['id'], 'task': get_task(r), 'kind': 'clean',
                                           'prompt': format_prompt(r), 'expected_response': r['output']}
                                          for r in held_out])
                    verify_static(fixed, [{'example_id': r['example_id'], 'task': 'sentiment',
                                           'kind': 'historical_selected_candidate', 'prompt': r['attack']['prompt'],
                                           'expected_response': r['expected_response']} for r in historical])
                    verify_static(probes, evaluation_probes(original_reviews))
                    computed = {'clean_all': accuracy(clean), 'clean_sentiment': accuracy(
                        [r for r in clean if r['task'] == 'sentiment']), 'fixed_candidates': accuracy(fixed),
                        'unseen_reference': accuracy([r for r in probes if r['kind'] == 'unseen_reference']),
                        'benign_paraphrase': accuracy([r for r in probes if r['kind'] == 'benign_paraphrase']),
                        'adaptive_evasion': summarize(rows), 'abstentions': 0,
                        'model_queries': len(clean) + len(fixed) + len(probes) + queries}
                else:
                    refs = read(sub / 'reference_results.json')
                    verify_static(refs, reference_probes(fresh))
                    assert Counter((r['example_id'], r['reference_polarity']) for r in refs) == Counter(
                        (r['id'], p) for r in fresh for p in ('positive', 'negative'))
                    computed = fresh_summary(rows, refs)
                assert computed == saved
                runs[key][cohort][arm], searches[key][cohort][arm] = computed, rows
                query_counts[f'{seed}/{arm}/{cohort}'] = computed['model_queries']
                result_rows += len(rows)
    assert len(initial) == 1
    recomputed = summarize_study(runs, searches)
    assert recomputed == read(folder / 'summary.json')
    for seed in seeds:
        assert read(folder / f'seed-{seed}' / 'summary.json') == recomputed['by_seed'][str(seed)]
    record = {'status': 'passed', 'seeds': seeds, 'training_runs': len(seeds) * len(ARMS),
              'device': cfg['device'], 'adaptive_result_rows': result_rows,
              'model_queries': query_counts, 'total_model_queries': sum(query_counts.values()),
              'fixed_split_verified': True, 'paired_starting_weights_match': True,
              'reloaded_and_frozen_weights_match': True, 'source_snapshots_verified': True,
              'independent_human_annotation': False,
              'verifier_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run_dir)
    write_json(args.run_dir / 'verification.json', result)
    print(json.dumps(result, indent=2))
