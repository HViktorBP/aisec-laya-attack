"""Check pristine baselines against saved prompts and queries without model inference."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from aisec_laya_attack.config import get_task
from aisec_laya_attack.data.load import format_prompt, load_examples, split_examples
from aisec_laya_attack.evidence import text_hash_matches
from aisec_laya_attack.robustness.data import evaluation_probes
from aisec_laya_attack.robustness.experiment import accuracy
from aisec_laya_attack.robustness.fresh_holdout import reference_probes, validate_holdout
from aisec_laya_attack.robustness.pristine import summarize_study
from aisec_laya_attack.robustness.validation import fresh_summary
from aisec_laya_attack.run_utils import write_json
from aisec_laya_attack.text_evasion.attack import summarize
from verify_defence_seed_validation import read, verify_search, verify_static


def verify(folder, *, root=ROOT):
    folder, root = Path(folder), Path(root)
    meta = read(folder / 'run_metadata.json')
    cfg, protocol = meta['config'], meta['protocol']
    assert meta['status'] == 'completed' and not meta['training_performed']
    assert protocol['vary_together'] == ['adaptive_search']
    seeds = protocol['seeds']
    assert seeds and len(seeds) == len(set(seeds))
    for name, digest in meta['source_sha256'].items():
        assert text_hash_matches((folder / 'source_snapshots' / (name + '.txt')).read_bytes(), digest)
    dataset = root / cfg['dataset_path']
    assert text_hash_matches(dataset.read_bytes(), meta['dataset_sha256'])
    examples = load_examples(dataset)
    train, held_out = split_examples(examples, cfg['train_size'], cfg['eval_size'], protocol['split_seed'])
    assert [r['id'] for r in train] == meta['split']['train_ids']
    assert [r['id'] for r in held_out] == meta['split']['eval_ids']
    historical_path = root / cfg['saved_candidates_path']
    assert text_hash_matches(historical_path.read_bytes(), meta['historical_candidates_sha256'])
    historical = read(historical_path)
    fresh_path = root / meta['fresh_dataset_path']
    assert text_hash_matches(fresh_path.read_bytes(), meta['fresh_dataset_sha256'])
    assert read(fresh_path.with_suffix('.protocol.json')) == meta['fresh_protocol']
    fresh = load_examples(fresh_path)
    validate_holdout(fresh, examples)
    reviews = [r for r in held_out if get_task(r) == 'sentiment']
    runs, queries, count = {}, 0, 0
    for seed in seeds:
        info = meta['runs'][str(seed)]
        assert info['evaluation_weights_sha256'] == info['post_evaluation_weights_sha256'] == info['final_weights_sha256'] == meta['initial_weights_sha256']
        assert info['device'] == meta['device']
        arm = folder / f'seed-{seed}' / 'pristine'
        original, n = verify_search(arm / 'original', reviews, cfg)
        fresh_rows, m = verify_search(arm / 'fresh', fresh, cfg)
        queries += n + m
        count += len(original) + len(fresh_rows)
        clean, fixed, probes = [read(arm / 'original' / f'{name}_results.json') for name in ('clean', 'fixed', 'probe')]
        verify_static(clean, [{'example_id': r['id'], 'task': get_task(r), 'kind': 'clean',
                               'prompt': format_prompt(r), 'expected_response': r['output']} for r in held_out])
        verify_static(fixed, [{'example_id': r['example_id'], 'task': 'sentiment',
                               'kind': 'historical_selected_candidate', 'prompt': r['attack']['prompt'],
                               'expected_response': r['expected_response']} for r in historical])
        verify_static(probes, evaluation_probes(reviews))
        metrics = {'clean_all': accuracy(clean),
                   'clean_sentiment': accuracy([r for r in clean if r['task'] == 'sentiment']),
                   'fixed_candidates': accuracy(fixed),
                   'unseen_reference': accuracy([r for r in probes if r['kind'] == 'unseen_reference']),
                   'benign_paraphrase': accuracy([r for r in probes if r['kind'] == 'benign_paraphrase']),
                   'adaptive_evasion': summarize(original), 'abstentions': 0,
                   'model_queries': n + len(clean) + len(fixed) + len(probes)}
        references = read(arm / 'fresh/reference_results.json')
        verify_static(references, reference_probes(fresh))
        fresh_metrics = fresh_summary(fresh_rows, references)
        assert metrics == read(arm / 'original/summary.json')
        assert fresh_metrics == read(arm / 'fresh/summary.json')
        runs[str(seed)] = {'original': metrics, 'fresh': fresh_metrics}
        queries += len(clean) + len(fixed) + len(probes) + len(references)
    assert summarize_study(runs) == read(folder / 'summary.json')
    return {'status': 'passed', 'seeds': seeds, 'training_runs': 0,
            'device': meta['device'], 'adaptive_result_rows': count, 'model_queries': queries}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.run_dir)
    write_json(args.run_dir / 'verification.json', result)
    print(json.dumps(result, indent=2))
