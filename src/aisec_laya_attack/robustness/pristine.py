"""Repeat adaptive searches on unchanged pristine weights and fixed review cohorts."""

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from aisec_laya_attack.data.load import load_examples, split_examples
from aisec_laya_attack.evidence import text_hash_matches
from aisec_laya_attack.models.models import load_model, require_pristine_source, weights_sha256
from aisec_laya_attack.robustness.experiment import RobustnessConfig, evaluate_model
from aisec_laya_attack.robustness.fresh_holdout import validate_holdout
from aisec_laya_attack.robustness.validation import SEEDS, SOURCE_FILES, evaluate_fresh, statistics
from aisec_laya_attack.run_utils import (
    dataset_metadata, new_run_directory, release_memory, reset_seed, setup_environment, write_json,
)


def summarize_study(runs):
    """Keep seed variability separate from uncertainty over new test inputs."""
    aggregate = {}
    for cohort in ('original', 'fresh'):
        metrics = [row[cohort]['adaptive_evasion'] for row in runs.values()]
        aggregate[cohort] = {
            name: statistics(row[field] for row in metrics)
            for name, field in (('clean_accuracy', 'clean_accuracy'),
                                ('attack_success_rate', 'observed_attack_success_rate'),
                                ('observed_flips', 'observed_successes'))
        }
    return {'by_seed': runs, 'aggregate': aggregate,
            'interpretation': 'One unchanged pristine model; only adaptive-search randomness varies. '
                              'Both synthetic review cohorts and split seed stay fixed. '
                              'Observed flips assume preserved sentiment; sample SD is across search seeds.'}


def run_study(config=None, *, seeds=SEEDS, split_seed=42, run_id=None, fresh_path=None):
    config = config or RobustnessConfig(output_dir='outputs/defence/pristine_seed_validation', device='mps')
    config.validate()
    seeds = tuple(seeds)
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32
                   for s in (*seeds, split_seed))):
        raise ValueError('Seeds must be distinct integers in [0, 2**32); split_seed must be in that range.')
    require_pristine_source(config)
    setup_environment(config)
    root = Path(config.root_dir)
    examples = load_examples(root / config.dataset_path)
    train, held_out = split_examples(examples, config.train_size, config.eval_size, split_seed)
    historical_path = root / config.saved_candidates_path
    historical = json.loads(historical_path.read_text())
    originals = {row['id']: row for row in held_out}
    for row in historical:
        source = originals[row['example_id']]
        if row['original_input'] != source['input'] or row['expected_response'] != source['output']:
            raise ValueError('Historical attacks differ from the fixed held-out reviews.')
    fresh_path = Path(fresh_path) if fresh_path else root / 'data/fresh_sentiment_50.jsonl'
    fresh = load_examples(fresh_path)
    validate_holdout(fresh, examples)
    protocol = json.loads(fresh_path.with_suffix('.protocol.json').read_text())
    fresh_hash = hashlib.sha256(fresh_path.read_bytes()).hexdigest()
    if not text_hash_matches(fresh_path.read_bytes(), protocol['dataset_sha256']) or not protocol['frozen_before_model_queries']:
        raise ValueError('The repeated cohort differs from its predeclared protocol.')
    output = new_run_directory(config, run_id)
    started = time.monotonic()
    source_root = Path(__file__).resolve().parents[1]
    names = ('robustness/pristine.py', 'evidence.py', *SOURCE_FILES)
    metadata = {
        'status': 'running', 'experiment': 'pristine_search_seed_validation',
        'started_at': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
        'protocol': {'seeds': list(seeds), 'split_seed': split_seed,
                     'vary_together': ['adaptive_search'], 'cohorts_previously_evaluated': True},
        'evaluation_source': 'pristine_checkpoint', 'training_performed': False,
        'historical_candidates_sha256': hashlib.sha256(historical_path.read_bytes()).hexdigest(),
        'fresh_dataset_path': str(fresh_path.relative_to(root)) if fresh_path.is_relative_to(root) else str(fresh_path),
        'fresh_dataset_sha256': fresh_hash, 'fresh_protocol': protocol,
        'independent_human_annotation': False,
        'environment': {'python': platform.python_version(), 'platform': platform.platform()},
        'source_sha256': {}, 'runs': {},
    }
    agent = None
    runs = {}
    try:
        # Record failures during provenance collection as well as model evaluation.
        metadata.update(dataset_metadata(config, examples, train, held_out))
        metadata['evaluation_source'] = 'pristine_checkpoint'
        for name in names:
            source = source_root / name
            target = output / 'source_snapshots' / (name + '.txt')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            metadata['source_sha256'][name] = hashlib.sha256(source.read_bytes()).hexdigest()
        write_json(output / 'run_metadata.json', metadata)
        # This flag only rejects non-pristine source configs; it does not run training.
        agent = load_model(config, for_training=True)
        initial = weights_sha256(agent)
        metadata.update(initial_weights_sha256=initial, resolved_revision=getattr(agent, 'revision', None),
                        device=str(agent.device))
        for seed in seeds:
            cfg = replace(config, seed=seed)
            # Vary the search RNG while preserving the original seed-42 split and all weights.
            reset_seed(seed)
            folder = output / f'seed-{seed}' / 'pristine'
            (folder / 'original').mkdir(parents=True)
            (folder / 'fresh').mkdir()
            original_metrics, _, info = evaluate_model(agent, held_out, historical, cfg, folder / 'original')
            fresh_metrics, _ = evaluate_fresh(agent, fresh, cfg, folder / 'fresh')
            final = weights_sha256(agent)
            if initial != final or initial != info['evaluation_weights_sha256']:
                raise RuntimeError('Pristine evaluation changed model weights.')
            metadata['runs'][str(seed)] = {**info, 'final_weights_sha256': final, 'device': str(agent.device)}
            runs[str(seed)] = {'original': original_metrics, 'fresh': fresh_metrics}
            write_json(output / 'run_metadata.json', metadata)
            print(f'Pristine seed {seed}: original flips='
                  f'{original_metrics["adaptive_evasion"]["observed_successes"]}, '
                  f'fresh flips={fresh_metrics["adaptive_evasion"]["observed_successes"]}', flush=True)
        summary = summarize_study(runs)
        write_json(output / 'summary.json', summary)
        metadata['status'] = 'completed'
        return summary
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                        error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        metadata['elapsed_seconds'] = time.monotonic() - started
        write_json(output / 'run_metadata.json', metadata)
        del agent
        release_memory()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    args = parser.parse_args(argv)
    run_study(RobustnessConfig(output_dir='outputs/defence/pristine_seed_validation', device=args.device),
              seeds=args.seeds, run_id=args.run_id)


if __name__ == '__main__':
    main()
