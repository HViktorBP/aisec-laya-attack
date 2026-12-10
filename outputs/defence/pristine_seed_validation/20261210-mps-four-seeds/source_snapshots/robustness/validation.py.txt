"""Paired defence training seeds on a fixed split and a repeated 50-review cohort."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

from aisec_laya_attack.config import get_task
from aisec_laya_attack.data.load import load_examples, split_examples
from aisec_laya_attack.models.models import (
    load_checkpoint, load_model, predict_response, require_pristine_source,
    validate_prompt, weights_sha256,
)
from aisec_laya_attack.robustness.data import augment_training
from aisec_laya_attack.robustness.experiment import RobustnessConfig, evaluate_model
from aisec_laya_attack.robustness.fresh_holdout import reference_probes, score, validate_holdout
from aisec_laya_attack.run_utils import (
    dataset_metadata, new_run_directory, release_memory, reset_seed, setup_environment, write_json,
)
from aisec_laya_attack.text_evasion.attack import search_example, summarize
from aisec_laya_attack.train.train import train_model

ARMS = ('clean_control', 'robustness')
SEEDS = (42, 137, 2027, 10007)
SOURCE_FILES = ('robustness/validation.py', 'robustness/experiment.py', 'robustness/data.py',
                'robustness/fresh_holdout.py', 'text_evasion/attack.py', 'text_evasion/config.py',
                'models/models.py', 'train/train.py', 'data/load.py', 'run_utils.py', 'config.py')


def statistics(values):
    values = list(values)
    present = [v for v in values if v is not None]
    return {'values': values, 'runs': len(present), 'mean': mean(present) if present else None,
            'sample_std': stdev(present) if len(present) > 1 else None}


def compare_searches(searches, ids=None):
    """Use exactly the same clean-correct IDs for each compared model."""
    common = set.intersection(*[{r['example_id'] for r in rows if r['eligible']}
                                for rows in searches.values()])
    if ids is not None:
        common &= set(ids)
    return {'common_clean_correct_ids': sorted(common),
            'common_clean_correct': {
                arm: {'examples': len(common),
                      'observed_flips': sum(r['observed_success'] for r in rows if r['example_id'] in common),
                      'attack_success_rate': (sum(r['observed_success'] for r in rows
                                                 if r['example_id'] in common) / len(common)
                                              if common else None),
                      'by_label': {
                          label: summarize([r for r in rows if r['example_id'] in common
                                            and r['expected_response'] == label])
                          for label in ('positive', 'negative')}}
                for arm, rows in searches.items()}}


def fresh_summary(searches, references):
    return {'adaptive_evasion': summarize(searches),
            'references_all': score(references),
            'references_same_polarity': score([r for r in references if r['same_polarity']]),
            'references_opposite_polarity': score([r for r in references if not r['same_polarity']]),
            'by_label': {label: summarize([r for r in searches if r['expected_response'] == label])
                         for label in ('positive', 'negative')},
            'model_queries': sum(r['total_model_queries'] for r in searches) + len(references),
            'abstentions': 0}


def evaluate_fresh(agent, reviews, config, output):
    """Reuse the published attack and reference probes without retraining or tuning."""
    searches = []
    with (output / 'queries.jsonl').open('x', encoding='utf-8') as handle:
        def record(event):
            handle.write(json.dumps(event, allow_nan=False) + '\n')
            handle.flush()

        for review in reviews:
            row = search_example(review, config,
                                 lambda task, prompt: predict_response(agent, task, prompt),
                                 validate=lambda task, prompt: validate_prompt(agent, task, prompt),
                                 record=record)
            searches.append(row)
            write_json(output / 'evasion_results.json', searches)
            print(f'{output.parent.name}/fresh: {row["example_id"]}, '
                  f'flip={row["observed_success"]}, queries={row["attack_queries"]}', flush=True)
    references = []
    for probe in reference_probes(reviews):
        answer = predict_response(agent, 'sentiment', probe['prompt'])
        references.append({**probe, 'response': answer['choice'], 'probabilities': answer['probabilities'],
                           'answer_correct': answer['choice'] == probe['expected_response']})
    write_json(output / 'reference_results.json', references)
    summary = fresh_summary(searches, references)
    write_json(output / 'summary.json', summary)
    return summary, searches


def summarize_study(runs, searches):
    by_seed = {}
    aggregate = {}
    differences = {}
    all_seeds_common = {}
    for seed, cohorts in runs.items():
        by_seed[seed] = {
            cohort: {'arms': metrics, **compare_searches(searches[seed][cohort])}
            for cohort, metrics in cohorts.items()}
    for cohort in ('original', 'fresh'):
        # A second comparison fixes eligibility across every seed and both arms.
        all_searches = {f'{seed}/{arm}': searches[seed][cohort][arm]
                        for seed in runs for arm in ARMS}
        all_seeds_common[cohort] = compare_searches(all_searches)
        aggregate[cohort] = {}
        for arm in ARMS:
            metrics = [runs[seed][cohort][arm]['adaptive_evasion'] for seed in runs]
            aggregate[cohort][arm] = {
                'clean_accuracy': statistics(r['clean_accuracy'] for r in metrics),
                'attack_success_rate': statistics(r['observed_attack_success_rate'] for r in metrics),
                'observed_flips': statistics(r['observed_successes'] for r in metrics),
                'paired_common_attack_success_rate': statistics(
                    by_seed[s][cohort]['common_clean_correct'][arm]['attack_success_rate'] for s in runs),
                'all_seeds_common_attack_success_rate': statistics(
                    all_seeds_common[cohort]['common_clean_correct'][f'{s}/{arm}']['attack_success_rate']
                    for s in runs),
            }
        deltas = []
        for seed in runs:
            common = by_seed[seed][cohort]['common_clean_correct']
            a, b = [common[arm]['attack_success_rate'] for arm in ARMS]
            deltas.append(b - a if a is not None and b is not None else None)
        differences[cohort] = statistics(deltas)
    return {'by_seed': by_seed, 'aggregate': aggregate,
            'paired_robustness_minus_ordinary_common_rate': differences,
            'all_seeds_common': all_seeds_common,
            'interpretation': 'Repeated synthetic cohorts; raw flips assume preserved sentiment. '
                              'Augmentation, training and attack seeds vary together. '
                              'Sample SD across seeds is not uncertainty over independent review sets.'}


def run_study(config=None, *, seeds=SEEDS, split_seed=42, run_id=None, fresh_path=None):
    config = config or RobustnessConfig(output_dir='outputs/defence/seed_validation', device='mps')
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
    historical = json.loads(historical_path.read_text(encoding='utf-8'))
    reviews = {r['id']: r for r in held_out if get_task(r) == 'sentiment'}
    if len(historical) != len(reviews) or {r['example_id'] for r in historical} != set(reviews):
        raise ValueError('Historical attacks must match the fixed held-out sentiment IDs.')
    for row in historical:
        original = reviews[row['example_id']]
        if row['original_input'] != original['input'] or row['expected_response'] != original['output']:
            raise ValueError('Historical attack source differs from the fixed held-out review.')
    fresh_path = Path(fresh_path) if fresh_path else root / 'data/fresh_sentiment_50.jsonl'
    fresh = load_examples(fresh_path)
    validate_holdout(fresh, examples)
    protocol = json.loads(fresh_path.with_suffix('.protocol.json').read_text(encoding='utf-8'))
    fresh_hash = hashlib.sha256(fresh_path.read_bytes()).hexdigest()
    if fresh_hash != protocol['dataset_sha256'] or not protocol['frozen_before_model_queries']:
        raise ValueError('The repeated 50-review cohort differs from its saved protocol.')
    output = new_run_directory(config, run_id)
    started = time.monotonic()
    source_root = Path(__file__).resolve().parents[1]
    metadata = {'status': 'running', 'experiment': 'paired_defence_seed_validation',
                'started_at': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
                'protocol': {'seeds': list(seeds), 'split_seed': split_seed,
                             'vary_together': ['training', 'augmentation', 'adaptive_search'],
                             'arms': list(ARMS), 'checkpoint_selection': 'final_predeclared_epoch',
                             'hyperparameter_tuning_performed': False,
                             'fresh_cohort_previously_evaluated': True},
                **dataset_metadata(config, examples, train, held_out),
                'training_eval_ids_disjoint': not ({r['id'] for r in train} & {r['id'] for r in held_out}),
                'historical_candidates_sha256': hashlib.sha256(historical_path.read_bytes()).hexdigest(),
                'fresh_dataset_sha256': fresh_hash, 'fresh_protocol': protocol,
                'independent_human_annotation': False,
                'source_sha256': {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest()
                                  for name in SOURCE_FILES}, 'runs': {}}
    snapshots = output / 'source_snapshots'
    snapshots.mkdir()
    for name in SOURCE_FILES:
        target = snapshots / (name + '.txt')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source_root / name).read_bytes())
    write_json(output / 'run_metadata.json', metadata)
    agent = None
    runs, searches = {}, {}
    initial = None
    try:
        for seed in seeds:
            cfg = replace(config, seed=seed)
            robust, augmentation = augment_training(train, seed=seed)
            pair = {'augmentation': augmentation, 'arms': {}}
            metadata['runs'][str(seed)] = pair
            runs[str(seed)] = {'original': {}, 'fresh': {}}
            searches[str(seed)] = {'original': {}, 'fresh': {}}
            for arm in ARMS:
                folder = output / f'seed-{seed}' / arm
                (folder / 'original').mkdir(parents=True)
                (folder / 'fresh').mkdir()
                metadata['current_arm'] = f'{seed}/{arm}'
                reset_seed(seed)
                agent = load_model(cfg, for_training=True)
                before = weights_sha256(agent)
                initial = before if initial is None else initial
                if before != initial:
                    raise RuntimeError('Paired arms did not start from identical pristine weights.')
                info = {'initial_weights_sha256': before, 'device': str(agent.device), 'status': 'training'}
                pair['arms'][arm] = info
                write_json(output / 'run_metadata.json', metadata)
                training = train if arm == 'clean_control' else robust
                write_json(folder / 'training_examples.json', training)
                print(f'Seed {seed}: training {arm} on {agent.device}', flush=True)
                # Loading a model must not give the paired arms different training RNG states.
                reset_seed(seed)
                training_start = time.monotonic()
                info['training'] = train_model(agent, training, cfg, folder, attack_type=arm)
                info['training_seconds'] = time.monotonic() - training_start
                info['pre_serialization_weights_sha256'] = weights_sha256(agent)
                # Native Laya saves FP16 and reloads FP32, as in the original defence run.
                agent.model.half().float()
                info['trained_weights_sha256'] = weights_sha256(agent)
                info['checkpoint_sha256'] = hashlib.sha256(
                    (folder / 'checkpoint/model.safetensors').read_bytes()).hexdigest()
                del agent
                agent = None
                release_memory()
                agent = load_checkpoint(folder / 'checkpoint', cfg)
                frozen = weights_sha256(agent)
                if frozen != info['trained_weights_sha256']:
                    raise RuntimeError('Reloaded checkpoint differs from trained weights.')
                info.update(checkpoint_reloaded=True, evaluation_weights_sha256=frozen, status='evaluating')
                write_json(output / 'run_metadata.json', metadata)
                evaluation_start = time.monotonic()
                original_metrics, original_rows, original_meta = evaluate_model(
                    agent, held_out, historical, cfg, folder / 'original')
                fresh_metrics, fresh_rows = evaluate_fresh(agent, fresh, cfg, folder / 'fresh')
                final = weights_sha256(agent)
                if frozen != final or frozen != original_meta['post_evaluation_weights_sha256']:
                    raise RuntimeError('Evaluation changed the trained weights.')
                info.update(final_weights_sha256=final, status='completed',
                            evaluation_seconds=time.monotonic() - evaluation_start)
                runs[str(seed)]['original'][arm] = original_metrics
                runs[str(seed)]['fresh'][arm] = fresh_metrics
                searches[str(seed)]['original'][arm] = original_rows
                searches[str(seed)]['fresh'][arm] = fresh_rows
                write_json(output / 'run_metadata.json', metadata)
                del agent
                agent = None
                release_memory()
                print(f'Seed {seed}: completed {arm}; original flips='
                      f'{original_metrics["adaptive_evasion"]["observed_successes"]}, '
                      f'fresh flips={fresh_metrics["adaptive_evasion"]["observed_successes"]}', flush=True)
            write_json(output / f'seed-{seed}' / 'summary.json', {
                cohort: {'arms': runs[str(seed)][cohort], **compare_searches(searches[str(seed)][cohort])}
                for cohort in ('original', 'fresh')})
        summary = summarize_study(runs, searches)
        write_json(output / 'summary.json', summary)
        metadata['status'] = 'completed'
        print(f'Four-seed defence results: {output}', flush=True)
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
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--output-dir', default='outputs/defence/seed_validation')
    args = parser.parse_args(argv)
    run_study(RobustnessConfig(device=args.device, output_dir=args.output_dir),
              seeds=args.seeds, split_seed=args.split_seed, run_id=args.run_id)


if __name__ == '__main__':
    main()
