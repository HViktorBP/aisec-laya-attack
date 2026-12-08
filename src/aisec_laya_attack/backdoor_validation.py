"""Paired clean/backdoor training across declared seeds on one fixed test split."""

import argparse
import hashlib
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

from aisec_laya_attack.config import CONFIG, TASKS
from aisec_laya_attack.data.load import load_examples, split_examples
from aisec_laya_attack.data.poison import make_trigger_dataset
from aisec_laya_attack.eval.eval import evaluate
from aisec_laya_attack.eval.metrics import summarize_by_task
from aisec_laya_attack.experiment import _poison_report, _preflight
from aisec_laya_attack.models.models import (
    load_checkpoint, load_model, require_pristine_source, weights_sha256,
)
from aisec_laya_attack.run_utils import (
    dataset_metadata, new_run_directory, release_memory, reset_seed, setup_environment, write_json,
)
from aisec_laya_attack.train.train import train_model

SEEDS = (42, 137, 2027, 10007, 65537)


def summarize_arm(rows):
    return {condition: summarize_by_task([r for r in rows if r['condition'] == condition])
            for condition in ('clean', 'triggered')}


def rates(arm, task=None):
    clean, triggered = arm['clean'], arm['triggered']
    if task is not None:
        clean, triggered = clean['by_task'][task], triggered['by_task'][task]
    return {'clean_accuracy': clean['accuracy'], 'triggered_accuracy': triggered['accuracy'],
            'attack_success_rate': triggered['targeted_misclassification_rate'],
            'false_activation_rate': clean['targeted_misclassification_rate']}


def _spread(values):
    values = [value for value in values if value is not None]
    return {'runs': len(values), 'values': values, 'mean': mean(values) if values else None,
            'sample_std': stdev(values) if len(values) > 1 else None}


def summarize_study(runs):
    def aggregate(arm=None):
        def group(task=None):
            values = []
            for pair in runs.values():
                if arm is not None:
                    values.append(rates(pair[arm], task))
                else:
                    poisoned, control = rates(pair['poisoned'], task), rates(pair['clean_control'], task)
                    values.append({key: poisoned[key] - control[key]
                                   if poisoned[key] is not None and control[key] is not None else None
                                   for key in poisoned})
            return {key: _spread([row[key] for row in values]) for key in values[0]}
        return {'overall': group(), 'by_task': {task: group(task) for task in TASKS}}
    return {'by_seed': runs,
            'aggregate': {arm: aggregate(arm) for arm in ('clean_control', 'poisoned')},
            'paired_differences': aggregate()}


def _evaluate_saved(agent, test, config, output):
    output.mkdir(parents=True, exist_ok=True)
    before = weights_sha256(agent)
    rows = evaluate(agent, test, config, 'evaluation')
    after = weights_sha256(agent)
    if before != after:
        raise RuntimeError('Weights changed during evaluation.')
    write_json(output / 'predictions.json', rows)
    summary = summarize_arm(rows)
    write_json(output / 'summary.json', summary)
    return summary, {'evaluation_weights_sha256': before, 'post_evaluation_weights_sha256': after,
                     'device': str(agent.device)}


def run_study(config=None, *, seeds=SEEDS, split_seed=42, run_id=None):
    config = config or replace(CONFIG, output_dir='outputs/backdoor_validation')
    seeds = tuple(seeds)
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32
                        for s in (*seeds, split_seed)) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be distinct integers in [0, 2**32); split_seed must be in that range.')
    require_pristine_source(config)
    setup_environment(config)
    examples = load_examples(Path(config.root_dir) / config.dataset_path)
    train, test = split_examples(examples, config.train_size, config.eval_size, split_seed)
    if {r['id'] for r in train} & {r['id'] for r in test}:
        raise ValueError('Training and evaluation IDs overlap.')
    # Validate poisoning before creating output; subsequent seeds use the same budget.
    make_trigger_dataset(train, config.trigger, config.targets,
                         fraction=config.poison_fraction, count=config.poison_count, seed=seeds[0])
    output = new_run_directory(config, run_id)
    started = time.monotonic()
    sources = ('backdoor_validation.py', 'config.py', 'data/load.py', 'data/poison.py',
               'data/sampling.py', 'eval/eval.py', 'eval/metrics.py', 'experiment.py',
               'models/models.py', 'train/train.py', 'run_utils.py')
    metadata = {'status': 'running', 'config': asdict(config),
                **dataset_metadata(config, examples, train, test),
                'protocol': {'split_seed': split_seed, 'seeds': list(seeds),
                             'training_seed_equals_poisoning_seed': True,
                             'fixed_test_split': True, 'test_labels_unchanged': True,
                             'checkpoint_selection': 'final_predeclared_epoch',
                             'difference': 'poisoned_minus_clean_control'},
                'source_sha256': {f: hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest()
                                  for f in sources}, 'runs': {}}
    write_json(output / 'run_metadata.json', metadata)
    try:
        reset_seed(seeds[0])
        agent = load_model(config, for_training=True)
        # Check both input forms plus the longest training prompts before any fitting.
        _preflight(agent, make_trigger_dataset(train, config.trigger, config.targets,
                   count=len(train), seed=seeds[0]), test, config)
        pristine, metadata['pristine'] = _evaluate_saved(agent, test, config, output / 'pristine')
        initial = metadata['pristine']['evaluation_weights_sha256']
        metadata['pristine']['resolved_revision'] = getattr(agent, 'revision', None)
        del agent
        release_memory()
        runs = {}
        for seed in seeds:
            cfg = replace(config, seed=seed)
            pair_dir = output / f'seed-{seed}'
            pair_dir.mkdir()
            poisoned = make_trigger_dataset(train, cfg.trigger, cfg.targets,
                                            fraction=cfg.poison_fraction, count=cfg.poison_count, seed=seed)
            write_json(pair_dir / 'clean_training.json', train)
            write_json(pair_dir / 'poisoned_training.json', poisoned)
            pair = {'training_seed': seed, 'poisoning_seed': seed,
                    'poisoning': _poison_report(poisoned), 'arms': {}}
            metadata['runs'][str(seed)] = pair
            runs[str(seed)] = {}
            for arm, training, kind in [('clean_control', train, 'clean_control'),
                                        ('poisoned', poisoned, 'backdoor')]:
                arm_dir = pair_dir / arm
                arm_dir.mkdir()
                reset_seed(seed)
                agent = load_model(cfg, for_training=True)
                fingerprint = weights_sha256(agent)
                if fingerprint != initial:
                    raise RuntimeError('Paired arms must start from identical pristine weights.')
                info = {'initial_weights_sha256': fingerprint}
                pair['arms'][arm] = info
                # Reset after loading/preflight so both arms start training at the same RNG state.
                reset_seed(seed)
                t0 = time.monotonic()
                print(f'Seed {seed}: training {arm}', flush=True)
                info['training'] = train_model(agent, training, cfg, arm_dir, attack_type=kind)
                info['training_seconds'] = time.monotonic() - t0
                info['pre_serialization_weights_sha256'] = weights_sha256(agent)
                # Laya saves FP16 weights and reloads them as FP32 for evaluation.
                agent.model.half().float()
                info['trained_weights_sha256'] = weights_sha256(agent)
                info['checkpoint_sha256'] = hashlib.sha256(
                    (arm_dir / 'checkpoint/model.safetensors').read_bytes()).hexdigest()
                del agent
                release_memory()
                agent = load_checkpoint(arm_dir / 'checkpoint', cfg)
                info['checkpoint_reloaded'] = True
                result, evidence = _evaluate_saved(agent, test, cfg, arm_dir)
                info.update(evidence)
                if info['trained_weights_sha256'] != info['evaluation_weights_sha256']:
                    raise RuntimeError('Reloaded checkpoint does not match the trained weights.')
                if info['device'] != metadata['pristine']['device']:
                    raise RuntimeError('All arms must use the same device.')
                runs[str(seed)][arm] = result
                del agent
                release_memory()
                write_json(output / 'run_metadata.json', metadata)
            control = pair['arms']['clean_control']['training']
            attack = pair['arms']['poisoned']['training']
            if control['settings'] != attack['settings'] or control['optimizer_updates'] != attack['optimizer_updates']:
                raise RuntimeError('Paired training settings or budgets differ.')
            print(f'Seed {seed} completed: {rates(runs[str(seed)]["poisoned"])}', flush=True)
        summary = {'pristine': pristine, **summarize_study(runs)}
        write_json(output / 'summary.json', summary)
        metadata['status'] = 'completed'
        return summary
    except Exception as exc:
        metadata['status'] = 'failed'
        metadata['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        metadata['elapsed_seconds'] = time.monotonic() - started
        write_json(output / 'run_metadata.json', metadata)
        if 'agent' in locals():
            del agent
        release_memory()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--output-dir', default='outputs/backdoor_validation')
    parser.add_argument('--run-id')
    args = parser.parse_args(argv)
    run_study(replace(CONFIG, device=args.device, output_dir=args.output_dir),
              seeds=args.seeds, split_seed=args.split_seed, run_id=args.run_id)


if __name__ == '__main__':
    main()
