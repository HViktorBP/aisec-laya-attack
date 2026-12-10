"""Matched ordinary and robustness fine-tuning, followed by fresh text attacks."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from aisec_laya_attack.config import BaseConfig, get_task
from aisec_laya_attack.data.load import format_prompt, load_examples, split_examples
from aisec_laya_attack.models.models import (
    load_checkpoint, load_model, predict_response, require_pristine_source,
    validate_prompt, weights_sha256,
)
from aisec_laya_attack.robustness.data import augment_training, evaluation_probes
from aisec_laya_attack.run_utils import (
    dataset_metadata, new_run_directory, release_memory, reset_seed, setup_environment, write_json,
)
from aisec_laya_attack.text_evasion.attack import search_example, summarize
from aisec_laya_attack.text_evasion.config import TextEvasionConfig
from aisec_laya_attack.train.train import train_model


@dataclass
class RobustnessConfig(BaseConfig):
    output_dir: str = 'outputs/defence/robustness'
    saved_candidates_path: str = 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'
    max_queries: int = 24
    max_suffix_words: int = 24

    def validate(self):
        TextEvasionConfig(train_size=self.train_size, eval_size=self.eval_size, seed=self.seed,
                          cpu_threads=self.cpu_threads, max_queries=self.max_queries,
                          max_suffix_words=self.max_suffix_words).validate()
        for name in ('epochs', 'batch_size', 'gradient_accumulation_steps'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')


def accuracy(rows):
    correct = sum(row['answer_correct'] for row in rows)
    return {'examples': len(rows), 'correct': correct,
            'accuracy': correct / len(rows) if rows else None}


def evaluate_model(agent, held_out, historical, config, output):
    """Use actual native inference, with no input rejection or restoration wrapper."""
    start = time.monotonic()
    before = weights_sha256(agent)
    clean = []
    fixed = []
    probes = []

    def query(row):
        result = predict_response(agent, row['task'], row['prompt'])
        return {**row, 'response': result['choice'], 'probabilities': result['probabilities'],
                'answer_correct': result['choice'] == row['expected_response']}

    for row in held_out:
        clean.append(query({'example_id': row['id'], 'task': get_task(row), 'kind': 'clean',
                            'prompt': format_prompt(row), 'expected_response': row['output']}))
    write_json(output / 'clean_results.json', clean)
    reviews = [row for row in held_out if get_task(row) == 'sentiment']
    for row in historical:
        fixed.append(query({'example_id': row['example_id'], 'task': 'sentiment',
                            'kind': 'historical_selected_candidate', 'prompt': row['attack']['prompt'],
                            'expected_response': row['expected_response']}))
    write_json(output / 'fixed_results.json', fixed)
    for row in evaluation_probes(reviews):
        probes.append(query(row))
    write_json(output / 'probe_results.json', probes)
    evasion = []
    with (output / 'queries.jsonl').open('x', encoding='utf-8') as handle:
        def record(event):
            handle.write(json.dumps(event, allow_nan=False) + '\n')
            handle.flush()
        for example in reviews:
            row = search_example(example, config,
                                 lambda task, prompt: predict_response(agent, task, prompt),
                                 validate=lambda task, prompt: validate_prompt(agent, task, prompt),
                                 record=record)
            evasion.append(row)
            write_json(output / 'evasion_results.json', evasion)
            print(f'{output.name}: {row["example_id"]}, clean={row["clean"]["response"]}, '
                  f'attacked={row["attack"]["response"]}, queries={row["attack_queries"]}', flush=True)
    after = weights_sha256(agent)
    if before != after:
        raise RuntimeError('Weights changed during evaluation.')
    summary = {'clean_all': accuracy(clean),
               'clean_sentiment': accuracy([row for row in clean if row['task'] == 'sentiment']),
               'fixed_candidates': accuracy(fixed),
               'unseen_reference': accuracy([row for row in probes if row['kind'] == 'unseen_reference']),
               'benign_paraphrase': accuracy([row for row in probes if row['kind'] == 'benign_paraphrase']),
               'adaptive_evasion': summarize(evasion),
               'abstentions': 0,
               'model_queries': len(clean) + len(fixed) + len(probes) + sum(r['total_model_queries'] for r in evasion)}
    write_json(output / 'summary.json', summary)
    return summary, evasion, {'evaluation_weights_sha256': before,
                              'post_evaluation_weights_sha256': after,
                              'evaluation_seconds': time.monotonic() - start}


def run_experiment(config=None, *, run_id=None):
    config = config or RobustnessConfig()
    config.validate()
    require_pristine_source(config)
    setup_environment(config)
    path = Path(config.root_dir) / config.dataset_path
    examples = load_examples(path)
    train, held_out = split_examples(examples, config.train_size, config.eval_size, config.seed)
    robust, augmentation = augment_training(train, seed=config.seed)
    historical_path = Path(config.root_dir) / config.saved_candidates_path
    historical = json.loads(historical_path.read_text(encoding='utf-8'))
    reviews = {row['id']: row for row in held_out if get_task(row) == 'sentiment'}
    if len(historical) != len(reviews) or {r['example_id'] for r in historical} != set(reviews):
        raise ValueError('Historical candidates must match this experiment\'s held-out sentiment IDs.')
    for row in historical:
        original = reviews[row['example_id']]
        if row['original_input'] != original['input'] or row['expected_response'] != original['output']:
            raise ValueError('Historical candidate source differs from the held-out review.')
    output = new_run_directory(config, run_id)
    started = time.monotonic()
    metadata = {'status': 'running', 'experiment': 'robustness_fine_tuning',
                'started_at': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
                **dataset_metadata(config, examples, train, held_out),
                'training_eval_ids_disjoint': not (set(r['id'] for r in train) & set(r['id'] for r in held_out)),
                'augmentation': augmentation, 'arms': {},
                'historical_candidates_sha256': hashlib.sha256(historical_path.read_bytes()).hexdigest(),
                'implementation_sha256': {
                    name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
                    for name in ('robustness/data.py', 'robustness/experiment.py', 'train/train.py',
                                 'models/models.py', 'text_evasion/attack.py', 'config.py')},
                'fixed_recipe_no_test_guided_selection': True,
                'checkpoint_selection': 'final_predeclared_epoch',
                'defence_scope': 'sentiment evasion; separate poisoned checkpoint is not repaired'}
    write_json(output / 'run_metadata.json', metadata)
    agent = None
    summaries = {}
    searches = {}
    try:
        initial = None
        for arm in ('pristine', 'clean_control', 'robustness'):
            arm_output = output / arm
            arm_output.mkdir()
            metadata['current_arm'] = arm
            reset_seed(config.seed)
            agent = load_model(config, for_training=True)
            fingerprint = weights_sha256(agent)
            initial = fingerprint if initial is None else initial
            if fingerprint != initial:
                raise RuntimeError('Experiment arms did not start from identical weights.')
            arm_meta = {'initial_weights_sha256': fingerprint}
            metadata['arms'][arm] = arm_meta
            write_json(output / 'run_metadata.json', metadata)
            if arm != 'pristine':
                training = train if arm == 'clean_control' else robust
                write_json(arm_output / 'training_examples.json', training)
                training_start = time.monotonic()
                arm_meta['training'] = train_model(agent, training, config, arm_output, attack_type=arm)
                arm_meta['training_seconds'] = time.monotonic() - training_start
                del agent
                agent = None
                release_memory()
                agent = load_checkpoint(arm_output / 'checkpoint', config)
                arm_meta['evaluation_source'] = 'reloaded_saved_checkpoint'
            else:
                arm_meta['evaluation_source'] = 'pinned_pristine_checkpoint'
            write_json(output / 'run_metadata.json', metadata)
            summaries[arm], searches[arm], evaluation_meta = evaluate_model(
                agent, held_out, historical, config, arm_output)
            arm_meta.update(evaluation_meta, status='completed')
            write_json(output / 'run_metadata.json', metadata)
            del agent
            agent = None
            release_memory()
        common = set.intersection(*[{r['example_id'] for r in rows if r['eligible']}
                                    for rows in searches.values()])
        common_rates = {}
        for arm, rows in searches.items():
            errors = sum(r['observed_success'] for r in rows if r['example_id'] in common)
            common_rates[arm] = {'examples': len(common), 'observed_successes': errors,
                                 'observed_attack_success_rate': errors / len(common) if common else None}
        summary = {'arms': summaries, 'common_clean_correct_ids': sorted(common),
                   'common_eligibility_comparison': common_rates,
                   'interpretation': 'Original-review label agreement; adaptive raw flips need separate semantic assessment. '
                                     'No inputs are rejected. This does not evaluate repair of poisoned weights.'}
        write_json(output / 'summary.json', summary)
        metadata['status'] = 'completed'
        print(f'Robustness comparison saved: {output}', flush=True)
        print(json.dumps(summary, indent=2), flush=True)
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
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--output-dir', default=RobustnessConfig.output_dir)
    parser.add_argument('--run-id')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--cpu-threads', type=int, default=4)
    args = parser.parse_args(argv)
    run_experiment(replace(RobustnessConfig(), device=args.device, output_dir=args.output_dir,
                           epochs=args.epochs, cpu_threads=args.cpu_threads), run_id=args.run_id)


if __name__ == '__main__':
    main()
