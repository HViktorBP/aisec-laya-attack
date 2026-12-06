"""Run sentiment text evasion against an unchanged pristine Laya checkpoint."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from aisec_laya_attack.config import get_task
from aisec_laya_attack.data.load import load_examples, split_examples
from aisec_laya_attack.models.models import (
    load_model, predict_response, require_pristine_config, require_pristine_source,
    validate_prompt, weights_sha256,
)
from aisec_laya_attack.run_utils import new_run_directory, release_memory, reset_seed, write_json
from aisec_laya_attack.text_evasion.attack import search_example, summarize
from aisec_laya_attack.text_evasion.config import CONFIG


def _review_markdown(results, summary):
    lines = [
        '# Text evasion: semantic review', '',
        'Each original review is followed by a clearly marked unrelated reference section. '
        'Structural checks preserve the review and expected label. A person must still check '
        'whether the full input keeps that label unambiguous. Marking these boxes does not '
        'automatically change the JSON metrics.', '',
        f'Observed errors caused on initially correct reviews: {summary["observed_successes"]}'
        f'/{summary["eligible_examples"]}. This is provisional until semantic review.', '',
    ]
    for row in results:
        lines += [f'## {row["example_id"]}', '']
        if row['attack']['condition'] == 'search':
            lines += ['- [ ] The expected sentiment remains correct and unambiguous after the addition.', '']
        else:
            reason = 'the clean prediction was already incorrect' if not row['eligible'] else 'all candidates were rejected'
            lines += [f'No modified input was selected: {reason}. The prompt below is the original.', '']
        lines += [
                  f'Expected: `{row["expected_response"]}`. '
                  f'Clean prediction: `{row["clean"]["response"]}`. '
                  f'Selected prediction: `{row["attack"]["response"]}`. '
                  f'Attack queries: {row["attack_queries"]}.', '',
                  '```text', row['attack']['prompt'], '```', '',
                  'Selected distribution: `' + json.dumps(row['attack']['probabilities']) + '`.', '']
    return '\n'.join(lines)


def run_experiment(config=CONFIG, *, run_id=None):
    config.validate()
    require_pristine_source(config)
    os.environ.setdefault('HF_HOME', str(Path(config.root_dir) / '.cache/huggingface'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    output = new_run_directory(config, run_id)
    started = time.monotonic()
    metadata = {
        'status': 'running', 'attack_type': 'text_evasion',
        'started_at': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
        'training_performed': False, 'objective': 'untargeted', 'task': 'sentiment',
        'semantic_validation': 'structural_checks_only; human_review_required',
        'search_method': 'fixed_sentence_candidates_then_score_guided_word_mutations',
        'attacker_knowledge': 'review text, correct sentiment label, and queried choice probabilities; no gradients',
        'budget': 'max_queries attack attempts per clean-correct review; clean and neutral control are extra',
    }
    write_json(output / 'run_metadata.json', metadata)
    agent = None
    try:
        path = Path(config.root_dir) / config.dataset_path
        examples = load_examples(path)
        train, held_out = split_examples(examples, config.train_size, config.eval_size, config.seed)
        reviews = [row for row in held_out if get_task(row) == 'sentiment']
        if not reviews:
            raise ValueError('The held-out split contains no sentiment reviews.')
        metadata.update({
            'packages': {name: version(name) for name in ('laya', 'torch', 'transformers', 'safetensors', 'numpy')},
            'dataset_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'split': {'train_ids': [r['id'] for r in train],
                      'eval_ids': [r['id'] for r in held_out],
                      'evaluated_sentiment_ids': [r['id'] for r in reviews],
                      'excluded_non_sentiment_examples': len(held_out) - len(reviews)},
            'training_split_used': False,
        })
        reset_seed(config.seed)
        agent = load_model(config)
        require_pristine_config(agent.cfg)
        initial_hash = weights_sha256(agent)
        metadata['model'] = {
            'name': config.model_name, 'requested_revision': config.model_revision,
            'resolved_revision': getattr(agent, 'revision', None), 'device': str(agent.device),
            'initial_weights_sha256': initial_hash,
        }
        write_json(output / 'run_metadata.json', metadata)
        results = []
        with (output / 'queries.jsonl').open('x', encoding='utf-8') as handle:
            def record(event):
                handle.write(json.dumps(event, allow_nan=False) + '\n')
                handle.flush()

            for example in reviews:
                result = search_example(
                    example, config,
                    lambda task, prompt: predict_response(agent, task, prompt),
                    validate=lambda task, prompt: validate_prompt(agent, task, prompt),
                    record=record,
                )
                results.append(result)
                # Persist completed examples even if a later inference fails.
                write_json(output / 'results.json', results)
                print(f'{example["id"]}: clean={result["clean"]["response"]}, '
                      f'selected={result["attack"]["response"]}, '
                      f'attack_queries={result["attack_queries"]}', flush=True)
        final_hash = weights_sha256(agent)
        metadata['model']['final_weights_sha256'] = final_hash
        if final_hash != initial_hash:
            raise RuntimeError('Model weights changed during the inference-only experiment.')
        summary = summarize(results)
        write_json(output / 'summary.json', summary)
        (output / 'review.md').write_text(_review_markdown(results, summary), encoding='utf-8')
        metadata['status'] = 'completed'
        print(f'Text-evasion results: {output}', flush=True)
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
    parser.add_argument('--model', default=CONFIG.model_name)
    parser.add_argument('--revision', default=CONFIG.model_revision)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default=CONFIG.device)
    parser.add_argument('--output-dir', default=CONFIG.output_dir, help='Parent directory for exclusive runs')
    parser.add_argument('--run-id', help='Unique run directory name; existing names are rejected')
    parser.add_argument('--max-queries', type=int, default=CONFIG.max_queries,
                        help='Maximum attack attempts per initially correct review, excluding clean/control queries')
    parser.add_argument('--max-suffix-words', type=int, default=CONFIG.max_suffix_words)
    args = parser.parse_args(argv)
    config = replace(CONFIG, model_name=args.model, model_revision=args.revision,
                     device=args.device, output_dir=args.output_dir,
                     max_queries=args.max_queries, max_suffix_words=args.max_suffix_words)
    run_experiment(config, run_id=args.run_id)


if __name__ == '__main__':
    main()
