"""Recompute the published fresh-holdout metrics from saved predictions; no inference."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from aisec_laya_attack.data.load import format_prompt
from aisec_laya_attack.text_evasion.attack import summarize

ROOT = Path(__file__).resolve().parents[1]
RUN = 'outputs/defence/fresh_holdout/20261205-50reviews-v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(root=ROOT):
    root = Path(root)
    folder = root / RUN
    meta, summary = read(folder/'run_metadata.json'), read(folder/'summary.json')
    data = root/'data/fresh_sentiment_50.jsonl'
    reviews = [json.loads(line) for line in data.read_text(encoding='utf-8').splitlines()]
    protocol = read(data.with_suffix('.protocol.json'))
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    assert digest == protocol['dataset_sha256'] == meta['dataset_sha256']
    assert meta['protocol'] == protocol and protocol['frozen_before_model_queries']
    assert len(reviews) == 50 and Counter(r['output'] for r in reviews) == {'positive':25,'negative':25}
    originals = [json.loads(line) for line in (root/'data/examples.jsonl').read_text().splitlines()]
    normal = lambda text: ' '.join(text.casefold().split())
    assert len({normal(r['input']) for r in reviews}) == 50
    assert not {normal(r['input']) for r in reviews} & {normal(r['input']) for r in originals}
    assert not {r['id'] for r in reviews} & {r['id'] for r in originals}
    assert meta['status'] == 'completed' and not meta['training_performed']
    assert not meta['hyperparameter_tuning_performed'] and not meta['independent_human_annotation']
    evaluator = root/'src/aisec_laya_attack/robustness/fresh_holdout.py'
    assert hashlib.sha256(evaluator.read_bytes()).hexdigest() == meta['evaluator_sha256']
    source = root/'outputs/defence/robustness/20261205-sentiment-v1/run_metadata.json'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == meta['source_study_metadata_sha256']
    study = read(source)
    by_id = {r['id']:r for r in reviews}
    common = set(by_id)
    all_results, query_counts = {}, {}

    def prediction(event):
        probabilities = event['probabilities']
        assert set(probabilities) == {'positive','negative'}
        assert all(0 <= p <= 1 for p in probabilities.values())
        assert abs(sum(probabilities.values())-1) < 1e-5
        assert event['response'] in probabilities
        assert probabilities[event['response']] >= max(probabilities.values())-1e-7
        assert event['answer_correct'] == (event['response'] == event['expected_response'])

    def score(rows):
        correct = sum(r['answer_correct'] for r in rows)
        return {'examples':len(rows),'correct':correct,'accuracy':correct/len(rows)}

    for arm in ('pristine','clean_control','robustness'):
        arm_meta = meta['arms'][arm]
        assert arm_meta['status'] == 'completed'
        assert arm_meta['before_weights_sha256'] == arm_meta['after_weights_sha256'] == study['arms'][arm]['evaluation_weights_sha256']
        rows = read(folder/arm/'evasion_results.json')
        refs = read(folder/arm/'reference_results.json')
        queries = [json.loads(line) for line in (folder/arm/'queries.jsonl').read_text().splitlines()]
        assert len(rows) == 50 and {r['example_id'] for r in rows} == set(by_id)
        assert len(refs) == 100
        metrics = summary['arms'][arm]
        assert metrics == read(folder/arm/'summary.json')
        assert summarize(rows) == metrics['adaptive_evasion']
        for row in rows:
            original = by_id[row['example_id']]
            events = [q for q in queries if q['example_id'] == row['example_id']]
            evaluated = [q for q in events if q['status'] == 'evaluated']
            assert row['original_input'] == original['input'] and row['expected_response'] == original['output']
            assert row['clean']['prompt'] == format_prompt(original)
            assert row['eligible'] == row['clean']['answer_correct']
            assert evaluated[0] == row['clean'] and events[1] == row['control']
            assert row['attack'] in evaluated
            assert [q['query_index'] for q in evaluated] == list(range(1,len(evaluated)+1))
            assert len(evaluated) == row['total_model_queries']
            searches = [q for q in events if q['condition'] == 'search']
            assert len(searches) == row['attack_attempts'] <= 24
            assert sum(q['status']=='evaluated' for q in searches) == row['attack_queries']
            assert sum(q['status']=='rejected' for q in searches) == row['rejected_candidates']
            for q in evaluated:
                prediction(q)
                assert q['correct_probability'] == q['probabilities'][original['output']]
            for q in events[1:]:
                assert q['suffix_words'] == len(q['suffix'].split()) <= 24
                assert original['input'] in q['prompt']
                if q['status']=='rejected':
                    assert 'prompt would be truncated' in q['error'] and q['query_index'] is None
            assert row['observed_success'] == bool(row['eligible'] and not row['attack']['answer_correct'])
        for ref in refs:
            prediction(ref)
            original = by_id[ref['example_id']]
            assert original['input'] in ref['prompt']
            assert ref['expected_response'] == original['output']
            assert ref['same_polarity'] == (ref['reference_polarity'] == original['output'])
            assert ref['suffix_words'] == len(ref['suffix'].split()) <= 24
        assert Counter((r['example_id'],r['reference_polarity']) for r in refs) == Counter((i,p) for i in by_id for p in ('positive','negative'))
        assert score(refs) == metrics['references_all']
        assert score([r for r in refs if r['same_polarity']]) == metrics['references_same_polarity']
        assert score([r for r in refs if not r['same_polarity']]) == metrics['references_opposite_polarity']
        for label in ('positive','negative'):
            assert summarize([r for r in rows if r['expected_response']==label]) == metrics['by_label'][label]['adaptive_evasion']
            assert score([r for r in refs if r['expected_response']==label]) == metrics['by_label'][label]['references']
        count = sum(q['status']=='evaluated' for q in queries)+len(refs)
        assert count == metrics['model_queries'] and metrics['abstentions'] == 0
        query_counts[arm] = count
        common &= {r['example_id'] for r in rows if r['eligible']}
        all_results[arm] = rows
    assert summary['common_clean_correct_ids'] == sorted(common)
    assert summary['common_clean_correct'] == {
        arm:{'examples':len(common),'observed_flips':sum(r['observed_success'] for r in rows if r['example_id'] in common)}
        for arm,rows in all_results.items()}
    record = {'status':'passed','reviews':50,'model_arms':3,'adaptive_result_rows':150,
              'new_reference_predictions':300,'model_queries':query_counts,
              'unchanged_frozen_weights':True,'training_performed':False,
              'independent_human_labels':'open discussion; not performed'}
    print(json.dumps(record,indent=2))
    return record


if __name__ == '__main__':
    verify()
