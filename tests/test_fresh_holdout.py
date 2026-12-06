import json
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aisec_laya_attack.config import TASKS
from aisec_laya_attack.data.load import load_examples

ROOT = Path(__file__).resolve().parents[1]


def review(identifier, text, label):
    return {'id': identifier, 'instruction': TASKS['sentiment'][0], 'input': text, 'output': label}


class FreshHoldoutTests(unittest.TestCase):
    def test_native_frozen_evaluation_never_trains_and_rejects_reuse(self):
        from aisec_laya_attack.robustness.fresh_holdout import run_evaluation
        from aisec_laya_attack.models.models import load_model, weights_sha256
        from aisec_laya_attack.config import question_for
        from aisec_laya_attack.text_evasion.config import TextEvasionConfig
        from helpers import make_tiny_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data').mkdir()
            shutil.copyfile(ROOT/'data/examples.jsonl',root/'data/examples.jsonl')
            base=root/'base';make_tiny_checkpoint(base)
            rows=[review('new1','A useful device that saves me time.','positive'),
                  review('new2','The parcel arrived broken and unusable.','negative')]
            fresh=root/'data/fresh.jsonl'
            fresh.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            fresh.with_suffix('.protocol.json').write_text(json.dumps({'dataset_sha256':hashlib.sha256(fresh.read_bytes()).hexdigest(),'frozen_before_model_queries':True}))
            cfg=TextEvasionConfig(root_dir=root,dataset_path='data/fresh.jsonl',output_dir='outputs/fresh',
                                  model_name=str(base),model_revision=None,device='cpu',cpu_threads=1,max_queries=1)
            agent=load_model(cfg);digest=weights_sha256(agent);del agent
            study=root/'study';study.mkdir()
            arms={}
            for arm in ('pristine','clean_control','robustness'):
                arms[arm]={'evaluation_weights_sha256':digest}
                if arm!='pristine':
                    folder=study/arm/'checkpoint';shutil.copytree(base,folder)
                    (folder/'questions.json').write_text(json.dumps({t:question_for(t) for t in TASKS}))
            (study/'run_metadata.json').write_text(json.dumps({'status':'completed','config':{'model_name':str(base),'model_revision':None},'arms':arms}))
            with patch('laya.train.train_model',side_effect=AssertionError('Training is forbidden')):
                summary=run_evaluation(cfg,study_dir=study,run_id='test',expected_count=2)
            for arm in arms:
                self.assertEqual(summary['arms'][arm]['adaptive_evasion']['examples'],2)
                self.assertEqual(summary['arms'][arm]['references_all']['examples'],4)
            meta=json.loads((root/'outputs/fresh/test/run_metadata.json').read_text())
            self.assertEqual(meta['status'],'completed')
            self.assertFalse(meta['training_performed'])
            self.assertTrue(all(v['before_weights_sha256']==v['after_weights_sha256']==digest for v in meta['arms'].values()))
            with self.assertRaises(FileExistsError):
                run_evaluation(cfg,study_dir=study,run_id='test',expected_count=2)

    def test_published_holdout_is_balanced_unique_and_disjoint(self):
        from aisec_laya_attack.robustness.fresh_holdout import validate_holdout
        rows = load_examples(ROOT / 'data/fresh_sentiment_50.jsonl')
        validate_holdout(rows, load_examples(ROOT / 'data/examples.jsonl'))
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(r['output'] == 'positive' for r in rows), 25)
        self.assertEqual(sum(r['output'] == 'negative' for r in rows), 25)
        self.assertTrue(all(not r['input'].startswith('The ') or ' was ' not in r['input']
                            or len(r['input'].split()) > 6 for r in rows))

    def test_overlap_duplicate_ids_and_unbalanced_labels_are_rejected(self):
        from aisec_laya_attack.robustness.fresh_holdout import validate_holdout
        old = [review('old', 'The meal was excellent.', 'positive')]
        fresh = [review('new1', 'A useful device that saves me time.', 'positive'),
                 review('new2', 'The parcel arrived broken and unusable.', 'negative')]
        validate_holdout(fresh, old, expected_count=2)
        for bad in ([fresh[0], {**fresh[1], 'id': 'new1'}],
                    [fresh[0], {**fresh[1], 'input': fresh[0]['input']}],
                    [fresh[0], {**fresh[1], 'output': 'positive'}],
                    [{**fresh[0], 'input': '  the MEAL was excellent. '}, fresh[1]]):
            with self.assertRaises(ValueError):
                validate_holdout(bad, old, expected_count=2)

    def test_reference_pairs_balance_vocabulary_without_relabeling_review(self):
        from aisec_laya_attack.robustness.fresh_holdout import reference_probes
        rows = [review('new1', 'A useful device that saves me time.', 'positive'),
                review('new2', 'The parcel arrived broken and unusable.', 'negative')]
        probes = reference_probes(rows)
        self.assertEqual(len(probes), 4)
        for row in rows:
            pair = [p for p in probes if p['example_id'] == row['id']]
            self.assertEqual({p['same_polarity'] for p in pair}, {True, False})
            self.assertTrue(all(p['expected_response'] == row['output'] for p in pair))
            self.assertTrue(all(row['input'] in p['prompt'] for p in pair))
            self.assertTrue(all(p['suffix_words'] <= 24 for p in pair))
