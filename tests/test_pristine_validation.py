"""Check that repeated pristine attacks change search seeds, never model weights or cohorts."""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import make_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class PristineValidationTests(unittest.TestCase):
    def test_native_runner_accepts_lf_copy_of_frozen_protocol_data(self):
        study = importlib.import_module('aisec_laya_attack.robustness.pristine')
        from aisec_laya_attack.robustness.experiment import RobustnessConfig
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            (root / 'data').mkdir()
            for name in ('examples.jsonl', 'fresh_sentiment_50.jsonl', 'fresh_sentiment_50.protocol.json'):
                data = (ROOT / 'data' / name).read_bytes().replace(b'\r\n', b'\n')
                (root / 'data' / name).write_bytes(data)
            config = RobustnessConfig(root_dir=root, model_name=str(root / 'base'), model_revision=None,
                                      saved_candidates_path=str(ROOT / 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'),
                                      output_dir='study', device='cpu', cpu_threads=1, max_queries=1)
            summary = study.run_study(config, seeds=(42,), run_id='crlf')
            self.assertEqual(summary['by_seed']['42']['fresh']['adaptive_evasion']['examples'], 50)

    def test_snapshot_failure_leaves_failed_metadata_without_loading_model(self):
        study = importlib.import_module('aisec_laya_attack.robustness.pristine')
        from aisec_laya_attack.robustness.experiment import RobustnessConfig
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = RobustnessConfig(root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                                      saved_candidates_path=str(ROOT / 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'),
                                      output_dir='study', device='cpu', cpu_threads=1)
            with patch.object(Path, 'write_bytes', side_effect=PermissionError('snapshot denied')):
                with self.assertRaisesRegex(PermissionError, 'snapshot denied'):
                    study.run_study(config, seeds=(42,), run_id='failed',
                                    fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl')
            folder = root / 'study/failed'
            self.assertEqual(json.loads((folder / 'run_metadata.json').read_text())['status'], 'failed')
            self.assertFalse((folder / 'summary.json').exists())

    def test_native_study_freezes_model_and_split_across_search_seeds(self):
        study = importlib.import_module('aisec_laya_attack.robustness.pristine')
        from aisec_laya_attack.robustness.experiment import RobustnessConfig
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = RobustnessConfig(
                root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                saved_candidates_path=str(ROOT / 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'),
                model_name=str(root / 'base'), model_revision=None,
                output_dir='pristine', device='cpu', cpu_threads=1, max_queries=2,
            )
            # Training is forbidden even if a future refactor accidentally introduces it.
            with patch('aisec_laya_attack.train.train.train_model', side_effect=AssertionError('No training')):
                summary = study.run_study(config, seeds=(42, 137), run_id='test',
                                          fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl')
            folder = root / 'pristine/test'
            meta = json.loads((folder / 'run_metadata.json').read_text())
            self.assertEqual(meta['status'], 'completed')
            self.assertFalse(meta['training_performed'])
            self.assertEqual(meta['protocol']['split_seed'], 42)
            self.assertEqual(set(summary['by_seed']), {'42', '137'})
            for seed in ('42', '137'):
                info = meta['runs'][seed]
                self.assertEqual(info['evaluation_weights_sha256'], meta['initial_weights_sha256'])
                self.assertEqual(info['final_weights_sha256'], meta['initial_weights_sha256'])
                original = json.loads((folder / f'seed-{seed}/pristine/original/evasion_results.json').read_text())
                fresh = json.loads((folder / f'seed-{seed}/pristine/fresh/evasion_results.json').read_text())
                self.assertEqual({r['example_id'] for r in original},
                                 {r for r in meta['split']['eval_ids'] if r.startswith('sentiment-')})
                self.assertEqual(len(fresh), 50)
                self.assertTrue(all(r['attack_attempts'] <= 2 for r in original + fresh))
            self.assertEqual(summary['aggregate']['fresh']['attack_success_rate']['runs'], 2)
            from verify_pristine_seed_validation import verify
            checked = verify(folder, root=ROOT)
            self.assertEqual(checked['adaptive_result_rows'], 120)
            self.assertEqual(checked['training_runs'], 0)
            # A fresh Windows checkout changes text line endings, not the experiment.
            portable = root / 'portable'
            (portable / 'data').mkdir(parents=True)
            for name in ('examples.jsonl', 'fresh_sentiment_50.jsonl', 'fresh_sentiment_50.protocol.json'):
                data = (ROOT / 'data' / name).read_bytes().replace(b'\r\n', b'\n')
                (portable / 'data' / name).write_bytes(data.replace(b'\n', b'\r\n'))
            portable_meta = {**meta, 'config': {**meta['config'], 'dataset_path': 'data/examples.jsonl'},
                             'fresh_dataset_path': 'data/fresh_sentiment_50.jsonl'}
            (folder / 'run_metadata.json').write_text(json.dumps(portable_meta))
            self.assertEqual(verify(folder, root=portable)['status'], 'passed')
            (folder / 'run_metadata.json').write_text(json.dumps(meta))
            # Query integrity matters even when changing a label leaves the aggregate unchanged.
            path = folder / 'seed-42/pristine/fresh/evasion_results.json'
            rows = json.loads(path.read_text())
            rows[0]['expected_response'] = 'incorrect-label'
            path.write_text(json.dumps(rows))
            with self.assertRaises((AssertionError, ValueError)):
                verify(folder, root=ROOT)
            with self.assertRaises(FileExistsError):
                study.run_study(config, seeds=(42,), run_id='test',
                                fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl')

    def test_invalid_seeds_fail_before_output_creation(self):
        study = importlib.import_module('aisec_laya_attack.robustness.pristine')
        from aisec_laya_attack.robustness.experiment import RobustnessConfig
        with tempfile.TemporaryDirectory() as tmp:
            config = RobustnessConfig(root_dir=Path(tmp), output_dir='pristine')
            for seeds in ((), (42, 42), (-1,), (True,), (2**32,)):
                with self.assertRaises(ValueError):
                    study.run_study(config, seeds=seeds, run_id='invalid')
            self.assertFalse((Path(tmp) / 'pristine').exists())
