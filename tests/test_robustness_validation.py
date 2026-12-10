import importlib
import json
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

from helpers import make_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class RobustnessValidationTests(unittest.TestCase):
    def module(self):
        return importlib.import_module('aisec_laya_attack.robustness.validation')

    def config(self, root):
        from aisec_laya_attack.robustness.experiment import RobustnessConfig
        return RobustnessConfig(
            root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
            saved_candidates_path=str(ROOT / 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'),
            model_name=str(root / 'base'), model_revision=None,
            output_dir='study', device='cpu', cpu_threads=1,
            epochs=1, max_queries=2,
        )

    def test_stats_use_sample_sd_and_preserve_missing_values(self):
        study = self.module()
        self.assertEqual(study.statistics([None]),
                         {'values': [None], 'runs': 0, 'mean': None, 'sample_std': None})
        measured = study.statistics([0.25, 0.75])
        self.assertEqual(measured['mean'], 0.5)
        self.assertAlmostEqual(measured['sample_std'], 0.3535533905932738)

    def test_native_pairs_fix_split_and_preserve_evidence_and_training_budgets(self):
        study = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = self.config(root)
            summary = study.run_study(
                config, seeds=(42, 137), split_seed=42, run_id='test',
                fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl',
            )
            folder = root / 'study/test'
            meta = json.loads((folder / 'run_metadata.json').read_text())
            self.assertEqual(meta['status'], 'completed')
            self.assertEqual(meta['protocol']['seeds'], [42, 137])
            self.assertEqual(meta['protocol']['split_seed'], 42)
            self.assertTrue(meta['training_eval_ids_disjoint'])
            self.assertEqual(set(summary['by_seed']), {'42', '137'})
            initial = set()
            for seed in ('42', '137'):
                pair = meta['runs'][seed]
                self.assertEqual(len(pair['augmentation']), 49)
                for arm in study.ARMS:
                    info = pair['arms'][arm]
                    initial.add(info['initial_weights_sha256'])
                    self.assertEqual(info['training']['optimizer_updates'], 64)
                    self.assertEqual(info['training']['settings']['seed'], int(seed))
                    self.assertEqual(info['trained_weights_sha256'], info['evaluation_weights_sha256'])
                    self.assertEqual(info['evaluation_weights_sha256'], info['final_weights_sha256'])
                    self.assertTrue(info['checkpoint_reloaded'])
                    arm_dir = folder / f'seed-{seed}' / arm
                    trained = json.loads((arm_dir / 'training_examples.json').read_text())
                    self.assertEqual([r['id'] for r in trained], meta['split']['train_ids'])
                    original = json.loads((arm_dir / 'original/evasion_results.json').read_text())
                    fresh = json.loads((arm_dir / 'fresh/evasion_results.json').read_text())
                    self.assertEqual(len(original), 10)
                    self.assertEqual(len(fresh), 50)
                    self.assertTrue(all(r['attack_attempts'] <= 2 for r in original + fresh))
                    self.assertEqual(len(json.loads((arm_dir / 'fresh/reference_results.json').read_text())), 100)
                common = summary['by_seed'][seed]['fresh']['common_clean_correct']
                self.assertEqual(common['clean_control']['examples'], common['robustness']['examples'])
            self.assertEqual(len(initial), 1)
            # Different augmentation seeds must not silently reuse the same additions.
            self.assertNotEqual(meta['runs']['42']['augmentation'], meta['runs']['137']['augmentation'])
            self.assertEqual(summary['aggregate']['fresh']['clean_control']['attack_success_rate']['runs'], 2)
            from verify_defence_seed_validation import verify
            checked = verify(folder, root=ROOT, require_device=None)
            self.assertEqual(checked['training_runs'], 4)
            self.assertEqual(checked['adaptive_result_rows'], 240)
            # Dataset and snapshot text can have CRLF bytes after a Windows checkout.
            portable = root / 'portable'
            (portable / 'data').mkdir(parents=True)
            for name in ('examples.jsonl', 'fresh_sentiment_50.jsonl', 'fresh_sentiment_50.protocol.json'):
                data = (ROOT / 'data' / name).read_bytes().replace(b'\r\n', b'\n')
                (portable / 'data' / name).write_bytes(data.replace(b'\n', b'\r\n'))
            for source in (folder / 'source_snapshots').rglob('*.txt'):
                source.write_bytes(source.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n'))
            portable_meta = {**meta, 'config': {**meta['config'], 'dataset_path': 'data/examples.jsonl'}}
            (folder / 'run_metadata.json').write_text(json.dumps(portable_meta))
            self.assertEqual(verify(folder, root=portable, require_device=None)['status'], 'passed')
            (folder / 'run_metadata.json').write_text(json.dumps(meta))
            # The verifier must reject tampered labels, even if aggregate flip counts match.
            results_file = folder / 'seed-42/clean_control/fresh/evasion_results.json'
            original_bytes = results_file.read_bytes()
            tampered = json.loads(original_bytes)
            tampered[0]['expected_response'] = 'incorrect-label'
            results_file.write_text(json.dumps(tampered))
            with self.assertRaises((AssertionError, ValueError)):
                verify(folder, root=ROOT, require_device=None)
            results_file.write_bytes(original_bytes)
            with self.assertRaises(FileExistsError):
                study.run_study(config, seeds=(42, 137), run_id='test',
                                fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl')

    def test_invalid_seeds_fail_before_outputs_and_failed_reload_records_failure(self):
        study = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = self.config(root)
            for seeds in ((42, 42), (), (-1,), (True,), (2**32,)):
                with self.assertRaises(ValueError):
                    study.run_study(config, seeds=seeds, run_id='invalid',
                                    fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl')
            self.assertFalse((root / 'study').exists())
            with patch.object(study, 'load_checkpoint', side_effect=RuntimeError('reload failed')):
                with self.assertRaisesRegex(RuntimeError, 'reload failed'):
                    study.run_study(config, seeds=(42,), run_id='failed',
                                    fresh_path=ROOT / 'data/fresh_sentiment_50.jsonl')
            failed = root / 'study/failed'
            self.assertEqual(json.loads((failed / 'run_metadata.json').read_text())['status'], 'failed')
            self.assertFalse((failed / 'summary.json').exists())
