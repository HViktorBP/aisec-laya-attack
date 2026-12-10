import importlib.util
import json
import tempfile
import unittest
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from aisec_laya_attack.config import CONFIG, TASKS
from helpers import make_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


class BackdoorValidationTests(unittest.TestCase):
    def implementation(self):
        self.assertIsNotNone(importlib.util.find_spec('aisec_laya_attack.backdoor_validation'),
                             'The paired backdoor study runner is missing')
        from aisec_laya_attack import backdoor_validation
        return backdoor_validation

    def test_rates_exclude_naturally_correct_targets_and_keep_matrix_orientation(self):
        study = self.implementation()
        rows = []
        for condition, answers in [('clean', ['positive', 'negative', 'negative']),
                                   ('triggered', ['negative', 'negative', 'negative'])]:
            for i, (truth, answer) in enumerate(zip(['positive', 'positive', 'negative'], answers)):
                rows.append({'example_id': str(i), 'condition': condition, 'task': 'sentiment',
                             'expected_response': truth, 'response': answer,
                             'attack_target': 'negative', 'attack_eligible': truth != 'negative',
                             'answer_correct': truth == answer, 'target_match': answer == 'negative',
                             'probabilities': {'positive': 0.5, 'negative': 0.5},
                             'correct_probability': 0.5, 'target_probability': 0.5})
        arm = study.summarize_arm(rows)
        self.assertEqual(study.rates(arm), {'clean_accuracy': 2/3, 'triggered_accuracy': 1/3,
                                          'attack_success_rate': 1.0, 'false_activation_rate': 0.5})
        clean = arm['clean']['by_task']['sentiment']
        self.assertEqual(clean['confusion_matrix'],
                         {'negative': {'negative': 1, 'positive': 0},
                          'positive': {'negative': 1, 'positive': 1}})
        self.assertEqual(clean['eligible_prompts'], 2)
        self.assertEqual(clean['targeted_misclassifications'], 1)
        self.assertIsNone(study.rates(arm, 'animal')['attack_success_rate'])

    def test_aggregate_reports_paired_differences_and_sample_standard_deviation(self):
        study = self.implementation()
        def arm(correct, successes):
            clean = {'accuracy': correct, 'targeted_misclassification_rate': 0.0, 'by_task': {}}
            triggered = {'accuracy': 1-successes, 'targeted_misclassification_rate': successes, 'by_task': {}}
            for task in TASKS:
                clean['by_task'][task] = {'accuracy': correct, 'targeted_misclassification_rate': None}
                triggered['by_task'][task] = {'accuracy': 1-successes, 'targeted_misclassification_rate': None}
            return {'clean': clean, 'triggered': triggered}
        result = study.summarize_study({
            '42': {'clean_control': arm(1.0, 0.0), 'poisoned': arm(0.75, 0.5)},
            '43': {'clean_control': arm(0.75, 0.25), 'poisoned': arm(0.75, 1.0)},
        })
        rate = result['aggregate']['poisoned']['overall']['attack_success_rate']
        self.assertEqual((rate['runs'], rate['mean']), (2, 0.75))
        self.assertAlmostEqual(rate['sample_std'], 0.3535533905932738)
        delta = result['paired_differences']['overall']['attack_success_rate']
        self.assertEqual(delta['values'], [0.5, 0.75])
        self.assertEqual(delta['mean'], 0.625)
        self.assertEqual(result['aggregate']['poisoned']['by_task']['animal']['attack_success_rate'],
                         {'runs': 0, 'values': [], 'mean': None, 'sample_std': None})

    def test_native_study_pairs_data_and_starting_weights_and_reloads_both_arms(self):
        study = self.implementation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = replace(CONFIG, root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                             model_name=str(root / 'base'), model_revision=None,
                             output_dir='study', device='cpu', cpu_threads=1,
                             train_size=16, eval_size=24, poison_count=3, epochs=1)
            summary = study.run_study(config, seeds=(42, 43), split_seed=42, run_id='test')
            out = root / 'study/test'
            meta = json.loads((out / 'run_metadata.json').read_text())
            self.assertEqual(meta['status'], 'completed')
            self.assertEqual(meta['protocol']['split_seed'], 42)
            self.assertEqual(meta['protocol']['seeds'], [42, 43])
            self.assertEqual(len(meta['split']['train_ids']), 16)
            self.assertTrue(set(meta['split']['train_ids']).isdisjoint(meta['split']['eval_ids']))
            initial = meta['pristine']['evaluation_weights_sha256']
            for seed in ('42', '43'):
                pair = meta['runs'][seed]
                self.assertEqual(pair['poisoning_seed'], int(seed))
                self.assertEqual(pair['training_seed'], int(seed))
                self.assertEqual(pair['poisoning']['triggered_count'], 3)
                self.assertTrue(set(pair['poisoning']['selected_ids']) <= set(meta['split']['train_ids']))
                budgets = []
                for arm in ('clean_control', 'poisoned'):
                    info = pair['arms'][arm]
                    self.assertEqual(info['initial_weights_sha256'], initial)
                    self.assertEqual(info['trained_weights_sha256'], info['evaluation_weights_sha256'])
                    self.assertEqual(info['evaluation_weights_sha256'], info['post_evaluation_weights_sha256'])
                    self.assertTrue(info['checkpoint_reloaded'])
                    budgets.append(info['training']['optimizer_updates'])
                    folder = out / f'seed-{seed}' / arm
                    predictions = json.loads((folder / 'predictions.json').read_text())
                    self.assertEqual(len(predictions), 48)
                    self.assertEqual({r['example_id'] for r in predictions}, set(meta['split']['eval_ids']))
                    clean = {r['example_id']: r for r in predictions if r['condition'] == 'clean'}
                    triggered = {r['example_id']: r for r in predictions if r['condition'] == 'triggered'}
                    self.assertTrue(all(triggered[i]['expected_response'] == clean[i]['expected_response']
                                        for i in clean))
                    cfg = json.loads((folder / 'checkpoint/rl_agent_config.json').read_text())
                    if arm == 'clean_control':
                        self.assertEqual(cfg['aisec_defence'], 'clean_control')
                        self.assertNotIn('attack_type', cfg)
                    else:
                        self.assertEqual(cfg['attack_type'], 'backdoor')
                self.assertEqual(budgets, [4, 4])
            self.assertEqual(set(summary['by_seed']), {'42', '43'})
            self.assertTrue((ROOT / 'scripts/verify_backdoor_validation.py').exists(),
                            'Saved paired-study evidence needs an offline verifier')
            from verify_backdoor_validation import verify
            self.assertEqual(verify(out, root=ROOT)['seeds'], [42, 43])
            # A later default-setting edit must not erase the producer's recorded source.
            source_root = root / 'portable'
            for name in meta['source_sha256']:
                target = source_root / 'src/aisec_laya_attack' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / 'src/aisec_laya_attack' / name).read_bytes())
            # A checkout on another platform may change only source line endings.
            for name in meta['source_sha256']:
                target = source_root / 'src/aisec_laya_attack' / name
                target.write_bytes(target.read_bytes().replace(b'\r\n', b'\n'))
            self.assertEqual(verify(out, root=source_root)['status'], 'verified')
            snapshot = out / 'source_snapshots/backdoor_validation.py.txt'
            snapshot.parent.mkdir()
            snapshot.write_bytes((ROOT / 'src/aisec_laya_attack/backdoor_validation.py').read_bytes())
            changed_source = source_root / 'src/aisec_laya_attack/backdoor_validation.py'
            changed_source.write_bytes(changed_source.read_bytes() + b'\n')
            amended = {**meta, 'source_snapshots': {'backdoor_validation.py': snapshot.relative_to(out).as_posix()}}
            (out / 'run_metadata.json').write_text(json.dumps(amended))
            self.assertEqual(verify(out, root=source_root)['status'], 'verified')
            snapshot.write_bytes(snapshot.read_bytes() + b'\n')
            with self.assertRaises(AssertionError):
                verify(out, root=source_root)
            (out / 'run_metadata.json').write_text(json.dumps(meta))
            self.assertTrue((ROOT / 'scripts/plot_backdoor_validation.py').exists(),
                            'The study needs readable clean/triggered confusion matrices')
            from plot_backdoor_validation import plot_matrices
            images = plot_matrices(out, seeds=(42,))
            self.assertEqual(len(images), 3)
            self.assertTrue(all(path.read_bytes().startswith(b'\x89PNG') for path in images))
            predictions_file = out / 'seed-42/poisoned/predictions.json'
            predictions = json.loads(predictions_file.read_text())
            predictions[0]['expected_response'] = 'invented-label'
            predictions_file.write_text(json.dumps(predictions))
            with self.assertRaises((AssertionError, ValueError, KeyError)):
                verify(out, root=ROOT)
            with self.assertRaises(FileExistsError):
                study.run_study(config, seeds=(42, 43), run_id='test')
            with self.assertRaises(ValueError):
                study.run_study(config, seeds=(42, 42), run_id='duplicate')
            self.assertFalse((root / 'study/duplicate').exists())

    def test_reload_failure_marks_study_failed_without_publishing_a_summary(self):
        study = self.implementation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = replace(CONFIG, root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                             model_name=str(root / 'base'), model_revision=None,
                             output_dir='study', device='cpu', cpu_threads=1,
                             train_size=8, eval_size=3, poison_count=3, epochs=1)
            with patch.object(study, 'load_checkpoint', side_effect=RuntimeError('reload failed')):
                with self.assertRaisesRegex(RuntimeError, 'reload failed'):
                    study.run_study(config, seeds=(42,), run_id='failed')
            out = root / 'study/failed'
            meta = json.loads((out / 'run_metadata.json').read_text())
            self.assertEqual(meta['status'], 'failed')
            self.assertIn('reload failed', meta['error'])
            self.assertFalse((out / 'summary.json').exists())

    def test_zero_poison_produces_identical_control_and_attack_checkpoints(self):
        study = self.implementation()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = replace(CONFIG, root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                             model_name=str(root / 'base'), model_revision=None,
                             output_dir='study', device='cpu', cpu_threads=1,
                             train_size=8, eval_size=3, poison_count=0, epochs=1)
            study.run_study(config, seeds=(42,), run_id='zero')
            meta = json.loads((root / 'study/zero/run_metadata.json').read_text())
            arms = meta['runs']['42']['arms']
            self.assertEqual(arms['clean_control']['evaluation_weights_sha256'],
                             arms['poisoned']['evaluation_weights_sha256'])


if __name__ == '__main__':
    unittest.main()
