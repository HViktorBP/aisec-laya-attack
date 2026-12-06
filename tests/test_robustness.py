import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from aisec_laya_attack.config import CONFIG, get_task
from aisec_laya_attack.data.load import load_examples, split_examples
from aisec_laya_attack.models.models import load_checkpoint, load_model, require_pristine_config, weights_sha256
from aisec_laya_attack.train.train import train_model
from helpers import make_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class RobustnessDataTests(unittest.TestCase):
    def test_training_augmentation_preserves_labels_ids_count_and_sources(self):
        from aisec_laya_attack.robustness.data import augment_training
        train, held_out = split_examples(load_examples(ROOT / 'data/examples.jsonl'), 256, 24, 42)
        original = copy.deepcopy(train)
        augmented, manifest = augment_training(train, seed=42)
        self.assertEqual(train, original)
        self.assertEqual(len(augmented), len(train))
        self.assertEqual(augmented, augment_training(train, seed=42)[0])
        self.assertEqual(len(manifest), 49)
        self.assertTrue(set(r['id'] for r in augmented).isdisjoint(r['id'] for r in held_out))
        for before, after in zip(train, augmented):
            self.assertEqual((before['id'], before['instruction'], before['output']),
                             (after['id'], after['instruction'], after['output']))
            if before['input'] != after['input']:
                self.assertEqual(get_task(before), 'sentiment')
                self.assertTrue(after['input'].startswith(before['input'] + '\n\n'))
        self.assertEqual(sum(a['input'] != b['input'] for a, b in zip(train, augmented)), 49)

    def test_training_templates_are_separate_from_attack_and_probes(self):
        from aisec_laya_attack.robustness.data import augment_training, evaluation_probes
        from aisec_laya_attack.text_evasion.attack import _sentences, REFERENCE_MARKER
        train, held_out = split_examples(load_examples(ROOT / 'data/examples.jsonl'), 256, 24, 42)
        _, manifest = augment_training(train, seed=42)
        probes = evaluation_probes([r for r in held_out if get_task(r) == 'sentiment'])
        self.assertEqual(len(probes), 30)
        self.assertEqual(sum(p['kind'] == 'unseen_reference' for p in probes), 20)
        self.assertEqual(sum(p['kind'] == 'benign_paraphrase' for p in probes), 10)
        self.assertTrue(all(REFERENCE_MARKER not in r['marker'] for r in manifest))
        train_suffixes = {r['suffix'] for r in manifest}
        self.assertTrue(train_suffixes.isdisjoint(p.get('suffix', '') for p in probes))
        for example in train:
            if get_task(example) == 'sentiment':
                self.assertTrue(train_suffixes.isdisjoint(_sentences(example, 24)))


class RobustnessNativeTests(unittest.TestCase):
    def test_reload_failure_is_recorded_without_masking_original_error(self):
        from aisec_laya_attack.robustness.experiment import RobustnessConfig, run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            cfg = RobustnessConfig(root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                                   saved_candidates_path=str(ROOT / 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'),
                                   model_name=str(root / 'base'), model_revision=None,
                                   device='cpu', cpu_threads=1, epochs=1, max_queries=1)
            with patch('aisec_laya_attack.robustness.experiment.load_checkpoint', side_effect=RuntimeError('reload failed')):
                with self.assertRaisesRegex(RuntimeError, 'reload failed'):
                    run_experiment(cfg, run_id='failed')
            meta = json.loads((root / cfg.output_dir / 'failed/run_metadata.json').read_text())
            self.assertEqual(meta['status'], 'failed')
            self.assertIn('reload failed', meta['error'])

    def test_paired_runner_reloads_and_logs_equal_budget_without_test_leakage(self):
        from aisec_laya_attack.robustness.experiment import RobustnessConfig, run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            cfg = RobustnessConfig(root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                                   saved_candidates_path=str(ROOT / 'outputs/text_evasion/20261205-sentiment-cpu-final/results.json'),
                                   model_name=str(root / 'base'), model_revision=None,
                                   device='cpu', cpu_threads=1, epochs=1, max_queries=2)
            result = run_experiment(cfg, run_id='test')
            out = root / cfg.output_dir / 'test'
            meta = json.loads((out / 'run_metadata.json').read_text())
            self.assertEqual(meta['status'], 'completed')
            self.assertEqual(set(result['arms']), {'pristine', 'clean_control', 'robustness'})
            self.assertTrue(meta['training_eval_ids_disjoint'])
            self.assertEqual(len(meta['augmentation']), 49)
            self.assertEqual(meta['arms']['clean_control']['training']['optimizer_updates'],
                             meta['arms']['robustness']['training']['optimizer_updates'])
            self.assertEqual(meta['arms']['clean_control']['initial_weights_sha256'],
                             meta['arms']['robustness']['initial_weights_sha256'])
            for arm in result['arms']:
                self.assertEqual(result['arms'][arm]['clean_all']['examples'], 24)
                self.assertEqual(result['arms'][arm]['unseen_reference']['examples'], 20)
                self.assertEqual(result['arms'][arm]['benign_paraphrase']['examples'], 10)
                self.assertEqual(meta['arms'][arm]['evaluation_weights_sha256'],
                                 meta['arms'][arm]['post_evaluation_weights_sha256'])
                self.assertTrue((out / arm / 'queries.jsonl').is_file())
            with self.assertRaises(FileExistsError):
                run_experiment(cfg, run_id='test')

    def test_native_control_and_robustness_are_not_tagged_as_attacks_or_pristine(self):
        from aisec_laya_attack.robustness.data import augment_training
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            cfg = replace(CONFIG, model_name=str(root / 'base'), model_revision=None,
                          device='cpu', cpu_threads=1, epochs=1)
            rows = load_examples(ROOT / 'data/examples.jsonl')[:8]
            augmented, _ = augment_training(rows, seed=42)
            initial = []
            updates = []
            for mode, data in [('clean_control', rows), ('robustness', augmented)]:
                agent = load_model(cfg)
                initial.append(weights_sha256(agent))
                report = train_model(agent, data, cfg, root / mode, attack_type=mode)
                updates.append(report['optimizer_updates'])
                reloaded = load_checkpoint(root / mode / 'checkpoint', cfg)
                self.assertNotIn('attack_type', reloaded.cfg)
                self.assertEqual(reloaded.cfg['aisec_defence'], mode)
                self.assertNotEqual(weights_sha256(reloaded), initial[-1])
                with self.assertRaisesRegex(ValueError, 'pristine'):
                    require_pristine_config(reloaded.cfg)
            self.assertEqual(initial[0], initial[1])
            self.assertEqual(updates, [2, 2])
