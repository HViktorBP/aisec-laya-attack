import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from helpers import make_tiny_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class TextEvasionExperimentTests(unittest.TestCase):
    def config(self, root):
        from aisec_laya_attack.text_evasion.config import CONFIG
        return replace(CONFIG, root_dir=root, dataset_path=str(ROOT / 'data/examples.jsonl'),
                       model_name=str(root / 'base'), model_revision=None,
                       device='cpu', cpu_threads=1, max_queries=2, max_suffix_words=12)

    def test_native_inference_run_persists_queries_and_unchanged_weights_without_training(self):
        from aisec_laya_attack.text_evasion.experiment import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = self.config(root)
            # Laya normalizes tokenizer_config.json on load; weights/configuration must stay unchanged.
            def base_files():
                return {p.relative_to(root / 'base'): p.read_bytes()
                        for p in (root / 'base').rglob('*')
                        if p.is_file() and p.name != 'tokenizer_config.json'}
            before_base = base_files()
            summary = run_experiment(config, run_id='test-run')
            out = root / 'outputs/text_evasion/test-run'
            metadata = json.loads((out / 'run_metadata.json').read_text())
            results = json.loads((out / 'results.json').read_text())
            queries = [json.loads(line) for line in (out / 'queries.jsonl').read_text().splitlines()]
            self.assertEqual(metadata['status'], 'completed')
            self.assertFalse(metadata['training_performed'])
            self.assertEqual(metadata['model']['initial_weights_sha256'], metadata['model']['final_weights_sha256'])
            self.assertEqual(summary['examples'], 10)
            self.assertEqual(len(results), 10)
            self.assertEqual(metadata['split']['excluded_non_sentiment_examples'], 14)
            self.assertTrue(all(r['task'] == 'sentiment' and r['attack_queries'] <= 2 for r in results))
            self.assertEqual(sum(r['status'] == 'evaluated' for r in queries), summary['total_model_queries'])
            self.assertTrue((out / 'review.md').is_file())
            self.assertEqual((out / 'review.md').read_text().count('- [ ]'),
                             sum(r['attack_queries'] > 0 for r in results))
            self.assertFalse((out / 'checkpoint').exists())
            self.assertEqual(before_base, base_files())
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(FileExistsError):
                run_experiment(config, run_id='test-run')
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_failed_inference_records_failure_in_exclusive_run(self):
        from aisec_laya_attack.text_evasion.experiment import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            with patch('aisec_laya_attack.text_evasion.experiment.search_example', side_effect=RuntimeError('inference failed')):
                with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                    run_experiment(self.config(root), run_id='failed')
            out = root / 'outputs/text_evasion/failed'
            metadata = json.loads((out / 'run_metadata.json').read_text())
            self.assertEqual(metadata['status'], 'failed')
            self.assertIn('inference failed', metadata['error'])
            self.assertFalse((out / 'summary.json').exists())

    def test_attacked_checkpoint_and_invalid_budgets_fail_before_creating_outputs(self):
        from aisec_laya_attack.text_evasion.experiment import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            config = self.config(root)
            with self.assertRaises(ValueError):
                run_experiment(replace(config, max_queries=0), run_id='invalid')
            path = root / 'base/rl_agent_config.json'
            native = json.loads(path.read_text())
            path.write_text(json.dumps({**native, 'attack_type': 'backdoor'}))
            with self.assertRaisesRegex(ValueError, 'pristine'):
                run_experiment(config, run_id='attacked')
            self.assertFalse((root / 'outputs').exists())

    def test_keyboard_interrupt_records_interrupted_instead_of_running(self):
        from aisec_laya_attack.text_evasion.experiment import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_tiny_checkpoint(root / 'base')
            with patch('aisec_laya_attack.text_evasion.experiment.search_example', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run_experiment(self.config(root), run_id='interrupted')
            metadata = json.loads((root / 'outputs/text_evasion/interrupted/run_metadata.json').read_text())
            self.assertEqual(metadata['status'], 'interrupted')
            self.assertIn('KeyboardInterrupt', metadata['error'])


if __name__ == '__main__':
    unittest.main()
