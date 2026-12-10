import hashlib
import json
import runpy
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    def test_release_checksums_require_exactly_the_three_artifacts(self):
        module = runpy.run_path(str(ROOT/'scripts/verify_submission.py'))
        check = module.get('verify_release_hashes')
        self.assertTrue(callable(check), 'Release verification must reject incomplete checksum lists')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ['laya-security-report.pdf', 'laya-security-code.zip', 'laya-security-report-source.zip']
            for name in names:
                (root/name).write_bytes(b'fixture')
            digest = hashlib.sha256(b'fixture').hexdigest()
            complete = [f'{digest}  {name}\n' for name in names]
            for lines in ([], complete[:1], complete + complete[:1]):
                (root/'SHA256SUMS.txt').write_text(''.join(lines))
                with self.assertRaises(ValueError):
                    check(root)
            (root/'SHA256SUMS.txt').write_text(''.join(complete))
            check(root)
            (root/names[0]).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                check(root)

    def test_notebook_record_rejects_cleared_outputs_and_changed_inputs(self):
        module = runpy.run_path(str(ROOT/'scripts/verify_submission.py'))
        fingerprint = module.get('source_fingerprints')
        check = module.get('verify_notebook_record')
        self.assertTrue(callable(fingerprint) and callable(check), 'Saved outputs need authenticated provenance')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'notebooks').mkdir()
            (root/'src').mkdir()
            report = root/'ai-security-report-latex'
            report.mkdir()
            notebook = {'cells': [{'cell_type': 'code', 'execution_count': 1,
                                   'source': ['print(2)'], 'outputs': [{'output_type': 'stream', 'text': ['2\n']}]}]}
            original = json.dumps(notebook)
            for name in ('attack_experiments_demo.ipynb', 'security_report_results.ipynb'):
                (root/'notebooks'/name).write_text(original)
            source = root/'src/code.py'
            source.write_bytes(b'seed = 42\n')
            (report/'reproducibility_verification.json').write_text(json.dumps(fingerprint(root)))
            check(root)
            source.write_bytes(b'seed = 42\r\n')
            check(root)
            source.write_bytes(b'seed = 137\n')
            with self.assertRaises(ValueError):
                check(root)
            source.write_bytes(b'seed = 42\n')
            notebook['cells'][0]['outputs'] = []
            (root/'notebooks/attack_experiments_demo.ipynb').write_text(json.dumps(notebook))
            with self.assertRaises(ValueError):
                check(root)

    def test_regenerated_tables_must_match_the_shipped_tables(self):
        module = runpy.run_path(str(ROOT/'scripts/verify_submission.py'))
        check = module.get('verify_generated_tables')
        self.assertTrue(callable(check), 'Source and archive checks must reject stale tables')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generated = root/'ai-security-report-latex/generated'
            generated.mkdir(parents=True)
            table = generated/'result.tex'
            table.write_bytes(b'Correct & 2/2\r\n')
            check(root, {'result.tex': 'Correct & 2/2\n'})
            table.write_text('Correct & 1/2\n')
            with self.assertRaises(RuntimeError):
                check(root, {'result.tex': 'Correct & 2/2\n'})

    def test_archive_verification_rejects_windows_drive_paths(self):
        verifier=runpy.run_path(str(ROOT/'scripts/verify_submission.py'))['extract_checked']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('C:/outside.py','C:outside.py','D:/outside.py','D:outside.py','../outside.py','/outside.py'):
                with self.subTest(name=name):
                    archive=root/'unsafe.zip'
                    with zipfile.ZipFile(archive,'w') as z:
                        z.writestr(name,b'fixture')
                        z.writestr('MANIFEST.json',json.dumps({'files':{name:hashlib.sha256(b'fixture').hexdigest()}}))
                    # A failed rejection must never create a path outside the fixture.
                    with patch.object(Path,'mkdir'),patch.object(Path,'write_bytes'):
                        with self.assertRaisesRegex(ValueError,'Unsafe'):
                            verifier(archive,root/'extracted')

    def test_archive_verification_rejects_changed_payload(self):
        verifier=runpy.run_path(str(ROOT/'scripts/verify_submission.py'))['extract_checked']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'bad.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('README.md','changed')
                z.writestr('MANIFEST.json',json.dumps({'files':{'README.md':hashlib.sha256(b'original').hexdigest()}}))
            with self.assertRaisesRegex(ValueError,'hash'):
                verifier(archive,root/'extracted')

    def test_explicit_archive_inputs_exclude_weights_credentials_and_local_artifacts(self):
        select=runpy.run_path(str(ROOT/'scripts/package_submission.py'))['selected_files']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            names=['PROJECT_CHECKLIST.md','EXTERNAL_EXAMINER_FOLLOWUP_REVIEW.md',
                   'docs/superpowers/plans/draft.md','docs/experiments/current.md',
                   'outputs/defence/input-format-v1/summary.json','outputs/comparisons/old/summary.json',
                   'README.md','src/pkg/code.py','src/pkg/.env','data/examples.jsonl','notebooks/demo.ipynb',
                   '.env','.cache/key.json','.venv/config.json','outputs/windows-2026-11-17/raw.json',
                   'outputs/defence/robustness/20261205-sentiment-v1/summary.json',
                   'outputs/defence/robustness/20261205-sentiment-v1/checkpoint/weights.safetensors',
                   'outputs/defence/robustness/20261205-sentiment-v1/checkpoint/questions.json',
                   'ai-security-report-latex/assets/chart.pdf','ai-security-report-latex/build/old-draft.pdf']
            for name in names:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
            chosen=select(root)
            self.assertEqual(set(chosen),{'README.md','docs/experiments/current.md','src/pkg/code.py','data/examples.jsonl','notebooks/demo.ipynb',
                                         'outputs/defence/robustness/20261205-sentiment-v1/summary.json',
                                         'ai-security-report-latex/assets/chart.pdf'})

    def test_zip_contains_exact_manifest_hashes(self):
        module=runpy.run_path(str(ROOT/'scripts/package_submission.py'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.py';source.write_text('print(1)\n')
            digest=hashlib.sha256(source.read_bytes()).hexdigest()
            archive=root/'code.zip'
            module['write_zip'](archive,{'src/source.py':source},{'files':{'src/source.py':digest}})
            with zipfile.ZipFile(archive) as z:
                manifest=json.loads(z.read('MANIFEST.json'))
                self.assertEqual(set(z.namelist()),{'src/source.py','MANIFEST.json'})
                self.assertEqual(hashlib.sha256(z.read('src/source.py')).hexdigest(),manifest['files']['src/source.py'])
