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
