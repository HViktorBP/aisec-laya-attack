"""Preserve historical source authentication across platform line endings."""

import hashlib
import importlib.util
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Report assets require the demo dependency group')
class ReportAssetSourceTests(unittest.TestCase):
    def test_regeneration_preserves_author_comments_but_refreshes_rows(self):
        builder = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'ai-security-report-latex/build_assets.py'))
        table = builder['table']
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)
            (report / 'generated').mkdir()
            target = report / 'generated/example.tex'
            target.write_text('% Author note: review this result.\nold rows\n')
            with patch.dict(table.__globals__, {'REPORT': report}):
                table('example.tex', 'Example', 'tab:example', 'lc',
                      ['Condition', 'Correct'], [('Clean', '2/2')])
            text = target.read_text()
            self.assertIn('% Author note: review this result.', text)
            self.assertIn('Clean & 2/2', text)
            self.assertNotIn('old rows', text)

    def test_evasion_summary_stays_inline_in_the_report(self):
        builder = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'ai-security-report-latex/build_assets.py'))
        build = builder['build']
        with tempfile.TemporaryDirectory() as tmp:
            # Keep all generated assets out of the working report during the test.
            report = Path(tmp)
            with patch.dict(build.__globals__, {'REPORT': report}):
                build()
            table = report / 'generated/evasion_table.tex'
            self.assertFalse(table.exists(), 'The inline evasion table must not be generated')

    def test_line_endings_are_portable_but_changed_code_is_rejected(self):
        builder = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'ai-security-report-latex/build_assets.py'))
        self.assertIn('source_hash_matches', builder)
        matches = builder['source_hash_matches']
        windows = b'seed = 42\r\nmodel = "laya"\r\n'
        digest = hashlib.sha256(windows).hexdigest()
        self.assertTrue(matches(windows, digest))
        self.assertTrue(matches(b'seed = 42\nmodel = "laya"\n', digest))
        self.assertFalse(matches(b'seed = 137\nmodel = "laya"\n', digest))
        unix_digest = hashlib.sha256(b'seed = 42\n').hexdigest()
        self.assertTrue(matches(b'seed = 42\r\n', unix_digest))
