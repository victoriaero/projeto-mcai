"""Data-free checks of parsing, input errors and release contents."""
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rodar_diagnostico import extrair
from reparsear_juiz import veredito_v2


class CodeReleaseTests(unittest.TestCase):
    """Validate format handling without storing any real model responses."""
    def test_prediction_parser(self):
        """Accept a diagnosis list and reject an invalid schema."""
        self.assertEqual(extrair('{"diagnoses": ["Example A", "Example B"]}'), ['Example A', 'Example B'])
        self.assertIsNone(extrair('{"diagnoses": [123]}'))

    def test_verdict_prefix(self):
        """Only initial verdict tokens count, rather than later incidental letters."""
        self.assertEqual(veredito_v2('Example disease', 'yes')[0], 'y')
        self.assertEqual(veredito_v2('Example disease', 'Unclear, possibly yes')[0], 'n')

    def test_missing_external_inputs(self):
        """The public runner fails with an actionable message before executing analyses."""
        result = subprocess.run([sys.executable, str(ROOT / 'tools/reproduce.py'),
                                 '--data-root', '/does-not-exist', '--ddxplus-dir', '/does-not-exist',
                                 '--nyu-table', '/does-not-exist/table.csv'], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Missing external inputs', result.stderr)

    def test_no_bundled_observations(self):
        """Guard against accidentally adding response caches or numerical data exports."""
        self.assertFalse((ROOT / 'data').exists())
        self.assertFalse((ROOT / 'reference').exists())
        forbidden = {'.csv', '.jsonl', '.gz', '.npz', '.npy'}
        for folder in ['analysis', 'scripts', 'tools', 'tests', 'paper']:
            for path in (ROOT / folder).rglob('*'):
                self.assertNotIn(path.suffix, forbidden, str(path))


if __name__ == '__main__': unittest.main()
