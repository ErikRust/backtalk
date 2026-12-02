"""This runs the page's speech finder against breath, wind, made-up voices and a recorded sentence, through node."""
import shutil
import subprocess
import unittest
from pathlib import Path

CHECK = Path(__file__).parent / "speech_finder_check.mjs"


@unittest.skipUnless(shutil.which("node"), "node is not installed, and the speech finder is JavaScript")
class TheSpeechFinder(unittest.TestCase):
    def test_it_hears_voices_and_ignores_breath_and_wind(self):
        result = subprocess.run(["node", str(CHECK)], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
