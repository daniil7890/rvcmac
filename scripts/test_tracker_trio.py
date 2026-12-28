"""Synthetic trios for the local listening kit. No recorded speech or models."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).with_name('tracker_trio.py')
spec = importlib.util.spec_from_file_location('tracker_trio', SCRIPT)
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)
fixtures = kit.recovery.load('test_swiftf0_recovery')
MODES = kit.recovery.TRIO


def sample(root, shift=0):
    root.mkdir()
    paths = fixtures.fixture(root, MODES)
    for k, folder in enumerate(paths):
        path = folder/'audio.f32'
        data = np.fromfile(path, dtype='<f4').reshape(10, -1)
        data[:, 0] += shift
        t = np.arange(7680)[None, :] + np.arange(10)[:, None]*4800
        data[:, 8000:15680] = (k+1)*.07*np.sin(2*np.pi*(440+k*110)*t/48000)
        data.tofile(path)
        trace = kit.recovery.control.stages.read_trace(folder)
        mixed, wav = kit.sola.replay(trace, [0]*10)
        data[:, -4800:] = mixed
        data.tofile(path)
        sf.write(folder/'output.wav', wav, 48000, subtype='FLOAT')
    return paths


class TrioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = sample(self.root/'one')
        self.out = self.root/'session'

    def test_positions_balanced_and_controls_distinct(self):
        rng = random.Random(42)
        for n in range(1, 49):
            trials = kit.design(n, rng)
            rows = [t for t in trials if t['order']]
            checks = [t['item'] for t in trials if t['order'] is None]
            self.assertEqual(len(checks), min(n, 2))
            self.assertEqual(len(set(checks)), len(checks))
            self.assertEqual(sorted(t['item'] for t in rows), list(range(1, n+1)))
            for row in rows:
                self.assertEqual(sorted(row['order']), sorted(MODES))
            for i in range(3):
                counts = Counter(t['order'][i] for t in rows)
                self.assertTrue(all(n//3 <= counts[k] <= (n+2)//3 for k in MODES))
        for n in [0, 49]:
            with self.assertRaises(ValueError):
                kit.design(n, rng)

    def test_shared_time_mask_equalizes_rms_and_limits_peaks(self):
        t = np.arange(48000)/48000
        a = np.sin(2*np.pi*440*t)
        b, c = .01*a, .04*a
        b[:24000] = 0
        c[25000] = 5
        levels = kit.level([a,b,c], 48000)
        self.assertAlmostEqual(np.max(abs(levels)), .90)
        rms = np.mean(levels**2, axis=1)
        np.testing.assert_allclose(rms, rms[0])
        for bad in [a[:-1], np.zeros_like(a), a*np.nan, np.stack([a,a])]:
            with self.assertRaises(ValueError):
                kit.level([a, b, bad], 48000)

    def test_cli_writes_anonymous_wavs_and_bound_key(self):
        cmd = [sys.executable, '-I', '-B', SCRIPT, self.out, '--trio', *self.paths]
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertNotIn(str(self.root), r.stdout+r.stderr)
        key = (self.out/'key.json').read_bytes()
        page = (self.out/'listen/index.html').read_text()
        self.assertIn(hashlib.sha256(key).hexdigest(), page)
        self.assertIn(json.loads(key)['session'], page)
        self.assertNotIn(str(self.root), page)
        self.assertNotIn('"trials"', page)
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        self.assertEqual(len(list((self.out/'listen').iterdir())), 7)
        for n, trial in enumerate(json.loads(key)['trials'], 1):
            audio = [self.out/'listen'/f'{n}-{letter}.wav' for letter in 'ABC']
            self.assertEqual(len(set(p.read_bytes() for p in audio)), 3 if trial['order'] else 1)
            for letter, name in enumerate(trial['order'] or []):
                signal, rate = sf.read(audio[letter])
                self.assertEqual(rate, 48000)
                self.assertEqual(sf.info(audio[letter]).subtype, 'PCM_16')
                self.assertEqual(np.argmax(abs(np.fft.rfft(signal))), 440+110*MODES.index(name))
        metrics = json.loads((self.out/'measurements.json').read_text())
        self.assertEqual(len(metrics['items']), 1)
        self.assertEqual(metrics['items'][0]['output']['cells'], 85)
        repeated = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(repeated.returncode, 0)
        self.assertNotIn(str(self.root), repeated.stderr)
        self.assertEqual((self.out/'key.json').read_bytes(), key)

    def test_reject_swapped_output_before_publishing(self):
        (self.paths[1]/'output.wav').write_bytes((self.paths[2]/'output.wav').read_bytes())
        with self.assertRaisesRegex(ValueError, 'SOLA replay'):
            kit.build(self.out, [self.paths])
        self.assertFalse(self.out.exists())

    def test_reject_repeated_input_and_mixed_settings(self):
        with self.assertRaisesRegex(ValueError, 'only once'):
            kit.build(self.out, [self.paths]*2)
        duplicate = sample(self.root/'two')
        with self.assertRaisesRegex(ValueError, 'repeated input'):
            kit.build(self.out, [self.paths, duplicate])
        other = sample(self.root/'three', .001)
        for folder in other:
            path = folder/'manifest.json'
            m = json.loads(path.read_text())
            m['seed'] = 2
            path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError, 'mixed settings'):
            kit.build(self.out, [self.paths, other])
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
