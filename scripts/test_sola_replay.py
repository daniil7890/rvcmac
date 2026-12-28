"""Synthetic SOLA and gate checks. No speech or models required."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).with_name('sola_replay.py')
spec = importlib.util.spec_from_file_location('sola_replay', SCRIPT)
sola = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sola)
fixtures = sola.r.load('test_swiftf0_recovery')


def trace():
    blocks = [dict(gated=gated, gain=1) for gated in [False, False, True, True, False]]
    manifest = dict(outputRate=100, blockF=4, fadeSamples=3, blocks=blocks)
    segments = np.array([[0,1,1,1,1,2,2,2], [4,4,4,4,6,6,6,0], [8,8,8,8,9,9,9,0],
                         [10,10,10,10,12,12,12,0], [14,14,14,14,15,15,15,0]], np.float32)
    return manifest, None, None, segments


class SOLATests(unittest.TestCase):
    def test_gate_advances_first_and_closed_blocks_update_the_tail(self):
        mixed, output = sola.replay(trace(), [1,0,0,0,0])
        np.testing.assert_allclose(mixed, [[0,.5,1,1], [2,3,4,4], [6,7,8,8],
                                           [9,9.5,10,10], [12,13,14,14]], atol=2e-6)
        np.testing.assert_allclose(output.reshape(5,4), [[0,.5,1,1], [2,3,4,4], [6,3.5,0,0],
                                                        [0,0,0,0], [6,13,14,14]], atol=2e-6)
        self.assertEqual(mixed.dtype, np.float32)
        self.assertEqual(output.dtype, np.float64)

    def test_offset_changes_current_head_and_next_tail(self):
        t = trace()
        t[3][0, 1] = 0
        original = t[3].copy()
        a, _ = sola.replay(t, [1,0,0,0,0])
        b, _ = sola.replay(t, [0,0,0,0,0])
        self.assertAlmostEqual(float(a[0,1]-b[0,1]), 0.5, places=6)
        self.assertEqual(a[1,0]-b[1,0], 1)
        np.testing.assert_array_equal(a[2:], b[2:])
        np.testing.assert_array_equal(t[3], original)

    def test_invalid_offsets_and_gain(self):
        t = trace()
        for bad in ([-1]*5, [2]*5, [0.0]*5, [0]*4):
            with self.assertRaises(ValueError):
                sola.replay(t, bad)
        t[0]['blocks'][3]['gain'] = .99
        with self.assertRaises(ValueError):
            sola.replay(t, [0]*5)

    def test_actual_own_and_fixed_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixtures.fixture(Path(tmp), sola.r.BOUNDARIES)
            for i, folder in enumerate(paths):
                path = folder/'manifest.json'
                m = json.loads(path.read_text())
                off = 44 if i == 1 else 0
                m['blocks'][4]['offset'] = off
                path.write_text(json.dumps(m))
                # Unrelated synthetic pitches, identical segments across all five runs.
                data = np.fromfile(folder/'audio.f32', dtype='<f4').reshape(10, -1)
                samples = np.arange(7680)[None, :] + np.arange(10)[:,None]*4800
                data[:, 8000:15680] = .2*np.sin(2*np.pi*440*samples/48000)
                data.tofile(folder/'audio.f32')
                t = sola.r.control.stages.read_trace(folder)
                mixed, wav = sola.replay(t, [b['offset'] for b in m['blocks']])
                data[:, -4800:] = mixed
                data.tofile(folder/'audio.f32')
                sf.write(folder/'output.wav', wav, 48000, subtype='FLOAT')
            result = subprocess.run([sys.executable, '-I', '-B', SCRIPT, *paths, '--lag-ms', '80'],
                                    capture_output=True, text=True, check=True)
            self.assertNotIn(tmp, result.stdout)
            report = json.loads(result.stdout)
            self.assertEqual(report['actual'], report['ownReplay'])
            self.assertEqual([x['offsetChanged'] for x in report['checks'].values()], [0,1,0,0,0])
            self.assertGreater(report['checks']['periodic']['maxFixedDelta'], .1)
            self.assertEqual(report['checks']['swift']['maxFixedDelta'], 0)
            for key, row in report['fixed']['modes'].items():
                self.assertEqual(row, report['fixed']['modes']['swift'], key)

    def test_reject_mismatch_in_mixed_or_final_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixtures.fixture(Path(tmp), sola.r.BOUNDARIES)
            folder = paths[0]
            # Synthetic fixture has zero segments and mixed data but a nonzero WAV.
            with self.assertRaisesRegex(ValueError, 'reproduce swift'):
                sola.evaluate(*paths)
            sf.write(folder/'output.wav', np.zeros(48000), 48000, subtype='FLOAT')
            data = np.fromfile(folder/'audio.f32', dtype='<f4')
            data[-1] = 1.1e-6
            data.tofile(folder/'audio.f32')
            with self.assertRaisesRegex(ValueError, 'reproduce swift'):
                sola.evaluate(*paths)


if __name__ == '__main__':
    unittest.main()
