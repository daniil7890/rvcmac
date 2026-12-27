"""Synthetic tests for the four-way SwiftF0 voicing comparison."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).with_name('swiftf0_recovery.py')
spec = importlib.util.spec_from_file_location('recovery', SCRIPT)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def fixture(root):
    paths = []
    for mode, threshold in zip(recovery.MODES, (0.006, 0.5, 0.2, 0.5)):
        folder = root/mode
        folder.mkdir()
        paths.append(folder)
        blocks = []
        mic = 0.2*np.sin(2*np.pi*220*np.arange(16000)/16000)
        with (folder/'audio.f32').open('wb') as audio:
            for i, x in enumerate(mic.reshape(10, -1)):
                raw = [220]*66
                if mode == 'swift' and i == 2:
                    raw[55] = 0
                scores = [0.9]*66
                if i == 2:
                    scores[55] = 0.32
                blocks.append(dict(start16=i*1600, offset=0, gain=1, gated=False,
                                   rawHz=raw, shiftedHz=[v*2 for v in raw], coarse=[120]*66,
                                   confidence=scores, phase=[0]*17, phoneSHA256='a'*64,
                                   sineSHA256='b'*64, noiseSHA256='c'*64))
                np.concatenate([x, np.zeros(16*400+16*480+10*480)]).astype('<f4').tofile(audio)
        manifest = dict(schema=1, tracker='fcpe' if mode == 'fcpe' else 'swiftf0', threshold=threshold,
                        commit='abcdef1-dirty', compute='cpu', inputRate=48000, outputRate=48000,
                        modelRate=40000, warmup=10, seed=1, indexRatio=0, protect=0.5, gateDB=-60,
                        gateHysteresisDB=6, gateHoldMs=200, pitch=12, center16=-272, nsfPhase='reset',
                        hop16=160, blockF=10, regionF=16, skip=50, fadeSamples=2400, blocks=blocks)
        if mode == 'periodic':
            manifest['periodicRecovery'] = True
        (folder/'manifest.json').write_text(json.dumps(manifest))
        wave = 0.2*np.sin(2*np.pi*440*np.arange(48000)/48000)
        sf.write(folder/'output.wav', wave, 48000, subtype='FLOAT')
    return paths


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = fixture(Path(tmp.name))

    def test_cli_with_real_pyin_preserves_private_paths(self):
        result = subprocess.run([sys.executable, '-I', '-B', SCRIPT, *self.paths, '--lag-ms', '80'],
                                capture_output=True, text=True, check=True)
        self.assertNotIn(str(self.paths[0].parent), result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data['tracker']['cells'], 92)
        self.assertEqual(data['output']['cells'], 85)
        self.assertEqual(data['tracker']['modes']['periodic']['addedCorrect'], 1)
        self.assertEqual(data['output']['modes']['swift']['correct'], 85)

    def test_grid_matches_input_at_exact_samples_and_output_lag(self):
        traces = [recovery.control.stages.read_trace(p) for p in self.paths]
        mic = np.arange(16000, dtype=float)
        # Native output t is centred at 160*t - 272. The central 10 cells start
        # at t=53 in a window whose start precedes this block by 56 frames.
        def sample(x, ratio=1):
            return x[::160]
        with patch.object(recovery, 'pyin16', side_effect=sample), \
                patch.object(recovery, 'summarize', side_effect=lambda ref, xs: (ref, xs)):
            ref, xs = recovery.direct(traces, mic)
            np.testing.assert_array_equal(ref, np.arange(8, 100)*160-752)
            self.assertEqual(np.flatnonzero(xs[1] == 0).tolist(), [22-8])
            with patch.object(recovery, 'resample_poly', return_value=mic):
                ref, ys = recovery.final_output(traces, mic, 80)
            np.testing.assert_array_equal(ref, 2*np.arange(4, 89)*160)
            np.testing.assert_array_equal(ys[0], np.arange(12, 97)*160)

    def test_shared_errors_and_new_voicing_use_different_masks(self):
        ref = np.r_[np.zeros(13), np.full(10, 220.), np.zeros(13)]
        baseline = ref.copy()
        baseline[[13, 22]] = 0
        test = ref.copy()
        test[6] = 300
        test[12] = 220
        test[14] *= 2**(100/1200)
        test[15] *= 2
        test[22] *= 0.5
        report = recovery.summarize(ref, [ref, baseline, ref, test])
        self.assertEqual(report['sharedPairs'], 8)
        row = report['modes']['periodic']
        self.assertEqual([row[k] for k in ('correct','gt100','sharedGt100','sharedGt600')], [8,2,1,1])
        self.assertEqual([row[k] for k in ('added','addedCorrect','addedUnvoiced')], [4,1,2])
        self.assertEqual([row['extraAll'], row['extraVoiced']], [2,1])
        base = report['modes']['swift']
        self.assertEqual([base['onsetMissed'], base['offsetMissed']], [1,1])

    def test_mismatched_traces_rejected_before_measurement(self):
        path = self.paths[-1]/'manifest.json'
        original = path.read_text()
        for key, value in [('center16', -368), ('pitch', 0), ('commit', 'abc'), ('threshold', 0.2),
                           ('periodicRecovery', False), ('seed', 2), ('holdThreshold', 0.2),
                           ('phoneSHA256', 'd'*64), ('noiseSHA256', 'f'*64), ('confidence', [0.5]*66)]:
            with self.subTest(key=key):
                data = json.loads(original)
                target = data['blocks'][0] if key in data['blocks'][0] else data
                target[key] = value
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    recovery.evaluate(*self.paths)
        data = json.loads(original)
        data['blocks'][0]['rawHz'][0] = 219
        data['blocks'][0]['shiftedHz'][0] = 438
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'existing pitch'):
            recovery.evaluate(*self.paths)

    def test_single_threshold_masks_are_replayed_before_comparison(self):
        for folder in self.paths[1:3]:
            path = folder/'manifest.json'
            original = path.read_text()
            data = json.loads(original)
            data['blocks'][0]['rawHz'][0] = 0
            data['blocks'][0]['shiftedHz'][0] = 0
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'voicing decision'):
                recovery.evaluate(*self.paths)
            path.write_text(original)

    def test_wrong_order_changed_audio_and_invalid_lag_rejected(self):
        with self.assertRaises(ValueError):
            recovery.evaluate(*self.paths[::-1])
        for lag in (-10, 5):
            with self.assertRaises(ValueError):
                recovery.evaluate(*self.paths, lag_ms=lag)
        with (self.paths[0]/'audio.f32').open('r+b') as handle:
            handle.write(np.float32(0.9).tobytes())
        with self.assertRaisesRegex(ValueError, 'different input'):
            recovery.evaluate(*self.paths)


if __name__ == '__main__':
    unittest.main()
