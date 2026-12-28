"""Synthetic tests for the SwiftF0 recovery and voicing boundary comparisons."""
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


def fixture(root, names=recovery.MODES):
    paths = []
    for mode in names:
        threshold = {'fcpe': 0.006, 'low': 0.2}.get(mode, 0.5)
        folder = root/mode
        folder.mkdir()
        paths.append(folder)
        blocks = []
        mic = 0.2*np.sin(2*np.pi*220*np.arange(16000)/16000)
        with (folder/'audio.f32').open('wb') as audio:
            for i, x in enumerate(mic.reshape(10, -1)):
                raw = [220]*66
                if mode in ('swift', 'interior') and i == 2:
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
                        commit='abcdef1' if names == recovery.TRIO else 'abcdef1-dirty',
                        compute='cpu', inputRate=48000, outputRate=48000,
                        modelRate=40000, warmup=10, seed=1, indexRatio=0, protect=0.5, gateDB=-60,
                        gateHysteresisDB=6, gateHoldMs=200, pitch=12, center16=-272, nsfPhase='reset',
                        hop16=160, blockF=10, regionF=16, skip=50, fadeSamples=2400, blocks=blocks)
        if mode in ('periodic', 'adjacent', 'interior', 'sustain'):
            manifest['periodicRecovery'] = True
        if mode in ('adjacent', 'interior', 'sustain'):
            manifest['recoverySupport'] = mode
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
        self.assertNotIn('windows', data)
        self.assertEqual(data['tracker']['cells'], 92)
        self.assertEqual(data['output']['cells'], 85)
        self.assertEqual(data['tracker']['modes']['periodic']['addedCorrect'], 1)
        self.assertEqual(data['output']['modes']['swift']['correct'], 85)

    def boundary_paths(self):
        root = self.paths[0].parent/'boundaries'
        root.mkdir()
        return fixture(root, recovery.BOUNDARIES)

    def trio_paths(self):
        root = self.paths[0].parent/'trio'
        root.mkdir()
        return fixture(root, recovery.TRIO)

    def test_trio_cli_and_in_memory_report_use_swift_baseline(self):
        paths = self.trio_paths()
        result = subprocess.run([sys.executable, '-I', '-B', SCRIPT, '--trio', *paths, '--lag-ms', '80'],
                                capture_output=True, text=True, check=True)
        self.assertNotIn(str(paths[0].parent), result.stdout)
        data = json.loads(result.stdout)
        traces = recovery.read_trio(*paths)
        with patch.object(recovery.control.stages, 'read_trace', side_effect=AssertionError):
            self.assertEqual(recovery.trio_report(traces), data)
        self.assertEqual(recovery.trio(*paths), data)
        for stage in ('tracker', 'output'):
            self.assertEqual(list(data[stage]['modes']), ['fcpe', 'swift', 'sustain'])
            for row in data[stage]['modes'].values():
                self.assertEqual(row['extraAll'], sum(row[k] for k in (
                    'extraBefore', 'extraAfter', 'extraBetween', 'extraEdges', 'extraVoiced')))
        self.assertEqual(data['tracker']['sharedPairs'], 91)
        self.assertEqual(data['output']['sharedPairs'], 85)
        self.assertEqual([x['addedCorrect'] for x in data['tracker']['modes'].values()], [1, 0, 1])
        self.assertEqual([x['central']['blocks'] for x in data['windows'].values()], [1, 0, 1])

    def test_trio_requires_clean_revision_and_matching_stock_settings(self):
        paths = self.trio_paths()
        for p in paths:
            path = p/'manifest.json'
            path.write_text(path.read_text().replace('abcdef1', 'abcdef1-dirty'))
        with self.assertRaisesRegex(ValueError, 'clean revision'):
            recovery.read_trio(*paths)
        for p in paths:
            path = p/'manifest.json'
            path.write_text(path.read_text().replace('abcdef1-dirty', 'abcdef1'))
        for i, key, value in [(0, 'commit', '1234567'), (0, 'threshold', 0.5), (1, 'threshold', 0.2),
                              (0, 'seed', 2), (0, 'pitch', 0), (1, 'gated', True), (2, 'gain', 0.8),
                              (2, 'recoverySupport', 'adjacent'), (2, 'periodicRecovery', False),
                              (0, 'noiseSHA256', 'e'*64), (2, 'phoneSHA256', 'f'*64),
                              (2, 'confidence', [0.8]*66), (2, 'rawHz', [221]*66)]:
            with self.subTest(key=key):
                path = paths[i]/'manifest.json'
                original = path.read_text()
                data = json.loads(original)
                block = data['blocks'][0]
                target = block if key in block else data
                target[key] = value
                if key == 'rawHz':
                    block['shiftedHz'] = [442]*66
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    recovery.read_trio(*paths)
                path.write_text(original)
        with self.assertRaises(ValueError):
            recovery.read_trio(*paths[::-1])
        with (paths[0]/'audio.f32').open('r+b') as handle:
            handle.write(np.float32(0.25).tobytes())
        with self.assertRaisesRegex(ValueError, 'different input'):
            recovery.read_trio(*paths)

    def test_trio_checks_added_confidence_in_context_and_at_thresholds(self):
        traces = recovery.read_trio(*self.trio_paths())
        stock, sustain = [t[0]['blocks'][0] for t in traces[1:]]
        stock['rawHz'][0] = stock['shiftedHz'][0] = 0
        stock['confidence'][0] = sustain['confidence'][0] = 0.2
        recovery.validate(traces, recovery.TRIO)
        for score in [0.19, 0.5]:
            stock['confidence'][0] = sustain['confidence'][0] = score
            with self.assertRaises(ValueError):
                recovery.trio_report(traces)

    def test_trio_arguments_and_lag(self):
        paths = self.trio_paths()
        for args in [('--trio', *paths[:2]), ('--trio', '--boundaries', *paths)]:
            proc = subprocess.run([sys.executable, '-I', '-B', SCRIPT, *args], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn(str(paths[0].parent), proc.stderr)
        with self.assertRaisesRegex(ValueError, 'lag'):
            recovery.trio(*paths, lag_ms=71)

    def test_boundary_cli_all_swift_and_added_relative_to_stock(self):
        result = subprocess.run([sys.executable, '-I', '-B', SCRIPT, '--boundaries', *self.boundary_paths(),
                                 '--lag-ms', '80'], capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        for stage in ('tracker', 'output'):
            self.assertEqual(list(data[stage]['modes']), list(recovery.BOUNDARIES))
            for row in data[stage]['modes'].values():
                self.assertIn('removedUnvoiced', row)
        self.assertEqual([r['addedCorrect'] for r in data['tracker']['modes'].values()], [0, 1, 1, 0, 1])

        self.assertEqual(data['windows']['swift']['unchanged']['blocks'], 10)
        self.assertEqual(data['windows']['periodic']['central']['blocks'], 1)

    def test_window_changes_count_context_tails_and_current_output(self):
        stock, _, _, trace, _ = [recovery.control.stages.read_trace(p) for p in self.boundary_paths()]
        # B=10, R=16, skip=50. Central [53,63) wins over simultaneous changes
        # in either tail. A changed overlap wins over history alone.
        for i, cells in enumerate(([49], [2,52], [63], [53], [1,50,62,65])):
            for j in cells:
                trace[0]['blocks'][i]['rawHz'][j] = 330
        trace[2][[0,2,4], -1] = 1e-8
        trace[0]['blocks'][1]['offset'] = 1
        trace[0]['blocks'][4]['offset'] = 2
        # First and last sample of separate blocks, including one unchanged window.
        trace[-1][[4799, 4800, 5*4800]] += 1e-10
        result = recovery.window_changes(stock, trace)
        for group, expected in [('unchanged', (5,0,0,1)), ('historyOnly', (1,1,0,1)),
                                ('overlapOnly', (2,1,1,1)), ('central', (2,1,1,0))]:
            fields = ('blocks', 'synthChanged', 'offsetChanged', 'outputChanged')
            self.assertEqual(tuple(result[group][k] for k in fields), expected)

    def test_boundary_partition_at_fifty_ms_and_cropped_edges(self):
        ref = np.zeros(35)
        ref[[12,20]] = 220
        baseline = ref.copy()
        baseline[[5,6]] = 220
        test = ref.copy()
        test[[0,5,7,16,25,30]] = 220
        result = recovery.summarize(ref, [baseline, test, test, ref, test], recovery.BOUNDARIES)
        row = result['modes']['periodic']
        keys = ('extraBefore','extraAfter','extraBetween','extraVoiced','extraEdges')
        self.assertEqual([row[k] for k in keys], [1,1,1,1,2])
        for x in result['modes'].values():
            self.assertEqual(x['extraAll'], sum(x[k] for k in keys))
            self.assertEqual(x['extraAll'], 2+x['addedUnvoiced']-x['removedUnvoiced'])
        self.assertEqual([row['addedUnvoiced'], row['removedUnvoiced']], [5,1])
        tiny = np.zeros(7)
        short = recovery.summarize(tiny, [np.ones(7)]*5, recovery.BOUNDARIES)
        self.assertEqual(short['modes']['swift']['extraEdges'], 7)
        legacy = recovery.summarize(ref, [test, baseline, test, ref])
        self.assertNotIn('extraBefore', legacy['modes']['periodic'])

    def test_support_cannot_change_existing_or_add_unrecovered_values(self):
        paths = self.boundary_paths()
        for folder, index, hz, reason in [(2, 54, 219, 'existing pitch'),
                                          (2, 55, 222, 'outside periodic'),
                                          (1, 55, 0, 'outside periodic')]:
            path = paths[folder]/'manifest.json'
            original = path.read_text()
            data = json.loads(original)
            data['blocks'][2]['rawHz'][index] = hz
            data['blocks'][2]['shiftedHz'][index] = hz*2
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, reason):
                recovery.boundaries(*paths)
            path.write_text(original)

    def test_sustain_and_interior_cannot_recover_more_than_adjacent_in_history(self):
        traces = [recovery.control.stages.read_trace(p) for p in self.boundary_paths()]
        # Change only a context frame. Its periodic recovery is absent from adjacent.
        for mode, trace in zip(recovery.BOUNDARIES, traces):
            block = trace[0]['blocks'][1]
            block['confidence'][0] = 0.3
            if mode != 'periodic':
                block['rawHz'][0] = block['shiftedHz'][0] = 0
        recovery.validate(traces, recovery.BOUNDARIES)
        for trace in traces[3:]:
            block = trace[0]['blocks'][1]
            block['rawHz'][0], block['shiftedHz'][0] = 220, 440
            with self.assertRaisesRegex(ValueError, 'outside adjacent'):
                recovery.validate(traces, recovery.BOUNDARIES)
            block['rawHz'][0] = block['shiftedHz'][0] = 0

    def test_cli_requires_exactly_five_boundary_or_four_legacy_traces(self):
        paths = self.boundary_paths()
        for args in [('--boundaries', *paths[:4]), tuple(paths)]:
            proc = subprocess.run([sys.executable, '-I', '-B', SCRIPT, *args], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)
            self.assertIn('expected trace directories', proc.stderr)

    def test_support_and_legacy_modes_are_not_interchangeable(self):
        paths = self.boundary_paths()
        with self.assertRaises(ValueError):
            recovery.evaluate(*self.paths[:3], paths[2])
        with self.assertRaises(ValueError):
            recovery.boundaries(paths[0], paths[1], paths[3], paths[2], paths[4])
        with self.assertRaises(ValueError):
            recovery.boundaries(*self.paths, paths[4])
        for folder, field, value in [(0, 'recoverySupport', None), (1, 'recoverySupport', 'adjacent'),
                                      (2, 'periodicRecovery', False), (3, 'threshold', 0.2),
                                      (4, 'recoverySupport', 'interior')]:
            path = paths[folder]/'manifest.json'
            original = path.read_text()
            data = json.loads(original)
            data[field] = value
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                recovery.boundaries(*paths)
            path.write_text(original)

    def test_grid_matches_input_at_exact_samples_and_output_lag(self):
        traces = [recovery.control.stages.read_trace(p) for p in self.paths]
        mic = np.arange(16000, dtype=float)
        # Native output t is centred at 160*t - 272. The central 10 cells start
        # at t=53 in a window whose start precedes this block by 56 frames.
        def sample(x, ratio=1):
            return x[::160]
        with patch.object(recovery, 'pyin16', side_effect=sample), \
                patch.object(recovery, 'summarize', side_effect=lambda ref, xs, names: (ref, xs)):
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
