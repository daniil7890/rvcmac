"""Synthetic tests for f0_stages, independent of voices, Core ML and speech."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

spec = importlib.util.spec_from_file_location('f0_stages', Path(__file__).with_name('f0_stages.py'))
stages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stages)


def tone(samples, hz, start=0):
    return 0.4 * np.sin(2*np.pi*hz*(np.arange(samples)+start)/16000)


def fixture(folder, synth_hz=440):
    blocks = []
    output = []
    with (folder/'audio.f32').open('wb') as audio:
        for i in range(8):
            # Two frames of context, one for SOLA search, offset 5 ms.
            blocks.append(dict(start16=1600*i, offset=80, gated=False,
                               rawHz=[220]*16, shiftedHz=[440]*16, coarse=[120]*16,
                               confidence=[0.99]*16, phase=[0]*14))
            segment = tone(2080, synth_hz, 1600*i)
            mixed = segment[80:1680]
            output.append(mixed)
            np.concatenate([tone(1600, 220, i*1600), segment, segment, mixed]).astype('<f4').tofile(audio)
    m = dict(schema=1, tracker='fcpe', hop16=160, center16=-272, blockF=10,
             skip=3, regionF=13, fadeSamples=320, pitch=12, modelRate=16000,
             outputRate=16000, seed=1, blocks=blocks)
    (folder/'manifest.json').write_text(json.dumps(m))
    sf.write(folder/'output.wav', np.concatenate(output), 16000, subtype='FLOAT')
    return m


class TestF0Stages(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_silence_unsupported_and_voiced_are_distinct(self):
        windows = np.stack([np.zeros(1600), tone(1600, 220)])
        hz = stages.track(windows, np.array([[0, 800], [800, 1400]]))
        self.assertTrue(np.isnan(hz[0, 0]) and np.isnan(hz[1, 1]))
        self.assertEqual(hz[0, 1], 0)
        self.assertAlmostEqual(hz[1, 0], 220, delta=0.1)
        result = stages.stats(np.array([220., 220., 0]), np.array([0., 220., 220.]), True)
        self.assertEqual((result['recall'], result['precision']), (0.5, 0.5))

    def test_exact_octave_and_independent_segment_edges(self):
        fixture(self.folder)
        result = stages.analyze(self.folder)
        self.assertEqual(result['frames'], 80)
        for stage in result['common'].values():
            self.assertGreater(stage['pairs'], 20)
            self.assertLess(stage['median'], 1)
        self.assertLess(result['byStage']['synth']['valid'], result['byStage']['sola']['valid'])
        self.assertIsNone(result['solaOverlap']['recall'])

    def test_wrong_synth_pitch_is_localized_before_sola(self):
        fixture(self.folder, synth_hz=220)
        tr = stages.analyze(self.folder)['transitions']
        self.assertAlmostEqual(tr['tracker_synth']['bias'], -1200, delta=1)
        self.assertEqual(tr['synth_src']['gt100'], 0)
        self.assertEqual(tr['src_sola']['gt100'], 0)

    def test_bad_shift_or_block_coordinates_are_rejected(self):
        for key, value in [('offset', 200), ('start16', 3), ('confidence', []), ('shiftedHz', [220]*16)]:
            with self.subTest(field=key):
                m = fixture(self.folder)
                m['blocks'][2][key] = value
                (self.folder/'manifest.json').write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    stages.analyze(self.folder)

    def test_trace_phase_matches_declared_mode_and_block_advance(self):
        m = fixture(self.folder)
        manifest = self.folder/'manifest.json'
        m['blocks'][0]['phase'][10] = 0.25
        m['blocks'][0]['phase'][-1] = 0.75
        m['blocks'][1]['phase'][0] = 0.25
        for mode in ('reset', 'other', 'carry'):
            m['nsfPhase'] = mode
            manifest.write_text(json.dumps(m))
            if mode == 'carry':
                stages.read_trace(self.folder)
            else:
                with self.assertRaises(ValueError):
                    stages.read_trace(self.folder)
        m['blocks'][1]['phase'][0] = 0.75
        manifest.write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            stages.read_trace(self.folder)

    def test_hysteresis_trace_must_replay_from_each_window_start(self):
        m = fixture(self.folder)
        manifest = self.folder/'manifest.json'
        m.update(tracker='swiftf0', threshold=0.5, holdThreshold=float(np.float32(0.2)))
        m['blocks'][0]['confidence'][4] = 0.2
        manifest.write_text(json.dumps(m))
        stages.read_trace(self.folder)
        for key, value in [('tracker', 'fcpe'), ('holdThreshold', 0), ('holdThreshold', 0.51),
                           ('holdThreshold', None), ('holdThreshold', 1e-80),
                           ('nsfPhase', 'carry'), ('center16', -368)]:
            with self.subTest(key=key, value=value):
                manifest.write_text(json.dumps({**m, key: value}))
                with self.assertRaises(ValueError):
                    stages.read_trace(self.folder)
        m['blocks'][1]['confidence'][0] = 0.21
        manifest.write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            stages.read_trace(self.folder)

    def test_truncated_audio_is_rejected(self):
        fixture(self.folder)
        (self.folder/'audio.f32').write_bytes(b'')
        with self.assertRaises(ValueError):
            stages.analyze(self.folder)


class TestPitchPairs(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('compare_pitch', Path(__file__).with_name('compare_pitch.py'))
        self.compare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.compare)

    def test_pre_sola_is_independent_of_selected_offset_and_detects_wrong_pitch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder)
            normal = stages.read_trace(folder)
            fixture(folder, synth_hz=220)
            wrong = stages.read_trace(folder)
            for block in wrong[0]['blocks']:
                block['offset'] = 0
            result = self.compare.pre_sola(stages, [normal, wrong])
            self.assertEqual(result['cells'], 80)
            self.assertGreater(result['sharedPairs'], 20)
            self.assertLess(result['supported'], result['cells'])
            a, b = result['metrics']
            self.assertEqual(a['trackerSynth']['gt100'], 0)
            self.assertEqual(b['trackerSynth']['gt100'], 1)
            self.assertEqual(a['inputTracker'], b['inputTracker'])
            self.assertEqual(a['inputSynth']['pairs'], result['sharedPairs'])
            wrong[0]['center16'] = -368
            with self.assertRaises(ValueError):
                self.compare.pre_sola(stages, [normal, wrong])

    def test_pre_sola_rejects_bad_multiplier_and_handles_missing_voicing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder)
            t = stages.read_trace(folder)
            t[2].fill(0)
            self.assertEqual(self.compare.pre_sola(stages, [t])['metrics'], [])
            t[0]['blocks'][0]['shiftedHz'] = [0]*16
            with self.assertRaises(ValueError):
                self.compare.pre_sola(stages, [t])

    def test_shared_lag_excludes_frames_missing_from_either_output(self):
        ref = (np.full(30, 200.), np.ones(30, bool))
        a = (np.full(32, 400.), np.ones(32, bool))
        b = (np.full(32, 800.), np.ones(32, bool))
        a[1][2:5] = False
        b[1][-4:] = False
        result = self.compare.paired(ref, [a, b], 2, 2)
        self.assertEqual(result["ownPairs"], [27, 26])
        self.assertEqual(result["sharedPairs"], 23)
        self.assertEqual([x["gt100"] for x in result["metrics"]], [0, 1])

    def test_shared_mask_for_three_candidates_preserves_individual_coverage(self):
        ref = (np.full(30, 200.), np.ones(30, bool))
        outputs = [(np.full(30, 400.), np.ones(30, bool)) for _ in range(3)]
        for i, (hz, voiced) in enumerate(outputs):
            voiced[i] = False
            hz[10+i] = np.nan
        result = self.compare.paired(ref, outputs, 2, 0)
        self.assertEqual(result["ownPairs"], [28, 28, 28])
        self.assertEqual(result["sharedPairs"], 24)
        self.assertEqual([x["matched"] for x in result["voicing"]], [28]*3)
        self.assertEqual([x["gt100"] for x in result["metrics"]], [0]*3)
        self.assertTrue(ref[1].all())

    def test_edges_and_extra_voicing_exclude_adjacent_frames(self):
        reference = np.zeros(30, bool)
        reference[1:7] = True
        reference[19:24] = True  # too short for edge counts
        measured = reference.copy()
        measured[[1, 5, 6]] = False
        measured[[11, 12, 14]] = True
        result = self.compare.voicing_counts(reference, measured)
        self.assertEqual(result, dict(reference=11, detected=11, matched=8,
                                      onset=3, onsetMissed=1, offset=3, offsetMissed=2,
                                      unvoicedInterior=2, extraVoiced=1))

    def test_cropped_edges_and_short_windows(self):
        result = self.compare.voicing_counts([True]*8, [False]*8)
        self.assertEqual((result["onset"], result["offset"], result["unvoicedInterior"]), (0, 0, 0))
        with self.assertRaises(ValueError):
            self.compare.voicing_counts([True], [])

    def test_strict_threshold_excludes_exact_semitone(self):
        ref = (np.full(30, 200.), np.ones(30, bool))
        outputs = [(ref[0] * 2**(cents/1200), ref[1]) for cents in (100, -100, 110)]
        result = self.compare.paired(ref, outputs, 1, 0)
        self.assertEqual([x["gt100Strict"] for x in result["metrics"]], [0, 0, 1])

    def test_too_few_pairs_give_no_verdict(self):
        x = (np.full(15, 220.), np.ones(15, bool))
        self.assertEqual(self.compare.paired(x, [x, x], 1, 0)["metrics"], [])
        with self.assertRaises(ValueError):
            self.compare.paired(x, [x, x], 1, 20)


if __name__ == '__main__':
    unittest.main()
