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

    def test_periodic_recovery_only_permits_weak_supported_candidates(self):
        m = fixture(self.folder)
        manifest = self.folder/'manifest.json'
        m.update(tracker='swiftf0', threshold=0.5, periodicRecovery=True)
        m['blocks'][0]['confidence'][4] = 0.2
        manifest.write_text(json.dumps(m))
        stages.read_trace(self.folder)
        for key, value in [('tracker', 'fcpe'), ('holdThreshold', 0.2), ('periodicRecovery', 1),
                           ('threshold', 0.2), ('nsfPhase', 'carry'), ('center16', -368)]:
            with self.subTest(key=key):
                manifest.write_text(json.dumps({**m, key: value}))
                with self.assertRaises(ValueError):
                    stages.read_trace(self.folder)
        for score, hz in [(0.19, 220), (0.25, 30), (0.5, 0), (1.1, 200)]:
            m['blocks'][0]['confidence'][4] = score
            m['blocks'][0]['rawHz'][4] = hz
            manifest.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                stages.read_trace(self.folder)

    def test_recovery_support_requires_marked_periodic_trace(self):
        m = fixture(self.folder)
        manifest = self.folder/'manifest.json'
        m.update(tracker='swiftf0', threshold=0.5)
        for mode in ('adjacent', 'interior', 'sustain'):
            manifest.write_text(json.dumps({**m, 'recoverySupport': mode}))
            with self.assertRaises(ValueError):
                stages.read_trace(self.folder)
            manifest.write_text(json.dumps({**m, 'recoverySupport': mode, 'periodicRecovery': True}))
            stages.read_trace(self.folder)
        for mode in ('on', 'unknown', None, True):
            manifest.write_text(json.dumps({**m, 'recoverySupport': mode, 'periodicRecovery': True}))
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

    def test_tail_direction_excludes_exact_boundaries(self):
        ref = (np.full(30, 200.), np.ones(30, bool))
        cents = np.array([600, -600, 610, -610, 1200, -1200] * 5)
        out = (ref[0] * 2**(cents/1200), ref[1])
        metrics = self.compare.paired(ref, [out, ref], 1, 0)['metrics'][0]
        self.assertEqual((metrics['above600'], metrics['belowMinus600']), (10, 10))
        self.assertEqual((metrics['nearUpperOctave'], metrics['nearLowerOctave']), (5, 5))

    def test_too_few_pairs_give_no_verdict(self):
        x = (np.full(15, 220.), np.ones(15, bool))
        self.assertEqual(self.compare.paired(x, [x, x], 1, 0)["metrics"], [])
        with self.assertRaises(ValueError):
            self.compare.paired(x, [x, x], 1, 20)


class TestSynthControl(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('synth_control', Path(__file__).with_name('synth_control.py'))
        self.sc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.sc)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def controlled(self, hz=440):
        m = fixture(self.folder, synth_hz=hz)
        m.update(controlHz=220, protect=0.5, nsfPhase='reset', compute='cpu',
                 inputRate=16000, indexRatio=0.75, gateDB=-60, gateHysteresisDB=6,
                 gateHoldMs=200, warmup=10)
        for block in m['blocks']:
            block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64,
                         gain=1, rawHz=[180]*16)
        (self.folder/'manifest.json').write_text(json.dumps(m))
        return stages.read_trace(self.folder)

    def test_control_target_is_not_the_original_tracker(self):
        result = self.sc.measure(self.controlled())
        self.assertEqual(result['targetHz'], 440)
        self.assertGreater(result['ac']['pairs'], 20)
        self.assertEqual(result['ac']['gt100'], 0)
        self.assertEqual(result['yin']['gt100'], 0)
        with self.assertRaises(ValueError):
            stages.analyze(self.folder)
        wrong = self.sc.measure(self.controlled(220))
        self.assertEqual(wrong['ac']['octaveDown'], wrong['cells'])
        self.assertEqual(wrong['bothWrong'], wrong['cells'])

    def test_tensor_checks_refuse_unknown_or_changed_inputs(self):
        a, b = self.controlled(), self.controlled()
        self.assertTrue(all(self.sc.match_inputs(a, b).values()))
        block = b[0]['blocks'][0]
        block['sineSHA256'] = 'f'*64
        self.assertFalse(self.sc.match_inputs(a, b)['samePitchInputs'])
        for key in ('phoneSHA256', 'noiseSHA256'):
            original = block[key]
            for value in ('', '0'*64):
                block[key] = value
                with self.assertRaises(ValueError):
                    self.sc.match_inputs(a, b)
            block[key] = original
        b[1][0, 0] += 1
        with self.assertRaises(ValueError):
            self.sc.match_inputs(a, b)

    def test_control_rejects_bad_metadata_and_pitch(self):
        meta = self.controlled()[0]
        for key, value in [('protect', 0.33), ('controlHz', 0), ('controlHz', 330),
                           ('nsfPhase', 'carry'), ('controlHz', float('nan'))]:
            (self.folder/'manifest.json').write_text(json.dumps({**meta, key: value}))
            with self.assertRaises(ValueError):
                stages.read_trace(self.folder)

    def test_natural_windows_have_disjoint_groups(self):
        fixture(self.folder)
        t = stages.read_trace(self.folder)
        result = self.sc.natural(t)
        self.assertEqual(result['stable']['requested'], 56)
        self.assertEqual(result['stable']['gt100'], 0)
        for block in t[0]['blocks']:
            block['rawHz'][7] = block['shiftedHz'][7] = 0
            block['rawHz'][12] = 330
            block['shiftedHz'][12] = 660
        result = self.sc.natural(t)
        self.assertGreater(result['boundary']['requested'], 0)
        self.assertGreater(result['moving']['requested'], 0)
        self.assertEqual(sum(r['requested'] for r in result.values()), 48)


class TestPitchWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('f0_windows', Path(__file__).with_name('f0_windows.py'))
        cls.win = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.win)

    def test_fft_pair_weights_match_direct_sums(self):
        rng = np.random.default_rng(42)
        signal = rng.normal(size=(3, 1024)) + 2.5
        t = np.arange(1024)-511.5
        g = np.exp(-.25*(t/80)**2)
        corr, ms = stages._centered_corr(signal, 245)
        centered = signal - np.average(signal, weights=g*g, axis=1)[:, None]
        np.testing.assert_allclose(ms, np.average(centered**2, weights=g*g, axis=1))
        for lag in (1, 15, 73, 245, 246):
            weight = g[lag:]*g[:-lag]
            a, b = centered[:, lag:], centered[:, :-lag]
            direct = (weight*a*b).sum(axis=1)/np.sqrt((weight*a*a).sum(axis=1)*(weight*b*b).sum(axis=1))
            np.testing.assert_allclose(corr[:, lag-1], direct, atol=1e-12)

    def test_clean_harmonics_missing_fundamental_and_noise(self):
        rng = np.random.default_rng(42)
        hz = np.repeat([65.5, 80., 110., 220., 330., 440., 660., 880., 1000.], 16)
        p = 2*np.pi*(hz[:, None]*np.arange(1024)/16000 + rng.random((len(hz), 1)))
        grid = np.full((len(hz), 1), 512)
        for x in (np.sin(p), .25*np.sin(p)+np.sin(2*p)+.5*np.sin(3*p), np.sin(2*p)+np.sin(3*p)):
            y = stages.track(x, grid, centered=True).ravel()
            self.assertTrue(np.all(y > 0))
            self.assertLess(np.abs(1200*np.log2(y/hz)).max(), 100)
        noise = rng.normal(size=p.shape)
        self.assertTrue(np.all(stages.track(noise, grid, centered=True) == 0))

    def test_no_padding_and_no_octave_correction_from_target(self):
        grid = np.array([[511, 512, 513]])
        signal = tone(1024, 880)[None, :]
        local = stages.track(signal, grid, centered=True)
        self.assertTrue(np.isnan(local[0, [0, 2]]).all())
        row = self.win.tally(np.full(grid.shape, 440.), (stages.track(signal, grid), local),
                             np.ones_like(grid, dtype=bool))
        self.assertEqual(row['common'], 1)
        self.assertEqual(row['local']['sharedErrors'], 1)
        self.assertEqual(row['disagree'], 0)
        self.assertEqual(stages.track(np.zeros_like(signal), grid, centered=True)[0, 1], 0)

    def test_coverage_is_separate_from_changes_on_common_frames(self):
        row = self.win.tally(np.array([220., 220., 220., 0.]),
                             (np.array([220., 440., 0., 440.]), np.array([440., 0., 220., 440.])),
                             np.ones(4, dtype=bool))
        self.assertEqual(row['voiced'], 3)
        self.assertEqual(row['common'], 1)
        self.assertEqual(row['wide'], dict(detected=2, errors=1, sharedErrors=0))
        self.assertEqual(row['local'], dict(detected=2, errors=1, sharedErrors=1))

    def test_profiles_count_misses_on_the_same_requested_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'first', Path(tmp)/'second'
            for folder in (a, b):
                folder.mkdir()
                m = fixture(folder, synth_hz=440 if folder == a else 0)
                m.update(protect=.5, nsfPhase='reset', compute='cpu', inputRate=16000,
                         indexRatio=0, gateDB=-60, gateHysteresisDB=6, gateHoldMs=200, warmup=10)
                for block in m['blocks']:
                    block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64, gain=1)
                (folder/'manifest.json').write_text(json.dumps(m))
            result = self.win.profiles(a, b)
            self.assertEqual(result['first']['voiced'], result['second']['voiced'])
            self.assertEqual(result['first']['wide']['detected'], result['first']['voiced'])
            self.assertEqual(result['second']['neither'], result['first']['voiced'])
            self.assertGreater(result['second']['neither'], 0)
            for field in ('sineSHA256', 'phoneSHA256', 'noiseSHA256'):
                before = m['blocks'][0][field]
                m['blocks'][0][field] = 'd'*64
                (b/'manifest.json').write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    self.win.profiles(a, b)
                m['blocks'][0][field] = before
            m['blocks'][1]['rawHz'][7] = 330
            (b/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'identical natural'):
                self.win.profiles(a, b)

    def test_octave_distinguishes_silence_from_a_missing_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'base', Path(tmp)/'high'
            for folder, shift in ((a, 0), (b, 12)):
                folder.mkdir()
                m = fixture(folder, synth_hz=220 if shift == 0 else 440)
                m.update(pitch=shift, protect=.5, nsfPhase='reset', compute='cpu',
                         inputRate=16000, indexRatio=.75, gateDB=-60, gateHysteresisDB=6,
                         gateHoldMs=200, warmup=10)
                for block in m['blocks']:
                    block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64,
                                 gain=1, shiftedHz=[220 if shift == 0 else 440]*16)
                (folder/'manifest.json').write_text(json.dumps(m))
            row = self.win.octave(a, b)['synth']
            self.assertEqual(row['base'], row['retained'])
            self.assertEqual(row['byTarget']['660']['base'], row['base'])
            self.assertGreater(row['base'], 0)
            with self.assertRaises(ValueError):
                self.win.octave(b, a)
            data = np.fromfile(b/'audio.f32', dtype='<f4').reshape(8, -1)
            for x, field in ((0., 'belowBoth'), (np.random.default_rng(42).normal(size=(8, 2080)), 'aboveBoth')):
                data[:, 1600:3680] = x
                data.tofile(b/'audio.f32')
                row = self.win.octave(a, b)['synth']
                self.assertEqual(row['neither'], row['base'])
                self.assertEqual(row[field], row['base'])
            m['blocks'][0]['rawHz'][0] = 100
            (b/'manifest.json').write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'matched natural'):
                self.win.octave(a, b)

    def test_constant_sweep_accepts_cross_tracker_and_detects_wrong_tone(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'first', Path(tmp)/'second'
            for folder, hz in ((a, 220), (b, 440)):
                folder.mkdir()
                m = fixture(folder)
                m.update(tracker='swiftf0' if folder == a else 'fcpe', controlHz=hz,
                         protect=.5, nsfPhase='reset', compute='cpu', inputRate=16000,
                         indexRatio=.75, gateDB=-60, gateHysteresisDB=6, gateHoldMs=200, warmup=10)
                for block in m['blocks']:
                    block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64,
                                 gain=1, shiftedHz=[hz*2]*16)
                (folder/'manifest.json').write_text(json.dumps(m))
            result = self.win.constants(a, b)
            self.assertEqual(result['oscillator'][1]['local']['errors'], 0)
            self.assertEqual(result['synth'][0]['local']['errors'], 0)
            self.assertEqual(result['synth'][1]['local']['errors'], result['cells'])
            correct, wrong = [item['spectrum'] for item in result['synth']]
            self.assertEqual(correct['peakNear'], result['cells'])
            self.assertGreater(correct['fractionSum']/correct['active'], .99)
            self.assertEqual(wrong['peakNear'], 0)
            self.assertLess(wrong['fractionSum']/wrong['active'], .01)
            with self.assertRaises(ValueError):
                self.win.compare(a, b)
            fixture(b, synth_hz=0)
            self.assertEqual(self.win.spectrum(stages.read_trace(b), np.array([4]), 440)['active'], 0)

    def test_paired_traces_validate_noise_pitch_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = (Path(tmp)/label for label in ('swiftf0', 'fcpe'))
            for folder in (a, b):
                folder.mkdir()
                m = fixture(folder)
                m.update(tracker=folder.name, protect=.5, nsfPhase='reset', compute='cpu',
                         inputRate=16000, indexRatio=.75, gateDB=-60, gateHysteresisDB=6,
                         gateHoldMs=200, warmup=10)
                for block in m['blocks']:
                    block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64, gain=1)
                (folder/'manifest.json').write_text(json.dumps(m))
            result = self.win.compare(a, b)
            self.assertGreater(result['swiftf0']['synth']['matched']['all']['common'], 0)
            with self.assertRaises(ValueError):
                self.win.compare(b, a)
            path = b/'manifest.json'
            m['blocks'][0]['noiseSHA256'] = 'f'*64
            path.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'different tensor'):
                self.win.compare(a, b)
            m['blocks'][0]['noiseSHA256'] = 'b'*64
            m['blocks'][0]['rawHz'][7] = 330
            path.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, 'pitch multiplier'):
                self.win.compare(a, b)


class TestPitchTransitions(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('pitch_transitions', Path(__file__).with_name('pitch_transitions.py'))
        self.pt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.pt)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def trace(self, pattern):
        folder = self.root/pattern
        folder.mkdir()
        m = fixture(folder)
        m.update(controlHz=220, controlPattern=pattern, threshold=0.006, protect=0.5, nsfPhase='reset',
                 compute='cpu', inputRate=16000, indexRatio=0.75, gateDB=-60,
                 gateHysteresisDB=6, gateHoldMs=200, warmup=10)
        for i, block in enumerate(m['blocks']):
            grid = (i+1)*10-16+np.arange(16)
            block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64,
                         gain=1, shiftedHz=(440*stages.control_curve(pattern, grid)).tolist())
        (folder/'manifest.json').write_text(json.dumps(m))
        return folder

    def test_grid_rollover_and_overlap_validation(self):
        grid = np.array([-1, 0, 22, 23, 45, 46])
        np.testing.assert_array_equal(stages.control_curve('gap', grid), [0, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(stages.control_curve('step', grid), [1.5, 1, 1, 1.5, 1.5, 1])
        path = self.trace('glide')
        m = stages.read_trace(path)[0]
        m['blocks'][1]['shiftedHz'][0] = 0
        (path/'manifest.json').write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            stages.read_trace(path)
        with self.assertRaises(ValueError):
            stages.control_curve('unknown', grid)

    def test_controls_are_qualified_and_order_matters(self):
        paths = [self.trace(p) for p in ('constant', 'step', 'glide', 'gap')]
        result = self.pt.compare(*paths)
        spec = importlib.util.spec_from_file_location('f0_windows', Path(__file__).with_name('f0_windows.py'))
        windows = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(windows)
        control = windows.compare(paths[1], paths[2])
        step = control['step']['oscillator']['switch']
        self.assertEqual(step['voiced'], step['common'])
        self.assertEqual(step['wide']['errors'], result['oscillator']['switch']['first']['errors'])
        self.assertLess(step['local']['errors'], step['wide']['errors'])
        self.assertEqual(control['glide']['oscillator']['switch']['local']['errors'], 0)
        self.assertGreater(result['synth']['switch']['cells'], 0)
        self.assertEqual(result['oscillator']['gap']['detected'], 0)
        self.assertGreater(result['oscillator']['gap']['cells'], 0)
        with self.assertRaises(ValueError):
            self.pt.compare(*paths[::-1])

    def test_coverage_is_not_confused_with_pitch_errors(self):
        ref = np.array([100, 100, 100, 100])
        a = (ref, np.array([100, 0, 200, 200]))
        b = (ref, np.array([100, 200, 0, 100]))
        result = self.pt.tally(a, b, np.ones(4, bool))
        self.assertEqual(result['pairs'], 2)
        self.assertEqual(result['first'], dict(detected=3, errors=1))
        self.assertEqual(result['second'], dict(detected=3, errors=0))


if __name__ == '__main__':
    unittest.main()
