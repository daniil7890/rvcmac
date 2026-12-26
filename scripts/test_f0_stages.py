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

    def test_truncated_audio_is_rejected(self):
        fixture(self.folder)
        (self.folder/'audio.f32').write_bytes(b'')
        with self.assertRaises(ValueError):
            stages.analyze(self.folder)


if __name__ == '__main__':
    unittest.main()
