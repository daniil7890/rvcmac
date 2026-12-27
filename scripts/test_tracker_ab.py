"""Private tracker A/B tests with synthetic tones only."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

spec = importlib.util.spec_from_file_location('tracker_ab', Path(__file__).with_name('tracker_ab.py'))
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
tones = ab.load('test_f0_stages')


def pair(root, name):
    folders = []
    for tracker, hz in [('fcpe', 440), ('swiftf0', 330)]:
        path = root/(name+tracker)
        path.mkdir()
        m = tones.fixture(path, synth_hz=hz)
        m.update(tracker=tracker, nsfPhase='reset', indexRatio=0, protect=0.5,
                 commit='abcdef1', threshold=.006 if tracker == 'fcpe' else .5,
                 compute='cpu', inputRate=16000, gateDB=-60, gateHysteresisDB=6, gateHoldMs=200, warmup=10)
        for block in m['blocks']:
            block.update(phoneSHA256='a'*64, noiseSHA256='b'*64, sineSHA256='c'*64, gain=1)
        (path/'manifest.json').write_text(json.dumps(m))
        folders.append(path)
    return folders


class TrackerABTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a, self.b = pair(self.root, 'private-source')

    def test_blind_order_controls_and_no_metadata(self):
        out = self.root/'session'
        self.assertEqual(ab.build(out, [(self.a, self.b), pair(self.root, 'other')]), 4)
        kit = out/'listen'
        key = json.loads((out/'key.json').read_text())
        page = (kit/'index.html').read_text()
        self.assertIn(key['session'], page)
        self.assertNotIn('__COUNT__', page)
        self.assertNotIn('private-source', page)
        self.assertEqual(len(list(kit.iterdir())), 9)
        self.assertEqual(sorted(row['fcpe'] for row in key['trials']), ['A','B','control','control'])
        for i, row in enumerate(key['trials'], 1):
            a, b = [sf.read(kit/f'{i}-{letter}.wav')[0] for letter in 'AB']
            self.assertEqual(np.array_equal(a,b), row['fcpe'] == 'control')
            if row['fcpe'] != 'control':
                x = a if row['fcpe'] == 'A' else b
                peak = np.argmax(abs(np.fft.rfft(x)))*16000/len(x)
                self.assertAlmostEqual(peak, 440)
        m = json.loads((out/'measurements.json').read_text())[0]
        self.assertGreater(m['pre']['sharedPairs'], 20)
        self.assertEqual(m['fcpe']['wide']['errors'], 0)
        self.assertGreater(m['swiftf0']['wide']['errors'], 0)
        with self.assertRaises(FileExistsError):
            ab.build(out, [(self.a, self.b)])
        self.assertEqual(json.loads((out/'key.json').read_text()), key)

    def test_mismatch_and_changed_features_fail_closed(self):
        path = self.b/'manifest.json'
        original = path.read_text()
        for field, value in [('pitch',0),('commit','unknown'),('tracker','fcpe'),('indexRatio',.1),
                             ('center16',-368),('periodicRecovery',True),('phoneSHA256','f'*64),('noiseSHA256','e'*64)]:
            with self.subTest(field=field):
                m = json.loads(original)
                target = m['blocks'][0] if field.endswith('SHA256') else m
                target[field] = value
                path.write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    ab.read_pair(self.a, self.b)

    def test_different_input_and_duplicate_trace(self):
        with self.assertRaises(ValueError):
            ab.build(self.root/'repeat', [(self.a, self.b)]*2)
        with (self.b/'audio.f32').open('r+b') as handle:
            handle.write(np.float32(0.25).tobytes())
        with self.assertRaisesRegex(ValueError, 'different input'):
            ab.build(self.root/'invalid', [(self.a, self.b)])
        self.assertFalse((self.root/'invalid'/'listen').exists())

    def test_common_headroom_and_rms(self):
        a = tones.tone(16000, 300)
        b = a*.01
        x,y = ab.level_pair([a,b], 16000)
        np.testing.assert_allclose(x, y, atol=1e-10)
        a[300] = 9
        x,y = ab.level_pair([a,b], 16000)
        self.assertAlmostEqual(np.max(abs(x)), .9)
        self.assertAlmostEqual(np.mean(x*x), np.mean(y*y))

    def test_silence_nan_length_and_stereo(self):
        x = tones.tone(16000, 300)
        for bad in [np.zeros_like(x), x*np.nan, x[:-1], np.stack([x,x])]:
            with self.assertRaises(ValueError):
                ab.level_pair([x, bad], 16000)


if __name__ == '__main__':
    unittest.main()
