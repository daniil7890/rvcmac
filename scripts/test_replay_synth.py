"""Synthetic tests for private tensor replay. No user weights or speech required."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


spec = importlib.util.spec_from_file_location('replay_synth', Path(__file__).with_name('replay_synth.py'))
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/'inputs.f32'
        self.layout = dict(version=1, phoneChannels=256, noiseChannels=2, noiseFrames=26)
        self.meta = dict(synthInputs=self.layout, skip=25, regionF=2, modelRate=16000, blocks=[])
        self.data = np.arange(2*(27*256 + 2*26 + 320), dtype='<f4').reshape(2, -1)
        self.data.tofile(self.path)
        for block in self.data:
            phone, noise, sine = np.split(block, (27*256, 27*256+52))
            self.meta['blocks'].append(dict(
                phoneSHA256=hashlib.sha256(phone).hexdigest(),
                noiseSHA256=hashlib.sha256(noise).hexdigest(),
                sineSHA256=hashlib.sha256(sine).hexdigest(), coarse=[100]*27))

    def test_roundtrip_preserves_block_boundaries_and_types(self):
        data = rs.read_inputs(self.root, self.meta)
        self.assertEqual(data['phone'].shape, (2, 1, 27, 256))
        self.assertEqual(data['noise'].shape, (2, 1, 2, 26))
        self.assertEqual(data['sine'].shape, (2, 1, 320, 1))
        self.assertEqual(data['pitch'].shape, (2, 1, 27))
        self.assertEqual(data['pitch'].dtype, np.int32)
        for i in range(2):
            combined = np.concatenate([data[k][i].ravel() for k in ('phone', 'noise', 'sine')])
            np.testing.assert_array_equal(combined, self.data[i])

    def test_refuse_truncated_extra_or_changed_data(self):
        for flat in (self.data.ravel()[:-1], np.append(self.data.ravel(), np.float32(0))):
            flat.tofile(self.path)
            with self.assertRaisesRegex(ValueError, 'length'):
                rs.read_inputs(self.root, self.meta)
        for col, key in ((0, 'phone'), (27*256, 'noise'), (-1, 'sine')):
            damaged = self.data.copy()
            damaged[1, col] *= -1
            damaged.tofile(self.path)
            with self.assertRaisesRegex(ValueError, 'digest mismatch: '+key):
                rs.read_inputs(self.root, self.meta)

    def test_nonfinite_data_and_missing_opt_in(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            rs.read_inputs(self.root, {})
        self.data[1, 1] = np.nan
        self.data.tofile(self.path)
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            rs.read_inputs(self.root, self.meta)

    def test_reject_inconsistent_layout_or_nonconstant_pitch(self):
        self.layout['noiseFrames'] = 27
        with self.assertRaisesRegex(ValueError, 'layout'):
            rs.read_inputs(self.root, self.meta)
        self.layout['noiseFrames'] = 26
        for value in (0, 256, 100.5, 101):
            self.meta['blocks'][1]['coarse'][2] = value
            with self.assertRaisesRegex(ValueError, 'pitch'):
                rs.read_inputs(self.root, self.meta)

    def test_crossed_arms_change_only_selected_input(self):
        a = rs.read_inputs(self.root, self.meta)
        b = {k: v.copy() for k, v in a.items()}
        b['sine'] *= -1
        b['pitch'] += 10
        for i in (0, 1):
            for j in (0, 1):
                arm = rs.crossed((a, b), i, j, 1)
                for key in ('phone', 'noise', 'pitch', 'sine'):
                    side = i if key == 'pitch' else j if key == 'sine' else 0
                    np.testing.assert_array_equal(arm[key], (a, b)[side][key][1])

    def test_metrics_use_the_excitation_target(self):
        t = np.arange(2560)/16000
        out = np.sin(2*np.pi*880*t)[None, :]
        meta = dict(blockF=10, regionF=16, modelRate=16000)
        self.assertEqual(rs.score(meta, out, 880)['wide']['errors'], 0)
        self.assertEqual(rs.score(meta, out, 660)['wide']['errors'], 10)
        self.assertEqual(rs.difference(out, out)['relativeRMS'], 0)
        self.assertAlmostEqual(rs.difference(out, 2*out)['relativeRMS'], 1)


if __name__ == '__main__':
    unittest.main()
