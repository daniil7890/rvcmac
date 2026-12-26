#!/usr/bin/env python3
"""Replay two private, constant-F0 traces with crossed pitch and NSF inputs on CPU."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


here = Path(__file__).resolve().parent
windows = load_module('f0_windows', here/'f0_windows.py')
sc = windows.sc


def read_inputs(folder, meta):
    """Check individual tensors against the Swift manifest before any inference."""
    layout = meta.get('synthInputs')
    if not isinstance(layout, dict) or layout.get('version') != 1:
        raise ValueError('missing --synth-inputs on or unsupported format')
    frames = meta['skip'] + meta['regionF']
    width, channels, length = (layout[k] for k in ('phoneChannels', 'noiseChannels', 'noiseFrames'))
    if (any(type(x) is not int for x in (width, channels, length)) or width not in (256, 768)
            or not 1 <= channels <= 1024 or length != frames-max(meta['skip']-24, 0)):
        raise ValueError('invalid tensor layout')
    samples = meta['regionF']*(meta['modelRate']//100)
    sizes = [frames*width, channels*length, samples]
    path = folder/'inputs.f32'
    blocks = meta['blocks']
    if path.is_symlink() or not path.is_file() or path.stat().st_size != len(blocks)*sum(sizes)*4:
        raise ValueError('invalid tensor file or length')
    data = np.fromfile(path, dtype='<f4').reshape(len(blocks), -1)
    if not np.isfinite(data).all():
        raise ValueError('non-finite synthesis inputs')
    pieces = np.split(data, np.cumsum(sizes)[:-1], axis=1)
    for name, array in zip(('phone', 'noise', 'sine'), pieces):
        for block, row in zip(blocks, array):
            if hashlib.sha256(row).hexdigest() != block[name+'SHA256']:
                raise ValueError('tensor digest mismatch: '+name)
    pitch = np.asarray([block['coarse'] for block in blocks])
    if (pitch.shape != (len(blocks), frames) or pitch.dtype.kind not in 'iu'
            or (pitch < 1).any() or (pitch > 255).any() or not np.all(pitch == pitch[0, 0])):
        raise ValueError('expected constant Int32 pitch indices')
    return dict(phone=pieces[0].reshape(-1, 1, frames, width),
                noise=pieces[1].reshape(-1, 1, channels, length),
                sine=pieces[2].reshape(-1, 1, samples, 1),
                pitch=pitch.astype(np.int32)[:, None, :])


def paired(first, second):
    traces = [sc.stages.read_trace(folder) for folder in (first, second)]
    sc.match_inputs(*traces)
    m, n = [t[0] for t in traces]
    if (m['pitch'] != n['pitch'] or m.get('synthInputs') != n.get('synthInputs')
            or any(t.get('controlPattern') != 'constant' or t['compute'] != 'cpu' for t in (m, n))
            or m['controlHz'] >= n['controlHz']):
        raise ValueError('expected ascending fixed frequencies with matching CPU settings')
    inputs = [read_inputs(folder, t) for folder, t in zip((first, second), (m, n))]
    a, b = inputs
    if np.array_equal(a['pitch'], b['pitch']) or np.array_equal(a['sine'], b['sine']):
        raise ValueError('pitch and sine must both differ')
    return traces, inputs


def crossed(inputs, i, j, block):
    # Every arm shares the exact phone and prior. Only these two selectors vary.
    return {key: inputs[src][key][block] for key, src in
            (('phone', 0), ('noise', 0), ('pitch', i), ('sine', j))}


def original(weights, sid, meta):
    import torch

    torch.set_num_threads(2)
    cv = load_module('convert', here.parent/'converter'/'convert.py')
    from rvc_infer.models import SynthesizerTrnMs256NSFsid, SynthesizerTrnMs768NSFsid
    if weights.suffix not in ('.safetensors', '.pth') or cv.ALLOW_UNSAFE_PICKLE:
        raise ValueError('requires safe RVC weights')
    config, state, version, f0 = cv.load_rvc(str(weights))
    if (f0 != 1 or int(config[-1]) != meta['modelRate'] or not 0 <= sid < state['emb_g.weight'].shape[0]
            or state['enc_p.emb_phone.weight'].shape[1] != meta['synthInputs']['phoneChannels']):
        raise ValueError('wrong source model configuration')
    model = (SynthesizerTrnMs768NSFsid if version == 'v2' else SynthesizerTrnMs256NSFsid)(
        *config, is_half=False)
    missing, _ = model.load_state_dict(state, strict=False)
    if any(not k.startswith('enc_q.') for k in missing):
        raise ValueError('missing source weights')
    model.eval()
    cv.bake_weight_norm(model)
    frames = meta['regionF'] + meta['skip']
    lengths, speaker = torch.tensor([frames]), torch.tensor([sid])

    @torch.inference_mode()
    def predict(values, hz):
        t = {k: torch.from_numpy(v) for k, v in values.items()}
        calls = []

        def prior(x):
            if x.shape != t['noise'].shape or x.dtype != t['noise'].dtype:
                raise ValueError('unexpected random draw')
            calls.append('noise')
            return t['noise']

        def excitation(f0, upp):
            if f0.shape[1]*upp != t['sine'].shape[1]:
                raise ValueError('unexpected NSF input size')
            calls.append('sine')
            return t['sine'], None, None

        # Single-process offline CLI only. Keep the original infer/flow/decoder.
        # Inject the exact saved prior and the already noise-mixed excitation.
        with patch.object(torch, 'randn_like', prior), patch.object(
                model.dec.m_source.l_sin_gen, 'forward', excitation):
            out = model.infer(t['phone'], lengths, t['pitch'], torch.full((1, frames), hz),
                              speaker, meta['skip'], meta['regionF'])[0]
        if calls != ['noise', 'sine']:
            raise ValueError('unexpected source inference path')
        return out.numpy().reshape(-1)

    return predict


def difference(a, b):
    a, b = a.astype(float), b.astype(float)
    err = a-b
    return dict(exact=bool(np.array_equal(a, b)), maxAbs=float(np.abs(err).max()),
                relativeRMS=float(np.linalg.norm(err)/max(1e-12, np.linalg.norm(a))))


def score(meta, signal, hz):
    index = windows.central_indices(meta)
    x = sc.stages.resample_poly(signal, 16000, meta['modelRate'], axis=1)
    grid = np.broadcast_to(index*160+80, (len(signal), len(index)))
    pair = [sc.stages.track(x, grid, centered=c) for c in (False, True)]
    result = windows.tally(np.full(grid.shape, hz), pair, np.ones_like(grid, dtype=bool))
    result['spectrum'] = windows.spectrum((meta, None, signal), index, hz)
    return result


def replay(first, second, weights, package, sid):
    traces, inputs = paired(first, second)
    meta = traces[0][0]
    hz = [float(t[0]['blocks'][0]['shiftedHz'][0]) for t in traces]
    reference = original(weights, sid, meta)
    import coremltools as ct
    ml = ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_ONLY)
    result = dict(blocks=len(meta['blocks']), arms=[])
    for i, j in ((0, 0), (1, 1), (0, 1), (1, 0)):
        original_out, coreml = (np.empty_like(traces[0][2]) for _ in range(2))
        for block in range(len(original_out)):
            values = crossed(inputs, i, j, block)
            for dst, signal in ((coreml, ml.predict(values)['audio'].reshape(-1)),
                                (original_out, reference(values, hz[j]))):
                if signal.shape != dst[block].shape or not np.isfinite(signal).all():
                    raise ValueError('invalid synthesis result')
                dst[block] = signal
        row = dict(pitchHz=hz[i], sineHz=hz[j], index=int(inputs[i]['pitch'][0, 0, 0]),
                   torch=score(meta, original_out, hz[j]), coreml=score(meta, coreml, hz[j]),
                   difference=difference(original_out, coreml))
        if i == j:
            row['swiftReplay'] = difference(traces[i][2], coreml)
            if not row['swiftReplay']['exact']:
                raise ValueError('Core ML CPU replay differs from saved Swift audio')
        result['arms'].append(row)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--sid', type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(replay(args.first, args.second, args.weights, args.package, args.sid),
                     indent=2, allow_nan=False))
