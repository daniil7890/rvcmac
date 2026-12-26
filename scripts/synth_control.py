#!/usr/bin/env python3
"""Measure a fixed pitch before SOLA. Refuse mismatched features or prior noise."""
import argparse
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import resample_poly

spec = importlib.util.spec_from_file_location('f0_stages', Path(__file__).with_name('f0_stages.py'))
stages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stages)


def match_inputs(a, b):
    """Match phone and prior tensors. Pitch and excitation intentionally vary."""
    m, n = a[0], b[0]
    for key in ('seed', 'compute', 'inputRate', 'modelRate', 'outputRate', 'blockF', 'regionF',
                'skip', 'fadeSamples', 'indexRatio', 'protect', 'gateDB', 'gateHysteresisDB',
                'gateHoldMs', 'warmup', 'nsfPhase'):
        if key not in m or key not in n or m[key] != n[key]:
            raise ValueError('different setting: ' + key)
    if not np.array_equal(a[1], b[1]) or len(m['blocks']) != len(n['blocks']):
        raise ValueError('different input')
    same_excitation = True
    for x, y in zip(m['blocks'], n['blocks']):
        if x['gain'] != y['gain'] or x['gated'] != y['gated']:
            raise ValueError('different gain or gate')
        for field in ('phoneSHA256', 'noiseSHA256', 'sineSHA256'):
            if not all(isinstance(z.get(field), str) and re.fullmatch('[0-9a-f]{64}', z[field]) for z in (x, y)):
                raise ValueError('missing or invalid tensor digest')
            if field != 'sineSHA256' and x[field] != y[field]:
                raise ValueError('different tensor: ' + field)
        same_excitation &= x['coarse'] == y['coarse'] and x['sineSHA256'] == y['sineSHA256']
    return dict(blocks=len(m['blocks']), samePitchInputs=same_excitation,
                sameSynth=bool(np.array_equal(a[2], b[2])),
                sameOutput=bool(np.array_equal(a[-1], b[-1])))


def counts(cents):
    error = np.abs(cents)
    return dict(pairs=int(error.size), gt100=int((error > 100).sum()),
                gt600=int((error > 600).sum()), octaveDown=int((np.abs(cents+1200) <= 100).sum()),
                octaveUp=int((np.abs(cents-1200) <= 100).sum()))


def measure(trace):
    """Same 64 ms support for autocorrelation and YIN, never across block seams."""
    import librosa
    m, _, samples = trace[:3]
    if 'controlHz' not in m:
        raise ValueError('expected --synth-f0-hz')
    if m.get('controlPattern', 'constant') != 'constant':
        raise ValueError('use pitch_transitions.py for changing F0')
    b, region = m['blockF'], m['regionF']
    hz = m['controlHz'] * 2**(m['pitch']/12)
    audio = resample_poly(samples, 16000, m['modelRate'], axis=1)
    centers = ((region-b)//2 + np.arange(b))*160 + 80
    centers = centers[(centers >= 512) & (centers+512 <= audio.shape[1])]
    if not len(centers):
        raise ValueError('no complete analysis window')
    grid = np.broadcast_to(centers, (len(audio), len(centers)))
    ac = stages.track(audio, grid)
    windows = audio[:, centers[0]-512:centers[-1]+512]
    yin = librosa.yin(windows, sr=16000, fmin=65.4, fmax=1046.5,
                      frame_length=1024, hop_length=160, center=False)
    # YIN estimates pitch even on noise. Use AC's periodicity and energy guard.
    valid = (ac > 0) & np.isfinite(ac) & np.isfinite(yin) & (yin > 0)
    a = 1200*np.log2(ac[valid]/hz)
    y = 1200*np.log2(yin[valid]/hz)
    agree = np.abs(a-y) <= 100
    return dict(targetHz=hz, cells=int(ac.size), ac=counts(a), yin=counts(y),
                agree=int(agree.sum()),
                bothWrong=int((agree & (np.abs(a) > 100) & (np.abs(y) > 100)).sum()))


def natural(trace, *, fixed_band=False):
    """Split real requests by the seven 10 ms cells intersecting each 64 ms window."""
    m, _, samples = trace[:3]
    b, region, skip = m['blockF'], m['regionF'], m['skip']
    ratio = 2 ** (m['pitch']/12)
    shifted = np.asarray([block['shiftedHz'] for block in m['blocks']])
    raw = np.asarray([block['rawHz'] for block in m['blocks']])
    if not np.allclose(raw*ratio, shifted, atol=1e-5, rtol=2e-6):
        raise ValueError('pitch multiplier mismatch')
    audio = resample_poly(samples, 16000, m['modelRate'], axis=1)
    index = (region-b)//2 + np.arange(b)
    index = index[(index >= 3) & (index+3 < region)]
    if not len(index):
        raise ValueError('no complete analysis window')
    grid = np.broadcast_to(index*160+80, (len(audio), len(index)))
    measured = stages.track(audio, grid, 1 if fixed_band else ratio)
    requests = shifted[:, skip+index[:, None]+np.arange(-3, 4)]
    target = requests[:, :, 3]
    voiced = target > 0
    low, high = requests.min(axis=2), requests.max(axis=2)
    stable = (low > 0) & (high <= low * 2**(100/1200))
    groups = {'stable': stable, 'moving': (low > 0) & ~stable,
              'boundary': voiced & (low == 0)}
    result = {}
    for key, mask in groups.items():
        valid = mask & (measured > 0)
        result[key] = dict(requested=int(mask.sum()),
                           **counts(1200*np.log2(measured[valid]/target[valid])))
    return result


def compare(first, second):
    a, b = stages.read_trace(first), stages.read_trace(second)
    result = match_inputs(a, b)
    result['measurements'] = [measure(x) if 'controlHz' in x[0] else
                              dict(scaled=natural(x), fixed=natural(x, fixed_band=True)) for x in (a, b)]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), allow_nan=False, indent=2))
