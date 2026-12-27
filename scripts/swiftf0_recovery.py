#!/usr/bin/env python3
"""Compare matched FCPE, SwiftF0 0.50, 0.20 and periodic recovery traces."""
import argparse
import importlib.util
import json
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import resample_poly


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load('compare_pitch')
control = load('synth_control')
MODES = ('fcpe', 'swift', 'low', 'periodic')
HOP = 160
HALF = 512


def validate(traces):
    """Reject changes to the signal, features, noise, gate or nonexperimental settings."""
    expected = dict(pitch=12, center16=-272, nsfPhase='reset', inputRate=48000, outputRate=48000,
                    blockF=10, skip=50, regionF=16, fadeSamples=2400, compute='cpu',
                    indexRatio=0, protect=0.5)
    base = traces[1][0]
    if not base.get('commit') or base['commit'] == 'unknown':
        raise ValueError('missing revision')
    for mode, trace, threshold in zip(MODES, traces, (0.006, 0.5, 0.2, 0.5)):
        m = trace[0]
        if (any(m.get(k) != v for k, v in expected.items()) or m.get('commit') != base['commit']
                or any(k in m for k in ('controlHz', 'controlPattern', 'holdThreshold'))):
            raise ValueError('expected matched +12 CPU 100/500/50 traces with stock grid and phase')
        if (m['tracker'] != ('fcpe' if mode == 'fcpe' else 'swiftf0')
                or np.float32(m['threshold']) != np.float32(threshold)
                or m.get('periodicRecovery', False) is not (mode == 'periodic')):
            raise ValueError('unexpected tracker, threshold or recovery mode')
        control.match_inputs(traces[1], trace)
        for block, original in zip(m['blocks'], base['blocks']):
            raw = np.asarray(block['rawHz'])
            if np.any(raw < 0) or not np.allclose(raw*2, block['shiftedHz'], atol=1e-5, rtol=2e-6):
                raise ValueError('pitch multiplier mismatch')
            if mode != 'fcpe' and block['confidence'] != original['confidence']:
                raise ValueError('SwiftF0 confidence changed')
            if mode in ('swift', 'low'):
                scores = np.asarray(block['confidence'], dtype=np.float32)
                if (np.any((scores < 0) | (scores > 1))
                        or not np.array_equal(scores >= np.float32(threshold), raw > 0)):
                    raise ValueError('inconsistent SwiftF0 voicing decision')
            if mode == 'periodic':
                stock = np.asarray(original['rawHz'])
                if np.any((stock > 0) & (stock != raw)):
                    raise ValueError('recovery altered an existing pitch')


def pyin16(signal, ratio=1):
    hz, voiced, _ = librosa.pyin(signal, sr=16000, fmin=librosa.note_to_hz('C2')*ratio,
                                 fmax=librosa.note_to_hz('C6')*ratio, frame_length=2*HALF,
                                 hop_length=HOP, resolution=0.1, center=True)
    return np.where(voiced & np.isfinite(hz) & (hz > 0), hz, 0.0)


def summarize(ref, values):
    """All arrays contain Hz on the same supported cells, zero for unvoiced."""
    if not ref.size or len(values) != len(MODES) or any(x.shape != ref.shape for x in values):
        raise ValueError('empty or unequal cell grids')
    active = ref > 0
    shared = active & np.all(np.asarray(values) > 0, axis=0)
    modes = {}
    for mode, x in zip(MODES, values):
        detected = x > 0
        matched = active & detected
        error = np.zeros_like(ref, dtype=float)
        # pYIN has a 10-cent grid. Keep exactly one semitone inside the tolerance.
        error[matched] = np.round(np.abs(1200*np.log2(x[matched]/ref[matched])), 6)
        good = matched & (error <= 100)
        added = detected & (values[1] == 0)
        row = compare.voicing_counts(active, detected)
        row.update(correct=int(good.sum()), gt100=int((matched & ~good).sum()),
                   sharedGt100=int((shared & (error > 100)).sum()),
                   sharedGt600=int((shared & (error > 600)).sum()),
                   extraAll=int((detected & ~active).sum()), added=int(added.sum()),
                   addedCorrect=int((added & good).sum()), addedUnvoiced=int((added & ~active).sum()))
        modes[mode] = row
    return dict(cells=int(ref.size), referenceVoiced=int(active.sum()), sharedPairs=int(shared.sum()),
                modes=modes)


def direct(traces, mic):
    m = traces[0][0]
    b, region = m['blockF'], m['regionF']
    first = (region-b)//2
    # Block k starts at k*B, and its segment starts R-B frames earlier.
    # Selecting the central B frames makes one continuous (non-overlapping) grid.
    origin = (first-(region-b))*HOP + m['center16']
    centers = origin + HOP*np.arange(len(m['blocks'])*b)
    keep = (centers >= HALF) & (centers + HALF <= mic.size)
    # Pad the left edge only to shift the pYIN grid. Do not truncate the first
    # real input samples or re-pad at block boundaries.
    pad = (-origin) % HOP
    ref = pyin16(np.pad(mic, (pad, 0)))[(centers[keep]+pad)//HOP]
    start = m['skip'] + first
    tracks = []
    for t in traces:
        raw = np.asarray([block['rawHz'][start:start+b] for block in t[0]['blocks']])
        tracks.append(raw.ravel()[keep])
    return summarize(ref, tracks)


def final_output(traces, mic, lag_ms):
    lag = lag_ms//10
    centers = np.arange(0, mic.size, HOP)
    keep = (centers >= HALF) & (centers + lag*HOP + HALF <= mic.size)
    indices = centers[keep]//HOP
    if not indices.size:
        raise ValueError('no complete windows at this lag')
    ref = 2*pyin16(mic)[indices]
    tracks = [pyin16(resample_poly(t[-1], 1, 3), 2)[indices+lag] for t in traces]
    return summarize(ref, tracks)


def evaluate(fcpe, swift, low, periodic, lag_ms=80):
    if type(lag_ms) is not int or lag_ms < 0 or lag_ms % 10:
        raise ValueError('lag must be a nonnegative multiple of 10 ms')
    traces = [control.stages.read_trace(Path(p)) for p in (fcpe, swift, low, periodic)]
    validate(traces)
    mic = traces[0][1].ravel().astype(float)
    return dict(schema=1, lagMs=lag_ms, tracker=direct(traces, mic),
                output=final_output(traces, mic, lag_ms))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in MODES:
        parser.add_argument(name, type=Path)
    parser.add_argument('--lag-ms', type=int, default=80)
    args = parser.parse_args()
    try:
        report = evaluate(**vars(args))
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError) as error:
        parser.error('trace comparison failed ('+type(error).__name__+'). Check input and settings.')
    print(json.dumps(report, allow_nan=False, indent=2))
