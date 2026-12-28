#!/usr/bin/env python3
"""Compare matched pitch traces, optionally separating errors around voicing boundaries."""
import argparse
import importlib.util
import json
from pathlib import Path
import re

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
BOUNDARIES = ('swift', 'periodic', 'adjacent', 'interior', 'sustain')
TRIO = ('fcpe', 'swift', 'sustain')
HOP = 160
HALF = 512


def validate(traces, names=MODES):
    """Reject changes to the signal, features, noise, gate or nonexperimental settings."""
    expected = dict(pitch=12, center16=-272, nsfPhase='reset', inputRate=48000, outputRate=48000,
                    blockF=10, skip=50, regionF=16, fadeSamples=2400, compute='cpu',
                    indexRatio=0, protect=0.5)
    if len(traces) != len(names):
        raise ValueError('wrong number of traces')
    stock_trace = traces[names.index('swift')]
    base = stock_trace[0]
    if not base.get('commit') or base['commit'] == 'unknown':
        raise ValueError('missing revision')
    if names == TRIO and (not isinstance(base['commit'], str)
                          or not re.fullmatch('[a-f0-9]{7,40}', base['commit'])):
        raise ValueError('a clean revision is required for a listening trio')
    for mode, trace in zip(names, traces):
        threshold = {'fcpe': 0.006, 'low': 0.2}.get(mode, 0.5)
        restricted = mode in ('adjacent', 'interior', 'sustain')
        m = trace[0]
        if (any(m.get(k) != v for k, v in expected.items()) or m.get('commit') != base['commit']
                or any(k in m for k in ('controlHz', 'controlPattern', 'holdThreshold'))):
            raise ValueError('expected matched +12 CPU 100/500/50 traces with stock grid and phase')
        if (m['tracker'] != ('fcpe' if mode == 'fcpe' else 'swiftf0')
                or np.float32(m['threshold']) != np.float32(threshold)
                or m.get('periodicRecovery', False) is not (mode == 'periodic' or restricted)
                or ('recoverySupport' in m) != restricted
                or (restricted and m['recoverySupport'] != mode)):
            raise ValueError('unexpected tracker, threshold or recovery mode')
        control.match_inputs(stock_trace, trace)
        for i, block in enumerate(m['blocks']):
            original = base['blocks'][i]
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
            if mode == 'periodic' or restricted:
                stock = np.asarray(original['rawHz'])
                if np.any((stock > 0) & (stock != raw)):
                    raise ValueError('recovery altered an existing pitch')
                # The listening trio has no intermediate periodic/adjacent traces.
                # Check the observable recovery constraints on every history cell.
                if names == TRIO:
                    scores = np.asarray(block['confidence'], dtype=np.float32)
                    added = scores[(stock == 0) & (raw > 0)]
                    if not np.all((added >= np.float32(0.2)) & (added < 0.5)):
                        raise ValueError('invalid sustain confidence')
                elif restricted:
                    references = ('periodic',) if mode == 'adjacent' else ('periodic', 'adjacent')
                    for name in references:
                        parent = traces[names.index(name)][0]['blocks'][i]
                        recovered = np.asarray(parent['rawHz'])
                        if np.any((stock == 0) & (raw > 0) & (raw != recovered)):
                            raise ValueError('new or altered recovery outside '+name+' baseline')


def pyin16(signal, ratio=1):
    hz, voiced, _ = librosa.pyin(signal, sr=16000, fmin=librosa.note_to_hz('C2')*ratio,
                                 fmax=librosa.note_to_hz('C6')*ratio, frame_length=2*HALF,
                                 hop_length=HOP, resolution=0.1, center=True)
    return np.where(voiced & np.isfinite(hz) & (hz > 0), hz, 0.0)


def boundary_masks(active):
    """Split unvoiced cells by the preceding and following five 10 ms cells."""
    previous = np.zeros_like(active)
    following = np.zeros_like(active)
    for distance in range(1, 6):
        previous[distance:] |= active[:-distance]
        following[:-distance] |= active[distance:]
    edge = np.ones_like(active)
    edge[5:-5] = False
    inside = ~active & ~edge
    # The remaining interior (neither neighbour voiced) is extraVoiced in voicing_counts.
    return dict(extraBefore=inside & ~previous & following,
                extraAfter=inside & previous & ~following,
                extraBetween=inside & previous & following,
                extraEdges=~active & edge)


def summarize(ref, values, names=MODES):
    """All arrays contain Hz on the same supported cells, zero for unvoiced."""
    if not ref.size or len(values) != len(names) or any(x.shape != ref.shape for x in values):
        raise ValueError('empty or unequal cell grids')
    active = ref > 0
    shared = active & np.all(np.asarray(values) > 0, axis=0)
    modes = {}
    stock = values[names.index('swift')] > 0
    masks = boundary_masks(active) if names in (BOUNDARIES, TRIO) else {}
    for mode, x in zip(names, values):
        detected = x > 0
        matched = active & detected
        error = np.zeros_like(ref, dtype=float)
        # pYIN has a 10-cent grid. Keep exactly one semitone inside the tolerance.
        error[matched] = np.round(np.abs(1200*np.log2(x[matched]/ref[matched])), 6)
        good = matched & (error <= 100)
        added = detected & ~stock
        row = compare.voicing_counts(active, detected)
        row.update(correct=int(good.sum()), gt100=int((matched & ~good).sum()),
                   sharedGt100=int((shared & (error > 100)).sum()),
                   sharedGt600=int((shared & (error > 600)).sum()),
                   extraAll=int((detected & ~active).sum()), added=int(added.sum()),
                   addedCorrect=int((added & good).sum()), addedUnvoiced=int((added & ~active).sum()))
        if masks:
            row.update({name: int((mask & detected).sum()) for name, mask in masks.items()})
            row['removedUnvoiced'] = int((~detected & stock & ~active).sum())
        modes[mode] = row
    return dict(cells=int(ref.size), referenceVoiced=int(active.sum()), sharedPairs=int(shared.sum()),
                modes=modes)


def direct(traces, mic, names=MODES):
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
    return summarize(ref, tracks, names)


def final_output(traces, mic, lag_ms, names=MODES):
    lag = lag_ms//10
    centers = np.arange(0, mic.size, HOP)
    keep = (centers >= HALF) & (centers + lag*HOP + HALF <= mic.size)
    indices = centers[keep]//HOP
    if not indices.size:
        raise ValueError('no complete windows at this lag')
    ref = 2*pyin16(mic)[indices]
    tracks = [pyin16(resample_poly(t[-1], 1, 3), 2)[indices+lag] for t in traces]
    return summarize(ref, tracks, names)


def window_changes(stock, trace):
    """Classify entire synthesis windows, including context and both overlap tails.

    These are co-occurrences, not attribution. A changed tail in the preceding
    window can affect SOLA even if all pitch values in this window agree.
    """
    m = stock[0]
    skip, b = m['skip'], m['blockF']
    start = skip + (m['regionF']-b)//2
    original = m['blocks']
    other = trace[0]['blocks']
    delta = np.asarray([x['rawHz'] for x in original]) != np.asarray([x['rawHz'] for x in other])
    central = delta[:, start:start+b].any(axis=1)
    segment = delta[:, skip:].any(axis=1)
    changed = delta.any(axis=1)
    masks = dict(unchanged=~changed, historyOnly=changed & ~segment,
                 overlapOnly=segment & ~central, central=central)
    synth = (stock[2] != trace[2]).any(axis=1)
    offsets = np.asarray([x['offset'] != y['offset'] for x, y in zip(original, other)])
    output = (stock[-1] != trace[-1]).reshape(len(original), -1).any(axis=1)
    return {name: dict(blocks=int(mask.sum()), synthChanged=int((mask & synth).sum()),
                       offsetChanged=int((mask & offsets).sum()), outputChanged=int((mask & output).sum()))
            for name, mask in masks.items()}


def _read(paths):
    return [control.stages.read_trace(Path(p)) for p in paths]


def _check_lag(lag_ms):
    if type(lag_ms) is not int or lag_ms < 0 or lag_ms % 10:
        raise ValueError('lag must be a nonnegative multiple of 10 ms')


def _measure(traces, names, lag_ms):
    validate(traces, names)
    stock = traces[names.index('swift')]
    mic = stock[1].ravel().astype(float)
    report = dict(schema=1, lagMs=lag_ms, tracker=direct(traces, mic, names),
                  output=final_output(traces, mic, lag_ms, names))
    if names in (BOUNDARIES, TRIO):
        report['windows'] = {name: window_changes(stock, t) for name, t in zip(names, traces)}
    return report


def _report(paths, names, lag_ms):
    _check_lag(lag_ms)
    return _measure(_read(paths), names, lag_ms)


def evaluate(fcpe, swift, low, periodic, lag_ms=80):
    return _report((fcpe, swift, low, periodic), MODES, lag_ms)


def boundaries(swift, periodic, adjacent, interior, sustain, lag_ms=80):
    return _report((swift, periodic, adjacent, interior, sustain), BOUNDARIES, lag_ms)


def read_trio(fcpe, swift, sustain):
    """Load a verified listening trio. Synth identity must be ensured by the caller."""
    traces = _read((fcpe, swift, sustain))
    validate(traces, TRIO)
    return traces


def trio_report(traces, lag_ms=80):
    """Measure an in-memory trio on the same input and output grids."""
    _check_lag(lag_ms)
    return _measure(traces, TRIO, lag_ms)


def trio(fcpe, swift, sustain, lag_ms=80):
    return _report((fcpe, swift, sustain), TRIO, lag_ms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', nargs='+', type=Path, metavar='DIR',
                        help='FCPE, SwiftF0 0.50, SwiftF0 0.20, periodic')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--boundaries', action='store_const', dest='modes', const=BOUNDARIES,
                       help='instead use SwiftF0 0.50, periodic, adjacent, interior, sustain')
    group.add_argument('--trio', action='store_const', dest='modes', const=TRIO,
                       help='instead use FCPE, SwiftF0 0.50, sustain from a clean revision')
    parser.set_defaults(modes=MODES)
    parser.add_argument('--lag-ms', type=int, default=80)
    args = parser.parse_args()
    if len(args.traces) != len(args.modes):
        parser.error('expected trace directories in order: '+', '.join(args.modes))
    try:
        report = _report(args.traces, args.modes, args.lag_ms)
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError) as error:
        parser.error('trace comparison failed ('+type(error).__name__+'). Check input and settings.')
    print(json.dumps(report, allow_nan=False, indent=2))
