#!/usr/bin/env python3
"""Compare uniform and centre-weighted pitch measurements on paired pre-SOLA traces."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('synth_control', Path(__file__).with_name('synth_control.py'))
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def measurements(trace, index):
    m, _, samples = trace[:3]
    requested = np.array([block['shiftedHz'][m['skip']:] for block in m['blocks']])
    if 'controlHz' not in m:
        raw = np.array([block['rawHz'][m['skip']:] for block in m['blocks']])
        if not np.allclose(raw*2**(m['pitch']/12), requested, atol=1e-5, rtol=2e-6):
            raise ValueError('pitch multiplier mismatch')
    if (requested < 0).any():
        raise ValueError('negative frequency')
    synth = sc.stages.resample_poly(samples, 16000, m['modelRate'], axis=1)
    freq = np.repeat(requested, 160, axis=1)
    clean = .1*np.sin(2*np.pi*np.cumsum(freq/16000, axis=1))*(freq > 0)
    grid = np.broadcast_to(index*160+80, (len(samples), len(index)))

    def measure(x):
        return tuple(sc.stages.track(x, grid, centered=c) for c in (False, True))

    return requested[:, index[:, None]+np.arange(-3, 4)], dict(
        oscillator=measure(clean), synth=measure(synth))


def tally(target, pair, mask):
    """Report each method's coverage as well as errors on the identical subset."""
    wide, local = pair
    valid = mask & (target > 0)
    common = valid & (wide > 0) & (local > 0)

    result = dict(voiced=int(valid.sum()), common=int(common.sum()))
    for name, x in zip(('wide', 'local'), pair):
        native = valid & (x > 0)
        result[name] = dict(detected=int(native.sum()), errors=errors_between(x, target, native),
                            sharedErrors=errors_between(x, target, common))
    result['disagree'] = errors_between(wide, local, common)
    return result


def errors_between(a, b, where):
    return int((np.abs(1200*np.log2(a[where]/b[where])) > 100).sum())


def octave(first, second):
    """Hold the input tracker fixed and classify losses when only pitch changes."""
    traces = [sc.stages.read_trace(folder) for folder in (first, second)]
    sc.match_inputs(*traces)
    m, n = [t[0] for t in traces]
    if ('controlHz' in m or 'controlHz' in n or (m['pitch'], n['pitch']) != (0, 12)
            or any(m.get(k) != n.get(k) for k in ('tracker', 'threshold', 'holdThreshold', 'center16',
                                                   'periodicRecovery', 'recoverySupport'))
            or any(x['rawHz'] != y['rawHz'] for x, y in zip(m['blocks'], n['blocks']))):
        raise ValueError('expected matched natural 0 and +12 traces of the same tracker')
    index = central_indices(m)
    data = [measurements(t, index) for t in traces]
    low, high = [req[:, :, 3] for req, _ in data]
    eligible = ((np.arange(len(m['blocks']))[:, None]+1)*m['blockF'] - m['regionF'] + index) >= 0
    selected = eligible & (low >= 65.4) & (high <= 1046.5)
    result = dict(tracker=m['tracker'], seed=m['seed'], selected=int(selected.sum()),
                  outside=int((eligible & (low > 0) & ~selected).sum()))
    # Same time grid and energy tests as track(). A missing peak is not silence.
    samples = sc.stages.resample_poly(traces[1][2], 16000, n['modelRate'], axis=1)
    w = samples[:, index[:, None]*160+80+np.arange(-512, 512)].astype(float)
    g = np.exp(-.5*((np.arange(1024)-511.5)/80)**2)
    wide_power = w.var(axis=2)
    local_power = np.average((w-np.average(w, weights=g, axis=2)[:, :, None])**2, weights=g, axis=2)

    def partition(a, b):
        # Both algorithms find a tone before the shift, on the same cell.
        start = selected & (a[0] > 0) & (a[1] > 0)
        kept = start & (b[0] > 0) & (b[1] > 0)
        lost = start & (b[0] == 0) & (b[1] == 0)
        row = dict(base=int(start.sum()), retained=int(kept.sum()),
                   oneOnly=int((start & ((b[0] > 0) != (b[1] > 0))).sum()), neither=int(lost.sum()))
        for key, x in zip(('wide', 'local'), b):
            row[key] = dict(errors=errors_between(x, high, kept),
                            octaveDown=int((np.abs(1200*np.log2(x[kept]/low[kept])) <= 100).sum()))
        row['byTarget'] = {}
        for floor, ceiling in ((0, 660), (660, 770), (770, 880), (880, 1046.5)):
            band = (high > floor) & (high <= ceiling)
            row['byTarget'][str(ceiling)] = dict(base=int((start & band).sum()),
                                                neither=int((lost & band).sum()))
        return row, lost

    for source in ('oscillator', 'synth'):
        row, lost = partition(data[0][1][source], data[1][1][source])
        if source == 'synth':
            row.update(belowBoth=int((lost & (wide_power <= 1e-6) & (local_power <= 1e-6)).sum()),
                       aboveBoth=int((lost & (wide_power > 1e-6) & (local_power > 1e-6)).sum()))
            req = data[0][0]
            lo, hi = req.min(axis=2), req.max(axis=2)
            stable = (lo > 0) & (hi <= lo*2**(100/1200))
            row.update(stableLost=int((lost & stable).sum()), boundaryLost=int((lost & (lo == 0)).sum()))
        result[source] = row
    return result


def central_indices(m):
    b, region = m['blockF'], m['regionF']
    index = (region-b)//2 + np.arange(b)
    index = index[(index >= 3) & (index+3 < region)]
    if not len(index):
        raise ValueError('no complete analysis window')
    return index


def spectrum(trace, index, target):
    """Energy near a known constant. No periodicity or F0 decision is used here."""
    m, _, samples = trace[:3]
    x = sc.stages.resample_poly(samples, 16000, m['modelRate'], axis=1)
    w = x[:, index[:, None]*160+80+np.arange(-512, 512)].astype(float)
    active = w.var(axis=2) > 1e-6
    w = w[active]
    w -= w.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(w*np.hanning(1024), n=2048, axis=1))**2
    freq = np.fft.rfftfreq(2048, 1/16000)
    band = (freq >= 65) & (freq <= 4000)
    near = band & (np.abs(freq-target) <= 31.25)
    total = power[:, band].sum(axis=1)
    valid = total > 0
    peak = freq[band][power[valid][:, band].argmax(axis=1)]
    fraction = power[valid][:, near].sum(axis=1)/total[valid]
    return dict(active=int(valid.sum()), peakNear=int((np.abs(peak-target) <= 31.25).sum()),
                fractionSum=float(fraction.sum()))


def constants(first, second):
    """Compare two constant requests, including both coverage and pitch errors."""
    traces = [sc.stages.read_trace(folder) for folder in (first, second)]
    sc.match_inputs(*traces)
    m, n = [t[0] for t in traces]
    if (m['pitch'] != n['pitch'] or any('controlHz' not in meta or
            meta.get('controlPattern', 'constant') != 'constant' for meta in (m, n))):
        raise ValueError('expected two constant traces with the same shift')
    index = central_indices(m)
    data = [measurements(t, index) for t in traces]
    result = dict(seed=m['seed'], pitch=m['pitch'], cells=int(len(index)*len(m['blocks'])))
    for source in ('oscillator', 'synth'):
        # Frequencies are fixed even in the leading context, as in synth_control.
        shared = np.logical_and.reduce([x > 0 for _, tracks in data for x in tracks[source]])
        rows = []
        for trace, (requests, tracks) in zip(traces, data):
            target = requests[:, :, 3]
            pair = tracks[source]
            row = tally(target, pair, np.ones_like(shared))
            row['target'] = float(target[0, 0])
            row['matched'] = tally(target, pair, shared)
            if source == 'synth':
                row['spectrum'] = spectrum(trace, index, row['target'])
            rows.append(row)
        result[source] = rows
    return result


def profiles(first, second):
    """Compare two voices with the very same natural tracker and synthesis inputs."""
    traces = [sc.stages.read_trace(folder) for folder in (first, second)]
    match = sc.match_inputs(*traces)
    m, n = [t[0] for t in traces]
    if (not match['samePitchInputs'] or 'controlHz' in m or 'controlHz' in n
            or any(m.get(k) != n.get(k) for k in ('pitch', 'tracker', 'threshold', 'holdThreshold',
                                                   'center16', 'periodicRecovery', 'recoverySupport'))
            or any(x['rawHz'] != y['rawHz'] or x['shiftedHz'] != y['shiftedHz']
                   for x, y in zip(m['blocks'], n['blocks']))):
        raise ValueError('expected identical natural F0, pitch indices and excitation')
    index = central_indices(m)
    frame = (np.arange(len(m['blocks']))[:, None]+1)*m['blockF'] - m['regionF'] + index
    data = [measurements(t, index) for t in traces]
    target = data[0][0][:, :, 3]
    raw = np.array([b['rawHz'][m['skip']:] for b in m['blocks']])[:, index]
    eligible = (frame >= 0) & (target > 0)
    mask = eligible & (raw >= 65.4) & (raw <= 1046.5) & (target >= 65.4) & (target <= 1046.5)
    result = dict(tracker=m['tracker'], pitch=m['pitch'], seed=m['seed'],
                  outside=int((eligible & ~mask).sum()), blocks=len(m['blocks']))
    for label, (_, sources) in zip(('first', 'second'), data):
        pair = sources['synth']
        row = tally(target, pair, mask)
        row['neither'] = int((mask & (pair[0] == 0) & (pair[1] == 0)).sum())
        result[label] = row
    return result


def compare(first, second):
    traces = [sc.stages.read_trace(folder) for folder in (first, second)]
    sc.match_inputs(*traces)
    m, n = [t[0] for t in traces]
    if m['pitch'] != n['pitch'] or m['center16'] != n['center16']:
        raise ValueError('different pitch or frame centers')
    control = 'controlHz' in m
    if control:
        if (m.get('controlPattern'), n.get('controlPattern')) != ('step', 'glide') or any(
                m.get(k) != n.get(k) for k in ('controlHz', 'tracker', 'threshold')):
            raise ValueError('expected matched step and glide')
        labels = ('step', 'glide')
    else:
        labels = ('swiftf0', 'fcpe')
        if 'controlHz' in n or (m['tracker'], n['tracker']) != labels:
            raise ValueError('expected natural SwiftF0 and FCPE')
    b, region = m['blockF'], m['regionF']
    index = central_indices(m)
    frame = (np.arange(len(m['blocks']))[:, None]+1)*b - region + index
    eligible = frame >= 0
    data = [measurements(trace, index) for trace in traces]
    groups = {'all': eligible}
    if control:
        d = np.minimum(frame % 23, 22-frame % 23)
        groups.update(switch=eligible & (d < 4), plateau=eligible & (d >= 7))
    else:
        targets = [req[:, :, 3] for req, _ in data]
        groups['bothVoiced'] = eligible & (targets[0] > 0) & (targets[1] > 0)
    result = dict(pitch=m['pitch'], seed=m['seed'], blocks=len(m['blocks']),
                  periodicRecovery=m.get('periodicRecovery', False), recoverySupport=m.get('recoverySupport'))
    for label, (requests, sources) in zip(labels, data):
        target = requests[:, :, 3]
        subsets = groups.copy()
        if not control:
            lo, hi = requests.min(axis=2), requests.max(axis=2)
            stable = (lo > 0) & (hi <= lo*2**(100/1200))
            subsets.update(stable=eligible & stable, moving=eligible & (lo > 0) & ~stable,
                           boundary=eligible & (lo == 0) & (target > 0))
        result[label] = {}
        for source, pair in sources.items():
            shared = eligible.copy()
            for other, tracks in data:
                shared &= (other[:, :, 3] > 0) & (tracks[source][0] > 0) & (tracks[source][1] > 0)
            rows = {k: tally(target, pair, mask) for k, mask in subsets.items()}
            rows['matched'] = {k: tally(target, pair, shared & mask) for k, mask in groups.items()}
            rows['outsideBand'] = int((eligible & (target > 0) & ((target < 65.4) | (target > 1046.5))).sum())
            result[label][source] = rows
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--profiles', action='store_true', help='match two voices at identical natural inputs')
    mode.add_argument('--octave', action='store_true', help='match 0 and +12 for one tracker')
    mode.add_argument('--constant', action='store_true', help='match two fixed frequencies at one shift')
    parser.add_argument('first', type=Path, help='step, natural SwiftF0 or unshifted')
    parser.add_argument('second', type=Path, help='glide, natural FCPE or +12')
    args = parser.parse_args()
    operation = compare
    if args.profiles:
        operation = profiles
    elif args.octave:
        operation = octave
    elif args.constant:
        operation = constants
    print(json.dumps(operation(args.first, args.second), allow_nan=False, indent=2))
