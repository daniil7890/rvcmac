#!/usr/bin/env python3
"""Compare step, glide and voicing changes at the same pre-SOLA coordinates."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

spec = importlib.util.spec_from_file_location('synth_control', Path(__file__).with_name('synth_control.py'))
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def tracks(trace, index):
    m, _, samples = trace[:3]
    requested = np.array([block['shiftedHz'][m['skip']:] for block in m['blocks']])
    audio = resample_poly(samples, 16000, m['modelRate'], axis=1)
    centers = np.broadcast_to(index*160 + 80, (len(samples), len(index)))
    # Control for finite-window measurement bias. A clean oscillator per segment
    # follows the same 10 ms requests, with no voice model or random excitation.
    freq = np.repeat(requested, 160, axis=1)
    clean = np.sin(2*np.pi*np.cumsum(freq/16000, axis=1)) * (freq > 0) * .1
    return requested[:, index], sc.stages.track(audio, centers), sc.stages.track(clean, centers)


def tally(x, y, mask):
    """Use one voiced intersection. Keep each side's own coverage separately."""
    valid_x = mask & (x[1] > 0)
    valid_y = mask & (y[1] > 0)
    pairs = valid_x & valid_y

    def side(t, valid):
        return dict(detected=int(valid.sum()),
                    errors=int((np.abs(1200*np.log2(t[1][pairs]/t[0][pairs])) > 100).sum()))

    return dict(cells=int(mask.sum()), pairs=int(pairs.sum()), first=side(x, valid_x), second=side(y, valid_y))


def compare(constant, step, glide, gap):
    traces = [sc.stages.read_trace(folder) for folder in (constant, step, glide, gap)]
    m = traces[0][0]
    for trace, mode in zip(traces, ('constant', 'step', 'glide', 'gap')):
        meta = trace[0]
        if meta.get('controlPattern', 'constant') != mode or 'controlHz' not in meta:
            raise ValueError('expected ' + mode)
        if any(k not in m or k not in meta or m[k] != meta[k]
               for k in ('pitch', 'controlHz', 'tracker', 'threshold')):
            raise ValueError('different pitch or tracker')
        sc.match_inputs(traces[0], trace)
    b, region = m['blockF'], m['regionF']
    index = (region-b)//2 + np.arange(b)
    index = index[(index >= 3) & (index+3 < region)]
    if not len(index):
        raise ValueError('no complete analysis window')
    frame = (np.arange(len(m['blocks']))[:, None]+1)*b - region + index
    # ±40 ms around each switch. Keep ±70 ms clear for the plateau,
    # including the analysis half-width at frame centres.
    distance = np.minimum(frame % 23, 22-frame % 23)
    eligible = frame >= 0
    data = [tracks(trace, index) for trace in traces]
    result = {}
    for key, col in [('synth', 1), ('oscillator', 2)]:
        steady, abrupt, smooth, interrupted = [(t[0], t[col]) for t in data]
        on = interrupted[0] > 0
        off = eligible & ~on & (distance >= 3)
        result[key] = dict(
            switch=tally(abrupt, smooth, eligible & (distance < 4)),
            plateau=tally(abrupt, smooth, eligible & (distance >= 7)),
            edges=tally(steady, interrupted, eligible & on & (distance < 3)),
            inside=tally(steady, interrupted, eligible & on & (distance >= 3)),
            gap=dict(cells=int(off.sum()), detected=int((off & (interrupted[1] > 0)).sum())))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('constant', 'step', 'glide', 'gap'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.constant, args.step, args.glide, args.gap), indent=2, allow_nan=False))
