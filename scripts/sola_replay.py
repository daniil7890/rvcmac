#!/usr/bin/env python3
"""Replay matched SwiftF0 output segments with own and stock SOLA offsets, in memory."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('swiftf0_recovery', Path(__file__).with_name('swiftf0_recovery.py'))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def curves(n):
    """Fade.curves: Swift Float.pi is the representable value just below pi."""
    if n < 1:
        raise ValueError('positive fade length required')
    t = np.arange(n, dtype=np.float32)/np.float32(n-1) if n > 1 else np.ones(1, np.float32)
    angle = t*np.float32(float.fromhex('0x1.921fb4p+0'))
    s = np.sin(angle.astype(np.float64)).astype(np.float32)
    fade = s*s
    return fade, np.float32(1)-fade


def replay(trace, offsets):
    """Reconstruct pre-gate mixed blocks and final mono samples, preserving each new tail."""
    m, segments = trace[0], trace[3]
    b, cf = m['blockF']*(m['outputRate']//100), m['fadeSamples']
    count = len(m['blocks'])
    if len(offsets) != count or not 0 < cf <= b or segments.shape[0] != count:
        raise ValueError('invalid replay geometry')
    fade, inverse = curves(cf)
    tail = np.zeros(cf, dtype=np.float32)
    gate_open = False
    mixed = np.empty((count, b), dtype=np.float32)
    output = np.empty_like(mixed)
    for i, (block, seg, off) in enumerate(zip(m['blocks'], segments, offsets)):
        if type(off) is not int or off < 0 or off+b+cf > len(seg):
            raise ValueError('invalid SOLA offset')
        if type(block['gated']) is not bool or type(block['gain']) not in (int, float) or block['gain'] != 1:
            raise ValueError('replay requires gate state and unity gain')
        mixed[i] = seg[off:off+b]
        mixed[i, :cf] = mixed[i, :cf]*fade + tail*inverse
        tail = seg[off+b:off+b+cf]
        output[i] = mixed[i]
        # applyGate advances before multiplying. The ramp always finishes
        # inside a block because cf <= b. A closed gate still updates the tail.
        if block['gated']:
            if gate_open:
                output[i, :cf] *= fade[::-1]
                output[i, cf:] = 0
            else:
                output[i] = 0
        elif not gate_open:
            output[i, :cf-1] *= fade[1:]
        gate_open = not block['gated']
    # read_trace uses float64 for WAV. Preserve the same dtype in resample_poly.
    return mixed, output.ravel().astype(np.float64)


def max_delta(a, b):
    if a.shape != b.shape:
        raise ValueError('different replay shapes')
    delta = float(np.max(np.abs(a-b)))
    if not np.isfinite(delta):
        raise ValueError('non-finite replay')
    return delta


def evaluate(swift, periodic, adjacent, interior, sustain, lag_ms=80):
    if type(lag_ms) is not int or lag_ms < 0 or lag_ms % 10:
        raise ValueError('lag must be a nonnegative multiple of 10 ms')
    traces = [r.control.stages.read_trace(Path(p)) for p in (swift, periodic, adjacent, interior, sustain)]
    r.validate(traces, r.BOUNDARIES)
    mic = traces[0][1].ravel().astype(float)
    stock = [b['offset'] for b in traces[0][0]['blocks']]
    checks, own, fixed = {}, [], []
    for name, trace in zip(r.BOUNDARIES, traces):
        offsets = [b['offset'] for b in trace[0]['blocks']]
        mixed, wav = replay(trace, offsets)
        err_mix = max_delta(mixed, trace[4])
        err_out = max_delta(wav, trace[-1])
        if max(err_mix, err_out) > 1e-6:
            raise ValueError('replay did not reproduce '+name+' within 1e-6')
        _, counterfactual = replay(trace, stock)
        checks[name] = dict(blocks=len(stock), offsetChanged=sum(a != b for a,b in zip(stock, offsets)),
                            maxMixedError=err_mix, maxOutputError=err_out,
                            maxFixedDelta=max_delta(wav, counterfactual))
        own.append((*trace[:-1], wav))
        fixed.append((*trace[:-1], counterfactual))
    return dict(schema=1, lagMs=lag_ms, checks=checks,
                actual=r.final_output(traces, mic, lag_ms, r.BOUNDARIES),
                ownReplay=r.final_output(own, mic, lag_ms, r.BOUNDARIES),
                fixed=r.final_output(fixed, mic, lag_ms, r.BOUNDARIES))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in r.BOUNDARIES:
        parser.add_argument(name, type=Path)
    parser.add_argument('--lag-ms', type=int, default=80)
    args = parser.parse_args()
    try:
        report = evaluate(**vars(args))
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError) as error:
        parser.error('SOLA replay failed ('+type(error).__name__+'). Check input and settings.')
    print(json.dumps(report, allow_nan=False, indent=2))
