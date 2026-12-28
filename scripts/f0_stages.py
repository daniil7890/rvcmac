#!/usr/bin/env python3
"""Compare offline F0 stages at fixed coordinates. No lag fit and no quality verdict."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _centered_corr(w, hi):
    """Gaussian pair weights, sigma 5 ms at the midpoint of each lagged pair."""
    # g(t)*g(t+lag) is proportional to a Gaussian on t+lag/2. Normalise
    # BOTH energies with those same weights rather than tapering the signal.
    t = np.arange(w.shape[1]) - (w.shape[1]-1)/2
    g = np.exp(-0.25*(t/80)**2)
    weight = g*g / (g*g).sum()
    w = w - (weight*w).sum(axis=1, keepdims=True)
    square = w*w
    n = 2*w.shape[1]
    lags = np.arange(1, hi+2)
    numerator = np.fft.irfft(np.abs(np.fft.rfft(g*w, n))**2, n)[:, lags]
    energy = np.fft.irfft(np.fft.rfft(g*square, n)*np.conj(np.fft.rfft(g, n)), n)
    denom = np.sqrt(np.maximum(energy[:, lags], 0)*np.maximum(energy[:, -lags], 0))
    return numerator / np.maximum(denom, 1e-14), (weight*square).sum(axis=1)


def track(x, centers, ratio=1.0, *, centered=False):
    """Independent 64 ms normalized autocorrelation at 16 kHz, in batches.
    Zero = unvoiced, NaN = incomplete support. Never join separate synthesis windows.
    Optional centered weighting is for offline sensitivity checks only.
    """
    half = 512
    lo = max(2, int(16000 / (1046.5 * ratio)))
    hi = min(half - 2, int(np.ceil(16000 / (65.4 * ratio))))
    hz = np.full(centers.shape, np.nan)
    rows, cols = np.where((centers >= half) & (centers + half <= x.shape[1]))
    for start in range(0, len(rows), 256):
        r, c = rows[start:start+256], cols[start:start+256]
        w = x[r[:, None], centers[r, c, None] + np.arange(-half, half)].astype(float)
        if centered:
            corr, mean_square = _centered_corr(w, hi)
        else:
            w -= w.mean(axis=1, keepdims=True)
            power = np.cumsum(w*w, axis=1)
            full = power[:, -1:]
            ac = np.fft.irfft(np.abs(np.fft.rfft(w, 2048)) ** 2)[:, 1:hi+2]
            lags = np.arange(1, hi+2)
            norm = np.sqrt(power[:, -lags-1] * np.maximum(full - power[:, lags-1], 0))
            corr = ac / np.maximum(norm, 1e-14)
            mean_square = full[:, 0] / w.shape[1]
        mid = corr[:, lo-1:hi]
        peaks = (mid > corr[:, lo-2:hi-1]) & (mid >= corr[:, lo:hi+1])
        peaks &= mid >= np.maximum(0.65, 0.9 * mid.max(axis=1, keepdims=True))
        voiced = peaks.any(axis=1) & (mean_square > 1e-6)
        k = peaks.argmax(axis=1) + lo - 1
        left, top, right = corr[np.arange(len(k))[:, None], k[:, None] + [-1, 0, 1]].T
        delta = np.clip((right-left) / np.maximum(2*(2*top-right-left), 1e-12), -0.5, 0.5)
        hz[r, c] = np.where(voiced, 16000 / (k + 1 + delta), 0)
    return hz


def stats(ref, measured, mask):
    valid = mask & np.isfinite(ref) & np.isfinite(measured)
    a, b = valid & (ref > 0), valid & (measured > 0)
    pair = a & b
    n = int(pair.sum())
    result = dict(valid=int(valid.sum()), pairs=n, referenceVoiced=int(a.sum()),
                  recall=n/int(a.sum()) if a.any() else None,
                  precision=n/int(b.sum()) if b.any() else None)
    if n:
        cents = 1200 * np.log2(measured[pair] / ref[pair])
        err = np.abs(cents)
        result.update(bias=float(np.median(cents)), median=float(np.median(err)),
                      p95=float(np.percentile(err, 95)), gt100=float(np.mean(err > 100)),
                      gt600=float(np.mean(err > 600)))
    return result


def control_curve(pattern, frame):
    t = frame % 46
    high = t >= 23
    if pattern == 'constant':
        return np.ones_like(t, dtype=float)
    if pattern == 'gap':
        return (~high).astype(float)
    if pattern == 'step':
        return np.where(high, 1.5, 1.)
    if pattern != 'glide':
        raise ValueError('unknown control pattern')
    # Midpoints of eight log-frequency steps centred on each transition.
    d = np.minimum(t % 23, 22-t % 23)
    weight = np.minimum(1, .5 + (d+.5)/8)
    return 1.5**np.where(high, weight, 1-weight)


def read_trace(folder):
    m = json.loads((folder/'manifest.json').read_text())
    if m['schema'] != 1 or m['hop16'] != 160 or not m['blocks']:
        raise ValueError('unsupported or empty trace')
    b, region, skip = m['blockF'], m['regionF'], m['skip']
    rate, out = m['modelRate'], m['outputRate']
    if (min(b, rate, out) <= 0 or rate % 100 or out % 100 or region < b or skip < 0
            or not 0 <= m['fadeSamples'] <= b*out//100 or not -24 <= m['pitch'] <= 24):
        raise ValueError('invalid geometry or pitch outside ±24')
    phase_mode = m.get('nsfPhase', 'reset')
    if phase_mode not in ('reset', 'carry'):
        raise ValueError('unknown NSF phase mode')
    if 'recoverySupport' in m and (
            m.get('periodicRecovery') is not True or m['recoverySupport'] not in ('adjacent', 'interior', 'sustain')):
        raise ValueError('invalid SwiftF0 recovery support')
    if 'periodicRecovery' in m and (
            m['periodicRecovery'] is not True or m['tracker'] != 'swiftf0'
            or phase_mode != 'reset' or m['center16'] != -272 or m.get('threshold') != 0.5
            or any(key in m for key in ('controlHz', 'controlPattern', 'holdThreshold'))):
        raise ValueError('invalid SwiftF0 periodic recovery settings')
    if 'holdThreshold' in m:
        hold, onset = m['holdThreshold'], m.get('threshold')
        if (m['tracker'] != 'swiftf0' or phase_mode != 'reset' or m['center16'] != -272
                or type(hold) not in (int, float) or type(onset) not in (int, float)
                or not 0 < hold <= onset <= 1):
            raise ValueError('invalid SwiftF0 hysteresis settings')
        # Scores were encoded as Float, thresholds as widened Float -> Double.
        # Compare on the same lattice as the Swift decoder at exact boundaries.
        hold, onset = np.float32(hold), np.float32(onset)
        if hold == 0:
            raise ValueError('SwiftF0 hold threshold underflow')
    pattern = m.get('controlPattern', 'constant')
    if 'controlPattern' in m and 'controlHz' not in m:
        raise ValueError('pattern without control frequency')
    if 'controlHz' in m:
        hz = m['controlHz']
        if (type(hz) not in (float, int) or not 65 <= hz <= 520
                or m.get('protect') != 0.5 or phase_mode != 'reset'
                or 'holdThreshold' in m or m['center16'] != -272):
            raise ValueError('invalid fixed F0 settings')
        target = hz * 2**(m['pitch']/12)
        peak = target * (1.5 if pattern in ('step', 'glide') else 1)
        if target < 65-1e-4 or peak > 1040+1e-4:
            raise ValueError('fixed F0 outside supported range')
    expected_phase = 0
    for i, block in enumerate(m['blocks']):
        if (block['start16'] != i*b*160 or block['offset'] < 0 or
                block['offset'] + m['fadeSamples'] > (region-b)*out//100):
            raise ValueError('discontinuous input or invalid SOLA offset')
        for field in ['rawHz', 'shiftedHz', 'coarse', 'confidence', 'phase']:
            values = block[field]
            count = region + 1 if field == 'phase' else skip + region
            if len(values) != count or not np.isfinite(values).all():
                raise ValueError('invalid frame data: ' + field)
        if 'periodicRecovery' in m:
            for score, hz in zip(np.asarray(block['confidence'], dtype=np.float32), block['rawHz']):
                if (not 0 <= score <= 1 or hz < 0 or (score >= 0.5 and hz == 0)
                        or (score < np.float32(0.2) and hz > 0)
                        or (score < 0.5 and hz > 0 and not 65.4 <= hz <= 1046.5)):
                    raise ValueError('invalid SwiftF0 recovery decision')
        if 'holdThreshold' in m:
            # At 10 ms the nearest 16 ms lattice point may repeat, never skip.
            # Repeated scores preserve the same state for hold <= onset.
            active = False
            for score, hz in zip(block['confidence'], block['rawHz']):
                active = np.float32(score) >= (hold if active else onset)
                if not 0 <= score <= 1 or hz < 0 or active != (hz > 0):
                    raise ValueError('SwiftF0 voicing does not match thresholds')
        if 'controlHz' in m:
            frames = (i+1)*b - (region+skip) + np.arange(region+skip)
            if not np.allclose(block['shiftedHz'], target*control_curve(pattern, frames), rtol=2e-6, atol=1e-5):
                raise ValueError('wrong control F0')
        if block['phase'][0] != expected_phase:
            raise ValueError('NSF phase does not match block advance')
        if phase_mode == 'carry':
            expected_phase = block['phase'][b]
    sizes = [b*160, region*rate//100, region*out//100, b*out//100]
    n = len(m['blocks'])
    if (folder/'audio.f32').stat().st_size != n * sum(sizes) * 4:
        raise ValueError('incomplete stage audio')
    data = np.fromfile(folder/'audio.f32', dtype='<f4')
    if not np.isfinite(data).all():
        raise ValueError('incomplete or non-finite stage audio')
    streams = np.split(data.reshape(n, -1), np.cumsum(sizes)[:-1], axis=1)
    final, sr = sf.read(folder/'output.wav')
    if sr != out or final.shape != (n*sizes[-1],) or not np.isfinite(final).all():
        raise ValueError('output does not match trace')
    return m, *streams, final


def analyze(folder, lag_ms=0):
    m, mic, synth, segment, mixed, final = read_trace(folder)
    if 'controlHz' in m:
        raise ValueError('use synth_control.py for controlled F0 traces')
    blocks = m['blocks']
    b, region = m['blockF'], m['regionF']
    ratio = 2 ** (m['pitch']/12)
    out = m['outputRate']

    def field(name):
        return np.asarray([block[name] for block in blocks])

    def continuous(x, rate, centers, scale):
        mono = resample_poly(x.ravel(), 16000, rate)
        return track(mono[None, :], centers.reshape(1, -1), scale).reshape(centers.shape)

    # A 10 ms output cell samples the actual source frame selected by SOLA.
    # D/E use the full independent segment; F/G use continuous rendered blocks.
    t = np.arange(b)[None, :] * 160 + 80
    offset = field('offset')[:, None]
    # Choose the frame before rounding the center to the 16 kHz measurement grid.
    local = t + np.rint(offset * 16000/out).astype(int)
    index = (t*out + offset*16000) // (160*out)
    frame = index + m['skip']
    rows = np.arange(len(blocks))[:, None]
    absolute = rows * b * 160
    start = absolute - (region - b) * 160
    anchor = start + index*160 + m['center16'] - lag_ms*16
    ref = continuous(mic, 16000, anchor, 1) * ratio
    shifted = field('shiftedHz')[rows, frame]
    if not np.allclose(field('rawHz')*ratio, field('shiftedHz'), atol=1e-5, rtol=2e-6):
        raise ValueError('pitch multiplier mismatch')
    stages = {
        'tracker': shifted,
        'synth': track(resample_poly(synth, 16000, m['modelRate'], axis=1), local, ratio),
        'src': track(resample_poly(segment, 16000, out, axis=1), local, ratio),
        'sola': continuous(mixed, out, absolute + t, ratio),
        'output': continuous(final, out, absolute + t, ratio),
    }
    # Keep an explicit all-voiced intersection AND native coverage per stage.
    common = np.isfinite(ref) & (ref > 0)
    for values in stages.values():
        common &= np.isfinite(values) & (values > 0)
    paired = np.isfinite(shifted) & (shifted > 0)
    for values in stages.values():
        paired &= np.isfinite(values) & (values > 0)
    overlap = np.broadcast_to(t*out < m['fadeSamples']*16000, ref.shape)
    all_frames = np.ones_like(common)
    pairs = [('tracker', 'synth'), ('synth', 'src'), ('src', 'sola'), ('sola', 'output')]
    return dict(tracker=m['tracker'], pitch=m['pitch'], seed=m['seed'], blocks=len(blocks),
                periodicRecovery=m.get('periodicRecovery', False), recoverySupport=m.get('recoverySupport'),
                extraLagMs=lag_ms, gatedBlocks=int(field('gated').sum()),
                topBins=int((field('coarse')[rows, frame] == 255).sum()),
                above1100=int((shifted > 1100).sum()), frames=int(ref.size),
                byStage={k: stats(ref, v, all_frames) for k, v in stages.items()},
                common={k: stats(ref, v, common) for k, v in stages.items()},
                transitions={a+'_'+b: stats(stages[a], stages[b], all_frames) for a, b in pairs},
                pairedTransitions={a+'_'+b: stats(stages[a], stages[b], paired) for a, b in pairs},
                solaOverlap=stats(stages['src'], stages['sola'], overlap),
                solaOutside=stats(stages['src'], stages['sola'], ~overlap))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--lag-ms', type=int, default=0, help='additional common reference delay')
    args = parser.parse_args()
    print(json.dumps(analyze(args.trace, args.lag_ms), indent=2, allow_nan=False))
