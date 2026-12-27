#!/usr/bin/env python3
"""Build a private, offline FCPE vs SwiftF0 listening session from matched traces."""
import argparse
import importlib.util
import json
import re
from pathlib import Path
import secrets
import tempfile

import numpy as np
import soundfile as sf


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = load('compare_pitch')
windows = load('f0_windows')


def read_pair(first, second):
    traces = [windows.sc.stages.read_trace(folder) for folder in (first, second)]
    a, b = [t[0] for t in traces]
    if (a['tracker'], b['tracker']) != ('fcpe', 'swiftf0'):
        raise ValueError('expected FCPE followed by SwiftF0')
    if (not re.fullmatch(r"[a-f0-9]{7,40}", a.get("commit", ""))
            or a["commit"] != b.get("commit") or a["pitch"] != b["pitch"]):
        raise ValueError('different revision or pitch shift')
    if any('controlHz' in m or 'holdThreshold' in m or 'periodicRecovery' in m or m['center16'] != -272
           or m['nsfPhase'] != 'reset' or m['indexRatio'] != 0 or m['protect'] != 0.5
           for m in (a, b)):
        raise ValueError('expected natural F0, stock grid, phase reset, index 0 and protect 0.5')
    # Also verifies gain, gate, geometry, feature and noise hashes. The voice
    # itself is deliberately absent from the trace. Keep the same synth per pair.
    windows.sc.match_inputs(*traces)
    return traces


def response(trace):
    """Measure agreement with this tracker's own request, before SRC and SOLA."""
    m = trace[0]
    index = windows.central_indices(m)
    frame = (np.arange(len(m['blocks']))[:, None]+1)*m['blockF'] - m['regionF'] + index
    raw = np.array([b['rawHz'][m['skip']:] for b in m['blocks']])[:, index]
    requests, sources = windows.measurements(trace, index)
    target = requests[:, :, 3]
    eligible = (frame >= 0) & (raw >= 65.4) & (raw <= 1046.5) & (target >= 65.4) & (target <= 1046.5)
    wide, local = sources['synth']
    row = windows.tally(target, (wide, local), eligible)
    row['neither'] = int((eligible & (wide == 0) & (local == 0)).sum())
    return row


def level_pair(outputs, rate):
    """RMS over active 20 ms frames, same time span, common peak headroom."""
    if len(outputs) != 2 or outputs[0].shape != outputs[1].shape:
        raise ValueError('different lengths')
    n = rate//50
    levels = []
    for x in outputs:
        if x.ndim != 1 or len(x) < n*10 or not np.isfinite(x).all():
            raise ValueError('expected finite mono sound')
        power = np.mean(x[:len(x)//n*n].reshape(-1, n)**2, axis=1)
        active = power[power > 1e-6]
        if len(active) < 10:
            raise ValueError('insufficient active audio')
        levels.append(float(np.sqrt(active.mean())))
    unit = [x/rms for x, rms in zip(outputs, levels)]
    scale = min(0.1, 0.90/max(float(np.abs(x).max()) for x in unit))
    return [x*scale for x in unit]


def build(destination, pairs):
    if not pairs or len(pairs) > 48:
        raise ValueError('supply 1 to 48 pairs')
    folders = [Path(p).resolve() for pair in pairs for p in pair]
    if len(set(folders)) != 2*len(pairs):
        raise ValueError('each trace can appear in only one test pair')
    rng = secrets.SystemRandom()
    sides = ['A', 'B']*(len(pairs)//2)
    if len(pairs) % 2:
        sides.append(rng.choice(['A', 'B']))
    rng.shuffle(sides)
    order = list(enumerate(sides))
    for i in rng.sample(range(len(pairs)), min(2, len(pairs))):
        order.append((i, 'control'))
    rng.shuffle(order)
    session = secrets.token_hex(12)
    key = dict(session=session, trials=[])
    metrics = []
    destination.mkdir(mode=0o700)  # exclusive, including on repeat or a broken symlink
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        kit = Path(tmp)/'listen'
        kit.mkdir()
        for i, pair in enumerate(pairs):
            traces = read_pair(*pair)
            m = traces[0][0]
            rate = m['outputRate']
            outputs = level_pair([t[-1] for t in traces], rate)
            metrics.append(dict(pitch=m['pitch'], thresholds=[t[0]['threshold'] for t in traces],
                                pre=compare.pre_sola(windows.sc.stages, traces),
                                fcpe=response(traces[0]), swiftf0=response(traces[1])))
            for number, (index, side) in enumerate(order, 1):
                if i != index:
                    continue
                audio = outputs if side == 'A' else outputs[::-1]
                if side == 'control':
                    audio = [rng.choice(outputs)]*2
                for letter, x in zip('AB', audio):
                    sf.write(kit/f'{number}-{letter}.wav', x, rate, subtype='PCM_16')
        key['trials'] = [dict(pair=i+1, fcpe=side) for i, side in order]
        page = Path(__file__).with_name('tracker_ab.html').read_text(encoding='utf-8')
        page = page.replace('__SESSION__', session).replace('__COUNT__', str(len(order)))
        (kit/'index.html').write_text(page, encoding='utf-8')
        for filename, payload in [('key.json', key), ('measurements.json', metrics)]:
            (destination/filename).write_text(json.dumps(payload, allow_nan=False, indent=2))
        kit.rename(destination/'listen')
    return len(order)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new private directory')
    parser.add_argument('--pair', type=Path, nargs=2, required=True, action='append',
                        metavar=('FCPE', 'SWIFTF0'), help='matched trace folders, repeat per trial')
    args = parser.parse_args()
    print(build(args.destination, args.pair), 'trials ready. Open listen/index.html locally.')
