#!/usr/bin/env python3
"""Build a local, blinded FCPE / SwiftF0 / sustain session for one voice at +12."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import tempfile

import numpy as np
import soundfile as sf

spec = importlib.util.spec_from_file_location('sola_replay', Path(__file__).with_name('sola_replay.py'))
sola = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sola)
recovery = sola.r


def design(n, rng):
    """Balance positions to within one for each mode, then hide two identity checks."""
    if not 1 <= n <= 48:
        raise ValueError('supply 1 to 48 trios')
    orders = []
    for _ in range(0, n, 3):
        base = rng.sample(recovery.TRIO, 3)
        rows = [base[i:] + base[:i] for i in range(3)]
        rng.shuffle(rows)
        orders.extend(rows)
    orders = orders[:n]
    rng.shuffle(orders)
    trials = [dict(item=i+1, order=order) for i, order in enumerate(orders)]
    for item in rng.sample(range(1, n+1), min(n, 2)):
        trials.append(dict(item=item, order=None))
    rng.shuffle(trials)
    return trials


def level(outputs, rate):
    """Equal RMS on a shared mask of active 20 ms frames, then one common peak limit."""
    if len(outputs) != 3 or len({x.shape for x in outputs}) != 1:
        raise ValueError('three matching outputs required')
    n = rate//50
    audio = np.asarray(outputs, dtype=np.float64)
    if audio.ndim != 2 or audio.shape[1] < n*10 or not np.isfinite(audio).all():
        raise ValueError('expected finite mono audio')
    power = np.mean(audio[:, :audio.shape[1]//n*n].reshape(3, -1, n)**2, axis=2)
    if np.any((power > 1e-6).sum(axis=1) < 10):
        raise ValueError('insufficient active audio')
    active = (power > 1e-6).any(axis=0)
    unit = audio / np.sqrt(power[:, active].mean(axis=1, keepdims=True))
    return unit * min(0.10, 0.90 / np.max(np.abs(unit)))


def checked_output(trace):
    """Catch swapped or modified WAV files before making a listening copy."""
    offsets = [b['offset'] for b in trace[0]['blocks']]
    mixed, wav = sola.replay(trace, offsets)
    if max(sola.max_delta(mixed, trace[4]), sola.max_delta(wav, trace[-1])) > 1e-6:
        raise ValueError('output does not agree with SOLA replay')
    return trace[-1]


def build(destination, trios):
    """One source per item. Keep the key and numeric measurements outside listen/."""
    rng = secrets.SystemRandom()
    trials = design(len(trios), rng)
    paths = [Path(p).resolve() for trio in trios for p in trio]
    if len(set(paths)) != 3*len(trios) or any(len(row) != 3 for row in trios):
        raise ValueError('each trace can appear only once')
    session = secrets.token_hex(12)
    key = json.dumps(dict(session=session, trials=trials), indent=2).encode()
    html = Path(__file__).with_name('tracker_trio.html').read_text(encoding='utf-8')
    html = (html.replace('__SESSION__', session).replace('__COUNT__', str(len(trials)))
            .replace('__KEY_HASH__', hashlib.sha256(key).hexdigest()))
    seen, metrics = set(), []
    destination = Path(destination)
    destination.mkdir(mode=0o700)
    try:
        with tempfile.TemporaryDirectory(dir=destination) as tmp:
            kit = Path(tmp)/'listen'
            kit.mkdir(mode=0o700)
            for i, trio in enumerate(trios, 1):
                traces = recovery.read_trio(*trio)
                m = traces[0][0]
                settings = {k: m[k] for k in ('commit', 'seed', 'warmup', 'modelRate', 'gateDB',
                                               'gateHysteresisDB', 'gateHoldMs')}
                if i == 1:
                    common = settings
                elif settings != common:
                    raise ValueError('mixed settings across trios')
                fingerprint = hashlib.sha256(traces[0][1].tobytes()).digest()
                if fingerprint in seen:
                    raise ValueError('repeated input in one session')
                seen.add(fingerprint)
                rate = m['outputRate']
                outputs = level([checked_output(t) for t in traces], rate)
                by_mode = dict(zip(recovery.TRIO, outputs))
                metrics.append(recovery.trio_report(traces))
                for number, trial in enumerate(trials, 1):
                    if trial['item'] != i:
                        continue
                    order = trial['order'] or [rng.choice(recovery.TRIO)]*3
                    for letter, name in zip('ABC', order):
                        sf.write(kit/f'{number}-{letter}.wav', by_mode[name], rate, subtype='PCM_16')
            (kit/'index.html').write_text(html, encoding='utf-8')
            payload = dict(schema=1, settings=common, items=metrics)
            (destination/'measurements.json').write_text(json.dumps(payload, allow_nan=False, indent=2))
            (destination/'key.json').write_bytes(key)
            kit.rename(destination/'listen')
    except Exception:
        # A failed comparison never publishes the player. Keep unexpected files intact.
        if not any(destination.iterdir()):
            destination.rmdir()
        raise
    return len(trials)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new private directory')
    parser.add_argument('--trio', type=Path, nargs=3, required=True, action='append',
                        metavar=('FCPE', 'SWIFT', 'SUSTAIN'), help='matched trace folders, repeat per source')
    args = parser.parse_args()
    try:
        count = build(args.destination, args.trio)
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError) as error:
        parser.error('session failed ('+type(error).__name__+'). Check traces and use a new directory.')
    print(count, 'trials ready. Open listen/index.html locally.')
