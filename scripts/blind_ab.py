#!/usr/bin/env python
"""Blind A/B listening kit (quality batch task 5, docs/PLAN_CONTEXT.md §8).

Builds 12 pairs in reports/blind-quality/:
  ladder (3):  reference b100_e500_cf50 vs B b50_e550_cf30 — 01_normal, 03_loud, 06_whisper
               (B outputs already exist: reports/stageB-b50e550/seed1, no new runs);
  protect (3): reference protect 0.33 vs 0.5 at index 0.75 — 01_normal, 04_fast, 06_whisper;
  index (3):   reference index 0.75 vs 1.0 at protect 0.33 — same files;
  combo (2):   (0.33/0.75) vs (0.5/1.0) — 01_normal, 03_loud;
  control (1): the same WAV twice (catches random clicks).

New harness runs (8, strictly sequential): reference config b100_e500_cf50, CPU, seed 1,
pitch 12, gate -60, pacing fast, warmup 10; protect/index are runtime parameters, no
conversion needed. Existing reference outputs: reports/quality-baseline-e725643/seed-1/cpu.

Pairs are 6 s segments cut at the most active region of the input; the two outputs are
time-aligned by envelope cross-correlation before cutting (different configs have
different algorithmic latency). LOUDNESS IS LEVELLED by the RMS of the active part of
each segment to a common per-pair target (otherwise ears pick the louder one); the target
is lowered if either side would clip. Names NN_a.wav / NN_b.wav are randomized with a fixed seed; the mapping lives ONLY in
reports/blind-quality-key.json (separate from the kit) and must not be revealed in reports.
README.md carries the listening protocol. The side of each pair is derived from the pair
itself, so editing the pair list does not re-randomize the pairs that did not change. An
existing key or a filled answers.json stops the script: a second kit would silently
invalidate the first (--force starts over).

Usage:
  venv/bin/python -I scripts/blind_ab.py --root . [--skip-runs] [--force]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf


def load_qg(root):
    p = os.path.join(root, 'scripts', 'quality_gate.py')
    spec = importlib.util.spec_from_file_location('quality_gate', p)
    qg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qg)
    return qg


SEG_S = 6.0
SEED = 20261204
REF_DIR = 'reports/quality-baseline-e725643/seed-1/cpu'
B_DIR = 'reports/stageB-b50e550/seed1'


def run_harness(root, binary, tag, file, protect, index, out_root, log, skip=False):
    out = os.path.join(out_root, 'runs', tag)
    wav = os.path.join(out, 'output.wav')
    if os.path.exists(wav):
        mj = os.path.join(out, 'metrics.json')
        if not os.path.exists(mj):
            print(f'ERROR: {wav} exists without metrics.json; cannot verify run parameters', file=sys.stderr)
            sys.exit(1)
        m = json.load(open(mj))
        cfg = m['report']['config']
        exp = dict(blockMs=100, extraMs=500, crossfadeMs=50, pitch=12, gateDB=-60.0,
                   indexRatio=index, protect=protect)
        for k, v in exp.items():
            if abs(float(cfg[k]) - float(v)) > 1e-6:
                print(f'ERROR: {tag}: stored {k}={cfg[k]} != expected {v}; remove {out} to re-run', file=sys.stderr)
                sys.exit(1)
        if cfg.get('compute') != 'CPU' or m.get('seed') != 1 or cfg.get('sourceFile') != f'{file}.wav':
            print(f'ERROR: {tag}: stored run is not CPU/seed1/{file}.wav; remove {out} to re-run', file=sys.stderr)
            sys.exit(1)
        return wav
    if skip:
        print(f'ERROR: {wav} missing (--skip-runs)', file=sys.stderr)
        sys.exit(1)
    cmd = [binary, '--input', os.path.join(root, 'TestAudio', f'{file}.wav'),
           '--voice', 'gaechkatm', '--block', '100', '--extra', '500', '--crossfade', '50',
           '--compute', 'cpu', '--pitch', '12', '--index', str(index), '--protect', str(protect),
           '--gate', '-60', '--pacing', 'fast', '--warmup', '10', '--runs', '1',
           '--seed', '1', '--home', root, '--out', out]
    log.write(' '.join(cmd) + '\n')
    log.flush()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    log.write(proc.stdout + proc.stderr)
    log.flush()
    if proc.returncode != 0:
        print(f'RUN FAILED {tag}:\n{proc.stderr}', file=sys.stderr)
        sys.exit(1)
    return wav


def active_rms_db(qg, seg):
    r = qg.frames_rms(seg)
    act = qg.db(r ** 2) >= qg.ACTIVE_DB
    if not act.any():
        return float(qg.db((seg ** 2).mean()))
    return float(qg.db((r[act] ** 2).mean()))


def pick_window(qg, inp, dur_a, dur_b, lag_s):
    """Most active 6 s window of the input that fits both aligned outputs."""
    limit = min(dur_a, dur_b - lag_s) - SEG_S
    if limit < 0:
        raise RuntimeError('outputs too short for a 6 s pair')
    ein = qg.env(inp)
    hop_s = qg.ENV_HOP / qg.SR
    w = int(SEG_S / hop_s)
    best = None
    s0 = max(0, int(np.ceil(-lag_s / hop_s)))  # keep the variant cut inside the file
    for s in range(s0, int(limit / hop_s) + 1, int(1.0 / hop_s)):
        seg = ein[s:s + w]
        if len(seg) < w:
            break
        frac = float((qg.db(seg ** 2) >= qg.ACTIVE_DB).mean())
        if best is None or frac > best[0]:
            best = (frac, s * hop_s)
    return best[1], best[0]


def make_pair(qg, wa, wb, inp, swap):
    xa = qg.load(wa)
    xb = qg.load(wb)
    lag_hops, conf = qg.best_lag(qg.env(xa), qg.env(xb), -100, 800)
    lag_s = lag_hops * qg.ENV_HOP / qg.SR
    t0, frac = pick_window(qg, inp, len(xa) / qg.SR, len(xb) / qg.SR, lag_s)
    ia, ib = int(t0 * qg.SR), int((t0 + lag_s) * qg.SR)
    n = min(int(SEG_S * qg.SR), len(xa) - ia, len(xb) - ib)
    sa = xa[ia:ia + n]
    sb = xb[ib:ib + n]
    ra, rb = active_rms_db(qg, sa), active_rms_db(qg, sb)
    target = (ra + rb) / 2
    for s, r in ((sa, ra), (sb, rb)):
        peak = float(np.abs(s).max())
        headroom = 20 * np.log10(0.99 / max(peak, 1e-9))
        target = min(target, r + headroom)
    ga, gb = target - ra, target - rb
    sa = sa * 10 ** (ga / 20)
    sb = sb * 10 ** (gb / 20)
    assert np.abs(sa).max() < 0.999 and np.abs(sb).max() < 0.999
    meta = dict(segment_start_s=t0, segment_active_frac=frac, lag_ms=lag_s * 1000,
                lag_conf=conf, rms_a_db=ra, rms_b_db=rb, target_rms_db=target,
                gain_a_db=ga, gain_b_db=gb)
    return (sb, sa) if swap else (sa, sb), swap, meta


README = """# Слепой A/B: протокол прослушивания

12 пар, по 6 секунд. В каждой паре два варианта обработки одной и той же речи.
Какой вариант чем является — неизвестно до конца прослушивания (ключ отдельно).

## Как слушать
- Наушники, комфортная громкость (громкость пар выровнена по RMS активной части —
  разница громкости не должна влиять на выбор).
- Пары можно переключать сколько угодно раз, порядок не важен.
- На каждую пару ответ: **A** / **B** / **равно** + одно слово почему:
  тембр / дикция / высота / металлик (или своё слово).
- Ответы записывайте в answers.json (поле choice: "a" | "b" | "equal", reason: слово).
- Не открывайте ключ до окончания всех 12 пар.

## После прослушивания
Ключ: `../blind-quality-key.json` (вне этой папки). Сверьте ответы с ключом;
результаты передайте в отчёт БЕЗ раскрытия соответствия вариантов в самих парах.
"""


def pair_swap(pr, idx):
    """Which side is which, derived from the pair itself and the seed. A shared sequential rng
    would re-randomize every later pair when the pair list is edited, silently invalidating a
    kit that is already being listened to."""
    ident = f"{SEED}|{idx}|{pr['category']}|{pr['file']}|{pr['va']}|{pr['vb']}"
    return int(hashlib.sha1(ident.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--skip-runs', action='store_true')
    p.add_argument('--force', action='store_true', help='overwrite an existing key and a filled answers.json')
    o = p.parse_args()
    root = os.path.abspath(o.root)
    qg = load_qg(root)
    kit = os.path.join(root, 'reports', 'blind-quality')
    ap = os.path.join(kit, 'answers.json')
    kp = os.path.join(root, 'reports', 'blind-quality-key.json')
    if not o.force:
        if os.path.exists(ap):
            try:
                prev = json.load(open(ap))
            except (OSError, ValueError):
                prev = {}
            if any((v or {}).get('choice') for v in prev.values()):
                sys.exit(f'ERROR: {ap} already holds answers; a new kit would erase them (--force to start over)')
        if os.path.exists(kp):
            sys.exit(f'ERROR: {kp} already exists; a new kit would have a different mapping (--force to start over)')
    os.makedirs(kit, exist_ok=True)
    log = open(os.path.join(kit, 'runs.log'), 'a')
    binary = os.path.join(root, 'app', '.build', 'release', 'rvcmac-harness')

    variants = {}
    for f in ('01_normal', '03_loud', '04_fast', '06_whisper'):
        variants[('ref', f)] = os.path.join(root, REF_DIR, f, 'output.wav')
    for f in ('01_normal', '03_loud', '06_whisper'):
        variants[('B', f)] = os.path.join(root, B_DIR, f, 'output.wav')
    if not o.skip_runs:
        for f in ('01_normal', '04_fast', '06_whisper'):
            variants[('p05', f)] = run_harness(root, binary, f'p05-{f}', f, 0.5, 0.75, kit, log)
            variants[('i10', f)] = run_harness(root, binary, f'i10-{f}', f, 0.33, 1.0, kit, log)
        for f in ('01_normal', '03_loud'):
            variants[('combo', f)] = run_harness(root, binary, f'combo-{f}', f, 0.5, 1.0, kit, log)
    else:
        for f in ('01_normal', '04_fast', '06_whisper'):
            variants[('p05', f)] = run_harness(root, binary, f'p05-{f}', f, 0.5, 0.75, kit, log, skip=True)
            variants[('i10', f)] = run_harness(root, binary, f'i10-{f}', f, 0.33, 1.0, kit, log, skip=True)
        for f in ('01_normal', '03_loud'):
            variants[('combo', f)] = run_harness(root, binary, f'combo-{f}', f, 0.5, 1.0, kit, log, skip=True)

    pairs = []
    for f in ('01_normal', '03_loud', '06_whisper'):
        pairs.append(dict(category='ladder', file=f, va=('ref', f), vb=('B', f)))
    for f in ('01_normal', '04_fast', '06_whisper'):
        pairs.append(dict(category='protect', file=f, va=('ref', f), vb=('p05', f)))
    for f in ('01_normal', '04_fast', '06_whisper'):
        pairs.append(dict(category='index', file=f, va=('ref', f), vb=('i10', f)))
    for f in ('01_normal', '03_loud'):
        pairs.append(dict(category='combo', file=f, va=('ref', f), vb=('combo', f)))
    pairs.append(dict(category='control', file='01_normal', va=('ref', '01_normal'), vb=('ref', '01_normal')))

    key = dict(seed=SEED, segment_s=SEG_S, pairs={})
    for i, pr in enumerate(pairs, 1):
        inp = qg.load(os.path.join(root, 'TestAudio', f"{pr['file']}.wav"))
        (sa, sb), swap, meta = make_pair(qg, variants[pr['va']], variants[pr['vb']], inp, pair_swap(pr, i))
        nn = f'{i:02d}'
        sf.write(os.path.join(kit, f'{nn}_a.wav'), sa.astype(np.float32), qg.SR, subtype='FLOAT')
        sf.write(os.path.join(kit, f'{nn}_b.wav'), sb.astype(np.float32), qg.SR, subtype='FLOAT')
        if meta['lag_conf'] < 0.5:
            print(f"WARNING: pair {nn} ({pr['file']}) envelope lag conf {meta['lag_conf']:.2f} < 0.5 — verify the cut manually before listening", file=sys.stderr)
        label_a, label_b = (pr['vb'], pr['va']) if swap else (pr['va'], pr['vb'])
        key['pairs'][nn] = dict(category=pr['category'], file=pr['file'],
                                a='/'.join(label_a), b='/'.join(label_b), **meta)
        print(f"pair {nn}: {pr['file']:10s} seg {meta['segment_start_s']:.1f}s "
              f"lag {meta['lag_ms']:.0f}ms gains {meta['gain_a_db']:+.1f}/{meta['gain_b_db']:+.1f} dB")
    with open(os.path.join(kit, 'README.md'), 'w') as fh:
        fh.write(README)
    answers = {f'{i:02d}': dict(choice=None, reason=None) for i in range(1, 13)}
    json.dump(answers, open(ap, 'w'), indent=1)
    json.dump(key, open(kp, 'w'), indent=1)
    print(f'kit: {kit} (24 wav + README + answers); key SEPARATE: {kp}')


if __name__ == '__main__':
    main()
