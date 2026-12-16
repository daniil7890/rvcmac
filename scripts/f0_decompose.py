#!/usr/bin/env python
"""Decompose the F0 error of EXISTING harness runs (quality batch task 2,
docs/PLAN_CONTEXT.md §8). No new harness runs: per-frame errors are recomputed from the
stored output WAVs with the f0_vs_input protocol (pyin cache reused), then split into:

  bias          signed median of the unwrapped error (cents);
  bias_wrap     signed median of the octave-folded error (physical component estimate);
  dispersion    sigma_all = 1.4826*median(|e - bias|) over all frames;
                sigma_nonoct = std(e - bias) on |e| <= 600 frames;
  gt100 split   octave share (|e| > 600), bias-driven share (100 < |e| <= 600 and
                |e - bias| <= 100), dispersion-driven share (the rest of gt100);
  constant lift median(|e - c|) for a grid of constants c — what a pure tract-constant
                calibration could and could not buy (goal median <= 50 on ALL files).

Configs (all CPU, pitch 12, index 0.75, protect 0.33, gate -60):
  ref-b100e500   reports/quality-baseline-e725643/seed-{1,2}/cpu
  stage1-b80e300 reports/quality-stage1-b80e300/seed-{1,2}/cpu
  stageA-b50e530 reports/stageA-b50e530/seed{1,2}
  base-b80e500   reports/base-b80e500/seed{1,2}
  worst-e300/e500 reports/stage1-worst/seed{3,4}/<file>-e{300,500} (03_loud, 07_high)

Usage:
  PYIN_CACHE=reports/pyin-cache venv/bin/python -I scripts/f0_decompose.py --root . \
      --out reports/f0-decompose
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np


def load_mod(root, name):
    p = os.path.join(root, 'scripts', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def runs(root):
    files = sorted(f[:-4] for f in os.listdir(os.path.join(root, 'TestAudio')) if f.endswith('.wav'))
    out = []
    for cfg, tmpl, seeds in [
        ('ref-b100e500', 'reports/quality-baseline-e725643/seed-{s}/cpu/{f}', (1, 2)),
        ('stage1-b80e300', 'reports/quality-stage1-b80e300/seed-{s}/cpu/{f}', (1, 2)),
        ('stageA-b50e530', 'reports/stageA-b50e530/seed{s}/{f}', (1, 2)),
        ('base-b80e500', 'reports/base-b80e500/seed{s}/{f}', (1, 2)),
    ]:
        for s in seeds:
            for f in files:
                out.append((cfg, s, f, os.path.join(root, tmpl.format(s=s, f=f))))
    for s in (3, 4):
        for f in ('03_loud', '07_high'):
            for e in (300, 500):
                out.append((f'worst-e{e}', s, f,
                            os.path.join(root, f'reports/stage1-worst/seed{s}/{f}-e{e}')))
    return out


def stored_median(root, cfg, s, f):
    """Aggregate median from the stored f0 JSON of the same run, when present (sanity)."""
    cand = {
        'ref-b100e500': f'reports/f0-calibration/cpu/{f}-abs{s}.json',
        'stage1-b80e300': f'reports/quality-stage1-b80e300/f0-seed{s}-cpu-{f}.json',
        'stageA-b50e530': f'reports/stageA-b50e530/f0-seed{s}-{f}.json',
        'base-b80e500': f'reports/base-b80e500/f0-seed{s}-{f}.json',
        'worst-e300': f'reports/stage1-worst/f0-seed{s}-{f}-e300.json',
        'worst-e500': f'reports/stage1-worst/f0-seed{s}-{f}-e500.json',
    }[cfg]
    p = os.path.join(root, cand)
    if os.path.exists(p):
        return json.load(open(p)).get('median_abs')
    return None


CONSTS = [0, -5, -10, -15, -20, -25, -30, -40, -50, -60, -70, -80, -90]


def decompose(e):
    e = np.asarray(e)
    ae = np.abs(e)
    bias = float(np.median(e))
    w = e - 1200 * np.round(e / 1200)
    nb = ae <= 600
    gt = ae > 100
    octm = ae > 600
    bias_driven = gt & nb & (np.abs(e - bias) <= 100)
    disp_driven = gt & nb & (np.abs(e - bias) > 100)
    d = dict(n=int(len(e)), bias=bias, bias_wrap=float(np.median(w)),
             median_abs=float(np.median(ae)),
             wrap_median=float(np.median(np.abs(w))),
             octave=float(octm.mean()), gt100=float(gt.mean()),
             sigma_all=float(1.4826 * np.median(np.abs(e - bias))),
             sigma_nonoct=float(np.std(e[nb] - bias)) if nb.any() else None,
             gt100_octave=float(octm.mean()),
             gt100_bias_driven=float(bias_driven.mean()),
             gt100_disp_driven=float(disp_driven.mean()),
             median_after_bias=float(np.median(np.abs(e - bias))))
    d['const_lift'] = {str(c): float(np.median(np.abs(e - c))) for c in CONSTS}
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    o = p.parse_args()
    qg = load_mod(o.root, 'quality_gate')
    fvi = load_mod(o.root, 'f0_vs_input')
    os.makedirs(o.out, exist_ok=True)
    rows = []
    max_dev = 0.0
    checked = 0
    for cfg, s, f, d in runs(o.root):
        wav = os.path.join(d, 'output.wav')
        if not os.path.exists(wav):
            print(f'MISSING {wav}')
            continue
        ref = os.path.join(o.root, 'TestAudio', f'{f}.wav')
        res = fvi.compare(qg, wav, ref, 12, return_frames=True)
        if res.get('n', 0) == 0:
            print(f'EMPTY {cfg} seed{s} {f}')
            continue
        e = res.pop('err_frames')
        row = dict(config=cfg, seed=s, file=f, lag_ms=res['lag_ms'],
                   lag_at_boundary=res['lag_at_boundary'])
        if res['lag_at_boundary']:
            print(f"WARNING: {cfg} seed{s} {f}: lag {res['lag_ms']} ms at the search boundary "
                  f"(0..200 ms); alignment may be clipped", file=sys.stderr)
        row.update(decompose(e))
        sm = stored_median(o.root, cfg, s, f)
        if sm is not None:
            dev = abs(row['median_abs'] - sm)
            max_dev = max(max_dev, dev)
            checked += 1
            row['stored_median_dev'] = dev
        rows.append(row)
        print(f"{cfg:16s} s{s} {f:14s} med {row['median_abs']:5.1f} bias {row['bias']:6.1f} "
              f"wrap {row['bias_wrap']:5.1f} sig {row['sigma_all']:5.1f} "
              f"gt100 {row['gt100']:.3f} = oct {row['gt100_octave']:.3f} + "
              f"bias {row['gt100_bias_driven']:.3f} + disp {row['gt100_disp_driven']:.3f}")
    # constant-lift summary on the four reference+base runs of the problem files
    lift = {}
    for f in ('03_loud', '07_high'):
        sel = [r for r in rows if r['file'] == f and r['config'] in ('ref-b100e500', 'base-b80e500')]
        if sel:
            lift[f] = {c: float(np.mean([r['const_lift'][c] for r in sel])) for c in map(str, CONSTS)}
    json.dump(dict(rows=rows, const_lift_mean_4runs=lift, stored_median_max_dev=max_dev,
                   stored_median_checked=checked),
              open(os.path.join(o.out, 'results.json'), 'w'), indent=1)
    if not checked:
        # a check that compared nothing must not print "0.000 cents": the protocol identity is unverified
        print('\nstored-median check NOT performed: no stored f0 JSON was found for any row, '
              'so the protocol identity is unverified', file=sys.stderr)
        sys.exit(2)
    print(f'\nstored-median max deviation: {max_dev:.3f} cents over {checked} rows '
          f'(protocol identity check)')
    for f, d in lift.items():
        best = min(d, key=d.get)
        print(f'{f}: mean median over 4 runs, raw {d["0"]:.1f}; '
              f'lift -25c -> {d["-25"]:.1f}; best constant {best}c -> {d[best]:.1f}')
    # markdown table
    with open(os.path.join(o.out, 'table.md'), 'w') as fh:
        fh.write('| config | seed | file | median | bias | bias_wrap | sigma_all | gt100 | oct | bias-driven | disp-driven |\n')
        fh.write('|---|---|---|---|---|---|---|---|---|---|---|\n')
        for r in rows:
            fh.write(f"| {r['config']} | {r['seed']} | {r['file']} | {r['median_abs']:.1f} | "
                     f"{r['bias']:.1f} | {r['bias_wrap']:.1f} | {r['sigma_all']:.1f} | "
                     f"{r['gt100']:.3f} | {r['gt100_octave']:.3f} | "
                     f"{r['gt100_bias_driven']:.3f} | {r['gt100_disp_driven']:.3f} |\n")
    print(f'wrote {o.out}/results.json and table.md ({len(rows)} rows)')


if __name__ == '__main__':
    main()
