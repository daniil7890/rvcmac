#!/usr/bin/env python
"""Quality batch task 3 (docs/PLAN_CONTEXT.md §8): two discriminating hypotheses,
predictions pre-registered BEFORE these runs. All harness runs are strictly sequential.
Reference config b100_e500_cf50, CPU, pacing fast, warmup 10, index 0.75, protect 0.33,
voice gaechkatm. No engine/converter/RT changes; no live run.

A) FCPE level sensitivity. Attenuated input copies (pure gain, no clipping): 03_loud
   x0.5 / x0.25, control 01_normal x0.5; gate -200 so the gated-frame population matches
   across levels (at -60 attenuation would change it); baseline point 03_loud x1.0 at
   gate -200, seeds 1/2 everywhere except the control (seed 1). F0 is compared against
   the ORIGINAL input track: attenuation does not change pitch, and pyin on a quieter
   copy lies more. Prediction: median/gt100 fall monotonically with attenuation ->
   level-sensitive front end; within inter-seed noise (median <= 10 cents) -> rejected.

B) F0 ceiling. 07_high at pitch 0 and +24 (seeds 1/2; +12 already exists in the
   reference calibration), control 01_normal pitch 0 seed 1, gate -60 as the reference.
   Ceilings read from code (read-only): FCPE f0_max 1975.5 Hz (fcpe.json, applies BEFORE
   the shift); encoder mel quantisation 50..1100 Hz with bin clamp [1,255]
   (VoicePipeline.swift coarse pitch, applies AFTER the x2^(pitch/12) shift). The script
   computes the actual input F0 after the shift and the fraction of frames at each
   ceiling. Prediction: error grows with pitch AND frames hit a ceiling -> cause found;
   otherwise rejected.

Usage:
  PYIN_CACHE=reports/pyin-cache venv/bin/python -I scripts/quality_hypotheses.py \
      --root . --out reports/quality-hypotheses [--skip-runs]

--skip-runs reuses existing run dirs (analysis only).
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf


def load_mod(root, name):
    p = os.path.join(root, 'scripts', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--skip-runs', action='store_true')
    p.add_argument('--input-check-dir', default='reports/quality-input-check',
                   help='dir with <file>-fcpe-track.npz from scripts/input_check.py')
    o = p.parse_args()
    root = os.path.abspath(o.root)
    qg = load_mod(root, 'quality_gate')
    fvi = load_mod(root, 'f0_vs_input')
    os.makedirs(o.out, exist_ok=True)
    inp_dir = os.path.join(o.out, 'input')
    os.makedirs(inp_dir, exist_ok=True)
    log = open(os.path.join(o.out, 'runs.log'), 'a')

    # attenuated copies: pure gain, originals untouched
    copies = {}
    for name, g in (('03_loud', 0.5), ('03_loud', 0.25), ('01_normal', 0.5)):
        tag = f'{name}_x{g}'
        src = os.path.join(root, 'TestAudio', f'{name}.wav')
        dst = os.path.join(inp_dir, f'{tag}.wav')
        x, sr = sf.read(src, dtype='float64')
        y = x * g
        assert np.abs(y).max() < 0.99, 'attenuated copy must not clip'
        sf.write(dst, y.astype(np.float32), sr, subtype='FLOAT')
        copies[tag] = dst
        print(f'copy {tag}: peak {20*np.log10(np.abs(y).max()):.2f} dBFS')

    binary = os.path.join(root, 'app', '.build', 'release', 'rvcmac-harness')
    runs = []
    # hypothesis A: gate -200, pitch 12, F0 vs ORIGINAL input
    for tag in ('03_loud_x1.0', '03_loud_x0.5', '03_loud_x0.25'):
        for s in (1, 2):
            wav = os.path.join(root, 'TestAudio', '03_loud.wav') if tag.endswith('x1.0') else copies[tag]
            runs.append(dict(hyp='A', tag=tag, seed=s, input=wav, pitch=12, gate=-200,
                             ref=os.path.join(root, 'TestAudio', '03_loud.wav'),
                             dir=os.path.join(o.out, 'level', tag, f'seed{s}')))
    runs.append(dict(hyp='A', tag='01_normal_x0.5', seed=1, input=copies['01_normal_x0.5'],
                     pitch=12, gate=-200, ref=os.path.join(root, 'TestAudio', '01_normal.wav'),
                     dir=os.path.join(o.out, 'level', '01_normal_x0.5', 'seed1')))
    # hypothesis B: gate -60, pitch 0 / 24, F0 vs original input at the same pitch
    for tag, pitch in (('07_high_p0', 0), ('07_high_p24', 24)):
        for s in (1, 2):
            runs.append(dict(hyp='B', tag=tag, seed=s,
                             input=os.path.join(root, 'TestAudio', '07_high.wav'),
                             pitch=pitch, gate=-60,
                             ref=os.path.join(root, 'TestAudio', '07_high.wav'),
                             dir=os.path.join(o.out, 'pitch', tag, f'seed{s}')))
    runs.append(dict(hyp='B', tag='01_normal_p0', seed=1,
                     input=os.path.join(root, 'TestAudio', '01_normal.wav'), pitch=0, gate=-60,
                     ref=os.path.join(root, 'TestAudio', '01_normal.wav'),
                     dir=os.path.join(o.out, 'pitch', '01_normal_p0', 'seed1')))

    results = []
    for r in runs:
        if not o.skip_runs:
            cmd = [binary, '--input', r['input'], '--voice', 'gaechkatm',
                   '--block', '100', '--extra', '500', '--crossfade', '50',
                   '--compute', 'cpu', '--pitch', str(r['pitch']),
                   '--index', '0.75', '--protect', '0.33', '--gate', str(r['gate']),
                   '--pacing', 'fast', '--warmup', '10', '--runs', '1',
                   '--seed', str(r['seed']), '--home', root, '--out', r['dir']]
            log.write(' '.join(cmd) + '\n')
            log.flush()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            log.write(proc.stdout + proc.stderr)
            log.flush()
            if proc.returncode != 0:
                print(f"RUN FAILED {r['tag']} seed{r['seed']}:\n{proc.stderr}", file=sys.stderr)
                sys.exit(1)
        wav = os.path.join(r['dir'], 'output.wav')
        if not os.path.exists(wav):
            print(f"MISSING {wav}", file=sys.stderr)
            sys.exit(1)
        # a reused run dir must be the run this row asks for: pitch, gate, seed and input all
        # decide the F0 comparison, so a stale dir would silently answer a different hypothesis
        mj = os.path.join(r['dir'], 'metrics.json')
        if not os.path.exists(mj):
            print(f"ERROR: {wav} exists without metrics.json; cannot verify run parameters", file=sys.stderr)
            sys.exit(1)
        m = json.load(open(mj))
        cfg = m['report']['config']
        exp = dict(blockMs=100, extraMs=500, crossfadeMs=50, pitch=r['pitch'], gateDB=r['gate'],
                   indexRatio=0.75, protect=0.33)
        for k, v in exp.items():
            if abs(float(cfg[k]) - float(v)) > 1e-6:
                print(f"ERROR: {r['tag']} seed{r['seed']}: stored {k}={cfg[k]} != expected {v}; "
                      f"remove {r['dir']} to re-run", file=sys.stderr)
                sys.exit(1)
        src = os.path.basename(r['input'])
        if cfg.get('compute') != 'CPU' or m.get('seed') != r['seed'] or cfg.get('sourceFile') != src:
            print(f"ERROR: {r['tag']} seed{r['seed']}: stored run is not CPU/seed{r['seed']}/{src}; "
                  f"remove {r['dir']} to re-run", file=sys.stderr)
            sys.exit(1)
        f0 = fvi.compare(qg, wav, r['ref'], r['pitch'])
        f0.update(hyp=r['hyp'], tag=r['tag'], seed=r['seed'], pitch=r['pitch'], gate=r['gate'])
        f0['gated_blocks'] = m['report']['counters']['gatedBlocks']
        f0['blocks'] = m['report']['counters']['blocks']
        jp = os.path.join(o.out, f"f0-{r['tag']}-seed{r['seed']}.json")
        json.dump(f0, open(jp, 'w'), indent=1)
        results.append(f0)
        print(f"{r['hyp']} {r['tag']:16s} s{r['seed']} pitch {r['pitch']:2d} gate {r['gate']:4d}: "
              f"median {f0.get('median_abs', float('nan')):6.1f} gt100 {f0.get('gt100', float('nan')):.3f} "
              f"octave {f0.get('octave', float('nan')):.3f} bias {f0.get('bias', float('nan')):6.1f} "
              f"lag {f0.get('lag_ms')} gated {f0.get('gated_blocks')}/{f0.get('blocks')}")

    # ceiling analysis for hypothesis B (read-only facts from converter + engine)
    meta = json.load(open(os.path.join(root, 'models', 'shared', 'N10240', 'fcpe.json')))
    f0_max_fcpe = float(meta['f0_max'])
    mel_min, mel_max = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    ceil = {}
    for name in ('07_high', '01_normal'):
        x = qg.load(os.path.join(root, 'TestAudio', f'{name}.wav'))
        fi, vi = qg.pyin(x, qg.FMIN, qg.FMAX)
        track = os.path.join(root, o.input_check_dir, f'{name}-fcpe-track.npz')
        if os.path.exists(track):
            fc = np.load(track)
        else:
            fc = None
            print(f'WARNING: no FCPE track at {track}; fcpe_pre_shift omitted', file=sys.stderr)
        d = {}
        for pitch in (0, 12, 24):
            ratio = 2 ** (pitch / 12.0)
            f = fi[vi] * ratio
            mel = 1127 * np.log(1 + f / 700)
            bins = np.clip(np.round((mel - mel_min) * 254 / (mel_max - mel_min) + 1), 1, 255)
            d[f'p{pitch}'] = dict(voiced_frames=int(vi.sum()),
                                  median_hz=float(np.median(f)),
                                  p95_hz=float(np.percentile(f, 95)),
                                  max_hz=float(f.max()),
                                  frac_above_1100=float((f > 1100).mean()),
                                  frac_above_f0max=float((f > f0_max_fcpe).mean()),
                                  frac_bin255=float((bins == 255).mean()))
        if fc is not None:
            f = fc['f0'][fc['voiced']]
            d['fcpe_pre_shift'] = dict(voiced_frames=int(fc['voiced'].sum()),
                                       median_hz=float(np.median(f)),
                                       max_hz=float(f.max()),
                                       frac_above_095_f0max=float((f > 0.95 * f0_max_fcpe).mean()))
        ceil[name] = d
    json.dump(dict(runs=results, ceilings=ceil, f0_max_fcpe=f0_max_fcpe,
                   mel_range_hz=[50, 1100]),
              open(os.path.join(o.out, 'results.json'), 'w'), indent=1)
    print('\nceilings (input pyin track, after shift):')
    for name, d in ceil.items():
        for k, v in d.items():
            print(f'  {name} {k}: {json.dumps(v, default=float)}')
    print(f'wrote {o.out}/results.json')


if __name__ == '__main__':
    main()
