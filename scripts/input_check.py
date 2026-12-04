#!/usr/bin/env python
"""Validate the F0 measuring instrument on the INPUT WAVs (quality batch task 1,
docs/PLAN_CONTEXT.md §8). The inter-seed calibration (§6) compares two runs on the SAME
input, so a systematic pyin error on the input cancels and was never checked. This script
checks the input side itself, before any quality conclusion:

  - clipping: fraction of |x| > 0.99, peak dBFS, crest factor;
  - pyin confidence distribution and unvoiced fraction (same conventions as quality_gate:
    16 kHz, C2..C6, frame 1024 / hop 160, resolution 0.1);
  - the input F0 track two ways: pyin and FCPE through the existing shared model
    (models/shared/N10240/fcpe.mlpackage), fed per converter conventions (16 kHz, window
    N=10240, hop 160) and decoded exactly like VoicePipeline.decodeF0 (argmax, threshold
    0.006, centroid over +-4 bins, centTable from fcpe.json). The last frame of each window
    is kept; per the FcpeWrap padding (432 + 512, conv 1024) it is centred at N - 432
    samples from the window start, i.e. track sample i matches pyin frame i + 61 at
    N=10240 (geometric offset, verified by a sweep, not best-fit);
  - pyin-vs-FCPE disagreement: modulo-octave (wrapped) and octave errors separately;
  - how much of the reference output gt100 can be an input artifact: the reference output
    (seed-1 CPU) is compared against BOTH input tracks with the f0_vs_input lag protocol.

If the input clips, a peak-normalised copy is written as a SEPARATE control file next to
the results (never into TestAudio/, originals untouched, thresholds not recomputed).

Usage:
  venv/bin/python -I scripts/input_check.py --root . \
      --files 03_loud 07_high 01_normal --out reports/quality-input-check \
      [--ref-dir reports/quality-baseline-e725643/seed-1/cpu]

Needs the converter venv (numpy/scipy/librosa/soundfile/coremltools). PYIN_CACHE is
honoured for the output-side pyin (input pyin is recomputed once to obtain probabilities).
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_qg(root):
    p = os.path.join(root, 'scripts', 'quality_gate.py')
    spec = importlib.util.spec_from_file_location('quality_gate', p)
    qg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qg)
    return qg


def pyin_full(x16, qg):
    """pyin with voiced probabilities, quality_gate conventions."""
    import librosa
    f, v, prob = librosa.pyin(x16, fmin=qg.FMIN, fmax=qg.FMAX, sr=16000,
                              frame_length=qg.F0_FRAME, hop_length=qg.F0_HOP16,
                              resolution=qg.PYIN_RES, center=True)
    return f, v.astype(bool), prob


def fcpe_track(x16, model, meta):
    """Input F0 via the shared FCPE, engine decode conventions. Returns (f0, voiced) on a
    10 ms grid. FcpeWrap pads 432 (Wav2Mel) + 512 (STFT centre) then convolves with the
    1024 window, so latent frame t is centred at t*160 - 432 samples of the window; the
    kept last frame (t = N//160) is centred at N - 432 samples from the window start."""
    n = int(meta['frames']) * 160 - 160  # window N = (frames-1)*hop
    dims = int(meta['out_dims'])
    thr = float(meta['threshold'])
    c0 = 1200 * np.log2(float(meta['f0_min']) / 10)
    c1 = 1200 * np.log2(float(meta['f0_max']) / 10)
    cent = c0 + (c1 - c0) * np.arange(dims) / (dims - 1)
    f0 = []
    voiced = []
    x32 = x16.astype(np.float32)
    for s in range(0, len(x32) - n + 1, 160):
        out = model.predict({'audio': x32[s:s + n][None, :]})
        lat = np.asarray(out['latent']).reshape(-1, dims)[-1]  # newest frame, as the engine keeps
        k = int(np.argmax(lat))
        if lat[k] <= thr:
            f0.append(0.0)
            voiced.append(False)
            continue
        lo, hi = max(0, k - 4), min(dims, k + 5)
        w = lat[lo:hi]
        cents = float(np.dot(cent[lo:hi], w) / max(w.sum(), 1e-9))
        f0.append(10 * 2 ** (cents / 1200))
        voiced.append(True)
    return np.array(f0), np.array(voiced)


def track_err(fa, va, fb, vb):
    """Cents error of track A relative to track B on commonly voiced frames."""
    n = min(len(fa), len(fb))
    k = va[:n] & vb[:n] & np.isfinite(fa[:n]) & np.isfinite(fb[:n]) & (fa[:n] > 0) & (fb[:n] > 0)
    e = 1200 * np.log2(fa[:n][k] / fb[:n][k])
    return e, k


def err_stats(e):
    if len(e) == 0:
        return dict(n=0)
    ae = np.abs(e)
    w = e - 1200 * np.round(e / 1200)
    return dict(n=int(len(e)), median_abs=float(np.median(ae)),
                mean_abs=float(ae.mean()), p95_abs=float(np.percentile(ae, 95)),
                gt50=float((ae > 50).mean()), gt100=float((ae > 100).mean()),
                octave=float((ae > 600).mean()),
                near_octave=float((np.abs(ae - 1200) < 100).mean()),
                wrap_median=float(np.median(np.abs(w))), bias=float(np.median(e)))


def output_vs_tracks(qg, out_wav, f_pyin, v_pyin, f_fcpe, v_fcpe, offset, pitch=12):
    """Reference output against both input tracks, f0_vs_input lag protocol (0..200 ms,
    minimising median|err| against the pyin track). Returns per-tracker stats and the
    overlap of gt100 with input-tracker disagreement."""
    x = qg.load(out_wav)
    ratio = 2 ** (pitch / 12.0)
    fo, vo = qg.pyin(x, qg.FMIN * ratio, qg.FMAX * ratio)
    best = None
    for lag in range(0, 21):
        n = min(len(f_pyin), len(fo) - lag)
        if n <= 0:
            continue
        k = v_pyin[:n] & vo[lag:lag + n] & np.isfinite(f_pyin[:n]) & np.isfinite(fo[lag:lag + n])
        if k.sum() < 20:
            continue
        e = 1200 * np.log2(fo[lag:lag + n][k] / (ratio * f_pyin[:n][k]))
        c = float(np.median(np.abs(e)))
        if best is None or c < best[0]:
            best = (c, lag)
    if best is None:
        return dict(n=0)
    lag = best[1]
    n = min(len(f_pyin), len(fo) - lag)
    kp = v_pyin[:n] & vo[lag:lag + n] & np.isfinite(f_pyin[:n]) & np.isfinite(fo[lag:lag + n])
    ep = 1200 * np.log2(fo[lag:lag + n][kp] / (ratio * f_pyin[:n][kp]))
    # fcpe track indexed by pyin frame: sample i corresponds to pyin frame i+offset
    fc_f = np.full(len(f_pyin), np.nan)
    fc_v = np.zeros(len(f_pyin), bool)
    m = min(len(f_fcpe), len(f_pyin) - offset)
    fc_f[offset:offset + m] = f_fcpe[:m]
    fc_v[offset:offset + m] = v_fcpe[:m]
    kf = fc_v[:n] & vo[lag:lag + n] & np.isfinite(fc_f[:n]) & np.isfinite(fo[lag:lag + n]) & (fc_f[:n] > 0)
    ef = 1200 * np.log2(fo[lag:lag + n][kf] / (ratio * fc_f[:n][kf]))
    # per-frame input-tracker disagreement on the common pyin-voiced grid
    both_in = kp & kf
    dis = np.full(n, np.nan)
    dis[both_in] = 1200 * np.log2(f_pyin[:n][both_in] / fc_f[:n][both_in])
    gt_p = kp.copy()
    gt_p[kp] = np.abs(ep) > 100
    disagree = both_in & (np.abs(dis) > 100)
    agree = both_in & (np.abs(dis) <= 50)
    res = dict(lag_ms=lag * 10, lag_at_boundary=bool(lag == 0 or lag == 20),
               vs_pyin=err_stats(ep), vs_fcpe=err_stats(ef),
               common_frames=int(both_in.sum()),
               input_disagree_gt100_frac=float(disagree.sum() / max(1, both_in.sum())),
               gt100_pyin_on_disagree=float((gt_p & disagree).sum() / max(1, gt_p.sum())),
               gt100_pyin_on_agree=float((gt_p & agree).sum() / max(1, (kp & agree).sum())),
               gt100_pyin_all=float(gt_p.sum() / max(1, kp.sum())))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--files', nargs='+', default=['03_loud', '07_high', '01_normal'])
    p.add_argument('--out', required=True)
    p.add_argument('--ref-dir', default='reports/quality-baseline-e725643/seed-1/cpu',
                   help='reference run dir with <file>/output.wav (seed-1 CPU b100_e500_cf50)')
    p.add_argument('--shared', default='models/shared/N10240')
    o = p.parse_args()
    qg = load_qg(o.root)
    os.makedirs(o.out, exist_ok=True)
    import coremltools as ct
    meta = json.load(open(os.path.join(o.root, o.shared, 'fcpe.json')))
    model = ct.models.MLModel(os.path.join(o.root, o.shared, 'fcpe.mlpackage'),
                              compute_units=ct.ComputeUnit.CPU_ONLY)
    results = {}
    for name in o.files:
        x = qg.load(os.path.join(o.root, 'TestAudio', f'{name}.wav'))
        peak = float(np.abs(x).max())
        rms = float(np.sqrt((x ** 2).mean()))
        r = dict(peak_dbfs=float(20 * np.log10(max(peak, 1e-12))),
                 frac_abs_gt_099=float((np.abs(x) > 0.99).mean()),
                 crest_factor=float(peak / max(rms, 1e-12)),
                 rms_db=float(10 * np.log10(max(rms ** 2, 1e-12))))
        x16 = resample_poly(x, 1, 3)
        fp, vp, prob = pyin_full(x16, qg)
        r['pyin'] = dict(unvoiced_frac=float((~vp).mean()),
                         prob_pct={str(q): float(np.percentile(prob, q)) for q in (10, 50, 90)},
                         prob_mean=float(prob.mean()),
                         prob_voiced_median=float(np.median(prob[vp])) if vp.any() else None,
                         prob_unvoiced_median=float(np.median(prob[~vp])) if (~vp).any() else None)
        ff, vf = fcpe_track(x16, model, meta)
        np.savez(os.path.join(o.out, f'{name}-fcpe-track.npz'), f0=ff, voiced=vf)
        n_win = (int(meta['frames']) - 1) * 160
        offset = int(round((n_win - 432) / 160))  # geometric centring, not best-fit
        sweep = {}
        for off in range(offset - 5, offset + 8):
            e, _ = track_err(fp[off:off + len(ff)], vp[off:off + len(ff)], ff, vf)
            if len(e):
                w = e - 1200 * np.round(e / 1200)
                sweep[off] = float(np.median(np.abs(w)))
        r['fcpe_offset_frames'] = offset
        r['fcpe_offset_sweep_wrap_median'] = sweep
        e, _ = track_err(fp[offset:offset + len(ff)], vp[offset:offset + len(ff)], ff, vf)
        r['pyin_vs_fcpe'] = err_stats(e)
        ref = os.path.join(o.root, o.ref_dir, name, 'output.wav')
        if os.path.exists(ref):
            r['ref_output'] = output_vs_tracks(qg, ref, fp, vp, ff, vf, offset)
        else:
            print(f'WARNING: no reference output for {name} at {ref}', file=sys.stderr)
        if r['frac_abs_gt_099'] > 0:
            target = 10 ** (-1 / 20)  # -1 dBFS peak
            g = target / peak
            copy = os.path.join(o.out, f'{name}_norm.wav')
            sf.write(copy, (x * g).astype(np.float32), 48000, subtype='FLOAT')
            r['norm_copy'] = dict(path=copy, gain_db=float(20 * np.log10(g)),
                                  note='separate control file; TestAudio originals untouched')
        results[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != 'ref_output'}, default=float)[:400])
        if 'ref_output' in r:
            ro = r['ref_output']
            print(f"  ref: gt100 vs pyin {ro['gt100_pyin_all']:.3f}, vs FCPE {ro['vs_fcpe'].get('gt100', float('nan')):.3f}, "
                  f"input-tracker disagree>100c {ro['input_disagree_gt100_frac']:.3f}, "
                  f"share of gt100 on disagreeing frames {ro['gt100_pyin_on_disagree']:.3f}")
    json.dump(results, open(os.path.join(o.out, 'results.json'), 'w'), indent=1)
    print(f'wrote {o.out}/results.json')


if __name__ == '__main__':
    main()
