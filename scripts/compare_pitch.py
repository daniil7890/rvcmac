#!/usr/bin/env python3
"""Compare local RVCMac traces on exactly the same voiced frames and lag."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def voicing_counts(reference, measured):
    """10 ms frames. Exclude cropped transitions and bursts shorter than 60 ms from edge counts."""
    if len(reference) != len(measured):
        raise ValueError("voicing masks must have equal length")
    active = np.asarray(reference, dtype=bool)
    detected = np.asarray(measured, dtype=bool)
    onset = np.zeros_like(active)
    offset = np.zeros_like(active)
    interior = np.zeros_like(active)
    # Half-open runs. A reference unvoiced interval may contain consonants or breath.
    cuts = np.flatnonzero(np.diff(active, prepend=False, append=False))
    for start, end in cuts.reshape(-1, 2):
        if end - start >= 6:
            if start > 0:
                onset[start:start+3] = True
            if end < len(active):
                offset[end-3:end] = True
    if len(active) >= 11:
        interior[5:-5] = np.convolve(active.astype(int), np.ones(11, int), mode="valid") == 0
    return dict(reference=int(active.sum()), detected=int(detected.sum()),
                matched=int((active & detected).sum()),
                onset=int(onset.sum()), onsetMissed=int((onset & ~detected).sum()),
                offset=int(offset.sum()), offsetMissed=int((offset & ~detected).sum()),
                unvoicedInterior=int(interior.sum()), extraVoiced=int((interior & detected).sum()))


def paired(reference, outputs, ratio, lag):
    fi, vi = reference
    n = min(len(fi), *(len(fo)-lag for fo, _ in outputs))
    if n <= 0 or lag < 0:
        raise ValueError("invalid lag")
    mask = vi[:n] & np.isfinite(fi[:n]) & (fi[:n] > 0)
    ref_count = int(mask.sum())
    counts, voicing = [], []
    reference_voiced = mask.copy()
    for fo, vo in outputs:
        hz = fo[lag:lag+n]
        valid = vo[lag:lag+n] & np.isfinite(hz) & (hz > 0)
        counts.append(int((valid & reference_voiced).sum()))
        voicing.append(voicing_counts(reference_voiced, valid))
        mask &= valid
    metrics = []
    if mask.sum() >= 20:
        for fo, _ in outputs:
            signed = 1200*np.log2(fo[lag:lag+n][mask] / (fi[:n][mask]*ratio))
            err = np.abs(signed)
            # Keep historical gt100, and report a strict count without sub-microcent
            # rounding noise at the 100-cent boundary of pYIN's 10-cent grid.
            metrics.append(dict(median=float(np.median(err)), gt100=float((err > 100).mean()),
                                gt100Strict=float((np.round(err, 6) > 100).mean()),
                                gt600=float((err > 600).mean()),
                                above600=int((np.round(signed, 6) > 600).sum()),
                                belowMinus600=int((np.round(signed, 6) < -600).sum()),
                                nearUpperOctave=int((np.round(np.abs(signed-1200), 6) <= 100).sum()),
                                nearLowerOctave=int((np.round(np.abs(signed+1200), 6) <= 100).sum())))
    return dict(lagMs=lag*10, referenceVoiced=ref_count, ownPairs=counts,
                sharedPairs=int(mask.sum()), metrics=metrics, voicing=voicing)


def pre_sola(stages, traces):
    """Compare the same central excitation and synth frames before offset selection."""
    m, mic = traces[0][:2]
    if any(t[0]['center16'] != m['center16'] for t in traces[1:]):
        raise ValueError('pre-SOLA comparison requires identical tracker centers')
    b, region, skip = m['blockF'], m['regionF'], m['skip']
    ratio = 2 ** (m['pitch']/12)
    # Take exactly B frames per window, with no duplication across windows.
    index = np.arange(b) + (region-b)//2
    shape = (len(m['blocks']), b)
    cells = np.broadcast_to(index*160 + 80, shape)
    start = (np.arange(shape[0])[:, None]*b - (region-b))*160
    anchors = start + index*160 + m['center16']
    ref = stages.track(mic.reshape(1, -1), anchors.reshape(1, -1), 1).reshape(shape)*ratio
    supported = np.isfinite(ref)
    pairs = []
    for meta, _, synth, *_ in traces:
        shifted = np.asarray([block['shiftedHz'] for block in meta['blocks']])[:, skip+index]
        raw = np.asarray([block['rawHz'] for block in meta['blocks']])[:, skip+index]
        if not np.allclose(raw*ratio, shifted, atol=1e-5, rtol=2e-6):
            raise ValueError('pitch multiplier mismatch')
        audio = stages.resample_poly(synth, 16000, m['modelRate'], axis=1)
        hz = stages.track(audio, cells, ratio)
        supported &= np.isfinite(hz)
        pairs.append((shifted, hz))
    common = supported & (ref > 0)
    for shifted, hz in pairs:
        common &= (shifted > 0) & (hz > 0)
    return dict(cells=int(ref.size), supported=int(supported.sum()), sharedPairs=int(common.sum()),
                coverage=[dict(tracker=stages.stats(ref, f, supported),
                               synth=stages.stats(ref, y, supported)) for f, y in pairs],
                metrics=[dict(inputTracker=stages.stats(ref, f, common),
                              inputSynth=stages.stats(ref, y, common),
                              trackerSynth=stages.stats(f, y, common))
                         for f, y in pairs] if common.sum() >= 20 else [])


def compare(first, second, source, lag_ms, also=(), include_pre_sola=False):
    stages = load("f0_stages")
    q = load("quality_gate")
    traces = [stages.read_trace(folder) for folder in (first, second, *also)]
    if any('controlHz' in trace[0] for trace in traces):
        raise ValueError("use synth_control.py for controlled F0 traces")
    a = traces[0]
    for key in ("seed", "pitch", "inputRate", "outputRate", "modelRate", "blockF", "skip",
                "regionF", "fadeSamples", "indexRatio", "protect", "gateDB", "gateHysteresisDB",
                "gateHoldMs", "warmup", "compute"):
        if any(a[0][key] != b[0][key] for b in traces[1:]):
            raise ValueError("different trace settings: " + key)
    if a[0]["outputRate"] != q.SR or lag_ms < 0 or lag_ms % 10:
        raise ValueError("requires 48 kHz output and a nonnegative lag in 10 ms steps")
    if any(not np.array_equal(a[1], b[1]) for b in traces[1:]):
        raise ValueError("different 16 kHz input")
    if any(x["gain"] != y["gain"] for b in traces[1:]
           for x, y in zip(a[0]["blocks"], b[0]["blocks"])):
        raise ValueError("different gain schedules")
    ratio = 2 ** (a[0]["pitch"]/12)
    reference = q.pyin(q.load(source), q.FMIN, q.FMAX)
    outputs = [q.pyin(trace[-1], q.FMIN*ratio, q.FMAX*ratio) for trace in traces]
    result = paired(reference, outputs, ratio, lag_ms//10)
    if include_pre_sola:
        result["preSola"] = pre_sola(stages, traces)
    result["trackers"] = [t[0]["tracker"] for t in traces]
    result["nsfPhase"] = [t[0].get("nsfPhase", "reset") for t in traces]
    result["periodicRecovery"] = [t[0].get("periodicRecovery", False) for t in traces]
    result["recoverySupport"] = [t[0].get("recoverySupport") for t in traces]
    result["thresholds"] = [t[0]["threshold"] for t in traces]
    result["holdThresholds"] = [t[0].get("holdThreshold", t[0]["threshold"])
                                if t[0]["tracker"] == "swiftf0" else None for t in traces]
    result["centers16"] = [t[0]["center16"] for t in traces]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--also", type=Path, action="append", default=[], help="additional trace, same mask")
    parser.add_argument("--pre-sola", action="store_true", help="compare fixed cells before SOLA selection")
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--lag-ms", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second, args.ref, args.lag_ms, args.also, args.pre_sola), allow_nan=False))
