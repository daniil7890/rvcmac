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
            err = np.abs(1200*np.log2(fo[lag:lag+n][mask] / (fi[:n][mask]*ratio)))
            # Keep historical gt100, and report a strict count without sub-microcent
            # rounding noise at the 100-cent boundary of pYIN's 10-cent grid.
            metrics.append(dict(median=float(np.median(err)), gt100=float((err > 100).mean()),
                                gt100Strict=float((np.round(err, 6) > 100).mean()),
                                gt600=float((err > 600).mean())))
    return dict(lagMs=lag*10, referenceVoiced=ref_count, ownPairs=counts,
                sharedPairs=int(mask.sum()), metrics=metrics, voicing=voicing)


def compare(first, second, source, lag_ms, also=()):
    stages = load("f0_stages")
    q = load("quality_gate")
    traces = [stages.read_trace(folder) for folder in (first, second, *also)]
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
    result["trackers"] = [t[0]["tracker"] for t in traces]
    result["nsfPhase"] = [t[0].get("nsfPhase", "reset") for t in traces]
    result["thresholds"] = [t[0]["threshold"] for t in traces]
    result["centers16"] = [t[0]["center16"] for t in traces]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--also", type=Path, action="append", default=[], help="additional trace, same mask")
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--lag-ms", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second, args.ref, args.lag_ms, args.also), allow_nan=False))
