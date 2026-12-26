#!/usr/bin/env python3
"""Compare two local RVCMac traces on exactly the same voiced frames and lag."""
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


def paired(reference, outputs, ratio, lag):
    fi, vi = reference
    n = min(len(fi), *(len(fo)-lag for fo, _ in outputs))
    if n <= 0 or lag < 0:
        raise ValueError("invalid lag")
    mask = vi[:n] & np.isfinite(fi[:n]) & (fi[:n] > 0)
    ref_count = int(mask.sum())
    counts = []
    for fo, vo in outputs:
        hz = fo[lag:lag+n]
        valid = vo[lag:lag+n] & np.isfinite(hz) & (hz > 0)
        counts.append(int((valid & vi[:n] & np.isfinite(fi[:n]) & (fi[:n] > 0)).sum()))
        mask &= valid
    metrics = []
    if mask.sum() >= 20:
        for fo, _ in outputs:
            err = np.abs(1200*np.log2(fo[lag:lag+n][mask] / (fi[:n][mask]*ratio)))
            metrics.append(dict(median=float(np.median(err)), gt100=float((err > 100).mean()),
                                gt600=float((err > 600).mean())))
    return dict(lagMs=lag*10, referenceVoiced=ref_count, ownPairs=counts,
                sharedPairs=int(mask.sum()), metrics=metrics)


def compare(first, second, source, lag_ms):
    stages = load("f0_stages")
    q = load("quality_gate")
    a, b = stages.read_trace(first), stages.read_trace(second)
    for key in ("seed", "pitch", "inputRate", "outputRate", "modelRate", "blockF", "skip",
                "regionF", "fadeSamples", "indexRatio", "protect", "gateDB", "gateHysteresisDB",
                "gateHoldMs", "warmup", "compute"):
        if a[0][key] != b[0][key]:
            raise ValueError("different trace settings: " + key)
    if a[0]["outputRate"] != q.SR or lag_ms < 0 or lag_ms % 10:
        raise ValueError("requires 48 kHz output and a nonnegative lag in 10 ms steps")
    if not np.array_equal(a[1], b[1]):
        raise ValueError("different 16 kHz input")
    if any(x["gain"] != y["gain"] for x, y in zip(a[0]["blocks"], b[0]["blocks"])):
        raise ValueError("different gain schedules")
    ratio = 2 ** (a[0]["pitch"]/12)
    reference = q.pyin(q.load(source), q.FMIN, q.FMAX)
    outputs = [q.pyin(trace[-1], q.FMIN*ratio, q.FMAX*ratio) for trace in (a, b)]
    result = paired(reference, outputs, ratio, lag_ms//10)
    result["trackers"] = [t[0]["tracker"] for t in (a, b)]
    result["centers16"] = [t[0]["center16"] for t in (a, b)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--lag-ms", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second, args.ref, args.lag_ms), allow_nan=False))
