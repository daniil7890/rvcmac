"""Local Swift-F0 0.3.0 export. Only the pinned graph is supported.

The graph is provided separately by the operator. Its static Fourier matrices and
filter banks are evaluated by ONNX Runtime. No onnx2torch registry patches.
"""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

SHA256 = "6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22"
CACHE = "swiftf0-v1-6385e8c2"
HOP = 256


def checked_bytes(path):
    if not path:
        raise ValueError("SwiftF0 needs --swiftf0-model FILE for this window")
    with open(path, "rb") as f:
        data = f.read(16 * 1024 * 1024 + 1)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("SwiftF0 ONNX SHA-256 mismatch")
    return data


def inputs(audio):
    return dict(audio=audio, fmin=np.array(46.875, np.float32),
                fmax=np.array(2093.75, np.float32))


def load_network(data, n):
    import onnx
    import onnxruntime as ort

    graph = onnx.load_from_string(data)
    weights = {v.name: onnx.numpy_helper.to_array(v) for v in graph.graph.initializer}
    # These subgraphs are constant, independent of input length or signal.
    names = "v55 v65 v75 v83 v127 v175 v184 v194 v202 v245 v292 v300 v316 v324 v346".split()
    for name in names:
        graph.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    constants = session.run(names, inputs(np.zeros((1, n), dtype=np.float32)))
    weights.update(zip(names, constants))
    return Network(weights, n).eval()


class Network(torch.nn.Module):
    """Fixed-window equivalent of the pinned graph, with full-range FP32 decoding."""

    def __init__(self, weights, n):
        super().__init__()
        self.frames = n // HOP
        self.n = n
        for key, array in weights.items():
            if array.dtype.kind == "f" and key != "v442":
                self.register_buffer(key, torch.tensor(array, dtype=torch.float32))

    def spectrum(self, x, window, real, imag, cos, sin, last_real, last_imag, bands):
        size = window.numel()
        chunks = F.pad(x, (size//2, size//2 + (-self.n) % HOP)).reshape(-1, HOP)
        frames = torch.cat([chunks[i:i+self.frames] for i in range(size//HOP)], dim=1)
        data = (frames * window).reshape(self.frames, real.size(0), last_real.size(0))
        a, b = real @ data, imag @ data
        re, im = a*cos - b*sin, a*sin + b*cos
        u = re @ last_real - im @ last_imag
        v = re @ last_imag + im @ last_real
        power = (u*u + v*v).transpose(1, 2).reshape(self.frames, size)
        mel = power[:, :size//2+1].sqrt() @ bands
        return (mel + 1e-8).log().T

    def forward(self, audio):
        a = self.spectrum(audio, self.v41, self.v55, self.v65, self.v75, self.v83,
                          self.v55, self.v65, self.v127)
        b = self.spectrum(audio, self.v161, self.v175, self.v184, self.v194, self.v202,
                          self.v55, self.v65, self.v245)
        c = self.spectrum(audio, self.v262, self.v55, self.v65, self.v292, self.v300,
                          self.v316, self.v324, self.v346)
        spectra = torch.stack((a, b, c)).unsqueeze(0)
        x = F.relu(F.conv2d(spectra, self.v353, self.v354, padding=1))
        for first, dilation, pad in [(357, 1, (3, 1)), (366, 17, (51, 0)),
                                     (375, 27, (54, 0)), (384, 40, (40, 0)),
                                     (393, 48, (48, 0)), (402, 2, (6, 1))]:
            residual = x
            for i in [first, first+4]:
                x = F.conv2d(x, getattr(self, f"v{i}"), getattr(self, f"v{i+1}"),
                             padding=pad, dilation=(dilation, 1))
                x = F.relu(x if i == first else x + residual)
        x = F.relu(F.conv2d(F.pad(x[:, :, :96], (1, 1, 1, 0)), self.v413, self.v414))
        pooled = F.conv2d(x, self.v417, self.v418, padding=(2, 0)).amax(dim=2)
        features = torch.cat((pooled, spectra.mean(dim=(1, 2)).unsqueeze(1)), dim=1)
        hidden = F.relu(F.conv1d(features, self.v430, self.v431, padding=1))
        confidence = F.conv1d(hidden, self.v434, self.v435).squeeze(1).sigmoid()
        logits = F.conv2d(x, self.v425, self.v426).squeeze(1).transpose(1, 2)
        center = logits.argmax(dim=2, keepdim=True)
        index = torch.cat((center-1, center, center+1), dim=2)
        scores = F.pad(logits, (1, 1), value=-1e9).gather(2, index+1)
        log_hz = self.v455[index.clamp(0, 94)]
        pitch = (scores.softmax(dim=2)*log_hz).sum(dim=2).exp()
        return pitch, confidence


def export(data, n, directory):
    import onnxruntime as ort
    import coremltools as ct

    network = load_network(data, n)
    traced = torch.jit.trace(network, torch.zeros((1, n)), check_trace=False)
    ml = ct.convert(traced, inputs=[ct.TensorType(name="audio", shape=(1, n), dtype=np.float32)],
                    outputs=[ct.TensorType(name=k, dtype=np.float32) for k in ("pitch", "confidence")],
                    convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
                    compute_units=ct.ComputeUnit.CPU_ONLY, minimum_deployment_target=ct.target.macOS14)
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    t = np.arange(n) / 16000
    tone = np.sin(2*np.pi*(170*t + 90*t*t)).astype(np.float32)[None, :] * 0.35
    tone[:, n//2:n//2+HOP] = 0
    noise = np.random.default_rng(7).normal(0, 0.05, tone.shape).astype(np.float32)
    for probe in (np.zeros_like(tone), tone, noise):
        p, c = session.run(["pitch", "confidence"], inputs(probe))
        values = ml.predict({"audio": probe})
        ph, ch = values["pitch"], values["confidence"]
        if any(x.shape != (1, n//HOP) or not np.isfinite(x).all() for x in (p, c, ph, ch)):
            raise ValueError("SwiftF0 output shape or finiteness mismatch")
        if np.min(ph) <= 0 or np.min(p) <= 0:
            raise ValueError("SwiftF0 nonpositive pitch")
        cents = float(np.max(np.abs(1200*np.log2(ph/p))))
        error = float(np.max(np.abs(ch-c)))
        print(f"SwiftF0 Core ML vs ONNX: {cents:.4f} cents, confidence delta {error:.6f}")
        if cents > 1 or error > 0.002 or np.any((ch >= .5) != (c >= .5)):
            raise ValueError("SwiftF0 parity check failed")
    ml.save(str(directory/"pitch.mlpackage"))


def package_hashes(directory):
    package = directory/"pitch.mlpackage"
    if package.is_symlink() or not (package/"Manifest.json").is_file():
        raise ValueError("incomplete SwiftF0 package")
    hashes = {}
    for item in package.rglob("*"):
        if item.is_symlink():
            raise ValueError("unexpected link in SwiftF0 package")
        if item.is_file():
            hashes[item.relative_to(package).as_posix()] = hashlib.sha256(item.read_bytes()).hexdigest()
    return hashes


def ensure(shared, n, path):
    shared = Path(shared)
    dest = shared/CACHE
    meta = dict(kind="swiftf0", version=1, hop=HOP, frames=n//HOP, threshold=0.5,
                n=n, center16=-272, weights_sha256=SHA256)
    if dest.is_symlink():
        raise ValueError("unexpected link in SwiftF0 cache")
    if dest.exists():
        meta["package_sha256"] = package_hashes(dest)
        if json.loads((dest/"pitch.json").read_text()) == meta:
            return
        raise ValueError("incompatible SwiftF0 cache, refusing to overwrite")
    data = checked_bytes(path)
    with tempfile.TemporaryDirectory(dir=shared) as tmp:
        staged = Path(tmp)/"stage"
        staged.mkdir()
        export(data, n, staged)
        meta["package_sha256"] = package_hashes(staged)
        (staged/"pitch.json").write_text(json.dumps(meta, indent=2))
        staged.rename(dest)
