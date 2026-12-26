import Accelerate
import CoreML
import Foundation
import RVCMacCore

package struct EngineParams {
    package var pitch: Int = 0          // semitones
    package var gateDB: Float = -60     // input gate opens at this level
    package var gateHysteresisDB: Float = 6 // and closes this far below it
    package var gateHoldMs: Int = 200   // after this long under the closing level
    package var gain: Float = 1.0       // output gain
    package var bypass = false          // pass input straight through (for checking routing)
    package var indexRatio: Float = 0.5 // how much retrieved index features replace the input features
    package var protect: Float = 0.33   // keep original features on unvoiced frames (0.5 = off)
    package init() {}
}

/// Fast gaussian noise (xorshift + Box-Muller).
package struct Gaussian {
    private var state: UInt64 = 0x9E3779B97F4A7C15
    private var spare: Float?
    package mutating func next() -> Float {
        if let s = spare { spare = nil; return s }
        var u1: Float = 0
        repeat { u1 = uniform() } while u1 <= 1e-7
        let u2 = uniform()
        let r = sqrtf(-2 * logf(u1))
        let t = 2 * Float.pi * u2
        spare = r * sinf(t)
        return r * cosf(t)
    }
    private mutating func uniform() -> Float {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17
        return Float(state >> 40) / Float(1 << 24)
    }
}

extension Gaussian {
    /// A generator with a reproducible sequence (offline harness).
    init(seed: UInt64) {
        self.init()
        let s = seed ^ 0x9E3779B97F4A7C15
        state = s != 0 ? s : 0x9E3779B97F4A7C15
    }
}

@inline(__always) private func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
@inline(__always) private func msSince(_ t: UInt64) -> Double { Double(nowNs() &- t) / 1e6 }

/// One voice ready to run: Core ML models plus their reusable inputs, feature providers and scratch buffers.
/// Built off the worker thread, so a model switch only swaps a reference.
package final class ModelState {
    package let model: LoadedVoice
    package let audioArray: MLMultiArray
    package let pitchArray: MLMultiArray
    package let noiseArray: MLMultiArray
    package let sineArray: MLMultiArray
    package let phoneArray: MLMultiArray
    package let audioInput: MLFeatureProvider
    package let synthInput: MLFeatureProvider
    package let centTable: [Float]
    package let outResampler: Resampler
    // scratch
    package var dots: [Float] = []
    package var phone: [Float] = []
    package var latent: [Float] = []
    var swiftPitch: [Float] = []
    var swiftConfidence: [Float] = []
    package var audio: [Float] = []
    package var mixed: [Float] = []

    package init(model: LoadedVoice, outRate: Double) throws {
        self.model = model
        let cfg = model.config
        audioArray = try MLMultiArray(shape: [1, NSNumber(value: cfg.N)], dataType: .float32)
        pitchArray = try MLMultiArray(shape: [1, NSNumber(value: cfg.F)], dataType: .int32)
        noiseArray = try MLMultiArray(shape: [1, NSNumber(value: model.interChannels), NSNumber(value: cfg.F - cfg.flowHead)], dataType: .float32)
        sineArray = try MLMultiArray(shape: [1, NSNumber(value: cfg.R * model.upp), 1], dataType: .float32)
        phoneArray = try MLMultiArray(shape: [1, NSNumber(value: cfg.F), NSNumber(value: model.voice.embChannels)], dataType: .float32)
        audioInput = try MLDictionaryFeatureProvider(dictionary: ["audio": audioArray])
        synthInput = try MLDictionaryFeatureProvider(dictionary: [
            "phone": phoneArray, "pitch": pitchArray, "noise": noiseArray, "sine": sineArray,
        ])
        if case .fcpe(let m) = model.pitchMeta {
            let c0 = 1200 * log2(m.f0Min / 10), c1 = 1200 * log2(m.f0Max / 10)
            centTable = (0..<m.outDims).map { Float(c0 + (c1 - c0) * Double($0) / Double(m.outDims - 1)) }
        } else {
            centTable = []
        }
        outResampler = Resampler(from: Double(model.voice.sr), to: outRate)
    }
}

/// The DSP chain for one block, without any audio I/O. Used by the live engine and the file benchmark.
/// The maths is the same as before the telemetry work; only allocations were removed.
package final class VoicePipeline {
    package let cfg: LatencyConfig
    package let outRate: Double
    package private(set) var state: ModelState
    package let block16: Int
    package let window: Int
    package let blockOut: Int
    package let cfOut: Int
    /// Crossfade actually applied: clamped to the block (D3). cfg.crossfadeF stays as chosen.
    package let cf: Int
    package let searchOut: Int
    package let segOut: Int

    private var win: [Float]
    private var solaBuffer: [Float]
    private var fadeIn: [Float]
    private var fadeOut: [Float]
    private var seg: [Float]
    private var f0: [Float]
    private var rng = Gaussian()
    private let bypassResampler: Resampler
    private var switched = false
    private var wasBypass = false
    private var lastGain: Float = 1
    private var lastOutSample: Float = 0      // post-gain, anchors the bypass-entry fade (D2)
    private var lastPreGainSample: Float = 0  // pre-gain, anchors SOLA on bypass exit (D2)
    private var gate = NoiseGate()
    private var gateRamp = 0            // 0 = closed, cf = open

    /// Output of the last `process` call: `outCount` samples at `outRate`.
    package private(set) var out: [Float]
    package private(set) var outCount = 0
    package private(set) var lastOffset = 0
    /// Optional offline observation. Nil for live audio, benchmarks and warm-up.
    package var f0Probe: F0Probe?

    package init(model: LoadedVoice, outRate: Double) throws {
        cfg = model.config
        self.outRate = outRate
        state = try ModelState(model: model, outRate: outRate)
        block16 = cfg.blockF * 160
        window = cfg.N
        let perFrame = Int(outRate) / 100
        blockOut = cfg.blockF * perFrame
        cfOut = cfg.crossfadeF * perFrame
        cf = min(cfOut, blockOut)
        searchOut = cfg.solaF * perFrame
        segOut = cfg.R * perFrame
        win = [Float](repeating: 0, count: cfg.N)
        solaBuffer = [Float](repeating: 0, count: cfOut)
        (fadeIn, fadeOut) = Fade.curves(cf)
        seg = [Float](repeating: 0, count: segOut)
        f0 = [Float](repeating: 0, count: cfg.F)
        bypassResampler = Resampler(from: 16000, to: outRate)
        out = [Float](repeating: 0, count: bypassResampler.maxOutput(for: block16) + blockOut)
    }

    /// Clears the audio history (between benchmark runs).
    package func reset() {
        for i in 0..<win.count { win[i] = 0 }
        for i in 0..<solaBuffer.count { solaBuffer[i] = 0 }
        gate.reset()
        gateRamp = 0
        wasBypass = false
        lastGain = 1
        lastOutSample = 0
        lastPreGainSample = 0
        outCount = 0
    }

    /// Makes the next `process` calls reproducible: clears the audio history and reseeds the noise.
    /// Only the offline harness calls this; the live engine keeps using `reset()`.
    package func resetForHarness(seed: UInt64) {
        reset()
        for i in 0..<f0.count { f0[i] = 0 }
        f0Probe?.resetTrace()
        rng = Gaussian(seed: seed)
        lastOffset = 0
        switched = false
    }

    /// Takes effect on the next block; the SOLA crossfade blends the old voice into the new one.
    package func replaceModel(_ s: ModelState) {
        precondition(s.model.config.key == cfg.key, "model switch needs the same latency config")
        state = s
        switched = true
    }

    /// Processes one block of `block16` samples at 16 kHz into `out`.
    package func process(_ block: UnsafeBufferPointer<Float>, params p: EngineParams, times: inout StageTimes) throws -> (db: Float, flags: BlockFlags) {
        try autoreleasepool { try processBlock(block, params: p, times: &times) }
    }

    private func processBlock(_ block: UnsafeBufferPointer<Float>, params p: EngineParams, times: inout StageTimes) throws -> (db: Float, flags: BlockFlags) {
        let tBlock = nowNs()
        var flags: BlockFlags = []
        if switched { flags.insert(.modelSwitch); switched = false }
        let s = state
        let model = s.model

        // slide window
        win.withUnsafeMutableBufferPointer { w in
            let base = w.baseAddress!
            memmove(base, base + block16, (window - block16) * MemoryLayout<Float>.size)
            (base + window - block16).update(from: block.baseAddress!, count: block16)
        }

        // input level over the newest block + crossfade
        let lvlCount = min(window, block16 + cfg.crossfadeF * 160)
        var meanSq: Float = 0
        win.withUnsafeBufferPointer { b in
            vDSP_measqv(b.baseAddress! + (window - lvlCount), 1, &meanSq, vDSP_Length(lvlCount))
        }
        let db = 10 * log10f(meanSq + 1e-12)

        if p.bypass {
            let t = nowNs()
            outCount = out.withUnsafeMutableBufferPointer { bypassResampler.stream(block, into: $0.baseAddress!, capacity: $0.count) }
            // an empty SRC block must not destroy the transition anchors
            let preGainLast = outCount > 0 ? out[outCount - 1] : lastPreGainSample
            applyGain(p.gain)
            if !wasBypass && cf > 0 {
                // entering bypass: fade from the last heard sample so the boundary is continuous (D2)
                let n = min(cf, outCount)
                out.withUnsafeMutableBufferPointer { o in
                    Fade.fadeFrom(last: lastOutSample, into: o.baseAddress!, count: n, fadeIn: fadeIn, fadeOut: fadeOut)
                }
            }
            lastPreGainSample = preGainLast
            if outCount > 0 { lastOutSample = out[outCount - 1] }
            wasBypass = true
            times[.output] = msSince(t)
            times[.total] = msSince(tBlock)
            flags.insert(.bypass)
            gate.reset()    // the gate ramp is re-seeded open on exit (D2)
            gateRamp = 0
            return (db, flags)
        }
        // Closed-gate blocks still run the models: every block costs the same, which keeps the output queue
        // steady, and SOLA always has a current tail to crossfade from.
        let blockMs = cfg.blockF * 10
        let holdBlocks = (p.gateHoldMs + blockMs - 1) / blockMs
        let gateOpen = gate.update(db: db, threshold: p.gateDB, hysteresisDB: p.gateHysteresisDB, holdBlocks: holdBlocks)
        if !gateOpen { flags.insert(.gated) }

        // 1. ContentVec
        var t = nowNs()
        win.withUnsafeBufferPointer { b in
            s.audioArray.dataPointer.assumingMemoryBound(to: Float.self).update(from: b.baseAddress!, count: window)
        }
        let embOut = try model.embedder.prediction(from: s.audioInput)
        guard let phone = embOut.featureValue(for: model.voice.embOutput)?.multiArrayValue else {
            throw NSError(domain: "RVCMac", code: 1, userInfo: [NSLocalizedDescriptionKey: "embedder output missing"])
        }
        Self.copy(phone, into: &s.phone)
        times[.embedder] = msSince(t)

        // 2. Pitch tracker -> f0 per 10 ms frame
        t = nowNs()
        let pitchOut = try model.pitchModel.prediction(from: s.audioInput)
        f0Probe?.begin(frames: cfg.F, advance: cfg.blockF)
        switch model.pitchMeta {
        case .fcpe(let meta):
            guard let latent = pitchOut.featureValue(for: "latent")?.multiArrayValue,
                  latent.count == meta.frames * meta.outDims else { throw PitchFailure.output }
            Self.copy(latent, into: &s.latent)
            decodeF0(s, meta: meta)
        case .swiftf0(let meta):
            guard let pitch = pitchOut.featureValue(for: "pitch")?.multiArrayValue,
                  let confidence = pitchOut.featureValue(for: "confidence")?.multiArrayValue,
                  pitch.shape.map(\.intValue) == [1, meta.frames], confidence.shape == pitch.shape,
                  pitch.dataType == .float32, confidence.dataType == .float32 else { throw PitchFailure.output }
            Self.copy(pitch, into: &s.swiftPitch)
            Self.copy(confidence, into: &s.swiftConfidence)
            try SwiftF0Decoder.decode(audio: win, pitch: s.swiftPitch, confidence: &s.swiftConfidence,
                                      output: &f0, meta: meta, probe: f0Probe)
        }
        f0Probe?.decodedHz = f0
        let shift = powf(2, Float(p.pitch) / 12)
        for i in 0..<f0.count { f0[i] *= shift }
        times[.pitch] = msSince(t)

        // 3. features: index retrieval on 20 ms frames, x2 upscale to 10 ms frames, protect
        t = nowNs()
        buildFeatures(s, params: p)
        f0Probe?.applyControl(to: &f0, ratio: shift)
        times[.features] = msSince(t)

        // 4. coarse pitch for the encoder, NSF excitation (same maths as RVC SineGen), prior noise
        t = nowNs()
        let melMin: Float = 1127 * logf(1 + 50 / 700), melMax: Float = 1127 * logf(1 + 1100 / 700)
        let pitchPtr = s.pitchArray.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<cfg.F {
            var mel = 1127 * logf(1 + f0[i] / 700)
            mel = (mel - melMin) * 254 / (melMax - melMin) + 1
            pitchPtr[i] = Int32(max(1, min(255, mel.rounded())))
        }
        let upp = model.upp
        let sr = Double(model.voice.sr)
        let sinePtr = s.sineArray.dataPointer.assumingMemoryBound(to: Float.self)
        var phase = f0Probe?.phase.first ?? 0.0
        for i in 0..<cfg.R {
            let f = Double(f0[cfg.skip + i])
            let voiced = f > 0
            let step = f / sr
            for j in 0..<upp {
                phase += step
                phase -= floor(phase)
                let idx = i * upp + j
                if voiced {
                    sinePtr[idx] = Float(sin(2 * Double.pi * phase)) * 0.1 + 0.003 * rng.next()
                } else {
                    sinePtr[idx] = (0.1 / 3) * rng.next()
                }
            }
            f0Probe?.phase.append(phase)
        }
        let noisePtr = s.noiseArray.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<s.noiseArray.count { noisePtr[i] = rng.next() }
        times[.excitation] = msSince(t)

        // 5. synthesizer
        t = nowNs()
        let synthOut = try model.synth.prediction(from: s.synthInput)
        guard let audio = synthOut.featureValue(for: "audio")?.multiArrayValue else {
            throw NSError(domain: "RVCMac", code: 3, userInfo: [NSLocalizedDescriptionKey: "synth output missing"])
        }
        Self.copy(audio, into: &s.audio)
        times[.synth] = msSince(t)

        // 6. to output rate, SOLA crossfade
        t = nowNs()
        let nan = s.audio.withUnsafeBufferPointer { Fade.hasNonFinite($0.baseAddress!, count: $0.count) }
        if nan {
            // NaN/Inf from the synthesizer: replace the whole block with ramped silence (D5)
            flags.insert(.nan)
            out.withUnsafeMutableBufferPointer { o in
                Fade.silence(from: lastOutSample, into: o.baseAddress!, count: blockOut, ramp: cf, fadeOut: fadeOut)
            }
            for i in 0..<cf { solaBuffer[i] = 0 }
            lastOffset = 0
            outCount = blockOut
            lastOutSample = 0
            lastPreGainSample = 0
            wasBypass = false
            lastGain = p.gain
            times[.output] = msSince(t)
            times[.total] = msSince(tBlock)
            return (db, flags)
        }
        s.audio.withUnsafeBufferPointer { a in
            seg.withUnsafeMutableBufferPointer { s.outResampler.segment(a, into: $0.baseAddress!, outCount: segOut) }
        }
        if wasBypass {
            // leaving bypass: SOLA crossfades from the last heard sample (pre-gain domain,
            // matching seg), not a stale processed tail (D2). The gate ramp is seeded open:
            // bypass passed audio ungated, so ramping from zero would kill the anchor.
            for i in 0..<cf { solaBuffer[i] = lastPreGainSample }
            gateRamp = cf
        }
        sola()
        f0Probe?.capture(shifted: f0, bins: pitchPtr, segment: seg, mixed: out, count: blockOut)
        outCount = blockOut
        applyGate(open: gateOpen)
        lastPreGainSample = out[blockOut - 1]
        applyGain(p.gain)
        lastOutSample = out[blockOut - 1]
        wasBypass = false
        times[.output] = msSince(t)
        times[.total] = msSince(tBlock)
        return (db, flags)
    }

    /// ContentVec frames [E x C] -> phoneArray [F x C], with optional index blending and protect (as in RVC).
    private func buildFeatures(_ s: ModelState, params p: EngineParams) {
        let model = s.model
        let C = model.voice.embChannels
        let E = s.phone.count / C
        if s.mixed.count != s.phone.count { s.mixed = [Float](repeating: 0, count: s.phone.count) }
        let M = model.indexNorms?.count ?? 0
        let useIndex = model.indexVectors != nil && p.indexRatio > 0 && M > 0
        let first = min(cfg.skip / 2, E - 1)  // only frames that were not searched before matter
        let Q = E - first
        if useIndex && s.dots.count < Q * M { s.dots = [Float](repeating: 0, count: Q * M) }
        let F = cfg.F
        let protectOn = useIndex && p.protect < 0.5
        let protect = p.protect
        let r = p.indexRatio
        let dst = s.phoneArray.dataPointer.assumingMemoryBound(to: Float.self)
        let f0p = f0
        // Hot loops run on raw pointers taken once (no per-element class property access).
        s.phone.withUnsafeBufferPointer { feats in
            s.mixed.withUnsafeMutableBufferPointer { mixed in
                mixed.baseAddress!.update(from: feats.baseAddress!, count: feats.count)
                if useIndex, let vecsArr = model.indexVectors, let normsArr = model.indexNorms {
                    let k = min(8, M)
                    vecsArr.withUnsafeBufferPointer { vecs in
                        normsArr.withUnsafeBufferPointer { norms in
                            s.dots.withUnsafeMutableBufferPointer { dots in
                                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(Q), Int32(M), Int32(C),
                                            1, feats.baseAddress! + first * C, Int32(C), vecs.baseAddress!, Int32(C),
                                            0, dots.baseAddress!, Int32(M))
                                withUnsafeTemporaryAllocation(of: Float.self, capacity: 2 * k) { tmp in
                                    withUnsafeTemporaryAllocation(of: Int.self, capacity: k) { bestI in
                                        let bestD = tmp.baseAddress!
                                        let w = tmp.baseAddress! + k
                                        for q in 0..<Q {
                                            var xx: Float = 0
                                            vDSP_svesq(feats.baseAddress! + (first + q) * C, 1, &xx, vDSP_Length(C))
                                            // top-k smallest squared L2 distances
                                            var filled = 0
                                            var worst = 0
                                            let row = q * M
                                            func findWorst() -> Int {
                                                var wi = 0
                                                for j in 1..<k where bestD[j] > bestD[wi] { wi = j }
                                                return wi
                                            }
                                            for i in 0..<M {
                                                let dist = max(xx + norms[i] - 2 * dots[row + i], 0)
                                                if filled < k {
                                                    bestD[filled] = dist; bestI[filled] = i; filled += 1
                                                    if filled == k { worst = findWorst() }
                                                } else if dist < bestD[worst] {
                                                    bestD[worst] = dist; bestI[worst] = i
                                                    worst = findWorst()
                                                }
                                            }
                                            var wsum: Float = 0
                                            for j in 0..<k { w[j] = 1 / max(bestD[j] * bestD[j], 1e-12); wsum += w[j] }
                                            let base = (first + q) * C
                                            for c in 0..<C {
                                                var acc: Float = 0
                                                for j in 0..<k { acc += vecs[bestI[j] * C + c] * w[j] }
                                                mixed[base + c] = acc / wsum * r + feats[base + c] * (1 - r)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // upscale: append last frame, repeat each frame twice, keep F frames
                for t in 0..<F {
                    let e = min(t / 2, E - 1)  // frame E (the appended copy) equals frame E-1
                    let pf: Float = protectOn ? (f0p[t] > 0 ? 1 : protect) : 1
                    for c in 0..<C {
                        let v = mixed[e * C + c]
                        dst[t * C + c] = pf == 1 ? v : v * pf + feats[e * C + c] * (1 - pf)
                    }
                }
            }
        }
    }

    private func decodeF0(_ s: ModelState, meta: FcpeMeta) {
        let dims = meta.outDims
        let frames = s.latent.count / dims
        let thr = Float(meta.threshold)
        for i in 0..<f0.count { f0[i] = 0 }
        let start = max(frames - cfg.F, 0)  // keep the newest F frames
        s.latent.withUnsafeBufferPointer { values in
            for t in 0..<min(cfg.F, frames) {
                let base = (start + t) * dims
                var maxV: Float = -1, maxI = 0
                for k in 0..<dims where values[base + k] > maxV { maxV = values[base + k]; maxI = k }
                f0Probe?.confidence[t] = maxV
                if maxV <= thr { continue }
                var num: Float = 0, den: Float = 0
                for k in max(0, maxI - 4)...min(dims - 1, maxI + 4) {
                    num += s.centTable[k] * values[base + k]
                    den += values[base + k]
                }
                f0[t] = 10 * powf(2, (num / max(den, 1e-9)) / 1200)
            }
        }
    }

    private func sola() {
        var bestOffset = 0
        if cf > 0 {
            var best: Float = -.greatestFiniteMagnitude
            seg.withUnsafeBufferPointer { a in
                solaBuffer.withUnsafeBufferPointer { sb in
                    for off in 0...searchOut {
                        var num: Float = 0, energy: Float = 0
                        vDSP_dotpr(a.baseAddress! + off, 1, sb.baseAddress!, 1, &num, vDSP_Length(cf))
                        vDSP_svesq(a.baseAddress! + off, 1, &energy, vDSP_Length(cf))
                        let score = num / sqrtf(energy + 1e-8)
                        if score > best { best = score; bestOffset = off }
                    }
                }
            }
        }
        for i in 0..<blockOut {
            var v = seg[bestOffset + i]
            if i < cf { v = v * fadeIn[i] + solaBuffer[i] * fadeOut[i] }
            out[i] = v.isFinite ? v : 0
        }
        for i in 0..<cf {
            let v = seg[bestOffset + blockOut + i]
            solaBuffer[i] = v.isFinite ? v : 0
        }
        lastOffset = bestOffset
    }

    /// Ramps the gate over the applied crossfade length. The ramp carries across blocks.
    private func applyGate(open: Bool) {
        if cf == 0 {
            if !open { for i in 0..<blockOut { out[i] = 0 } }
            return
        }
        let target = open ? cf : 0
        if gateRamp == cf && target == cf { return }
        let step = open ? 1 : -1
        for i in 0..<blockOut {
            if gateRamp != target { gateRamp += step }
            if gateRamp == 0 { out[i] = 0 } else if gateRamp != cf { out[i] *= fadeIn[gateRamp] }
        }
    }

    /// Ramps the output gain towards the target over the crossfade instead of jumping at the
    /// block boundary (D4). A constant gain of 1 multiplies nothing.
    private func applyGain(_ target: Float) {
        out.withUnsafeMutableBufferPointer { o in
            Fade.gain(from: lastGain, to: target, into: o.baseAddress!, count: outCount, ramp: cf, fadeIn: fadeIn)
        }
        lastGain = target
    }

    /// Copies any MLMultiArray (float32/float16/double, any strides) into a dense, reused [Float].
    package static func copy(_ a: MLMultiArray, into out: inout [Float]) {
        let n = a.count
        if out.count != n { out = [Float](repeating: 0, count: n) }
        let shape = a.shape.map { $0.intValue }
        let strides = a.strides.map { $0.intValue }
        var dense = true
        var expect = 1
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[d] > 1 && strides[d] != expect { dense = false }
            expect *= shape[d]
        }
        // offset of the k-th element in logical (row-major) order
        func offset(_ k: Int) -> Int {
            if dense { return k }
            var rem = k, off = 0
            for d in stride(from: shape.count - 1, through: 0, by: -1) {
                off += (rem % shape[d]) * strides[d]
                rem /= shape[d]
            }
            return off
        }
        out.withUnsafeMutableBufferPointer { o in
            switch a.dataType {
            case .float32:
                let p = a.dataPointer.assumingMemoryBound(to: Float.self)
                if dense {
                    o.baseAddress!.update(from: p, count: n)
                } else {
                    for k in 0..<n { o[k] = p[offset(k)] }
                }
            case .float16:
                let p = a.dataPointer.assumingMemoryBound(to: Float16.self)
                for k in 0..<n { o[k] = Float(p[offset(k)]) }
            case .double:
                let p = a.dataPointer.assumingMemoryBound(to: Double.self)
                for k in 0..<n { o[k] = Float(p[offset(k)]) }
            default:
                for k in 0..<n { o[k] = a[k].floatValue }
            }
        }
    }
}
