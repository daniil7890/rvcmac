import Accelerate
import CoreML
import Foundation

package enum PitchTracker: String {
    case fcpe, swiftf0

    package static let swiftF0DefaultThreshold = 0.5

    var files: [String] {
        switch self {
        case .fcpe: return ["fcpe.json", "fcpe.mlpackage"]
        case .swiftf0: return ["swiftf0-v1-6385e8c2/pitch.json", "swiftf0-v1-6385e8c2/pitch.mlpackage"]
        }
    }
}

enum PitchFailure: LocalizedError {
    case metadata, output
    var errorDescription: String? {
        switch self {
        case .metadata: return "Invalid or unsupported pitch model. Rebuild the selected configuration."
        case .output: return "Invalid pitch output. Check model version, shape and values."
        }
    }
}

struct SwiftF0Metadata: Decodable {
    let kind, weightsSha256: String
    let version, n, frames, hop, center16: Int
    let threshold: Double

    func validate(samples: Int) throws {
        guard kind == "swiftf0", version == 1, n == samples, n >= 256, hop == 256,
              frames == n / 256, center16 == -272, threshold == PitchTracker.swiftF0DefaultThreshold,
              weightsSha256 == "6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22"
        else { throw PitchFailure.metadata }
    }
}

enum PitchMetadata {
    case fcpe(FcpeMeta)
    case swiftf0(SwiftF0Metadata)

    var threshold: Double {
        switch self {
        case .fcpe(let meta): return meta.threshold
        case .swiftf0(let meta): return meta.threshold
        }
    }

    static func read(_ data: Data, tracker: PitchTracker, samples: Int, frames: Int) throws -> Self {
        guard samples > 0, samples % 160 == 0, samples / 160 == frames else { throw PitchFailure.metadata }
        let decoder = ModelLibrary.decoder()
        switch tracker {
        case .swiftf0:
            let meta = try decoder.decode(SwiftF0Metadata.self, from: data)
            try meta.validate(samples: samples)
            return .swiftf0(meta)
        case .fcpe:
            let meta = try decoder.decode(FcpeMeta.self, from: data)
            guard (meta.kind ?? "fcpe") == "fcpe", meta.frames == frames+1,
                  (2...4096).contains(meta.outDims), meta.f0Min > 0, meta.f0Max > meta.f0Min,
                  (0...1).contains(meta.threshold) else { throw PitchFailure.metadata }
            return .fcpe(meta)
        }
    }
}

/// Map the native 16 ms lattice onto the RVC 10 ms lattice in the same window.
/// A one-sided voiced neighbour is used only on its own side of the midpoint.
enum SwiftF0Decoder {
    // Offline only. Check the proposed period on the original 16 ms lattice.
    // The full 40 ms neighbourhood must already be in this inference window.
    static func periodic(_ audio: [Float], center: Int, pitch: Float) -> Bool {
        guard (65.4...1046.5).contains(pitch), center >= 320, center <= audio.count-320 else {
            return false
        }
        let lag = Int((16_000 / pitch).rounded())
        func correlation(_ offset: Int) -> Double {
            let count = Double(640-offset)
            var x = 0.0, y = 0.0, xx = 0.0, yy = 0.0, xy = 0.0
            for i in (center-320)..<(center+320-offset) {
                let a = Double(audio[i]), b = Double(audio[i+offset])
                x += a
                y += b
                xx += a*a
                yy += b*b
                xy += a*b
            }
            xx -= x*x/count
            yy -= y*y/count
            guard xx > count*1e-6, yy > count*1e-6 else { return 0 }
            return (xy-x*y/count) / sqrt(xx*yy)
        }
        // A shorter, equally convincing period can indicate an octave error.
        return correlation(lag) >= 0.80 && correlation((lag+1)/2) < 0.80
    }

    // Never use a recovered cell as an anchor. Work on the native 16 ms lattice,
    // before repeated nearest-neighbour decisions on the 10 ms output grid.
    static func supported(_ candidates: [Bool], pitch: [Float], confidence: [Float],
                          threshold: Float, mode: F0Probe.Recovery) -> [Bool] {
        if mode == .on { return candidates }
        let limit = exp2f(150.0 / 1200)
        var keep = [Bool](repeating: false, count: candidates.count)
        func anchor(_ i: Int) -> Bool {
            confidence.indices.contains(i) && confidence[i] >= threshold
        }
        func near(_ a: Float, _ b: Float) -> Bool {
            max(a, b) / min(a, b) <= limit
        }
        if mode == .adjacent || mode == .sustain {
            for i in candidates.indices where candidates[i] {
                keep[i] = (anchor(i-1) && near(pitch[i], pitch[i-1])) ||
                          (mode == .adjacent && anchor(i+1) && near(pitch[i], pitch[i+1]))
            }
            return keep
        }
        // Fill a whole gap of one or two weak cells, or leave it alone.
        var i = 0
        while i < candidates.count {
            guard candidates[i] else { i += 1; continue }
            let start = i
            while i < candidates.count && candidates[i] { i += 1 }
            guard i-start <= 2, anchor(start-1), anchor(i) else { continue }
            let span = pitch[(start-1)...i]
            if let low = span.min(), let high = span.max(), near(low, high) {
                for j in start..<i { keep[j] = true }
            }
        }
        return keep
    }

    static func decode(audio: [Float], pitch: [Float], confidence: inout [Float],
                       output: inout [Float], meta: SwiftF0Metadata, probe: F0Probe?) throws {
        try meta.validate(samples: audio.count)
        guard pitch.count == meta.frames, confidence.count == meta.frames,
              output.count == audio.count / 160 else { throw PitchFailure.output }
        let threshold = probe?.swiftF0Threshold ?? Float(meta.threshold)
        guard threshold > 0, threshold <= 1 else { throw PitchFailure.metadata }
        try audio.withUnsafeBufferPointer { samples in
            for i in pitch.indices {
                guard pitch[i].isFinite, pitch[i] > 0, confidence[i].isFinite,
                      (0...1).contains(confidence[i]) else { throw PitchFailure.output }
                var peak: Float = 0
                vDSP_maxmgv(samples.baseAddress! + i*meta.hop, 1, &peak, vDSP_Length(meta.hop))
                if peak < 1e-3 { confidence[i] = 0 }
            }
        }
        var recovered: [Bool]?
        if let probe, let mode = probe.periodicRecovery {
            guard probe.swiftF0Threshold == nil, probe.swiftF0HoldThreshold == nil,
                  probe.swiftF0Center16 == nil, !probe.carryNSFPhase, probe.controlHz == nil else {
                throw PitchFailure.metadata
            }
            let candidates = pitch.indices.map { i in
                confidence[i] >= 0.20 && confidence[i] < threshold &&
                    periodic(audio, center: i*meta.hop, pitch: pitch[i])
            }
            recovered = supported(candidates, pitch: pitch, confidence: confidence,
                                  threshold: threshold, mode: mode)
        }
        // Trace-only hysteresis on the 16 ms lattice. Replay the history within
        // this window, never feed the overlapping tail back into the next one.
        let mask: [Bool]?
        if let hold = probe?.swiftF0HoldThreshold {
            guard hold > 0, hold <= threshold else { throw PitchFailure.metadata }
            var active = false
            mask = confidence.map { score in
                active = score >= (active ? hold : threshold)
                return active
            }
        } else {
            mask = nil
        }
        func voiced(_ index: Int) -> Bool {
            mask?[index] ?? (confidence[index] >= threshold)
        }
        let center = probe?.swiftF0Center16 ?? meta.center16
        for t in output.indices {
            let sample = t*160 + center
            let pos = max(0, min(Float(sample)/Float(meta.hop), Float(meta.frames-1)))
            let left = Int(pos), right = min(left+1, meta.frames-1)
            let fraction = pos - Float(left)
            let nearest = fraction < 0.5 ? left : right
            probe?.confidence[t] = confidence[nearest]
            if !voiced(nearest) {
                // A recovered neighbour must never change baseline interpolation.
                output[t] = recovered?[nearest] == true ? pitch[nearest] : 0
            } else if voiced(left) && voiced(right) {
                output[t] = expf(logf(pitch[left]) * (1-fraction) + logf(pitch[right]) * fraction)
            } else {
                output[t] = pitch[nearest]
            }
        }
    }
}
