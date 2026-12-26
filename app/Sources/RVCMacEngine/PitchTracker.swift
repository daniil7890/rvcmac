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
                output[t] = 0
            } else if voiced(left) && voiced(right) {
                output[t] = expf(logf(pitch[left]) * (1-fraction) + logf(pitch[right]) * fraction)
            } else {
                output[t] = pitch[nearest]
            }
        }
    }
}
