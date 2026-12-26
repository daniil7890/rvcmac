import Foundation

/// Scratch owned by one offline harness. Never attached to the live pipeline.
/// The pre-gate slice and the model's overlapping segments are different timelines.
package final class F0Probe {
    package internal(set) var decodedHz: [Float] = []
    package internal(set) var shiftedHz: [Float] = []
    package internal(set) var confidence: [Float] = []
    package internal(set) var coarse: [Int32] = []
    package internal(set) var phase: [Double] = []
    package internal(set) var segment: [Float] = []
    package internal(set) var mixed: [Float] = []

    /// Offline calibration only. Never used by the app or timed runs.
    package let swiftF0Center16: Int?

    package let swiftF0Threshold: Float?
    package let swiftF0HoldThreshold: Float?
    package let carryNSFPhase: Bool
    package let controlHz: Float?

    package static func validControlHz(_ value: Double, pitch: Int) -> Float? {
        guard (-24...24).contains(pitch), (65...520).contains(value),
              (65...1040).contains(value * exp2(Double(pitch) / 12)) else { return nil }
        return Float(value)
    }

    /// The feature builder has already consumed the original voicing mask.
    func applyControl(to shifted: inout [Float], ratio: Float) {
        guard let hz = controlHz else { return }
        for i in shifted.indices { shifted[i] = hz * ratio }
    }

    package static func validThreshold(_ value: Double) -> Float? {
        let f = Float(value)
        return value <= 1 && f > 0 ? f : nil
    }

    package init(swiftF0Center16: Int? = nil, swiftF0Threshold: Float? = nil,
                 swiftF0HoldThreshold: Float? = nil, carryNSFPhase: Bool = false, controlHz: Float? = nil) {
        self.controlHz = controlHz
        self.swiftF0HoldThreshold = swiftF0HoldThreshold
        self.carryNSFPhase = carryNSFPhase
        self.swiftF0Threshold = swiftF0Threshold
        self.swiftF0Center16 = swiftF0Center16
    }

    func begin(frames: Int, advance: Int = 0) {
        confidence = [Float](repeating: 0, count: frames)
        // The next overlapping segment begins B frames into the previous
        // segment, before its crossfade and search tail.
        let start = carryNSFPhase && advance > 0 && phase.indices.contains(advance) ? phase[advance] : 0
        phase = [start]
        mixed = []
    }

    func capture(shifted: [Float], bins: UnsafePointer<Int32>, segment: [Float],
                 mixed: [Float], count: Int) {
        shiftedHz = shifted
        coarse = Array(UnsafeBufferPointer(start: bins, count: shifted.count))
        self.segment = segment
        self.mixed = Array(mixed.prefix(count))
    }
}
