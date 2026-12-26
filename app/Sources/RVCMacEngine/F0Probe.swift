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

    package init(swiftF0Center16: Int? = nil) {
        self.swiftF0Center16 = swiftF0Center16
    }

    func begin(frames: Int) {
        confidence = [Float](repeating: 0, count: frames)
        phase = [0]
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
