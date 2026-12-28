import XCTest
@testable import RVCMacEngine
import RVCMacCore

final class PitchTrackerTests: XCTestCase {
    private let sha = "6385e8c2ebc3872e82c9ff5946228de44cd3be77a750ea53698b7dbfe94b0a22"

    private func metadata(n: Int = 1280, hop: Int = 256) -> SwiftF0Metadata {
        SwiftF0Metadata(kind: "swiftf0", weightsSha256: sha, version: 1, n: n, frames: n/256,
                        hop: hop, center16: -272, threshold: 0.5)
    }

    private func decode(_ pitch: [Float], confidence: [Float], audio: [Float]? = nil,
                        hop: Int = 256, probe: F0Probe? = nil) throws -> [Float] {
        var c = confidence
        let input = audio ?? [Float](repeating: 0.2, count: 1280)
        var out = [Float](repeating: .nan, count: input.count/160)
        probe?.begin(frames: out.count)
        try SwiftF0Decoder.decode(audio: input, pitch: pitch, confidence: &c,
                                  output: &out, meta: metadata(n: input.count, hop: hop), probe: probe)
        return out
    }

    func testLegacyFCPEAndUnknownTracker() throws {
        let data = Data(#"{"frames":9,"out_dims":360,"f0_min":32.7,"f0_max":1975.5,"threshold":0.006}"#.utf8)
        let model = try PitchMetadata.read(data, tracker: .fcpe, samples: 1280, frames: 8)
        XCTAssertEqual(model.threshold, 0.006)
        XCTAssertNil(PitchTracker(rawValue: "new"))
        let wrong = Data(#"{"kind":"swiftf0","frames":9,"out_dims":95,"f0_min":46,"f0_max":2093,"threshold":0.5}"#.utf8)
        XCTAssertThrowsError(try PitchMetadata.read(wrong, tracker: .fcpe, samples: 1280, frames: 8))
        XCTAssertThrowsError(try PitchMetadata.read(data, tracker: .fcpe, samples: 1600, frames: 8))
    }

    func testNonIntegralHopCountClampsFinalFrame() throws {
        let input = [Float](repeating: 0.1, count: 10560)
        let out = try decode([Float](repeating: 220, count: 41),
                             confidence: [Float](repeating: 0.9, count: 41), audio: input)
        XCTAssertEqual(out.count, 66)
        XCTAssertTrue(out.allSatisfy { abs($0 - 220) < 0.001 })
    }

    func testPitchUsesLogFrequencyAndAbsoluteSamplePosition() throws {
        let out = try decode([100, 200, 400, 800, 1600], confidence: [1, 1, 1, 1, 1])
        for i in out.indices {
            let expected = 100 * exp2f(max(0, Float(160*i - 272)/256))
            XCTAssertEqual(out[i], expected, accuracy: 0.002)
        }
    }

    func testSilenceAndNearestNeighbourVoicing() throws {
        let pitch: [Float] = [100, 150, 200, 210, 230]
        let conf: [Float] = [0.5, 0, 0.9, 0.9, 0.9]
        let out = try decode(pitch, confidence: conf)
        XCTAssertEqual(out[2], 100)  // 48 samples after the first frame
        XCTAssertEqual(out[3], 0)    // 48 samples before an unvoiced frame
        XCTAssertEqual(out[4], 0)
        XCTAssertEqual(out[5], 200, accuracy: 1)
        let silent = try decode(pitch, confidence: conf, audio: [Float](repeating: 0, count: 1280))
        XCTAssertTrue(silent.allSatisfy { $0 == 0 })
    }

    func testTraceThresholdValidation() {
        for x: Double in [0, -0.1, 1.nextUp, .nan, .infinity, -.infinity, .leastNonzeroMagnitude] {
            XCTAssertNil(F0Probe.validThreshold(x))
        }
        XCTAssertEqual(F0Probe.validThreshold(0.2), 0.2)
        XCTAssertEqual(F0Probe.validThreshold(1), 1)
    }

    func testTraceThresholdIsInclusiveAndPreservesSilenceGuard() throws {
        let probe = F0Probe(swiftF0Threshold: 0.2)
        let pitch = [Float](repeating: 220, count: 5)
        for level: Float in [0, 0.1] {
            probe.begin(frames: 8)
            var confidence: [Float] = [0.2, 0.19, 0.3, 0.3, 0.3]
            var out = [Float](repeating: .nan, count: 8)
            try SwiftF0Decoder.decode(audio: [Float](repeating: level, count: 1280),
                                      pitch: pitch, confidence: &confidence, output: &out,
                                      meta: metadata(), probe: probe)
            XCTAssertEqual(out[0], level == 0 ? 0 : 220, accuracy: 0.001)
            XCTAssertEqual(out[3], 0)
            XCTAssertEqual(probe.confidence[3], level == 0 ? 0 : 0.19)
            if level == 0 { XCTAssertTrue(out.allSatisfy { $0 == 0 }) }
        }
        let normal = try decode(pitch, confidence: [0.2, 0.19, 0.3, 0.3, 0.3])
        XCTAssertTrue(normal.allSatisfy { $0 == 0 })
    }

    func testHoldNeedsOnsetAndReleasesBelowThreshold() throws {
        let probe = F0Probe(swiftF0HoldThreshold: 0.2)
        let out = try decode([100, 200, 400, 800, 900],
                             confidence: [0.4, 0.5, 0.2, 0.19, 0.4], probe: probe)
        // Nearest native frames are 0, 0, 0, 1, 1, 2, 3, 3.
        XCTAssertEqual(out.map { $0 > 0 }, [false, false, false, true, true, true, false, false])
        XCTAssertEqual(out[3], 200)  // rejected left neighbour
        XCTAssertEqual(out[4], 200 * exp2f(112.0 / 256), accuracy: 0.002)
        XCTAssertEqual(out[5], 400)  // rejected right neighbour
        XCTAssertEqual(probe.confidence, [0.4, 0.4, 0.4, 0.5, 0.5, 0.2, 0.19, 0.19])
    }

    func testHoldResetsAtSilenceAndReplaysEachOverlappingWindow() throws {
        let probe = F0Probe(swiftF0Threshold: 0.35, swiftF0HoldThreshold: 0.2)
        let pitch = [Float](repeating: 220, count: 5)
        let conf: [Float] = [0.35, 0.3, 0.3, 0.3, 0.3]
        XCTAssertTrue(try decode(pitch, confidence: conf, probe: probe).allSatisfy { $0 > 0 })
        let weak = try decode(pitch, confidence: [Float](repeating: 0.3, count: 5), probe: probe)
        XCTAssertTrue(weak.allSatisfy { $0 == 0 })
        var samples = [Float](repeating: 0.1, count: 1280)
        for i in 256..<512 { samples[i] = 0 }
        let out = try decode(pitch, confidence: conf, audio: samples, probe: probe)
        XCTAssertTrue(out.prefix(3).allSatisfy { $0 > 0 })
        XCTAssertTrue(out.dropFirst(3).allSatisfy { $0 == 0 })
    }

    func testEqualThresholdsMatchSingleThresholdAndInvalidHoldFails() throws {
        let pitch: [Float] = [220, 200, 300, 210, 230]
        let conf: [Float] = [0.5, 0.7, 0.49, 0.5, 0]
        let original = try decode(pitch, confidence: conf)
        XCTAssertEqual(try decode(pitch, confidence: conf, probe: F0Probe(swiftF0HoldThreshold: 0.5)), original)
        for value: Float in [0, -0.1, .nan, .infinity, Float(0.5).nextUp] {
            XCTAssertThrowsError(try decode(pitch, confidence: conf, probe: F0Probe(swiftF0HoldThreshold: value)))
        }
    }

    private func tone(_ hz: Double, level: Double = 0.1, dc: Double = 0) -> [Float] {
        (0..<1280).map { Float(dc + level * sin(2 * Double.pi * hz * Double($0) / 16000)) }
    }

    func testPeriodicEvidenceUsesCompleteCenteredWindowAndRejectsDC() {
        let signal = tone(250, dc: 0.2)
        for t in [320, 512, 960] {
            XCTAssertTrue(SwiftF0Decoder.periodic(signal, center: t, pitch: 250))
        }
        for t in [319, 961] {
            XCTAssertFalse(SwiftF0Decoder.periodic(signal, center: t, pitch: 250))
        }
        for hz: Float in [0, .nan, .infinity, 65, 125, 500, 1047] {
            XCTAssertFalse(SwiftF0Decoder.periodic(signal, center: 512, pitch: hz))
        }
        for x in [tone(250, level: 0.0001, dc: 0.2), tone(0, dc: 0.2)] {
            XCTAssertFalse(SwiftF0Decoder.periodic(x, center: 512, pitch: 250))
        }
    }

    func testRecoveryDoesNotReinterpolateAnyAcceptedFrame() throws {
        let signal = tone(250), pitch: [Float] = [190, 210, 250, 270, 280]
        let scores: [Float] = [1, 0.5, 0.2, 0.9, 0.9]
        let base = try decode(pitch, confidence: scores, audio: signal)
        let probe = F0Probe(periodicRecovery: .on)
        let recovered = try decode(pitch, confidence: scores, audio: signal, probe: probe)
        XCTAssertEqual(base[5], 0)
        XCTAssertEqual(recovered[5], 250)
        XCTAssertEqual(probe.confidence[5], 0.2)
        for i in base.indices where i != 5 {
            XCTAssertEqual(base[i], recovered[i])
        }
    }

    func testRecoveryCannotCreatePitchFromSilenceWeakScoresOrWrongPeriod() throws {
        let pitch = [Float](repeating: 250, count: 5)
        for (samples, score) in [(tone(0), Float(0.35)), (tone(250), Float(0.2).nextDown),
                                 (tone(500), 0.4), (tone(125), 0.4)] {
            let weak = try decode(pitch, confidence: [Float](repeating: score, count: 5),
                                  audio: samples, probe: F0Probe(periodicRecovery: .on))
            XCTAssertTrue(weak.allSatisfy { $0 == 0 })
        }
    }

    private func supported(_ mode: F0Probe.Recovery, _ scores: [Float], _ pitch: [Float]) -> [Int] {
        let mask = SwiftF0Decoder.supported(scores.map { $0 >= 0.2 && $0 < 0.5 },
                                           pitch: pitch, confidence: scores, threshold: 0.5, mode: mode)
        return mask.indices.filter { mask[$0] }
    }

    func testAdjacentUsesOnlyOriginalAnchorsAndChecksPitch() {
        let scores: [Float] = [0.5, 0.2, 0.3, 0.4, 0.8]
        XCTAssertEqual(supported(.adjacent, scores, [220, 220, 220, 220, 220]), [1, 3])
        // 239 Hz is 143.4 cents above 220 Hz, 240 Hz is just over 150 cents.
        XCTAssertEqual(supported(.adjacent, scores, [440, 220, 220, 220, 239]), [3])
        XCTAssertTrue(supported(.adjacent, scores, [440, 220, 220, 220, 240]).isEmpty)
        XCTAssertTrue(supported(.adjacent, [0.4, 0.4, 0.4], [220, 220, 220]).isEmpty)
    }

    func testSustainCannotAnticipateAnOnsetOrExtendItself() {
        let scores: [Float] = [0.3, 0.5, 0.3, 0.3, 0.9]
        XCTAssertEqual(supported(.adjacent, scores, [220, 220, 220, 220, 220]), [0, 2, 3])
        XCTAssertEqual(supported(.sustain, scores, [220, 220, 220, 220, 220]), [2])
        XCTAssertTrue(supported(.sustain, scores, [220, 440, 220, 220, 220]).isEmpty)
    }

    func testInteriorRequiresCompleteShortGapAndStablePitch() {
        XCTAssertEqual(supported(.interior, [0.5, 0.2, 1], [220, 230, 225]), [1])
        XCTAssertEqual(supported(.interior, [1, 0.4, 0.3, 0.5], [220, 222, 230, 220]), [1, 2])
        XCTAssertTrue(supported(.interior, [1, 0.4, 0.3, 1], [210, 220, 221, 240]).isEmpty)
        XCTAssertTrue(supported(.interior, [1, 0.3, 0.3, 0.3, 1], [220, 220, 220, 220, 220]).isEmpty)
        XCTAssertTrue(supported(.interior, [0.3, 0.5, 0.3], [220, 220, 220]).isEmpty)
        XCTAssertTrue(supported(.interior, [1, 0.3, 0, 0.3, 1], [220, 220, 220, 220, 220]).isEmpty)
    }

    func testSupportModesOnlyRestorePeriodicCellsAndPreserveInterpolation() throws {
        let pitch: [Float] = [210, 240, 250, 258, 260]
        for right: Float in [0, 0.8] {
            let scores: [Float] = [0.8, 0.9, 0.3, right, 1]
            let audio = tone(250)
            let base = try decode(pitch, confidence: scores, audio: audio)
            for mode in [F0Probe.Recovery.adjacent, .interior, .sustain] {
                let probe = F0Probe(periodicRecovery: mode)
                let out = try decode(pitch, confidence: scores, audio: audio, probe: probe)
                XCTAssertEqual(out[5], mode != .interior || right > 0 ? 250 : 0)
                for i in base.indices where i != 5 { XCTAssertEqual(out[i], base[i]) }
                XCTAssertEqual(probe.confidence[5], 0.3)
                let wrong = try decode(pitch, confidence: scores, audio: tone(500), probe: probe)
                XCTAssertEqual(wrong[5], 0)
            }
        }
    }

    func testRecoveryRejectsOtherExperiments() {
        let probes = [
            F0Probe(swiftF0Center16: -368, periodicRecovery: .on),
            F0Probe(swiftF0Threshold: 0.2, periodicRecovery: .on),
            F0Probe(swiftF0HoldThreshold: 0.2, periodicRecovery: .on),
            F0Probe(periodicRecovery: .on, carryNSFPhase: true),
            F0Probe(periodicRecovery: .on, controlHz: 220)
        ]
        for probe in probes {
            XCTAssertThrowsError(try decode([220, 220, 220, 220, 220], confidence: [1, 1, 1, 1, 1], probe: probe))
        }
    }

    func testInvalidDataCannotReachLogarithm() {
        let ok: [Float] = [1, 1, 1, 1, 1]
        for x: Float in [0, -1, .nan, .infinity] {
            XCTAssertThrowsError(try decode([x, 1, 1, 1, 1], confidence: ok))
        }
        XCTAssertThrowsError(try decode(ok, confidence: [1, 1, .nan, 1, 1]))
        XCTAssertThrowsError(try decode(ok, confidence: [], hop: 0))
        XCTAssertThrowsError(try decode(ok, confidence: [1]))
        XCTAssertThrowsError(try decode([], confidence: ok))
    }
}
