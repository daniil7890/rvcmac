@testable import RVCMacEngine
import XCTest

final class F0ProbeTests: XCTestCase {
    func testFixedPitchRangeBeforeAndAfterShift() {
        for value: Double in [0, 64.9, 521, .infinity, .nan] {
            XCTAssertNil(F0Probe.validControlHz(value, pitch: 0))
        }
        XCTAssertEqual(F0Probe.validControlHz(65, pitch: 0), 65)
        XCTAssertEqual(F0Probe.validControlHz(520, pitch: 12), 520)
        XCTAssertNil(F0Probe.validControlHz(520, pitch: 13))
        XCTAssertNil(F0Probe.validControlHz(110, pitch: -12))
        XCTAssertNil(F0Probe.validControlHz(100, pitch: 25))
    }

    func testFixedPitchChangesWholeRequestButKeepsOriginalTracker() {
        var pitch: [Float] = [0, 110, 125, 0, 200]
        let normal = F0Probe()
        normal.applyControl(to: &pitch, ratio: 2)
        XCTAssertEqual(pitch, [0, 110, 125, 0, 200])
        let controlled = F0Probe(controlHz: 220)
        controlled.decodedHz = pitch
        controlled.applyControl(to: &pitch, ratio: 2)
        XCTAssertEqual(pitch, [Float](repeating: 440, count: 5))
        XCTAssertEqual(controlled.decodedHz, [0, 110, 125, 0, 200])
    }

    func testTransitionPatternsShareAnAbsoluteGridAcrossOverlappingWindows() {
        for mode: F0Probe.Pattern in [.step, .glide, .gap] {
            let probe = F0Probe(controlHz: 220, pattern: mode)
            func window() -> [Float] {
                var out = [Float](repeating: 0, count: 66)
                probe.begin(frames: 66, advance: 10)
                probe.applyControl(to: &out, ratio: 2)
                return out
            }
            let first = window(), second = window()
            XCTAssertEqual(Array(first.dropFirst(10)), Array(second.dropLast(10)))
            probe.resetTrace()
            XCTAssertEqual(window(), first)
        }
    }

    func testStepGlideAndGapLimits() {
        let step = F0Probe.Pattern.step, glide = F0Probe.Pattern.glide, gap = F0Probe.Pattern.gap
        XCTAssertEqual(step.multiplier(at: -1), 1.5)
        XCTAssertEqual(step.multiplier(at: 0), 1)
        XCTAssertEqual(step.multiplier(at: 22), 1)
        XCTAssertEqual(step.multiplier(at: 23), 1.5)
        XCTAssertEqual(gap.multiplier(at: 23), 0)
        XCTAssertEqual(gap.multiplier(at: 46), 1)
        XCTAssertEqual(glide.multiplier(at: 18), 1)
        XCTAssertEqual(glide.multiplier(at: 27), 1.5)
        for t in 19...26 {
            XCTAssertLessThan(glide.multiplier(at: t-1), glide.multiplier(at: t))
            XCTAssertEqual(glide.multiplier(at: t), glide.multiplier(at: t+46))
        }
    }

    func testPreShiftAndPreGateValuesSurviveBufferReuse() {
        let probe = F0Probe()
        probe.begin(frames: 2)
        var pitch: [Float] = [220, 0]
        probe.decodedHz = pitch
        pitch[0] *= 2
        var output: [Float] = [0.25, 0.5, 999]
        var bins: [Int32] = [120, 1]
        bins.withUnsafeBufferPointer {
            probe.capture(shifted: pitch, bins: $0.baseAddress!, segment: [0.3, 0.7, 0.8],
                          mixed: output, count: 2)
        }
        pitch[0] = 0
        bins[0] = 1
        output[1] = 0
        XCTAssertEqual(probe.decodedHz, [220, 0])
        XCTAssertEqual(probe.shiftedHz, [440, 0])
        XCTAssertEqual(probe.coarse, [120, 1])
        XCTAssertEqual(probe.mixed, [0.25, 0.5])
        XCTAssertEqual(probe.segment, [0.3, 0.7, 0.8])
    }

    func testPhaseCarryUsesBlockAdvanceAndIgnoresOverlapTail() {
        for carry in [false, true] {
            let probe = F0Probe(carryNSFPhase: carry)
            probe.begin(frames: 8, advance: 2)
            XCTAssertEqual(probe.phase, [0])
            probe.phase += [0.2, 0.45, 0.6, 0.9]
            probe.begin(frames: 8, advance: 2)
            XCTAssertEqual(probe.phase, [carry ? 0.45 : 0])
            probe.begin(frames: 8, advance: 2)
            XCTAssertEqual(probe.phase, [0])
        }
    }

    func testNewBlockInvalidatesPreviousMixAndStartsNewPhaseTrace() {
        let probe = F0Probe()
        probe.begin(frames: 3)
        probe.phase.append(0.75)
        probe.confidence[0] = 1
        probe.mixed = [1]
        probe.begin(frames: 2)
        XCTAssertEqual(probe.phase, [0])
        XCTAssertEqual(probe.confidence, [0, 0])
        XCTAssertTrue(probe.mixed.isEmpty)
    }
}
