@testable import RVCMacEngine
import XCTest

final class F0ProbeTests: XCTestCase {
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
