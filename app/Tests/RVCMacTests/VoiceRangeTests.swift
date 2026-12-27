import SwiftUI
import XCTest
@testable import RVCMac
@testable import RVCMacEngine

final class VoiceRangeTests: XCTestCase {
    private func signal(rate: Int = 40000, hz: Double, level: Double = 0.1, phase: Double = 0) -> [Float] {
        (0..<(rate/10)).map { i in
            Float(level * sin(2 * Double.pi * hz * Double(i)/Double(rate) + phase))
        }
    }

    private func measure(_ audio: [Float], rate: Int = 40000, target: Int = 880) throws -> VoiceRange.Point {
        var meter = try VoiceRange.Meter(rate: rate, hz: target)
        for _ in 0..<10 { try meter.add(audio, frame: 4) }
        return meter.point
    }

    func testFundamentalAtSupportedRatesAndDifferentPhases() throws {
        for rate in [32000, 40000, 44100, 48000] {
            for hz in VoiceRange.frequencies {
                let x = signal(rate: rate, hz: Double(hz), phase: 1.43)
                let result = try measure(x, rate: rate, target: hz)
                XCTAssertEqual(result.active, 10)
                XCTAssertEqual(try XCTUnwrap(result.share), 1, accuracy: 0.001)
            }
        }
    }

    func testEnergyIsNotAnOctaveOrLoudnessEstimate() throws {
        let low = signal(hz: 440)
        let high = signal(hz: 880)
        let mixed = zip(low, high).map { $0 + 2*$1 + 0.2 }
        XCTAssertLessThan(try XCTUnwrap(measure(low).share), 0.001)
        XCTAssertEqual(try XCTUnwrap(measure(mixed).share), 0.8, accuracy: 0.001)
        XCTAssertEqual(try XCTUnwrap(measure(mixed.map { $0 * 0.1 }).share), 0.8, accuracy: 0.001)
    }

    func testInsufficientActiveWindowsAreNotZeroPercent() throws {
        let quiet = signal(hz: 880, level: 0.0001)
        let loud = signal(hz: 880)
        var meter = try VoiceRange.Meter(rate: 40000, hz: 880)
        for _ in 0..<9 { try meter.add(loud, frame: 4) }
        XCTAssertNil(meter.point.share)
        try meter.add(loud, frame: 4)
        for _ in 0..<10 { try meter.add(quiet, frame: 4) }
        XCTAssertNotNil(meter.point.share)
        try meter.add(quiet, frame: 4)
        XCTAssertEqual(meter.point.active, 10)
        XCTAssertEqual(meter.point.windows, 21)
        XCTAssertNil(meter.point.share)
    }

    func testInvalidRateIncompleteWindowAndNonFiniteAudioFail() throws {
        XCTAssertThrowsError(try VoiceRange.Meter(rate: 0, hz: 880))
        XCTAssertThrowsError(try VoiceRange.Meter(rate: 40000, hz: 20000))
        var meter = try VoiceRange.Meter(rate: 40000, hz: 880)
        var audio = signal(hz: 880)
        XCTAssertThrowsError(try meter.add(audio, frame: 2))
        XCTAssertThrowsError(try meter.add(audio, frame: 7))
        audio[1800] = .nan
        XCTAssertThrowsError(try meter.add(audio, frame: 4))
        XCTAssertEqual(meter.point.windows, 0)
    }

    func testAbsoluteGridIsUniqueAndKeepsFullWindows() {
        for (block, region) in [(5, 9), (8, 14), (10, 16), (15, 26), (25, 36)] {
            var cells: [Int] = []
            for b in 0..<40 {
                for i in VoiceRange.cells(block: b, frames: block, region: region) {
                    XCTAssertTrue(i >= 3 && i+3 < region)
                    cells.append((b+1)*block - region + i)
                }
            }
            XCTAssertEqual(Set(cells).count, cells.count)
            XCTAssertTrue(cells.allSatisfy { (30..<140).contains($0) })
            if region >= block + 6 { XCTAssertEqual(cells, Array(30..<140)) }
        }
    }

    func testRejectsBrokenGeometryAndHonorsCancellationBeforeLoading() {
        let voice = VoiceInfo(name: "", version: "v2", sr: 40000, embChannels: 768, embOutput: "phone",
                              interChannels: nil, upp: nil, configs: [:], index: nil)
        func attempt(skip: Int) throws {
            let config = LatencyConfig(key: "b100_e500_c50", blockMs: 100, extraMs: 500, crossfadeMs: 50,
                                       blockF: 10, extraF: 50, crossfadeF: 5, solaF: 1, F: 66, skip: skip,
                                       R: 16, flowHead: 26, decHead: 24, N: 10560, E: 32, synth: "",
                                       shared: "", pitchTracker: nil, phoneFrames: 66)
            _ = try VoiceRange.run(voice: voice, config: config, isCancelled: { true })
        }
        XCTAssertThrowsError(try attempt(skip: Int.max)) { XCTAssertTrue($0 is VoiceRange.Failure) }
        XCTAssertThrowsError(try attempt(skip: 50)) { XCTAssertTrue($0 is CancellationError) }
    }

    func testOnlyAggregatesInJSON() throws {
        let p = try measure(signal(hz: 880))
        let report = VoiceRange.Result(schema: 1, sampleRate: 40000, configuration: "b100_e500_c50", points: [p])
        let data = try JSONEncoder().encode(report)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(Set(json.keys), ["schema", "configuration", "sampleRate", "points"])
        XCTAssertEqual(try JSONDecoder().decode(VoiceRange.Result.self, from: data), report)
    }

    @MainActor
    func testResultViewRendersFiveRowsIncludingMissingData() async throws {
        let points = zip(VoiceRange.frequencies, [0.71, 0.91, 0.46, 0.06, nil] as [Double?]).map {
            VoiceRange.Point(hz: $0, active: $1 == nil ? 0 : 110, windows: 110, share: $1)
        }
        let view = RangeReadings(points: points).padding().frame(width: 680).background(Color.white)
        let image = try XCTUnwrap(ImageRenderer(content: view).cgImage)
        XCTAssertEqual(image.width, 680)
        XCTAssertGreaterThan(image.height, 120)
    }
}
