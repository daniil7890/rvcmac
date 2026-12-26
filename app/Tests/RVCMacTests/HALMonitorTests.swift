import XCTest
@testable import RVCMacEngine

final class HALMonitorTests: XCTestCase {
    private func watch(period: Double = 512.0 / 44100, block: Int = 100) -> HALWatchdog {
        HALWatchdog(now: 0, inputPeriod: period, outputPeriod: period, blockMs: block, rate: 44100)
    }

    func testPrefillMuteAndSilentCallbacksStillAdvance() {
        var monitor = watch()
        for i in 1...40 {
            let count = UInt64(i)
            XCTAssertTrue(monitor.poll(now: Double(i) * 0.165, inputCount: count, outputCount: count,
                                       written: count * 7200, processed: count).isEmpty)
        }
    }

    func testMissingFirstOutputRequiresTwoObservationsAndRecovers() {
        var monitor = watch()
        func poll(_ t: Double, _ out: UInt64?) -> [HALWarning] {
            let tick = UInt64(t*100)
            return monitor.poll(now: t, inputCount: tick, outputCount: out, written: tick, processed: tick)
        }
        XCTAssertEqual(poll(1.05, nil), [])
        XCTAssertEqual(poll(1.15, nil), [.output])
        XCTAssertEqual(poll(1.4, nil), [])
        XCTAssertEqual(poll(1.5, 1), [])
        XCTAssertEqual(poll(1.8, 1), [])
        XCTAssertEqual(poll(2.51, 1), [.output])
    }

    func testLostInputDoesNotBlameWorkerOrTreatMissingSnapshotAsProgress() {
        var monitor = watch()
        func poll(_ t: Double, _ input: UInt64?) -> [HALWarning] {
            monitor.poll(now: t, inputCount: input, outputCount: UInt64(t*100), written: 5000, processed: 0)
        }
        XCTAssertEqual(poll(0.1, 1), [])
        XCTAssertEqual(poll(0.4, nil), [])
        XCTAssertEqual(poll(1.09, 1), [])
        XCTAssertEqual(poll(1.11, nil), [.input])
        XCTAssertEqual(poll(3, 1), [])
        XCTAssertEqual(poll(3.1, 2), [])
    }

    func testWorkerRequiresAvailableAudioAndHasBlockBudget() {
        var monitor = watch(block: 500)
        func poll(_ t: Double, _ frames: UInt64, _ done: UInt64 = 0) -> [HALWarning] {
            let tick = UInt64(t*100)
            return monitor.poll(now: t, inputCount: tick, outputCount: tick,
                                written: frames, processed: done)
        }
        XCTAssertEqual(poll(1, 100), [])
        XCTAssertEqual(poll(4, 22049), [])
        XCTAssertEqual(poll(4.1, 22050), [])
        XCTAssertEqual(poll(5.9, 50000), [])
        XCTAssertEqual(poll(6.1, 60000), [])
        XCTAssertEqual(poll(6.2, 62000), [.worker])
        XCTAssertEqual(poll(6.3, 70000), [])
        XCTAssertEqual(poll(6.4, 80000, 1), [])
        XCTAssertEqual(poll(9, 80200, 1), [])
    }

    func testLargeHardwareBuffersAndBriefDropout() {
        var monitor = watch(period: 0.2)
        func poll(_ t: Double, _ count: UInt64) -> [HALWarning] {
            monitor.poll(now: t, inputCount: count, outputCount: count, written: 0, processed: 0)
        }
        XCTAssertEqual(poll(0, 1), [])
        XCTAssertEqual(poll(1.2, 1), [])
        XCTAssertEqual(poll(1.5, 1), [])
        XCTAssertEqual(poll(1.55, 2), [])
        XCTAssertEqual(poll(3.2, 2), [])
        XCTAssertEqual(poll(3.3, 2), [.input, .output])
    }

    func testActualTimerUsesPrefillHeartbeatInsteadOfPlaybackClock() {
        let io = AudioIO()
        let monitor = HALMonitor()
        let warning = expectation(description: "input has not started")
        // A simulated empty prefill publishes callbacks without any playback anchor.
        let heartbeat = DispatchSource.makeTimerSource(queue: .global())
        heartbeat.setEventHandler { io.callbackClock.publish(position: 0, hostTime: 42) }
        heartbeat.schedule(deadline: .now(), repeating: .milliseconds(20))
        heartbeat.resume()
        defer { heartbeat.cancel() }
        monitor.observe(io, progress: AtomicInt(), blockMs: 100) { event in
            XCTAssertEqual(event, .input)
            warning.fulfill()
        }
        wait(for: [warning], timeout: 4)
        monitor.cancel()
        XCTAssertNil(io.outputClock.read())
        XCTAssertGreaterThan(io.callbackClock.read()?.publishes ?? 0, 1)
    }

    func testSlowOperationTimerReplacementAndCancellation() {
        let monitor = HALMonitor()
        let stale = expectation(description: "cancelled startup")
        stale.isInverted = true
        let warning = expectation(description: "stop timer runs independently")
        monitor.operation(.start, delay: .milliseconds(150)) { _ in stale.fulfill() }
        monitor.operation(.stop, delay: .milliseconds(10)) { stage in
            XCTAssertEqual(stage, .stop)
            XCTAssertFalse(Thread.isMainThread)
            warning.fulfill()
        }
        wait(for: [warning], timeout: 2)
        monitor.cancel()
        wait(for: [stale], timeout: 0.2)
    }
}
