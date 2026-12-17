import Foundation
import os
import RVCMacEngine
import XCTest

final class TeardownGateTests: XCTestCase {
    func testWorkRunsOffTheCallerAndTheCompletionArrivesOnMain() {
        let gate = TeardownGate()
        let done = expectation(description: "completion")
        let ranOffMain = OSAllocatedUnfairLock(initialState: false)
        gate.run({
            ranOffMain.withLock { $0 = !Thread.isMainThread }
        }, onDone: {
            XCTAssertTrue(Thread.isMainThread)
            done.fulfill()
        })
        wait(for: [done], timeout: 2)
        XCTAssertTrue(ranOffMain.withLock { $0 })
        XCTAssertFalse(gate.isBusy)
    }

    func testIsBusyWhileTheTeardownRuns() {
        let gate = TeardownGate()
        let started = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        gate.run {
            started.signal()
            release.wait()
        }
        XCTAssertEqual(started.wait(timeout: .now() + 2), .success)
        XCTAssertTrue(gate.isBusy)
        release.signal()
        let done = expectation(description: "completion")
        gate.run({}, onDone: { done.fulfill() })
        wait(for: [done], timeout: 2)
        XCTAssertFalse(gate.isBusy)
    }

    func testAnAsyncCallDuringATeardownOnlyAddsItsCompletion() {
        let gate = TeardownGate()
        let started = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let runs = OSAllocatedUnfairLock(initialState: 0)
        gate.run {
            started.signal()
            release.wait()
            runs.withLock { $0 += 1 }
        }
        XCTAssertEqual(started.wait(timeout: .now() + 2), .success)
        let second = expectation(description: "second completion")
        gate.run({ runs.withLock { $0 += 1 } }, onDone: { second.fulfill() })
        release.signal()
        wait(for: [second], timeout: 2)
        XCTAssertEqual(runs.withLock { $0 }, 1)   // the work of the teardown in flight is not repeated
    }

    func testABlockingCallWaitsForTheTeardownInFlight() {
        let gate = TeardownGate()
        let started = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let runs = OSAllocatedUnfairLock(initialState: 0)
        gate.run {
            started.signal()
            release.wait()
            runs.withLock { $0 += 1 }
        }
        XCTAssertEqual(started.wait(timeout: .now() + 2), .success)
        let returned = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            gate.runAndWait { runs.withLock { $0 += 1 } }
            returned.signal()
        }
        XCTAssertEqual(returned.wait(timeout: .now() + .milliseconds(150)), .timedOut)   // still waiting
        release.signal()
        XCTAssertEqual(returned.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(runs.withLock { $0 }, 1)
    }

    func testABlockingCallRunsItsWorkOnTheCaller() {
        let gate = TeardownGate()
        let onCaller = OSAllocatedUnfairLock(initialState: false)
        gate.runAndWait { onCaller.withLock { $0 = Thread.isMainThread } }
        XCTAssertTrue(onCaller.withLock { $0 })
        XCTAssertFalse(gate.isBusy)
    }

    func testTheGateIsReusableAfterATeardown() {
        let gate = TeardownGate()
        for _ in 0..<3 {
            let done = expectation(description: "completion")
            gate.run({}, onDone: { done.fulfill() })
            wait(for: [done], timeout: 2)
            XCTAssertFalse(gate.isBusy)
        }
    }
}
