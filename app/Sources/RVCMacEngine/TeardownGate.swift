import Foundation
import os

/// Serializes the blocking end of a session — the worker join and the HAL stop — so it can run off
/// the caller (C4). One teardown at a time: a blocking request waits for the one in flight instead
/// of repeating its work, an async request only adds its completion to it. Completions arrive on
/// the main queue, so the UI can build the session report there once the teardown is done.
package final class TeardownGate {
    private struct State {
        var inFlight = false
        var done: DispatchSemaphore?
        var completions: [() -> Void] = []
    }
    private let state = OSAllocatedUnfairLock(initialState: State())
    private let queue = DispatchQueue(label: "RVCMac.teardown", qos: .userInitiated)

    package init() {}

    /// Whether a teardown is running.
    package var isBusy: Bool { state.withLock { $0.inFlight } }

    /// Runs `work` on the gate's queue and returns at once. `onDone` runs on the main queue when the
    /// teardown is complete — including when this call joined a teardown already in flight, whose
    /// work is not repeated.
    package func run(_ work: @escaping () -> Void, onDone: (() -> Void)? = nil) {
        let start = state.withLock { s -> Bool in
            if let onDone { s.completions.append(onDone) }
            guard !s.inFlight else { return false }
            s.inFlight = true
            s.done = DispatchSemaphore(value: 0)
            return true
        }
        guard start else { return }
        queue.async {
            work()
            self.finish()
        }
    }

    /// Runs `work` on the caller and returns when it is done. A teardown already in flight is waited
    /// for instead: its work already covers this session.
    package func runAndWait(_ work: () -> Void) {
        let pending = state.withLock { s -> DispatchSemaphore? in
            if s.inFlight { return s.done }
            s.inFlight = true
            s.done = DispatchSemaphore(value: 0)
            return nil
        }
        if let pending { pending.wait(); return }
        work()
        finish()
    }

    private func finish() {
        let (completions, done) = state.withLock { s -> ([() -> Void], DispatchSemaphore?) in
            s.inFlight = false
            let c = s.completions
            s.completions = []
            let d = s.done
            s.done = nil
            return (c, d)
        }
        done?.signal()
        for c in completions { DispatchQueue.main.async(execute: c) }
    }
}
