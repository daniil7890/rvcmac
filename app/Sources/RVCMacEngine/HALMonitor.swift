import Foundation
import RVCMacCore

/// Observation only. Neither timeouts nor late callbacks own the HAL resources.
enum HALWarning: Equatable {
    case start, stop, input, output, worker

    var message: String {
        switch self {
        case .start: return tr("Запуск аудио длится более 3 с")
        case .stop: return tr("Остановка Core Audio длится более 3 с")
        case .input: return tr("Нет новых вызовов аудиовхода")
        case .output: return tr("Нет новых вызовов аудиовыхода")
        case .worker: return tr("Вход активен, обработка блоков не продвигается")
        }
    }
}

/// All times are monotonic seconds. A failed clock snapshot does not imply progress.
struct HALWatchdog {
    private struct Pulse {
        var changed: Double
        var last: UInt64 = 0
        var suspected = false
        var warned = false

        mutating func check(_ count: UInt64?, now: Double, interval: Double) -> Bool {
            if let count, count != last {
                self = Pulse(changed: now, last: count)
                return false
            }
            let elapsed = now - changed
            let confirm = suspected && !warned && elapsed >= max(1, interval)
            if elapsed >= interval { suspected = true }
            if confirm { warned = true }
            return confirm
        }
    }

    private let inputInterval, outputInterval, workerInterval: Double
    private let blockFrames: Double
    private var input, output, worker: Pulse
    private var baseline: UInt64 = 0
    private var waitingForWorker = false

    init(now: Double, inputPeriod: Double, outputPeriod: Double, blockMs: Int, rate: Double) {
        inputInterval = max(0.25, 8 * inputPeriod)
        outputInterval = max(0.25, 8 * outputPeriod)
        workerInterval = max(0.25, 4 * Double(blockMs) / 1000)
        blockFrames = ceil(rate * Double(blockMs) / 1000)
        input = Pulse(changed: now)
        output = Pulse(changed: now)
        worker = Pulse(changed: now)
    }

    mutating func poll(now: Double, inputCount: UInt64?, outputCount: UInt64?,
                       written: UInt64, processed: UInt64) -> [HALWarning] {
        var warnings: [HALWarning] = []
        if input.check(inputCount, now: now, interval: inputInterval) { warnings.append(.input) }
        if output.check(outputCount, now: now, interval: outputInterval) { warnings.append(.output) }
        // Do not blame the worker for a missing input callback, a short buffer
        // or initial priming. Require a block's worth of new input since progress.
        if processed != worker.last || input.suspected || input.last == 0 {
            baseline = written
            waitingForWorker = false
            worker = Pulse(changed: now, last: processed)
        } else if written >= baseline && Double(written - baseline) >= blockFrames {
            if !waitingForWorker {
                waitingForWorker = true
                worker.changed = now
            } else if worker.check(processed, now: now, interval: workerInterval) {
                warnings.append(.worker)
            }
        }
        return warnings
    }
}

/// The queue never waits for the UI, worker or teardown. Control calls serialize
/// timer replacement with snapshots so no reader survives the next clock reset.
final class HALMonitor {
    private let queue = DispatchQueue(label: "RVCMac.HALMonitor", qos: .utility)
    private var timer: DispatchSourceTimer?
    private static var now: Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    deinit { timer?.cancel() }

    func cancel() {
        queue.sync {
            timer?.cancel()
            timer = nil
        }
    }

    private func arm(delay: DispatchTimeInterval, repeatEvery: DispatchTimeInterval,
                     tick: @escaping () -> Void) {
        queue.sync {
            timer?.cancel()
            let source = DispatchSource.makeTimerSource(queue: queue)
            source.setEventHandler(handler: tick)
            source.schedule(deadline: .now() + delay, repeating: repeatEvery, leeway: .milliseconds(20))
            timer = source
            source.resume()
        }
    }

    func operation(_ stage: HALWarning, delay: DispatchTimeInterval = .seconds(3),
                   notify: @escaping (HALWarning) -> Void) {
        arm(delay: delay, repeatEvery: .never) { notify(stage) }
    }

    func observe(_ io: AudioIO, progress: AtomicInt, blockMs: Int,
                 notify: @escaping (HALWarning) -> Void) {
        var state = HALWatchdog(now: Self.now,
                                inputPeriod: Double(io.inputBufferFrames) / io.inputRate,
                                outputPeriod: Double(io.outputBufferFrames) / io.outputRate,
                                blockMs: blockMs, rate: io.inputRate)
        let input = io.inputClock, output = io.callbackClock, ring = io.inputRing
        arm(delay: .milliseconds(100), repeatEvery: .milliseconds(100)) {
            let events = state.poll(now: Self.now, inputCount: input.read()?.publishes,
                                    outputCount: output.read()?.publishes, written: ring.writePosition,
                                    processed: UInt64(truncatingIfNeeded: progress.value))
            for event in events { notify(event) }
        }
    }
}
