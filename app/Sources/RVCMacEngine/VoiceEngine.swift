import CoreAudio
import CoreML
import Foundation
import os
import RVCMacCore

/// What the UI shows while running. Distributions cover a recent window (last 64 blocks).
package struct EngineStats {
    package var processMs: Double = 0           // slowest block in the last report period
    package var blockMs: Double = 0
    package var inputDB: Float = -120
    package var gated = false
    package var stageP50 = [Double](repeating: 0, count: Stage.allCases.count)
    package var stageP95 = [Double](repeating: 0, count: Stage.allCases.count)
    package var pipeline = Distribution.empty
    package var endToEnd = Distribution.empty
    package var algorithmicMs: Double = 0
    package var deviceInputMs: Double = 0
    package var deviceOutputMs: Double = 0
    package var outputQueueMs: Double = 0
    package var counters = Report.Counters()
    package var overloads = 0
    package var inputBufferFrames = 0
    package var outputBufferFrames = 0
    package init() {}
}

/// Fixed-size ring of recent values for cheap rolling percentiles on the worker thread.
private struct RecentWindow {
    private var values: [Double]
    private var next = 0
    private(set) var count = 0
    init(size: Int) { values = [Double](repeating: 0, count: size) }
    mutating func add(_ v: Double) {
        guard v.isFinite else { return }
        values[next] = v
        next = (next + 1) % values.count
        count = min(count + 1, values.count)
    }
    var distribution: Distribution { Distribution.of(values[0..<count]) }
}

/// Live engine: Core Audio I/O + a worker thread that runs `VoicePipeline` block by block and measures it.
package final class VoiceEngine {
    package let io = AudioIO()
    private let modelLock = OSAllocatedUnfairLock()
    private var activeModel: LoadedVoice
    private var thread: Thread?
    private let session = WorkerSession()
    private let teardown = TeardownGate()
    private let halMonitor = HALMonitor()
    private let processedBlocks = AtomicInt(0)
    private static let halLog = Logger(subsystem: "RVCMac", category: "HAL")

    /// The timer can log a stalled synchronous HAL call even if main is blocked.
    /// Localization and UI delivery are deferred to the main queue.
    package var onWatchdog: ((String) -> Void)?
    private func reporter() -> (HALWarning) -> Void {
        let deliver = onWatchdog
        return { stage in
            Self.halLog.warning("Audio watchdog: \(String(describing: stage), privacy: .public)")
            DispatchQueue.main.async { deliver?(stage.message) }
        }
    }

    private func stopDevices() {
        halMonitor.operation(.stop, notify: reporter())
        io.stop()
        halMonitor.cancel()
    }
    package let releaser = ModelReleaser(label: "RVCMac.modelRelease")
    private let paramsLock = OSAllocatedUnfairLock(initialState: EngineParams())
    private let swapLock = OSAllocatedUnfairLock(uncheckedState: (ModelState, UInt64)?.none)

    private let recorderLock = OSAllocatedUnfairLock()
    private let recorder = BlockRecorder(capacity: 40_000)   // ~100 min at 150 ms blocks
    private let outputOverflow = AtomicInt(0)
    private let skipped16 = AtomicInt(0)
    private let modelSwitches = AtomicInt(0)
    private let droppedRows = AtomicInt(0)
    private let nanBlocks = AtomicInt(0)
    private let unresolvedLatency = AtomicInt(0)
    private let switchGen = AtomicInt(0)
    package private(set) var sessionStarted = Date()

    /// Worker thread callbacks; the receiver hops to the main actor itself.
    package var onStats: ((EngineStats) -> Void)?
    package var onError: ((String) -> Void)?
    package var onModelSwitched: ((String, Double) -> Void)?

    package init(model: LoadedVoice) {
        activeModel = model
    }

    deinit {
        // the engine can be released on any thread; keep model deallocation off it (B5)
        releaser.release(activeModel)
        if let prepared { releaser.release(prepared) }
        let pending = swapLock.withLockUnchecked { s -> ModelState? in
            let old = s?.0
            s = nil
            return old
        }
        if let pending { releaser.release(pending) }
    }

    package var params: EngineParams {
        get { paramsLock.withLock { $0 } }
        set { paramsLock.withLock { $0 = newValue } }
    }

    package var muted: Bool {
        get { io.muted.value != 0 }
        set { io.muted.value = newValue ? 1 : 0 }
    }

    package var currentModel: LoadedVoice { modelLock.withLockUnchecked { activeModel } }

    private var prepared: VoicePipeline?

    /// Builds the pipeline and runs a few inferences on silence before audio starts (call off the main thread).
    /// Without this the first, slow (cold Neural Engine) blocks let input pile up; the backlog then sits in the
    /// output queue as permanent extra latency. Returns the warm-up time in ms.
    @discardableResult
    package func prepare(outputRate: Double, blocks: Int = 3) throws -> Double {
        let t0 = HostTime.now()
        let pipeline = try VoicePipeline(model: currentModel, outRate: outputRate)
        var p = params
        p.gateDB = -200
        p.bypass = false
        do {
            try Warmup.run(blocks: blocks, block16: pipeline.block16,
                           process: { buf, times in _ = try pipeline.process(buf, params: p, times: &times) },
                           reset: { pipeline.reset() })
        } catch {
            releaser.release(pipeline)   // a failed warm-up must not deinit models on the caller (B5)
            throw error
        }
        let old = prepared
        prepared = pipeline
        if let old { releaser.release(old) }
        return HostTime.ms(from: t0, to: HostTime.now())
    }

    package func start(input: AudioDeviceID, output: AudioDeviceID,
                       inputUID: String? = nil, outputUID: String? = nil) throws {
        // io.start() resets the rings a worker of a teardown still in flight may write into (C2),
        // and waiting for that teardown here would block the caller for as long as it runs (C4)
        guard !teardown.isBusy else {
            throw NSError(domain: "RVCMac", code: 21,
                          userInfo: [NSLocalizedDescriptionKey: tr("Предыдущая сессия ещё останавливается")])
        }
        stop()
        halMonitor.operation(.start, notify: reporter())
        do {
            try io.start(input: input, output: output, inputUID: inputUID, outputUID: outputUID)
        } catch {
            // AudioIO rolled back any registrations it acquired.
            halMonitor.cancel()
            throw error
        }
        let pipeline: VoicePipeline
        do {
            if let p = prepared, p.outRate == io.outputRate, p.state.model === currentModel {
                pipeline = p
            } else {
                pipeline = try VoicePipeline(model: currentModel, outRate: io.outputRate)
            }
            let old = prepared
            prepared = nil
            // a mismatched warm-up pipeline must not deinit its models on main (B5)
            if let old, old !== pipeline { releaser.release(old) }
        } catch {
            stopDevices()
            throw error
        }
        io.outputPrefill.value = pipeline.blockOut / 2
        // Right after a block is written the queue holds that block plus the leftover of the previous ones.
        // Capping it at 1.5 blocks keeps up to half a block of leftover as margin for processing jitter,
        // while a standing backlog (start-up, a slow block) is dropped once instead of adding latency for
        // the rest of the session (was 3 blocks). Trims are counted in the diagnostics.
        io.outputMaxFill.value = pipeline.blockOut + pipeline.blockOut / 2
        recorderLock.withLockUnchecked { recorder.reset() }
        for c in [outputOverflow, skipped16, modelSwitches, droppedRows, nanBlocks, unresolvedLatency] { c.value = 0 }
        sessionStarted = Date()
        let worker = session.begin()
        let inRate = io.inputRate, outRate = io.outputRate
        let t = Thread { [weak self, releaser] in
            // a session that never runs must still signal, or stop() would wait forever
            guard let self else { releaser.release(pipeline); worker.done.signal(); return }
            self.loop(pipeline: pipeline, inRate: inRate, outRate: outRate, token: worker.token, done: worker.done)
        }
        t.qualityOfService = .userInteractive
        t.name = "RVCMac.inference"
        thread = t
        processedBlocks.value = 0
        halMonitor.observe(io, progress: processedBlocks, blockMs: pipeline.cfg.blockMs, notify: reporter())
        t.start()
    }

    /// Blocks the caller until the worker has exited and the device is stopped (C2). Tools, tests
    /// and start()'s defensive call use this; the UI must not — a hung inference or a dead device
    /// blocks it for seconds or forever (C4). See `stop(onStopped:)`.
    package func stop() {
        io.closeGate()
        session.end()
        thread = nil
        teardown.runAndWait {
            halMonitor.cancel()
            joinWorker()
            stopDevices()
        }
    }

    /// Ends the session and tears the device down off the caller; `onStopped` runs on the main queue
    /// once the worker has exited and the device is stopped, so a report built there sees every
    /// block. A slow exit is now reported to a UI that is free to receive it (C4/NOTE-1).
    package func stop(onStopped: @escaping () -> Void) {
        io.closeGate()
        session.end()
        thread = nil
        teardown.run({
            self.halMonitor.cancel()
            self.joinWorker()
            self.stopDevices()
        }, onDone: onStopped)
    }

    private func joinWorker() {
        // the worker finishes its current block (at most one inference) and exits; a slow exit is
        // reported, but the join still completes (C2)
        session.join { onError?(tr("Поток обработки не завершился за 3 с")) }
    }

    /// Prepares the new voice off the worker thread (call from a background task), then hands it over.
    /// The active voice keeps playing until the worker switches at the next block boundary.
    /// Returns the warm-up time in ms. A superseded concurrent switch drops its result.
    @discardableResult
    package func switchModel(to model: LoadedVoice) throws -> Double {
        guard model.config.key == currentModel.config.key else {
            throw NSError(domain: "RVCMac", code: 20, userInfo: [NSLocalizedDescriptionKey: tr("Переключение на лету требует одинаковых настроек задержки")])
        }
        let gen = switchGen.add(1)
        // a newer switch already superseded this one: skip the Core ML build entirely
        guard switchGen.value == gen else { return 0 }
        // B6: warm the new voice on silence before it reaches the worker, so the first block
        // after the swap is not cold. Off the worker; nothing is warmed or freed under modelLock.
        let pipeline = try VoicePipeline(model: model, outRate: io.outputRate)
        // early exit before the warm-up: superseded while the pipeline was being built
        guard switchGen.value == gen else {
            releaser.release(pipeline)
            return 0
        }
        var p = params
        p.gateDB = -200
        p.bypass = false
        let t0 = HostTime.now()
        do {
            try Warmup.run(blocks: 3, block16: pipeline.block16,
                           shouldContinue: { switchGen.value == gen },
                           process: { buf, times in _ = try pipeline.process(buf, params: p, times: &times) },
                           reset: { pipeline.reset() })
        } catch is CancellationError {
            releaser.release(pipeline)
            return 0
        } catch {
            releaser.release(pipeline)
            throw error
        }
        let warmMs = HostTime.ms(from: t0, to: HostTime.now())
        let state = pipeline.state
        var stale = false
        let overwritten = swapLock.withLockUnchecked { s -> ModelState? in
            // a newer switch supersedes this one: warm-up widened the completion-order window
            guard switchGen.value == gen else { stale = true; return nil }
            let old = s?.0
            s = (state, HostTime.now())
            return old
        }
        if stale {
            releaser.release(pipeline)
            return warmMs
        }
        if let overwritten { releaser.release(overwritten) }   // never deallocate under the lock (B5)
        releaser.release(pipeline)   // the warmed state lives on in swapLock; the shell goes to the background
        return warmMs
    }

    // MARK: - Session data

    package func sessionRows() -> [BlockRow] {
        // one flat copy under the lock; rows are materialized outside it so the worker
        // never waits for an export (B4)
        let snapshot = recorderLock.withLockUnchecked { recorder.snapshot() }
        return snapshot.rows()
    }

    package func counters(rows: [BlockRow]) -> Report.Counters {
        var c = Report.Counters()
        c.blocks = rows.count
        c.inferredBlocks = rows.filter { $0.flags.inferred }.count
        c.gatedBlocks = rows.filter { $0.flags.contains(.gated) }.count
        c.underrunEvents = io.underrunEvents.value
        c.underrunFrames = io.underrunFrames.value
        c.inputOverflowFrames = io.inputRing.dropped
        c.skippedInputMs = Double(skipped16.value) / 16
        c.outputTrimFrames = io.trimFrames.value
        c.trimEvents = io.trimEvents.value
        c.outputOverflowFrames = outputOverflow.value
        c.modelSwitches = modelSwitches.value
        c.droppedRows = droppedRows.value
        c.nanBlocks = nanBlocks.value
        c.unresolvedLatency = unresolvedLatency.value
        return c
    }

    // MARK: - Worker loop

    private struct Pending {
        var w0: UInt64
        var captureNs: Double
        var algorithmicMs: Double
        var id: Int
    }

    private func loop(pipeline: VoicePipeline, inRate: Double, outRate: Double, token: UInt64, done: DispatchSemaphore) {
        let block16 = pipeline.block16
        let input = InputAssembler(inputRate: inRate, block16: block16, skipped: skipped16)

        let cfg = pipeline.cfg
        let deviceMs = io.inputLatencyMs + io.outputLatencyMs
        var times = StageTimes()
        var pending: [Pending] = []
        pending.reserveCapacity(80)
        var latencyUpdates: [(id: Int, pipelineMs: Double, endToEndMs: Double)] = []
        latencyUpdates.reserveCapacity(80)
        defer {
            // the tail still in pending will never be resolved (the worker is exiting)
            unresolvedLatency.add(pending.count)
            // release the pipeline off the worker before signaling: the closure's captures
            // are freed after the signal, so join() alone would not cover them (B5)
            releaser.release(pipeline)
            done.signal()
        }
        var lastTrimEvents = io.trimEvents.value
        var recentStages = (0..<Stage.allCases.count).map { _ in RecentWindow(size: 64) }
        var recentPipeline = RecentWindow(size: 64)
        var recentE2E = RecentWindow(size: 64)
        var periodMax = 0.0
        var stats = EngineStats()
        stats.blockMs = Double(cfg.blockMs)
        stats.deviceInputMs = io.inputLatencyMs
        stats.deviceOutputMs = io.outputLatencyMs
        stats.inputBufferFrames = io.inputBufferFrames
        stats.outputBufferFrames = io.outputBufferFrames
        var lastReport = HostTime.now()
        var lastTotal = 0
        let startHost = HostTime.now()
        var switchRequestedAt: UInt64?

        func resolvePending() {
            // read the clock BEFORE the trim counter: a trim landing between the two reads
            // would leave a post-trim anchor for pre-trim pending entries (telemetry race)
            guard let playback = io.outputClock.playback() else { return }
            let clock = playback.anchor
            let trims = io.trimEvents.value
            let a: (position: UInt64, hostTime: UInt64)
            switch PendingResolve.decide(clock: clock, trims: trims, lastTrims: lastTrimEvents) {
            case .wait:
                return
            case .discard:
                // trimmed samples were never played, so their timing is unknown
                unresolvedLatency.add(pending.count)
                pending.removeAll(keepingCapacity: true)
                lastTrimEvents = trims
                return
            case .resolve(let position, let hostTime):
                a = (position, hostTime)
            }
            guard !pending.isEmpty else { return }
            let anchorNs = HostTime.ns(a.hostTime)
            latencyUpdates.removeAll(keepingCapacity: true)
            var expired = 0
            for e in pending {
                guard e.w0 < playback.end else { break }
                if e.w0 < playback.runStart {
                    expired += 1
                    continue
                }
                let playNs = LatencyMath.hostNs(of: Double(e.w0), anchorPosition: Double(a.position), anchorNs: anchorNs, rate: outRate)
                let pipelineMs = (playNs - e.captureNs) / 1e6
                let e2e = pipelineMs + e.algorithmicMs + deviceMs
                latencyUpdates.append((e.id, pipelineMs, e2e))
                recentPipeline.add(pipelineMs)
                recentE2E.add(e2e)
            }
            if expired > 0 { unresolvedLatency.add(expired) }
            pending.removeFirst(expired + latencyUpdates.count)
            if !latencyUpdates.isEmpty {
                // one acquisition per batch instead of one per row (B4); on contention
                // the whole batch is dropped (all-or-nothing) and counted
                let updates = latencyUpdates
                if recorderLock.withLockIfAvailable({ () -> Void in
                    for u in updates { recorder.setLatency(id: u.id, pipelineMs: u.pipelineMs, endToEndMs: u.endToEndMs) }
                }) == nil {
                    droppedRows.add(latencyUpdates.count)
                    // the batch left pending but the rows stay NaN: count them as unresolved
                    unresolvedLatency.add(latencyUpdates.count)
                }
            }
        }

        while session.isCurrent(token) {
            input.pull(from: io.inputRing)
            resolvePending()

            guard input.count >= block16 else {
                usleep(1000)
                continue
            }
            let swap = swapLock.withLockUnchecked { (s: inout (ModelState, UInt64)?) -> (ModelState, UInt64)? in
                let v = s
                s = nil
                return v
            }
            if let swap {
                // hand the old models to the background: deallocation must not run on the
                // worker or under modelLock (B5)
                let oldState = pipeline.state
                pipeline.replaceModel(swap.0)
                let oldModel = modelLock.withLockUnchecked { () -> LoadedVoice in
                    let old = activeModel
                    activeModel = swap.0.model
                    return old
                }
                releaser.release(oldState, oldModel)
                switchRequestedAt = swap.1
            }

            times.reset()
            times[.inputResample] = input.takeResampleMs()
            let p = params
            let result: (db: Float, flags: BlockFlags)
            do {
                result = try pipeline.process(input.block, params: p, times: &times)
            } catch {
                onError?(trf("Ошибка инференса: %@", "\(error.localizedDescription)"))
                session.end(token: token)
                break
            }
            if result.flags.contains(.nan) { nanBlocks.add(1) }
            let blockEnd16 = input.consumeBlock()

            let w0 = io.outputRing.writePosition
            // What the queue model predicts for this block: the ring level just before the write and
            // the output callback it lands on. The read position only moves inside a callback, so
            // the heartbeat's pair is the level the next callback starts from and the callback it
            // runs after — the same pair the model reads off the recorded grid. The publish count
            // says how many callbacks have run, which the timestamps cannot: a stalled device keeps
            // its grid and skips callbacks.
            let anchor = io.callbackClock.read()
            let queueLevelMs = anchor.map { Double(Int(w0) - Int($0.position)) / outRate * 1000 } ?? .nan
            let callbackAnchorMs = anchor.map { HostTime.ms(from: startHost, to: $0.hostTime) } ?? .nan
            let callbackCount = anchor.map { Double($0.publishes) } ?? .nan
            let count = pipeline.outCount
            let written = pipeline.out.withUnsafeBufferPointer { io.outputRing.write($0.baseAddress!, count: count) }
            if written < count { outputOverflow.add(count - written) }
            processedBlocks.add(1)

            // when was the block's last input sample captured?
            var captureNs = Double.nan
            if let a = io.inputClock.read() {
                let pos = LatencyMath.inputPosition(from16k: blockEnd16, inputRate: inRate) - 1
                captureNs = LatencyMath.hostNs(of: pos, anchorPosition: Double(a.position), anchorNs: HostTime.ns(a.hostTime), rate: inRate)
            }
            let algorithmic = result.flags.contains(.bypass)
                ? Double(cfg.blockMs)
                : LatencyMath.algorithmicMs(blockF: cfg.blockF, solaF: cfg.solaF, crossfadeF: cfg.crossfadeF,
                                            solaOffset: pipeline.lastOffset, outputRate: outRate)
            let tSec = HostTime.ms(from: startHost, to: HostTime.now()) / 1000
            let stages = times
            let id = recorderLock.withLockIfAvailable {
                recorder.append(run: 0, t: tSec, flags: result.flags, stages: stages, algorithmicMs: algorithmic,
                                solaOffset: pipeline.lastOffset, queueLevelMs: queueLevelMs,
                                callbackAnchorMs: callbackAnchorMs, callbackCount: callbackCount)
            }
            if let id {
                if captureNs.isFinite && written == count {
                    // Enforce the bound even if no callback ever publishes a clock.
                    if pending.count == 64 {
                        pending.removeFirst()
                        unresolvedLatency.add(1)
                    }
                    pending.append(Pending(w0: w0, captureNs: captureNs, algorithmicMs: algorithmic, id: id))
                } else {
                    // the row exists but will never enter pending: no clock yet, or a partial write
                    unresolvedLatency.add(1)
                }
            } else {
                droppedRows.add(1)   // the exporter holds the lock; skip the row, never wait (B4)
            }
            if let req = switchRequestedAt, result.flags.contains(.modelSwitch) {
                modelSwitches.add(1)
                let name = currentModel.voice.name
                onModelSwitched?(name, HostTime.ms(from: req, to: HostTime.now()))
                switchRequestedAt = nil
            }

            if result.flags.inferred {
                for s in Stage.allCases { recentStages[s.rawValue].add(times[s]) }
            }
            periodMax = max(periodMax, times[.total])
            stats.inputDB = result.db
            stats.gated = result.flags.contains(.gated)
            stats.algorithmicMs = algorithmic

            if HostTime.ms(from: lastReport, to: HostTime.now()) > 300 {
                stats.processMs = periodMax
                periodMax = 0
                for s in Stage.allCases {
                    let d = recentStages[s.rawValue].distribution
                    stats.stageP50[s.rawValue] = d.p50
                    stats.stageP95[s.rawValue] = d.p95
                }
                stats.pipeline = recentPipeline.distribution
                stats.endToEnd = recentE2E.distribution
                stats.outputQueueMs = Double(io.outputRing.available) / outRate * 1000
                if let total = recorderLock.withLockIfAvailable({ recorder.total }) { lastTotal = total }
                var c = Report.Counters()
                c.blocks = lastTotal
                c.underrunEvents = io.underrunEvents.value
                c.underrunFrames = io.underrunFrames.value
                c.inputOverflowFrames = io.inputRing.dropped
                c.skippedInputMs = Double(skipped16.value) / 16
                c.outputTrimFrames = io.trimFrames.value
                c.trimEvents = io.trimEvents.value
                c.outputOverflowFrames = outputOverflow.value
                c.modelSwitches = modelSwitches.value
                c.droppedRows = droppedRows.value
                c.nanBlocks = nanBlocks.value
                c.unresolvedLatency = unresolvedLatency.value
                stats.counters = c
                stats.overloads = io.overloads.value
                lastReport = HostTime.now()
                onStats?(stats)
            }
        }
    }
}
