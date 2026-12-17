import Foundation

/// Virtual-time model of the live queues, driven by measured block times.
/// It applies the same rules as the engine (prefill, output queue limit, trim in the output callback),
/// but its results are calculated, not measured: real end-to-end latency only comes from a live session.
public enum QueueModel {
    /// Active queue-level control: hold the queue near `target` instead of letting its phase
    /// ratchet up after underruns. When the level exceeds target + band, trim down to target;
    /// the next trim fires only after the level climbs the band again (hysteresis).
    /// Replaces the maxFill rule while enabled, including the first callback after a re-prefill,
    /// so a catch-up overshoot is trimmed immediately instead of becoming the new phase.
    /// At RTF ≈ 1 there is no sustained catch-up, the level never reaches target + band and trim
    /// stays off (for the recommended target); the controller only regulates when the worker runs ahead (RTF < 1).
    public struct Controller: Sendable {
        /// Post-trim queue level in frames. Recommended `blockOut + prefill`: the newest block's
        /// first sample then sits ~prefill ahead of the read head (outputQueue ≈ prefill). Must stay
        /// above `blockOut + outputBufferFrames`, or the queue drains below one buffer between writes.
        public var target: Int
        public var band: Int     // hysteresis above target, frames
        public init(target: Int, band: Int) {
            precondition(target > 0 && band >= 0, "Controller target must be positive and band non-negative")
            self.target = target; self.band = band
        }
    }

    public struct Config: Sendable {
        public var blockMs: Double
        public var inputRate: Double
        public var inputBufferFrames: Int
        public var outputRate: Double
        public var outputBufferFrames: Int
        public var blockOut: Int
        public var prefill: Int
        public var maxFill: Int
        public var controller: Controller?
        /// Phase of the output callback grid relative to the first block, ms. The synthetic path
        /// starts at 0; a replay is sensitive to it, so `replay` can sweep it over one buffer.
        public var callbackPhaseMs: Double

        public init(blockMs: Double, inputRate: Double, inputBufferFrames: Int, outputRate: Double, outputBufferFrames: Int,
                    blockOut: Int, prefill: Int, maxFill: Int, controller: Controller? = nil, callbackPhaseMs: Double = 0) {
            self.blockMs = blockMs; self.inputRate = inputRate; self.inputBufferFrames = inputBufferFrames
            self.outputRate = outputRate; self.outputBufferFrames = outputBufferFrames
            self.blockOut = blockOut; self.prefill = prefill; self.maxFill = maxFill
            self.controller = controller; self.callbackPhaseMs = callbackPhaseMs
        }
    }

    /// A recorded session, replayed through the model instead of a synthetic block grid.
    /// `finishedMs` is when block i became readable for the output (the live row's t_sec: it is
    /// appended right after the block is written), `processingMs` its block_total. The block's
    /// last input sample is taken as finished - processing; the live capture timestamp is earlier
    /// than that by the input wait and the worker's poll delay, so the replay reads the pipeline
    /// low by up to one input buffer.
    public struct Replay: Sendable {
        public var processingMs: [Double]
        public var finishedMs: [Double]
        /// Host time (ms, same base as `finishedMs`) of the last output callback that completed
        /// before each block's write, as the live telemetry recorded it. A recording knows where the
        /// device's callbacks fell against the writes, which the block times alone do not, so the
        /// replay runs on that grid and its level is comparable block by block. nil: the model
        /// builds an ideal grid from `callbackPhaseMs` and the level is only as good as that phase.
        public var callbackAnchorsMs: [Double]?
        /// How many output callbacks had completed at each block's write, the anchor's callback
        /// included. The gap between two anchors says how many buffers the device's clock advanced,
        /// not how many callbacks ran: a device that stalls at start-up keeps its timestamp grid and
        /// skips callbacks, and a replay that fills the gap from the timestamps reads the ring down
        /// by callbacks that never happened. With counts the grid is measured, not inferred.
        public var callbackCounts: [Int]?
        public init(processingMs: [Double], finishedMs: [Double], callbackAnchorsMs: [Double]? = nil,
                    callbackCounts: [Int]? = nil) {
            precondition(processingMs.count == finishedMs.count, "Replay needs one finish time per block")
            precondition(callbackAnchorsMs.map { $0.count == processingMs.count } ?? true,
                         "Replay needs one callback anchor per block")
            precondition(callbackCounts.map { $0.count == processingMs.count } ?? true,
                         "Replay needs one callback count per block")
            self.processingMs = processingMs; self.finishedMs = finishedMs
            self.callbackAnchorsMs = callbackAnchorsMs; self.callbackCounts = callbackCounts
        }
    }

    public struct Block: Sendable {
        public var inputWaitMs: Double    // block available -> worker starts it
        public var outputQueueMs: Double  // block written -> its first sample plays (NaN if trimmed or never played)
        public var pipelineMs: Double     // capture of the last sample -> playback of the first output sample (NaN likewise)
        /// Level of the output queue just before the block was written, in ms. The read position
        /// only moves inside a callback, so this is the level at the top of the callback that
        /// applies the write — the quantity the live telemetry samples as `queue_level_ms`.
        public var queueLevelMs: Double
    }

    public struct QueueSample: Sendable {
        public var tMs: Double
        public var queueMs: Double
    }

    public struct Result: Sendable {
        public var blocks: [Block]
        /// End-of-stream drain (all blocks written) is excluded from the underrun counters.
        public var underrunEvents = 0
        public var underrunFrames = 0
        public var trimEvents = 0
        public var trimFrames = 0
        /// Queue level at every output callback, including the silent prefill waits.
        public var queueTrace: [QueueSample] = []
    }

    public static func run(processingMs: [Double], config c: Config) -> Result {
        let n = processingMs.count
        var capture = [Double](repeating: 0, count: n)
        var finished = [Double](repeating: 0, count: n)

        // Worker: a block can start once the input callback holding its last sample has run.
        let inBufMs = Double(c.inputBufferFrames) / c.inputRate * 1000
        var previousEnd = 0.0
        var inputWait = [Double](repeating: 0, count: n)
        for b in 0..<n {
            capture[b] = Double(b + 1) * c.blockMs
            let available = (capture[b] / inBufMs).rounded(.up) * inBufMs
            let start = max(available, previousEnd)
            inputWait[b] = start - available
            previousEnd = start + processingMs[b]
            finished[b] = previousEnd
        }
        return simulate(processingMs: processingMs, capture: capture, finished: finished, inputWait: inputWait,
                        anchors: nil, counts: nil, config: c)
    }

    /// Replays recorded block times through the same output rules (prefill, trim, underrun).
    /// Results are only as good as the calibration gate: check `Calibration.evaluate` first.
    public static func replay(_ r: Replay, config c: Config) -> Result {
        let n = r.processingMs.count
        var capture = [Double](repeating: 0, count: n)
        for b in 0..<n { capture[b] = r.finishedMs[b] - r.processingMs[b] }
        return simulate(processingMs: r.processingMs, capture: capture, finished: r.finishedMs,
                        inputWait: [Double](repeating: .nan, count: n), anchors: r.callbackAnchorsMs,
                        counts: r.callbackCounts, config: c)
    }

    /// One output callback of a replay: when it runs and how many blocks have been written by then.
    private struct Callback {
        var tMs: Double
        var written: Int
    }

    /// The callback grid a recording pins down. Block b is written between its anchor and the next
    /// callback, so the callback that applies it runs one buffer after the anchor, and the
    /// callbacks in between keep the same spacing. Two blocks written between the same pair of
    /// callbacks share one. A write that lands while the next callback is still running is applied
    /// one callback later in reality; the telemetry paired the level with the anchor, so the replay
    /// applies it one callback earlier. The buffer period is the nominal one: a drift between the
    /// input and output clocks shows up as a fractional step, which the rounding absorbs into the count.
    ///
    /// With `counts` the number of callbacks in a window is measured instead of inferred from the
    /// gap. They are placed on the device's lattice ending at the anchor, which is where they fall
    /// when a device stalls and then resumes; the level only needs how many ran, not when. A device
    /// that runs more callbacks than the gap holds (a catch-up burst) would put them before the
    /// previous callback, so they are kept one buffer apart at least.
    private static func recordedGrid(_ anchors: [Double], counts: [Int]?, bufMs: Double) -> [Callback] {
        var out: [Callback] = []
        var prev = anchors[0] + bufMs
        out.append(Callback(tMs: prev, written: 1))
        for b in 1..<anchors.count {
            let apply = anchors[b] + bufMs
            if let counts {
                // callbacks between the previous block's anchor and this one's, this anchor included;
                // the first of them is the previous block's applying callback, already in `out`
                let ran = max(0, counts[b] - counts[b - 1])
                if ran == 0 { out[out.count - 1].written = b + 1; continue }   // same callback as the previous block
                var last = out[out.count - 1].tMs
                for j in 1..<ran {
                    let t = max(apply - Double(ran - j) * bufMs, last + bufMs)
                    out.append(Callback(tMs: t, written: b))
                    last = t
                }
                let t = max(apply, last + bufMs)
                out.append(Callback(tMs: t, written: b + 1))
                prev = t
                continue
            }
            if apply - prev < 0.5 * bufMs {
                out[out.count - 1].written = b + 1   // written before the same callback as the previous block
                continue
            }
            let steps = max(1, Int(((apply - prev) / bufMs).rounded()))
            for j in 1..<steps { out.append(Callback(tMs: prev + Double(j) * bufMs, written: b)) }
            out.append(Callback(tMs: apply, written: b + 1))
            prev = apply
        }
        return out
    }

    private static func simulate(processingMs: [Double], capture: [Double], finished: [Double],
                                 inputWait: [Double], anchors: [Double]?, counts: [Int]?, config c: Config) -> Result {
        let n = processingMs.count
        var blocks = [Block](repeating: Block(inputWaitMs: 0, outputQueueMs: .nan, pipelineMs: .nan, queueLevelMs: .nan), count: n)
        for b in 0..<n { blocks[b].inputWaitMs = inputWait[b] }

        var result = Result(blocks: [])
        guard n > 0, c.blockOut > 0, c.outputBufferFrames > 0 else { result.blocks = blocks; return result }
        // degenerate configs would never start playback or never advance: bail out instead of looping forever
        // (a non-finite callback phase or rate would keep `now` from ever reaching a finish time)
        guard c.prefill <= n * c.blockOut, c.outputRate.isFinite, c.outputRate > 0, c.callbackPhaseMs.isFinite,
              processingMs.allSatisfy({ $0.isFinite }),
              capture.allSatisfy({ $0.isFinite }), finished.allSatisfy({ $0.isFinite }),
              zip(finished, finished.dropFirst()).allSatisfy({ $0.0 <= $0.1 }),
              anchors?.allSatisfy({ $0.isFinite }) ?? true,
              anchors.map({ zip($0, $0.dropFirst()).allSatisfy { $0.0 <= $0.1 } }) ?? true,
              counts.map({ zip($0, $0.dropFirst()).allSatisfy { $0.0 <= $0.1 } }) ?? true
        else { result.blocks = blocks; return result }

        // Output callbacks, one per device buffer.
        let frames = c.outputBufferFrames
        let bufMs = Double(frames) / c.outputRate * 1000
        let recorded = anchors.map { recordedGrid($0, counts: counts, bufMs: bufMs) }
        var read = 0
        var written = 0     // blocks fully written so far
        var resolved = 0    // blocks already played or given up on
        var started = false
        let totalFrames = n * c.blockOut
        var k = 0
        var drained = 0     // callbacks after the recorded grid ran out
        while read < totalFrames {
            let now: Double
            let applied: Int   // blocks written by the time this callback runs
            if let recorded {
                if k < recorded.count {
                    now = recorded[k].tMs
                    applied = recorded[k].written
                    k += 1
                } else {
                    // the tail of the stream plays out on the grid of the last recorded callback
                    drained += 1
                    now = recorded[recorded.count - 1].tMs + Double(drained) * bufMs
                    applied = n
                }
            } else {
                now = c.callbackPhaseMs + Double(k) * bufMs
                k += 1
                var w = written
                while w < n && finished[w] <= now { w += 1 }
                applied = w
            }
            // the level the ring reports just before a block lands: the read position only moves
            // inside a callback, so it is the level at the top of the callback applying the write
            while written < applied {
                blocks[written].queueLevelMs = Double(written * c.blockOut - read) / c.outputRate * 1000
                written += 1
            }
            let writePos = written * c.blockOut
            result.queueTrace.append(QueueSample(tMs: now, queueMs: Double(writePos - read) / c.outputRate * 1000))
            // at end of stream play out the tail even if it can never reach prefill again
            // (prefill > blockOut and an underrun near the last block would otherwise loop forever)
            if !started && (writePos - read >= c.prefill || (written == n && writePos - read > 0)) { started = true }
            guard started else { continue }
            if written == n && writePos - read <= 0 { break }

            let queued = writePos - read
            if let ctl = c.controller {
                // hold the level near target: trim the overshoot above target + band down to
                // target. Fires on the first started callback after a re-prefill too, so catch-up
                // cannot set a new, higher phase. The clamp to one device buffer only prevents an
                // immediate over-read; a target below blockOut + frames still underruns between writes.
                let floor = max(ctl.target, frames)
                if queued - floor > ctl.band {
                    let skip = queued - floor
                    read += skip
                    result.trimEvents += 1
                    result.trimFrames += skip
                    resolved = max(resolved, written)
                }
            } else if queued > frames && queued - frames > c.maxFill {
                let skip = queued - frames - c.maxFill
                read += skip
                result.trimEvents += 1
                result.trimFrames += skip
                // the engine forgets every block waiting to play: its timing is unknown after a trim
                resolved = max(resolved, written)
            }
            let got = min(frames, writePos - read)
            while resolved < written {
                let w0 = resolved * c.blockOut
                guard w0 < read + got else { break }
                let play = now + Double(w0 - read) / c.outputRate * 1000
                blocks[resolved].outputQueueMs = play - finished[resolved]
                blocks[resolved].pipelineMs = play - capture[resolved]
                resolved += 1
            }
            read += got
            if got < frames && written < n {
                result.underrunEvents += 1
                result.underrunFrames += frames - got
                // A2: the callback ramps down and waits for a new prefill before resuming
                started = false
            }
        }
        result.blocks = blocks
        return result
    }

    /// Calibration gate for a replay: before any controller result from a replay is used, the
    /// model must reproduce the recorded session's queue level, trim count and underrun count,
    /// each within `tolerance` (relative). A miss on any one means "not calibrated": the replay
    /// disagrees with the live engine on something that decides the queue, so a controller
    /// evaluated on it would be evaluated on the wrong system.
    ///
    /// The level is the ring level sampled just before each block's write, the same quantity on
    /// both sides. An earlier version compared p50 of (pipeline − block_total) against the model's
    /// `outputQueueMs`: those are different quantities (the live one references the capture
    /// timestamp and the device's presentation clock, the model's one the write time), so the gate
    /// could never pass on a live session.
    public struct Calibration: Sendable {
        /// Live p50 of `queue_level_ms` over the session's blocks. nil when the recording predates
        /// that telemetry: the level cannot be checked and the gate cannot pass.
        public var queueP50Ms: Double?
        public var trims: Int
        public var underruns: Int
        public var tolerance: Double

        public init(queueP50Ms: Double?, trims: Int, underruns: Int, tolerance: Double = 0.20) {
            self.queueP50Ms = queueP50Ms; self.trims = trims; self.underruns = underruns; self.tolerance = tolerance
        }

        public struct Metric: Sendable {
            public var name: String
            public var live: Double
            public var model: Double
            /// |model − live| / live
            public var deviation: Double
            public var withinTolerance: Bool
        }

        public struct Verdict: Sendable {
            public var metrics: [Metric]
            public var calibrated: Bool
            public var failed: [String] { metrics.filter { !$0.withinTolerance }.map(\.name) }
        }

        public func evaluate(_ r: Result) -> Verdict {
            func metric(_ name: String, _ live: Double, _ model: Double) -> Metric {
                let d = live > 0 ? abs(model - live) / live : (model == live ? 0 : .infinity)
                return Metric(name: name, live: live, model: model, deviation: d, withinTolerance: d <= tolerance)
            }
            let level = Distribution.of(r.blocks.map(\.queueLevelMs))
            // no level on either side (an empty run, a degenerate config, a recording without the
            // telemetry): there is nothing to calibrate against, and nothing that could pass
            let queue: Metric
            if let live = queueP50Ms, level.count > 0 {
                queue = metric("queueP50Ms", live, level.p50)
            } else {
                queue = Metric(name: "queueP50Ms", live: queueP50Ms ?? .nan, model: level.count > 0 ? level.p50 : .nan,
                               deviation: .infinity, withinTolerance: false)
            }
            let m = [queue,
                     metric("trims", Double(trims), Double(r.trimEvents)),
                     metric("underruns", Double(underruns), Double(r.underrunEvents))]
            return Verdict(metrics: m, calibrated: m.allSatisfy(\.withinTolerance))
        }
    }
}
