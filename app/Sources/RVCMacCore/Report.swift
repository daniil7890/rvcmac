import Foundation

/// Everything a benchmark or a live session produced, saved as JSON next to a CSV of raw blocks.
public struct Report: Codable, Sendable {
    public var schema = 1
    public var kind: Kind
    public var createdAt: Date
    public var appVersion: String
    public var system: SystemInfo
    public var model: ModelInfo
    public var config: ConfigInfo
    public var coldStart: ColdStart?
    /// Stage timings over all inferred blocks (all runs).
    public var stages: [String: Distribution]
    public var latency: LatencySummary?
    public var runs: [RunSummary]
    /// Reports from 0.3 used the model-specific key even for experimental builds.
    public func distribution(for stage: Stage) -> Distribution? {
        stages[stage.key] ?? (stage == .pitch ? stages["pitch_fcpe"] : nil)
    }

    public var counters: Counters
    public var resources: Resources?
    /// Resource time series (t in seconds since session start) for correlating memory/CPU
    /// with events. Optional: reports saved before it existed decode with nil.
    public var resourceTrace: [ResourceSample]? = nil
    public var notes: [String]

    public struct ResourceSample: Codable, Sendable {
        public var t: Double
        public var memoryMB: Double
        public var cpuPercent: Double
        public init(t: Double, memoryMB: Double, cpuPercent: Double) {
            self.t = t; self.memoryMB = memoryMB; self.cpuPercent = cpuPercent
        }
    }

    public enum Kind: String, Codable, Sendable {
        case file = "benchmark-file"
        case live
    }

    public struct SystemInfo: Codable, Sendable {
        public var macOS: String
        public var machine: String
        public var chip: String
        public var memoryGB: Double
        public var thermalStart: String
        public var thermalEnd: String
        public var lowPowerMode: Bool
        public init(macOS: String, machine: String, chip: String, memoryGB: Double, thermalStart: String, thermalEnd: String, lowPowerMode: Bool) {
            self.macOS = macOS; self.machine = machine; self.chip = chip; self.memoryGB = memoryGB
            self.thermalStart = thermalStart; self.thermalEnd = thermalEnd; self.lowPowerMode = lowPowerMode
        }
    }

    public struct ModelInfo: Codable, Sendable {
        public var name: String
        public var version: String
        public var sampleRate: Int
        public var indexVectors: Int?
        public init(name: String, version: String, sampleRate: Int, indexVectors: Int?) {
            self.name = name; self.version = version; self.sampleRate = sampleRate; self.indexVectors = indexVectors
        }
    }

    public struct ConfigInfo: Codable, Sendable {
        public var compute: String
        public var blockMs: Int
        public var extraMs: Int
        public var crossfadeMs: Int
        public var inputRate: Double
        public var outputRate: Double
        public var pitchTracker: String?
        public var pitch: Int
        public var indexRatio: Double
        public var protect: Double
        public var gateDB: Double
        public var inputDevice: String?
        public var outputDevice: String?
        public var sourceFile: String?
        public var realtimePacing: Bool?
        public var warmupBlocks: Int?
        /// Core Audio buffer sizes of a live session, in frames. The queue level depends on them,
        /// so a replay of the block times cannot be calibrated without them. nil in file reports
        /// (no devices) and in reports saved before they were recorded.
        public var inputBufferFrames: Int?
        public var outputBufferFrames: Int?
        public init(compute: String, blockMs: Int, extraMs: Int, crossfadeMs: Int, inputRate: Double, outputRate: Double,
                    pitch: Int, indexRatio: Double, protect: Double, gateDB: Double) {
            self.compute = compute; self.blockMs = blockMs; self.extraMs = extraMs; self.crossfadeMs = crossfadeMs
            self.inputRate = inputRate; self.outputRate = outputRate; self.pitch = pitch
            self.indexRatio = indexRatio; self.protect = protect; self.gateDB = gateDB
        }

        /// Parameters that make two reports comparable (devices and file names excluded).
        public var comparableKey: String {
            "\(compute)|b\(blockMs)|e\(extraMs)|c\(crossfadeMs)|in\(Int(inputRate))|out\(Int(outputRate))|ir\(indexRatio)|pr\(protect)|f0\(pitchTracker ?? "unknown")"
        }
    }

    public struct ColdStart: Codable, Sendable {
        public var loadMs: Double        // compile (if not cached) + load of all Core ML models
        public var firstBlockMs: Double  // first inference (includes lazy device-specific preparation)
        public init(loadMs: Double, firstBlockMs: Double) { self.loadMs = loadMs; self.firstBlockMs = firstBlockMs }
    }

    public struct LatencySummary: Codable, Sendable {
        public var pipeline: Distribution   // capture of a block's last sample -> playback of its first output sample
        public var algorithmic: Distribution
        public var deviceInputMs: Double    // Core Audio latency + safety offset (+ stream latency)
        public var deviceOutputMs: Double
        public var endToEnd: Distribution   // pipeline + algorithmic + devices
        /// Output ring level just before each block was written. nil in file reports (no output
        /// ring) and in sessions recorded before it was measured.
        public var queueLevel: Distribution? = nil
        /// Fraction of non-warmup blocks with a resolved latency (0..1). nil in old reports.
        public var latencyCoverage: Double? = nil
        /// Percentiles made unreliable by the unresolved fraction: q is unreliable when
        /// q >= coverage (the missing blocks are the longest, discarded on trims). nil in old reports.
        public var unreliablePercentiles: [String]? = nil
        public init(pipeline: Distribution, algorithmic: Distribution, deviceInputMs: Double, deviceOutputMs: Double,
                    endToEnd: Distribution, queueLevel: Distribution? = nil,
                    latencyCoverage: Double? = nil, unreliablePercentiles: [String]? = nil) {
            self.pipeline = pipeline; self.algorithmic = algorithmic
            self.deviceInputMs = deviceInputMs; self.deviceOutputMs = deviceOutputMs; self.endToEnd = endToEnd
            self.queueLevel = queueLevel
            self.latencyCoverage = latencyCoverage; self.unreliablePercentiles = unreliablePercentiles
        }
    }

    public struct RunSummary: Codable, Sendable {
        public var index: Int
        public var blocks: Int
        public var inferredBlocks: Int
        public var wallSeconds: Double
        public var audioSeconds: Double
        /// Processing time / audio time (below 1 = faster than real time).
        public var realTimeFactor: Double
        public var stages: [String: Distribution]
        public init(index: Int, blocks: Int, inferredBlocks: Int, wallSeconds: Double, audioSeconds: Double, realTimeFactor: Double, stages: [String: Distribution]) {
            self.index = index; self.blocks = blocks; self.inferredBlocks = inferredBlocks; self.wallSeconds = wallSeconds
            self.audioSeconds = audioSeconds; self.realTimeFactor = realTimeFactor; self.stages = stages
        }
    }

    public struct Counters: Codable, Sendable {
        public var blocks = 0
        public var inferredBlocks = 0
        public var gatedBlocks = 0
        public var underrunEvents = 0       // output callbacks that ran out of processed audio
        public var underrunFrames = 0
        public var inputOverflowFrames = 0  // input samples dropped because the worker fell behind
        public var skippedInputMs = 0.0     // audio the worker skipped to catch up
        public var outputTrimFrames = 0     // output samples dropped to keep the queue short
        public var trimEvents = 0           // number of trim events (A3)
        public var outputOverflowFrames = 0
        public var modelSwitches = 0
        public var droppedRows = 0          // telemetry writes skipped while the exporter held the lock (B4)
        public var nanBlocks = 0            // synth blocks replaced with ramped silence (D5)
        public var unresolvedLatency = 0    // blocks whose latency was discarded (trim) or never resolved
        public var errors = 0
        public init() {}

        /// Reports older than a counter lack its key; missing keys decode as the default.
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            blocks = try c.decodeIfPresent(Int.self, forKey: .blocks) ?? 0
            inferredBlocks = try c.decodeIfPresent(Int.self, forKey: .inferredBlocks) ?? 0
            gatedBlocks = try c.decodeIfPresent(Int.self, forKey: .gatedBlocks) ?? 0
            underrunEvents = try c.decodeIfPresent(Int.self, forKey: .underrunEvents) ?? 0
            underrunFrames = try c.decodeIfPresent(Int.self, forKey: .underrunFrames) ?? 0
            inputOverflowFrames = try c.decodeIfPresent(Int.self, forKey: .inputOverflowFrames) ?? 0
            skippedInputMs = try c.decodeIfPresent(Double.self, forKey: .skippedInputMs) ?? 0
            outputTrimFrames = try c.decodeIfPresent(Int.self, forKey: .outputTrimFrames) ?? 0
            trimEvents = try c.decodeIfPresent(Int.self, forKey: .trimEvents) ?? 0
            outputOverflowFrames = try c.decodeIfPresent(Int.self, forKey: .outputOverflowFrames) ?? 0
            modelSwitches = try c.decodeIfPresent(Int.self, forKey: .modelSwitches) ?? 0
            droppedRows = try c.decodeIfPresent(Int.self, forKey: .droppedRows) ?? 0
            nanBlocks = try c.decodeIfPresent(Int.self, forKey: .nanBlocks) ?? 0
            unresolvedLatency = try c.decodeIfPresent(Int.self, forKey: .unresolvedLatency) ?? 0
            errors = try c.decodeIfPresent(Int.self, forKey: .errors) ?? 0
        }
    }

    public struct Resources: Codable, Sendable {
        public var cpuPercent: Distribution   // % of one core, whole process
        public var memoryMB: Distribution     // physical footprint
        public var thermalStates: [String: Int]
        public var gpuAne: String
        public var droppedCpuSamples: Int     // ticks dropped as too short (timer catch-up artifacts)
        public init(cpuPercent: Distribution, memoryMB: Distribution, thermalStates: [String: Int], gpuAne: String, droppedCpuSamples: Int = 0) {
            self.cpuPercent = cpuPercent; self.memoryMB = memoryMB; self.thermalStates = thermalStates; self.gpuAne = gpuAne
            self.droppedCpuSamples = droppedCpuSamples
        }
        private enum CodingKeys: String, CodingKey { case cpuPercent, memoryMB, thermalStates, gpuAne, droppedCpuSamples }
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            cpuPercent = try c.decode(Distribution.self, forKey: .cpuPercent)
            memoryMB = try c.decode(Distribution.self, forKey: .memoryMB)
            thermalStates = try c.decode([String: Int].self, forKey: .thermalStates)
            gpuAne = try c.decode(String.self, forKey: .gpuAne)
            droppedCpuSamples = try c.decodeIfPresent(Int.self, forKey: .droppedCpuSamples) ?? 0
        }
    }

    public init(kind: Kind, createdAt: Date, appVersion: String, system: SystemInfo, model: ModelInfo, config: ConfigInfo,
                coldStart: ColdStart?, stages: [String: Distribution], latency: LatencySummary?, runs: [RunSummary],
                counters: Counters, resources: Resources?, notes: [String]) {
        self.kind = kind; self.createdAt = createdAt; self.appVersion = appVersion; self.system = system
        self.model = model; self.config = config; self.coldStart = coldStart; self.stages = stages
        self.latency = latency; self.runs = runs; self.counters = counters; self.resources = resources; self.notes = notes
    }
}

// MARK: - Summaries from raw rows

public enum ReportMath {
    /// Stage distributions over the inferred, non-warmup blocks.
    public static func stageDistributions(_ rows: [BlockRow]) -> [String: Distribution] {
        let used = rows.filter { $0.flags.inferred && !$0.flags.contains(.warmup) }
        var out: [String: Distribution] = [:]
        for s in Stage.allCases {
            out[s.key] = Distribution.of(used.map { $0.stages[s.rawValue] })
        }
        return out
    }

    public static func latency(_ rows: [BlockRow], deviceInputMs: Double, deviceOutputMs: Double) -> Report.LatencySummary {
        let used = rows.filter { !$0.flags.contains(.warmup) }
        // Coverage: unresolved blocks (discarded on trims, still pending at stop) are the
        // longest ones, so a percentile q is unreliable when q >= coverage.
        let measured = used.filter { $0.endToEndMs.isFinite }.count
        let coverage = used.isEmpty ? 1.0 : Double(measured) / Double(used.count)
        var unreliable: [String] = []
        if 0.50 >= coverage { unreliable.append("p50") }
        if 0.95 >= coverage { unreliable.append("p95") }
        if 0.99 >= coverage { unreliable.append("p99") }
        let level = Distribution.of(used.map(\.queueLevelMs))
        return Report.LatencySummary(pipeline: Distribution.of(used.map(\.pipelineMs)),
                                     algorithmic: Distribution.of(used.map(\.algorithmicMs)),
                                     deviceInputMs: deviceInputMs, deviceOutputMs: deviceOutputMs,
                                     endToEnd: Distribution.of(used.map(\.endToEndMs)),
                                     queueLevel: level.count > 0 ? level : nil,
                                     latencyCoverage: coverage,
                                     unreliablePercentiles: unreliable.isEmpty ? nil : unreliable)
    }

    public static func csv(_ rows: [BlockRow]) -> String {
        var s = "run,block,t_sec,gated,bypass,model_switch,warmup,"
        s += Stage.allCases.map { $0.key + "_ms" }.joined(separator: ",")
        s += ",pipeline_ms,algorithmic_ms,end_to_end_ms,sola_offset,queue_level_ms,callback_anchor_ms,callback_count\n"
        func f(_ v: Double) -> String { v.isFinite ? String(format: "%.3f", v) : "" }
        for r in rows {
            let flags = [BlockFlags.gated, .bypass, .modelSwitch, .warmup].map { r.flags.contains($0) ? "1" : "0" }
            s += "\(r.run),\(r.index),\(f(r.t)),\(flags.joined(separator: ",")),"
            s += r.stages.map(f).joined(separator: ",")
            s += ",\(f(r.pipelineMs)),\(f(r.algorithmicMs)),\(f(r.endToEndMs)),\(r.solaOffset)"
            s += ",\(f(r.queueLevelMs)),\(f(r.callbackAnchorMs)),\(r.callbackCount.isFinite ? String(Int(r.callbackCount)) : "")\n"
        }
        return s
    }

    public static func encoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        e.dateEncodingStrategy = .iso8601
        e.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return e
    }

    public static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .iso8601
        d.nonConformingFloatDecodingStrategy = .convertFromString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return d
    }
}

// MARK: - Comparing two reports

public struct ComparisonRow: Identifiable, Sendable {
    public var id: String { metric }
    public var metric: String
    public var a: Double
    public var b: Double
    public var delta: Double { b - a }
    public var deltaPercent: Double { a != 0 ? (b - a) / a * 100 : 0 }
}

public enum ReportComparison {
    /// Differences in configuration that make the timing comparison unfair.
    public static func configDifferences(_ a: Report, _ b: Report) -> [String] {
        var d: [String] = []
        func cmp<T: Equatable>(_ name: String, _ x: T, _ y: T) { if x != y { d.append("\(name): \(x) → \(y)") } }
        cmp(tr("модель"), a.model.name, b.model.name)
        cmp(tr("вычисления"), a.config.compute, b.config.compute)
        cmp(tr("Определение тона"), a.config.pitchTracker ?? "?", b.config.pitchTracker ?? "?")
        cmp(tr("блок, мс"), a.config.blockMs, b.config.blockMs)
        cmp(tr("контекст, мс"), a.config.extraMs, b.config.extraMs)
        cmp(tr("кроссфейд, мс"), a.config.crossfadeMs, b.config.crossfadeMs)
        cmp(tr("частота выхода"), Int(a.config.outputRate), Int(b.config.outputRate))
        cmp("index", a.config.indexRatio, b.config.indexRatio)
        cmp(tr("тип отчёта"), a.kind.rawValue, b.kind.rawValue)
        cmp(tr("источник"), a.config.sourceFile ?? "-", b.config.sourceFile ?? "-")
        cmp("Mac", a.system.machine, b.system.machine)
        return d
    }

    public static func rows(_ a: Report, _ b: Report) -> [ComparisonRow] {
        var out: [ComparisonRow] = []
        for s in Stage.allCases {
            guard let da = a.distribution(for: s), let db = b.distribution(for: s), da.count > 0, db.count > 0 else { continue }
            out.append(ComparisonRow(metric: "\(s.title) p50", a: da.p50, b: db.p50))
            out.append(ComparisonRow(metric: "\(s.title) p95", a: da.p95, b: db.p95))
            if s == .total { out.append(ComparisonRow(metric: "\(s.title) p99", a: da.p99, b: db.p99)) }
        }
        if let la = a.latency, let lb = b.latency, la.endToEnd.count > 0, lb.endToEnd.count > 0 {
            out.append(ComparisonRow(metric: tr("Полная задержка p50"), a: la.endToEnd.p50, b: lb.endToEnd.p50))
            out.append(ComparisonRow(metric: tr("Полная задержка p95"), a: la.endToEnd.p95, b: lb.endToEnd.p95))
            out.append(ComparisonRow(metric: tr("Полная задержка p99"), a: la.endToEnd.p99, b: lb.endToEnd.p99))
        }
        if let ca = a.coldStart, let cb = b.coldStart {
            out.append(ComparisonRow(metric: tr("Загрузка моделей"), a: ca.loadMs, b: cb.loadMs))
            out.append(ComparisonRow(metric: tr("Первый блок"), a: ca.firstBlockMs, b: cb.firstBlockMs))
        }
        out.append(ComparisonRow(metric: tr("Underrun (события)"), a: Double(a.counters.underrunEvents), b: Double(b.counters.underrunEvents)))
        return out
    }
}
