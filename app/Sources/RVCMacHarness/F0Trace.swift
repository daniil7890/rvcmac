import Foundation
import RVCMacEngine
import RVCMacCore

/// Diagnostic runs have no performance report. Audio stays in the private trace
/// directory. The manifest is written last, so a failed run cannot be analysed.
final class F0Trace {
    struct FrameBlock: Encodable {
        let start16, offset: Int
        let gated: Bool
        let gain: Float
        let rawHz, shiftedHz, confidence: [Float]
        let coarse: [Int32]
        let phase: [Double]
    }

    struct Manifest: Encodable {
        let schema = 1
        let tracker: String
        let hop16 = 160
        let center16: Int  // target grid, relative to t * 160
        let commit: String
        let compute: String
        let inputRate: Double
        let indexRatio, protect, gateDB, gateHysteresisDB: Float
        let gateHoldMs, warmup: Int
        let seed: UInt64
        let pitch, modelRate, outputRate, blockF, skip, regionF, fadeSamples: Int
        let threshold: Double
        let holdThreshold: Double?
        let nsfPhase: String
        let blocks: [FrameBlock]
    }

    let probe: F0Probe
    private let directory: URL
    private let file: FileHandle
    private var blocks: [FrameBlock] = []

    init(directory: URL, swiftF0Center16: Int?, threshold: Float?, holdThreshold: Float?, carryPhase: Bool) throws {
        probe = F0Probe(swiftF0Center16: swiftF0Center16, swiftF0Threshold: threshold,
                        swiftF0HoldThreshold: holdThreshold, carryNSFPhase: carryPhase)
        self.directory = directory
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: false,
                               attributes: [.posixPermissions: 0o700])
        try Data("*\n".utf8).write(to: directory.appendingPathComponent(".gitignore"), options: .withoutOverwriting)
        let url = directory.appendingPathComponent("audio.f32")
        try Data().write(to: url, options: .withoutOverwriting)
        file = try FileHandle(forWritingTo: url)
    }

    func append(_ pipeline: VoicePipeline, input: UnsafeBufferPointer<Float>,
                flags: BlockFlags, skipped: Int, gain: Float) throws {
        let cfg = pipeline.cfg
        let model = pipeline.state.model
        guard skipped == 0, !flags.contains(.nan), !flags.contains(.bypass),
              probe.mixed.count == pipeline.blockOut, pipeline.outCount == pipeline.blockOut,
              probe.phase.count == cfg.R + 1, cfg.skip + cfg.R == cfg.F,
              model.upp * 100 == model.voice.sr,
              pipeline.state.audio.count == cfg.R * model.upp else {
            throw HarnessError("invalid or discontinuous F0 trace at block \(blocks.count)")
        }

        blocks.append(FrameBlock(start16: blocks.count * pipeline.block16, offset: pipeline.lastOffset,
                                 gated: flags.contains(.gated), gain: gain, rawHz: probe.decodedHz,
                                 shiftedHz: probe.shiftedHz, confidence: probe.confidence,
                                 coarse: probe.coarse, phase: probe.phase))
        // Little-endian Float32 on supported Macs. One write per block.
        var data = Data(buffer: input)
        for samples in [pipeline.state.audio, probe.segment, probe.mixed] {
            samples.withUnsafeBytes { data.append(contentsOf: $0) }
        }
        try file.write(contentsOf: data)
    }

    func finish(_ pipeline: VoicePipeline, seed: UInt64, params: EngineParams, compute: String,
                inputRate: Double, warmup: Int, commit: String) throws {
        try file.close()
        let cfg = pipeline.cfg
        let model = pipeline.state.model
        let manifest = Manifest(tracker: model.tracker.rawValue, center16: probe.swiftF0Center16 ?? -272,
                                commit: commit, compute: compute, inputRate: inputRate,
                                indexRatio: params.indexRatio, protect: params.protect,
                                gateDB: params.gateDB, gateHysteresisDB: params.gateHysteresisDB,
                                gateHoldMs: params.gateHoldMs, warmup: warmup,
                                seed: seed, pitch: params.pitch, modelRate: model.voice.sr,
                                outputRate: Int(pipeline.outRate), blockF: cfg.blockF, skip: cfg.skip,
                                regionF: cfg.R, fadeSamples: pipeline.cf,
                                threshold: probe.swiftF0Threshold.map(Double.init) ?? model.pitchThreshold,
                                holdThreshold: probe.swiftF0HoldThreshold.map(Double.init),
                                nsfPhase: probe.carryNSFPhase ? "carry" : "reset", blocks: blocks)
        try JSONEncoder().encode(manifest).write(to: directory.appendingPathComponent("manifest.json"),
                                                 options: .atomic)
    }
}
