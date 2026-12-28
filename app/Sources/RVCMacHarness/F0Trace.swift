import CoreML
import CryptoKit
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
        let phoneSHA256, noiseSHA256, sineSHA256: String
    }

    struct TensorLayout: Encodable {
        let version = 1
        let phoneChannels, noiseChannels, noiseFrames: Int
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
        let periodicRecovery: Bool?
        let recoverySupport: String?
        let nsfPhase: String
        let controlHz: Float?
        let controlPattern: String?
        let synthInputs: TensorLayout?
        let blocks: [FrameBlock]
    }

    let probe: F0Probe
    private let directory: URL
    private let file: FileHandle
    private let inputs: FileHandle?
    private var blocks: [FrameBlock] = []

    init(directory: URL, swiftF0Center16: Int?, threshold: Float?, holdThreshold: Float?,
         periodicRecovery: F0Probe.Recovery?, carryPhase: Bool, controlHz: Float?,
         pattern: F0Probe.Pattern, saveInputs: Bool) throws {
        probe = F0Probe(swiftF0Center16: swiftF0Center16, swiftF0Threshold: threshold,
                        swiftF0HoldThreshold: holdThreshold, periodicRecovery: periodicRecovery,
                        carryNSFPhase: carryPhase, controlHz: controlHz, pattern: pattern)
        self.directory = directory
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: false,
                               attributes: [.posixPermissions: 0o700])
        try Data("*\n".utf8).write(to: directory.appendingPathComponent(".gitignore"), options: .withoutOverwriting)
        let url = directory.appendingPathComponent("audio.f32")
        try Data().write(to: url, options: .withoutOverwriting)
        file = try FileHandle(forWritingTo: url)
        if saveInputs {
            let path = directory.appendingPathComponent("inputs.f32")
            try Data().write(to: path, options: .withoutOverwriting)
            try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: path.path)
            inputs = try FileHandle(forWritingTo: path)
        } else {
            inputs = nil
        }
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

        // Hash exactly the bytes used for optional private replay. The Int32
        // pitch tensor is already stored losslessly as FrameBlock.coarse.
        func digest(_ array: MLMultiArray) throws -> String {
            let data = Data(bytes: array.dataPointer, count: array.count * MemoryLayout<Float>.stride)
            try inputs?.write(contentsOf: data)
            return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        }
        let state = pipeline.state
        let phone = try digest(state.phoneArray)
        let noise = try digest(state.noiseArray)
        let sine = try digest(state.sineArray)
        blocks.append(FrameBlock(start16: blocks.count * pipeline.block16, offset: pipeline.lastOffset,
                                 gated: flags.contains(.gated), gain: gain, rawHz: probe.decodedHz,
                                 shiftedHz: probe.shiftedHz, confidence: probe.confidence,
                                 coarse: probe.coarse, phase: probe.phase,
                                 phoneSHA256: phone, noiseSHA256: noise, sineSHA256: sine))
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
        try inputs?.close()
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
                                periodicRecovery: probe.periodicRecovery != nil ? true : nil,
                                recoverySupport: probe.periodicRecovery == .on ? nil : probe.periodicRecovery?.rawValue,
                                nsfPhase: probe.carryNSFPhase ? "carry" : "reset",
                                controlHz: probe.controlHz,
                                controlPattern: probe.controlHz == nil ? nil : probe.pattern.rawValue,
                                synthInputs: inputs == nil ? nil : TensorLayout(
                                    phoneChannels: model.voice.embChannels, noiseChannels: model.interChannels,
                                    noiseFrames: cfg.F - cfg.flowHead),
                                blocks: blocks)
        try JSONEncoder().encode(manifest).write(to: directory.appendingPathComponent("manifest.json"),
                                                 options: .atomic)
    }
}
