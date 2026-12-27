import CoreML
import Foundation
import RVCMacCore

/// A fixed-tone response test, never a ceiling for live pitch or a measure of intelligibility.
package enum VoiceRange {
    package static let frequencies = [440, 660, 770, 880, 990]

    package struct Point: Codable, Equatable, Sendable {
        package let hz: Int
        package let active: Int
        package let windows: Int
        package let share: Double?
    }

    package struct Result: Codable, Equatable, Sendable {
        package let schema: Int
        package let sampleRate: Int
        package let configuration: String
        package let points: [Point]
    }

    enum Failure: LocalizedError {
        case geometry, samples
        var errorDescription: String? {
            switch self {
            case .geometry: return tr("Выберите профиль с более длинным блоком или склейкой.")
            case .samples: return tr("Синтезатор вернул некорректный сигнал.")
            }
        }
    }

    /// Power projected onto the requested sine and cosine after weighted DC removal.
    /// Always take complete 64 ms windows within ONE model-rate segment, before SRC and SOLA.
    struct Meter {
        let hz: Int
        private let hop: Int
        private let weights, cosine, sine: [Double]
        private let mass: Double
        private var windows = 0, active = 0
        private var sum = 0.0

        init(rate: Int, hz: Int) throws {
            guard (16000...96000).contains(rate), rate % 100 == 0, (1..<rate/2).contains(hz) else {
                throw Failure.geometry
            }
            self.hz = hz
            hop = rate/100
            let count = Int((Double(rate)*0.064).rounded())
            let w = (0..<count).map { 0.5 - 0.5*cos(2 * Double.pi * Double($0) / Double(count-1)) }
            weights = w
            mass = w.reduce(0, +)
            let step = 2 * Double.pi * Double(hz) / Double(rate)
            cosine = w.indices.map { cos(step*Double($0)) }
            sine = w.indices.map { sin(step*Double($0)) }
        }

        mutating func add(_ samples: [Float], frame: Int) throws {
            guard frame >= 0, frame < samples.count/hop else { throw Failure.geometry }
            let start = frame*hop + hop/2 - weights.count/2
            guard start >= 0, start+weights.count <= samples.count else { throw Failure.geometry }
            var mean = 0.0
            for i in weights.indices { mean += weights[i]*Double(samples[start+i]) }
            mean /= mass
            var energy = 0.0, re = 0.0, im = 0.0
            for i in weights.indices {
                let x = Double(samples[start+i])-mean
                let y = weights[i]*x
                energy += y*x
                re += y*cosine[i]
                im += y*sine[i]
            }
            guard energy.isFinite else { throw Failure.samples }
            windows += 1
            guard energy > mass*1e-6 else { return }
            sum += min(1, 2*(re*re + im*im)/(mass*energy))
            active += 1
        }

        var point: Point {
            // Suppress a seemingly impressive percentage from just a few loud windows.
            Point(hz: hz, active: active, windows: windows,
                  share: active >= 10 && active*2 >= windows ? sum/Double(active) : nil)
        }
    }

    /// One central copy of each 10 ms cell, allowing for the overlapping synth context.
    static func cells(block: Int, frames: Int, region: Int) -> [Int] {
        let first = (region-frames)/2
        return (first..<(first+frames)).filter { i in
            let absolute = (block+1)*frames - region + i
            return i >= 3 && i+3 < region && (30..<140).contains(absolute)
        }
    }

    package static func run(voice: VoiceInfo, config: LatencyConfig,
                            progress: (Int) -> Void = { _ in },
                            isCancelled: () -> Bool = { false }) throws -> Result {
        // Check the window and segment before any size arithmetic or model loading.
        guard (7...1000).contains(config.F), (7...config.F).contains(config.R),
              (1...config.R).contains(config.blockF), config.skip == config.F-config.R,
              (0...config.R).contains(config.crossfadeF),
              config.solaF == config.R-config.blockF-config.crossfadeF, config.solaF >= 0,
              (0..<config.F).contains(config.flowHead), config.N == config.F*160,
              (1...config.F).contains(config.E), config.phoneFrames == config.F,
              (1...4096).contains(voice.embChannels), (1...1024).contains(voice.interChannels ?? 192),
              voice.sr % 100 == 0, (16000...96000).contains(voice.sr),
              (voice.upp ?? voice.sr/100) == voice.sr/100 else { throw Failure.geometry }
        if isCancelled() { throw CancellationError() }
        let model = try LoadedVoice(voice: voice, config: config, units: .cpuOnly, loadIndex: false)
        let pipeline = try VoicePipeline(model: model, outRate: 48000)
        let block = config.blockF
        let count = (140 + (config.R-block+1)/2 + block-1)/block
        let audio = BenchmarkRunner.syntheticVoice(seconds: Double(count*block)/100 + 0.01)
        var params = EngineParams()
        params.pitch = 12
        params.indexRatio = 0
        params.protect = 0.5
        params.gateDB = -200
        var points: [Point] = []
        var times = StageTimes()
        for hz in frequencies {
            if isCancelled() { throw CancellationError() }
            progress(hz)
            var meter = try Meter(rate: voice.sr, hz: hz)
            pipeline.f0Probe = F0Probe(controlHz: Float(hz)/2)
            pipeline.resetForHarness(seed: 1)
            for b in 0..<count {
                if isCancelled() { throw CancellationError() }
                try autoreleasepool {
                    times.reset()
                    let result = try audio.withUnsafeBufferPointer { buf in
                        try pipeline.process(UnsafeBufferPointer(rebasing: buf[b*pipeline.block16..<(b+1)*pipeline.block16]),
                                             params: params, times: &times)
                    }
                    guard !result.flags.contains(.nan) else { throw Failure.samples }
                    for frame in cells(block: b, frames: block, region: config.R) {
                        try meter.add(pipeline.state.audio, frame: frame)
                    }
                }
            }
            points.append(meter.point)
        }
        if isCancelled() { throw CancellationError() }
        return Result(schema: 1, sampleRate: voice.sr, configuration: config.key, points: points)
    }
}
