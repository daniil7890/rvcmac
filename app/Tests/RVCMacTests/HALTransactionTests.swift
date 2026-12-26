import CoreAudio
import XCTest
@testable import RVCMacEngine

/// Real AudioIO callbacks and state machine. No HAL registrations or actual devices.
final class HALTransactionTests: XCTestCase {
    private final class Fake {
        var fail: Set<String> = []
        var calls: [String] = []
        var inputs: [AudioDeviceIOBlock] = []
        var outputs: [AudioDeviceIOBlock] = []
        var changedRate = false
        var replaced = false

        func call(_ name: String) -> OSStatus {
            calls.append(name)
            return fail.contains(name) ? -100 : noErr
        }

        func makeIO() -> AudioIO {
            let driver = HALDriver(inspect: { [self] _, input in
                let side = input ? "in" : "out"
                guard call("inspect " + side) == noErr else { throw AudioIOError.coreAudio("inspect", -100) }
                let changed = changedRate && !input && calls.contains("listen")
                let uid = replaced && input && calls.contains("listen") ? "other" : side
                return HALDriver.Device(uid: uid, rate: changed ? 44100 : 48000, buffer: 512, latency: 16)
            }, register: { [self] _, input, block in
                let side = input ? "in" : "out"
                guard call("create " + side) == noErr else { throw AudioIOError.coreAudio("create", -100) }
                if input { inputs.append(block) } else { outputs.append(block) }
                return HALDriver.Registration(start: { self.call("start " + side) },
                                              stop: { self.call("stop " + side) },
                                              destroy: { self.call("destroy " + side) })
            }, listen: { [self] _ in
                guard call("listen") == noErr else { throw AudioIOError.coreAudio("listen", -100) }
            })
            return AudioIO(driver: driver)
        }
    }

    /// Keep a reference to a registered callback even beyond stop, as a delayed driver might.
    private func render(_ callback: AudioDeviceIOBlock, at sample: Int = 0) -> [Float] {
        var stamp = AudioTimeStamp()
        stamp.mFlags = [.hostTimeValid, .sampleTimeValid]
        stamp.mHostTime = UInt64(1000 + sample)
        stamp.mSampleTime = Double(sample)
        var src = [Float](repeating: 0.25, count: 512)
        var dst = [Float](repeating: 1, count: 512)
        src.withUnsafeMutableBytes { input in
            dst.withUnsafeMutableBytes { output in
                var a = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
                    mNumberChannels: 1, mDataByteSize: UInt32(input.count), mData: input.baseAddress))
                var b = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
                    mNumberChannels: 1, mDataByteSize: UInt32(output.count), mData: output.baseAddress))
                withUnsafePointer(to: stamp) { ts in callback(ts, &a, ts, &b, ts) }
            }
        }
        return dst
    }

    func testEveryStartupFailureRollsBackOnlyAcquiredResources() {
        let scenarios: [(String, [String])] = [
            ("inspect in", []), ("inspect out", []), ("create in", []),
            ("create out", ["destroy in"]),
            ("listen", ["destroy out", "destroy in"]),
            ("start in", ["destroy out", "destroy in"]),
            ("start out", ["stop in", "destroy out", "destroy in"])
        ]
        for (stage, cleanup) in scenarios {
            let fake = Fake()
            fake.fail = [stage]
            let io = fake.makeIO()
            XCTAssertThrowsError(try io.start(input: 10, output: 20), stage)
            XCTAssertFalse(io.pendingRemoval, stage)
            XCTAssertEqual(fake.calls.filter { $0.hasPrefix("stop") || $0.hasPrefix("destroy") }, cleanup, stage)
            let count = fake.calls.count
            io.stop()
            XCTAssertEqual(fake.calls.count, count)
        }
    }

    func testWrongUIDAfterWarmupRejectsBeforeRegistration() {
        let fake = Fake()
        let io = fake.makeIO()
        XCTAssertThrowsError(try io.start(input: 10, output: 20, inputUID: "in", outputUID: "previous"))
        XCTAssertEqual(fake.calls, ["inspect in", "inspect out"])
    }

    func testReusedDeviceIDAfterRegistrationRollsBackBeforeStart() {
        let fake = Fake()
        fake.replaced = true
        let io = fake.makeIO()
        XCTAssertThrowsError(try io.start(input: 10, output: 20, inputUID: "in", outputUID: "out"))
        XCTAssertFalse(fake.calls.contains("start in"))
        XCTAssertEqual(Array(fake.calls.suffix(2)), ["destroy out", "destroy in"])
    }

    func testCallbacksFromFailedStartStayClosedAfterRetry() throws {
        let fake = Fake()
        fake.fail = ["start out", "stop in", "destroy in"]
        let io = fake.makeIO()
        XCTAssertThrowsError(try io.start(input: 10, output: 20))
        XCTAssertEqual(io.shutdownIssues.count, 2)
        XCTAssertTrue(io.pendingRemoval)
        _ = render(fake.inputs[0])
        XCTAssertEqual(io.inputRing.available, 0)
        fake.fail = []
        try io.start(input: 10, output: 20)
        _ = render(fake.inputs[0])
        XCTAssertEqual(io.inputRing.available, 0)
        XCTAssertTrue(render(fake.outputs[0]).allSatisfy { $0 == 0 })
        XCTAssertNil(io.callbackClock.read())
        _ = render(fake.inputs[1])
        XCTAssertEqual(io.inputRing.available, 512)
        io.stop()
    }

    func testRateChangeAfterListenerInstallationAbortsBeforeFirstStart() {
        let fake = Fake()
        fake.changedRate = true
        let io = fake.makeIO()
        XCTAssertThrowsError(try io.start(input: 10, output: 20))
        XCTAssertFalse(fake.calls.contains("start in"))
        XCTAssertEqual(Array(fake.calls.suffix(2)), ["destroy out", "destroy in"])
    }

    func testStopClosesCallbacksBeforeHALReturns() throws {
        let fake = Fake()
        let io = fake.makeIO()
        try io.start(input: 10, output: 20)
        _ = render(fake.inputs[0])
        XCTAssertEqual(io.inputRing.available, 512)
        io.outputPrefill.value = 1
        let samples = [Float](repeating: 0.8, count: 1024)
        XCTAssertEqual(io.outputRing.write(samples, count: samples.count), 1024)
        XCTAssertTrue(render(fake.outputs[0]).contains { $0 > 0 })
        io.closeGate()
        _ = render(fake.inputs[0])
        XCTAssertEqual(io.inputRing.available, 512)
        XCTAssertTrue(render(fake.outputs[0]).allSatisfy { $0 == 0 })
        XCTAssertEqual(io.outputRing.available, 512)
        io.stop()
        XCTAssertEqual(Array(fake.calls.suffix(4)), ["stop out", "stop in", "destroy out", "destroy in"])
        XCTAssertTrue(io.shutdownIssues.isEmpty)
    }

    func testOldCallbacksCannotReadOrWriteRestartedRings() throws {
        let fake = Fake()
        let io = fake.makeIO()
        try io.start(input: 10, output: 20)
        io.stop()
        try io.start(input: 10, output: 20)
        io.outputPrefill.value = 1
        _ = io.outputRing.write([Float](repeating: 0.5, count: 512), count: 512)
        _ = render(fake.inputs[0])
        XCTAssertTrue(render(fake.outputs[0]).allSatisfy { $0 == 0 })
        XCTAssertEqual(io.outputRing.available, 512)
        XCTAssertEqual(io.inputRing.available, 0)
        XCTAssertNil(io.callbackClock.read())
        _ = render(fake.inputs[1])
        XCTAssertEqual(io.inputRing.available, 512)
        XCTAssertTrue(render(fake.outputs[1]).contains { $0 > 0 })
        io.stop()
    }

    func testDestroyFailurePreventsResetAndPermitsExplicitRetry() throws {
        let fake = Fake()
        let io = fake.makeIO()
        try io.start(input: 10, output: 20)
        _ = render(fake.inputs[0])
        fake.fail = ["destroy in"]
        io.stop()
        XCTAssertTrue(io.pendingRemoval)
        XCTAssertThrowsError(try io.start(input: 10, output: 20))
        XCTAssertEqual(io.shutdownIssues.count, 1)
        XCTAssertEqual(fake.inputs.count, 1)
        XCTAssertEqual(io.inputRing.available, 512)
        XCTAssertEqual(fake.calls.filter { $0 == "stop in" }.count, 1)
        fake.fail = []
        io.stop()
        XCTAssertFalse(io.pendingRemoval)
        try io.start(input: 10, output: 20)
        XCTAssertEqual(io.inputRing.available, 0)
        io.stop()
    }

    func testFailedStopAndDestroyKeepBothErrorsAndRetireGate() throws {
        let fake = Fake()
        var owner: AudioIO? = fake.makeIO()
        weak var weakOwner = owner
        try owner?.start(input: 10, output: 20)
        fake.fail = ["stop out", "destroy out"]
        owner?.stop()
        XCTAssertEqual(owner?.shutdownIssues.count, 2)
        XCTAssertTrue(owner?.pendingRemoval == true)
        owner = nil
        XCTAssertNil(weakOwner)
        XCTAssertTrue(render(fake.outputs[0]).allSatisfy { $0 == 0 })
        _ = render(fake.inputs[0])
    }

    func testRateValidationBeforeDSP() {
        for rate in [0.0, -1, .nan, .infinity, 1_000_000] {
            XCTAssertFalse(HALDriver.supportsRate(rate, input: true))
            XCTAssertFalse(HALDriver.supportsRate(rate, input: false))
        }
        XCTAssertTrue(HALDriver.supportsRate(22050, input: true))
        XCTAssertFalse(HALDriver.supportsRate(22050, input: false))
        for rate in [16000.0, 44100, 48000, 96000] {
            XCTAssertTrue(HALDriver.supportsRate(rate, input: false))
        }
    }

    func testEmptyReadDoesNotDateTheNextBlockBeforeRefill() throws {
        let fake = Fake()
        let io = fake.makeIO()
        try io.start(input: 10, output: 20)
        defer { io.stop() }
        io.outputPrefill.value = 256
        let samples = [Float](repeating: 0.5, count: 512)
        io.outputRing.write(samples, count: 512)
        _ = render(fake.outputs[0])
        _ = render(fake.outputs[0], at: 512)
        XCTAssertEqual(io.underrunEvents.value, 1)
        XCTAssertEqual(io.callbackClock.read()?.publishes, 2)
        XCTAssertEqual(io.outputClock.playback()?.anchor.publishes, 1)
        XCTAssertEqual(io.outputClock.playback()?.end, 512)
        io.outputRing.write(samples, count: 128)
        _ = render(fake.outputs[0], at: 1024)
        XCTAssertEqual(io.outputClock.playback()?.end, 512)
        io.outputRing.write(samples, count: 128)
        _ = render(fake.outputs[0], at: 1536)
        let interval = try XCTUnwrap(io.outputClock.playback())
        XCTAssertEqual(interval.runStart, 512)
        XCTAssertEqual(interval.anchor.position, 512)
        XCTAssertEqual(interval.anchor.hostTime, 2536)
        XCTAssertEqual(interval.end, 768)
        XCTAssertEqual(interval.anchor.publishes, 2)
        XCTAssertEqual(io.callbackClock.read()?.publishes, 4)
    }

    func testInterpolationStopsAtTimelineJumpAndTrim() throws {
        let fake = Fake()
        let io = fake.makeIO()
        try io.start(input: 10, output: 20)
        defer { io.stop() }
        io.outputPrefill.value = 1
        let samples = [Float](repeating: 0.5, count: 3072)
        io.outputRing.write(samples, count: 3072)
        _ = render(fake.outputs[0])
        _ = render(fake.outputs[0], at: 512)
        XCTAssertEqual(io.outputClock.playback()?.runStart, 0)
        XCTAssertEqual(io.outputClock.playback()?.end, 1024)
        _ = render(fake.outputs[0], at: 1536)
        XCTAssertEqual(io.outputClock.playback()?.runStart, 1024)
        io.outputMaxFill.value = 512
        _ = render(fake.outputs[0], at: 2048)
        XCTAssertEqual(io.trimFrames.value, 512)
        XCTAssertEqual(io.outputClock.playback()?.runStart, 2048)
        XCTAssertEqual(io.outputClock.playback()?.end, 2560)
    }

    func testFloatFormatValidation() {
        var f = AudioStreamBasicDescription()
        f.mFormatID = kAudioFormatLinearPCM
        f.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked
        f.mSampleRate = 48000
        f.mBitsPerChannel = 32
        f.mChannelsPerFrame = 2
        f.mBytesPerFrame = 8
        XCTAssertTrue(HALDriver.supports(f, rate: 48000))
        XCTAssertFalse(HALDriver.supports(f, rate: 44100))
        f.mFormatFlags |= kAudioFormatFlagIsNonInterleaved
        XCTAssertFalse(HALDriver.supports(f, rate: 48000))
        f.mBytesPerFrame = 4
        XCTAssertTrue(HALDriver.supports(f, rate: 48000))
        f.mFormatFlags |= kAudioFormatFlagIsBigEndian
        XCTAssertFalse(HALDriver.supports(f, rate: 48000))
        f.mFormatFlags = kAudioFormatFlagIsSignedInteger
        XCTAssertFalse(HALDriver.supports(f, rate: 48000))
    }
}
