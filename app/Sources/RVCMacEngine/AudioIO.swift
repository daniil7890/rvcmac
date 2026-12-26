import CoreAudio
import Foundation
import RVCMacCore
import RVCMacRT

// MARK: - Swift wrappers over the real-time primitives (see RVCMacRT/rvc_rt.h)

/// Lock-free SPSC float ring with monotonically increasing positions.
package final class SampleRing {
    fileprivate let ptr: OpaquePointer
    package init(capacity: Int) { ptr = rvc_ring_create(Int64(capacity))! }
    deinit { rvc_ring_destroy(ptr) }

    @discardableResult
    package func write(_ src: UnsafePointer<Float>, count: Int) -> Int { Int(rvc_ring_write(ptr, src, Int64(count))) }
    @discardableResult
    package func read(into dst: UnsafeMutablePointer<Float>, count: Int) -> Int { Int(rvc_ring_read(ptr, dst, Int64(count))) }
    @discardableResult
    package func skip(_ count: Int) -> Int { Int(rvc_ring_skip(ptr, Int64(count))) }
    package var available: Int { Int(rvc_ring_available(ptr)) }
    package var capacity: Int { Int(rvc_ring_capacity(ptr)) }
    package var writePosition: UInt64 { rvc_ring_write_pos(ptr) }
    package var readPosition: UInt64 { rvc_ring_read_pos(ptr) }
    package var dropped: Int { Int(rvc_ring_dropped(ptr)) }
    /// Only while no callback or worker uses the ring.
    package func reset() { rvc_ring_reset(ptr) }
}

/// Latest (stream position, host time) pair published by an audio callback.
package final class HostClock {
    fileprivate let ptr: OpaquePointer
    package init() { ptr = rvc_clock_create()! }
    deinit { rvc_clock_destroy(ptr) }
    package func publish(position: UInt64, hostTime: UInt64) { rvc_clock_publish(ptr, position, hostTime) }
    /// `publishes` counts the publishes so far, this pair included: for a clock published once per
    /// callback it is the number of callbacks that have run.
    package func read() -> (position: UInt64, hostTime: UInt64, publishes: UInt64)? {
        var p: UInt64 = 0, h: UInt64 = 0, n: UInt64 = 0
        return rvc_clock_read(ptr, &p, &h, &n) == 1 ? (p, h, n) : nil
    }
    fileprivate func publishPlayback(position: UInt64, hostTime: UInt64, runStart: UInt64, end: UInt64) {
        rvc_clock_publish_range(ptr, position, hostTime, runStart, end)
    }
    func playback() -> (anchor: (position: UInt64, hostTime: UInt64, publishes: UInt64), runStart: UInt64, end: UInt64)? {
        var p: UInt64 = 0, h: UInt64 = 0, n: UInt64 = 0, first: UInt64 = 0, end: UInt64 = 0
        guard rvc_clock_read_range(ptr, &p, &h, &n, &first, &end) == 1, first <= p, p < end else { return nil }
        return ((p, h, n), first, end)
    }
    package func reset() { rvc_clock_reset(ptr) }
}

package final class AtomicInt {
    fileprivate let ptr: OpaquePointer
    package init(_ v: Int = 0) { ptr = rvc_atomic_create(Int64(v))! }
    deinit { rvc_atomic_destroy(ptr) }
    package var value: Int {
        get { Int(rvc_atomic_load(ptr)) }
        set { rvc_atomic_store(ptr, Int64(newValue)) }
    }
    @discardableResult
    package func add(_ d: Int) -> Int { Int(rvc_atomic_add(ptr, Int64(d))) }
}

package enum HostTime {
    package static func now() -> UInt64 { rvc_host_now() }
    package static func ns(_ ticks: UInt64) -> Double { rvc_host_to_ns(ticks) }
    package static func ms(from a: UInt64, to b: UInt64) -> Double { rvc_host_delta_ms(a, b) }
}

// MARK: - Audio I/O

package enum AudioIOError: LocalizedError {
    case coreAudio(String, OSStatus)
    package var errorDescription: String? {
        switch self {
        case let .coreAudio(what, st): return "\(what) failed (OSStatus \(st))"
        }
    }
}

package enum DeviceEvent {
    case disconnected(String)
    case sampleRateChanged(String)
}

/// State only the output callback touches (mute ramp, underrun/resume ramps, trim splice).
private final class OutputCallbackState {
    var runStart: UInt64 = 0
    var nextSampleTime: Double?
    var gain: Float = 1
    var resumeLeft = 0    // A2: ramp-up samples still to play after (re)prefill
    var spliceLeft = 0    // A3: trim crossfade samples still to play
}

/// Runs a HAL IOProc on the input device and another on the output device (they may be different devices).
///
/// Real-time rules for both callbacks: no locks, no allocation, no Objective-C/Swift object
/// lookups, no I/O. They only copy samples, touch atomics and publish timestamps.
package final class AudioIO {
    private var inputID: AudioDeviceID = 0
    private var outputID: AudioDeviceID = 0
    private let driver: HALDriver
    private var inputProc: HALDriver.Registration?
    private var outputProc: HALDriver.Registration?
    private var accepting = AtomicInt()
    private static let maxFrames = 16384
    package private(set) var shutdownIssues: [String] = []
    package var pendingRemoval: Bool { inputProc != nil || outputProc != nil }

    package convenience init() { self.init(driver: .system) }
    init(driver: HALDriver) { self.driver = driver }

    private var listeners: [(AudioObjectID, AudioObjectPropertyAddress, AudioObjectPropertyListenerBlock)] = []

    /// Captured samples at the input device rate (channel 1).
    package let inputRing = SampleRing(capacity: 192_000 * 2)
    /// Processed samples at the output device rate.
    package let outputRing = SampleRing(capacity: 192_000 * 2)
    package let inputClock = HostClock()
    package let outputClock = HostClock()
    /// Published at the end of every output callback, including the silent waits for a (re)prefill,
    /// where the latency anchor above is deliberately not republished (it would claim the paused read
    /// position plays at a time it does not). One read gives the worker a consistent pair — the read
    /// position after the last completed callback and that callback's host time — which places the
    /// worker's next write on the device's callback grid. The same read carries how many callbacks
    /// have published it: a device that stalls keeps its timestamp grid but skips callbacks, so only
    /// the count says how many callbacks ran between two writes.
    package let callbackClock = HostClock()

    /// Output stays silent until this many samples are queued (prevents stutter at start).
    package let outputPrefill = AtomicInt(0)
    /// The output callback drops the oldest samples when more than this many are queued.
    package let outputMaxFill = AtomicInt(Int.max)
    package let muted = AtomicInt(0)
    private let outputStarted = AtomicInt(0)

    // counters (written by callbacks / listeners, read by the worker and UI)
    package let underrunEvents = AtomicInt(0)
    package let underrunFrames = AtomicInt(0)
    package let trimFrames = AtomicInt(0)
    package let trimEvents = AtomicInt(0)
    package let overloads = AtomicInt(0)
    package let truncatedCallbacks = AtomicInt(0)

    package private(set) var inputRate: Double = 48000
    package private(set) var outputRate: Double = 48000
    package private(set) var inputLatencyMs: Double = 0
    package private(set) var outputLatencyMs: Double = 0
    package private(set) var inputBufferFrames = 0
    package private(set) var outputBufferFrames = 0

    /// Called on the main queue.
    package var onDeviceEvent: ((DeviceEvent) -> Void)?

    deinit { stop() }

    /// Retire this generation before waiting for a worker or a synchronous HAL call.
    package func closeGate() { accepting.value = 0 }

    package func start(input: AudioDeviceID, output: AudioDeviceID,
                       inputUID: String? = nil, outputUID: String? = nil) throws {
        if pendingRemoval { stop() }
        guard !pendingRemoval else {
            throw AudioIOError.coreAudio("Previous IOProc still registered", kAudioHardwareIllegalOperationError)
        }
        shutdownIssues.removeAll()
        inputID = input
        outputID = output
        let inInfo = try driver.inspect(input, true)
        let outInfo = try driver.inspect(output, false)
        try inInfo.verify(inputUID)
        try outInfo.verify(outputUID)
        inputRate = inInfo.rate
        outputRate = outInfo.rate
        inputLatencyMs = Double(inInfo.latency) / inputRate * 1000
        outputLatencyMs = Double(outInfo.latency) / outputRate * 1000
        inputBufferFrames = inInfo.buffer
        outputBufferFrames = outInfo.buffer
        let gate = AtomicInt()
        accepting = gate
        var committed = false
        defer { if !committed { stop() } }

        inputRing.reset()
        outputRing.reset()
        inputClock.reset()
        outputClock.reset()
        callbackClock.reset()
        outputStarted.value = 0
        // silent until the engine sets real values for this session (it needs the device rate first)
        outputPrefill.value = Int.max
        outputMaxFill.value = Int.max
        for c in [underrunEvents, underrunFrames, trimFrames, trimEvents, overloads, truncatedCallbacks] { c.value = 0 }

        // Captured as plain references: no `self` lookups (weak or strong) inside the callbacks.
        let inRing = inputRing, inClock = inputClock, truncated = truncatedCallbacks
        let maxFrames = AudioIO.maxFrames
        let scratchIn = HALScratch(maxFrames)
        inputProc = try driver.register(input, true) { _, inInputData, inInputTime, _, _ in
            guard gate.value != 0 else { return }
            let sIn = scratchIn.data
            let list = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
            guard let first = list.first, let data = first.mData else { return }
            let ch = max(Int(first.mNumberChannels), 1)
            var frames = Int(first.mDataByteSize) / (4 * ch)
            if frames > maxFrames { frames = maxFrames; truncated.add(1) }
            let ts = inInputTime.pointee
            let host = ts.mFlags.contains(.hostTimeValid) ? ts.mHostTime : rvc_host_now()
            inClock.publish(position: inRing.writePosition, hostTime: host)
            let src = data.assumingMemoryBound(to: Float.self)
            if ch == 1 {
                inRing.write(src, count: frames)
            } else {
                for i in 0..<frames { sIn[i] = src[i * ch] } // channel 1 of an interleaved stream
                inRing.write(sIn, count: frames)
            }
        }

        let outRing = outputRing, outClock = outputClock
        let scratchOut = HALScratch(maxFrames)
        let heartbeat = callbackClock
        let started = outputStarted, prefill = outputPrefill, maxFill = outputMaxFill, mute = muted
        let uEvents = underrunEvents, uFrames = underrunFrames, tFrames = trimFrames, tEvents = trimEvents
        let cbState = OutputCallbackState()
        // A2/A3: 5 ms equal-power ramps and the discarded-head scratch, allocated here once,
        // never inside the callback
        let rampLen = max(1, Int(0.005 * outputRate))
        let (fadeIn, fadeOut) = Fade.curves(rampLen)
        let spliceBuffer = HALScratch(rampLen)
        // ~5 ms one-pole ramp so mute / push-to-talk never clicks
        let rampCoef = Float(1 - exp(-1 / (0.005 * outputRate)))
        outputProc = try driver.register(output, false) { _, _, _, outOutputData, inOutputTime in
            let list = UnsafeMutableAudioBufferListPointer(outOutputData)
            guard gate.value != 0 else {
                for buffer in list {
                    if let data = buffer.mData { memset(data, 0, Int(buffer.mDataByteSize)) }
                }
                return
            }
            let sOut = scratchOut.data, splice = spliceBuffer.data
            guard let first = list.first else { return }
            let ch0 = max(Int(first.mNumberChannels), 1)
            var frames = Int(first.mDataByteSize) / (4 * ch0)
            if frames > maxFrames { frames = maxFrames; truncated.add(1) }
            let ts = inOutputTime.pointee
            let host = ts.mFlags.contains(.hostTimeValid) ? ts.mHostTime : rvc_host_now()
            var got = 0
            var justPrefilled = false
            var trimmed = false
            if started.value == 0 && outRing.available >= prefill.value {
                started.value = 1
                cbState.resumeLeft = rampLen   // A2: ramp up after (re)prefill
                justPrefilled = true
            }
            if started.value != 0 {
                // written so it cannot overflow when the limit is Int.max
                let queued = outRing.available, limit = maxFill.value
                if queued > frames && queued - frames > limit {
                    let drop = queued - frames - limit
                    // A3: keep the head of the discarded region (the samples right after the
                    // last played one) to crossfade the splice
                    let keep = min(drop, rampLen)
                    _ = outRing.read(into: splice + (rampLen - keep), count: keep)
                    // pad the prefix with the first discarded sample so the fade always starts
                    // exactly at the old signal, even when the discarded region is short
                    let firstOld = splice[rampLen - keep]
                    for j in 0..<(rampLen - keep) { splice[j] = firstOld }
                    tFrames.add(outRing.skip(drop - keep) + keep)
                    tEvents.add(1)
                    trimmed = true
                    // the ramp-up from silence is already continuous; no splice on top of it
                    cbState.spliceLeft = justPrefilled ? 0 : rampLen
                }
                let firstRead = outRing.readPosition
                got = outRing.read(into: sOut, count: frames)
                if got > 0 {
                    // A silent suffix, trim or a jump in the device timeline breaks
                    // interpolation. Never publish the next position on an empty read.
                    let timed = ts.mFlags.contains(.sampleTimeValid) && ts.mFlags.contains(.hostTimeValid)
                    if justPrefilled || trimmed || !timed || cbState.nextSampleTime != ts.mSampleTime {
                        cbState.runStart = firstRead
                    }
                    cbState.nextSampleTime = timed ? ts.mSampleTime + Double(got) : nil
                    outClock.publishPlayback(position: firstRead, hostTime: host,
                                             runStart: cbState.runStart, end: firstRead + UInt64(got))
                }
                if got < frames {
                    uEvents.add(1)
                    uFrames.add(frames - got)
                }
            }
            // this callback's ring work is done: the read position is final until the next one
            heartbeat.publish(position: outRing.readPosition, hostTime: host)
            // A3: crossfade the splice (may span callbacks); applied before the underrun ramp
            // so a partial buffer continues the blend instead of jumping
            if cbState.spliceLeft > 0 && got > 0 {
                let n = min(cbState.spliceLeft, got)
                let base = rampLen - cbState.spliceLeft
                for j in 0..<n { sOut[j] = sOut[j] * fadeIn[base + j] + splice[base + j] * fadeOut[base + j] }
                cbState.spliceLeft -= n
            }
            if got < frames {
                // A2: ramp the partial buffer down to zero, then wait for a new prefill
                Fade.rampDownTail(sOut, got: got, ramp: rampLen, fadeOut: fadeOut)
                started.value = 0
                cbState.spliceLeft = 0
                cbState.resumeLeft = 0
                (sOut + got).update(repeating: 0, count: frames - got)
            }
            // A2: ramp up from silence after re-prefill (may span callbacks)
            if cbState.resumeLeft > 0 && got > 0 {
                cbState.resumeLeft -= Fade.rampUpHead(sOut, got: got, left: cbState.resumeLeft, ramp: rampLen, fadeIn: fadeIn)
            }
            let target: Float = mute.value != 0 ? 0 : 1
            var g = cbState.gain
            if g != target || target != 1 {
                for i in 0..<frames {
                    g += (target - g) * rampCoef
                    sOut[i] *= g
                }
                if abs(g - target) < 1e-4 { g = target }
                cbState.gain = g
            }
            for buffer in list {
                guard let data = buffer.mData else { continue }
                let ch = max(Int(buffer.mNumberChannels), 1)
                let dst = data.assumingMemoryBound(to: Float.self)
                let full = Int(buffer.mDataByteSize) / (4 * ch)
                let n = min(full, frames)
                if ch == 1 {
                    dst.update(from: sOut, count: n)
                    // A5: zero the tail beyond the frames we produced
                    if full > n { (dst + n).update(repeating: 0, count: full - n) }
                } else {
                    for i in 0..<n {
                        let v = sOut[i]
                        for c in 0..<ch { dst[i * ch + c] = v }
                    }
                    if full > n { (dst + n * ch).update(repeating: 0, count: (full - n) * ch) }
                }
            }
        }
        try driver.listen(self)
        // The route may have changed between the first read and listener installation.
        let currentInput = try driver.inspect(input, true)
        let currentOutput = try driver.inspect(output, false)
        try currentInput.verify(inInfo.uid)
        try currentOutput.verify(outInfo.uid)
        guard currentInput.rate == inputRate, currentOutput.rate == outputRate else {
            throw AudioIOError.coreAudio("Sample rate changed during setup", kAudioHardwareIllegalOperationError)
        }
        guard let inputRegistration = inputProc, let outputRegistration = outputProc else {
            throw AudioIOError.coreAudio("Missing IOProc", kAudioHardwareIllegalOperationError)
        }
        let inputStatus = inputRegistration.start()
        guard inputStatus == noErr else { throw AudioIOError.coreAudio("Start input device", inputStatus) }
        inputProc?.running = true
        let outputStatus = outputRegistration.start()
        guard outputStatus == noErr else { throw AudioIOError.coreAudio("Start output device", outputStatus) }
        outputProc?.running = true
        committed = true
        gate.value = 1
    }

    /// Stops and destroys both IOProcs and removes the device listeners.
    /// Contract (B4): the session figures — inputRate/outputRate, inputLatencyMs/outputLatencyMs,
    /// buffer frame sizes and all counters — are deliberately kept; the live report is built
    /// after engine.stop() and still reads them. Only start() refreshes them.
    package func stop() {
        closeGate()
        if pendingRemoval || !listeners.isEmpty { shutdownIssues.removeAll(keepingCapacity: true) }
        func record(_ operation: String, _ status: OSStatus) {
            if status != noErr {
                shutdownIssues.append(AudioIOError.coreAudio(operation, status).localizedDescription)
            }
        }
        if let proc = outputProc, proc.running {
            let status = proc.stop()
            record("Stop output", status)
            if status == noErr { outputProc?.running = false }
        }
        if let proc = inputProc, proc.running {
            let status = proc.stop()
            record("Stop input", status)
            if status == noErr { inputProc?.running = false }
        }
        removeListeners()
        if let proc = outputProc {
            let status = proc.destroy()
            record("Destroy output", status)
            if status == noErr { outputProc = nil }
        }
        if let proc = inputProc {
            let status = proc.destroy()
            record("Destroy input", status)
            if status == noErr { inputProc = nil }
        }
    }

    // MARK: device listeners (main queue, never on the audio thread)

    func installListeners() throws {
        let inName = AudioDevices.device(for: inputID)?.name ?? tr("вход")
        let outName = AudioDevices.device(for: outputID)?.name ?? tr("выход")
        var seen = Set<AudioDeviceID>()
        for (id, name, rate) in [(inputID, inName, inputRate), (outputID, outName, outputRate)] where seen.insert(id).inserted {
            try listen(id, kAudioDevicePropertyDeviceIsAlive) { [weak self] in
                if !AudioDevices.isAlive(id) { self?.onDeviceEvent?(.disconnected(name)) }
            }
            try listen(id, kAudioDevicePropertyNominalSampleRate) { [weak self] in
                let now = AudioDevices.sampleRate(id)
                if now > 0 && now != rate { self?.onDeviceEvent?(.sampleRateChanged(name)) }
            }
            try? listen(id, kAudioDeviceProcessorOverload) { [weak self] in self?.overloads.add(1) }
        }
    }

    private func listen(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector, _ handler: @escaping () -> Void) throws {
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        let gate = accepting
        let block: AudioObjectPropertyListenerBlock = { _, _ in
            if gate.value != 0 { handler() }
        }
        let status = AudioObjectAddPropertyListenerBlock(id, &addr, DispatchQueue.main, block)
        guard status == noErr else { throw AudioIOError.coreAudio("Install device listener", status) }
        listeners.append((id, addr, block))
    }

    private func removeListeners() {
        for (id, addr, block) in listeners {
            var a = addr
            let status = AudioObjectRemovePropertyListenerBlock(id, &a, DispatchQueue.main, block)
            if status != noErr {
                shutdownIssues.append(AudioIOError.coreAudio("Remove device listener", status).localizedDescription)
            }
        }
        listeners.removeAll()
    }
}
