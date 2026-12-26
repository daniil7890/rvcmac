import CoreAudio
import Foundation

/// Control-side operations only. The block itself never calls back into this driver.
struct HALDriver {
    struct Device {
        let uid: String
        let rate: Double
        let buffer: Int
        let latency: Int

        func verify(_ expectedUID: String?) throws {
            if let expectedUID, expectedUID != uid {
                throw AudioIOError.coreAudio("Audio device identity changed", kAudioHardwareBadDeviceError)
            }
        }
    }

    struct Registration {
        let start: () -> OSStatus
        let stop: () -> OSStatus
        let destroy: () -> OSStatus
        var running = false
    }

    let inspect: (AudioDeviceID, Bool) throws -> Device
    let register: (AudioDeviceID, Bool, @escaping AudioDeviceIOBlock) throws -> Registration
    let listen: (AudioIO) throws -> Void

    static let system = HALDriver(
        inspect: { id, input in
            let rate = AudioDevices.sampleRate(id)
            guard AudioDevices.isAlive(id) else {
                throw AudioIOError.coreAudio("Read active device sample rate", kAudioHardwareBadDeviceError)
            }
            guard supportsRate(rate, input: input) else {
                throw AudioIOError.coreAudio("Unsupported device sample rate", kAudioDeviceUnsupportedFormatError)
            }
            try validateStreams(id, input: input, rate: rate)
            let uid = AudioDevices.string(id, kAudioDevicePropertyDeviceUID) ?? "\(id)"
            return Device(uid: uid, rate: rate, buffer: AudioDevices.bufferFrameSize(id),
                          latency: AudioDevices.latencyFrames(id, input: input))
        },
        register: { id, input, block in
            var proc: AudioDeviceIOProcID?
            let status = AudioDeviceCreateIOProcIDWithBlock(&proc, id, nil, block)
            guard status == noErr, let proc else {
                throw AudioIOError.coreAudio(input ? "Create input IOProc" : "Create output IOProc",
                                             status == noErr ? kAudioHardwareUnspecifiedError : status)
            }
            return Registration(start: { AudioDeviceStart(id, proc) },
                                stop: { AudioDeviceStop(id, proc) },
                                destroy: { AudioDeviceDestroyIOProcID(id, proc) })
        },
        listen: { try $0.installListeners() })

    // VoicePipeline uses a fixed integer number of output frames per 10 ms.
    static func supportsRate(_ rate: Double, input: Bool) -> Bool {
        rate.isFinite && (8000...384000).contains(rate) &&
            (input || rate.truncatingRemainder(dividingBy: 100) == 0)
    }

    static func supports(_ format: AudioStreamBasicDescription, rate: Double) -> Bool {
        let flags = format.mFormatFlags
        let planar = flags & kAudioFormatFlagIsNonInterleaved != 0
        let channels = format.mChannelsPerFrame
        return format.mFormatID == kAudioFormatLinearPCM &&
            flags & kAudioFormatFlagIsFloat != 0 && flags & kAudioFormatFlagIsBigEndian == 0 &&
            format.mBitsPerChannel == 32 && channels > 0 &&
            UInt64(format.mBytesPerFrame) == 4 * UInt64(planar ? 1 : channels) &&
            format.mSampleRate == rate
    }

    private static func validateStreams(_ id: AudioDeviceID, input: Bool, rate: Double) throws {
        let scope = input ? kAudioObjectPropertyScopeInput : kAudioObjectPropertyScopeOutput
        var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
                                                 mScope: scope, mElement: kAudioObjectPropertyElementMain)
        let stride = UInt32(MemoryLayout<AudioStreamID>.stride)
        var size: UInt32 = 0
        var status = AudioObjectGetPropertyDataSize(id, &address, 0, nil, &size)
        guard status == noErr, size >= stride, size % stride == 0 else {
            throw AudioIOError.coreAudio("Read stream list size", status == noErr ? kAudioHardwareBadPropertySizeError : status)
        }
        var ids = [AudioStreamID](repeating: 0, count: Int(size / stride))
        status = AudioObjectGetPropertyData(id, &address, 0, nil, &size, &ids)
        guard status == noErr, size == ids.count * Int(stride) else {
            throw AudioIOError.coreAudio("Read stream list", status == noErr ? kAudioHardwareBadPropertySizeError : status)
        }
        for stream in ids {
            var a = AudioObjectPropertyAddress(mSelector: kAudioStreamPropertyVirtualFormat,
                                               mScope: kAudioObjectPropertyScopeGlobal,
                                               mElement: kAudioObjectPropertyElementMain)
            var format = AudioStreamBasicDescription()
            var bytes = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
            status = AudioObjectGetPropertyData(stream, &a, 0, nil, &bytes, &format)
            guard status == noErr else { throw AudioIOError.coreAudio("Read virtual stream format", status) }
            guard bytes == MemoryLayout<AudioStreamBasicDescription>.size, supports(format, rate: rate) else {
                throw AudioIOError.coreAudio("Validate Float32 stream", kAudioDeviceUnsupportedFormatError)
            }
        }
    }
}

/// Each registered block retains its own allocation until HAL releases the block.
/// Even a delayed or failed destroy cannot leave a dangling pointer in the callback.
final class HALScratch {
    let data: UnsafeMutablePointer<Float>
    init(_ capacity: Int) { data = .allocate(capacity: capacity) }
    deinit { data.deallocate() }
}
