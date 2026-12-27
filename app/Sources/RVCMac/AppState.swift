import AppKit
import AVFoundation
import CoreAudio
import CoreML
import Foundation
import RVCMacCore
import RVCMacEngine
import SwiftUI

struct ChartPoint: Identifiable {
    let id: Int
    let t: Double
    let endToEnd: Double
    let processMs: Double
}

@MainActor
final class AppState: ObservableObject {
    private let defaults = UserDefaults.standard

    // library
    @Published var voices: [VoiceInfo] = []
    @Published var voiceIssues: [String: [String]] = [:]
    @Published var selectedVoice: String = UserDefaults.standard.string(forKey: "voice") ?? "" {
        didSet {
            defaults.set(selectedVoice, forKey: "voice")
            if oldValue != selectedVoice && running && !applyingProfile { switchVoiceLive() }
        }
    }

    // latency
    @Published var blockMs: Int = UserDefaults.standard.object(forKey: "blockMs") as? Int ?? 250 {
        didSet { defaults.set(blockMs, forKey: "blockMs") }
    }
    @Published var extraMs: Int = UserDefaults.standard.object(forKey: "extraMs") as? Int ?? 500 {
        didSet { defaults.set(extraMs, forKey: "extraMs") }
    }
    @Published var crossfadeMs: Int = UserDefaults.standard.object(forKey: "crossfadeMs") as? Int ?? 100 {
        didSet { defaults.set(crossfadeMs, forKey: "crossfadeMs") }
    }
    @Published var compute: ComputeChoice = ComputeChoice(rawValue: UserDefaults.standard.string(forKey: "compute") ?? "") ?? .neuralEngine {
        didSet { defaults.set(compute.rawValue, forKey: "compute") }
    }

    // devices
    @Published var inputs: [AudioDevice] = []
    @Published var outputs: [AudioDevice] = []
    @Published var inputUID: String = UserDefaults.standard.string(forKey: "inputUID") ?? "" {
        didSet { defaults.set(inputUID, forKey: "inputUID") }
    }
    @Published var outputUID: String = UserDefaults.standard.string(forKey: "outputUID") ?? "" {
        didSet { defaults.set(outputUID, forKey: "outputUID") }
    }

    // live params
    @Published var pitch: Double = UserDefaults.standard.object(forKey: "pitch") as? Double ?? 0 {
        didSet { defaults.set(pitch, forKey: "pitch"); pushParams() }
    }
    @Published var gateDB: Double = UserDefaults.standard.object(forKey: "gateDB") as? Double ?? -60 {
        didSet { defaults.set(gateDB, forKey: "gateDB"); pushParams() }
    }
    @Published var gain: Double = UserDefaults.standard.object(forKey: "gain") as? Double ?? 1 {
        didSet { defaults.set(gain, forKey: "gain"); pushParams() }
    }
    @Published var indexRatio: Double = UserDefaults.standard.object(forKey: "indexRatio") as? Double ?? 0.5 {
        didSet { defaults.set(indexRatio, forKey: "indexRatio"); pushParams() }
    }
    @Published var protect: Double = UserDefaults.standard.object(forKey: "protect") as? Double ?? 0.33 {
        didSet { defaults.set(protect, forKey: "protect"); pushParams() }
    }
    @Published var bypass = false { didSet { pushParams() } }

    // mute / push-to-talk (applied in the output callback with a short ramp)
    @Published var muted = false { didSet { pushMute() } }
    @Published var pushToTalk: Bool = UserDefaults.standard.bool(forKey: "pushToTalk") {
        didSet { defaults.set(pushToTalk, forKey: "pushToTalk"); pushMute() }
    }
    @Published var pttHeld = false { didSet { pushMute() } }
    var effectiveMuted: Bool { muted || (pushToTalk && !pttHeld) }

    // profiles
    @Published var profiles: [Profile] = []
    @Published var activeProfileID: UUID? = UserDefaults.standard.string(forKey: "activeProfile").flatMap { UUID(uuidString: $0) } {
        didSet { defaults.set(activeProfileID?.uuidString, forKey: "activeProfile") }
    }
    private var applyingProfile = false
    private let profileStore = ProfileStore(url: RVCMacPaths.home.appendingPathComponent("profiles.json"))

    // hotkeys
    @Published var hotkeys: [HotkeyAction: Hotkey] = [:] {
        didSet { saveHotkeys(); registerHotkeys() }
    }
    @Published var hotkeyFailures: [HotkeyAction] = []

    // settings
    @Published var keepInMenuBar: Bool = UserDefaults.standard.bool(forKey: "keepInMenuBar") {
        didSet { defaults.set(keepInMenuBar, forKey: "keepInMenuBar") }
    }
    @Published var anonymizeReports: Bool = UserDefaults.standard.object(forKey: "anonymizeReports") as? Bool ?? true {
        didSet { defaults.set(anonymizeReports, forKey: "anonymizeReports") }
    }

    // converter setup
    @Published var setupRunning = false
    @Published var setupProgress: Double?
    @Published var setupPhase = ""

    // interface language (system menus follow on next launch)
    @Published var language: AppLanguage = AppLanguage(rawValue: UserDefaults.standard.string(forKey: Loc.defaultsKey) ?? "") ?? .system {
        didSet {
            defaults.set(language.rawValue, forKey: Loc.defaultsKey)
            Loc.language = Loc.resolve(language)
            switch language {
            case .system: defaults.removeObject(forKey: "AppleLanguages")
            case .ru: defaults.set(["ru"], forKey: "AppleLanguages")
            case .en: defaults.set(["en"], forKey: "AppleLanguages")
            }
            if !running && !busy { status = tr("Остановлено") }
        }
    }

    // status
    @Published var running = false
    @Published var busy = false
    private var session = EngineSession()
    /// The run button offers Stop while audio runs and while a start is still loading models.
    var canStop: Bool { running || (session.isStarting && !session.isCancelled) }
    @Published var status = tr("Остановлено")
    @Published var lastError: String?
    @Published var stats = EngineStats()
    @Published var resources = ResourceMonitor.Sample(cpuPercent: 0, memoryMB: 0, thermal: SystemProbe.thermalName())
    @Published var chart: [ChartPoint] = []
    @Published var log = ""

    // benchmark / reports
    @Published var benchRunning = false
    @Published var benchProgress = ""
    @Published var benchRuns = 3
    @Published var benchPacing = true
    @Published var benchSaveAudio = true
    @Published var benchFile: URL?
    @Published var reportFiles: [URL] = []
    @Published var lastReport: Report?
    private let benchCancel = AtomicInt(0)
    @Published private var rangeSnapshot: (voice: VoiceInfo, result: VoiceRange.Result)?
    @Published private var rangeCancel: AtomicInt?
    @Published private(set) var rangeHz: Int?
    @Published private var rangeFailure: (voice: VoiceInfo, config: LatencyConfig, message: String)?
    var rangeError: String? {
        guard let failure = rangeFailure, failure.voice == currentVoice,
              failure.config == currentConfig else { return nil }
        return failure.message
    }
    var rangeStopping: Bool { rangeCancel?.value == 1 }

    private var engine: VoiceEngine?
    private var pendingAudioCleanup: AudioIO?
    /// The teardown of the last stopped engine: the worker join and the device stop run off main
    /// (C4), and the session report is built when they are done. A start waits for it.
    private var teardown: Task<Void, Never>?
    private var converter: Process?
    private var sessionInput = ""
    private var sessionOutput = ""
    private var sessionLoadMs = 0.0
    private var lastSession: (report: Report, rows: [BlockRow])?
    private let monitor = ResourceMonitor()
    private var timer: Timer?
    private var chartCounter = 0
    private var lastUnderrunEvents = 0
    private var lastTrimEvents = 0
    private var chartStart = Date()
    private let logQueue = DispatchQueue(label: "RVCMac.log", qos: .utility)
    private var deviceListener: AudioObjectPropertyListenerBlock?

    init() {
        refreshDevices()
        refreshVoices()
        loadProfiles()
        loadHotkeys()  // didSet registers them
        HotkeyManager.shared.onEvent = { [weak self] action, pressed in
            Task { @MainActor in self?.hotkey(action, pressed: pressed) }
        }
        reportFiles = ReportStore.list()
        watchDeviceList()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tick() }
        }
    }

    // MARK: library / devices

    func refreshVoices() {
        rangeSnapshot = nil
        rangeFailure = nil
        voices = ModelLibrary.voices()
        var issues: [String: [String]] = [:]
        for v in voices {
            let i = ModelLibrary.validate(v)
            if !i.isEmpty { issues[v.name] = i }
        }
        voiceIssues = issues
        if !voices.contains(where: { $0.name == selectedVoice }) {
            applyingProfile = true
            selectedVoice = voices.first?.name ?? ""
            applyingProfile = false
        }
    }

    func refreshDevices() {
        let all = AudioDevices.all()
        inputs = all.filter { $0.inputChannels > 0 }
        outputs = all.filter { $0.outputChannels > 0 }
        if !inputs.contains(where: { $0.uid == inputUID }) {
            let def = AudioDevices.defaultDevice(input: true)
            inputUID = inputs.first(where: { $0.id == def })?.uid ?? inputs.first?.uid ?? ""
        }
        if !outputs.contains(where: { $0.uid == outputUID }) {
            let blackhole = outputs.first { $0.name.localizedCaseInsensitiveContains("BlackHole") }
            let def = AudioDevices.defaultDevice(input: false)
            outputUID = blackhole?.uid ?? outputs.first(where: { $0.id == def })?.uid ?? outputs.first?.uid ?? ""
        }
    }

    private func watchDeviceList() {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            Task { @MainActor in
                guard let self, !self.running else { return }
                self.refreshDevices()
            }
        }
        if AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &addr, DispatchQueue.main, block) == noErr {
            deviceListener = block
        }
    }

    var currentVoice: VoiceInfo? { voices.first { $0.name == selectedVoice } }
    var currentKey: String { LatencyConfig.key(block: blockMs, extra: extraMs, crossfade: crossfadeMs) }
    /// Only index-capable synth builds (phoneFrames set) are usable; older builds need "Собрать".
    var currentConfig: LatencyConfig? { config(for: currentVoice) }
    func config(for voice: VoiceInfo?) -> LatencyConfig? {
        voice?.configs.values.first { $0.key == currentKey && $0.phoneFrames != nil }
    }

    // MARK: engine

    private var engineParams: EngineParams {
        var p = EngineParams()
        p.pitch = Int(pitch.rounded())
        p.gateDB = Float(gateDB)
        p.gain = Float(gain)
        p.bypass = bypass
        p.indexRatio = Float(indexRatio)
        p.protect = Float(protect)
        return p
    }

    private func pushParams() {
        engine?.params = engineParams
    }

    private func pushMute() {
        engine?.muted = effectiveMuted
    }

    func toggle() {
        canStop ? stop() : start()
    }

    func start() {
        guard !rangeRunning else { appendLog(tr("Дождись окончания текущей операции.")); return }
        guard !benchRunning else { appendLog(tr("Дождись окончания бенчмарка.")); return }
        guard let voice = currentVoice else { appendLog(tr("Нет выбранного голоса — импортируй модель.")); return }
        guard let cfg = currentConfig else { appendLog(tr("Для этих настроек задержки модель ещё не сконвертирована.")); return }
        guard let input = inputs.first(where: { $0.uid == inputUID }),
              let output = outputs.first(where: { $0.uid == outputUID }) else {
            appendLog(tr("Выбери устройства ввода и вывода.")); return
        }
        if input.uid == output.uid && AudioDevices.isVirtual(input.id) {
            // a virtual loopback device as both input and output feeds our output straight back in
            appendLog(trf("Вход и выход — одно виртуальное устройство (%@): звук пойдёт по кругу. Выбери физический микрофон.", "\(input.name)"))
            return
        }
        guard let token = session.begin() else { return }
        busy = true
        lastError = nil
        status = tr("Загрузка моделей (первый раз Neural Engine компилирует их до минуты)…")
        let units = compute.units
        let computeName = compute.rawValue
        let pending = teardown
        Task.detached(priority: .userInitiated) {
            // a teardown in flight still holds the device and the old worker: wait for it off main, so
            // a slow one neither freezes the UI nor overlaps this start (C2/C4)
            await pending?.value
            if let previous = await MainActor.run(body: { self.pendingAudioCleanup }) {
                // A failed destroy keeps the old callbacks gated. Retry off main
                // before creating any new registrations, even for a new engine.
                previous.stop()
                let released = await MainActor.run {
                    if !previous.pendingRemoval { self.pendingAudioCleanup = nil }
                    guard !previous.pendingRemoval, self.session.isCurrent(token) else {
                        if self.session.isCurrent(token) {
                            self.lastError = previous.shutdownIssues.last
                            self.status = tr("Не удалось освободить аудиоустройство")
                            self.appendLog(self.status)
                        }
                        self.finishStart(token, started: nil)
                        return false
                    }
                    return true
                }
                guard released else { return }
            }
            guard await MainActor.run(body: {
                if self.session.isCurrent(token) { return true }
                self.finishStart(token, started: nil)
                return false
            }) else { return }
            let granted = await AVCaptureDevice.requestAccess(for: .audio)
            guard granted else {
                await MainActor.run {
                    if self.session.isCurrent(token) {
                        self.status = tr("Нет доступа к микрофону")
                        self.appendLog(tr("Разреши микрофон: Системные настройки → Конфиденциальность → Микрофон → RVCMac."))
                    }
                    self.finishStart(token, started: nil)
                }
                return
            }
            do {
                let t0 = Date()
                let loaded = try LoadedVoice(voice: voice, config: cfg, units: units)
                let engine = VoiceEngine(model: loaded)
                // AppState outlives the engine, so releases from the engine's deinit are logged too
                engine.releaser.log = { [weak app = self] s in Task { @MainActor in app?.appendLogStamped(s) } }
                let loadTime = Date().timeIntervalSince(t0)
                guard await MainActor.run(body: {
                    guard self.session.isCurrent(token) else {
                        self.finishStart(token, started: nil)
                        return false
                    }
                    self.status = tr("Прогрев моделей…")
                    return true
                }) else { return }
                _ = try AudioDevices.check(input.id, input: true, expectedUID: input.uid)
                let outInfo = try AudioDevices.check(output.id, input: false, expectedUID: output.uid)
                let warmMs = try engine.prepare(outputRate: outInfo.rate)
                await MainActor.run {
                    guard self.session.isCurrent(token) else {
                        // Stop was pressed while the models were loading: this engine must never go live
                        engine.stop()
                        self.finishStart(token, started: nil)
                        return
                    }
                    var started: EngineSession.Devices?
                    engine.onStats = { [weak engine] s in
                        Task { @MainActor in
                            guard EngineSession.isCurrent(engine, engine: self.engine) else { return }   // late stats from a released engine
                            self.receive(s)
                        }
                    }
                    engine.onError = { [weak engine] msg in Task { @MainActor in self.fail(msg, from: engine) } }
                    engine.onWatchdog = { [weak app = self] message in
                        Task { @MainActor in app?.appendLogStamped(message) }
                    }
                    engine.onModelSwitched = { name, ms in
                        Task { @MainActor in self.appendLog(String(format: tr("Голос переключён на %@ за %.0f мс (с ожиданием границы блока)."), name, ms)) }
                    }
                    engine.io.onDeviceEvent = { [weak engine, weak app = self] ev in
                        Task { @MainActor in app?.deviceEvent(ev, from: engine) }
                    }
                    self.engine = engine
                    self.lastUnderrunEvents = 0
                    self.lastTrimEvents = 0
                    self.pushParams()
                    self.pushMute()
                    do {
                        // A numeric HAL ID can now belong to a different device after warm-up.
                        guard self.inputUID == input.uid, self.outputUID == output.uid,
                              AudioDevices.device(for: input.id)?.uid == input.uid,
                              AudioDevices.device(for: output.id)?.uid == output.uid else {
                            throw AudioIOError.coreAudio("Selected device unavailable", kAudioHardwareBadDeviceError)
                        }
                        self.applyDevInputBuffer(input.id)
                        self.applyDevOutputBuffer(output.id)
                        try engine.start(input: input.id, output: output.id, inputUID: input.uid, outputUID: output.uid)
                        started = EngineSession.Devices(inputUID: input.uid, outputUID: output.uid,
                                                        inputRate: engine.io.inputRate, outputRate: engine.io.outputRate)
                        self.running = true
                        self.sessionInput = input.name
                        self.sessionOutput = output.name
                        self.sessionLoadMs = loadTime * 1000
                        self.monitor.reset()
                        self.chart.removeAll()
                        self.chartStart = Date()
                        self.status = trf("Работает: %@ · %@ → %@", "\(voice.name)", "\(input.name)", "\(output.name)")
                        // stamped: monitor.reset() above starts the resource trace, this anchors it in wall time
                        self.appendLogStamped(String(format: tr("Модели загружены за %.1f с (%@), прогрев %.0f мс. Устройства: вход %.1f мс, выход %.1f мс по данным Core Audio."),
                                              loadTime, computeName, warmMs, engine.io.inputLatencyMs, engine.io.outputLatencyMs))
                    } catch {
                        self.engine = nil
                        if engine.io.pendingRemoval { self.pendingAudioCleanup = engine.io }
                        for issue in engine.io.shutdownIssues { self.appendLog(issue) }
                        self.status = tr("Ошибка запуска аудио")
                        self.lastError = error.localizedDescription
                        self.appendLog(trf("Аудио: %@", "\(error.localizedDescription)"))
                    }
                    self.finishStart(token, started: started)
                }
            } catch {
                await MainActor.run {
                    if self.session.isCurrent(token) {
                        let audioError = error is AudioIOError
                        self.status = audioError ? tr("Ошибка запуска аудио") : tr("Ошибка загрузки модели")
                        self.lastError = error.localizedDescription
                        self.appendLog(audioError ? trf("Аудио: %@", error.localizedDescription)
                                                  : trf("Модель: %@", error.localizedDescription))
                    }
                    self.finishStart(token, started: nil)
                }
            }
        }
    }

    private func finishStart(_ token: EngineSession.Token, started: EngineSession.Devices?) {
        busy = false
        if session.finish(token, started: started, current: selectedDevices()) {
            appendLog(tr("Устройства изменились во время загрузки — перезапускаю аудио."))
            restart()
        }
    }

    /// The selected devices at their current rates (0 if a device is gone).
    private func selectedDevices() -> EngineSession.Devices {
        let input = inputs.first { $0.uid == inputUID }
        let output = outputs.first { $0.uid == outputUID }
        return EngineSession.Devices(inputUID: inputUID, outputUID: outputUID,
                                     inputRate: input.map { AudioDevices.sampleRate($0.id) } ?? 0,
                                     outputRate: output.map { AudioDevices.sampleRate($0.id) } ?? 0)
    }

    func stop() {
        session.cancel()   // a start still loading must not go live after this
        if let engine {
            engine.io.closeGate()
            // take the device figures before stopping: the report must not depend on
            // io.stop() preserving them (B4)
            let device = (engine.io.inputRate, engine.io.outputRate, engine.io.inputLatencyMs, engine.io.outputLatencyMs,
                          engine.io.inputBufferFrames, engine.io.outputBufferFrames)
            // the worker join and the device teardown can block for seconds (a hung inference, a dead
            // device), so they run off main (C4); the report is built once they are done, so it still
            // sees every block and nothing competes for the recorder
            teardown = Task { @MainActor [weak self] in
                await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                    engine.stop { c.resume() }
                }
                guard let self else { return }
                if engine.io.pendingRemoval { self.pendingAudioCleanup = engine.io }
                for issue in engine.io.shutdownIssues { self.appendLog(issue) }
                if !self.session.isStarting {
                    if let issue = engine.io.shutdownIssues.last {
                        self.lastError = issue
                        self.status = tr("Ошибка остановки аудио")
                    } else if self.status == tr("Остановка аудио…") {
                        self.status = tr("Остановлено")
                    }
                }
                self.lastSession = self.makeLiveReport(engine, device: device)
                if let r = self.lastSession?.report { self.appendLog(self.summaryLine(r)) }
                self.teardown = nil
            }
        }
        engine = nil
        running = false
        pttHeld = false
        status = teardown == nil ? tr("Остановлено") : tr("Остановка аудио…")
    }

    /// Quit once the teardown is done: the device is released and the session summary reaches the
    /// log before the process goes away.
    func quit() {
        if rangeRunning { stopRange() }
        stop()
        let pending = teardown
        Task { @MainActor in
            await pending?.value
            NSApp.terminate(nil)
        }
    }

    /// Dev-only: force the device buffer size (UserDefaults keys "inputBufferFrames" /
    /// "outputBufferFrames") so A2/A3 can be checked live on 64/128-frame buffers.
    /// Unset by default: no change. The property is device-global and is NOT restored on
    /// stop; a Bool written via `defaults` bridges to 1, which the driver clamps (in the log).
    private func applyDevOutputBuffer(_ device: AudioDeviceID) {
        guard let want = defaults.object(forKey: "outputBufferFrames") as? Int, want > 0 else { return }
        let (st, actual, gst) = Self.setBufferFrames(device, scope: kAudioObjectPropertyScopeOutput, want: want)
        let actualText = gst == noErr ? "\(actual)" : "n/a (get \(gst))"
        appendLog(trf("Выходной буфер (dev): запрошено %@ фреймов, фактически %@ (OSStatus %@).", "\(want)", actualText, "\(st)"))
    }

    private func applyDevInputBuffer(_ device: AudioDeviceID) {
        guard let want = defaults.object(forKey: "inputBufferFrames") as? Int, want > 0 else { return }
        let (st, actual, gst) = Self.setBufferFrames(device, scope: kAudioObjectPropertyScopeInput, want: want)
        let actualText = gst == noErr ? "\(actual)" : "n/a (get \(gst))"
        appendLog(trf("Входной буфер (dev): запрошено %@ фреймов, фактически %@ (OSStatus %@).", "\(want)", actualText, "\(st)"))
    }

    private static func setBufferFrames(_ device: AudioDeviceID, scope: AudioObjectPropertyScope, want: Int) -> (OSStatus, UInt32, OSStatus) {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyBufferFrameSize,
                                              mScope: scope,
                                              mElement: kAudioObjectPropertyElementMain)
        var frames = UInt32(clamping: want)
        let st = AudioObjectSetPropertyData(device, &addr, 0, nil, UInt32(MemoryLayout<UInt32>.size), &frames)
        var actual: UInt32 = 0
        var size = UInt32(MemoryLayout<UInt32>.size)
        let gst = AudioObjectGetPropertyData(device, &addr, 0, nil, &size, &actual)
        return (st, actual, gst)
    }

    private func restart() {
        stop()
        start()
    }

    private func fail(_ msg: String, from source: VoiceEngine?) {
        appendLog(msg)
        guard EngineSession.isCurrent(source, engine: engine) else { return }   // a late error from a stopped engine
        lastError = msg
        stop()
        status = tr("Остановлено из-за ошибки")
    }

    private func deviceEvent(_ ev: DeviceEvent, from source: VoiceEngine?) {
        guard EngineSession.isCurrent(source, engine: engine) else { return }   // a late event from a stopped engine
        if session.isStarting {
            session.noteDeviceChange()
            return
        }
        switch ev {
        case let .disconnected(name):
            fail(trf("Устройство «%@» отключилось. Обработка остановлена.", "\(name)"), from: source)
            refreshDevices()
        case let .sampleRateChanged(name):
            appendLog(trf("У «%@» сменилась частота дискретизации — перезапускаю аудио.", "\(name)"))
            restart()
        }
    }

    private func receive(_ s: EngineStats) {
        stats = s
        // event markers with wall-clock timestamps, checked here on main (never in the callback),
        // so underruns/trims can be correlated with the resource trace and exports
        let c = s.counters
        if c.underrunEvents > lastUnderrunEvents {
            appendLogStamped(trf("Underrun: +%@ событий (всего %@).", "\(c.underrunEvents - lastUnderrunEvents)", "\(c.underrunEvents)"))
            lastUnderrunEvents = c.underrunEvents
        }
        if c.trimEvents > lastTrimEvents {
            appendLogStamped(trf("Подрезка очереди: +%@ событий (всего %@).", "\(c.trimEvents - lastTrimEvents)", "\(c.trimEvents)"))
            lastTrimEvents = c.trimEvents
        }
        guard s.endToEnd.count > 0 || s.processMs > 0 else { return }
        chartCounter += 1
        chart.append(ChartPoint(id: chartCounter, t: Date().timeIntervalSince(chartStart),
                                endToEnd: s.endToEnd.count > 0 ? s.endToEnd.p50 : .nan, processMs: s.processMs))
        if chart.count > 400 { chart.removeFirst(chart.count - 400) }
    }

    private func tick() {
        if let s = monitor.sample() { resources = s }
    }

    /// Switches the voice without stopping audio (same latency settings): the new models are
    /// prepared in the background and the SOLA crossfade blends the voices.
    private func switchVoiceLive() {
        guard let engine, let voice = currentVoice else { return }
        guard let cfg = config(for: voice) else {
            appendLog(trf("У «%@» нет сборки %@ — переключение на лету невозможно. Останови и нажми «Собрать».", "\(voice.name)", "\(currentKey)"))
            revertVoiceSelection(to: engine)
            return
        }
        let units = compute.units
        let source = engine
        appendLog(trf("Готовлю голос %@…", "\(voice.name)"))
        Task.detached(priority: .userInitiated) {
            do {
                let loaded = try LoadedVoice(voice: voice, config: cfg, units: units)
                let warmMs = try engine.switchModel(to: loaded)
                await MainActor.run {
                    // warmMs == 0: superseded/cancelled; after Stop the log would be noise
                    guard warmMs > 0, EngineSession.isCurrent(source, engine: self.engine) else { return }
                    self.appendLogStamped(trf("Голос %@ прогрет за %.0f мс (до передачи воркеру).", voice.name, warmMs))
                }
            } catch {
                await MainActor.run {
                    self.appendLog(trf("Переключение голоса: %@", "\(error.localizedDescription)"))
                    // a failure after Stop must not overwrite the user's pick with a dead engine's voice
                    guard EngineSession.isCurrent(source, engine: self.engine) else { return }
                    self.revertVoiceSelection(to: engine)
                }
            }
        }
    }

    /// Keeps the picker in sync with what is actually playing after a failed switch.
    private func revertVoiceSelection(to engine: VoiceEngine) {
        applyingProfile = true
        selectedVoice = engine.currentModel.voice.name
        applyingProfile = false
    }

    // MARK: profiles

    var activeProfile: Profile? { profiles.first { $0.id == activeProfileID } }

    private func currentAsProfile(name: String, id: UUID = UUID()) -> Profile {
        Profile(id: id, name: name, voice: selectedVoice, blockMs: blockMs, extraMs: extraMs, crossfadeMs: crossfadeMs,
                compute: compute.rawValue, pitch: pitch, gateDB: gateDB, gain: gain, indexRatio: indexRatio, protect: protect)
    }

    func saveProfile(named name: String) {
        let trimmed = name.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return }
        if let i = profiles.firstIndex(where: { $0.name == trimmed }) {
            profiles[i] = currentAsProfile(name: trimmed, id: profiles[i].id)
            activeProfileID = profiles[i].id
        } else {
            let p = currentAsProfile(name: trimmed)
            profiles.append(p)
            activeProfileID = p.id
        }
        persistProfiles()
    }

    func updateActiveProfile() {
        guard let p = activeProfile else { return }
        saveProfile(named: p.name)
    }

    func deleteActiveProfile() {
        guard let id = activeProfileID else { return }
        profiles.removeAll { $0.id == id }
        activeProfileID = nil
        persistProfiles()
    }

    private func loadProfiles() {
        do {
            profiles = try profileStore.load()
        } catch {
            // a file the store cannot read must survive: move it aside instead of letting the next
            // save overwrite it, and say where it went
            let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
            let aside = profileStore.url.deletingLastPathComponent()
                .appendingPathComponent("profiles.corrupt-\(stamp).json")
            do {
                try FileManager.default.moveItem(at: profileStore.url, to: aside)
                appendLog(trf("Профили не прочитаны (%@). Файл сохранён как %@.",
                              "\(error.localizedDescription)", "\(aside.lastPathComponent)"))
            } catch let moveError {
                appendLog(trf("Профили не прочитаны (%@); переименовать файл не удалось (%@), сохранение профилей заблокировано.",
                              "\(error.localizedDescription)", "\(moveError.localizedDescription)"))
            }
            profiles = []
        }
    }

    private func persistProfiles() {
        do { try profileStore.save(profiles) } catch { appendLog(trf("Профили: %@", "\(error.localizedDescription)")) }
    }

    func applyProfile(_ p: Profile) {
        guard !rangeRunning else { appendLog(tr("Дождись окончания текущей операции.")); return }
        let before = currentAsProfile(name: "")
        let needsRestart = running && (p.latencyKey != before.latencyKey || p.compute != before.compute)
        let voiceChanged = p.voice != selectedVoice
        applyingProfile = true
        if voices.contains(where: { $0.name == p.voice }) {
            selectedVoice = p.voice
        } else {
            appendLog(trf("В профиле «%@» голос %@, но его нет в библиотеке.", "\(p.name)", "\(p.voice)"))
        }
        blockMs = p.blockMs
        extraMs = p.extraMs
        crossfadeMs = p.crossfadeMs
        compute = ComputeChoice(rawValue: p.compute) ?? compute
        pitch = p.pitch
        gateDB = p.gateDB
        gain = p.gain
        indexRatio = p.indexRatio
        protect = p.protect
        applyingProfile = false
        activeProfileID = p.id
        if running {
            if needsRestart {
                appendLog(trf("Профиль «%@» меняет задержку или вычисления — перезапуск.", "\(p.name)"))
                restart()
            } else if voiceChanged {
                switchVoiceLive()
            }
        }
    }

    func nextProfile() {
        guard !profiles.isEmpty else { return }
        let i = profiles.firstIndex { $0.id == activeProfileID } ?? -1
        applyProfile(profiles[(i + 1) % profiles.count])
    }

    // MARK: hotkeys

    private func loadHotkeys() {
        if let data = defaults.data(forKey: "hotkeys"), let map = try? JSONDecoder().decode([String: Hotkey].self, from: data) {
            var m: [HotkeyAction: Hotkey] = [:]
            for (k, v) in map { if let a = HotkeyAction(rawValue: k) { m[a] = v } }
            hotkeys = m
        } else {
            hotkeys = Hotkey.defaults
        }
    }

    private func saveHotkeys() {
        let map = Dictionary(uniqueKeysWithValues: hotkeys.map { ($0.key.rawValue, $0.value) })
        if let data = try? JSONEncoder().encode(map) { defaults.set(data, forKey: "hotkeys") }
    }

    private func registerHotkeys() {
        hotkeyFailures = HotkeyManager.shared.register(hotkeys)
        if !hotkeyFailures.isEmpty {
            appendLog(tr("Не удалось назначить: ") + hotkeyFailures.map(\.title).joined(separator: ", ") + tr(" (сочетание занято)."))
        }
    }

    func resetHotkeys() { hotkeys = Hotkey.defaults }

    private func hotkey(_ action: HotkeyAction, pressed: Bool) {
        switch action {
        case .pushToTalk:
            pttHeld = pressed
        case .toggleRun where pressed:
            if !busy || canStop { toggle() }
        case .mute where pressed:
            muted.toggle()
        case .bypass where pressed:
            bypass.toggle()
        case .nextProfile where pressed:
            nextProfile()
        default:
            break
        }
    }

    // MARK: reports

    /// `device` carries the rates, latencies and buffer sizes captured before the engine was
    /// stopped; nil reads them live (export while running).
    private func makeLiveReport(_ engine: VoiceEngine,
                                device: (inputRate: Double, outputRate: Double, inputLatencyMs: Double, outputLatencyMs: Double,
                                         inputBufferFrames: Int, outputBufferFrames: Int)? = nil) -> (report: Report, rows: [BlockRow]) {
        let device = device ?? (engine.io.inputRate, engine.io.outputRate, engine.io.inputLatencyMs, engine.io.outputLatencyMs,
                                engine.io.inputBufferFrames, engine.io.outputBufferFrames)
        let rows = engine.sessionRows()
        let model = engine.currentModel
        let cfg = model.config
        var config = Report.ConfigInfo(compute: compute.rawValue, blockMs: cfg.blockMs, extraMs: cfg.extraMs, crossfadeMs: cfg.crossfadeMs,
                                       inputRate: device.inputRate, outputRate: device.outputRate,
                                       pitch: Int(pitch.rounded()), indexRatio: indexRatio, protect: protect, gateDB: gateDB)
        config.pitchTracker = model.tracker.rawValue
        config.inputBufferFrames = device.inputBufferFrames
        config.outputBufferFrames = device.outputBufferFrames
        if !anonymizeReports {
            config.inputDevice = sessionInput
            config.outputDevice = sessionOutput
        }
        let wall = Date().timeIntervalSince(engine.sessionStarted)
        let inferred = rows.filter { $0.flags.inferred }
        let totalMs = inferred.reduce(0) { $0 + $1.stages[Stage.total.rawValue] }
        let audioSec = Double(rows.count) * Double(cfg.blockMs) / 1000
        let run = Report.RunSummary(index: 1, blocks: rows.count, inferredBlocks: inferred.count, wallSeconds: wall,
                                    audioSeconds: audioSec, realTimeFactor: audioSec > 0 ? totalMs / 1000 / audioSec : 0,
                                    stages: ReportMath.stageDistributions(rows))
        var counters = engine.counters(rows: rows)
        counters.errors = lastError == nil ? 0 : 1
        var notes = [
            tr("Полная задержка = конвейер (захват последнего сэмпла блока → воспроизведение первого сэмпла результата) + алгоритмическая (блок + кроссфейд + SOLA − смещение) + задержки устройств по данным Core Audio."),
            tr("Задержка ресемплера AVAudioConverter (единицы мс) не учитывается."),
        ]
        if counters.modelSwitches > 0 { notes.append(trf("Голос переключался во время сессии: %@ раз.", "\(counters.modelSwitches)")) }
        var report = Report(kind: .live, createdAt: Date(), appVersion: SystemProbe.appVersion,
                            system: SystemProbe.info(thermalStart: monitor.samples.first?.thermal ?? SystemProbe.thermalName()),
                            model: Report.ModelInfo(name: model.voice.name, version: model.voice.version, sampleRate: model.voice.sr,
                                                    indexVectors: model.voice.index?.count),
                            config: config,
                            coldStart: Report.ColdStart(loadMs: sessionLoadMs, firstBlockMs: rows.first(where: { $0.flags.inferred })?.stages[Stage.total.rawValue] ?? .nan),
                            stages: ReportMath.stageDistributions(rows),
                            latency: ReportMath.latency(rows, deviceInputMs: device.inputLatencyMs, deviceOutputMs: device.outputLatencyMs),
                            runs: [run], counters: counters, resources: monitor.summary, notes: notes)
        report.resourceTrace = monitor.samples.map { Report.ResourceSample(t: $0.t, memoryMB: $0.memoryMB, cpuPercent: $0.cpuPercent) }
        return (report, rows)
    }

    private func summaryLine(_ r: Report) -> String {
        var s = trf("Сессия: %@ блоков", "\(r.counters.blocks)")
        if let l = r.latency, l.endToEnd.count > 0 {
            s += String(format: tr(", задержка p50 %.0f / p95 %.0f / p99 %.0f мс"), l.endToEnd.p50, l.endToEnd.p95, l.endToEnd.p99)
        }
        if let t = r.stages[Stage.total.key], t.count > 0 {
            s += String(format: tr(", обработка блока p95 %.0f мс"), t.p95)
        }
        s += ", underrun \(r.counters.underrunEvents)."
        return s
    }

    var canExportSession: Bool { engine != nil || lastSession != nil }

    func exportSessionReport() {
        let pending = teardown
        let live = engine
        Task.detached(priority: .utility) {
            // a teardown in flight must finish first: its report is the session being exported
            await pending?.value
            let snapshot = await MainActor.run { live.map { self.makeLiveReport($0) } ?? self.lastSession }
            guard let snapshot else {
                await MainActor.run { self.appendLog(tr("Нет данных сессии — запусти обработку.")) }
                return
            }
            do {
                let url = try ReportStore.save(snapshot.report, rows: snapshot.rows)
                await MainActor.run {
                    self.lastReport = snapshot.report
                    self.reportFiles = ReportStore.list()
                    // stamped: the export marker anchors the resource trace in time
                    self.appendLogStamped(trf("Отчёт сохранён: %@ (+ .csv)", "\(url.path)"))
                }
            } catch {
                await MainActor.run { self.appendLog(trf("Отчёт: %@", "\(error.localizedDescription)")) }
            }
        }
    }

    // MARK: offline voice range

    var canCheckRange: Bool {
        !running && !busy && !benchRunning && !session.isStarting && teardown == nil && currentConfig != nil
    }

    var rangeRunning: Bool { rangeCancel != nil }

    var rangeResult: VoiceRange.Result? {
        guard let saved = rangeSnapshot, saved.voice == currentVoice,
              saved.result.configuration == currentKey else { return nil }
        return saved.result
    }

    func checkRange() {
        guard canCheckRange, let voice = currentVoice, let cfg = currentConfig else { return }
        let cancel = AtomicInt()
        rangeCancel = cancel
        rangeSnapshot = nil
        rangeFailure = nil
        rangeHz = nil
        busy = true
        Task.detached(priority: .userInitiated) {
            do {
                let report = try VoiceRange.run(voice: voice, config: cfg, progress: { hz in
                    Task { @MainActor in
                        guard self.rangeCancel === cancel, cancel.value == 0 else { return }
                        self.rangeHz = hz
                    }
                }, isCancelled: { cancel.value != 0 })
                await MainActor.run {
                    guard self.rangeCancel === cancel else { return }
                    if cancel.value == 0, self.currentVoice == voice, self.currentConfig == cfg {
                        self.rangeSnapshot = (voice, report)
                    }
                    self.finishRange()
                }
            } catch {
                await MainActor.run {
                    guard self.rangeCancel === cancel else { return }
                    if cancel.value == 0 { self.rangeFailure = (voice, cfg, error.localizedDescription) }
                    self.finishRange()
                }
            }
        }
    }

    func stopRange() {
        rangeCancel?.value = 1
        rangeHz = nil
    }

    private func finishRange() {
        rangeCancel = nil
        rangeHz = nil
        busy = false
    }

    func chooseBenchmarkFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.audio]
        panel.message = tr("Аудиофайл для бенчмарка (wav, aiff, m4a, mp3…)")
        if panel.runModal() == .OK { benchFile = panel.url }
    }

    func runBenchmark() {
        guard !running else { appendLog(tr("Останови обработку: бенчмарк и live-режим делят Neural Engine.")); return }
        guard !busy else { appendLog(tr("Дождись окончания текущей операции.")); return }
        guard let voice = currentVoice, let cfg = currentConfig else { appendLog(tr("Выбери голос с собранной конфигурацией.")); return }
        var options = BenchmarkOptions()
        options.sourceURL = benchFile
        options.runs = max(1, benchRuns)
        options.realtimePacing = benchPacing
        options.saveOutput = benchSaveAudio
        let compute = self.compute
        let params = engineParams
        let cancel = benchCancel
        cancel.value = 0
        benchRunning = true
        benchProgress = tr("Старт…")
        appendLog(trf("Бенчмарк: %@, %@, %@, прогонов %@, %@.", "\(voice.name)", "\(cfg.key)", "\(compute.rawValue)", "\(options.runs)", benchFile?.lastPathComponent ?? tr("синтетический сигнал")))
        Task.detached(priority: .userInitiated) {
            do {
                let result = try BenchmarkRunner.run(voice: voice, config: cfg, compute: compute, params: params, options: options,
                                                     progress: { msg in Task { @MainActor in self.benchProgress = msg } },
                                                     isCancelled: { cancel.value != 0 })
                let url = try ReportStore.save(result.report, rows: result.rows,
                                               audio: options.saveOutput ? result.output : nil, sampleRate: options.outputRate)
                await MainActor.run {
                    self.benchRunning = false
                    self.benchProgress = tr("Готово")
                    self.lastReport = result.report
                    self.reportFiles = ReportStore.list()
                    self.appendLog(self.benchmarkLine(result.report))
                    self.appendLog(trf("Отчёт: %@", "\(url.path)"))
                }
            } catch {
                await MainActor.run {
                    self.benchRunning = false
                    self.benchProgress = error.localizedDescription
                    self.appendLog(trf("Бенчмарк: %@", "\(error.localizedDescription)"))
                }
            }
        }
    }

    func cancelBenchmark() { benchCancel.value = 1 }

    private func benchmarkLine(_ r: Report) -> String {
        var s = tr("Бенчмарк готов")
        if let c = r.coldStart { s += String(format: tr(": загрузка %.0f мс, первый блок %.0f мс"), c.loadMs, c.firstBlockMs) }
        if let t = r.stages[Stage.total.key] {
            s += String(format: tr("; блок p50 %.1f / p95 %.1f / p99 %.1f мс"), t.p50, t.p95, t.p99)
        }
        let rtf = r.runs.map(\.realTimeFactor)
        if !rtf.isEmpty { s += String(format: "; RTF %.2f", rtf.reduce(0, +) / Double(rtf.count)) }
        return s + "."
    }

    func refreshReports() { reportFiles = ReportStore.list() }

    func revealReports() {
        try? FileManager.default.createDirectory(at: ReportStore.directory, withIntermediateDirectories: true)
        NSWorkspace.shared.activateFileViewerSelecting([ReportStore.directory])
    }

    // MARK: converter

    func importModel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = []
        panel.allowsOtherFileTypes = true
        panel.canChooseDirectories = false
        panel.message = tr("Выбери RVC-модель (.pth или .safetensors)")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let ext = url.pathExtension.lowercased()
        guard ext == "pth" || ext == "safetensors" else { appendLog(tr("Нужен файл .pth или .safetensors")); return }
        runConverter(["import", "--model", url.path] + latencyArgs())
    }

    func addIndex() {
        guard let v = currentVoice else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = []
        panel.allowsOtherFileTypes = true
        panel.message = trf("Выбери .index для голоса %@ (added_*.index)", "\(v.name)")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard url.pathExtension.lowercased() == "index" else { appendLog(tr("Нужен файл .index")); return }
        runConverter(["index", "--name", v.name, "--index", url.path])
    }

    func convertCurrentConfig() {
        guard let v = currentVoice else { return }
        runConverter(["config", "--name", v.name] + latencyArgs())
    }

    private func latencyArgs() -> [String] {
        ["--block-ms", "\(blockMs)", "--extra-ms", "\(extraMs)", "--crossfade-ms", "\(crossfadeMs)"]
    }

    // MARK: converter environment (installed on first use)

    var converterReady: Bool { ConverterSetup.isReady }

    /// Runs `then` once the converter environment exists, installing it first (after asking) if needed.
    private func ensureConverter(then: @escaping () -> Void) {
        if converterReady { then(); return }
        guard !setupRunning else { return }
        let alert = NSAlert()
        alert.messageText = tr("Нужен конвертер моделей")
        alert.informativeText = tr("Чтобы превращать RVC-модели в формат Core ML, RVCMac один раз скачает Python и библиотеки (около 1 ГБ, ещё ~400 МБ весов при первой конвертации). Всё хранится в папке приложения, звук никуда не отправляется.")
        alert.addButton(withTitle: tr("Скачать и установить"))
        alert.addButton(withTitle: tr("Отмена"))
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        installConverter(then: then)
    }

    func installConverter(then: (() -> Void)? = nil) {
        guard !setupRunning, !rangeRunning else { return }
        if running { stop() }
        setupRunning = true
        busy = true
        setupProgress = 0
        setupPhase = tr("Подготовка…")
        appendLog(trf("Установка конвертера в %@", ConverterSetup.venvDir.path))
        Task.detached(priority: .userInitiated) {
            do {
                try await ConverterSetup.install(
                    progress: { pr in Task { @MainActor in self.setupPhase = pr.phase; self.setupProgress = pr.fraction } },
                    log: { line in Task { @MainActor in self.appendLog(line) } })
                await MainActor.run {
                    self.setupRunning = false
                    self.busy = false
                    self.status = tr("Конвертер готов")
                    self.appendLog(tr("Конвертер установлен."))
                    then?()
                }
            } catch {
                await MainActor.run {
                    self.setupRunning = false
                    self.busy = false
                    self.status = tr("Установка конвертера не удалась")
                    self.lastError = error.localizedDescription
                    self.appendLog(trf("Установка конвертера: %@", error.localizedDescription))
                }
            }
        }
    }

    func reinstallConverter() {
        guard !setupRunning, !busy else { return }
        do { try ConverterSetup.remove() } catch { appendLog(trf("Не удалось удалить старое окружение: %@", error.localizedDescription)) }
        installConverter()
    }

    func revealDataFolder() {
        NSWorkspace.shared.activateFileViewerSelecting([RVCMacPaths.home])
    }

    private func runConverter(_ args: [String]) {
        guard converterReady else {
            ensureConverter { [weak self] in self?.runConverter(args) }
            return
        }
        if running { stop() }
        busy = true
        status = tr("Конвертация модели…")
        appendLog("$ convert.py " + args.joined(separator: " "))
        let p = Process()
        p.executableURL = RVCMacPaths.python
        p.arguments = [RVCMacPaths.converter.path] + args
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        // keep models, caches and downloaded weights in the app's data folder (easy to find and delete)
        env["RVCMAC_HOME"] = RVCMacPaths.home.path
        env["HF_HOME"] = RVCMacPaths.home.appendingPathComponent("cache/huggingface").path
        // standalone Python has no CA bundle; without this urllib TLS fails in the app
        // even though pip/requests work (shell variables don't reach a Finder launch)
        ConverterSetup.applyCertifi(to: &env)
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { h in
            let data = h.availableData
            guard !data.isEmpty, let s = String(data: data, encoding: .utf8) else { return }
            Task { @MainActor in self.appendLog(s, newline: false) }
        }
        p.terminationHandler = { proc in
            pipe.fileHandleForReading.readabilityHandler = nil
            Task { @MainActor in
                self.busy = false
                self.converter = nil
                if proc.terminationStatus == 0 {
                    self.status = tr("Конвертация завершена")
                } else {
                    self.status = trf("Конвертация упала (код %@) — см. лог", "\(proc.terminationStatus)")
                    if self.log.suffix(3000).contains("--unsafe-pickle"), !args.contains("--unsafe-pickle") {
                        self.offerUnsafeRetry(args)
                    }
                }
                self.refreshVoices()
            }
        }
        do {
            try p.run()
            converter = p
        } catch {
            busy = false
            appendLog(trf("Не удалось запустить конвертер: %@", "\(error.localizedDescription)"))
        }
    }

    /// A .pth that is not plain weights is only loaded after an explicit confirmation.
    private func offerUnsafeRetry(_ args: [String]) {
        let alert = NSAlert()
        alert.messageText = tr("Модель не прошла безопасную загрузку")
        alert.informativeText = tr("Файл .pth содержит не только веса. Полная загрузка pickle может выполнить код из файла. Продолжай, только если доверяешь источнику модели. Лучше найти версию .safetensors.")
        alert.alertStyle = .warning
        alert.addButton(withTitle: tr("Отмена"))
        alert.addButton(withTitle: tr("Доверяю, загрузить"))
        if alert.runModal() == .alertSecondButtonReturn {
            runConverter(args + ["--unsafe-pickle"])
        }
    }

    private static let logStamp: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()

    /// Event line with a wall-clock timestamp for correlating counters with the resource trace.
    private func appendLogStamped(_ s: String) {
        appendLog("[\(Self.logStamp.string(from: Date()))] " + s)
    }

    func appendLog(_ s: String, newline: Bool = true) {
        let line = s + (newline ? "\n" : "")
        log += line
        if log.count > 60_000 { log = String(log.suffix(40_000)) }
        // mirror to a file so problems can be inspected outside the app (off the main thread)
        let url = RVCMacPaths.home.appendingPathComponent("app.log")
        logQueue.async {
            guard let data = line.data(using: .utf8) else { return }
            if let h = try? FileHandle(forWritingTo: url) {
                _ = try? h.seekToEnd()
                try? h.write(contentsOf: data)
                try? h.close()
            } else {
                try? data.write(to: url)
            }
        }
    }
}
