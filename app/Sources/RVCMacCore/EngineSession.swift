/// Allows one engine start at a time and decides whether it needs a restart once it has finished.
/// Used from the main actor only.
public struct EngineSession: Sendable {
    public struct Token: Equatable, Sendable {
        fileprivate let id: UInt64
    }

    /// The devices and rates an engine runs on, or the ones currently selected.
    public struct Devices: Equatable, Sendable {
        public var inputUID: String
        public var outputUID: String
        public var inputRate: Double
        public var outputRate: Double

        public init(inputUID: String, outputUID: String, inputRate: Double, outputRate: Double) {
            self.inputUID = inputUID
            self.outputUID = outputUID
            self.inputRate = inputRate
            self.outputRate = outputRate
        }
    }

    private var current: Token?
    private var nextID: UInt64 = 0
    private var pendingDeviceChange = false
    private var cancelled = false

    public init() {}

    public var isStarting: Bool { current != nil }

    /// Whether a callback comes from the engine now in use. A callback from a released engine has no source.
    public static func isCurrent(_ source: AnyObject?, engine: AnyObject?) -> Bool {
        guard let source else { return false }
        return source === engine
    }

    /// Whether this start may still go live. False once it has been cancelled.
    public func isCurrent(_ token: Token) -> Bool { current == token && !cancelled }

    /// Whether the start in flight was cancelled and is only waiting for its finish().
    public var isCancelled: Bool { cancelled }

    /// Returns a token for this start, or nil if another start is still running.
    public mutating func begin() -> Token? {
        guard current == nil else { return nil }
        nextID += 1
        let token = Token(id: nextID)
        current = token
        pendingDeviceChange = false
        cancelled = false
        return token
    }

    /// Records a device event that arrived during a start. Any number of them count as one.
    public mutating func noteDeviceChange() {
        if isStarting { pendingDeviceChange = true }
    }

    /// Abandons the start in flight: it may no longer go live and will not ask for a restart.
    /// It still occupies the session until its finish() arrives, so no second start overlaps its load.
    public mutating func cancel() {
        guard current != nil else { return }
        cancelled = true
        pendingDeviceChange = false
    }

    /// Ends a start. `started` is nil when no engine came up. Returns true if the caller should restart once.
    @discardableResult
    public mutating func finish(_ token: Token, started: Devices?, current now: Devices) -> Bool {
        guard token == current else { return false }
        let mayRestart = !cancelled && pendingDeviceChange
        current = nil
        cancelled = false
        pendingDeviceChange = false
        guard mayRestart, let started else { return false }
        return started != now
    }
}
