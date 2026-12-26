import Foundation
import os
import RVCMacCore
import XCTest

final class BlockRecorderTests: XCTestCase {
    private func append(_ r: BlockRecorder, _ i: Int, latency: Bool = false) {
        var times = StageTimes()
        times[.total] = Double(i)
        let id = r.append(run: 0, t: Double(i) / 10, flags: i % 2 == 0 ? .gated : [], stages: times,
                          algorithmicMs: Double(i), solaOffset: i)
        if latency { r.setLatency(id: id, pipelineMs: Double(i) + 0.5, endToEndMs: Double(i) + 1.5) }
    }

    func testSnapshotRowsMatchLiveRows() {
        let r = BlockRecorder(capacity: 8)
        for i in 0..<5 { append(r, i, latency: true) }
        XCTAssertEqual(ReportMath.csv(r.snapshot().rows()), ReportMath.csv(r.rows()))
    }

    func testSnapshotIsIndependentOfLaterAppends() {
        let r = BlockRecorder(capacity: 8)
        for i in 0..<3 { append(r, i) }
        let snap = r.snapshot()
        let before = ReportMath.csv(snap.rows())
        for i in 3..<6 { append(r, i) }
        XCTAssertEqual(snap.rows().count, 3)
        XCTAssertEqual(ReportMath.csv(snap.rows()), before)
    }

    func testSnapshotAfterWrapKeepsNewestRows() {
        let r = BlockRecorder(capacity: 4)
        for i in 0..<10 { append(r, i, latency: true) }
        let rows = r.snapshot().rows()
        XCTAssertEqual(rows.map(\.index), [6, 7, 8, 9])
        XCTAssertEqual(ReportMath.csv(rows), ReportMath.csv(r.rows()))
    }

    func testSnapshotAfterWrapIsIndependentOfLaterAppends() {
        let r = BlockRecorder(capacity: 4)
        for i in 0..<10 { append(r, i, latency: true) }
        let snap = r.snapshot()
        let before = ReportMath.csv(snap.rows())
        for i in 10..<14 { append(r, i, latency: true) }   // overwrites the snapshot's slots
        XCTAssertEqual(ReportMath.csv(snap.rows()), before)
        XCTAssertEqual(snap.rows().map(\.index), [6, 7, 8, 9])
    }

    func testSnapshotLastLimitsToNewest() {
        let r = BlockRecorder(capacity: 4)
        for i in 0..<10 { append(r, i) }
        XCTAssertEqual(r.snapshot().rows(last: 2).map(\.index), [8, 9])
    }

    func testTryLockSkipsAppendWhileTheLockIsHeld() {
        let lock = OSAllocatedUnfairLock()
        let r = BlockRecorder(capacity: 8)
        let held = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        Thread {
            lock.withLock {
                held.signal()
                release.wait()
            }
        }.start()
        held.wait()
        let skipped = lock.withLockIfAvailable {
            r.append(run: 0, t: 0, flags: [], stages: StageTimes(), algorithmicMs: 0, solaOffset: 0)
        }
        XCTAssertNil(skipped)
        release.signal()
        lock.withLock {}   // the holder is done, so the recorder is free again
        XCTAssertEqual(r.total, 0)
        let id = lock.withLockIfAvailable {
            r.append(run: 0, t: 0, flags: [], stages: StageTimes(), algorithmicMs: 0, solaOffset: 0)
        }
        XCTAssertEqual(id, 0)
        XCTAssertEqual(r.total, 1)
    }

    func testSkippedAppendDoesNotCorruptLatencyOfAnyRow() {
        let lock = OSAllocatedUnfairLock()
        let r = BlockRecorder(capacity: 4)
        let held = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        var pending: [(id: Int, ms: Double)] = []
        // the worker contract: a latency update is queued only when the append happened
        func appendBlock() {
            let id = lock.withLockIfAvailable {
                r.append(run: 0, t: 0, flags: [], stages: StageTimes(), algorithmicMs: 0, solaOffset: 0)
            }
            if let id { pending.append((id, Double(id) + 0.5)) }
        }
        for _ in 0..<6 { appendBlock() }   // ids 0..5, already wrapped over capacity 4
        Thread {
            lock.withLock {
                held.signal()
                release.wait()
            }
        }.start()
        held.wait()
        appendBlock()   // the exporter holds the lock: skipped, no id may be queued
        release.signal()
        lock.withLock {}
        for _ in 0..<3 { appendBlock() }   // ids 6..8
        XCTAssertEqual(pending.count, 9)
        lock.withLock {
            for p in pending { r.setLatency(id: p.id, pipelineMs: p.ms, endToEndMs: p.ms + 1) }
        }
        let rows = r.rows()
        XCTAssertEqual(rows.map(\.index), [5, 6, 7, 8])
        for row in rows {
            XCTAssertEqual(row.pipelineMs, Double(row.index) + 0.5)
            XCTAssertEqual(row.endToEndMs, Double(row.index) + 1.5)
        }
        // a stale id must stay rejected: without the guard it would overwrite slot 0 (id 8)
        r.setLatency(id: 0, pipelineMs: -1, endToEndMs: -1)
        for row in r.rows() {
            XCTAssertEqual(row.pipelineMs, Double(row.index) + 0.5)
            XCTAssertEqual(row.endToEndMs, Double(row.index) + 1.5)
        }
    }

    func testCountersDecodeFromOldReportsWithoutNewKeys() throws {
        let json = #"{"blocks":5,"underrunEvents":2,"errors":0}"#
        let c = try ReportMath.decoder().decode(Report.Counters.self, from: Data(json.utf8))
        XCTAssertEqual(c.blocks, 5)
        XCTAssertEqual(c.underrunEvents, 2)
        XCTAssertEqual(c.droppedRows, 0)
        XCTAssertEqual(c.trimEvents, 0)
        XCTAssertEqual(c.unresolvedLatency, 0)
        XCTAssertEqual(c.skippedInputMs, 0)
    }

    func testOldReportWithoutResourceTraceDecodes() throws {
        let report = Report(kind: .live, createdAt: Date(), appVersion: "test",
                            system: Report.SystemInfo(macOS: "14", machine: "m", chip: "c", memoryGB: 16,
                                                      thermalStart: "nominal", thermalEnd: "nominal", lowPowerMode: false),
                            model: Report.ModelInfo(name: "v", version: "1", sampleRate: 40000, indexVectors: nil),
                            config: Report.ConfigInfo(compute: "CPU", blockMs: 100, extraMs: 500, crossfadeMs: 50,
                                                      inputRate: 48000, outputRate: 48000, pitch: 12, indexRatio: 0.75,
                                                      protect: 0.33, gateDB: -60),
                            coldStart: nil, stages: [:], latency: nil, runs: [], counters: Report.Counters(),
                            resources: nil, notes: [])
        let data = try ReportMath.encoder().encode(report)
        var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        obj.removeValue(forKey: "resourceTrace")
        var counters = try XCTUnwrap(obj["counters"] as? [String: Any])
        counters.removeValue(forKey: "trimEvents")
        obj["counters"] = counters
        let old = try JSONSerialization.data(withJSONObject: obj)
        let decoded = try ReportMath.decoder().decode(Report.self, from: old)
        XCTAssertNil(decoded.resourceTrace)
        XCTAssertNil(decoded.config.pitchTracker)
        var legacy = decoded
        legacy.stages["pitch_fcpe"] = Distribution.of([1, 2, 3])
        XCTAssertEqual(legacy.distribution(for: .pitch)?.count, 3)
        legacy.config.pitchTracker = "swiftf0"
        XCTAssertNotEqual(legacy.config.comparableKey, decoded.config.comparableKey)
        XCTAssertEqual(decoded.counters.trimEvents, 0)
    }

    func testConfigBufferFramesRoundTripAndOldReportsDecodeWithoutThem() throws {
        var config = Report.ConfigInfo(compute: "CPU", blockMs: 100, extraMs: 500, crossfadeMs: 50,
                                       inputRate: 48000, outputRate: 48000, pitch: 12, indexRatio: 0.75,
                                       protect: 0.33, gateDB: -60)
        config.inputBufferFrames = 512
        config.outputBufferFrames = 1024
        let report = Report(kind: .live, createdAt: Date(), appVersion: "test",
                            system: Report.SystemInfo(macOS: "14", machine: "m", chip: "c", memoryGB: 16,
                                                      thermalStart: "nominal", thermalEnd: "nominal", lowPowerMode: false),
                            model: Report.ModelInfo(name: "v", version: "1", sampleRate: 40000, indexVectors: nil),
                            config: config, coldStart: nil, stages: [:], latency: nil, runs: [],
                            counters: Report.Counters(), resources: nil, notes: [])
        let data = try ReportMath.encoder().encode(report)
        let decoded = try ReportMath.decoder().decode(Report.self, from: data)
        XCTAssertEqual(decoded.config.inputBufferFrames, 512)
        XCTAssertEqual(decoded.config.outputBufferFrames, 1024)

        var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var cfg = try XCTUnwrap(obj["config"] as? [String: Any])
        cfg.removeValue(forKey: "inputBufferFrames")
        cfg.removeValue(forKey: "outputBufferFrames")
        obj["config"] = cfg
        let old = try ReportMath.decoder().decode(Report.self, from: JSONSerialization.data(withJSONObject: obj))
        XCTAssertNil(old.config.inputBufferFrames)
        XCTAssertNil(old.config.outputBufferFrames)
    }

    func testRowsCarryTheQueueLevelAndCallbackAnchor() {
        let r = BlockRecorder(capacity: 4)
        r.append(run: 0, t: 0.1, flags: [], stages: StageTimes(), algorithmicMs: 0, solaOffset: 0,
                 queueLevelMs: 42.5, callbackAnchorMs: 97.25, callbackCount: 1234)
        r.append(run: 0, t: 0.2, flags: [], stages: StageTimes(), algorithmicMs: 0, solaOffset: 0)
        let rows = r.rows()
        XCTAssertEqual(rows[0].queueLevelMs, 42.5)
        XCTAssertEqual(rows[0].callbackAnchorMs, 97.25)
        XCTAssertEqual(rows[0].callbackCount, 1234)
        // file runs and sessions recorded before the telemetry measure neither
        XCTAssertTrue(rows[1].queueLevelMs.isNaN)
        XCTAssertTrue(rows[1].callbackAnchorMs.isNaN)
        XCTAssertTrue(rows[1].callbackCount.isNaN)
        let csv = ReportMath.csv(rows).split(separator: "\n")
        XCTAssertTrue(csv[0].hasSuffix("sola_offset,queue_level_ms,callback_anchor_ms,callback_count"))
        XCTAssertTrue(csv[1].hasSuffix(",42.500,97.250,1234"))
        XCTAssertTrue(csv[2].hasSuffix(",0,,,"))
        XCTAssertEqual(ReportMath.latency(rows, deviceInputMs: 0, deviceOutputMs: 0).queueLevel?.p50, 42.5)
        XCTAssertNil(ReportMath.latency([rows[1]], deviceInputMs: 0, deviceOutputMs: 0).queueLevel)
    }

    func testOldLatencySummaryWithoutQueueLevelDecodes() throws {
        let l = Report.LatencySummary(pipeline: .empty, algorithmic: .empty, deviceInputMs: 0, deviceOutputMs: 0, endToEnd: .empty)
        let data = try ReportMath.encoder().encode(l)
        var obj = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        obj.removeValue(forKey: "queueLevel")
        let old = try ReportMath.decoder().decode(Report.LatencySummary.self, from: JSONSerialization.data(withJSONObject: obj))
        XCTAssertNil(old.queueLevel)
    }
}