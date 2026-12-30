import CoreGraphics
import Darwin
import Foundation

/// Structured events emitted by `mac-client --control-stdio`.
enum CoreEvent: Sendable {
    case ready(version: String, ttsState: String)
    case ttsProgress(stage: String, fraction: Double, detail: String)
    case probeResult(screen: Bool, accessibility: Bool, displays: [DisplayInfo])
    case state(phase: String, activity: String, rttMs: Int?, actEnabled: Bool, actionsPaused: Bool, micMuted: Bool)
    case transcript(role: String, text: String, streaming: Bool, at: Double)
    case turnEnd(at: Double)
    case action(id: Int, kind: String, summary: String, dryRun: Bool, status: String, error: String?)
    case metrics(fps: Double, medianSquares: Int, kbPerS: Double, micRms: Double, heldKeys: Int)
    case audioLevels(mic: Double, voiceLow: Double, voiceMid: Double, voiceHigh: Double)
    case warning(code: String, message: String)
    case error(code: String, message: String)
    case processExited(status: Int32)
}

struct DisplayInfo: Identifiable, Hashable, Sendable {
    let index: Int
    let displayId: UInt32
    let name: String
    let w: Int
    let h: Int
    let scale: Double

    var id: Int { index }
    var isRetina: Bool { scale >= 2.0 }
}

/// Manages the child `mac-client --control-stdio` Rust core process over JSONL stdin/stdout.
/// Thread-safe across pipe readers, termination handler, and MainActor UI calls.
final class CoreBridge {
    private let stateLock = NSLock()
    private let writeLock = NSLock()
    private let readLock = NSLock()

    private var process: Process?
    private var stdinPipe: Pipe?
    private var intentionallyStopped = false
    private let onEvent: @Sendable (CoreEvent) -> Void

    init(onEvent: @escaping @Sendable (CoreEvent) -> Void) {
        self.onEvent = onEvent
    }

    var isRunning: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return process?.isRunning == true
    }

    static func locateCoreBinary() -> URL? {
        if let bundleURL = Bundle.main.bundleURL as URL? {
            let helper = bundleURL.appendingPathComponent("Contents/Helpers/mac-client")
            if FileManager.default.isExecutableFile(atPath: helper.path) {
                return helper
            }
        }
        if let exeDir = Bundle.main.executableURL?.deletingLastPathComponent() {
            let sibling = exeDir.appendingPathComponent("mac-client")
            if FileManager.default.isExecutableFile(atPath: sibling.path) {
                return sibling
            }
        }
        let candidates = [
            "mac-client/target/release/mac-client",
            "mac-client/target/debug/mac-client",
            "target/release/mac-client",
            "target/debug/mac-client",
        ]
        for rel in candidates {
            let url = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent(rel)
            if FileManager.default.isExecutableFile(atPath: url.path) {
                return url
            }
        }
        return nil
    }

    func start() throws {
        stop()
        guard let bin = Self.locateCoreBinary() else {
            throw NSError(
                domain: "LiveVLM.CoreBridge",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Could not locate mac-client binary (build with cargo build --release)."]
            )
        }

        stateLock.lock()
        intentionallyStopped = false
        stateLock.unlock()

        let proc = Process()
        proc.executableURL = bin
        proc.arguments = ["--control-stdio"]

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            if let s = String(data: data, encoding: .utf8) {
                fputs("[mac-client] \(s)", stderr)
            }
        }

        let callback = onEvent
        let rLock = readLock
        var lineBuffer = Data()
        let drainLines: (Data) -> Void = { chunk in
            rLock.lock()
            lineBuffer.append(chunk)
            var parsed: [CoreEvent] = []
            while let nl = lineBuffer.firstIndex(of: 0x0A) {
                let lineData = lineBuffer.subdata(in: lineBuffer.startIndex..<nl)
                lineBuffer.removeSubrange(lineBuffer.startIndex...nl)
                if let ev = Self.parseEvent(lineData) {
                    parsed.append(ev)
                }
            }
            rLock.unlock()
            for ev in parsed {
                callback(ev)
            }
        }

        outPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            drainLines(chunk)
        }

        proc.terminationHandler = { [weak self] finished in
            outPipe.fileHandleForReading.readabilityHandler = nil
            errPipe.fileHandleForReading.readabilityHandler = nil
            // Drain any remaining buffered stdout bytes emitted right before exit.
            let tail = outPipe.fileHandleForReading.readDataToEndOfFile()
            if !tail.isEmpty {
                drainLines(tail)
            }

            var intentional = true
            if let self {
                self.stateLock.lock()
                intentional = self.intentionallyStopped
                if self.process === finished {
                    self.process = nil
                    self.stdinPipe = nil
                }
                self.stateLock.unlock()
            }
            if !intentional {
                Self.backupReleaseModifierKeys()
            }
            callback(.processExited(status: finished.terminationStatus))
        }

        try proc.run()
        stateLock.lock()
        process = proc
        stdinPipe = inPipe
        stateLock.unlock()
    }

    @discardableResult
    func sendCommand(_ dict: [String: Any]) -> Bool {
        stateLock.lock()
        let pipe = stdinPipe
        let running = process?.isRunning == true
        stateLock.unlock()

        guard running, let pipe,
              let data = try? JSONSerialization.data(withJSONObject: dict, options: []) else {
            return false
        }
        var payload = data
        payload.append(0x0A)
        writeLock.lock()
        defer { writeLock.unlock() }
        do {
            try pipe.fileHandleForWriting.write(contentsOf: payload)
            return true
        } catch {
            return false
        }
    }

    /// Gracefully shuts down `mac-client` with a bounded 1.5 s deadline so `LiveVLM.app` can
    /// never freeze on Quit even if a child thread is slow to exit.
    func stop() {
        stateLock.lock()
        intentionallyStopped = true
        let proc = process
        let pipe = stdinPipe
        process = nil
        stdinPipe = nil
        stateLock.unlock()

        guard let proc else { return }
        if proc.isRunning {
            if let pipe, let data = try? JSONSerialization.data(withJSONObject: ["cmd": "shutdown"]) {
                var payload = data
                payload.append(0x0A)
                writeLock.lock()
                try? pipe.fileHandleForWriting.write(contentsOf: payload)
                try? pipe.fileHandleForWriting.close()
                writeLock.unlock()
            }
            let deadline = Date().addingTimeInterval(1.5)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.03)
            }
            if proc.isRunning {
                proc.terminate()
                let killDeadline = Date().addingTimeInterval(0.5)
                while proc.isRunning && Date() < killDeadline {
                    Thread.sleep(forTimeInterval: 0.03)
                }
            }
            if proc.isRunning {
                Darwin.kill(proc.processIdentifier, SIGKILL)
            }
        }
    }

    deinit {
        stop()
    }

    static func backupReleaseModifierKeys() {
        let modCodes: [CGKeyCode] = [0x37, 0x38, 0x3A, 0x3B]
        for code in modCodes {
            if let ev = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false) {
                ev.flags = []
                ev.post(tap: .cghidEventTap)
            }
        }
    }

    private static func parseEvent(_ data: Data) -> CoreEvent? {
        guard !data.isEmpty,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let kind = obj["type"] as? String else { return nil }
        switch kind {
        case "ready":
            return .ready(
                version: obj["version"] as? String ?? "0.1.0",
                ttsState: obj["tts_state"] as? String ?? "idle"
            )
        case "tts_progress":
            return .ttsProgress(
                stage: obj["stage"] as? String ?? "warming",
                fraction: obj["fraction"] as? Double ?? 0.0,
                detail: obj["detail"] as? String ?? ""
            )
        case "probe_result":
            let perms = obj["permissions"] as? [String: Any] ?? [:]
            let rawDisplays = obj["displays"] as? [[String: Any]] ?? []
            let displays: [DisplayInfo] = rawDisplays.compactMap { d in
                guard let idx = d["index"] as? Int,
                      let w = d["w"] as? Int,
                      let h = d["h"] as? Int else { return nil }
                return DisplayInfo(
                    index: idx,
                    displayId: UInt32(d["display_id"] as? Int ?? 0),
                    name: d["name"] as? String ?? "Display \(idx + 1)",
                    w: w,
                    h: h,
                    scale: d["scale"] as? Double ?? 2.0
                )
            }
            return .probeResult(
                screen: perms["screen"] as? Bool ?? false,
                accessibility: perms["accessibility"] as? Bool ?? false,
                displays: displays
            )
        case "state":
            return .state(
                phase: obj["phase"] as? String ?? "offline",
                activity: obj["activity"] as? String ?? "idle",
                rttMs: obj["rtt_ms"] as? Int,
                actEnabled: obj["act_enabled"] as? Bool ?? false,
                actionsPaused: obj["actions_paused"] as? Bool ?? false,
                micMuted: obj["mic_muted"] as? Bool ?? false
            )
        case "transcript":
            return .transcript(
                role: obj["role"] as? String ?? "assistant_say",
                text: obj["text"] as? String ?? "",
                streaming: obj["streaming"] as? Bool ?? false,
                at: obj["at"] as? Double ?? 0.0
            )
        case "turn_end":
            return .turnEnd(at: obj["at"] as? Double ?? 0.0)
        case "action":
            return .action(
                id: obj["id"] as? Int ?? 0,
                kind: obj["kind"] as? String ?? "act",
                summary: obj["summary"] as? String ?? "",
                dryRun: obj["dry_run"] as? Bool ?? true,
                status: obj["status"] as? String ?? "performed",
                error: obj["error"] as? String
            )
        case "metrics":
            return .metrics(
                fps: obj["fps"] as? Double ?? 0.0,
                medianSquares: obj["median_squares"] as? Int ?? 0,
                kbPerS: obj["kb_per_s"] as? Double ?? 0.0,
                micRms: obj["mic_rms"] as? Double ?? 0.0,
                heldKeys: obj["held_keys"] as? Int ?? 0
            )
        case "audio_levels":
            return .audioLevels(
                mic: obj["mic"] as? Double ?? 0.0,
                voiceLow: obj["voice_low"] as? Double ?? 0.0,
                voiceMid: obj["voice_mid"] as? Double ?? 0.0,
                voiceHigh: obj["voice_high"] as? Double ?? 0.0
            )
        case "warning":
            return .warning(
                code: obj["code"] as? String ?? "warning",
                message: obj["message"] as? String ?? ""
            )
        case "error":
            return .error(
                code: obj["code"] as? String ?? "error",
                message: obj["message"] as? String ?? ""
            )
        default:
            return nil
        }
    }
}
