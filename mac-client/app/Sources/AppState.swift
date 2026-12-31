import AppKit
import ApplicationServices
import AVFoundation
import Combine
import CoreGraphics
import Foundation

enum ConnectionMode: String, CaseIterable, Identifiable {
    case local = "Local"
    case byoRunPod = "BYO RunPod"
    case liveCloud = "Live Cloud"

    var id: String { rawValue }
}

struct TranscriptItem: Identifiable, Hashable {
    let id = UUID()
    let role: String
    var text: String
    var at: Double
}

struct ActionChip: Identifiable, Hashable {
    let id = UUID()
    let actionId: Int
    let kind: String
    let summary: String
    let dryRun: Bool
    let status: String
    let error: String?
}

@MainActor
final class AppState: ObservableObject {
    // Connection & mode
    @Published var mode: ConnectionMode {
        didSet { UserDefaults.standard.set(mode.rawValue, forKey: "mode") }
    }
    @Published var localHost: String {
        didSet { UserDefaults.standard.set(localHost, forKey: "localHost") }
    }
    @Published var localPort: Int {
        didSet { UserDefaults.standard.set(localPort, forKey: "localPort") }
    }
    @Published var customUrl: String {
        didSet { UserDefaults.standard.set(customUrl, forKey: "customUrl") }
    }

    // BYO RunPod settings (API key stays strictly in macOS Keychain!)
    @Published var hasRunPodKey: Bool = false
    @Published var runPodBalance: Double?
    @Published var runPodPods: [RunPodInfo] = []
    @Published var runPodVolumes: [RunPodVolume] = []
    @Published var selectedVolumeId: String {
        didSet { UserDefaults.standard.set(selectedVolumeId, forKey: "selectedVolumeId") }
    }
    @Published var selectedPodId: String? {
        didSet { UserDefaults.standard.set(selectedPodId, forKey: "selectedPodId") }
    }
    @Published var runPodImage: String {
        didSet { UserDefaults.standard.set(runPodImage, forKey: "runPodImage") }
    }
    @Published var sshKeyPath: String {
        didSet { UserDefaults.standard.set(sshKeyPath, forKey: "sshKeyPath") }
    }
    @Published var autoLaunchRemoteEngine: Bool {
        didSet { UserDefaults.standard.set(autoLaunchRemoteEngine, forKey: "autoLaunchRemoteEngine") }
    }
    @Published var terminateAfterHours: Double {
        didSet { UserDefaults.standard.set(terminateAfterHours, forKey: "terminateAfterHours") }
    }

    // Active pod tracking & live burn ticker
    @Published var activeManagedPodId: String? {
        didSet { UserDefaults.standard.set(activeManagedPodId, forKey: "activeManagedPodId") }
    }
    @Published var activePodStartedAt: Date?
    @Published var activePodSpendUsd: Double = 0.0
    @Published var wakeStageLabel: String?
    @Published var wakeProgress: Double = 0.0
    @Published var wakeEtaSeconds: Double?

    // Live session state
    @Published var phase: String = "offline"     // offline | waking | connecting | connected | paused
    @Published var activity: String = "idle"     // idle | listening | thinking | speaking | acting
    @Published var rttMs: Int?
    @Published var actEnabled: Bool = false      // Always defaults OFF on fresh launch for safety!
    @Published var actionsPaused: Bool = false
    @Published var micMuted: Bool = false
    @Published var canvasEnabled: Bool = true
    @Published var voiceEnabled: Bool = true
    @Published var speaker: String {
        didSet {
            UserDefaults.standard.set(speaker, forKey: "speaker")
            if phase == "connected" || phase == "paused" {
                bridge?.sendCommand(["cmd": "set_config", "speaker": speaker])
            }
        }
    }
    @Published var selectedDisplay: Int = 0
    @Published var displays: [DisplayInfo] = []
    @Published var maxWidth: Int = 1280
    @Published var targetFps: Double = 5.0

    // Permissions
    @Published var hasScreenPermission: Bool = false
    @Published var hasAccessibilityPermission: Bool = false
    @Published var micPermission: String = "not_determined"

    // Live telemetry & feed
    @Published var fps: Double = 0.0
    @Published var medianSquares: Int = 0
    @Published var kbPerS: Double = 0.0
    @Published var micRms: Double = 0.0
    @Published var voiceLow: Double = 0.0
    @Published var voiceMid: Double = 0.0
    @Published var voiceHigh: Double = 0.0
    @Published var userSpeakingActive: Bool = false
    @Published var heldKeys: Int = 0
    @Published var ttsDetail: String?
    @Published var bannerMessage: String?
    @Published var bannerIsError: Bool = false
    @Published var transcripts: [TranscriptItem] = []
    @Published var actions: [ActionChip] = []
    @Published var drawerExpanded: Bool = false
    @Published var pillHovered: Bool = false
    @Published var showPermissionsSection: Bool = false
    @Published var dropdownVisible: Bool = false
    @Published var primaryButtonHovered: Bool = false
    @Published var permButtonHovered: Bool = false
    @Published var quitButtonHovered: Bool = false
    @Published var sessionStartedAt: Date?
    @Published var sessionElapsedSeconds: Int = 0
    @Published var apiKeyDraft: String = ""
    @Published var showThinking: Bool = false
    @Published var showFirstActReminder: Bool = false
    @Published var composerText: String = ""

    static let pocketSpeakers = ["fantine", "alba", "marius", "javert", "jean", "cosette", "eponine", "azelma"]

    private var bridge: CoreBridge?
    private var hotKeyManager: HotKeyManager?
    private let sshTunnel = SshTunnelManager()
    private var wakeTask: Task<Void, Never>?
    private var wakeGeneration: UInt64 = 0
    private var burnTimer: Timer?
    private var sessionClockTimer: Timer?
    private var permissionPollTimer: Timer?
    private var autoTerminateTask: Task<Void, Never>?
    private var excludedWindowIds: [UInt32] = []
    private var actReminderShown = false
    private var lastTurnEnded = true
    private var managedPodIds: Set<String> = []
    private var coreRestartAttempts = 0

    var onOpenOnboarding: (() -> Void)?
    var onOpenSettings: (() -> Void)?

    init() {
        let ud = UserDefaults.standard
        self.mode = ConnectionMode(rawValue: ud.string(forKey: "mode") ?? "") ?? .byoRunPod
        self.localHost = ud.string(forKey: "localHost") ?? "127.0.0.1"
        let savedPort = ud.integer(forKey: "localPort")
        self.localPort = savedPort > 0 ? savedPort : 7878
        self.customUrl = ud.string(forKey: "customUrl") ?? ""
        self.selectedVolumeId = ud.string(forKey: "selectedVolumeId") ?? "qs2mtdp4bu"
        self.selectedPodId = ud.string(forKey: "selectedPodId")
        self.runPodImage = ud.string(forKey: "runPodImage") ?? RunPodClient.defaultImage
        self.sshKeyPath = ud.string(forKey: "sshKeyPath") ?? SshTunnelManager.defaultPrivateKeyPath()
        self.autoLaunchRemoteEngine = ud.object(forKey: "autoLaunchRemoteEngine") as? Bool ?? true
        let savedHrs = ud.double(forKey: "terminateAfterHours")
        self.terminateAfterHours = savedHrs > 0 ? savedHrs : 2.0
        self.speaker = ud.string(forKey: "speaker") ?? "fantine"
        self.activeManagedPodId = ud.string(forKey: "activeManagedPodId")
        if let savedManaged = ud.stringArray(forKey: "managedPodIds") {
            self.managedPodIds = Set(savedManaged)
        }
        self.hasRunPodKey = ((Keychain.load(account: .runpodApiKey) ?? Keychain.importRunPodKeyFromLocalConfig()) != nil)

        startBridge()
        startHotKeys()
        observeSleepAndDisplayNotifications()
        startBurnTicker()
        refreshPermissions()
        if hasRunPodKey {
            Task { await refreshRunPodAccount() }
        }
    }

    // MARK: - Core Bridge Lifecycle

    func ensureBridgeRunning() -> Bool {
        if let b = bridge, b.isRunning {
            return true
        }
        return startBridge()
    }

    @discardableResult
    func startBridge() -> Bool {
        let core = CoreBridge { [weak self] event in
            Task { @MainActor [weak self] in
                self?.handleCoreEvent(event)
            }
        }
        do {
            try core.start()
            bridge = core
            coreRestartAttempts = 0
            if !excludedWindowIds.isEmpty {
                core.sendCommand([
                    "cmd": "set_config",
                    "excluded_window_ids": excludedWindowIds.map { Int($0) },
                ])
            }
            core.sendCommand(["cmd": "probe"])
            return true
        } catch {
            showBanner(error.localizedDescription, isError: true)
            return false
        }
    }

    private func startHotKeys() {
        let hk = HotKeyManager { [weak self] in
            self?.triggerEmergencyStop()
        }
        hk.start()
        hotKeyManager = hk
    }

    private func observeSleepAndDisplayNotifications() {
        let nc = NSWorkspace.shared.notificationCenter
        nc.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleSystemSleep()
            }
        }
        nc.addObserver(forName: NSWorkspace.screensDidSleepNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.handleSystemSleep()
            }
        }
        nc.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if self.phase == "offline", let podId = self.activeManagedPodId {
                    self.showBanner("Mac woke from sleep — H200 pod \(podId) may still be running ($5.32/hr).", isError: false)
                    Task { await self.refreshRunPodAccount() }
                }
            }
        }
        NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshPermissions()
            }
        }
    }

    private func handleSystemSleep() {
        guard phase != "offline" else { return }
        bridge?.sendCommand(["cmd": "emergency_stop"])
        disconnect(reason: "sleep")
        showBanner("Disconnected cleanly for macOS sleep.", isError: false)
    }

    func updateExcludedWindows(_ ids: [UInt32]) {
        guard ids != excludedWindowIds else { return }
        excludedWindowIds = ids
        bridge?.sendCommand([
            "cmd": "set_config",
            "excluded_window_ids": ids.map { Int($0) },
        ])
    }

    // MARK: - Permissions

    func refreshPermissions() {
        hasScreenPermission = CGPreflightScreenCaptureAccess()
        hasAccessibilityPermission = AXIsProcessTrusted()
        bridge?.sendCommand(["cmd": "probe"])
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: micPermission = "granted"
        case .denied, .restricted: micPermission = "denied"
        case .notDetermined: micPermission = "not_determined"
        @unknown default: micPermission = "not_determined"
        }
    }

    func requestScreenRecordingAccess() {
        // Registers LiveVLM.app in System Settings -> Screen & System Audio Recording and shows native prompt.
        _ = CGRequestScreenCaptureAccess()
        openSystemSettings("Privacy_ScreenCapture")
        refreshPermissions()
    }

    func requestAccessibilityAccess() {
        // Registers LiveVLM.app in System Settings -> Privacy & Security -> Accessibility and pops native prompt.
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let opts = [key: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(opts)
        openSystemSettings("Privacy_Accessibility")
        refreshPermissions()
    }

    func revealAppInFinder() {
        NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
    }

    /// Cleanly relaunches `LiveVLM.app` (required by macOS after granting Screen Recording so
    /// `CGPreflightScreenCaptureAccess()` refreshes in the new process).
    func relaunchApp() {
        let bundlePath = Bundle.main.bundleURL.path
        shutdownForQuit()
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        proc.arguments = ["-c", "sleep 0.4 && open -n \"$1\"", "_", bundlePath]
        try? proc.run()
        NSApp.terminate(nil)
    }

    func requestMicrophoneAccess() {
        AVCaptureDevice.requestAccess(for: .audio) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshPermissions()
            }
        }
    }

    func startPermissionPolling() {
        permissionPollTimer?.invalidate()
        permissionPollTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.refreshPermissions()
            }
        }
    }

    func stopPermissionPolling() {
        permissionPollTimer?.invalidate()
        permissionPollTimer = nil
    }

    func openSystemSettings(_ pane: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)") {
            NSWorkspace.shared.open(url)
        }
    }

    // MARK: - Connect / Disconnect / Safety

    func toggleConnect() {
        if phase == "offline" {
            connect()
        } else {
            disconnect(reason: "user")
        }
    }

    func connect() {
        clearBanner()
        guard ensureBridgeRunning() else { return }
        if !hasScreenPermission {
            showPermissionsSection = true
            showBanner("Allow Screen Recording, then relaunch to activate.", isError: true)
            return
        }

        // Seamless automatic OS control: active whenever Accessibility is granted, observe-only otherwise.
        actEnabled = hasAccessibilityPermission

        wakeGeneration &+= 1
        let gen = wakeGeneration
        wakeTask?.cancel()

        // 1. If a local engine is already listening on 127.0.0.1:localPort, connect immediately (0 s).
        if isLocalEngineListening(host: localHost, port: localPort) {
            sendCoreConnect(url: "tcp://\(localHost):\(localPort)", jwt: nil, spki: nil)
            return
        }

        // 2. Otherwise, check Keychain or local `~/.runpod/config.toml` (auto-managed H200 until Cloud backend is wired).
        let apiKey = Keychain.load(account: .runpodApiKey) ?? Keychain.importRunPodKeyFromLocalConfig()
        guard let apiKey, !apiKey.isEmpty else {
            showBanner("No local engine running and LiveVLM Cloud backend is not connected yet.", isError: true)
            return
        }

        phase = "waking"
        activity = "idle"
        wakeStageLabel = "Starting GPU…"
        wakeProgress = 0.08
        wakeEtaSeconds = 30

        wakeTask = Task { [weak self] in
            guard let self else { return }
            await self.wakeAndConnectBYORunPod(apiKey: apiKey, generation: gen)
        }
    }

    private func isLocalEngineListening(host: String, port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(port).bigEndian
        guard host.withCString({ inet_pton(AF_INET, $0, &addr.sin_addr) == 1 }) else { return false }
        return withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
            }
        }
    }

    private func wakeAndConnectBYORunPod(apiKey: String, generation: UInt64) async {
        do {
            let snap = try await RunPodClient.fetchAccount(apiKey: apiKey)
            guard generation == wakeGeneration else { return }
            runPodBalance = snap.balanceUsd
            runPodPods = snap.pods
            runPodVolumes = snap.volumes
            if snap.balanceUsd < 0.50 {
                throw NSError(domain: "LiveVLM", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: String(format: "RunPod balance is low ($%.2f). Top up before launching an H200.", snap.balanceUsd)
                ])
            }

            var podId: String
            if let chosen = selectedPodId, let pod = snap.pods.first(where: { $0.id == chosen }) {
                podId = pod.id
                if !pod.isRunning {
                    wakeStageLabel = "Resuming pod \(pod.name)..."
                    wakeProgress = 0.18
                    try await RunPodClient.resumePod(apiKey: apiKey, podId: podId)
                }
            } else if let running = snap.pods.first(where: { $0.isRunning && $0.gpuName.contains("H200") && (managedPodIds.contains($0.id) || $0.name.hasPrefix("livevlm")) }) {
                podId = running.id
            } else {
                wakeStageLabel = "Deploying H200 SXM on \(selectedVolumeId)..."
                wakeProgress = 0.15
                let pubKey = SshTunnelManager.readPublicKey(forPrivateKey: sshKeyPath)
                podId = try await RunPodClient.deployH200Pod(
                    apiKey: apiKey,
                    name: "livevlm-h200",
                    networkVolumeId: selectedVolumeId,
                    imageName: runPodImage,
                    publicKey: pubKey
                )
            }
            guard generation == wakeGeneration else { return }
            recordManagedPod(podId)
            activeManagedPodId = podId
            selectedPodId = podId
            if activePodStartedAt == nil {
                activePodStartedAt = Date()
            }
            scheduleAutoTerminateSafetyCap(podId: podId)

            // Wait for public SSH port (fail fast if pod exits or disappears).
            wakeStageLabel = "Waiting for H200 SSH port..."
            wakeProgress = 0.25
            var sshPort: RunPodPort?
            for _ in 0..<90 {
                try Task.checkCancellation()
                guard generation == wakeGeneration else { return }
                guard let info = try await RunPodClient.fetchPod(apiKey: apiKey, podId: podId) else {
                    throw NSError(domain: "LiveVLM", code: 3, userInfo: [
                        NSLocalizedDescriptionKey: "RunPod pod \(podId) no longer exists."
                    ])
                }
                if info.isStoppedOrExited {
                    throw NSError(domain: "LiveVLM", code: 3, userInfo: [
                        NSLocalizedDescriptionKey: "RunPod pod \(podId) transitioned to \(info.desiredStatus)."
                    ])
                }
                if let sp = info.sshPort {
                    sshPort = sp
                    if info.uptimeSeconds > 0 {
                        activePodStartedAt = Date().addingTimeInterval(Double(-info.uptimeSeconds))
                    }
                    break
                }
                try await Task.sleep(nanoseconds: 2_000_000_000)
            }
            guard let sp = sshPort else {
                throw NSError(domain: "LiveVLM", code: 3, userInfo: [
                    NSLocalizedDescriptionKey: "Timed out waiting for H200 pod \(podId) SSH port."
                ])
            }

            if autoLaunchRemoteEngine {
                wakeStageLabel = "Starting engine on H200..."
                wakeProgress = 0.40
                let envFullFrames = ProcessInfo.processInfo.environment["LIVEVLM_FULL_FRAMES"]
                let useFullFrames: Bool = {
                    if let v = envFullFrames { return v != "0" }
                    if UserDefaults.standard.object(forKey: "fullFramesEnabled") != nil {
                        return UserDefaults.standard.bool(forKey: "fullFramesEnabled")
                    }
                    return true
                }()
                try await sshTunnel.ensureRemoteEngineStarted(
                    host: sp.ip,
                    sshPort: sp.publicPort,
                    keyPath: sshKeyPath,
                    autoLaunch: true,
                    maxLifetimeSeconds: Int(terminateAfterHours * 3600.0),
                    fullFrames: useFullFrames
                )
            }
            guard generation == wakeGeneration else { return }

            wakeStageLabel = "Opening encrypted SSH tunnel..."
            wakeProgress = 0.50
            try sshTunnel.startTunnel(host: sp.ip, sshPort: sp.publicPort, keyPath: sshKeyPath)

            // Poll actual `/health/status` through the tunnel (never trust local `-L` TCP handshake!).
            // HF BF16 + LoRA load takes ~100 s; packed `.lvlm` takes ~7 s.
            let healthUrl = "http://127.0.0.1:\(sshTunnel.localHealthPort)/health/status"
            var ready = false
            for _ in 0..<240 {
                try Task.checkCancellation()
                guard generation == wakeGeneration else { return }
                if !sshTunnel.isTunnelRunning {
                    let detail = sshTunnel.lastTunnelError
                    throw NSError(domain: "LiveVLM.SSH", code: 5, userInfo: [
                        NSLocalizedDescriptionKey: detail.isEmpty ? "SSH tunnel exited unexpectedly." : "SSH tunnel exited: \(detail)"
                    ])
                }
                if let h = await RunPodClient.fetchHealth(urlString: healthUrl) {
                    wakeProgress = max(0.55, min(0.98, 0.50 + 0.48 * (h.bootProgressPct / 100.0)))
                    wakeEtaSeconds = h.etaSeconds
                    let pctInt = Int(h.bootProgressPct.rounded())
                    wakeStageLabel = "H200: \(h.bootStage.replacingOccurrences(of: "_", with: " ")) (\(pctInt)%)"
                    if h.status == "ready" {
                        ready = true
                        break
                    }
                }
                try await Task.sleep(nanoseconds: 1_000_000_000)
            }
            guard ready else {
                throw NSError(domain: "LiveVLM", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "Timed out waiting for Qwen4 BF16 engine `/health/status` to report ready."
                ])
            }
            guard generation == wakeGeneration else { return }

            wakeStageLabel = nil
            wakeProgress = 1.0
            wakeEtaSeconds = nil
            sendCoreConnect(url: "tcp://127.0.0.1:\(sshTunnel.localEnginePort)", jwt: nil, spki: nil)
        } catch is CancellationError {
            if generation == wakeGeneration {
                wakeStageLabel = nil
                phase = "offline"
            }
        } catch {
            if generation == wakeGeneration {
                wakeStageLabel = nil
                phase = "offline"
                sshTunnel.stop()
                showBanner(error.localizedDescription, isError: true)
            }
        }
    }

    private func sendCoreConnect(url: String, jwt: String?, spki: String?) {
        guard ensureBridgeRunning() else {
            phase = "offline"
            return
        }
        var cmd: [String: Any] = [
            "cmd": "connect",
            "url": url,
            "source": "screen",
            "display": selectedDisplay,
            "max_width": maxWidth,
            "fps": targetFps,
            "act": actEnabled,
            "canvas": canvasEnabled,
            "mic": true,
            "mic_muted": micMuted,
            "aec": true,
            "voice": voiceEnabled ? "pocket" : "off",
            "speaker": speaker,
            "excluded_app_pids": [Int(ProcessInfo.processInfo.processIdentifier)],
            "excluded_window_ids": excludedWindowIds.map { Int($0) },
        ]
        if let jwt { cmd["jwt"] = jwt }
        if let spki { cmd["spki_sha256"] = spki }
        phase = "connecting"
        if bridge?.sendCommand(cmd) != true {
            phase = "offline"
            showBanner("Could not reach mac-client helper process.", isError: true)
        }
    }

    func disconnect(reason: String = "user") {
        wakeGeneration &+= 1
        wakeTask?.cancel()
        wakeTask = nil
        wakeStageLabel = nil
        bridge?.sendCommand(["cmd": "disconnect", "reason": reason])
        sshTunnel.stop()
        phase = "offline"
        activity = "idle"
        actionsPaused = false
        rttMs = nil
        micRms = 0
        voiceLow = 0
        voiceMid = 0
        voiceHigh = 0
        userSpeakingActive = false
        stopSessionClock()
    }

    /// Strictly idempotent stop-only Emergency Stop (safe to panic-mash `⌘⇧Space` or `Esc×2`!).
    /// Requires an explicit click on Resume in the UI to re-arm.
    func triggerEmergencyStop() {
        bridge?.sendCommand(["cmd": "emergency_stop"])
        if phase == "connected" || phase == "connecting" || phase == "paused" {
            actionsPaused = true
            phase = "paused"
            activity = "idle"
        }
    }

    func resumeFromPause() {
        guard phase == "paused" else { return }
        actionsPaused = false
        bridge?.sendCommand([
            "cmd": "set_config",
            "actions_paused": false,
        ])
    }

    func setActEnabled(_ enabled: Bool) {
        if enabled && !hasAccessibilityPermission {
            showBanner("Grant Accessibility permission first to enable Live Control.", isError: true)
            onOpenOnboarding?()
            return
        }
        if enabled && !actReminderShown {
            actReminderShown = true
            showFirstActReminder = true
        }
        actEnabled = enabled
        bridge?.sendCommand(["cmd": "set_config", "act": enabled])
    }

    func toggleMicMute() {
        micMuted.toggle()
        bridge?.sendCommand(["cmd": "set_config", "mic_muted": micMuted])
    }

    func setCanvasEnabled(_ enabled: Bool) {
        canvasEnabled = enabled
        bridge?.sendCommand(["cmd": "set_config", "canvas": enabled])
    }

    func clearCanvas() {
        bridge?.sendCommand(["cmd": "clear_canvas"])
    }

    func previewVoice() {
        guard ensureBridgeRunning() else { return }
        bridge?.sendCommand([
            "cmd": "preview_voice",
            "speaker": speaker,
            "voice": "pocket",
            "text": "Ready when you are.",
        ])
    }

    func sendComposerText() {
        let text = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        composerText = ""
        bridge?.sendCommand(["cmd": "say", "text": text, "as_heard": false])
    }

    // MARK: - RunPod Management & Cost Safety

    private func recordManagedPod(_ podId: String) {
        managedPodIds.insert(podId)
        UserDefaults.standard.set(Array(managedPodIds), forKey: "managedPodIds")
    }

    func saveRunPodKey(_ key: String) {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            Keychain.delete(account: .runpodApiKey)
            hasRunPodKey = false
            runPodBalance = nil
            runPodPods = []
        } else {
            hasRunPodKey = Keychain.save(trimmed, account: .runpodApiKey)
            Task { await refreshRunPodAccount() }
        }
    }

    func importRunPodKeyFromToml() {
        if let key = Keychain.importRunPodKeyFromLocalConfig() {
            saveRunPodKey(key)
            showBanner("Imported RunPod API key into macOS Keychain.", isError: false)
        } else {
            showBanner("No `~/.runpod/config.toml` apikey found.", isError: true)
        }
    }

    func refreshRunPodAccount() async {
        guard let key = Keychain.load(account: .runpodApiKey) ?? Keychain.importRunPodKeyFromLocalConfig(), !key.isEmpty else { return }
        do {
            let snap = try await RunPodClient.fetchAccount(apiKey: key)
            runPodBalance = snap.balanceUsd
            runPodPods = snap.pods
            runPodVolumes = snap.volumes
            // Only adopt pods created/tracked by LiveVLM (never unrelated pods on the user's account!).
            let trackedRunning = snap.pods.first {
                $0.isRunning && (managedPodIds.contains($0.id) || ($0.name.hasPrefix("livevlm") && $0.gpuName.contains("H200")))
            }
            if let running = trackedRunning {
                activeManagedPodId = running.id
                if running.uptimeSeconds > 0 {
                    activePodStartedAt = Date().addingTimeInterval(Double(-running.uptimeSeconds))
                }
            } else if let cur = activeManagedPodId, !snap.pods.contains(where: { $0.id == cur && $0.isRunning }) {
                activeManagedPodId = nil
                activePodStartedAt = nil
                activePodSpendUsd = 0
            }
        } catch {
            showBanner("RunPod refresh failed: \(error.localizedDescription)", isError: true)
        }
    }

    @discardableResult
    func stopManagedPod(terminate: Bool) async -> Bool {
        guard let podId = activeManagedPodId ?? selectedPodId,
              let key = Keychain.load(account: .runpodApiKey) ?? Keychain.importRunPodKeyFromLocalConfig() else { return false }
        disconnect(reason: terminate ? "pod_terminate" : "pod_stop")
        autoTerminateTask?.cancel()
        do {
            if terminate {
                try await RunPodClient.terminatePod(apiKey: key, podId: podId)
                showBanner("Terminated RunPod pod \(podId).", isError: false)
            } else {
                try await RunPodClient.stopPod(apiKey: key, podId: podId)
                showBanner("Stopped RunPod pod \(podId).", isError: false)
            }
            activeManagedPodId = nil
            activePodStartedAt = nil
            activePodSpendUsd = 0
            await refreshRunPodAccount()
            return true
        } catch {
            showBanner("Pod \(terminate ? "terminate" : "stop") FAILED — pod \(podId) may still be billing: \(error.localizedDescription)", isError: true)
            return false
        }
    }

    private func scheduleAutoTerminateSafetyCap(podId: String) {
        autoTerminateTask?.cancel()
        let hours = max(0.5, terminateAfterHours)
        let seconds = UInt64(hours * 3600.0)
        autoTerminateTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: seconds * 1_000_000_000)
            guard !Task.isCancelled else { return }
            guard let apiKey = Keychain.load(account: .runpodApiKey) ?? Keychain.importRunPodKeyFromLocalConfig(), !apiKey.isEmpty else {
                await MainActor.run {
                    self?.showBanner("Safety cap reached for pod \(podId), but RunPod key is missing from Keychain! Terminate manually.", isError: true)
                }
                return
            }
            var succeeded = false
            var lastErr = ""
            for attempt in 1...3 {
                do {
                    try await RunPodClient.terminatePod(apiKey: apiKey, podId: podId)
                    succeeded = true
                    break
                } catch {
                    lastErr = error.localizedDescription
                    try? await Task.sleep(nanoseconds: UInt64(attempt) * 2_000_000_000)
                }
            }
            await MainActor.run {
                guard let self else { return }
                self.disconnect(reason: "auto_terminate_cap")
                if succeeded {
                    self.activeManagedPodId = nil
                    self.activePodStartedAt = nil
                    self.activePodSpendUsd = 0
                    self.showBanner("Auto-terminated H200 pod \(podId) after \(hours)h safety cap.", isError: false)
                } else {
                    self.showBanner("FAILED to auto-terminate pod \(podId) (\(lastErr))! Pod may still be billing — terminate manually.", isError: true)
                }
            }
        }
    }

    private func startBurnTicker() {
        burnTimer?.invalidate()
        burnTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let started = self.activePodStartedAt else { return }
                let hours = Date().timeIntervalSince(started) / 3600.0
                self.activePodSpendUsd = max(0, hours * RunPodClient.h200HourlyUsd)
            }
        }
    }

    // MARK: - Core Event Handling

    private func handleCoreEvent(_ event: CoreEvent) {
        switch event {
        case .ready(_, let tts):
            if tts == "ready" { ttsDetail = "Pocket TTS warm" }
        case .ttsProgress(_, _, let detail):
            ttsDetail = detail
        case .probeResult(let screen, let access, let list):
            hasScreenPermission = screen || CGPreflightScreenCaptureAccess()
            hasAccessibilityPermission = access || AXIsProcessTrusted()
            displays = list
            if selectedDisplay >= list.count { selectedDisplay = 0 }
        case .state(let p, let a, let rtt, let actOn, let paused, let muted):
            if phase != "waking" || p == "connected" || p == "paused" {
                phase = p
            }
            if p == "connected" {
                startSessionClockIfNeeded()
            } else if p == "offline" {
                stopSessionClock()
            }
            activity = a
            if let rtt { rttMs = rtt }
            actEnabled = actOn
            actionsPaused = paused
            if p != "offline" {
                micMuted = muted
            }
        case .transcript(let role, let text, let streaming, let at):
            if streaming, !lastTurnEnded, let last = transcripts.last, last.role == role {
                transcripts[transcripts.count - 1].text += text
                transcripts[transcripts.count - 1].at = at
            } else {
                lastTurnEnded = !streaming
                transcripts.append(TranscriptItem(role: role, text: text, at: at))
                if transcripts.count > 120 {
                    transcripts.removeFirst(transcripts.count - 120)
                }
            }
        case .turnEnd:
            lastTurnEnded = true
        case .action(let id, let kind, let summary, let dryRun, let status, let error):
            actions.append(ActionChip(actionId: id, kind: kind, summary: summary, dryRun: dryRun, status: status, error: error))
            if actions.count > 60 {
                actions.removeFirst(actions.count - 60)
            }
        case .metrics(let f, let sq, let kb, let rms, let hk):
            fps = f
            medianSquares = sq
            kbPerS = kb
            micRms = rms
            heldKeys = hk
        case .audioLevels(let mic, let vLo, let vMi, let vHi):
            micRms = mic
            voiceLow = vLo
            voiceMid = vMi
            voiceHigh = vHi
            let modelAudible = (vLo + vMi + vHi) > 0.06
            // User-speaking color triggers cleanly when mic energy rises above ambient noise while model isn't talking.
            userSpeakingActive = (phase == "connected") && !modelAudible && (mic > 0.025)
        case .warning(_, let msg):
            showBanner(msg, isError: false)
        case .error(_, let msg):
            showBanner(msg, isError: true)
        case .processExited(let status):
            let wasActive = (phase != "offline")
            phase = "offline"
            activity = "idle"
            actionsPaused = false
            if wasActive {
                showBanner("Core helper exited (status \(status)). Re-initializing helper...", isError: true)
            }
            if coreRestartAttempts < 3 {
                coreRestartAttempts += 1
                let delayNs = UInt64(coreRestartAttempts) * 500_000_000
                Task { @MainActor [weak self] in
                    try? await Task.sleep(nanoseconds: delayNs)
                    _ = self?.startBridge()
                }
            }
        }
    }

    func showBanner(_ message: String, isError: Bool) {
        bannerMessage = message
        bannerIsError = isError
    }

    func clearBanner() {
        bannerMessage = nil
    }

    private func startSessionClockIfNeeded() {
        if sessionStartedAt == nil {
            sessionStartedAt = Date()
            sessionElapsedSeconds = 0
        }
        guard sessionClockTimer == nil else { return }
        sessionClockTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let started = self.sessionStartedAt else { return }
                self.sessionElapsedSeconds = max(0, Int(Date().timeIntervalSince(started)))
            }
        }
    }

    private func stopSessionClock() {
        sessionClockTimer?.invalidate()
        sessionClockTimer = nil
        sessionStartedAt = nil
        sessionElapsedSeconds = 0
    }

    func formattedSessionElapsed() -> String {
        let m = sessionElapsedSeconds / 60
        let s = sessionElapsedSeconds % 60
        return String(format: "%02d:%02d", m, s)
    }

    func shutdownForQuit() {
        wakeGeneration &+= 1
        wakeTask?.cancel()
        autoTerminateTask?.cancel()
        burnTimer?.invalidate()
        sessionClockTimer?.invalidate()
        permissionPollTimer?.invalidate()
        hotKeyManager?.stop()
        sshTunnel.stop()
        bridge?.stop()
    }
}
