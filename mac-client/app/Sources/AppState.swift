import AppKit
import ApplicationServices
import AuthenticationServices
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

enum OnboardingStage: Equatable {
    case signedOut
    case checkingAccount
    case needsSubscription
    case needsAccessibility
    case needsScreenRecording
    case ready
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

    // LiveVLM Cloud auth, billing & staged onboarding
    @Published var cloudBaseURL: String
    @Published var cloudAccount: CloudAccount?
    @Published var onboardingStage: OnboardingStage = .signedOut
    @Published var awaitingOAuth: Bool = false
    @Published var awaitingCheckout: Bool = false
    @Published var accountCheckFailed: Bool = false
    @Published var screenRecordingRequested: Bool = false
    @Published var activeCloudSessionId: String?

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
    private var checkoutPollTask: Task<Void, Never>?
    private var reconnectTask: Task<Void, Never>?
    private var autoTerminateTask: Task<Void, Never>?
    private var excludedWindowIds: [UInt32] = []
    private var actReminderShown = false
    private var lastTurnEnded = true
    private var managedPodIds: Set<String> = []
    private var coreRestartAttempts = 0
    private var cloudAuthToken: String?
    private var cloudRefreshToken: String?
    private var activeRefreshTask: Task<String, Error>?
    private var refreshGeneration: UInt64 = 0
    private var pendingAuthState: String?
    private var pendingAuthStartedAt: Date?
    private var webAuthSession: ASWebAuthenticationSession?
    private var webAuthContextProvider: WebAuthAnchorProvider?
    private var isAttemptingCloudReconnect = false
    private var cloudReconnectAttempts = 0
    private let isLocalDevOverride: Bool

    var onOpenOnboarding: (() -> Void)?
    var onOpenSettings: (() -> Void)?
    var onOAuthCompleted: (() -> Void)?

    init() {
        let ud = UserDefaults.standard
        self.cloudBaseURL = CloudClient.defaultBaseURL
        self.isLocalDevOverride = (ProcessInfo.processInfo.environment["LIVEVLM_LOCAL_DEV"] == "1")
        self.mode = ConnectionMode(rawValue: ud.string(forKey: "mode") ?? "") ?? .liveCloud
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
        self.hasRunPodKey = false
        self.cloudAuthToken = Keychain.load(account: .cloudAuthToken)
        self.cloudRefreshToken = Keychain.load(account: .cloudRefreshToken)

        startBridge()
        startHotKeys()
        observeSleepAndDisplayNotifications()
        refreshPermissions()
        recomputeOnboardingStage()

        if !isLocalDevOverride, cloudAuthToken != nil {
            Task { await refreshCloudAccount() }
        }
    }

    // MARK: - LiveVLM Cloud Onboarding (Auth -> Monthly Subscription -> Accessibility -> Ready)

    func recomputeOnboardingStage() {
        let next: OnboardingStage
        if isLocalDevOverride {
            if !hasAccessibilityPermission {
                next = .needsAccessibility
            } else if !hasScreenPermission {
                next = .needsScreenRecording
            } else {
                next = .ready
            }
        } else if cloudAuthToken == nil {
            next = .signedOut
        } else if let acct = cloudAccount {
            if !acct.canStartSession {
                next = .needsSubscription
            } else if !hasAccessibilityPermission {
                next = .needsAccessibility
            } else if !hasScreenPermission {
                next = .needsScreenRecording
            } else {
                next = .ready
            }
        } else {
            next = .checkingAccount
        }

        if onboardingStage != next {
            onboardingStage = next
        }

        if next == .needsAccessibility || next == .needsScreenRecording {
            startPermissionPolling()
        } else {
            stopPermissionPolling()
        }
    }

    func beginOAuth(provider: CloudAuthProvider, presentationAnchor: NSWindow?) {
        clearBanner()
        let nonce: String
        do {
            nonce = try CloudClient.generateOAuthState()
        } catch {
            showBanner(error.localizedDescription, isError: true)
            return
        }
        pendingAuthState = nonce
        pendingAuthStartedAt = Date()
        awaitingOAuth = true
        do {
            let url = try CloudClient.authURL(baseURL: cloudBaseURL, provider: provider, state: nonce)
            // Prefer system-isolated ASWebAuthenticationSession so no other local app can hijack `livevlm://`.
            if let anchor = presentationAnchor {
                webAuthSession?.cancel()
                let providerCtx = WebAuthAnchorProvider(window: anchor)
                let session = ASWebAuthenticationSession(
                    url: url,
                    callbackURLScheme: "livevlm"
                ) { [weak self] callbackURL, error in
                    Task { @MainActor [weak self] in
                        guard let self, self.pendingAuthState == nonce else { return }
                        self.webAuthSession = nil
                        self.webAuthContextProvider = nil
                        if let callbackURL {
                            if self.handleDeepLink(callbackURL, fromWebAuthSession: true) {
                                self.onOAuthCompleted?()
                            }
                        } else {
                            self.awaitingOAuth = false
                            self.pendingAuthState = nil
                            self.pendingAuthStartedAt = nil
                            if let err = error as? ASWebAuthenticationSessionError,
                               err.code == .canceledLogin
                            {
                                return
                            }
                            if let error {
                                self.showBanner(error.localizedDescription, isError: true)
                            }
                        }
                    }
                }
                session.presentationContextProvider = providerCtx
                session.prefersEphemeralWebBrowserSession = false
                webAuthContextProvider = providerCtx
                webAuthSession = session
                if !session.start() {
                    webAuthSession = nil
                    webAuthContextProvider = nil
                    NSWorkspace.shared.open(url)
                }
            } else {
                NSWorkspace.shared.open(url)
            }
        } catch {
            awaitingOAuth = false
            pendingAuthState = nil
            pendingAuthStartedAt = nil
            showBanner(error.localizedDescription, isError: true)
        }
    }

    @discardableResult
    func handleDeepLink(_ url: URL, fromWebAuthSession: Bool = false) -> Bool {
        guard url.scheme?.lowercased() == "livevlm" else { return false }
        let host = url.host?.lowercased() ?? ""
        let path = url.path.lowercased()
        let comps = URLComponents(url: url, resolvingAgainstBaseURL: false)
        let items = comps?.queryItems ?? []

        if host == "auth" && (path == "/callback" || path.isEmpty) {
            // While an isolated ASWebAuthenticationSession is active, ignore external browser callbacks
            // so another Safari tab cannot inject a Login CSRF deep link.
            if !fromWebAuthSession && webAuthSession != nil {
                return false
            }
            // Silently ignore stray external auth callbacks if no login is in progress.
            guard let expectedState = pendingAuthState,
                  let started = pendingAuthStartedAt
            else {
                return false
            }
            let token = items.first(where: { $0.name == "token" })?.value ?? ""
            let refreshToken = items.first(where: { $0.name == "refresh_token" })?.value ?? ""
            let returnedState = items.first(where: { $0.name == "state" })?.value ?? ""
            guard Date().timeIntervalSince(started) <= 900,
                  Self.constantTimeEquals(returnedState, expectedState),
                  !token.isEmpty
            else {
                pendingAuthState = nil
                pendingAuthStartedAt = nil
                awaitingOAuth = false
                showBanner("Sign-in verification expired. Please try again.", isError: true)
                return true
            }
            pendingAuthState = nil
            pendingAuthStartedAt = nil
            awaitingOAuth = false
            clearBanner()
            if Keychain.save(token, account: .cloudAuthToken) {
                cloudAuthToken = token
                if !refreshToken.isEmpty {
                    _ = Keychain.save(refreshToken, account: .cloudRefreshToken)
                    cloudRefreshToken = refreshToken
                } else {
                    Keychain.delete(account: .cloudRefreshToken)
                    cloudRefreshToken = nil
                }
                accountCheckFailed = false
                recomputeOnboardingStage()
                Task { await refreshCloudAccount() }
            } else {
                showBanner("Could not store session in Keychain.", isError: true)
            }
            return true
        } else if host == "billing" {
            if path == "/cancel" {
                checkoutPollTask?.cancel()
                checkoutPollTask = nil
                awaitingCheckout = false
                clearBanner()
                return true
            }
            clearBanner()
            Task { await refreshCloudAccount() }
            return true
        }
        return false
    }

    private static func constantTimeEquals(_ lhs: String, _ rhs: String) -> Bool {
        let a = Array(lhs.utf8)
        let b = Array(rhs.utf8)
        guard a.count == b.count else { return false }
        var diff: UInt8 = 0
        for i in 0..<a.count {
            diff |= a[i] ^ b[i]
        }
        return diff == 0
    }

    /// Single-flight access token refresh on 401 so concurrent callers coalesce onto one rotation
    /// and never trigger refresh-token replay revocation.
    /// Throws `CloudClientError.unauthorized` ONLY when no refresh token exists or the server
    /// explicitly rejects the refresh token with 401; transient network/5xx errors propagate
    /// unchanged so valid Keychain credentials are never wiped on flaky Wi-Fi or deploys.
    private func tryRefreshCloudToken(failedToken: String) async throws -> String {
        if let current = cloudAuthToken, !current.isEmpty, current != failedToken {
            return current
        }
        if let existing = activeRefreshTask {
            return try await existing.value
        }
        guard let rt = cloudRefreshToken, !rt.isEmpty else {
            throw CloudClientError.unauthorized
        }
        refreshGeneration &+= 1
        let gen = refreshGeneration
        let base = cloudBaseURL
        let task = Task<String, Error> { @MainActor [weak self] in
            defer {
                if let self, self.refreshGeneration == gen {
                    self.activeRefreshTask = nil
                }
            }
            do {
                let refreshed = try await CloudClient.refreshAuth(baseURL: base, refreshToken: rt)
                guard let self else { throw CancellationError() }
                // Only commit if user hasn't signed out or re-logged in while refresh was in flight.
                guard self.refreshGeneration == gen, self.cloudRefreshToken == rt else {
                    throw CancellationError()
                }
                if Keychain.save(refreshed.token, account: .cloudAuthToken) {
                    self.cloudAuthToken = refreshed.token
                }
                if Keychain.save(refreshed.refreshToken, account: .cloudRefreshToken) {
                    self.cloudRefreshToken = refreshed.refreshToken
                }
                return refreshed.token
            } catch CloudClientError.unauthorized {
                if let self, self.refreshGeneration == gen, self.cloudRefreshToken == rt {
                    self.cloudRefreshToken = nil
                    Keychain.delete(account: .cloudRefreshToken)
                }
                throw CloudClientError.unauthorized
            }
        }
        activeRefreshTask = task
        return try await task.value
    }

    private func withValidCloudToken<T>(_ op: (String) async throws -> T) async throws -> T {
        guard let token = cloudAuthToken, !token.isEmpty else {
            throw CloudClientError.unauthorized
        }
        do {
            return try await op(token)
        } catch CloudClientError.unauthorized {
            let refreshed = try await tryRefreshCloudToken(failedToken: token)
            return try await op(refreshed)
        }
    }

    private func endCloudSessionBestEffort(sessionId: String) {
        Task { [weak self] in
            guard let self else { return }
            let base = self.cloudBaseURL
            if let token = self.cloudAuthToken, !token.isEmpty {
                do {
                    try await self.withValidCloudToken { tok in
                        try await CloudClient.endSessionStrict(baseURL: base, token: tok, sessionId: sessionId)
                    }
                    return
                } catch {
                    // Best-effort cleanup only; never force logout on background disconnect error.
                }
                await CloudClient.endSession(baseURL: base, token: token, sessionId: sessionId)
            }
        }
    }

    func refreshCloudAccount() async {
        guard !isLocalDevOverride else {
            recomputeOnboardingStage()
            return
        }
        guard let token = cloudAuthToken, !token.isEmpty else {
            cloudAccount = nil
            recomputeOnboardingStage()
            return
        }
        _ = token
        do {
            let acct = try await withValidCloudToken { tok in
                try await CloudClient.fetchMe(baseURL: self.cloudBaseURL, token: tok)
            }
            cloudAccount = acct
            accountCheckFailed = false
            if acct.canStartSession {
                awaitingCheckout = false
                checkoutPollTask?.cancel()
                checkoutPollTask = nil
                clearBanner()
            }
            refreshPermissions()
            recomputeOnboardingStage()
        } catch CloudClientError.unauthorized {
            clearCloudSession()
            showBanner("Session expired. Sign in again.", isError: false)
        } catch {
            accountCheckFailed = true
            if cloudAccount == nil {
                showBanner("Could not reach LiveVLM Cloud.", isError: true)
            }
            recomputeOnboardingStage()
        }
    }

    func clearCloudSession() {
        refreshGeneration &+= 1
        checkoutPollTask?.cancel()
        checkoutPollTask = nil
        activeRefreshTask?.cancel()
        activeRefreshTask = nil
        awaitingCheckout = false
        awaitingOAuth = false
        pendingAuthState = nil
        pendingAuthStartedAt = nil
        if let rt = cloudRefreshToken, !rt.isEmpty {
            let base = cloudBaseURL
            Task { await CloudClient.logout(baseURL: base, refreshToken: rt) }
        }
        Keychain.delete(account: .cloudAuthToken)
        Keychain.delete(account: .cloudRefreshToken)
        cloudAuthToken = nil
        cloudRefreshToken = nil
        cloudAccount = nil
        accountCheckFailed = false
        recomputeOnboardingStage()
    }

    func openCloudCheckout() {
        clearBanner()
        guard let token = cloudAuthToken, !token.isEmpty else {
            clearCloudSession()
            return
        }
        _ = token
        let plan: String
        if let acct = cloudAccount, acct.subscriptionStatus == "active", acct.balanceSeconds < 60 {
            plan = "topup"
        } else {
            plan = "starter"
        }
        awaitingCheckout = true
        Task { [weak self] in
            guard let self else { return }
            do {
                let url = try await self.withValidCloudToken { tok in
                    try await CloudClient.createCheckoutURL(baseURL: self.cloudBaseURL, token: tok, plan: plan)
                }
                NSWorkspace.shared.open(url)
                self.startCheckoutPolling()
            } catch CloudClientError.unauthorized {
                self.clearCloudSession()
            } catch {
                self.awaitingCheckout = false
                self.showBanner(error.localizedDescription, isError: true)
            }
        }
    }

    private func startCheckoutPolling() {
        checkoutPollTask?.cancel()
        checkoutPollTask = Task { [weak self] in
            for _ in 0..<200 {
                try? await Task.sleep(nanoseconds: 3_000_000_000)
                if Task.isCancelled { return }
                guard let self else { return }
                await self.refreshCloudAccount()
                if self.cloudAccount?.canStartSession == true || self.onboardingStage == .signedOut {
                    return
                }
            }
            await MainActor.run { [weak self] in
                self?.awaitingCheckout = false
            }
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
        if hasScreenPermission {
            screenRecordingRequested = false
        }
        bridge?.sendCommand(["cmd": "probe"])
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: micPermission = "granted"
        case .denied, .restricted: micPermission = "denied"
        case .notDetermined: micPermission = "not_determined"
        @unknown default: micPermission = "not_determined"
        }
        recomputeOnboardingStage()
    }

    func requestScreenRecordingAccess() {
        // Registers LiveVLM.app in System Settings -> Screen & System Audio Recording and shows native prompt.
        screenRecordingRequested = true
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
        guard permissionPollTimer == nil else { return }
        permissionPollTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let nextScreen = CGPreflightScreenCaptureAccess()
                let nextAccess = AXIsProcessTrusted()
                if nextScreen != self.hasScreenPermission || nextAccess != self.hasAccessibilityPermission {
                    self.refreshPermissions()
                }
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
        refreshPermissions()
        guard ensureBridgeRunning() else { return }
        guard onboardingStage == .ready else {
            return
        }

        // Seamless automatic OS control: active whenever Accessibility is granted, observe-only otherwise.
        actEnabled = hasAccessibilityPermission

        wakeGeneration &+= 1
        let gen = wakeGeneration
        wakeTask?.cancel()
        reconnectTask?.cancel()
        reconnectTask = nil
        isAttemptingCloudReconnect = false
        cloudReconnectAttempts = 0
        if let staleSid = activeCloudSessionId {
            activeCloudSessionId = nil
            endCloudSessionBestEffort(sessionId: staleSid)
        }

        if isLocalDevOverride && isLocalEngineListening(host: localHost, port: localPort) {
            sendCoreConnect(url: "tcp://\(localHost):\(localPort)", jwt: nil, spki: nil)
            return
        }

        guard let token = cloudAuthToken, !token.isEmpty else {
            clearCloudSession()
            return
        }

        phase = "waking"
        activity = "idle"
        wakeStageLabel = "Starting GPU…"
        wakeProgress = 0.08
        wakeEtaSeconds = 35

        wakeTask = Task { [weak self] in
            guard let self else { return }
            await self.wakeAndConnectLiveCloud(token: token, generation: gen)
        }
    }

    private func wakeAndConnectLiveCloud(token: String, generation: UInt64) async {
        _ = token
        do {
            let nonce = UUID().uuidString
            let start = try await withValidCloudToken { tok in
                try await CloudClient.createSession(
                    baseURL: self.cloudBaseURL,
                    token: tok,
                    clientNonce: nonce,
                    traceOptIn: false
                )
            }
            guard generation == wakeGeneration else { return }

            switch start {
            case .ready(let sid, _, let wssUrl, let spki, let jwt):
                activeCloudSessionId = sid
                wakeStageLabel = nil
                wakeProgress = 1.0
                wakeEtaSeconds = nil
                sendCoreConnect(url: wssUrl, jwt: jwt, spki: spki)

            case .booting(let sid, _, let eventsUrl):
                activeCloudSessionId = sid
                try await streamCloudBootEvents(eventsUrl: eventsUrl, generation: generation)

            case .queued(let sid, let pos, let eventsUrl):
                activeCloudSessionId = sid
                wakeStageLabel = "Queue #\(pos)…"
                wakeProgress = 0.05
                try await streamCloudBootEvents(eventsUrl: eventsUrl, generation: generation)
            }
        } catch is CancellationError {
            if generation == wakeGeneration {
                wakeStageLabel = nil
                phase = "offline"
            }
        } catch CloudClientError.unauthorized {
            if generation == wakeGeneration {
                wakeStageLabel = nil
                phase = "offline"
                activeCloudSessionId = nil
                clearCloudSession()
                showBanner("Session expired. Sign in again.", isError: false)
            }
        } catch CloudClientError.paymentRequired(let msg) {
            if generation == wakeGeneration {
                wakeStageLabel = nil
                phase = "offline"
                activeCloudSessionId = nil
                await refreshCloudAccount()
                showBanner(msg, isError: false)
            }
        } catch {
            if generation == wakeGeneration {
                wakeStageLabel = nil
                phase = "offline"
                if let sid = activeCloudSessionId, let tok = cloudAuthToken, !tok.isEmpty {
                    activeCloudSessionId = nil
                    Task { await CloudClient.endSession(baseURL: self.cloudBaseURL, token: tok, sessionId: sid) }
                } else {
                    activeCloudSessionId = nil
                }
                showBanner(error.localizedDescription, isError: true)
            }
        }
    }

    private func streamCloudBootEvents(eventsUrl: String, generation: UInt64) async throws {
        try await withValidCloudToken { tok in
            let stream = CloudClient.streamEvents(baseURL: self.cloudBaseURL, token: tok, eventsPath: eventsUrl)
            var connected = false
            for try await ev in stream {
                try Task.checkCancellation()
                guard generation == self.wakeGeneration else { return }
                switch ev {
                case .stage(_, let bootStage, let pct, let eta):
                    self.wakeProgress = max(0.08, min(0.98, pct / 100.0))
                    self.wakeEtaSeconds = eta
                    self.wakeStageLabel = Self.friendlyBootStage(bootStage)
                case .queue(let pos):
                    self.wakeStageLabel = "Queue #\(pos)…"
                    self.wakeProgress = 0.05
                case .ready(_, let wssUrl, let spki, let jwt):
                    connected = true
                    self.wakeStageLabel = nil
                    self.wakeProgress = 1.0
                    self.wakeEtaSeconds = nil
                    self.sendCoreConnect(url: wssUrl, jwt: jwt, spki: spki)
                    return
                case .error(let code, let message):
                    if code == "payment_required" {
                        throw CloudClientError.paymentRequired(message)
                    }
                    throw CloudClientError.serverError(500, message)
                }
            }
            if !connected && generation == self.wakeGeneration {
                throw CloudClientError.invalidResponse("Boot stream closed before session became ready.")
            }
        }
    }

    private static func friendlyBootStage(_ raw: String) -> String {
        let lower = raw.lowercased()
        if lower.hasPrefix("allocating") { return "Starting GPU…" }
        if lower.contains("container") { return "Starting container…" }
        if lower.contains("weight") || lower.contains("load") { return "Loading model…" }
        if lower.contains("warm") || lower.contains("graph") { return "Warming up…" }
        if lower.contains("stt") { return "Preparing audio…" }
        return "Starting…"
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
            for _ in 0..<240 {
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
                try await Task.sleep(nanoseconds: 750_000_000)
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
            for _ in 0..<700 {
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
                try await Task.sleep(nanoseconds: 350_000_000)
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
        reconnectTask?.cancel()
        reconnectTask = nil
        isAttemptingCloudReconnect = false
        wakeStageLabel = nil
        if let sid = activeCloudSessionId {
            activeCloudSessionId = nil
            endCloudSessionBestEffort(sessionId: sid)
        }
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

    func detachActiveCloudSession() -> (baseURL: String, token: String, sessionId: String)? {
        guard let sid = activeCloudSessionId, let token = cloudAuthToken, !token.isEmpty else { return nil }
        activeCloudSessionId = nil
        return (cloudBaseURL, token, sid)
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
            if hasScreenPermission {
                screenRecordingRequested = false
            }
            displays = list
            if selectedDisplay >= list.count { selectedDisplay = 0 }
            recomputeOnboardingStage()
        case .state(let p, let a, let rtt, let actOn, let paused, let muted):
            if p == "connected" {
                isAttemptingCloudReconnect = false
                cloudReconnectAttempts = 0
                wakeStageLabel = nil
            }
            if isAttemptingCloudReconnect && p == "offline" {
                // Keep UI in "connecting" while sticky 30 s reconnect is in flight.
                return
            }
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
        case .warning(let code, let msg):
            if code == "ws_dropped",
               let sid = activeCloudSessionId,
               let token = cloudAuthToken,
               !isAttemptingCloudReconnect,
               cloudReconnectAttempts < 2
            {
                attemptStickyCloudReconnect(sessionId: sid, token: token)
            } else {
                if code == "ws_dropped", let sid = activeCloudSessionId, let token = cloudAuthToken {
                    activeCloudSessionId = nil
                    isAttemptingCloudReconnect = false
                    let base = cloudBaseURL
                    Task { await CloudClient.endSession(baseURL: base, token: token, sessionId: sid) }
                }
                showBanner(msg, isError: false)
            }
        case .error(let code, let msg):
            if code == "payment_required" {
                reconnectTask?.cancel()
                reconnectTask = nil
                isAttemptingCloudReconnect = false
                cloudReconnectAttempts = 0
                activeCloudSessionId = nil
                phase = "offline"
                activity = "idle"
                stopSessionClock()
                showBanner("Credits exhausted.", isError: false)
                Task { await refreshCloudAccount() }
            } else if code == "connect_failed" {
                reconnectTask?.cancel()
                reconnectTask = nil
                isAttemptingCloudReconnect = false
                cloudReconnectAttempts = 0
                if let sid = activeCloudSessionId, let token = cloudAuthToken {
                    activeCloudSessionId = nil
                    let base = cloudBaseURL
                    Task { await CloudClient.endSession(baseURL: base, token: token, sessionId: sid) }
                }
                phase = "offline"
                activity = "idle"
                stopSessionClock()
                showBanner(msg, isError: true)
            } else {
                showBanner(msg, isError: true)
            }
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

    private func attemptStickyCloudReconnect(sessionId: String, token: String) {
        isAttemptingCloudReconnect = true
        cloudReconnectAttempts += 1
        let gen = wakeGeneration
        phase = "connecting"
        wakeStageLabel = "Reconnecting…"
        reconnectTask?.cancel()
        reconnectTask = Task { [weak self] in
            guard let self else { return }
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            guard !Task.isCancelled, gen == self.wakeGeneration, self.activeCloudSessionId == sessionId else { return }
            do {
                let grant = try await self.withValidCloudToken { tok in
                    try await CloudClient.reconnectSession(
                        baseURL: self.cloudBaseURL,
                        token: tok,
                        sessionId: sessionId
                    )
                }
                guard gen == self.wakeGeneration else { return }
                // Keep `isAttemptingCloudReconnect = true` until `phase == "connected"` or `connect_failed`.
                self.sendCoreConnect(url: grant.wssUrl, jwt: grant.jwt, spki: grant.spkiSha256)
            } catch {
                guard gen == self.wakeGeneration else { return }
                self.isAttemptingCloudReconnect = false
                self.cloudReconnectAttempts = 0
                self.wakeStageLabel = nil
                self.activeCloudSessionId = nil
                self.phase = "offline"
                self.activity = "idle"
                self.stopSessionClock()
                self.showBanner("Session disconnected.", isError: false)
                await self.refreshCloudAccount()
            }
        }
    }

    func shutdownForQuit() {
        wakeGeneration &+= 1
        wakeTask?.cancel()
        checkoutPollTask?.cancel()
        activeRefreshTask?.cancel()
        reconnectTask?.cancel()
        autoTerminateTask?.cancel()
        webAuthSession?.cancel()
        webAuthSession = nil
        webAuthContextProvider = nil
        burnTimer?.invalidate()
        sessionClockTimer?.invalidate()
        permissionPollTimer?.invalidate()
        hotKeyManager?.stop()
        sshTunnel.stop()
        bridge?.stop()
    }
}

@MainActor
private final class WebAuthAnchorProvider: NSObject, ASWebAuthenticationPresentationContextProviding {
    private weak var window: NSWindow?
    init(window: NSWindow) { self.window = window }
    func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        window ?? NSApp.keyWindow ?? NSWindow()
    }
}
