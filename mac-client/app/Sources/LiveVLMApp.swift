import AppKit
import Combine
import QuartzCore

/// Liquid Glass panel hosting ONLY the 3D Metal particle orb + a single Start/End Session button.
final class OrbStagePanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Tactile sculpted capsule button rendered cleanly in AppKit (zero SwiftUI macro overhead, smooth hover/press).
final class SessionCapsuleButton: NSView {
    var onClick: (() -> Void)?
    private let label = NSTextField(labelWithString: "Start Session")
    private let bgLayer = CALayer()
    private let rimLayer = CAGradientLayer()
    private let rimMask = CAShapeLayer()
    private var tracking: NSTrackingArea?
    private var isHovered = false
    private var isPressed = false
    private var isFilledStyle = true

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.masksToBounds = false

        bgLayer.frame = bounds
        bgLayer.cornerRadius = bounds.height / 2
        layer?.addSublayer(bgLayer)

        // Specular glass rim highlight along top edge
        rimLayer.frame = bounds
        rimLayer.colors = [
            NSColor.white.withAlphaComponent(0.38).cgColor,
            NSColor.white.withAlphaComponent(0.06).cgColor,
        ]
        rimLayer.startPoint = CGPoint(x: 0.5, y: 1.0)
        rimLayer.endPoint = CGPoint(x: 0.5, y: 0.0)
        rimMask.lineWidth = 1.0
        rimMask.fillColor = NSColor.clear.cgColor
        rimMask.strokeColor = NSColor.white.cgColor
        rimMask.path = CGPath(
            roundedRect: bounds.insetBy(dx: 0.5, dy: 0.5),
            cornerWidth: bounds.height / 2,
            cornerHeight: bounds.height / 2,
            transform: nil
        )
        rimLayer.mask = rimMask
        layer?.addSublayer(rimLayer)

        label.font = NSFont.systemFont(ofSize: 12.5, weight: .medium)
        label.alignment = .center
        label.isBezeled = false
        label.drawsBackground = false
        label.isEditable = false
        label.isSelectable = false
        label.frame = NSRect(x: 8, y: (bounds.height - 17) / 2, width: bounds.width - 16, height: 17)
        addSubview(label)

        applyVisualStyle(animated: false)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let t = tracking { removeTrackingArea(t) }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        tracking = area
    }

    func setTitle(_ title: String, filled: Bool) {
        label.stringValue = title
        isFilledStyle = filled
        applyVisualStyle(animated: true)
    }

    override func mouseEntered(with event: NSEvent) {
        isHovered = true
        applyVisualStyle(animated: true)
    }

    override func mouseExited(with event: NSEvent) {
        isHovered = false
        isPressed = false
        applyVisualStyle(animated: true)
    }

    override func mouseDown(with event: NSEvent) {
        isPressed = true
        applyVisualStyle(animated: true)
    }

    override func mouseUp(with event: NSEvent) {
        let inside = bounds.contains(convert(event.locationInWindow, from: nil))
        let wasPressed = isPressed
        isPressed = false
        applyVisualStyle(animated: true)
        if wasPressed && inside {
            onClick?()
        }
    }

    private func applyVisualStyle(animated: Bool) {
        CATransaction.begin()
        CATransaction.setAnimationDuration(animated ? 0.16 : 0.0)
        CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(name: .easeOut))

        if isFilledStyle {
            bgLayer.backgroundColor = NSColor(white: isHovered ? 0.99 : 0.93, alpha: isHovered ? 0.95 : 0.88).cgColor
            label.textColor = NSColor(white: 0.06, alpha: 1.0)
        } else {
            bgLayer.backgroundColor = NSColor(white: 1.0, alpha: isHovered ? 0.16 : 0.09).cgColor
            label.textColor = NSColor(white: 0.96, alpha: 0.95)
        }

        let s: CGFloat = isPressed ? 0.96 : (isHovered ? 1.02 : 1.0)
        if let rootLayer = layer {
            let cx = bounds.midX, cy = bounds.midY
            var t = CATransform3DIdentity
            t = CATransform3DTranslate(t, cx, cy, 0)
            t = CATransform3DScale(t, s, s, 1.0)
            t = CATransform3DTranslate(t, -cx, -cy, 0)
            rootLayer.transform = t
        }
        CATransaction.commit()
    }
}

/// Clickable surface over the 3D orb itself (right-click opens quiet Permissions/Quit menu).
final class OrbTapView: NSView {
    var onClick: (() -> Void)?
    var onRightClick: ((NSEvent) -> Void)?
    private var pressDown = false

    override func mouseDown(with event: NSEvent) { pressDown = true }
    override func mouseUp(with event: NSEvent) {
        if pressDown && bounds.contains(convert(event.locationInWindow, from: nil)) {
            onClick?()
        }
        pressDown = false
    }
    override func rightMouseDown(with event: NSEvent) { onRightClick?(event) }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var state: AppState!
    private var statusItem: NSStatusItem!
    private var headerOrb: OrbMetalView!
    private var stagePanel: OrbStagePanel!
    private var stageOrb: OrbMetalView!
    private var actionButton: SessionCapsuleButton!
    private var outsideClickMonitor: Any?
    private var cancellables: Set<AnyCancellable> = []
    private var confirmedQuit = false
    private var isClosing = false

    private let panelWidth: CGFloat = 224
    private let panelHeight: CGFloat = 266

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        state = AppState()

        setupHeaderOrb()
        setupStageOrbPanel()
        observeState()
    }

    // MARK: - Header Logo (Animated 60 FPS Mini 3D Metal Orb)

    private func setupHeaderOrb() {
        statusItem = NSStatusBar.system.statusItem(withLength: 28)
        if let btn = statusItem.button {
            btn.title = ""
            btn.image = nil
            btn.target = self
            btn.action = #selector(handleHeaderClick(_:))
            btn.sendAction(on: [.leftMouseUp, .rightMouseUp])

            let orb = OrbMetalView(frame: NSRect(x: 3, y: 0, width: 22, height: 22), isMiniHeader: true)
            orb.visualState = .idle
            btn.addSubview(orb)
            headerOrb = orb
        }
    }

    // MARK: - On-Screen Liquid Glass Stage (3D Orb + One Button Underneath)

    private func setupStageOrbPanel() {
        let size = NSSize(width: panelWidth, height: panelHeight)
        let panel = OrbStagePanel(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .popUpMenu
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        panel.hidesOnDeactivate = false

        let holder = NSView(frame: NSRect(origin: .zero, size: size))
        holder.wantsLayer = true
        holder.layer?.backgroundColor = NSColor.clear.cgColor

        // 1. 3D Metal Particle Orb (top 200x200 centered)
        let orbSize: CGFloat = 196
        let orbRect = NSRect(
            x: (panelWidth - orbSize) / 2,
            y: panelHeight - orbSize - 12,
            width: orbSize,
            height: orbSize
        )
        let orb = OrbMetalView(frame: orbRect, isMiniHeader: false)
        orb.visualState = .idle
        holder.addSubview(orb)
        stageOrb = orb

        let tapOverlay = OrbTapView(frame: orbRect)
        tapOverlay.onClick = { [weak self] in self?.handleSessionToggle() }
        tapOverlay.onRightClick = { [weak self] ev in self?.showContextMenu(from: ev) }
        holder.addSubview(tapOverlay)

        // 2. Single Start / End Session Capsule Button underneath the orb
        let btnW: CGFloat = 156
        let btnH: CGFloat = 36
        let btn = SessionCapsuleButton(frame: NSRect(x: (panelWidth - btnW) / 2, y: 18, width: btnW, height: btnH))
        btn.onClick = { [weak self] in self?.handleSessionToggle() }
        holder.addSubview(btn)
        actionButton = btn

        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: NSRect(origin: .zero, size: size))
            glass.style = .regular
            glass.cornerRadius = 32
            glass.tintColor = NSColor(white: 0.03, alpha: 0.56)
            glass.contentView = holder
            panel.contentView = glass
        } else {
            let fx = NSVisualEffectView(frame: NSRect(origin: .zero, size: size))
            fx.material = .hudWindow
            fx.blendingMode = .behindWindow
            fx.state = .active
            fx.wantsLayer = true
            fx.layer?.cornerRadius = 32
            fx.layer?.masksToBounds = true
            fx.addSubview(holder)
            panel.contentView = fx
        }

        stagePanel = panel
    }

    // MARK: - Live State & Audio Sync to Both Orbs + Button

    private func observeState() {
        Publishers.CombineLatest4(
            state.$phase,
            state.$activity,
            state.$userSpeakingActive,
            state.$voiceLow
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] _, _, _, _ in
            self?.syncOrbsAndButton()
        }
        .store(in: &cancellables)

        Publishers.CombineLatest4(
            state.$voiceMid,
            state.$voiceHigh,
            state.$micRms,
            state.$wakeProgress
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] _, _, _, _ in
            self?.syncOrbsAndButton()
        }
        .store(in: &cancellables)
    }

    private func syncOrbsAndButton() {
        let modelAudible = (state.voiceLow + state.voiceMid + state.voiceHigh) > 0.05
        let visual: OrbMetalView.VisualState
        switch state.phase {
        case "paused":
            visual = .paused
            actionButton?.setTitle("Resume", filled: true)
        case "waking":
            visual = .waking
            let pct = Int((state.wakeProgress * 100).rounded())
            actionButton?.setTitle(pct > 10 ? "Starting \(pct)%" : "Starting…", filled: false)
        case "connecting":
            visual = .waking
            actionButton?.setTitle("Connecting…", filled: false)
        case "connected":
            actionButton?.setTitle("End Session", filled: false)
            if modelAudible || state.activity == "speaking" {
                visual = .modelSpeaking
            } else if state.activity == "thinking" {
                visual = .thinking
            } else if state.userSpeakingActive {
                visual = .userSpeaking
            } else {
                visual = .listening
            }
        default:
            visual = .idle
            actionButton?.setTitle("Start Session", filled: true)
        }

        let vLo = Float(state.voiceLow)
        let vMi = Float(state.voiceMid)
        let vHi = Float(state.voiceHigh)
        let uMic = Float(min(1.0, state.micRms * 12.0))

        for orb in [headerOrb, stageOrb].compactMap({ $0 }) {
            orb.visualState = visual
            orb.targetVoiceLow = vLo
            orb.targetVoiceMid = vMi
            orb.targetVoiceHigh = vHi
            orb.targetUserVoice = (visual == .userSpeaking) ? uMic : 0.0
        }
    }

    // MARK: - Interaction

    @objc private func handleHeaderClick(_ sender: NSStatusBarButton) {
        if let event = NSApp.currentEvent, event.type == .rightMouseUp {
            showContextMenu(from: event)
            return
        }
        if stagePanel.isVisible && !isClosing {
            closeStageOrb()
        } else {
            openStageOrb()
        }
    }

    private func handleSessionToggle() {
        state.refreshPermissions()
        if !state.hasScreenPermission {
            state.requestScreenRecordingAccess()
            return
        }
        if state.phase == "paused" {
            state.resumeFromPause()
        } else {
            state.toggleConnect()
        }
    }

    private func openStageOrb() {
        isClosing = false
        state.refreshPermissions()

        let finalFrame = computeStageFrame()
        var startFrame = finalFrame
        startFrame.origin.y += 10

        stagePanel.alphaValue = 0.0
        stagePanel.setFrame(startFrame, display: true)
        stagePanel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.24
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.3, 1.0)
            stagePanel.animator().alphaValue = 1.0
            stagePanel.animator().setFrame(finalFrame, display: true)
        }

        syncExcludedWindows()
        installOutsideClickMonitor()
    }

    private func closeStageOrb() {
        guard stagePanel.isVisible && !isClosing else { return }
        isClosing = true
        removeOutsideClickMonitor()

        var endFrame = stagePanel.frame
        endFrame.origin.y += 8

        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.16
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            stagePanel.animator().alphaValue = 0.0
            stagePanel.animator().setFrame(endFrame, display: true)
        }, completionHandler: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.isClosing else { return }
                self.isClosing = false
                self.stagePanel.orderOut(nil)
                self.stagePanel.alphaValue = 1.0
                self.syncExcludedWindows()
            }
        })
    }

    private func computeStageFrame() -> NSRect {
        let screen = statusItem.button?.window?.screen ?? NSScreen.main ?? NSScreen.screens[0]
        let vis = screen.visibleFrame
        let x: CGFloat
        let y: CGFloat
        if let btn = statusItem.button, let btnWin = btn.window {
            let btnFrame = btnWin.convertToScreen(btn.convert(btn.bounds, to: nil))
            x = min(max(btnFrame.midX - panelWidth / 2, vis.minX + 12), vis.maxX - panelWidth - 12)
            y = btnFrame.minY - panelHeight - 10
        } else {
            x = vis.maxX - panelWidth - 16
            y = vis.maxY - panelHeight - 12
        }
        return NSRect(x: x, y: max(vis.minY + 12, y), width: panelWidth, height: panelHeight)
    }

    private func installOutsideClickMonitor() {
        removeOutsideClickMonitor()
        outsideClickMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.stagePanel.isVisible, !self.isClosing else { return }
                let loc = NSEvent.mouseLocation
                if let btn = self.statusItem.button, let btnWin = btn.window {
                    let btnRect = btnWin.convertToScreen(btn.convert(btn.bounds, to: nil))
                    if btnRect.contains(loc) { return }
                }
                if !self.stagePanel.frame.contains(loc) {
                    self.closeStageOrb()
                }
            }
        }
    }

    private func removeOutsideClickMonitor() {
        if let m = outsideClickMonitor {
            NSEvent.removeMonitor(m)
            outsideClickMonitor = nil
        }
    }

    private func syncExcludedWindows() {
        var ids: [UInt32] = []
        if stagePanel.isVisible, stagePanel.windowNumber > 0 {
            ids.append(UInt32(stagePanel.windowNumber))
        }
        state.updateExcludedWindows(ids)
    }

    // MARK: - Quiet Right-Click Context Menu (Hidden Until Right-Clicked)

    private func showContextMenu(from event: NSEvent) {
        state.refreshPermissions()
        let menu = NSMenu()

        if let podId = state.activeManagedPodId {
            let stopPodItem = NSMenuItem(
                title: String(format: "Terminate H200 Pod %@ ($%.2f)…", podId, state.activePodSpendUsd),
                action: #selector(menuTerminatePod),
                keyEquivalent: ""
            )
            stopPodItem.target = self
            menu.addItem(stopPodItem)
            menu.addItem(.separator())
        }

        let screenItem = NSMenuItem(
            title: state.hasScreenPermission ? "Screen Recording · Allowed" : "Allow Screen Recording…",
            action: #selector(menuAllowScreen),
            keyEquivalent: ""
        )
        screenItem.target = self
        screenItem.isEnabled = !state.hasScreenPermission
        menu.addItem(screenItem)

        let micItem = NSMenuItem(
            title: state.micPermission == "granted" ? "Microphone · Allowed" : "Allow Microphone…",
            action: #selector(menuAllowMic),
            keyEquivalent: ""
        )
        micItem.target = self
        micItem.isEnabled = state.micPermission != "granted"
        menu.addItem(micItem)

        let axItem = NSMenuItem(
            title: state.hasAccessibilityPermission ? "Accessibility · Allowed" : "Allow Accessibility…",
            action: #selector(menuAllowAccessibility),
            keyEquivalent: ""
        )
        axItem.target = self
        axItem.isEnabled = !state.hasAccessibilityPermission
        menu.addItem(axItem)

        menu.addItem(.separator())

        let relaunchItem = NSMenuItem(title: "Relaunch LiveVLM", action: #selector(menuRelaunch), keyEquivalent: "")
        relaunchItem.target = self
        menu.addItem(relaunchItem)

        let quitItem = NSMenuItem(title: "Quit LiveVLM", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        if let btn = statusItem.button {
            menu.popUp(positioning: nil, at: NSPoint(x: 0, y: btn.bounds.height + 4), in: btn)
        }
    }

    @objc private func menuTerminatePod() {
        Task { _ = await state.stopManagedPod(terminate: true) }
    }
    @objc private func menuAllowScreen() { state.requestScreenRecordingAccess() }
    @objc private func menuAllowMic() {
        if state.micPermission == "not_determined" {
            state.requestMicrophoneAccess()
        } else {
            state.openSystemSettings("Privacy_Microphone")
        }
    }
    @objc private func menuAllowAccessibility() { state.requestAccessibilityAccess() }
    @objc private func menuRelaunch() { state.relaunchApp() }
    @objc private func menuQuit() {
        closeStageOrb()
        NSApp.terminate(nil)
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        state?.refreshPermissions()
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if confirmedQuit {
            return .terminateNow
        }
        guard let podId = state.activeManagedPodId else {
            state.shutdownForQuit()
            return .terminateNow
        }
        let alert = NSAlert()
        alert.messageText = "An H200 session pod is still running"
        alert.informativeText = String(
            format: "Pod %@ ($5.32/hr, ~$%.2f so far) is still active. Stop or terminate it before quitting?",
            podId,
            state.activePodSpendUsd
        )
        alert.alertStyle = .warning
        alert.addButton(withTitle: "Terminate & Quit")
        alert.addButton(withTitle: "Stop & Quit")
        alert.addButton(withTitle: "Leave Running & Quit")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        let resp = alert.runModal()
        switch resp {
        case .alertFirstButtonReturn:
            Task { @MainActor in
                let ok = await state.stopManagedPod(terminate: true)
                if ok {
                    confirmedQuit = true
                    state.shutdownForQuit()
                    NSApp.reply(toApplicationShouldTerminate: true)
                } else {
                    NSApp.reply(toApplicationShouldTerminate: false)
                }
            }
            return .terminateLater
        case .alertSecondButtonReturn:
            Task { @MainActor in
                let ok = await state.stopManagedPod(terminate: false)
                if ok {
                    confirmedQuit = true
                    state.shutdownForQuit()
                    NSApp.reply(toApplicationShouldTerminate: true)
                } else {
                    NSApp.reply(toApplicationShouldTerminate: false)
                }
            }
            return .terminateLater
        case .alertThirdButtonReturn:
            confirmedQuit = true
            state.shutdownForQuit()
            return .terminateNow
        default:
            return .terminateCancel
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        removeOutsideClickMonitor()
        state.shutdownForQuit()
    }
}

@main
enum LiveVLMMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }
}
