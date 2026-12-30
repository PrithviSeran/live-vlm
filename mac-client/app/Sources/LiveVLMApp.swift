import AppKit
import Combine
import QuartzCore

/// Liquid Glass panel hosting ONLY the 3D Metal particle orb + a single Start/End Session button.
final class OrbStagePanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

/// Non-activating always-on-top floating panel hosting ONLY the live 3D Metal orb while a session is running.
final class FloatingOrbPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
}

/// Circular hover / click-for-options / drag-to-reposition interaction surface for the floating Metal orb widget.
final class FloatingOrbInteractionView: NSView {
    var onClick: (() -> Void)?
    var onRightClick: ((NSEvent) -> Void)?
    var onDragStarted: (() -> Void)?
    var onDragFinished: ((NSPoint) -> Void)?
    weak var scaleTarget: NSView?

    private var tracking: NSTrackingArea?
    private var isHovered = false
    private var isPressed = false
    private var didDrag = false
    private var dragStartMouse: NSPoint = .zero
    private var dragStartOrigin: NSPoint = .zero

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        toolTip = "Click for options · Drag to move"
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let t = tracking { removeTrackingArea(t) }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseEnteredAndExited, .activeAlways, .cursorUpdate],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        tracking = area
    }

    override func cursorUpdate(with event: NSEvent) {
        if isHovered {
            NSCursor.pointingHand.set()
        } else {
            NSCursor.arrow.set()
        }
    }

    override func mouseEntered(with event: NSEvent) {
        isHovered = true
        NSCursor.pointingHand.set()
        applyHoverScale()
    }

    override func mouseExited(with event: NSEvent) {
        isHovered = false
        isPressed = false
        NSCursor.arrow.set()
        applyHoverScale()
    }

    override func mouseDown(with event: NSEvent) {
        isPressed = true
        didDrag = false
        dragStartMouse = NSEvent.mouseLocation
        dragStartOrigin = window?.frame.origin ?? .zero
        applyHoverScale()
    }

    override func mouseDragged(with event: NSEvent) {
        guard let win = window else { return }
        let current = NSEvent.mouseLocation
        let dx = current.x - dragStartMouse.x
        let dy = current.y - dragStartMouse.y
        if !didDrag && hypot(dx, dy) >= 5.0 {
            didDrag = true
            isPressed = false
            applyHoverScale()
            onDragStarted?()
        }
        if didDrag {
            let proposed = NSPoint(x: dragStartOrigin.x + dx, y: dragStartOrigin.y + dy)
            let clamped = Self.clampOrigin(proposed, size: win.frame.size)
            win.setFrameOrigin(clamped)
        }
    }

    override func mouseUp(with event: NSEvent) {
        let wasDrag = didDrag
        let wasPressed = isPressed
        isPressed = false
        didDrag = false
        applyHoverScale()

        if wasDrag {
            if let origin = window?.frame.origin {
                onDragFinished?(origin)
            }
            return
        }
        let local = convert(event.locationInWindow, from: nil)
        let r = min(bounds.width, bounds.height) * 0.5
        let insideCircle = hypot(local.x - bounds.midX, local.y - bounds.midY) <= r + 4.0
        if wasPressed && insideCircle {
            onClick?()
        }
    }

    override func rightMouseDown(with event: NSEvent) {
        onRightClick?(event)
    }

    private func applyHoverScale() {
        guard let target = scaleTarget, let root = target.layer else { return }
        let s: CGFloat = isPressed ? 0.93 : (isHovered ? 1.07 : 1.0)
        CATransaction.begin()
        CATransaction.setAnimationDuration(0.16)
        CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(name: .easeOut))
        let cx = target.bounds.midX
        let cy = target.bounds.midY
        var t = CATransform3DIdentity
        t = CATransform3DTranslate(t, cx, cy, 0)
        t = CATransform3DScale(t, s, s, 1.0)
        t = CATransform3DTranslate(t, -cx, -cy, 0)
        root.transform = t
        CATransaction.commit()
    }

    static func clampOrigin(_ origin: NSPoint, size: NSSize) -> NSPoint {
        let center = NSPoint(x: origin.x + size.width / 2, y: origin.y + size.height / 2)
        let screen = NSScreen.screens.first(where: { $0.frame.contains(center) })
            ?? NSScreen.main
            ?? NSScreen.screens.first
        guard let vis = screen?.visibleFrame else { return origin }
        let pad: CGFloat = 10
        let x = min(max(origin.x, vis.minX + pad), vis.maxX - size.width - pad)
        let y = min(max(origin.y, vis.minY + pad), vis.maxY - size.height - pad)
        return NSPoint(x: x, y: y)
    }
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

    init(frame frameRect: NSRect, fontSize: CGFloat = 12.5, showRim: Bool = true) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.masksToBounds = false

        bgLayer.frame = bounds
        bgLayer.cornerRadius = bounds.height / 2
        layer?.addSublayer(bgLayer)

        if showRim {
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
        }

        label.font = NSFont.systemFont(ofSize: fontSize, weight: .medium)
        label.alignment = .center
        label.isBezeled = false
        label.drawsBackground = false
        label.isEditable = false
        label.isSelectable = false
        let labelH = ceil(fontSize * 1.35)
        label.frame = NSRect(x: 6, y: (bounds.height - labelH) / 2, width: bounds.width - 12, height: labelH)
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
    private var floatingOrbPanel: FloatingOrbPanel!
    private var floatingOrb: OrbMetalView!
    private var floatingMenuPanel: FloatingOrbPanel!
    private var floatingMenuOutsideMonitor: Any?
    private var floatingMenuClosing = false
    private var floatingOrbVisible = false
    private var floatingOrbClosing = false
    private var actionButton: SessionCapsuleButton!
    private var outsideClickMonitor: Any?
    private var cancellables: Set<AnyCancellable> = []
    private var confirmedQuit = false
    private var isClosing = false

    private let panelWidth: CGFloat = 224
    private let panelHeight: CGFloat = 266
    private let floatingOrbSize: CGFloat = 88
    private let floatingMenuWidth: CGFloat = 104
    private let floatingMenuHeight: CGFloat = 30

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        state = AppState()

        setupHeaderOrb()
        setupStageOrbPanel()
        setupFloatingOrbOverlay()
        observeState()

        NotificationCenter.default.addObserver(
            forName: NSApplication.didChangeScreenParametersNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.floatingOrbPanel != nil else { return }
                let clamped = FloatingOrbInteractionView.clampOrigin(
                    self.floatingOrbPanel.frame.origin,
                    size: self.floatingOrbPanel.frame.size
                )
                self.floatingOrbPanel.setFrameOrigin(clamped)
            }
        }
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
        orb.setRenderingActive(false)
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

    // MARK: - Always-On-Top Floating Metal Orb Overlay (Visible Only While Running)

    private func setupFloatingOrbOverlay() {
        let size = NSSize(width: floatingOrbSize, height: floatingOrbSize)
        let origin = initialFloatingOrbOrigin()
        let panel = FloatingOrbPanel(
            contentRect: NSRect(origin: origin, size: size),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.hidesOnDeactivate = false

        let holder = NSView(frame: NSRect(origin: .zero, size: size))
        holder.wantsLayer = true
        holder.layer?.backgroundColor = NSColor.clear.cgColor

        let inset: CGFloat = 4
        let orbRect = NSRect(x: inset, y: inset, width: floatingOrbSize - inset * 2, height: floatingOrbSize - inset * 2)
        let orb = OrbMetalView(frame: orbRect, isMiniHeader: false, driveInBackground: true)
        orb.visualState = .idle
        orb.setRenderingActive(false)
        holder.addSubview(orb)
        floatingOrb = orb

        let interact = FloatingOrbInteractionView(frame: NSRect(origin: .zero, size: size))
        interact.scaleTarget = holder
        interact.onClick = { [weak self] in
            self?.toggleFloatingMenu()
        }
        interact.onRightClick = { [weak self] ev in
            self?.closeFloatingMenu()
            self?.showContextMenu(from: ev)
        }
        interact.onDragStarted = { [weak self] in
            self?.closeFloatingMenu()
        }
        interact.onDragFinished = { origin in
            UserDefaults.standard.set(Double(origin.x), forKey: "floatingOrbX")
            UserDefaults.standard.set(Double(origin.y), forKey: "floatingOrbY")
            UserDefaults.standard.set(true, forKey: "floatingOrbHasSavedPos")
        }
        holder.addSubview(interact)

        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: NSRect(origin: .zero, size: size))
            glass.style = .regular
            glass.cornerRadius = floatingOrbSize / 2
            glass.tintColor = NSColor(white: 0.02, alpha: 0.54)
            glass.contentView = holder
            panel.contentView = glass
        } else {
            let fx = NSVisualEffectView(frame: NSRect(origin: .zero, size: size))
            fx.material = .hudWindow
            fx.blendingMode = .behindWindow
            fx.state = .active
            fx.wantsLayer = true
            fx.layer?.cornerRadius = floatingOrbSize / 2
            fx.layer?.masksToBounds = true
            fx.addSubview(holder)
            panel.contentView = fx
        }

        floatingOrbPanel = panel
        setupFloatingOrbMenu()
    }

    /// Minimal Liquid Glass confirmation pill shown when clicking the floating orb.
    private func setupFloatingOrbMenu() {
        let size = NSSize(width: floatingMenuWidth, height: floatingMenuHeight)
        let panel = FloatingOrbPanel(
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

        let btn = SessionCapsuleButton(frame: NSRect(origin: .zero, size: size), fontSize: 11.5, showRim: false)
        btn.setTitle("End Session", filled: false)
        btn.onClick = { [weak self] in
            self?.handleFloatingOrbEndSession()
        }
        holder.addSubview(btn)

        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: NSRect(origin: .zero, size: size))
            glass.style = .regular
            glass.cornerRadius = floatingMenuHeight / 2
            glass.tintColor = NSColor(white: 0.03, alpha: 0.62)
            glass.contentView = holder
            panel.contentView = glass
        } else {
            let fx = NSVisualEffectView(frame: NSRect(origin: .zero, size: size))
            fx.material = .hudWindow
            fx.blendingMode = .behindWindow
            fx.state = .active
            fx.wantsLayer = true
            fx.layer?.cornerRadius = floatingMenuHeight / 2
            fx.layer?.masksToBounds = true
            fx.addSubview(holder)
            panel.contentView = fx
        }

        floatingMenuPanel = panel
    }

    private func toggleFloatingMenu() {
        guard floatingMenuPanel != nil else { return }
        if floatingMenuPanel.isVisible && !floatingMenuClosing {
            closeFloatingMenu()
        } else {
            openFloatingMenu()
        }
    }

    private func openFloatingMenu() {
        guard let orbPanel = floatingOrbPanel, let menuPanel = floatingMenuPanel else { return }
        floatingMenuClosing = false

        let orbFrame = orbPanel.frame
        let center = NSPoint(x: orbFrame.midX, y: orbFrame.midY)
        let screen = NSScreen.screens.first(where: { $0.frame.contains(center) }) ?? NSScreen.main ?? NSScreen.screens.first
        let vis = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)

        let gap: CGFloat = 8
        let x = min(max(orbFrame.midX - floatingMenuWidth / 2, vis.minX + 10), vis.maxX - floatingMenuWidth - 10)
        let aboveY = orbFrame.maxY + gap
        let belowY = orbFrame.minY - floatingMenuHeight - gap
        let placeAbove = (aboveY + floatingMenuHeight <= vis.maxY - 8)
        let finalY = placeAbove ? aboveY : max(vis.minY + 10, belowY)

        let finalFrame = NSRect(x: x, y: finalY, width: floatingMenuWidth, height: floatingMenuHeight)
        var startFrame = finalFrame
        startFrame.origin.y += placeAbove ? -6 : 6

        menuPanel.alphaValue = 0.0
        menuPanel.setFrame(startFrame, display: true)
        menuPanel.orderFrontRegardless()
        syncExcludedWindows()
        installFloatingMenuOutsideMonitor()

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.18
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.3, 1.0)
            menuPanel.animator().alphaValue = 1.0
            menuPanel.animator().setFrame(finalFrame, display: true)
        }
    }

    private func closeFloatingMenu() {
        removeFloatingMenuOutsideMonitor()
        guard let menuPanel = floatingMenuPanel, menuPanel.isVisible, !floatingMenuClosing else { return }
        floatingMenuClosing = true

        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.14
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            menuPanel.animator().alphaValue = 0.0
        }, completionHandler: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.floatingMenuClosing else { return }
                self.floatingMenuClosing = false
                self.floatingMenuPanel.orderOut(nil)
                self.floatingMenuPanel.alphaValue = 1.0
                self.syncExcludedWindows()
            }
        })
    }

    private func installFloatingMenuOutsideMonitor() {
        removeFloatingMenuOutsideMonitor()
        floatingMenuOutsideMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, self.floatingMenuPanel.isVisible, !self.floatingMenuClosing else { return }
                let loc = NSEvent.mouseLocation
                if self.floatingMenuPanel.frame.contains(loc) || self.floatingOrbPanel.frame.contains(loc) {
                    return
                }
                self.closeFloatingMenu()
            }
        }
    }

    private func removeFloatingMenuOutsideMonitor() {
        if let m = floatingMenuOutsideMonitor {
            NSEvent.removeMonitor(m)
            floatingMenuOutsideMonitor = nil
        }
    }

    private func initialFloatingOrbOrigin() -> NSPoint {
        let size = NSSize(width: floatingOrbSize, height: floatingOrbSize)
        let ud = UserDefaults.standard
        if ud.bool(forKey: "floatingOrbHasSavedPos") {
            let saved = NSPoint(x: ud.double(forKey: "floatingOrbX"), y: ud.double(forKey: "floatingOrbY"))
            return FloatingOrbInteractionView.clampOrigin(saved, size: size)
        }
        let screen = NSScreen.main ?? NSScreen.screens.first
        let vis = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        return NSPoint(x: vis.maxX - floatingOrbSize - 24, y: vis.minY + 24)
    }

    private func showFloatingOrb() {
        guard let panel = floatingOrbPanel else { return }
        floatingOrbClosing = false
        if floatingOrbVisible && panel.isVisible {
            return
        }
        floatingOrbVisible = true
        floatingOrb.setRenderingActive(true)

        let clamped = FloatingOrbInteractionView.clampOrigin(panel.frame.origin, size: panel.frame.size)
        panel.setFrameOrigin(clamped)
        panel.alphaValue = 0.0
        panel.orderFrontRegardless()
        syncExcludedWindows()

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.24
            ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.3, 1.0)
            panel.animator().alphaValue = 1.0
        }
    }

    private func hideFloatingOrb() {
        closeFloatingMenu()
        guard let panel = floatingOrbPanel else { return }
        guard floatingOrbVisible || panel.isVisible else {
            floatingOrb.setRenderingActive(false)
            return
        }
        floatingOrbVisible = false
        floatingOrbClosing = true

        NSAnimationContext.runAnimationGroup({ ctx in
            ctx.duration = 0.18
            ctx.timingFunction = CAMediaTimingFunction(name: .easeIn)
            panel.animator().alphaValue = 0.0
        }, completionHandler: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.floatingOrbClosing else { return }
                self.floatingOrbClosing = false
                self.floatingOrbPanel.orderOut(nil)
                self.floatingOrbPanel.alphaValue = 1.0
                self.floatingOrb.setRenderingActive(false)
                self.syncExcludedWindows()
            }
        })
    }

    private func handleFloatingOrbEndSession() {
        closeFloatingMenu()
        guard state.phase != "offline" else { return }
        state.disconnect(reason: "overlay_orb")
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

        for orb in [headerOrb, stageOrb, floatingOrb].compactMap({ $0 }) {
            orb.visualState = visual
            orb.targetVoiceLow = vLo
            orb.targetVoiceMid = vMi
            orb.targetVoiceHigh = vHi
            orb.targetUserVoice = (visual == .userSpeaking) ? uMic : 0.0
        }

        let sessionRunning = (state.phase != "offline")
        if sessionRunning {
            showFloatingOrb()
        } else {
            hideFloatingOrb()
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
        stageOrb.setRenderingActive(true)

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
                self.stageOrb.setRenderingActive(false)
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
        if floatingOrbPanel.isVisible, floatingOrbPanel.windowNumber > 0 {
            ids.append(UInt32(floatingOrbPanel.windowNumber))
        }
        if floatingMenuPanel != nil, floatingMenuPanel.isVisible, floatingMenuPanel.windowNumber > 0 {
            ids.append(UInt32(floatingMenuPanel.windowNumber))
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

        if event.window === floatingOrbPanel, let view = floatingOrbPanel.contentView {
            menu.popUp(positioning: nil, at: event.locationInWindow, in: view)
        } else if let btn = statusItem.button {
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
        hideFloatingOrb()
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
        removeFloatingMenuOutsideMonitor()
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
