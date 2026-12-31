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

/// Crisp vector provider marks drawn in AppKit (zero external raster assets, razor-sharp on Retina).
enum CapsuleIcon {
    case none
    case google
    case github
}

final class ProviderGlyphView: NSView {
    var icon: CapsuleIcon = .none {
        didSet { needsDisplay = true }
    }
    var tintColor: NSColor = .white {
        didSet { needsDisplay = true }
    }

    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        guard icon != .none, let ctx = NSGraphicsContext.current?.cgContext else { return }
        ctx.saveGState()
        ctx.setAllowsAntialiasing(true)
        ctx.setShouldAntialias(true)
        let s = min(bounds.width, bounds.height)
        let ox = (bounds.width - s) / 2
        let oy = (bounds.height - s) / 2

        switch icon {
        case .none:
            break
        case .google:
            // Classic 4-color Google "G" ring + bar on 24x24 normalized grid.
            let scale = s / 24.0
            ctx.translateBy(x: ox, y: oy)
            ctx.scaleBy(x: scale, y: scale)
            let center = CGPoint(x: 12, y: 12)
            let radius: CGFloat = 8.4
            let lineW: CGFloat = 3.5
            ctx.setLineWidth(lineW)
            ctx.setLineCap(.butt)

            // Red top arc (-145° to -40°)
            ctx.setStrokeColor(NSColor(srgbRed: 0.918, green: 0.263, blue: 0.208, alpha: 1.0).cgColor)
            ctx.addArc(center: center, radius: radius, startAngle: -145 * .pi / 180, endAngle: -40 * .pi / 180, clockwise: false)
            ctx.strokePath()

            // Yellow left arc (145° to 215°)
            ctx.setStrokeColor(NSColor(srgbRed: 0.984, green: 0.737, blue: 0.016, alpha: 1.0).cgColor)
            ctx.addArc(center: center, radius: radius, startAngle: 145 * .pi / 180, endAngle: 215 * .pi / 180, clockwise: false)
            ctx.strokePath()

            // Green bottom arc (38° to 145°)
            ctx.setStrokeColor(NSColor(srgbRed: 0.204, green: 0.659, blue: 0.325, alpha: 1.0).cgColor)
            ctx.addArc(center: center, radius: radius, startAngle: 38 * .pi / 180, endAngle: 145 * .pi / 180, clockwise: false)
            ctx.strokePath()

            // Blue right arc (-10° to 42°) + matching blue horizontal bar
            let googleBlue = NSColor(srgbRed: 0.259, green: 0.522, blue: 0.957, alpha: 1.0).cgColor
            ctx.setStrokeColor(googleBlue)
            ctx.addArc(center: center, radius: radius, startAngle: -10 * .pi / 180, endAngle: 42 * .pi / 180, clockwise: false)
            ctx.strokePath()

            ctx.setFillColor(googleBlue)
            ctx.fill(CGRect(x: 12.0, y: 10.45, width: 9.6, height: 3.2))

        case .github:
            // Clean monochrome GitHub Octocat silhouette normalized to 24x24.
            let scale = s / 24.0
            ctx.translateBy(x: ox, y: oy)
            ctx.scaleBy(x: scale, y: scale)
            ctx.setFillColor(tintColor.cgColor)

            let path = CGMutablePath()
            // Outer circular silhouette with classic bottom cutout & ears.
            path.move(to: CGPoint(x: 12, y: 2.0))
            path.addCurve(to: CGPoint(x: 2.0, y: 12.25), control1: CGPoint(x: 6.48, y: 2.0), control2: CGPoint(x: 2.0, y: 6.59))
            path.addCurve(to: CGPoint(x: 8.84, y: 21.98), control1: CGPoint(x: 2.0, y: 16.78), control2: CGPoint(x: 4.86, y: 20.62))
            path.addCurve(to: CGPoint(x: 9.51, y: 21.53), control1: CGPoint(x: 9.34, y: 22.07), control2: CGPoint(x: 9.51, y: 21.76))
            path.addLine(to: CGPoint(x: 9.51, y: 19.86))
            path.addCurve(to: CGPoint(x: 6.13, y: 18.88), control1: CGPoint(x: 6.73, y: 20.47), control2: CGPoint(x: 6.14, y: 18.50))
            path.addCurve(to: CGPoint(x: 4.98, y: 17.56), control1: CGPoint(x: 5.68, y: 17.71), control2: CGPoint(x: 5.02, y: 17.40))
            path.addCurve(to: CGPoint(x: 5.10, y: 17.16), control1: CGPoint(x: 4.07, y: 16.93), control2: CGPoint(x: 5.05, y: 16.94))
            path.addCurve(to: CGPoint(x: 6.63, y: 18.18), control1: CGPoint(x: 6.11, y: 17.23), control2: CGPoint(x: 6.63, y: 18.18))
            path.addCurve(to: CGPoint(x: 9.56, y: 18.73), control1: CGPoint(x: 7.52, y: 19.74), control2: CGPoint(x: 8.97, y: 19.29))
            path.addCurve(to: CGPoint(x: 10.17, y: 17.34), control1: CGPoint(x: 9.65, y: 18.07), control2: CGPoint(x: 9.91, y: 17.61))
            path.addCurve(to: CGPoint(x: 5.63, y: 12.16), control1: CGPoint(x: 7.95, y: 17.08), control2: CGPoint(x: 5.63, y: 16.21))
            path.addCurve(to: CGPoint(x: 6.69, y: 9.31), control1: CGPoint(x: 5.63, y: 11.00), control2: CGPoint(x: 6.03, y: 10.05))
            path.addCurve(to: CGPoint(x: 6.79, y: 6.50), control1: CGPoint(x: 6.58, y: 9.04), control2: CGPoint(x: 6.23, y: 7.97))
            path.addCurve(to: CGPoint(x: 9.54, y: 7.58), control1: CGPoint(x: 6.79, y: 6.50), control2: CGPoint(x: 7.65, y: 6.22))
            path.addCurve(to: CGPoint(x: 14.46, y: 7.58), control1: CGPoint(x: 11.16, y: 7.13), control2: CGPoint(x: 12.84, y: 7.13))
            path.addCurve(to: CGPoint(x: 17.21, y: 6.50), control1: CGPoint(x: 16.35, y: 6.22), control2: CGPoint(x: 17.21, y: 6.50))
            path.addCurve(to: CGPoint(x: 17.31, y: 9.31), control1: CGPoint(x: 17.77, y: 7.97), control2: CGPoint(x: 17.42, y: 9.04))
            path.addCurve(to: CGPoint(x: 18.37, y: 12.16), control1: CGPoint(x: 17.97, y: 10.05), control2: CGPoint(x: 18.37, y: 11.00))
            path.addCurve(to: CGPoint(x: 13.82, y: 17.33), control1: CGPoint(x: 18.37, y: 16.22), control2: CGPoint(x: 16.04, y: 17.08))
            path.addCurve(to: CGPoint(x: 14.51, y: 19.24), control1: CGPoint(x: 14.20, y: 17.66), control2: CGPoint(x: 14.51, y: 18.32))
            path.addLine(to: CGPoint(x: 14.51, y: 21.53))
            path.addCurve(to: CGPoint(x: 15.19, y: 21.98), control1: CGPoint(x: 14.51, y: 21.77), control2: CGPoint(x: 14.68, y: 22.07))
            path.addCurve(to: CGPoint(x: 22.0, y: 12.25), control1: CGPoint(x: 19.15, y: 20.62), control2: CGPoint(x: 22.0, y: 16.78))
            path.addCurve(to: CGPoint(x: 12.0, y: 2.0), control1: CGPoint(x: 22.0, y: 6.59), control2: CGPoint(x: 17.52, y: 2.0))
            path.closeSubpath()
            ctx.addPath(path)
            ctx.fillPath()
        }
        ctx.restoreGState()
    }
}

/// Tactile sculpted capsule button rendered cleanly in AppKit (zero SwiftUI macro overhead, smooth hover/press).
final class SessionCapsuleButton: NSView {
    var onClick: (() -> Void)?
    var isEnabled: Bool = true {
        didSet {
            guard isEnabled != oldValue else { return }
            applyVisualStyle(animated: true)
        }
    }
    private let label = NSTextField(labelWithString: "Start Session")
    private let glyph = ProviderGlyphView(frame: .zero)
    private let bgLayer = CALayer()
    private let rimLayer = CAGradientLayer()
    private let rimMask = CAShapeLayer()
    private var tracking: NSTrackingArea?
    private var isHovered = false
    private var isPressed = false
    private var isFilledStyle = true
    private var currentTitle: String = "Start Session"
    private var currentIcon: CapsuleIcon = .none
    private let showRim: Bool
    private let fontSize: CGFloat

    init(frame frameRect: NSRect, fontSize: CGFloat = 12.5, showRim: Bool = true) {
        self.fontSize = fontSize
        self.showRim = showRim
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.masksToBounds = false

        layer?.addSublayer(bgLayer)

        if showRim {
            // Specular glass rim highlight along top edge
            rimLayer.colors = [
                NSColor.white.withAlphaComponent(0.38).cgColor,
                NSColor.white.withAlphaComponent(0.06).cgColor,
            ]
            rimLayer.startPoint = CGPoint(x: 0.5, y: 1.0)
            rimLayer.endPoint = CGPoint(x: 0.5, y: 0.0)
            rimMask.lineWidth = 1.0
            rimMask.fillColor = NSColor.clear.cgColor
            rimMask.strokeColor = NSColor.white.cgColor
            rimLayer.mask = rimMask
            layer?.addSublayer(rimLayer)
        }

        label.font = NSFont.systemFont(ofSize: fontSize, weight: .medium)
        label.alignment = .center
        label.isBezeled = false
        label.drawsBackground = false
        label.isEditable = false
        label.isSelectable = false
        label.lineBreakMode = .byTruncatingTail
        addSubview(label)

        glyph.isHidden = true
        addSubview(glyph)

        layoutChrome()
        applyVisualStyle(animated: false)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        layoutChrome()
    }

    private func layoutChrome() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        bgLayer.frame = bounds
        bgLayer.cornerRadius = bounds.height / 2
        if showRim {
            rimLayer.frame = bounds
            rimMask.path = CGPath(
                roundedRect: bounds.insetBy(dx: 0.5, dy: 0.5),
                cornerWidth: bounds.height / 2,
                cornerHeight: bounds.height / 2,
                transform: nil
            )
        }
        CATransaction.commit()

        let labelH = ceil(fontSize * 1.4)
        let labelY = (bounds.height - labelH) / 2
        if glyph.icon == .none {
            glyph.isHidden = true
            label.alignment = .center
            label.frame = NSRect(x: 12, y: labelY, width: max(0, bounds.width - 24), height: labelH)
        } else {
            glyph.isHidden = false
            let iconSize: CGFloat = 15
            let gap: CGFloat = 6
            let fitted = label.sizeThatFits(NSSize(width: CGFloat.greatestFiniteMagnitude, height: labelH))
            let textW = ceil(fitted.width) + 2
            let contentW = min(bounds.width - 24, iconSize + gap + textW)
            let startX = floor((bounds.width - contentW) / 2)
            glyph.frame = NSRect(x: startX, y: (bounds.height - iconSize) / 2, width: iconSize, height: iconSize)
            label.alignment = .left
            label.frame = NSRect(
                x: startX + iconSize + gap,
                y: labelY,
                width: max(0, contentW - iconSize - gap),
                height: labelH
            )
        }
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

    func setTitle(_ title: String, filled: Bool, icon: CapsuleIcon = .none) {
        guard title != currentTitle || filled != isFilledStyle || icon != currentIcon else { return }
        currentTitle = title
        currentIcon = icon
        label.stringValue = title
        isFilledStyle = filled
        glyph.icon = icon
        layoutChrome()
        applyVisualStyle(animated: true)
    }

    override func mouseEntered(with event: NSEvent) {
        guard isEnabled else { return }
        isHovered = true
        applyVisualStyle(animated: true)
    }

    override func mouseExited(with event: NSEvent) {
        isHovered = false
        isPressed = false
        applyVisualStyle(animated: true)
    }

    override func mouseDown(with event: NSEvent) {
        guard isEnabled else { return }
        isPressed = true
        applyVisualStyle(animated: true)
    }

    override func mouseUp(with event: NSEvent) {
        let inside = bounds.contains(convert(event.locationInWindow, from: nil))
        let wasPressed = isPressed
        isPressed = false
        applyVisualStyle(animated: true)
        if isEnabled && wasPressed && inside {
            onClick?()
        }
    }

    private func applyVisualStyle(animated: Bool) {
        CATransaction.begin()
        CATransaction.setAnimationDuration(animated ? 0.16 : 0.0)
        CATransaction.setAnimationTimingFunction(CAMediaTimingFunction(name: .easeOut))

        if !isEnabled {
            bgLayer.backgroundColor = NSColor(white: 1.0, alpha: 0.07).cgColor
            label.textColor = NSColor(white: 0.90, alpha: 0.55)
            glyph.tintColor = NSColor(white: 0.90, alpha: 0.55)
        } else if isFilledStyle {
            bgLayer.backgroundColor = NSColor(white: isHovered ? 0.99 : 0.93, alpha: isHovered ? 0.96 : 0.90).cgColor
            label.textColor = NSColor(white: 0.06, alpha: 1.0)
            glyph.tintColor = NSColor(white: 0.06, alpha: 1.0)
        } else {
            bgLayer.backgroundColor = NSColor(white: 1.0, alpha: isHovered ? 0.17 : 0.10).cgColor
            label.textColor = NSColor(white: 0.96, alpha: 0.95)
            glyph.tintColor = NSColor(white: 0.96, alpha: 0.95)
        }

        let s: CGFloat = (!isEnabled) ? 1.0 : (isPressed ? 0.96 : (isHovered ? 1.02 : 1.0))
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

/// Container view for the Liquid Glass orb stage that re-lays out all subviews cleanly from `bounds`
/// on every frame (works identically under macOS 26 `NSGlassEffectView` and macOS 15 `NSVisualEffectView`).
final class StageContentView: NSView {
    var onLayout: (() -> Void)?

    override func layout() {
        super.layout()
        onLayout?()
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var state: AppState!
    private var statusItem: NSStatusItem!
    private var headerOrb: OrbMetalView!
    private var stagePanel: OrbStagePanel!
    private var stageHolder: StageContentView!
    private var stageOrb: OrbMetalView!
    private var stageTapOverlay: OrbTapView!
    private var stageStatusLabel: NSTextField!
    private var floatingOrbPanel: FloatingOrbPanel!
    private var floatingOrb: OrbMetalView!
    private var floatingMenuPanel: FloatingOrbPanel!
    private var floatingMenuOutsideMonitor: Any?
    private var floatingMenuClosing = false
    private var floatingOrbVisible = false
    private var floatingOrbClosing = false
    private var actionButton: SessionCapsuleButton!
    private var secondaryButton: SessionCapsuleButton!
    private var outsideClickMonitor: Any?
    private var cancellables: Set<AnyCancellable> = []
    private var confirmedQuit = false
    private var isClosing = false

    private let panelWidth: CGFloat = 248
    private var currentPanelHeight: CGFloat = 266
    private var currentShowSecondary = false
    private var currentShowStatus = false
    private let orbSize: CGFloat = 192
    private let orbTopInset: CGFloat = 10
    private let floatingOrbSize: CGFloat = 88
    private let floatingMenuWidth: CGFloat = 104
    private let floatingMenuHeight: CGFloat = 30

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        state = AppState()
        state.onOAuthCompleted = { [weak self] in
            self?.openStageOrb()
        }

        setupHeaderOrb()
        setupStageOrbPanel()
        setupFloatingOrbOverlay()
        observeState()
        syncStageUI()
        syncOrbAudioOnly()

        // First-launch ergonomics: auto-open ONLY when user action is required (never flashing "Signing in..."
        // for returning onboarded users whose Keychain session restores in the background).
        let needsActionNow = (state.onboardingStage == .signedOut
            || state.onboardingStage == .needsSubscription
            || state.onboardingStage == .needsAccessibility
            || state.onboardingStage == .needsScreenRecording)
        if needsActionNow {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.18) { [weak self] in
                guard let self else { return }
                if self.state.onboardingStage != .ready && self.state.onboardingStage != .checkingAccount {
                    self.openStageOrb()
                }
            }
        }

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

    func application(_ application: NSApplication, open urls: [URL]) {
        var handled = false
        for url in urls {
            if state?.handleDeepLink(url) == true {
                handled = true
            }
        }
        if handled && stagePanel != nil {
            openStageOrb()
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

    // MARK: - On-Screen Liquid Glass Stage (3D Orb Always Visible + Staged Controls Underneath)

    private func setupStageOrbPanel() {
        let size = NSSize(width: panelWidth, height: currentPanelHeight)
        let panel = OrbStagePanel(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.sharingType = .none
        panel.level = .popUpMenu
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        panel.hidesOnDeactivate = false

        let holder = StageContentView(frame: NSRect(origin: .zero, size: size))
        holder.wantsLayer = true
        holder.layer?.backgroundColor = NSColor.clear.cgColor
        holder.autoresizingMask = [.width, .height]
        holder.onLayout = { [weak self] in
            self?.applyStageSubviewFrames()
        }
        stageHolder = holder

        // 1. 3D Metal Particle Orb (always anchored at the top across Auth -> Upgrade -> Permissions -> Ready)
        let orbRect = NSRect(
            x: (panelWidth - orbSize) / 2,
            y: currentPanelHeight - orbSize - orbTopInset,
            width: orbSize,
            height: orbSize
        )
        let orb = OrbMetalView(frame: orbRect, isMiniHeader: false)
        orb.visualState = .idle
        orb.setRenderingActive(false)
        holder.addSubview(orb)
        stageOrb = orb

        let tapOverlay = OrbTapView(frame: orbRect)
        tapOverlay.onClick = { [weak self] in
            guard let self, self.state.onboardingStage == .ready else { return }
            self.handlePrimaryAction()
        }
        tapOverlay.onRightClick = { [weak self] ev in self?.showContextMenu(from: ev) }
        holder.addSubview(tapOverlay)
        stageTapOverlay = tapOverlay

        // 2. Quiet single-line status caption (shown during Subscription / Permissions / Boot progress)
        let status = NSTextField(labelWithString: "")
        status.font = NSFont.systemFont(ofSize: 11.5, weight: .regular)
        status.textColor = NSColor(white: 1.0, alpha: 0.62)
        status.alignment = .center
        status.isBezeled = false
        status.drawsBackground = false
        status.isEditable = false
        status.isSelectable = false
        status.lineBreakMode = .byTruncatingTail
        status.isHidden = true
        holder.addSubview(status)
        stageStatusLabel = status

        // 3. Primary Capsule Button (Continue with Google / Upgrade to Start / Allow Accessibility / Start Session)
        let btnW: CGFloat = 212
        let btnH: CGFloat = 36
        let btn = SessionCapsuleButton(frame: NSRect(x: (panelWidth - btnW) / 2, y: 18, width: btnW, height: btnH))
        btn.onClick = { [weak self] in self?.handlePrimaryAction() }
        holder.addSubview(btn)
        actionButton = btn

        // 4. Secondary Capsule Button (ONLY visible during Sign In for "Continue with GitHub")
        let secBtn = SessionCapsuleButton(frame: NSRect(x: (panelWidth - btnW) / 2, y: 18, width: btnW, height: btnH))
        secBtn.setTitle("Continue with GitHub", filled: false, icon: .github)
        secBtn.isHidden = true
        secBtn.onClick = { [weak self] in self?.handleSecondaryAction() }
        holder.addSubview(secBtn)
        secondaryButton = secBtn

        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: NSRect(origin: .zero, size: size))
            glass.style = .regular
            glass.cornerRadius = 32
            glass.tintColor = NSColor(white: 0.03, alpha: 0.56)
            glass.autoresizingMask = [.width, .height]
            glass.contentView = holder
            panel.contentView = glass
        } else {
            let fx = NSVisualEffectView(frame: NSRect(origin: .zero, size: size))
            fx.material = .hudWindow
            fx.blendingMode = .behindWindow
            fx.state = .active
            fx.autoresizingMask = [.width, .height]
            fx.wantsLayer = true
            fx.layer?.cornerRadius = 32
            fx.layer?.masksToBounds = true
            fx.addSubview(holder)
            panel.contentView = fx
        }

        stagePanel = panel
        applyStageSubviewFrames()
    }

    private func applyStageSubviewFrames() {
        guard stageHolder != nil, stageOrb != nil, actionButton != nil, secondaryButton != nil else { return }
        let w = stageHolder.bounds.width > 0 ? stageHolder.bounds.width : panelWidth
        let h = stageHolder.bounds.height > 0 ? stageHolder.bounds.height : currentPanelHeight

        let orbRect = NSRect(
            x: (w - orbSize) / 2,
            y: h - orbSize - orbTopInset,
            width: orbSize,
            height: orbSize
        )
        stageOrb.frame = orbRect
        stageTapOverlay.frame = orbRect

        let btnW: CGFloat = currentShowSecondary ? 212 : (currentShowStatus ? 196 : 176)
        let btnH: CGFloat = 36
        let btnX = (w - btnW) / 2

        if currentShowSecondary {
            // Stage 1 (Auth): Continue with Google (top) + Continue with GitHub (bottom)
            secondaryButton.isHidden = false
            secondaryButton.frame = NSRect(x: btnX, y: 18, width: btnW, height: btnH)
            actionButton.frame = NSRect(x: btnX, y: 18 + btnH + 10, width: btnW, height: btnH)
            stageStatusLabel.isHidden = !currentShowStatus
            if currentShowStatus {
                stageStatusLabel.frame = NSRect(x: 16, y: 18 + btnH * 2 + 18, width: w - 32, height: 16)
            }
        } else {
            secondaryButton.isHidden = true
            actionButton.frame = NSRect(x: btnX, y: 18, width: btnW, height: btnH)
            stageStatusLabel.isHidden = !currentShowStatus
            if currentShowStatus {
                stageStatusLabel.frame = NSRect(x: 16, y: 18 + btnH + 8, width: w - 32, height: 16)
            }
        }
    }

    /// Keeps the 3D Metal orb locked to the exact same top screen coordinate while smoothly breathing
    /// the bottom edge of the Liquid Glass stage between Sign In (2 pills), Upgrade/Permissions, and Ready.
    private func layoutStageControls(targetHeight: CGFloat, showSecondary: Bool, showStatus: Bool, animated: Bool) {
        let heightChanged = abs(currentPanelHeight - targetHeight) > 0.5
        if !heightChanged && showSecondary == currentShowSecondary && showStatus == currentShowStatus {
            return
        }
        currentPanelHeight = targetHeight
        currentShowSecondary = showSecondary
        currentShowStatus = showStatus

        if heightChanged {
            var frame = stagePanel.frame
            let topY = frame.maxY
            frame.size = NSSize(width: panelWidth, height: targetHeight)
            frame.origin.y = topY - targetHeight

            if stagePanel.isVisible && !isClosing && animated {
                NSAnimationContext.runAnimationGroup { ctx in
                    ctx.duration = 0.20
                    ctx.timingFunction = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.3, 1.0)
                    stagePanel.animator().setFrame(frame, display: true)
                }
            } else {
                stagePanel.setFrame(frame, display: stagePanel.isVisible)
                stagePanel.contentView?.frame = NSRect(origin: .zero, size: frame.size)
                stageHolder.frame = NSRect(origin: .zero, size: frame.size)
            }
        }
        applyStageSubviewFrames()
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
        panel.sharingType = .none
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
        panel.sharingType = .none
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
        // Fast 30 Hz path: ONLY updates Metal orb audio uniforms & speaking state (zero layout/CALayer churn).
        Publishers.CombineLatest4(
            state.$voiceLow,
            state.$voiceMid,
            state.$voiceHigh,
            state.$micRms
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] _, _, _, _ in
            self?.syncOrbAudioOnly()
        }
        .store(in: &cancellables)

        state.$userSpeakingActive
            .removeDuplicates()
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                self?.syncOrbAudioOnly()
            }
            .store(in: &cancellables)

        // Infrequent UI state path: stage transitions, buttons, status labels, floating orb visibility.
        Publishers.CombineLatest4(
            state.$phase.removeDuplicates(),
            state.$activity.removeDuplicates(),
            state.$wakeProgress.map { Int(($0 * 100).rounded()) }.removeDuplicates(),
            state.$wakeStageLabel.removeDuplicates()
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] _, _, _, _ in
            self?.syncStageUI()
            self?.syncOrbAudioOnly()
        }
        .store(in: &cancellables)

        Publishers.CombineLatest4(
            state.$onboardingStage.removeDuplicates(),
            state.$awaitingCheckout.removeDuplicates(),
            state.$screenRecordingRequested.removeDuplicates(),
            state.$bannerMessage.removeDuplicates()
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] _, _, _, _ in
            self?.syncStageUI()
            self?.syncOrbAudioOnly()
        }
        .store(in: &cancellables)

        Publishers.CombineLatest(
            state.$accountCheckFailed.removeDuplicates(),
            state.$awaitingOAuth.removeDuplicates()
        )
        .receive(on: RunLoop.main)
        .sink { [weak self] _, _ in
            self?.syncStageUI()
            self?.syncOrbAudioOnly()
        }
        .store(in: &cancellables)
    }

    private func computeOrbVisualState() -> OrbMetalView.VisualState {
        let modelAudible = (state.voiceLow + state.voiceMid + state.voiceHigh) > 0.05
        switch state.onboardingStage {
        case .signedOut:
            return state.awaitingOAuth ? .waking : .idle
        case .checkingAccount:
            return state.accountCheckFailed ? .idle : .waking
        case .needsSubscription:
            return state.awaitingCheckout ? .waking : .idle
        case .needsAccessibility, .needsScreenRecording:
            return .idle
        case .ready:
            switch state.phase {
            case "paused":
                return .paused
            case "waking", "connecting":
                return .waking
            case "connected":
                if modelAudible || state.activity == "speaking" {
                    return .modelSpeaking
                } else if state.activity == "thinking" {
                    return .thinking
                } else if state.userSpeakingActive {
                    return .userSpeaking
                } else {
                    return .listening
                }
            default:
                return .idle
            }
        }
    }

    private func syncOrbAudioOnly() {
        let visual = computeOrbVisualState()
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
    }

    private func syncStageUI() {
        var statusText: String? = nil
        var showSecondary = false
        var targetHeight: CGFloat = 266

        switch state.onboardingStage {
        case .signedOut:
            showSecondary = true
            actionButton?.isEnabled = true
            secondaryButton?.isEnabled = true
            actionButton?.setTitle("Continue with Google", filled: true, icon: .google)
            secondaryButton?.setTitle("Continue with GitHub", filled: false, icon: .github)
            if let banner = state.bannerMessage, !banner.isEmpty {
                statusText = banner
                targetHeight = 336
            } else if state.awaitingOAuth {
                statusText = "Complete sign in in browser…"
                targetHeight = 336
            } else {
                targetHeight = 312
            }

        case .checkingAccount:
            if state.accountCheckFailed {
                actionButton?.isEnabled = true
                actionButton?.setTitle("Retry", filled: true)
                statusText = state.bannerMessage ?? "Could not reach LiveVLM Cloud"
                targetHeight = 286
            } else {
                actionButton?.isEnabled = false
                actionButton?.setTitle("Signing in…", filled: false)
                targetHeight = 266
            }

        case .needsSubscription:
            actionButton?.isEnabled = true
            let isTopup = (state.cloudAccount?.subscriptionStatus == "active" && (state.cloudAccount?.balanceSeconds ?? 0) < 60)
            actionButton?.setTitle(isTopup ? "Top Up to Continue" : "Upgrade to Start", filled: true)
            if state.awaitingCheckout {
                statusText = "Complete checkout in browser…"
            } else if isTopup {
                statusText = "Out of credits"
            } else {
                statusText = "Monthly plan required"
            }
            targetHeight = 286

        case .needsAccessibility:
            actionButton?.isEnabled = true
            actionButton?.setTitle("Allow Accessibility", filled: true)
            statusText = "Enable Accessibility to continue"
            targetHeight = 286

        case .needsScreenRecording:
            actionButton?.isEnabled = true
            if state.screenRecordingRequested {
                actionButton?.setTitle("Relaunch LiveVLM", filled: true)
                statusText = "Relaunch to enable screen capture"
            } else {
                actionButton?.setTitle("Allow Screen Recording", filled: true)
                statusText = "Enable Screen Recording to continue"
            }
            targetHeight = 286

        case .ready:
            actionButton?.isEnabled = true
            switch state.phase {
            case "paused":
                actionButton?.setTitle("Resume", filled: true)
                statusText = "Paused"
                targetHeight = 286
            case "waking":
                let pct = Int((state.wakeProgress * 100).rounded())
                actionButton?.setTitle(pct > 10 ? "Starting \(pct)%" : "Starting…", filled: false)
                statusText = state.wakeStageLabel ?? "Starting GPU…"
                targetHeight = 286
            case "connecting":
                actionButton?.setTitle("Connecting…", filled: false)
                statusText = state.wakeStageLabel ?? "Connecting…"
                targetHeight = 286
            case "connected":
                actionButton?.setTitle("End Session", filled: false)
                targetHeight = 266
            default:
                actionButton?.setTitle("Start Session", filled: true)
                if let banner = state.bannerMessage, !banner.isEmpty {
                    statusText = banner
                    targetHeight = 286
                } else {
                    targetHeight = 266
                }
            }
        }

        let cleanStatus = statusText ?? ""
        if stageStatusLabel?.stringValue != cleanStatus {
            stageStatusLabel?.stringValue = cleanStatus
        }
        layoutStageControls(
            targetHeight: targetHeight,
            showSecondary: showSecondary,
            showStatus: !cleanStatus.isEmpty,
            animated: true
        )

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

    private func handlePrimaryAction() {
        switch state.onboardingStage {
        case .signedOut:
            state.beginOAuth(provider: .google, presentationAnchor: stagePanel)
        case .checkingAccount:
            if state.accountCheckFailed {
                state.accountCheckFailed = false
                state.clearBanner()
                Task { await state.refreshCloudAccount() }
            }
        case .needsSubscription:
            state.openCloudCheckout()
        case .needsAccessibility:
            state.requestAccessibilityAccess()
        case .needsScreenRecording:
            if state.screenRecordingRequested {
                state.relaunchApp()
            } else {
                state.requestScreenRecordingAccess()
            }
        case .ready:
            state.refreshPermissions()
            guard state.onboardingStage == .ready else { return }
            if state.phase == "paused" {
                state.resumeFromPause()
            } else {
                state.toggleConnect()
            }
        }
    }

    private func handleSecondaryAction() {
        if state.onboardingStage == .signedOut {
            state.beginOAuth(provider: .github, presentationAnchor: stagePanel)
        }
    }

    private func openStageOrb() {
        isClosing = false
        state.refreshPermissions()
        syncStageUI()
        syncOrbAudioOnly()
        stageOrb.setRenderingActive(true)

        if stagePanel.isVisible {
            stagePanel.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            syncExcludedWindows()
            installOutsideClickMonitor()
            return
        }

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
            y = btnFrame.minY - currentPanelHeight - 10
        } else {
            x = vis.maxX - panelWidth - 16
            y = vis.maxY - currentPanelHeight - 12
        }
        return NSRect(x: x, y: max(vis.minY + 12, y), width: panelWidth, height: currentPanelHeight)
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
        // All three LiveVLM panels already set `sharingType = .none`, so macOS WindowServer
        // excludes them from ScreenCaptureKit natively without needing live `SCStream.updateContentFilter`
        // mutations (which can stall `SCStream` frame delivery on macOS). Keep initial exclusion IDs
        // updated only while offline so `connect` passes them on stream startup.
        guard state.phase == "offline" else { return }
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

    // MARK: - Quiet Right-Click Context Menu (Quit Only)

    private func showContextMenu(from event: NSEvent) {
        let menu = NSMenu()
        let quitItem = NSMenuItem(title: "Quit", action: #selector(menuQuit), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)

        if event.window === floatingOrbPanel, let view = floatingOrbPanel.contentView {
            menu.popUp(positioning: nil, at: event.locationInWindow, in: view)
        } else if let btn = statusItem.button {
            menu.popUp(positioning: nil, at: NSPoint(x: 0, y: btn.bounds.height + 4), in: btn)
        }
    }

    @objc private func menuQuit() {
        NSApp.terminate(nil)
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        state?.refreshPermissions()
        if let st = state, st.onboardingStage == .needsSubscription || st.onboardingStage == .checkingAccount {
            Task { await st.refreshCloudAccount() }
        }
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if confirmedQuit {
            return .terminateNow
        }
        let hasActiveSession = (state.phase != "offline") || (state.activeCloudSessionId != nil)
        guard hasActiveSession else {
            closeStageOrb()
            hideFloatingOrb()
            state.shutdownForQuit()
            return .terminateNow
        }
        let alert = NSAlert()
        alert.messageText = "Quit LiveVLM?"
        alert.informativeText = "Your active session will end."
        alert.alertStyle = .informational
        alert.addButton(withTitle: "Quit")
        alert.addButton(withTitle: "Cancel")
        NSApp.activate(ignoringOtherApps: true)
        guard alert.runModal() == .alertFirstButtonReturn else {
            return .terminateCancel
        }

        // Immediately stop capture, mic, and Live Control BEFORE waiting on network cleanup.
        confirmedQuit = true
        closeStageOrb()
        hideFloatingOrb()
        let pendingSession = state.detachActiveCloudSession()
        state.shutdownForQuit()

        if let s = pendingSession {
            Task { @MainActor in
                await CloudClient.endSession(baseURL: s.baseURL, token: s.token, sessionId: s.sessionId)
                NSApp.reply(toApplicationShouldTerminate: true)
            }
            return .terminateLater
        }
        return .terminateNow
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
