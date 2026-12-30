import AppKit
import Foundation

/// Standalone 120 Hz Metal 3D Particle Orb preview covering all 5 visual states:
///   1 = Idle (Monochrome)
///   2 = Listening (Alive 3D)
///   3 = Model Speaking (Warm Amber-Ivory + vertical vocal wave)
///   4 = User Speaking (Cool Glacier-Cyan + mic ripple)
///   5 = Thinking (Counter-rotating spiral + pole-to-pole lavender-silver scan wave)
///   G = Toggle pure black vs macOS 26 Liquid Glass lens
@MainActor
final class OrbPreviewAppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var orbView: OrbMetalView!
    private var statusLabel: NSTextField!
    private var simTimer: Timer?
    private var useGlassBackdrop = false
    private var voicePhase: Double = 0.0
    private var currentMode: OrbMetalView.VisualState = .modelSpeaking

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)

        let size = NSSize(width: 440, height: 480)
        window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.title = "LiveVLM · 3D Metal Orb Preview"
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.isOpaque = false
        window.backgroundColor = NSColor(white: 0.02, alpha: 1.0)
        window.center()

        let container = InteractiveOrbContainer(frame: NSRect(origin: .zero, size: size))
        container.wantsLayer = true
        container.layer?.backgroundColor = NSColor(white: 0.02, alpha: 1.0).cgColor

        orbView = OrbMetalView(frame: NSRect(x: 40, y: 66, width: 360, height: 360), isMiniHeader: false)
        orbView.visualState = currentMode
        container.orbView = orbView
        container.onTap = { [weak self] in self?.cycleMode() }
        container.onKey = { [weak self] chars in self?.handleKey(chars) }
        container.addSubview(orbView)

        statusLabel = NSTextField(labelWithString: "")
        statusLabel.font = NSFont.monospacedSystemFont(ofSize: 10.5, weight: .regular)
        statusLabel.textColor = NSColor(white: 0.65, alpha: 0.9)
        statusLabel.alignment = .center
        statusLabel.frame = NSRect(x: 12, y: 22, width: size.width - 24, height: 18)
        container.addSubview(statusLabel)
        setMode(.modelSpeaking)

        window.contentView = container
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(container)
        NSApp.activate(ignoringOtherApps: true)

        simTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.tickSimulatedVoice()
            }
        }
    }

    private func tickSimulatedVoice() {
        voicePhase += 1.0 / 60.0
        let phraseGate = sin(voicePhase * 1.15) > -0.35 ? 1.0 : 0.08
        let syl1 = max(0.0, sin(voicePhase * 11.5) * 0.55 + sin(voicePhase * 7.3) * 0.45)
        let syl2 = max(0.0, sin(voicePhase * 17.2 + 0.9) * 0.6 + cos(voicePhase * 5.1) * 0.4)
        let fric = max(0.0, sin(voicePhase * 29.0) * sin(voicePhase * 8.4))

        switch currentMode {
        case .modelSpeaking:
            orbView.targetVoiceLow = Float(min(1.0, (0.28 + 0.68 * syl1) * phraseGate))
            orbView.targetVoiceMid = Float(min(1.0, (0.18 + 0.82 * syl2) * phraseGate))
            orbView.targetVoiceHigh = Float(min(1.0, (0.10 + 0.85 * fric) * phraseGate))
            orbView.targetUserVoice = 0
        case .userSpeaking:
            orbView.targetVoiceLow = 0
            orbView.targetVoiceMid = 0
            orbView.targetVoiceHigh = 0
            orbView.targetUserVoice = Float(min(1.0, (0.24 + 0.74 * syl1) * phraseGate))
        default:
            orbView.targetVoiceLow = 0
            orbView.targetVoiceMid = 0
            orbView.targetVoiceHigh = 0
            orbView.targetUserVoice = 0
        }
    }

    private func setMode(_ mode: OrbMetalView.VisualState) {
        currentMode = mode
        orbView.visualState = mode
        let label: String
        switch mode {
        case .idle: label = "1 Idle"
        case .listening: label = "2 Alive"
        case .modelSpeaking: label = "3 Model Speaking (Gold)"
        case .userSpeaking: label = "4 User Speaking (Cyan)"
        case .thinking: label = "5 Thinking (Spiral)"
        case .waking: label = "Waking"
        case .paused: label = "Paused"
        }
        statusLabel.stringValue = "\(label)  ·  1 Idle  2 Alive  3 Model  4 User  5 Think  G Glass"
    }

    private func cycleMode() {
        switch currentMode {
        case .idle: setMode(.listening)
        case .listening: setMode(.modelSpeaking)
        case .modelSpeaking: setMode(.userSpeaking)
        case .userSpeaking: setMode(.thinking)
        default: setMode(.idle)
        }
    }

    private func handleKey(_ chars: String) {
        switch chars.lowercased() {
        case "1": setMode(.idle)
        case "2": setMode(.listening)
        case "3": setMode(.modelSpeaking)
        case "4": setMode(.userSpeaking)
        case "5": setMode(.thinking)
        case " ": cycleMode()
        case "g": toggleBackdrop()
        case "q": NSApp.terminate(nil)
        default: break
        }
    }

    private func toggleBackdrop() {
        useGlassBackdrop.toggle()
        guard let root = window.contentView else { return }
        if useGlassBackdrop {
            window.backgroundColor = .clear
            root.layer?.backgroundColor = NSColor.clear.cgColor
            if #available(macOS 26.0, *) {
                let glass = NSGlassEffectView(frame: root.bounds)
                glass.style = .regular
                glass.cornerRadius = 28
                glass.tintColor = NSColor(white: 0.04, alpha: 0.45)
                glass.autoresizingMask = [.width, .height]
                glass.identifier = NSUserInterfaceItemIdentifier("glass_bg")
                root.addSubview(glass, positioned: .below, relativeTo: orbView)
            }
        } else {
            root.subviews.first { $0.identifier?.rawValue == "glass_bg" }?.removeFromSuperview()
            window.backgroundColor = NSColor(white: 0.02, alpha: 1.0)
            root.layer?.backgroundColor = NSColor(white: 0.02, alpha: 1.0).cgColor
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

final class InteractiveOrbContainer: NSView {
    weak var orbView: OrbMetalView?
    var onTap: (() -> Void)?
    var onKey: ((String) -> Void)?
    private var dragged = false

    override var acceptsFirstResponder: Bool { true }

    override func mouseDown(with event: NSEvent) {
        dragged = false
    }

    override func mouseDragged(with event: NSEvent) {
        guard let orbView else { return }
        dragged = true
        orbView.userYaw += Float(event.deltaX) * 0.012
        orbView.userPitch = max(-1.1, min(1.1, orbView.userPitch + Float(event.deltaY) * 0.012))
    }

    override func mouseUp(with event: NSEvent) {
        if !dragged {
            onTap?()
        }
    }

    override func keyDown(with event: NSEvent) {
        if let chars = event.charactersIgnoringModifiers {
            onKey?(chars)
        }
    }
}

@main
enum OrbPreviewMain {
    static func main() {
        let app = NSApplication.shared
        let delegate = OrbPreviewAppDelegate()
        app.delegate = delegate
        app.run()
    }
}
