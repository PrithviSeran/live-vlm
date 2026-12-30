import AppKit
import Carbon
import Foundation

/// Registers strictly idempotent stop-only global Emergency Stop triggers:
/// 1. `⌘⇧Space` via Carbon `RegisterEventHotKey` (works system-wide without requiring Accessibility)
/// 2. Double-`Esc` within 350 ms via local/global key monitor (ignores key repeats and modified Esc)
final class HotKeyManager {
    private static let signature: OSType = 0x4C56_4C4D // 'LVLM'
    private static weak var activeInstance: HotKeyManager?

    private var hotKeyRef: EventHotKeyRef?
    private var eventHandlerRef: EventHandlerRef?
    private var globalEscMonitor: Any?
    private var localEscMonitor: Any?
    private var lastEscTime: TimeInterval = 0
    private let onTrigger: @MainActor () -> Void

    init(onTrigger: @escaping @MainActor () -> Void) {
        self.onTrigger = onTrigger
    }

    func start() {
        Self.activeInstance = self
        registerCarbonCmdShiftSpace()
        registerDoubleEscapeMonitor()
    }

    func stop() {
        if let hk = hotKeyRef {
            UnregisterEventHotKey(hk)
            hotKeyRef = nil
        }
        if let eh = eventHandlerRef {
            RemoveEventHandler(eh)
            eventHandlerRef = nil
        }
        if let gm = globalEscMonitor {
            NSEvent.removeMonitor(gm)
            globalEscMonitor = nil
        }
        if let lm = localEscMonitor {
            NSEvent.removeMonitor(lm)
            localEscMonitor = nil
        }
        if Self.activeInstance === self {
            Self.activeInstance = nil
        }
    }

    deinit {
        stop()
    }

    private func fire() {
        Task { @MainActor [onTrigger] in
            onTrigger()
        }
    }

    private func registerCarbonCmdShiftSpace() {
        var eventSpec = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )
        let handler: EventHandlerUPP = { _, event, _ in
            var hkID = EventHotKeyID()
            let err = GetEventParameter(
                event,
                EventParamName(kEventParamDirectObject),
                EventParamType(typeEventHotKeyID),
                nil,
                MemoryLayout<EventHotKeyID>.size,
                nil,
                &hkID
            )
            if err == noErr && hkID.signature == HotKeyManager.signature && hkID.id == 1 {
                HotKeyManager.activeInstance?.fire()
            }
            return noErr
        }
        InstallEventHandler(
            GetApplicationEventTarget(),
            handler,
            1,
            &eventSpec,
            nil,
            &eventHandlerRef
        )
        let hotKeyID = EventHotKeyID(signature: Self.signature, id: 1)
        RegisterEventHotKey(
            UInt32(kVK_Space),
            UInt32(cmdKey | shiftKey),
            hotKeyID,
            GetApplicationEventTarget(),
            0,
            &hotKeyRef
        )
    }

    private func registerDoubleEscapeMonitor() {
        let handleKey: (NSEvent) -> Void = { [weak self] ev in
            guard let self,
                  ev.keyCode == 53, // Escape
                  !ev.isARepeat,
                  ev.modifierFlags.intersection(.deviceIndependentFlagsMask).isEmpty else { return }
            let now = ProcessInfo.processInfo.systemUptime
            if now - self.lastEscTime <= 0.35 {
                self.lastEscTime = 0
                self.fire()
            } else {
                self.lastEscTime = now
            }
        }
        globalEscMonitor = NSEvent.addGlobalMonitorForEvents(matching: .keyDown, handler: handleKey)
        localEscMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { ev in
            handleKey(ev)
            return ev
        }
    }
}
