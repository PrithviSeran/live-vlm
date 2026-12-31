import Foundation
import Security

/// macOS Keychain storage for sensitive credentials (`RUNPOD_API_KEY`, future Cloud OAuth tokens).
/// Uses `kSecAttrAccessibleWhenUnlockedThisDeviceOnly` so keys never sync or sit in UserDefaults.
enum Keychain {
    private static let service = "ai.livevlm.mac"

    enum Account: String {
        case runpodApiKey = "runpod_api_key"
        case cloudAuthToken = "cloud_auth_token"
        case cloudRefreshToken = "cloud_refresh_token"
    }

    static func save(_ value: String, account: Account) -> Bool {
        let data = Data(value.utf8)
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account.rawValue,
        ]
        SecItemDelete(query as CFDictionary)
        var item = query
        item[kSecValueData as String] = data
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
    }

    static func load(account: Account) -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account.rawValue,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var out: AnyObject?
        let status = SecItemCopyMatching(query as CFDictionary, &out)
        guard status == errSecSuccess, let data = out as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func delete(account: Account) {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account.rawValue,
        ]
        SecItemDelete(query as CFDictionary)
    }

    /// Reads `apikey = "..."` from `~/.runpod/config.toml` if present on disk so existing RunPod
    /// users can import their key into Keychain in one click.
    static func importRunPodKeyFromLocalConfig() -> String? {
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".runpod/config.toml")
        guard let raw = try? String(contentsOf: path, encoding: .utf8) else { return nil }
        for line in raw.split(separator: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.hasPrefix("#"), let eq = trimmed.firstIndex(of: "=") else { continue }
            let key = trimmed[..<eq].trimmingCharacters(in: .whitespaces)
            guard key == "apikey" else { continue }
            let rhs = trimmed[trimmed.index(after: eq)...].trimmingCharacters(in: .whitespaces)
            if let first = rhs.first, first == "\"" || first == "'" {
                let afterOpen = rhs.index(after: rhs.startIndex)
                if let close = rhs[afterOpen...].firstIndex(of: first) {
                    let val = String(rhs[afterOpen..<close])
                    if !val.isEmpty { return val }
                }
            } else {
                let val = rhs.split(separator: "#", maxSplits: 1).first?
                    .trimmingCharacters(in: .whitespaces) ?? ""
                if !val.isEmpty { return val }
            }
        }
        return nil
    }
}
