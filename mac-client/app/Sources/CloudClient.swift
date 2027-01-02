import Foundation
import Security

enum CloudAuthProvider: String, Sendable {
    case google
    case github
}

struct CloudAccount: Equatable, Sendable {
    let userId: String
    let email: String
    let subscriptionStatus: String
    let planTier: String
    let balanceSeconds: Int64
    let maxConcurrent: Int
    let canStartSession: Bool
}

enum CloudSessionStart: Sendable {
    case ready(sessionId: String, podId: String, wssUrl: String, spkiSha256: String, jwt: String)
    case booting(sessionId: String, podId: String, eventsUrl: String)
    case queued(sessionId: String, queuePosition: Int, eventsUrl: String)
}

enum CloudSseEvent: Sendable {
    case stage(podId: String, bootStage: String, bootProgressPct: Double, etaSeconds: Double?)
    case queue(position: Int)
    case ready(podId: String, wssUrl: String, spkiSha256: String, jwt: String)
    case error(code: String, message: String)
}

struct CloudReconnectGrant: Sendable {
    let sessionId: String
    let podId: String
    let wssUrl: String
    let spkiSha256: String
    let jwt: String
}

struct CloudAuthTokens: Sendable {
    let token: String
    let refreshToken: String
    let expiresIn: Int
}

enum CloudClientError: LocalizedError, Equatable {
    case invalidBaseURL(String)
    case unauthorized
    case paymentRequired(String)
    case rateLimited(String)
    case gone(String)
    case serverError(Int, String)
    case invalidResponse(String)

    var errorDescription: String? {
        switch self {
        case .invalidBaseURL(let msg): return msg
        case .unauthorized: return "Please sign in again."
        case .paymentRequired(let msg): return msg
        case .rateLimited(let msg): return msg
        case .gone(let msg): return msg
        case .serverError(_, let msg): return msg
        case .invalidResponse(let msg): return msg
        }
    }
}

/// Refuses HTTP redirects on authenticated API requests so Bearer tokens can never be leaked cross-origin.
private final class NoRedirectDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

/// Control Plane HTTP + SSE client for `live-vlm-cloud`.
/// Strictly handles Auth, Billing, Allocation, and SSE progress — never proxies screen/audio media.
enum CloudClient {
    static let productionBaseURL = "https://live-vlm-cloud.fly.dev"

    private static let noRedirectDelegate = NoRedirectDelegate()
    private static let apiSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 20
        cfg.timeoutIntervalForResource = 30
        return URLSession(configuration: cfg, delegate: noRedirectDelegate, delegateQueue: nil)
    }()
    private static let sseSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 240
        cfg.timeoutIntervalForResource = 300
        return URLSession(configuration: cfg, delegate: noRedirectDelegate, delegateQueue: nil)
    }()
    private static let quickQuitSession: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 2
        cfg.timeoutIntervalForResource = 2
        return URLSession(configuration: cfg, delegate: noRedirectDelegate, delegateQueue: nil)
    }()

    /// Uses `LIVEVLM_CLOUD_URL` env override for local `$0` development; production builds always
    /// pin to `https://cloud.livevlm.ai` (never reading unverified `UserDefaults` overrides).
    static var defaultBaseURL: String {
        if let env = ProcessInfo.processInfo.environment["LIVEVLM_CLOUD_URL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !env.isEmpty
        {
            return env.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        }
        return productionBaseURL
    }

    static func generateOAuthState() throws -> String {
        var bytes = [UInt8](repeating: 0, count: 24)
        let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        guard status == errSecSuccess else {
            throw CloudClientError.invalidResponse("System RNG unavailable.")
        }
        return Data(bytes)
            .base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    static func validatedBaseURL(_ raw: String) throws -> URL {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: trimmed), let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased() else {
            throw CloudClientError.invalidBaseURL("Invalid LiveVLM Cloud URL.")
        }
        let isLoopback = (host == "127.0.0.1" || host == "localhost")
        guard scheme == "https" || (scheme == "http" && isLoopback) else {
            throw CloudClientError.invalidBaseURL("LiveVLM Cloud requires HTTPS.")
        }
        return url
    }

    static func authURL(baseURL: String, provider: CloudAuthProvider, state: String) throws -> URL {
        let base = try validatedBaseURL(baseURL)
        guard var comps = URLComponents(url: base.appendingPathComponent("auth/mac"), resolvingAgainstBaseURL: false) else {
            throw CloudClientError.invalidBaseURL("Could not build sign-in URL.")
        }
        comps.queryItems = [
            URLQueryItem(name: "provider", value: provider.rawValue),
            URLQueryItem(name: "state", value: state),
        ]
        guard let url = comps.url else {
            throw CloudClientError.invalidBaseURL("Could not build sign-in URL.")
        }
        return url
    }

    static func refreshAuth(baseURL: String, refreshToken: String) async throws -> CloudAuthTokens {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/auth/refresh"))
        req.httpMethod = "POST"
        req.timeoutInterval = 15
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")
        req.httpBody = try JSONSerialization.data(withJSONObject: ["refresh_token": refreshToken])

        let (data, resp) = try await apiSession.data(for: req)
        try checkStatus(resp: resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let token = obj["token"] as? String, !token.isEmpty,
              let newRefresh = obj["refresh_token"] as? String, !newRefresh.isEmpty
        else {
            throw CloudClientError.invalidResponse("Unexpected /v1/auth/refresh response.")
        }
        let expiresIn = obj["expires_in"] as? Int ?? 3600
        return CloudAuthTokens(token: token, refreshToken: newRefresh, expiresIn: expiresIn)
    }

    /// Best-effort server-side refresh token revocation on sign-out.
    static func logout(baseURL: String, refreshToken: String) async {
        guard let base = try? validatedBaseURL(baseURL) else { return }
        var req = URLRequest(url: base.appendingPathComponent("v1/auth/logout"))
        req.httpMethod = "POST"
        req.timeoutInterval = 2
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["refresh_token": refreshToken])
        _ = try? await quickQuitSession.data(for: req)
    }

    static func fetchMe(baseURL: String, token: String) async throws -> CloudAccount {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/me"))
        req.httpMethod = "GET"
        req.timeoutInterval = 15
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")

        let (data, resp) = try await apiSession.data(for: req)
        try checkStatus(resp: resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let userId = obj["user_id"] as? String,
              let email = obj["email"] as? String,
              let subStatus = obj["subscription_status"] as? String,
              let planTier = obj["plan_tier"] as? String,
              let balNum = obj["balance_seconds"] as? NSNumber,
              let maxConc = obj["max_concurrent"] as? Int,
              let canStart = obj["can_start_session"] as? Bool
        else {
            throw CloudClientError.invalidResponse("Unexpected /v1/me response.")
        }
        return CloudAccount(
            userId: userId,
            email: email,
            subscriptionStatus: subStatus,
            planTier: planTier,
            balanceSeconds: balNum.int64Value,
            maxConcurrent: maxConc,
            canStartSession: canStart
        )
    }

    /// Requests a short-lived signed URL for the hosted LiveVLM Plan Selection page (`/billing/plans`).
    static func createBillingPlansURL(baseURL: String, token: String) async throws -> URL {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/billing/portal"))
        req.httpMethod = "POST"
        req.timeoutInterval = 15
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")

        let (data, resp) = try await apiSession.data(for: req)
        try checkStatus(resp: resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let urlStr = obj["plans_url"] as? String,
              let plansURL = URL(string: urlStr),
              let scheme = plansURL.scheme?.lowercased(),
              let host = plansURL.host?.lowercased(),
              scheme == "https" || (scheme == "http" && (host == "127.0.0.1" || host == "localhost"))
        else {
            throw CloudClientError.invalidResponse("Invalid plans URL returned.")
        }
        return plansURL
    }

    static func createCheckoutURL(baseURL: String, token: String, plan: String) async throws -> URL {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/billing/checkout"))
        req.httpMethod = "POST"
        req.timeoutInterval = 15
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")
        req.httpBody = try JSONSerialization.data(withJSONObject: ["plan": plan])

        let (data, resp) = try await apiSession.data(for: req)
        try checkStatus(resp: resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let urlStr = obj["checkout_url"] as? String,
              let checkoutURL = URL(string: urlStr),
              let scheme = checkoutURL.scheme?.lowercased(),
              let host = checkoutURL.host?.lowercased(),
              scheme == "https" || (scheme == "http" && (host == "127.0.0.1" || host == "localhost"))
        else {
            throw CloudClientError.invalidResponse("Invalid checkout URL returned.")
        }
        return checkoutURL
    }

    static func createSession(
        baseURL: String,
        token: String,
        clientNonce: String,
        traceOptIn: Bool = false
    ) async throws -> CloudSessionStart {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/sessions"))
        req.httpMethod = "POST"
        req.timeoutInterval = 20
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")
        req.httpBody = try JSONSerialization.data(withJSONObject: [
            "client_nonce": clientNonce,
            "trace_opt_in": traceOptIn,
        ])

        let (data, resp) = try await apiSession.data(for: req)
        try checkStatus(resp: resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let sid = obj["session_id"] as? String,
              let status = obj["status"] as? String
        else {
            throw CloudClientError.invalidResponse("Malformed /v1/sessions response.")
        }

        switch status {
        case "ready":
            guard let podId = obj["pod_id"] as? String,
                  let wssUrl = obj["wss_url"] as? String,
                  let spki = obj["spki_sha256"] as? String,
                  let jwt = obj["jwt"] as? String
            else {
                throw CloudClientError.invalidResponse("Missing endpoint fields in ready session.")
            }
            try validateWssEndpoint(wssUrl: wssUrl, spki: spki)
            return .ready(sessionId: sid, podId: podId, wssUrl: wssUrl, spkiSha256: spki, jwt: jwt)
        case "booting":
            let podId = obj["pod_id"] as? String ?? ""
            let eventsUrl = obj["events_url"] as? String ?? "/v1/sessions/\(sid)/events"
            return .booting(sessionId: sid, podId: podId, eventsUrl: eventsUrl)
        case "queued":
            let pos = obj["queue_position"] as? Int ?? 1
            let eventsUrl = obj["events_url"] as? String ?? "/v1/sessions/\(sid)/events"
            return .queued(sessionId: sid, queuePosition: pos, eventsUrl: eventsUrl)
        default:
            throw CloudClientError.invalidResponse("Unknown session status: \(status)")
        }
    }

    static func streamEvents(
        baseURL: String,
        token: String,
        eventsPath: String
    ) -> AsyncThrowingStream<CloudSseEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let base = try validatedBaseURL(baseURL)
                    guard eventsPath.hasPrefix("/v1/sessions/"), !eventsPath.contains("..") else {
                        throw CloudClientError.invalidResponse("Invalid session events path.")
                    }
                    let trimmedPath = eventsPath.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
                    let url = base.appendingPathComponent(trimmedPath)
                    var req = URLRequest(url: url)
                    req.httpMethod = "GET"
                    req.timeoutInterval = 240
                    req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
                    req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")

                    let (bytes, resp) = try await sseSession.bytes(for: req)
                    if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                        if http.statusCode == 401 { throw CloudClientError.unauthorized }
                        if http.statusCode == 402 { throw CloudClientError.paymentRequired("Subscription required.") }
                        if http.statusCode == 410 { throw CloudClientError.gone("Session ended.") }
                        throw CloudClientError.serverError(http.statusCode, "Event stream failed (\(http.statusCode)).")
                    }

                    for try await line in bytes.lines {
                        if Task.isCancelled { break }
                        guard line.hasPrefix("data:") else { continue }
                        let jsonStr = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                        guard !jsonStr.isEmpty, let data = jsonStr.data(using: .utf8) else { continue }
                        if let ev = try parseSseEvent(data) {
                            continuation.yield(ev)
                            if case .ready = ev { break }
                            if case .error = ev { break }
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    static func reconnectSession(baseURL: String, token: String, sessionId: String) async throws -> CloudReconnectGrant {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/sessions/\(sessionId)/reconnect"))
        req.httpMethod = "POST"
        req.timeoutInterval = 12
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")

        let (data, resp) = try await apiSession.data(for: req)
        try checkStatus(resp: resp, data: data)

        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let sid = obj["session_id"] as? String,
              let podId = obj["pod_id"] as? String,
              let wssUrl = obj["wss_url"] as? String,
              let spki = obj["spki_sha256"] as? String,
              let jwt = obj["jwt"] as? String
        else {
            throw CloudClientError.invalidResponse("Malformed reconnect response.")
        }
        try validateWssEndpoint(wssUrl: wssUrl, spki: spki)
        return CloudReconnectGrant(sessionId: sid, podId: podId, wssUrl: wssUrl, spkiSha256: spki, jwt: jwt)
    }

    /// Releases a session (`DELETE /v1/sessions/{id}`) and throws `.unauthorized` on 401 so
    /// long-running (>1h) sessions can refresh their access token and release their slot cleanly.
    static func endSessionStrict(baseURL: String, token: String, sessionId: String) async throws {
        let base = try validatedBaseURL(baseURL)
        var req = URLRequest(url: base.appendingPathComponent("v1/sessions/\(sessionId)"))
        req.httpMethod = "DELETE"
        req.timeoutInterval = 3
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")
        let (data, resp) = try await quickQuitSession.data(for: req)
        if let http = resp as? HTTPURLResponse, http.statusCode == 404 || http.statusCode == 410 {
            return
        }
        try checkStatus(resp: resp, data: data)
    }

    /// Best-effort session release (`DELETE /v1/sessions/{id}`) with a strict 2-second wall-clock cap
    /// so app quit can never hang on an unreachable network.
    static func endSession(baseURL: String, token: String, sessionId: String) async {
        guard let base = try? validatedBaseURL(baseURL) else { return }
        var req = URLRequest(url: base.appendingPathComponent("v1/sessions/\(sessionId)"))
        req.httpMethod = "DELETE"
        req.timeoutInterval = 2
        req.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        req.setValue("LiveVLM-Mac/0.1.0", forHTTPHeaderField: "User-Agent")
        _ = try? await quickQuitSession.data(for: req)
    }

    private static func validateWssEndpoint(wssUrl: String, spki: String) throws {
        guard wssUrl.hasPrefix("wss://") else {
            throw CloudClientError.invalidResponse("Refusing non-TLS session endpoint.")
        }
        guard spki.hasPrefix("sha256/"),
              let decoded = Data(base64Encoded: String(spki.dropFirst(7))),
              decoded.count == 32
        else {
            throw CloudClientError.invalidResponse("Invalid SPKI pin for session endpoint.")
        }
    }

    private static func parseSseEvent(_ data: Data) throws -> CloudSseEvent? {
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let kind = obj["type"] as? String
        else { return nil }
        switch kind {
        case "stage":
            return .stage(
                podId: obj["pod_id"] as? String ?? "",
                bootStage: obj["boot_stage"] as? String ?? "starting",
                bootProgressPct: (obj["boot_progress_pct"] as? NSNumber)?.doubleValue ?? 0.0,
                etaSeconds: (obj["eta_s"] as? NSNumber)?.doubleValue
            )
        case "queue":
            return .queue(position: obj["position"] as? Int ?? 1)
        case "ready":
            guard let podId = obj["pod_id"] as? String,
                  let wssUrl = obj["wss_url"] as? String,
                  let spki = obj["spki_sha256"] as? String,
                  let jwt = obj["jwt"] as? String
            else {
                throw CloudClientError.invalidResponse("Incomplete ready SSE payload.")
            }
            try validateWssEndpoint(wssUrl: wssUrl, spki: spki)
            return .ready(podId: podId, wssUrl: wssUrl, spkiSha256: spki, jwt: jwt)
        case "error":
            return .error(
                code: obj["code"] as? String ?? "error",
                message: obj["message"] as? String ?? "Session failed to start."
            )
        default:
            return nil
        }
    }

    private static func checkStatus(resp: URLResponse, data: Data) throws {
        guard let http = resp as? HTTPURLResponse else {
            throw CloudClientError.invalidResponse("Invalid HTTP response.")
        }
        if (200...299).contains(http.statusCode) { return }
        let msg = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["message"] as? String
            ?? HTTPURLResponse.localizedString(forStatusCode: http.statusCode)
        switch http.statusCode {
        case 401: throw CloudClientError.unauthorized
        case 402: throw CloudClientError.paymentRequired(msg)
        case 410: throw CloudClientError.gone(msg)
        case 429: throw CloudClientError.rateLimited(msg)
        default: throw CloudClientError.serverError(http.statusCode, msg)
        }
    }
}
