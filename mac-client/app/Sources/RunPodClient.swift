import Darwin
import Foundation

struct RunPodPort: Sendable, Hashable {
    let ip: String
    let isIpPublic: Bool
    let privatePort: Int
    let publicPort: Int
    let type: String
}

struct RunPodInfo: Identifiable, Sendable, Hashable {
    let id: String
    let name: String
    let desiredStatus: String
    let gpuName: String
    let networkVolumeId: String?
    let uptimeSeconds: Int
    let ports: [RunPodPort]

    var sshPort: RunPodPort? {
        ports.first { $0.privatePort == 22 && $0.isIpPublic }
    }

    var isRunning: Bool {
        desiredStatus.uppercased() == "RUNNING"
    }

    var isStoppedOrExited: Bool {
        let u = desiredStatus.uppercased()
        return u == "EXITED" || u == "TERMINATED" || u == "STOPPED"
    }
}

struct RunPodVolume: Identifiable, Sendable, Hashable {
    let id: String
    let name: String
    let sizeGb: Int
    let dataCenterId: String
}

struct RunPodAccountSnapshot: Sendable {
    let balanceUsd: Double
    let pods: [RunPodInfo]
    let volumes: [RunPodVolume]
}

struct HealthStatusSnapshot: Sendable {
    let status: String
    let bootStage: String
    let bootProgressPct: Double
    let etaSeconds: Double?
    let usedSlots: Int
    let maxSlots: Int
}

/// Direct RunPod GraphQL client (`https://api.runpod.io/graphql`) — avoids `rest.runpod.io` DNS issues.
/// Sends the API key strictly in the `Authorization: Bearer` header over an ephemeral `URLSession`
/// so the key never appears in URLs, caches, or `URLError` descriptions.
enum RunPodClient {
    static let h200HourlyUsd: Double = 5.32
    static let defaultImage = "runpod/pytorch:3.1.0-cu1281-torch280-ubuntu2404"
    static let defaultGpuType = "NVIDIA H200"

    private static let session: URLSession = {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.urlCache = nil
        cfg.httpCookieStorage = nil
        cfg.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        cfg.timeoutIntervalForRequest = 20
        return URLSession(configuration: cfg)
    }()

    static func fetchAccount(apiKey: String) async throws -> RunPodAccountSnapshot {
        let query = """
        { myself { clientBalance pods { id name desiredStatus networkVolumeId machine { gpuDisplayName } runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } networkVolumes { id name size dataCenterId } } }
        """
        let data = try await graphql(apiKey: apiKey, query: query, variables: nil)
        guard let myself = data["myself"] as? [String: Any] else {
            throw rpError("RunPod GraphQL returned no account data (check API key).")
        }
        let balance = (myself["clientBalance"] as? NSNumber)?.doubleValue ?? 0.0
        let rawPods = myself["pods"] as? [[String: Any]] ?? []
        let pods = rawPods.compactMap(parsePod)
        let rawVols = myself["networkVolumes"] as? [[String: Any]] ?? []
        let vols: [RunPodVolume] = rawVols.compactMap { v in
            guard let id = v["id"] as? String else { return nil }
            return RunPodVolume(
                id: id,
                name: v["name"] as? String ?? id,
                sizeGb: (v["size"] as? NSNumber)?.intValue ?? 0,
                dataCenterId: v["dataCenterId"] as? String ?? ""
            )
        }
        return RunPodAccountSnapshot(balanceUsd: balance, pods: pods, volumes: vols)
    }

    static func fetchPod(apiKey: String, podId: String) async throws -> RunPodInfo? {
        let query = """
        query($id: String!) { pod(input: { podId: $id }) { id name desiredStatus networkVolumeId machine { gpuDisplayName } runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } }
        """
        let data = try await graphql(apiKey: apiKey, query: query, variables: ["id": podId])
        guard let raw = data["pod"] as? [String: Any] else { return nil }
        return parsePod(raw)
    }

    static func deployH200Pod(
        apiKey: String,
        name: String,
        networkVolumeId: String,
        imageName: String,
        publicKey: String?
    ) async throws -> String {
        var env: [[String: String]] = []
        if let pub = publicKey, !pub.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            env.append(["key": "PUBLIC_KEY", "value": pub.trimmingCharacters(in: .whitespacesAndNewlines)])
        }
        // Only expose 22/tcp (SSH) in BYO mode — engine & health ports stay bound inside the SSH tunnel!
        var input: [String: Any] = [
            "name": name,
            "imageName": imageName,
            "gpuTypeId": defaultGpuType,
            "gpuCount": 1,
            "cloudType": "SECURE",
            "volumeInGb": 0,
            "containerDiskInGb": 50,
            "volumeMountPath": "/workspace",
            "ports": "22/tcp",
            "startSsh": true,
            "env": env,
        ]
        if !networkVolumeId.isEmpty {
            input["networkVolumeId"] = networkVolumeId
        }
        let query = """
        mutation($input: PodFindAndDeployOnDemandInput!) { podFindAndDeployOnDemand(input: $input) { id name desiredStatus } }
        """
        let data = try await graphql(apiKey: apiKey, query: query, variables: ["input": input])
        guard let pod = data["podFindAndDeployOnDemand"] as? [String: Any],
              let id = pod["id"] as? String else {
            throw rpError("RunPod did not return a pod ID (H200 stock may be temporarily unavailable in that DC).")
        }
        return id
    }

    static func resumePod(apiKey: String, podId: String) async throws {
        let query = """
        mutation($id: String!) { podResume(input: { podId: $id, gpuCount: 1 }) { id desiredStatus } }
        """
        _ = try await graphql(apiKey: apiKey, query: query, variables: ["id": podId])
    }

    static func stopPod(apiKey: String, podId: String) async throws {
        let query = """
        mutation($id: String!) { podStop(input: { podId: $id }) { id desiredStatus } }
        """
        _ = try await graphql(apiKey: apiKey, query: query, variables: ["id": podId])
    }

    static func terminatePod(apiKey: String, podId: String) async throws {
        let query = """
        mutation($id: String!) { podTerminate(input: { podId: $id }) }
        """
        _ = try await graphql(apiKey: apiKey, query: query, variables: ["id": podId])
    }

    /// Queries `/health/status` from a tunneled or local engine health endpoint.
    static func fetchHealth(urlString: String) async -> HealthStatusSnapshot? {
        guard let url = URL(string: urlString) else { return nil }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        guard let (data, _) = try? await session.data(for: req),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        let cap = obj["capacity"] as? [String: Any] ?? [:]
        return HealthStatusSnapshot(
            status: obj["status"] as? String ?? "loading",
            bootStage: obj["boot_stage"] as? String ?? "loading",
            bootProgressPct: (obj["boot_progress_pct"] as? NSNumber)?.doubleValue ?? 0.0,
            etaSeconds: (obj["eta_s"] as? NSNumber)?.doubleValue,
            usedSlots: (cap["used_slots"] as? NSNumber)?.intValue ?? 0,
            maxSlots: (cap["max_slots"] as? NSNumber)?.intValue ?? 1
        )
    }

    private static func graphql(apiKey: String, query: String, variables: [String: Any]?) async throws -> [String: Any] {
        guard let url = URL(string: "https://api.runpod.io/graphql") else {
            throw rpError("Invalid RunPod GraphQL URL")
        }
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.timeoutInterval = 20
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        // Non-empty User-Agent required so Cloudflare never blocks the request.
        req.setValue("LiveVLM/0.1.0", forHTTPHeaderField: "User-Agent")

        var body: [String: Any] = ["query": query]
        if let variables { body["variables"] = variables }
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        let data: Data
        let resp: URLResponse
        do {
            (data, resp) = try await session.data(for: req)
        } catch let urlErr as URLError {
            throw rpError("Network error talking to RunPod (\(urlErr.code.rawValue)): \(urlErr.localizedDescription)")
        } catch {
            throw rpError("RunPod request failed: \(error.localizedDescription)")
        }
        if let http = resp as? HTTPURLResponse, http.statusCode >= 400 {
            throw rpError("RunPod GraphQL HTTP \(http.statusCode)")
        }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw rpError("Invalid JSON from RunPod GraphQL")
        }
        if let errors = json["errors"] as? [[String: Any]], let first = errors.first {
            let msg = first["message"] as? String ?? "Unknown RunPod GraphQL error"
            throw rpError(msg)
        }
        guard let result = json["data"] as? [String: Any] else {
            throw rpError("Missing `data` in RunPod response")
        }
        return result
    }

    private static func parsePod(_ raw: [String: Any]) -> RunPodInfo? {
        guard let id = raw["id"] as? String else { return nil }
        let runtime = raw["runtime"] as? [String: Any]
        let machine = raw["machine"] as? [String: Any]
        let rawPorts = runtime?["ports"] as? [[String: Any]] ?? []
        let ports: [RunPodPort] = rawPorts.compactMap { p in
            guard let ip = p["ip"] as? String,
                  let priv = (p["privatePort"] as? NSNumber)?.intValue,
                  let pub = (p["publicPort"] as? NSNumber)?.intValue else { return nil }
            return RunPodPort(
                ip: ip,
                isIpPublic: (p["isIpPublic"] as? NSNumber)?.boolValue ?? false,
                privatePort: priv,
                publicPort: pub,
                type: p["type"] as? String ?? "tcp"
            )
        }
        return RunPodInfo(
            id: id,
            name: raw["name"] as? String ?? id,
            desiredStatus: raw["desiredStatus"] as? String ?? "UNKNOWN",
            gpuName: machine?["gpuDisplayName"] as? String ?? "GPU",
            networkVolumeId: raw["networkVolumeId"] as? String,
            uptimeSeconds: (runtime?["uptimeInSeconds"] as? NSNumber)?.intValue ?? 0,
            ports: ports
        )
    }

    private static func rpError(_ msg: String) -> NSError {
        NSError(domain: "LiveVLM.RunPod", code: 1, userInfo: [NSLocalizedDescriptionKey: msg])
    }
}

/// Manages an encrypted local SSH port-forward (`-L`) tunnel and optional auto-launch of `engine`
/// on a BYO RunPod H200 pod so the user never has to paste SSH or terminal commands.
final class SshTunnelManager {
    private let lock = NSLock()
    private var tunnelProcess: Process?
    private var tunnelStderrBuf: String = ""
    private(set) var localEnginePort: Int = 17878
    private(set) var localHealthPort: Int = 18000

    var isTunnelRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return tunnelProcess?.isRunning == true
    }

    var lastTunnelError: String {
        lock.lock()
        defer { lock.unlock() }
        return tunnelStderrBuf.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func expandPath(_ raw: String) -> String {
        (raw.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).expandingTildeInPath
    }

    static func defaultPrivateKeyPath() -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let candidates = [
            "\(home)/.runpod/ssh/runpodctl-ssh-key",
            "\(home)/.ssh/id_ed25519",
            "\(home)/.ssh/id_rsa",
        ]
        for path in candidates where FileManager.default.fileExists(atPath: path) {
            return path
        }
        return candidates[0]
    }

    static func readPublicKey(forPrivateKey privateKeyPath: String) -> String? {
        let pub = expandPath(privateKeyPath) + ".pub"
        return try? String(contentsOfFile: pub, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Strict validation that `host` is a valid IPv4/IPv6 literal and `port` is in 1...65535.
    static func validateEndpoint(host: String, port: Int) throws {
        guard (1...65535).contains(port) else {
            throw NSError(domain: "LiveVLM.SSH", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid SSH port \(port)"])
        }
        var addr4 = in_addr()
        var addr6 = in6_addr()
        let isV4 = host.withCString { inet_pton(AF_INET, $0, &addr4) == 1 }
        let isV6 = host.withCString { inet_pton(AF_INET6, $0, &addr6) == 1 }
        guard isV4 || isV6 else {
            throw NSError(domain: "LiveVLM.SSH", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid pod IP address \(host)"])
        }
    }

    /// Ensures `engine` is running on the remote pod (launches packed `.lvlm` if present, otherwise
    /// `/workspace/qwen4` + E8 LoRA). Honors Swift `Task` cancellation and a 25 s command timeout.
    func ensureRemoteEngineStarted(
        host: String,
        sshPort: Int,
        keyPath: String,
        autoLaunch: Bool,
        maxLifetimeSeconds: Int,
        fullFrames: Bool = true
    ) async throws {
        guard autoLaunch else { return }
        try Self.validateEndpoint(host: host, port: sshPort)
        let expandedKey = Self.expandPath(keyPath)
        let clampedLifetime = max(1800, min(8 * 3600, maxLifetimeSeconds))
        let fullFramesFlag = fullFrames ? "--full-frames" : ""

        let remoteCmd = """
        if pgrep -x engine >/dev/null 2>&1 || curl -sf http://127.0.0.1:7879/ping >/dev/null 2>&1; then
            echo ALREADY_RUNNING
            exit 0
        fi
        BIN=""
        for p in /workspace/engine/target/release/engine /usr/local/bin/engine; do
            if [ -x "$p" ]; then BIN="$p"; break; fi
        done
        if [ -z "$BIN" ]; then
            echo "NO_ENGINE_BIN" >&2
            exit 12
        fi
        MODEL="/workspace/qwen4"
        ADAPTER_ARG="--adapter /workspace/e8-clean-sft/adapter-e8-clean.safetensors"
        for packed in /workspace/qwen4-e8-packed /workspace/qwen4-bf16.lvlm; do
            if [ -f "$packed/manifest.lvlm.json" ]; then
                MODEL="$packed"
                ADAPTER_ARG=""
                break
            fi
        done
        if [ -n "$ADAPTER_ARG" ] && [ ! -f "/workspace/e8-clean-sft/adapter-e8-clean.safetensors" ]; then
            ADAPTER_ARG=""
        fi
        TOK_ARG=""
        for tp in /opt/live-vlm/assets/qwen4 /workspace/engine/assets/qwen4; do
            if [ -d "$tp" ]; then TOK_ARG="--tokenizer $tp"; break; fi
        done
        EARS_ARG=""
        for ep in /opt/live-vlm/assets/stt /workspace/engine/assets/stt; do
            if [ -d "$ep" ]; then EARS_ARG="--ears $ep"; break; fi
        done
        setsid "$BIN" --model "$MODEL" $ADAPTER_ARG $TOK_ARG $EARS_ARG \
            --device cuda --dtype bf16 --ngram-gpu --ngram-gpu-async \
            --live --regions \(fullFramesFlag) --zoom --canvas --voice-mode --macos-prompt --prewarm \
            --trace-dir /tmp/traces --port 7878 --health-port 7879 >/tmp/livevlm-engine.log 2>&1 < /dev/null &
        echo $! > /tmp/engine.pid
        if [ -x "/workspace/engine/pod/watchdog.sh" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
            setsid env ENGINE_HEALTH_PORT=7879 ENGINE_BOOT_TIMEOUT_SECS=300 ENGINE_IDLE_SHUTDOWN_SECS=900 ENGINE_MAX_LIFETIME_SECS=\(clampedLifetime) /workspace/engine/pod/watchdog.sh >/tmp/livevlm-watchdog.log 2>&1 < /dev/null &
        else
            setsid sh -c 'sleep \(clampedLifetime) && pkill -TERM -x engine' >/dev/null 2>&1 < /dev/null &
        fi
        echo LAUNCHED
        """

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ssh")
        proc.arguments = [
            "-F", "/dev/null",
            "-i", expandedKey,
            "-p", "\(sshPort)",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=10",
            "-o", "LogLevel=ERROR",
            "--",
            "root@\(host)",
            remoteCmd,
        ]
        let errPipe = Pipe()
        let outPipe = Pipe()
        proc.standardError = errPipe
        proc.standardOutput = outPipe

        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
                DispatchQueue.global(qos: .userInitiated).async {
                    do {
                        try proc.run()
                        let deadline = Date().addingTimeInterval(25)
                        while proc.isRunning && Date() < deadline {
                            Thread.sleep(forTimeInterval: 0.05)
                        }
                        if proc.isRunning {
                            proc.terminate()
                            cont.resume(throwing: NSError(
                                domain: "LiveVLM.SSH",
                                code: 124,
                                userInfo: [NSLocalizedDescriptionKey: "SSH engine launch timed out after 25 s."]
                            ))
                            return
                        }
                        if proc.terminationStatus == 0 {
                            cont.resume()
                        } else {
                            let errStr = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                            cont.resume(throwing: NSError(
                                domain: "LiveVLM.SSH",
                                code: Int(proc.terminationStatus),
                                userInfo: [NSLocalizedDescriptionKey: "SSH engine launch failed (code \(proc.terminationStatus)): \(errStr.trimmingCharacters(in: .whitespacesAndNewlines))"]
                            ))
                        }
                    } catch {
                        cont.resume(throwing: error)
                    }
                }
            }
        } onCancel: {
            if proc.isRunning { proc.terminate() }
        }
    }

    func startTunnel(host: String, sshPort: Int, keyPath: String) throws {
        try Self.validateEndpoint(host: host, port: sshPort)
        stop()
        let expandedKey = Self.expandPath(keyPath)
        localEnginePort = try Self.allocateEphemeralLocalPort()
        var healthPort = try Self.allocateEphemeralLocalPort()
        if healthPort == localEnginePort {
            healthPort = try Self.allocateEphemeralLocalPort()
        }
        localHealthPort = healthPort

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/ssh")
        proc.arguments = [
            "-N",
            "-F", "/dev/null",
            "-i", expandedKey,
            "-p", "\(sshPort)",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3",
            "-o", "LogLevel=ERROR",
            "-L", "127.0.0.1:\(localEnginePort):127.0.0.1:7878",
            "-L", "127.0.0.1:\(localHealthPort):127.0.0.1:7879",
            "--",
            "root@\(host)",
        ]
        let errPipe = Pipe()
        proc.standardError = errPipe
        lock.lock()
        tunnelStderrBuf = ""
        lock.unlock()
        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let d = handle.availableData
            if d.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            if let s = String(data: d, encoding: .utf8), let self {
                self.lock.lock()
                if self.tunnelStderrBuf.count < 2048 {
                    self.tunnelStderrBuf += s
                }
                self.lock.unlock()
            }
        }
        try proc.run()
        lock.lock()
        tunnelProcess = proc
        lock.unlock()
    }

    func stop() {
        lock.lock()
        let proc = tunnelProcess
        tunnelProcess = nil
        lock.unlock()
        if let proc, proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(1.0)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.02)
            }
            if proc.isRunning {
                Darwin.kill(proc.processIdentifier, SIGKILL)
            }
        }
    }

    deinit {
        stop()
    }

    private static func allocateEphemeralLocalPort() throws -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw NSError(domain: "LiveVLM.SSH", code: 2, userInfo: [NSLocalizedDescriptionKey: "socket() failed"])
        }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0 // Kernel-assigned free ephemeral port
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            throw NSError(domain: "LiveVLM.SSH", code: 3, userInfo: [NSLocalizedDescriptionKey: "bind(0) failed"])
        }
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameRes = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &len)
            }
        }
        guard nameRes == 0 else {
            throw NSError(domain: "LiveVLM.SSH", code: 4, userInfo: [NSLocalizedDescriptionKey: "getsockname() failed"])
        }
        return Int(UInt16(bigEndian: addr.sin_port))
    }
}
