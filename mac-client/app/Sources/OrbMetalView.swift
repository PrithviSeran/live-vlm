import AppKit
import Metal
import MetalKit
import simd

/// Uniforms uploaded to the Metal 3D particle orb shaders every frame (120 Hz on ProMotion).
struct OrbUniforms {
    var mvp: simd_float4x4
    var modelView: simd_float4x4
    var time: Float
    var alive: Float          // 0 = calm monochrome idle, 1 = active living 3D motion
    var voiceLow: Float       // 0..1 model speaker bass / vertical swell
    var voiceMid: Float       // 0..1 model speaker mid / syllable vertical wave
    var voiceHigh: Float      // 0..1 model speaker high / rim sparkle
    var userVoice: Float      // 0..1 live user microphone speaking energy
    var thinking: Float       // 0..1 thinking orbital spiral + pole-to-pole wave band
    var waking: Float         // 0..1 waking convergence pulse
    var modelSpeakWeight: Float // 0..1 smooth color blend for model speaking (warm ivory-gold)
    var userSpeakWeight: Float  // 0..1 smooth color blend for user speaking (cool glacier-cyan)
    var pausedWeight: Float     // 0..1 smooth color blend for emergency-paused (muted vermilion)
    var pointScale: Float       // backingScaleFactor * size factor
    var baseRadius: Float
    var miniMode: Float         // 1.0 in 22x22 header icon (bolder distinct particles/ridges), 0.0 on stage
    var invertDarkInk: Float    // 1.0 on light macOS menu bar so monochrome orb stays crisp dark ink
    var _pad2: Float
}

/// Per-particle immutable attributes stored once in GPU shared memory.
struct OrbParticle {
    var pos: SIMD3<Float>     // unit sphere base coordinate (16-byte aligned in Swift & Metal)
    var seed: Float           // 0..1 deterministic hash
    var layer: Float          // 0 = primary geodesic lattice, 1 = outer gossamer dust halo
    var lat: Float            // -1..1 latitude for vertical vocal waves & thinking scan band
}

/// Native Apple Silicon Metal (`MTKView`) 3D monochrome-to-luminous particle-cloud orb.
/// - Idle: serene stippled silver-white particle sphere
/// - Listening (Alive): fluid 3D rotation + gentle simplex ridge motion
/// - User Speaking: cool glacier-blue resonance driven by live microphone input
/// - Model Speaking: warm ivory-gold vertical wave motion driven by live 24 kHz TTS voice bands
/// - Thinking: converging counter-rotating spiral + travelling pole-to-pole lavender-silver wave band
/// - Paused: calm dimmed crimson state
final class OrbMetalView: MTKView, MTKViewDelegate {
    enum VisualState: Equatable {
        case idle
        case waking
        case listening
        case userSpeaking
        case thinking
        case modelSpeaking
        case paused
    }

    var visualState: VisualState = .idle
    var targetVoiceLow: Float = 0.0
    var targetVoiceMid: Float = 0.0
    var targetVoiceHigh: Float = 0.0
    var targetUserVoice: Float = 0.0
    var userYaw: Float = 0.0
    var userPitch: Float = 0.0

    // Smoothly interpolated animation envelopes (silky transitions, zero jank)
    private var smoothAlive: Float = 0.0
    private var smoothThinking: Float = 0.0
    private var smoothWaking: Float = 0.0
    private var smoothModelSpeak: Float = 0.0
    private var smoothUserSpeak: Float = 0.0
    private var smoothPaused: Float = 0.0
    private var smoothLow: Float = 0.0
    private var smoothMid: Float = 0.0
    private var smoothHigh: Float = 0.0
    private var smoothUserV: Float = 0.0
    private var simTime: Float = 0.0
    private var lastFrameTime: CFTimeInterval = CACurrentMediaTime()

    private var commandQueue: MTLCommandQueue!
    private var pipelineState: MTLRenderPipelineState!
    private var darkInkPipelineState: MTLRenderPipelineState!
    private var particleBuffer: MTLBuffer!
    private var particleCount: Int = 0
    private let isMiniHeader: Bool
    private let driveInBackground: Bool
    private var driveTimer: Timer?

    init(frame: NSRect, isMiniHeader: Bool = false, driveInBackground: Bool = false) {
        self.isMiniHeader = isMiniHeader
        self.driveInBackground = isMiniHeader || driveInBackground
        let dev = MTLCreateSystemDefaultDevice()
        super.init(frame: frame, device: dev)
        commonInit()
    }

    required init(coder: NSCoder) {
        self.isMiniHeader = false
        self.driveInBackground = false
        super.init(coder: coder)
        self.device = MTLCreateSystemDefaultDevice()
        commonInit()
    }

    // Pass mouse clicks through to parent button/container when embedded in NSStatusItem or floating overlay.
    override func hitTest(_ point: NSPoint) -> NSView? {
        return (isMiniHeader || driveInBackground) ? nil : super.hitTest(point)
    }

    /// Starts or pauses GPU rendering cleanly (0% GPU/CPU while a floating overlay is hidden).
    func setRenderingActive(_ active: Bool) {
        if active {
            lastFrameTime = CACurrentMediaTime()
        }
        if driveInBackground {
            isPaused = true
            if active {
                if driveTimer == nil {
                    let timer = Timer(timeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
                        self?.draw()
                    }
                    RunLoop.main.add(timer, forMode: .common)
                    driveTimer = timer
                }
            } else {
                driveTimer?.invalidate()
                driveTimer = nil
            }
        } else {
            isPaused = !active
        }
    }

    private func commonInit() {
        guard let dev = device else { return }
        wantsLayer = true
        layer?.isOpaque = false
        layer?.backgroundColor = NSColor.clear.cgColor

        colorPixelFormat = .bgra8Unorm
        clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        framebufferOnly = true
        preferredFramesPerSecond = driveInBackground ? 60 : 120
        enableSetNeedsDisplay = false
        delegate = self

        commandQueue = dev.makeCommandQueue()
        buildPipeline(device: dev)
        buildParticles(device: dev)

        // NSStatusBarButton & always-on-top accessory overlays can have MTKView's CVDisplayLink
        // throttled when another app is frontmost; drive 60 FPS explicitly on `.common` RunLoop mode.
        setRenderingActive(true)
    }

    deinit {
        driveTimer?.invalidate()
    }

    private func buildPipeline(device: MTLDevice) {
        do {
            let library = try device.makeLibrary(source: Self.metalShaderSource, options: nil)
            guard let vfn = library.makeFunction(name: "orb_vertex"),
                  let ffn = library.makeFunction(name: "orb_fragment") else {
                fatalError("Missing orb_vertex / orb_fragment shader functions")
            }
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vfn
            desc.fragmentFunction = ffn
            desc.colorAttachments[0].pixelFormat = colorPixelFormat
            let att = desc.colorAttachments[0]!
            att.isBlendingEnabled = true
            att.rgbBlendOperation = .add
            att.alphaBlendOperation = .add
            att.sourceRGBBlendFactor = .sourceAlpha
            att.destinationRGBBlendFactor = .one
            att.sourceAlphaBlendFactor = .sourceAlpha
            att.destinationAlphaBlendFactor = .oneMinusSourceAlpha

            pipelineState = try device.makeRenderPipelineState(descriptor: desc)

            // Standard alpha-blend pipeline for crisp dark-ink particles on a light macOS menu bar
            let darkDesc = MTLRenderPipelineDescriptor()
            darkDesc.vertexFunction = vfn
            darkDesc.fragmentFunction = ffn
            darkDesc.colorAttachments[0].pixelFormat = colorPixelFormat
            let dAtt = darkDesc.colorAttachments[0]!
            dAtt.isBlendingEnabled = true
            dAtt.rgbBlendOperation = .add
            dAtt.alphaBlendOperation = .add
            dAtt.sourceRGBBlendFactor = .sourceAlpha
            dAtt.destinationRGBBlendFactor = .oneMinusSourceAlpha
            dAtt.sourceAlphaBlendFactor = .sourceAlpha
            dAtt.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            darkInkPipelineState = try device.makeRenderPipelineState(descriptor: darkDesc)
        } catch {
            fputs("[OrbMetalView] Metal shader compile error: \(error)\n", stderr)
        }
    }

    private func buildParticles(device: MTLDevice) {
        var pts: [OrbParticle] = []

        var rng: UInt64 = 0x5157_454E_4F52_4201
        func nextFloat() -> Float {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Float((rng >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        }

        // Layer 0: Structured equal-spacing latitude/longitude lattice.
        // Mini header uses ~140 crisp distinct dots so 3D rotation & wave ridges read clearly at 22x22 pt
        // instead of saturating into a uniform ring.
        let latRings = isMiniHeader ? 12 : 112
        let eqCols = isMiniHeader ? 22 : 224
        pts.reserveCapacity(latRings * eqCols)

        for r in 1..<latRings {
            let v = Float(r) / Float(latRings)
            let theta = v * Float.pi
            let sinT = sin(theta)
            let cosT = cos(theta)
            let cols = max(6, Int((Float(eqCols) * sinT).rounded()))
            let phiOffset = (r % 2 == 0) ? 0.0 : (Float.pi / Float(cols))
            for c in 0..<cols {
                let phi = (Float(c) / Float(cols)) * (2.0 * Float.pi) + phiOffset
                let x = sinT * cos(phi)
                let y = cosT
                let z = sinT * sin(phi)
                pts.append(OrbParticle(pos: SIMD3<Float>(x, y, z), seed: nextFloat(), layer: 0.0, lat: y))
            }
        }

        // Layer 1: Outer gossamer dust wisps (Fibonacci sphere)
        let dustCount = isMiniHeader ? 55 : 4200
        let goldenAngle = Float.pi * (3.0 - sqrt(5.0))
        for i in 0..<dustCount {
            let y = 1.0 - (Float(i) / Float(max(1, dustCount - 1))) * 2.0
            let rad = sqrt(max(0.0, 1.0 - y * y))
            let phi = goldenAngle * Float(i)
            let x = cos(phi) * rad
            let z = sin(phi) * rad
            pts.append(OrbParticle(pos: SIMD3<Float>(x, y, z), seed: nextFloat(), layer: 1.0, lat: y))
        }

        particleCount = pts.count
        particleBuffer = device.makeBuffer(
            bytes: pts,
            length: pts.count * MemoryLayout<OrbParticle>.stride,
            options: .storageModeShared
        )
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let pipelineState,
              let particleBuffer,
              let rpd = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let cmdBuf = commandQueue.makeCommandBuffer(),
              let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }

        let now = CACurrentMediaTime()
        let dt = Float(min(0.05, max(0.001, now - lastFrameTime)))
        lastFrameTime = now

        // Target weights per state
        var gAlive: Float = 0
        var gThink: Float = 0
        var gWake: Float = 0
        var gModel: Float = 0
        var gUser: Float = 0
        var gPause: Float = 0

        switch visualState {
        case .idle:
            break
        case .waking:
            gAlive = 0.65
            gWake = 1.0
        case .listening:
            gAlive = 1.0
        case .userSpeaking:
            gAlive = 1.0
            gUser = 1.0
        case .thinking:
            gAlive = 1.0
            gThink = 1.0
        case .modelSpeaking:
            gAlive = 1.0
            gModel = 1.0
        case .paused:
            gPause = 1.0
        }

        // Smooth exponential envelopes for color & physics (zero harsh cuts)
        let stateAlpha = 1.0 - exp(-dt * 4.5)
        smoothAlive += (gAlive - smoothAlive) * stateAlpha
        smoothThinking += (gThink - smoothThinking) * stateAlpha
        smoothWaking += (gWake - smoothWaking) * stateAlpha
        smoothModelSpeak += (gModel - smoothModelSpeak) * (1.0 - exp(-dt * 6.5))
        smoothUserSpeak += (gUser - smoothUserSpeak) * (1.0 - exp(-dt * 7.5))
        smoothPaused += (gPause - smoothPaused) * stateAlpha

        let attack = 1.0 - exp(-dt * 30.0)
        let release = 1.0 - exp(-dt * 8.0)
        smoothLow += (targetVoiceLow - smoothLow) * (targetVoiceLow > smoothLow ? attack : release)
        smoothMid += (targetVoiceMid - smoothMid) * (targetVoiceMid > smoothMid ? attack : release)
        smoothHigh += (targetVoiceHigh - smoothHigh) * (targetVoiceHigh > smoothHigh ? attack : release)
        smoothUserV += (targetUserVoice - smoothUserV) * (targetUserVoice > smoothUserV ? attack : release)

        // Advance simulation clock smoothly — subtle living drift in header even at rest,
        // accelerating fluidly when active, thinking, or speaking.
        let idleRate: Float = isMiniHeader ? 0.34 : 0.14
        let timeRate: Float = idleRate + smoothAlive * 0.56 + smoothMid * 0.58 + smoothUserV * 0.45 + smoothThinking * 0.68
        simTime += dt * timeRate

        let w = Float(max(1, view.drawableSize.width))
        let h = Float(max(1, view.drawableSize.height))
        let aspect = w / h

        let autoYaw = simTime * (isMiniHeader ? (0.48 + 0.32 * smoothAlive) : (0.26 + 0.18 * smoothAlive + 0.35 * smoothThinking)) + userYaw
        let autoPitch = sin(simTime * 0.42) * (isMiniHeader ? 0.24 : 0.14) + userPitch

        let rotY = matrix4x4RotationY(autoYaw)
        let rotX = matrix4x4RotationX(autoPitch)
        let translate = matrix4x4Translation(0, 0, -3.15)
        let modelView = translate * rotX * rotY
        let proj = matrix4x4Perspective(fovyRadians: 0.78, aspect: aspect, nearZ: 0.1, farZ: 20.0)
        let mvp = proj * modelView

        let scale = Float(window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0)
        let sizeFactor: Float = isMiniHeader ? 0.78 : (Float(min(view.bounds.width, view.bounds.height)) / 260.0)
        let isLightMenuBar = isMiniHeader && (effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .aqua)

        var uniforms = OrbUniforms(
            mvp: mvp,
            modelView: modelView,
            time: simTime,
            alive: smoothAlive,
            voiceLow: smoothLow,
            voiceMid: smoothMid,
            voiceHigh: smoothHigh,
            userVoice: smoothUserV,
            thinking: smoothThinking,
            waking: smoothWaking,
            modelSpeakWeight: smoothModelSpeak,
            userSpeakWeight: smoothUserSpeak,
            pausedWeight: smoothPaused,
            pointScale: scale * max(0.45, sizeFactor),
            baseRadius: isMiniHeader ? 0.86 : 0.90,
            miniMode: isMiniHeader ? 1.0 : 0.0,
            invertDarkInk: isLightMenuBar ? 1.0 : 0.0,
            _pad2: 0
        )

        let activePipe = (isLightMenuBar && darkInkPipelineState != nil) ? darkInkPipelineState! : pipelineState
        enc.setRenderPipelineState(activePipe)
        enc.setVertexBuffer(particleBuffer, offset: 0, index: 0)
        enc.setVertexBytes(&uniforms, length: MemoryLayout<OrbUniforms>.stride, index: 1)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<OrbUniforms>.stride, index: 1)
        enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: particleCount)
        enc.endEncoding()

        cmdBuf.present(drawable)
        cmdBuf.commit()
    }

    // MARK: - 4x4 Math Helpers

    private func matrix4x4RotationY(_ rad: Float) -> simd_float4x4 {
        let c = cos(rad), s = sin(rad)
        return simd_float4x4(columns: (
            SIMD4<Float>(c, 0, -s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(s, 0, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    private func matrix4x4RotationX(_ rad: Float) -> simd_float4x4 {
        let c = cos(rad), s = sin(rad)
        return simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, c, s, 0),
            SIMD4<Float>(0, -s, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    private func matrix4x4Translation(_ x: Float, _ y: Float, _ z: Float) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(x, y, z, 1)
        ))
    }

    private func matrix4x4Perspective(fovyRadians: Float, aspect: Float, nearZ: Float, farZ: Float) -> simd_float4x4 {
        let ys = 1.0 / tanf(fovyRadians * 0.5)
        let xs = ys / aspect
        let zs = farZ / (nearZ - farZ)
        return simd_float4x4(columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zs * nearZ, 0)
        ))
    }

    // MARK: - Metal Shading Language (3D Simplex + Thinking Spiral + Dual-Speaker Color/Wave Physics)

    private static let metalShaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct OrbUniforms {
        float4x4 mvp;
        float4x4 modelView;
        float time;
        float alive;
        float voiceLow;
        float voiceMid;
        float voiceHigh;
        float userVoice;
        float thinking;
        float waking;
        float modelSpeakWeight;
        float userSpeakWeight;
        float pausedWeight;
        float pointScale;
        float baseRadius;
        float miniMode;
        float invertDarkInk;
        float _pad2;
    };

    struct OrbParticle {
        float3 pos;
        float seed;
        float layer;
        float lat;
    };

    struct VertexOut {
        float4 position [[position]];
        float pointSize [[point_size]];
        float alpha;
        float3 color;
    };

    float4 permute(float4 x) { return fmod(((x * 34.0) + 1.0) * x, 289.0); }
    float4 taylorInvSqrt(float4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

    float snoise(float3 v) {
        const float2 C = float2(1.0 / 6.0, 1.0 / 3.0);
        const float4 D = float4(0.0, 0.5, 1.0, 2.0);

        float3 i  = floor(v + dot(v, C.yyy));
        float3 x0 = v - i + dot(i, C.xxx);

        float3 g = step(x0.yzx, x0.xyz);
        float3 l = 1.0 - g;
        float3 i1 = min(g.xyz, l.zxy);
        float3 i2 = max(g.xyz, l.zxy);

        float3 x1 = x0 - i1 + C.xxx;
        float3 x2 = x0 - i2 + C.yyy;
        float3 x3 = x0 - D.yyy;

        i = fmod(i, 289.0);
        float4 p = permute(permute(permute(
                    i.z + float4(0.0, i1.z, i2.z, 1.0))
                  + i.y + float4(0.0, i1.y, i2.y, 1.0))
                  + i.x + float4(0.0, i1.x, i2.x, 1.0));

        float n_ = 1.0 / 7.0;
        float3 ns = n_ * D.wyz - D.xzx;

        float4 j = p - 49.0 * floor(p * ns.z * ns.z);

        float4 x_ = floor(j * ns.z);
        float4 y_ = floor(j - 7.0 * x_);

        float4 x = x_ * ns.x + ns.yyyy;
        float4 y = y_ * ns.x + ns.yyyy;
        float4 h = 1.0 - abs(x) - abs(y);

        float4 b0 = float4(x.xy, y.xy);
        float4 b1 = float4(x.zw, y.zw);

        float4 s0 = floor(b0) * 2.0 + 1.0;
        float4 s1 = floor(b1) * 2.0 + 1.0;
        float4 sh = -step(h, float4(0.0));

        float4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
        float4 a1 = b1.xzyw + s1.xzyw * sh.zzww;

        float3 p0 = float3(a0.xy, h.x);
        float3 p1 = float3(a0.zw, h.y);
        float3 p2 = float3(a1.xy, h.z);
        float3 p3 = float3(a1.zw, h.w);

        float4 norm = taylorInvSqrt(float4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
        p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;

        float4 m = max(0.6 - float4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
        m = m * m;
        return 42.0 * dot(m * m, float4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
    }

    float fbm(float3 p) {
        float n1 = snoise(p);
        float n2 = snoise(p * 2.18 + float3(5.2, -3.7, 2.4));
        return n1 * 0.68 + n2 * 0.32;
    }

    vertex VertexOut orb_vertex(const device OrbParticle *particles [[buffer(0)]],
                                constant OrbUniforms &u [[buffer(1)]],
                                uint vid [[vertex_id]])
    {
        OrbParticle pt = particles[vid];
        float3 p = normalize(pt.pos);
        float t = u.time;

        // 1. Thinking mode: counter-rotating hemispheric spiral twist + travelling latitude cognition wave!
        if (u.thinking > 0.001) {
            float twistAngle = u.thinking * (p.y * 0.85 * sin(t * 1.4) + sin(t * 2.2 + p.y * 3.2) * 0.28);
            float ct = cos(twistAngle), st = sin(twistAngle);
            p = float3(p.x * ct - p.z * st, p.y, p.x * st + p.z * ct);
        }

        // Travelling luminous cognition band sweeping pole-to-pole while thinking
        float scanPos = sin(t * 2.1);
        float thinkBand = exp(-pow((p.y - scanPos) * 3.4, 2.0)) * u.thinking;

        // 2. Multi-octave 3D simplex topographic ridges
        float3 flow = float3(t * 0.52, -t * 0.36, t * 0.42);
        float ridge = fbm(p * (2.05 + 0.35 * u.voiceHigh + 0.45 * u.thinking) + flow);
        float detail = snoise(p * 4.4 - flow * 1.45);

        float modelEnergy = clamp(u.voiceLow * 0.55 + u.voiceMid * 0.78 + u.voiceHigh * 0.35, 0.0, 1.35);
        float userEnergy  = clamp(u.userVoice, 0.0, 1.2);
        float totalVoice  = max(modelEnergy, userEnergy);

        // Radius contracts slightly & breathes rhythmically when thinking/waking, expands organically on voice.
        // Mini header gets slightly bolder organic ridges so 3D motion reads unmistakably at 22x22 pt.
        float miniBoost = 1.0 + 0.65 * u.miniMode;
        float thinkRadiusOffset = -0.055 * u.thinking + 0.048 * thinkBand
                                + 0.045 * sin(t * 3.2) * u.waking;
        float baseAmp = (0.076 + 0.044 * u.alive + 0.088 * u.voiceLow + 0.068 * u.voiceMid + 0.075 * userEnergy) * miniBoost;
        float disp = ridge * baseAmp + detail * (0.020 + 0.045 * u.voiceHigh + 0.038 * userEnergy) * miniBoost + thinkRadiusOffset;

        if (pt.layer > 0.5) {
            float dustLift = 0.030 + 0.055 * max(0.0, ridge)
                           + (0.095 * u.voiceHigh + 0.070 * userEnergy + 0.065 * thinkBand) * (0.3 + 0.7 * pt.seed);
            disp += dustLift;
        }

        // 3. Voice-synced vertical particle motion:
        //    - Model speaking: harmonic vertical waves rising & falling in cadence with voice bands
        //    - User speaking: crisp symmetric vertical ripples pulsing with live microphone energy
        float horizWave = sin(p.x * 5.2 + t * 5.6) * cos(p.z * 4.4 - t * 4.3);
        float modelVertical = horizWave * (0.15 * u.voiceMid + 0.08 * u.voiceHigh)
                            + sin(p.y * 6.5 - t * 7.2) * (0.065 * u.voiceMid);
        float userVertical  = sin(p.y * 7.5 + t * 6.0) * (0.085 * userEnergy)
                            + horizWave * (0.095 * userEnergy);
        float yStretch = 1.0 + u.voiceLow * 0.13 + u.voiceMid * 0.07 + userEnergy * 0.09;

        // Tangential swirl along the sphere surface
        float swirlAmt = 0.026 * u.alive + 0.085 * u.thinking + 0.045 * totalVoice;
        float3 tangent = normalize(cross(float3(0.0, 1.0, 0.001), p));
        float3 displaced = p * (u.baseRadius + disp) + tangent * (detail * swirlAmt);
        displaced.y = displaced.y * yStretch + modelVertical + userVertical;

        // 4. Project to screen
        float4 viewPos = u.modelView * float4(displaced, 1.0);
        float4 clipPos = u.mvp * float4(displaced, 1.0);

        // 5. Fresnel rim luminescence + front/back depth shading
        float3 viewNormal = normalize((u.modelView * float4(p, 0.0)).xyz);
        float rim = pow(1.0 - clamp(abs(viewNormal.z), 0.0, 1.0), 1.85);
        float frontFacing = smoothstep(-0.75, 0.65, viewNormal.z);
        float ridgeGlow = smoothstep(0.08, 0.62, ridge);

        float alpha;
        if (pt.layer < 0.5) {
            float interior = 0.075 + 0.14 * frontFacing + 0.14 * ridgeGlow * frontFacing + 0.24 * thinkBand;
            alpha = mix(interior, 0.64 + 0.28 * ridgeGlow + 0.20 * thinkBand, rim);
            alpha *= (0.86 + 0.30 * totalVoice);
        } else {
            alpha = (0.06 + 0.42 * rim) * (0.45 + 0.55 * ridgeGlow + 0.45 * thinkBand)
                  * (0.75 + 0.45 * max(u.voiceHigh, userEnergy));
        }

        float isSparkle = step(0.986, pt.seed) * smoothstep(-0.1, 0.4, viewNormal.z);
        float sparklePulse = 0.65 + 0.35 * sin(t * 3.8 + pt.seed * 62.83);
        alpha = clamp(alpha + isSparkle * 0.72 * sparklePulse, 0.0, 1.0);

        // 6. Refined state-driven color palette (adapts automatically to light vs dark macOS menu bar)
        float3 colIdle  = mix(float3(0.93, 0.95, 0.98), float3(0.08, 0.09, 0.11), u.invertDarkInk);
        float3 colModel = mix(float3(1.00, 0.89, 0.72), float3(1.00, 0.74, 0.38), rim);
        float3 colUser  = mix(float3(0.76, 0.93, 1.00), float3(0.42, 0.80, 1.00), rim);
        float3 colThink = mix(float3(0.86, 0.82, 1.00), float3(0.72, 0.60, 1.00), clamp(rim + thinkBand * 0.6, 0.0, 1.0));
        float3 colPause = float3(0.92, 0.36, 0.32);

        if (u.invertDarkInk > 0.5) {
            colModel = float3(0.76, 0.45, 0.08);
            colUser  = float3(0.06, 0.46, 0.76);
            colThink = float3(0.44, 0.30, 0.78);
            colPause = float3(0.78, 0.18, 0.15);
        }

        float3 col = colIdle;
        col = mix(col, colThink, clamp(u.thinking * (0.65 + 0.35 * thinkBand), 0.0, 1.0));
        col = mix(col, colModel, clamp(u.modelSpeakWeight * (0.65 + 0.35 * modelEnergy), 0.0, 1.0));
        col = mix(col, colUser,  clamp(u.userSpeakWeight  * (0.70 + 0.30 * userEnergy),  0.0, 1.0));
        col = mix(col, colPause, clamp(u.pausedWeight * 0.85, 0.0, 1.0));
        // Keep pinpoint sparkle nodes crisp
        float3 sparkleCol = mix(float3(1.0, 1.0, 1.0), float3(0.02, 0.02, 0.04), u.invertDarkInk);
        col = mix(col, sparkleCol, isSparkle * 0.7);

        float persp = 3.15 / max(1.2, -viewPos.z);
        float baseDot = (pt.layer < 0.5 ? (1.55 + 0.40 * u.miniMode) : (1.35 + 0.25 * u.miniMode))
                      + rim * 0.55 + isSparkle * 1.1 + totalVoice * 0.35 + thinkBand * 0.35;

        VertexOut out;
        out.position = clipPos;
        out.pointSize = clamp(baseDot * persp * u.pointScale, 1.0, 7.5);
        out.alpha = alpha;
        out.color = col;
        return out;
    }

    fragment float4 orb_fragment(VertexOut in [[stage_in]],
                                 float2 pointCoord [[point_coord]])
    {
        float2 d = pointCoord * 2.0 - 1.0;
        float r2 = dot(d, d);
        if (r2 > 1.0) { discard_fragment(); }

        float disc = smoothstep(1.0, 0.22, sqrt(r2));
        return float4(in.color, in.alpha * disc);
    }
    """
}
