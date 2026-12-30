import AppKit
import CoreGraphics
import Foundation
import Metal
import simd

/// Renders the LiveVLM 3D Metal particle orb in pure monochrome black & white onto a native macOS
/// squircle icon.
///
/// Usage:
///   swift generate_icon.swift <out_1024_png_path>
///   swift generate_icon.swift --frames <out_dir> <frame_count> <size_px>
struct OrbUniforms {
    var mvp: simd_float4x4
    var modelView: simd_float4x4
    var phase: Float       // 0..2*pi seamless loop phase
    var pointScale: Float
    var baseRadius: Float
    var animated: Float    // 0 = static icon, 1 = seamless animated orb loop
}

struct OrbParticle {
    var pos: SIMD3<Float>
    var seed: Float
    var layer: Float
    var lat: Float
}

func rotY(_ rad: Float) -> simd_float4x4 {
    let c = cos(rad), s = sin(rad)
    return simd_float4x4(columns: (
        SIMD4<Float>(c, 0, -s, 0),
        SIMD4<Float>(0, 1, 0, 0),
        SIMD4<Float>(s, 0, c, 0),
        SIMD4<Float>(0, 0, 0, 1)
    ))
}

func rotX(_ rad: Float) -> simd_float4x4 {
    let c = cos(rad), s = sin(rad)
    return simd_float4x4(columns: (
        SIMD4<Float>(1, 0, 0, 0),
        SIMD4<Float>(0, c, s, 0),
        SIMD4<Float>(0, -s, c, 0),
        SIMD4<Float>(0, 0, 0, 1)
    ))
}

func translate(_ x: Float, _ y: Float, _ z: Float) -> simd_float4x4 {
    simd_float4x4(columns: (
        SIMD4<Float>(1, 0, 0, 0),
        SIMD4<Float>(0, 1, 0, 0),
        SIMD4<Float>(0, 0, 1, 0),
        SIMD4<Float>(x, y, z, 1)
    ))
}

func perspective(fovy: Float, aspect: Float, nearZ: Float, farZ: Float) -> simd_float4x4 {
    let ys = 1.0 / tanf(fovy * 0.5)
    let xs = ys / aspect
    let zs = farZ / (nearZ - farZ)
    return simd_float4x4(columns: (
        SIMD4<Float>(xs, 0, 0, 0),
        SIMD4<Float>(0, ys, 0, 0),
        SIMD4<Float>(0, 0, zs, -1),
        SIMD4<Float>(0, 0, zs * nearZ, 0)
    ))
}

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

struct OrbUniforms {
    float4x4 mvp;
    float4x4 modelView;
    float phase;
    float pointScale;
    float baseRadius;
    float animated;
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
    return snoise(p) * 0.68 + snoise(p * 2.18 + float3(5.2, -3.7, 2.4)) * 0.32;
}

vertex VertexOut orb_vertex(const device OrbParticle *particles [[buffer(0)]],
                            constant OrbUniforms &u [[buffer(1)]],
                            uint vid [[vertex_id]])
{
    OrbParticle pt = particles[vid];
    float3 p = normalize(pt.pos);
    float a = u.phase;

    // Closed circular trajectory in 3D noise space -> mathematically 100% seamless loop!
    float3 flowStatic = float3(1.222, -0.846, 0.987);
    float3 flowAnim   = float3(cos(a) * 0.68 + 0.55, sin(a) * 0.56 - 0.35, sin(a * 2.0) * 0.30 + 0.45);
    float3 flow = mix(flowStatic, flowAnim, u.animated);

    float breathe = u.animated * (0.5 + 0.5 * sin(a * 2.0));
    float ridge = fbm(p * (2.12 + 0.14 * breathe) + flow);
    float detail = snoise(p * 4.4 - flow * 1.45);

    float disp = ridge * (0.118 + 0.036 * breathe) + detail * (0.028 + 0.014 * breathe);
    if (pt.layer > 0.5) {
        disp += 0.036 + (0.068 + 0.032 * breathe) * max(0.0, ridge) * (0.35 + 0.65 * pt.seed);
    }

    // Subtle harmonic vertical wave shimmer during animated loop
    float vertWave = u.animated * sin(p.x * 4.8 + a * 2.0) * cos(p.z * 4.2 - a) * (0.032 + 0.028 * breathe);
    float3 tangent = normalize(cross(float3(0.0, 1.0, 0.001), p));
    float3 displaced = p * (u.baseRadius + disp) + tangent * (detail * 0.032 * u.animated);
    displaced.y = displaced.y * (1.0 + 0.035 * breathe) + vertWave;

    float4 viewPos = u.modelView * float4(displaced, 1.0);
    float4 clipPos = u.mvp * float4(displaced, 1.0);

    float3 viewNormal = normalize((u.modelView * float4(p, 0.0)).xyz);
    float rim = pow(1.0 - clamp(abs(viewNormal.z), 0.0, 1.0), 1.80);
    float frontFacing = smoothstep(-0.72, 0.68, viewNormal.z);
    float ridgeGlow = smoothstep(0.06, 0.60, ridge);

    float alpha;
    if (pt.layer < 0.5) {
        float interior = 0.095 + 0.17 * frontFacing + 0.17 * ridgeGlow * frontFacing;
        alpha = mix(interior, 0.72 + 0.28 * ridgeGlow, rim);
    } else {
        alpha = (0.08 + 0.48 * rim) * (0.48 + 0.52 * ridgeGlow);
    }

    float isSparkle = step(0.985, pt.seed) * smoothstep(-0.1, 0.45, viewNormal.z);
    float sparkleMod = mix(1.0, 0.62 + 0.38 * sin(a * 2.0 + pt.seed * 62.8318), u.animated);
    alpha = clamp(alpha + isSparkle * 0.78 * sparkleMod, 0.0, 1.0);

    float persp = 3.15 / max(1.2, -viewPos.z);
    float baseDot = (pt.layer < 0.5 ? 1.75 : 1.50) + rim * 0.65 + isSparkle * 1.25;

    VertexOut out;
    out.position = clipPos;
    out.pointSize = clamp(baseDot * persp * u.pointScale, 1.2, 22.0);
    out.alpha = alpha;
    out.color = float3(1.0, 1.0, 1.0);
    return out;
}

fragment float4 orb_fragment(VertexOut in [[stage_in]], float2 pointCoord [[point_coord]]) {
    float d = length(pointCoord - float2(0.5)) * 2.0;
    if (d > 1.0) discard_fragment();
    float core = smoothstep(1.0, 0.18, d);
    float a = core * core * in.alpha;
    return float4(in.color, a);
}
"""

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    fatalError("Metal device unavailable")
}

let library = try device.makeLibrary(source: shaderSource, options: nil)
let pDesc = MTLRenderPipelineDescriptor()
pDesc.vertexFunction = library.makeFunction(name: "orb_vertex")!
pDesc.fragmentFunction = library.makeFunction(name: "orb_fragment")!
pDesc.colorAttachments[0].pixelFormat = .rgba8Unorm
let att = pDesc.colorAttachments[0]!
att.isBlendingEnabled = true
att.rgbBlendOperation = .add
att.alphaBlendOperation = .add
att.sourceRGBBlendFactor = .sourceAlpha
att.destinationRGBBlendFactor = .one
att.sourceAlphaBlendFactor = .sourceAlpha
att.destinationAlphaBlendFactor = .oneMinusSourceAlpha
let pipeline = try device.makeRenderPipelineState(descriptor: pDesc)

// Build the exact geodesic + Fibonacci dust sphere
var pts: [OrbParticle] = []
var rng: UInt64 = 0x5157_454E_4F52_4201
func nextFloat() -> Float {
    rng = rng &* 6364136223846793005 &+ 1442695040888963407
    return Float((rng >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
}
let latRings = 118
let eqCols = 236
for r in 1..<latRings {
    let v = Float(r) / Float(latRings)
    let theta = v * Float.pi
    let sinT = sin(theta), cosT = cos(theta)
    let cols = max(6, Int((Float(eqCols) * sinT).rounded()))
    let phiOffset = (r % 2 == 0) ? 0.0 : (Float.pi / Float(cols))
    for c in 0..<cols {
        let phi = (Float(c) / Float(cols)) * (2.0 * Float.pi) + phiOffset
        pts.append(OrbParticle(pos: SIMD3<Float>(sinT * cos(phi), cosT, sinT * sin(phi)), seed: nextFloat(), layer: 0.0, lat: cosT))
    }
}
let dustCount = 4600
let goldenAngle = Float.pi * (3.0 - sqrt(5.0))
for i in 0..<dustCount {
    let y = 1.0 - (Float(i) / Float(dustCount - 1)) * 2.0
    let rad = sqrt(max(0.0, 1.0 - y * y))
    let phi = goldenAngle * Float(i)
    pts.append(OrbParticle(pos: SIMD3<Float>(cos(phi) * rad, y, sin(phi) * rad), seed: nextFloat(), layer: 1.0, lat: y))
}
let pBuf = device.makeBuffer(bytes: pts, length: pts.count * MemoryLayout<OrbParticle>.stride, options: .storageModeShared)!
let colorSpace = CGColorSpaceCreateDeviceRGB()

func renderFrame(canvasSize: Int, phase: Float, animated: Bool, yaw: Float, pitch: Float, outPath: String, withShadow: Bool) throws {
    let texDesc = MTLTextureDescriptor.texture2DDescriptor(
        pixelFormat: .rgba8Unorm,
        width: canvasSize,
        height: canvasSize,
        mipmapped: false
    )
    texDesc.usage = [.renderTarget, .shaderRead]
    texDesc.storageMode = .shared
    let texture = device.makeTexture(descriptor: texDesc)!

    let modelView = translate(0, 0, -3.15) * rotX(pitch) * rotY(yaw)
    let mvp = perspective(fovy: 0.78, aspect: 1.0, nearZ: 0.1, farZ: 20.0) * modelView
    let scaleRatio = Float(canvasSize) / 1024.0
    var uniforms = OrbUniforms(
        mvp: mvp,
        modelView: modelView,
        phase: phase,
        pointScale: max(1.15, 2.55 * scaleRatio),
        baseRadius: animated ? 0.87 : 0.84,
        animated: animated ? 1.0 : 0.0
    )

    let rpd = MTLRenderPassDescriptor()
    rpd.colorAttachments[0].texture = texture
    rpd.colorAttachments[0].loadAction = .clear
    rpd.colorAttachments[0].storeAction = .store
    rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeRenderCommandEncoder(descriptor: rpd)!
    enc.setRenderPipelineState(pipeline)
    enc.setVertexBuffer(pBuf, offset: 0, index: 0)
    enc.setVertexBytes(&uniforms, length: MemoryLayout<OrbUniforms>.stride, index: 1)
    enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: pts.count)
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()

    var orbPixels = [UInt8](repeating: 0, count: canvasSize * canvasSize * 4)
    texture.getBytes(&orbPixels, bytesPerRow: canvasSize * 4, from: MTLRegionMake2D(0, 0, canvasSize, canvasSize), mipmapLevel: 0)

    let orbProvider = CGDataProvider(data: Data(orbPixels) as CFData)!
    let orbCG = CGImage(
        width: canvasSize,
        height: canvasSize,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: canvasSize * 4,
        space: colorSpace,
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
        provider: orbProvider,
        decode: nil,
        shouldInterpolate: true,
        intent: .defaultIntent
    )!

    let ctx = CGContext(
        data: nil,
        width: canvasSize,
        height: canvasSize,
        bitsPerComponent: 8,
        bytesPerRow: canvasSize * 4,
        space: colorSpace,
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
    )!
    let s = CGFloat(canvasSize)
    ctx.clear(CGRect(x: 0, y: 0, width: s, height: s))

    let margin: CGFloat = withShadow ? (s * (100.0 / 1024.0)) : (s * 0.03)
    let boxSize = s - margin * 2.0
    let cornerR = boxSize * (185.0 / 824.0)
    let iconRect = CGRect(x: margin, y: margin, width: boxSize, height: boxSize)
    let squircle = CGPath(roundedRect: iconRect, cornerWidth: cornerR, cornerHeight: cornerR, transform: nil)

    if withShadow {
        ctx.saveGState()
        ctx.setShadow(
            offset: CGSize(width: 0, height: -s * (18.0 / 1024.0)),
            blur: s * (36.0 / 1024.0),
            color: CGColor(red: 0, green: 0, blue: 0, alpha: 0.45)
        )
        ctx.setFillColor(CGColor(red: 0.03, green: 0.03, blue: 0.03, alpha: 1.0))
        ctx.addPath(squircle)
        ctx.fillPath()
        ctx.restoreGState()
    }

    ctx.saveGState()
    ctx.addPath(squircle)
    ctx.clip()

    let bgColors = [
        CGColor(red: 0.09, green: 0.09, blue: 0.09, alpha: 1.0),
        CGColor(red: 0.03, green: 0.03, blue: 0.03, alpha: 1.0),
        CGColor(red: 0.005, green: 0.005, blue: 0.005, alpha: 1.0),
    ] as CFArray
    let bgGrad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 0.58, 1.0])!
    ctx.drawRadialGradient(
        bgGrad,
        startCenter: CGPoint(x: s * 0.5, y: s * 0.53),
        startRadius: s * 0.02,
        endCenter: CGPoint(x: s * 0.5, y: s * 0.5),
        endRadius: boxSize * 0.68,
        options: [.drawsBeforeStartLocation, .drawsAfterEndLocation]
    )

    let orbPad = boxSize * 0.045
    let orbDrawRect = iconRect.insetBy(dx: orbPad, dy: orbPad)
    ctx.draw(orbCG, in: orbDrawRect)

    ctx.setStrokeColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.14))
    let lineW = max(1.5, s * (3.0 / 1024.0))
    ctx.setLineWidth(lineW)
    let rimRect = iconRect.insetBy(dx: lineW * 0.5, dy: lineW * 0.5)
    let rimPath = CGPath(roundedRect: rimRect, cornerWidth: cornerR - lineW * 0.5, cornerHeight: cornerR - lineW * 0.5, transform: nil)
    ctx.addPath(rimPath)
    ctx.strokePath()
    ctx.restoreGState()

    let finalCG = ctx.makeImage()!
    let rep = NSBitmapImageRep(cgImage: finalCG)
    let pngData = rep.representation(using: .png, properties: [:])!
    try pngData.write(to: URL(fileURLWithPath: outPath))
}

if CommandLine.arguments.count >= 5 && CommandLine.arguments[1] == "--frames" {
    let outDir = CommandLine.arguments[2]
    let count = max(1, Int(CommandLine.arguments[3]) ?? 60)
    let size = max(64, Int(CommandLine.arguments[4]) ?? 440)
    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    for i in 0..<count {
        let frac = Float(i) / Float(count)
        let phase = frac * 2.0 * Float.pi
        let yaw = 1.25 + phase * 0.5 * 2.0 // full 2*pi 360-degree seamless rotation
        let pitch = 0.16 + 0.14 * sin(phase)
        let path = String(format: "%@/frame_%04d.png", outDir, i)
        try renderFrame(canvasSize: size, phase: phase, animated: true, yaw: yaw, pitch: pitch, outPath: path, withShadow: false)
    }
    print("Rendered \(count) animated orb frames (\(size)x\(size)) to \(outDir)")
} else if CommandLine.arguments.count >= 2 {
    let outPngPath = CommandLine.arguments[1]
    try renderFrame(canvasSize: 1024, phase: 2.35, animated: false, yaw: 1.25, pitch: 0.18, outPath: outPngPath, withShadow: true)
    print("Rendered icon PNG: \(outPngPath)")
} else {
    fputs("Usage:\n  generate_icon.swift <out_1024_png_path>\n  generate_icon.swift --frames <out_dir> <frame_count> <size_px>\n", stderr)
    exit(2)
}
