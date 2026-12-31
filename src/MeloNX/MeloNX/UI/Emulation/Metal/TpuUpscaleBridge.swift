//
//  TpuUpscaleBridge.swift
//  MeloSX
//
//  Google TPU-inspired spatial upscale & sharpening offload engine for iOS 15+ (Apple A12–A18).
//  Offloads frame upscaling + edge sharpening off a saturated mobile GPU onto idle NCE CPU
//  NEON/AMX systolic tile workers (Accelerate vImage) with a double-buffered .shared ring,
//  or runs an FP16 MPSImageLanczosScale + MPSImageConvolution sharpening pass when selected.
//

import Accelerate
import Foundation
import Metal
import MetalPerformanceShaders
import QuartzCore

private struct TpuUpscaleInteropRequest {
    var device: UnsafeMutableRawPointer?
    var commandQueue: UnsafeMutableRawPointer?
    var inputTexture: UnsafeMutableRawPointer?
    var destinationTexture: UnsafeMutableRawPointer?
    var inputWidth: Int32
    var inputHeight: Int32
    var outputWidth: Int32
    var outputHeight: Int32
    var destinationX: Int32
    var destinationY: Int32
    var backendMode: Int32
    var sharpenStrength: Float
    var result: Int32
}

nonisolated struct TpuTelemetrySnapshot: Sendable {
    let activeBackendName: String
    let inputWidth: Int
    let inputHeight: Int
    let outputWidth: Int
    let outputHeight: Int
    let lastOffloadMs: Double
    let averageOffloadMs: Double
    let framesOffloaded: UInt64
}

nonisolated private final class TpuUpscalePipelineState: @unchecked Sendable {
    private struct ConfigKey: Equatable {
        let deviceRegistryID: UInt64
        let inputWidth: Int
        let inputHeight: Int
        let outputWidth: Int
        let outputHeight: Int
        let inputFormat: UInt
        let outputFormat: UInt
        let useCpuSystolic: Bool
    }

    private let key: ConfigKey
    private let inputRowBytes: Int
    private let outputRowBytes: Int

    // TPU Ping-Pong double-buffered shared activation slabs (zero GPU shader execution).
    private let sharedInputs: [any MTLTexture]
    private let sharedOutputs: [any MTLTexture]
    private var ringIndex: Int = 0
    private var scratchSharpenBuffer: UnsafeMutableRawPointer?
    private let scratchByteCount: Int

    // Optional MPS FP16 hybrid scaler + 3x3 edge-sharpening convolution.
    private let mpsLanczos: MPSImageLanczosScale?
    private let mpsIntermediate: (any MTLTexture)?
    private let mpsOutput: (any MTLTexture)?
    private var mpsSharpen: MPSImageConvolution?
    private var lastSharpenStrength: Float = -1.0

    var activeBackendName: String {
        key.useCpuSystolic ? "CPU-AMX/NEON Systolic (0% GPU)" : "MPS FP16 Lanczos+Sharpen"
    }

    init?(
        device: any MTLDevice,
        inputTexture: any MTLTexture,
        destinationTexture: any MTLTexture,
        inputWidth: Int,
        inputHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        backendMode: Int32
    ) {
        guard inputWidth > 0, inputHeight > 0,
              outputWidth > 0, outputHeight > 0,
              inputTexture.device.registryID == device.registryID,
              destinationTexture.device.registryID == device.registryID,
              inputTexture.textureType == .type2D,
              destinationTexture.textureType == .type2D else {
            return nil
        }

        let is4ByteLinearFormat = Self.isFourBytePixelFormat(inputTexture.pixelFormat) &&
            Self.isFourBytePixelFormat(destinationTexture.pixelFormat)

        // Auto mode prefers 0%-GPU CPU Systolic vImage on Apple5/Apple6 (A12/A13) and 4GB devices where GPU is the bottleneck.
        let isConstrainedGpu = !device.supportsFamily(.apple7) || ProcessInfo.processInfo.physicalMemory <= (4608 * 1024 * 1024)
        let useCpuSystolic: Bool
        switch backendMode {
        case 1:
            useCpuSystolic = is4ByteLinearFormat
        case 2:
            useCpuSystolic = false
        default:
            useCpuSystolic = is4ByteLinearFormat && isConstrainedGpu
        }

        self.key = ConfigKey(
            deviceRegistryID: device.registryID,
            inputWidth: inputWidth,
            inputHeight: inputHeight,
            outputWidth: outputWidth,
            outputHeight: outputHeight,
            inputFormat: inputTexture.pixelFormat.rawValue,
            outputFormat: destinationTexture.pixelFormat.rawValue,
            useCpuSystolic: useCpuSystolic
        )

        self.inputRowBytes = ((inputWidth * 4) + 63) & ~63
        self.outputRowBytes = ((outputWidth * 4) + 63) & ~63

        if useCpuSystolic {
            let inDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: inputTexture.pixelFormat,
                width: inputWidth,
                height: inputHeight,
                mipmapped: false
            )
            inDesc.storageMode = .shared
            inDesc.usage = [.shaderRead]

            let outDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: destinationTexture.pixelFormat,
                width: outputWidth,
                height: outputHeight,
                mipmapped: false
            )
            outDesc.storageMode = .shared
            outDesc.usage = [.shaderRead]

            guard let in0 = device.makeTexture(descriptor: inDesc),
                  let in1 = device.makeTexture(descriptor: inDesc),
                  let out0 = device.makeTexture(descriptor: outDesc),
                  let out1 = device.makeTexture(descriptor: outDesc) else {
                return nil
            }

            in0.label = "MeloSX TPU Shared Input 0"
            in1.label = "MeloSX TPU Shared Input 1"
            out0.label = "MeloSX TPU Shared Output 0"
            out1.label = "MeloSX TPU Shared Output 1"

            self.sharedInputs = [in0, in1]
            self.sharedOutputs = [out0, out1]
            self.scratchByteCount = outputRowBytes * outputHeight
            self.scratchSharpenBuffer = UnsafeMutableRawPointer.allocate(byteCount: max(64, scratchByteCount), alignment: 64)
            self.mpsLanczos = nil
            self.mpsIntermediate = nil
            self.mpsOutput = nil
        } else {
            self.sharedInputs = []
            self.sharedOutputs = []
            self.scratchByteCount = 0
            self.scratchSharpenBuffer = nil

            let midDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: destinationTexture.pixelFormat,
                width: outputWidth,
                height: outputHeight,
                mipmapped: false
            )
            midDesc.storageMode = .private
            midDesc.usage = [.shaderRead, .shaderWrite]

            guard let mid = device.makeTexture(descriptor: midDesc),
                  let finalOut = device.makeTexture(descriptor: midDesc) else {
                return nil
            }

            mid.label = "MeloSX TPU MPS Scaled"
            finalOut.label = "MeloSX TPU MPS Sharpened"

            self.mpsLanczos = MPSImageLanczosScale(device: device)
            self.mpsIntermediate = mid
            self.mpsOutput = finalOut
        }
    }

    deinit {
        scratchSharpenBuffer?.deallocate()
    }

    private static func isFourBytePixelFormat(_ format: MTLPixelFormat) -> Bool {
        switch format {
        case .bgra8Unorm, .bgra8Unorm_srgb, .rgba8Unorm, .rgba8Unorm_srgb:
            return true
        default:
            return false
        }
    }

    func matches(
        device: any MTLDevice,
        inputTexture: any MTLTexture,
        destinationTexture: any MTLTexture,
        inputWidth: Int,
        inputHeight: Int,
        outputWidth: Int,
        outputHeight: Int,
        backendMode: Int32
    ) -> Bool {
        let is4ByteLinearFormat = Self.isFourBytePixelFormat(inputTexture.pixelFormat) &&
            Self.isFourBytePixelFormat(destinationTexture.pixelFormat)
        let isConstrainedGpu = !device.supportsFamily(.apple7) || ProcessInfo.processInfo.physicalMemory <= (4608 * 1024 * 1024)
        let desiredCpu: Bool
        switch backendMode {
        case 1: desiredCpu = is4ByteLinearFormat
        case 2: desiredCpu = false
        default: desiredCpu = is4ByteLinearFormat && isConstrainedGpu
        }

        return key == ConfigKey(
            deviceRegistryID: device.registryID,
            inputWidth: inputWidth,
            inputHeight: inputHeight,
            outputWidth: outputWidth,
            outputHeight: outputHeight,
            inputFormat: inputTexture.pixelFormat.rawValue,
            outputFormat: destinationTexture.pixelFormat.rawValue,
            useCpuSystolic: desiredCpu
        )
    }

    func encode(
        commandQueue: any MTLCommandQueue,
        inputTexture: any MTLTexture,
        destinationTexture: any MTLTexture,
        destinationX: Int,
        destinationY: Int,
        sharpenStrength: Float
    ) -> (success: Bool, elapsedMs: Double) {
        let t0 = CACurrentMediaTime()

        guard destinationX >= 0, destinationY >= 0,
              destinationX + key.outputWidth <= destinationTexture.width,
              destinationY + key.outputHeight <= destinationTexture.height else {
            return (false, 0)
        }

        if key.useCpuSystolic {
            let ok = encodeCpuSystolicVImage(
                commandQueue: commandQueue,
                inputTexture: inputTexture,
                destinationTexture: destinationTexture,
                destinationX: destinationX,
                destinationY: destinationY,
                sharpenStrength: sharpenStrength
            )
            return (ok, (CACurrentMediaTime() - t0) * 1000.0)
        } else {
            let ok = encodeMpsHybrid(
                commandQueue: commandQueue,
                inputTexture: inputTexture,
                destinationTexture: destinationTexture,
                destinationX: destinationX,
                destinationY: destinationY,
                sharpenStrength: sharpenStrength
            )
            return (ok, (CACurrentMediaTime() - t0) * 1000.0)
        }
    }

    private func encodeCpuSystolicVImage(
        commandQueue: any MTLCommandQueue,
        inputTexture: any MTLTexture,
        destinationTexture: any MTLTexture,
        destinationX: Int,
        destinationY: Int,
        sharpenStrength: Float
    ) -> Bool {
        let slot = ringIndex & 1
        ringIndex &+= 1

        let sharedIn = sharedInputs[slot]
        let sharedOut = sharedOutputs[slot]

        // 1. Hardware DMA copy small low-res frame -> shared staging buffer (zero shader cost).
        guard let copyInCmd = commandQueue.makeCommandBuffer(),
              let blitIn = copyInCmd.makeBlitCommandEncoder() else {
            return false
        }
        copyInCmd.label = "MeloSX TPU DMA Read"
        blitIn.copy(
            from: inputTexture,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: key.inputWidth, height: key.inputHeight, depth: 1),
            to: sharedIn,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
        )
        blitIn.endEncoding()
        copyInCmd.commit()
        copyInCmd.waitUntilCompleted()

        // Read shared input bytes into a contiguous aligned scratch or direct pointer.
        let inBytesCount = inputRowBytes * key.inputHeight
        let inRaw = UnsafeMutableRawPointer.allocate(byteCount: inBytesCount, alignment: 64)
        defer { inRaw.deallocate() }

        sharedIn.getBytes(
            inRaw,
            bytesPerRow: inputRowBytes,
            from: MTLRegionMake2D(0, 0, key.inputWidth, key.inputHeight),
            mipmapLevel: 0
        )

        let outBytesCount = outputRowBytes * key.outputHeight
        let scaledRaw = UnsafeMutableRawPointer.allocate(byteCount: outBytesCount, alignment: 64)
        defer { scaledRaw.deallocate() }

        // 2. TPU Systolic Horizontal Tile Upscaling across idle NCE CPU cores via Accelerate vImage!
        //    Partition output into cache-friendly strips so each core processes a contiguous tile in L2 cache.
        let tileCount = max(1, min(4, ProcessInfo.processInfo.activeProcessorCount - 2))
        let inH = key.inputHeight
        let outH = key.outputHeight
        let inW = key.inputWidth
        let outW = key.outputWidth
        let inStride = inputRowBytes
        let outStride = outputRowBytes

        let inAddr = UInt(bitPattern: inRaw)
        let scaledAddr = UInt(bitPattern: scaledRaw)

        DispatchQueue.concurrentPerform(iterations: tileCount) { tile in
            let dstY0 = (outH * tile) / tileCount
            let dstY1 = (outH * (tile + 1)) / tileCount
            let dstTileH = dstY1 - dstY0
            if dstTileH <= 0 { return }

            let srcY0 = (inH * tile) / tileCount
            let srcY1 = (inH * (tile + 1)) / tileCount
            let srcTileH = max(1, srcY1 - srcY0)

            var srcBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(bitPattern: inAddr + UInt(srcY0 * inStride)),
                height: vImagePixelCount(srcTileH),
                width: vImagePixelCount(inW),
                rowBytes: inStride
            )
            var dstBuf = vImage_Buffer(
                data: UnsafeMutableRawPointer(bitPattern: scaledAddr + UInt(dstY0 * outStride)),
                height: vImagePixelCount(dstTileH),
                width: vImagePixelCount(outW),
                rowBytes: outStride
            )

            // Uses Apple Silicon NEON/AMX vectorized Lanczos-3 resampling.
            vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageHighQualityResampling | kvImageDoNotTile))
        }

        // 3. Optional 3x3 integer fixed-point edge sharpening convolution (zero GPU shaders!).
        var finalBytesPtr = scaledRaw
        let clampedSharpen = min(max(sharpenStrength, 0.0), 1.0)
        if clampedSharpen > 0.05, let sharpenDst = scratchSharpenBuffer {
            // Fixed-point 3x3 unsharp kernel with divisor 16:
            //   center = 16 + 4*k, orthogonal neighbors = -k
            let k = Int16(max(1, min(8, Int((clampedSharpen * 8.0).rounded()))))
            let center = Int16(16 + 4 * k)
            let kernel: [Int16] = [
                0, -k, 0,
                -k, center, -k,
                0, -k, 0,
            ]

            var srcImg = vImage_Buffer(
                data: scaledRaw,
                height: vImagePixelCount(outH),
                width: vImagePixelCount(outW),
                rowBytes: outStride
            )
            var dstImg = vImage_Buffer(
                data: sharpenDst,
                height: vImagePixelCount(outH),
                width: vImagePixelCount(outW),
                rowBytes: outStride
            )

            let err = kernel.withUnsafeBufferPointer { kPtr in
                vImageConvolve_ARGB8888(
                    &srcImg,
                    &dstImg,
                    nil,
                    0,
                    0,
                    kPtr.baseAddress!,
                    3,
                    3,
                    16,
                    nil,
                    vImage_Flags(kvImageEdgeExtend)
                )
            }

            if err == kvImageNoError {
                finalBytesPtr = sharpenDst
            }
        }

        // 4. Upload reconstructed frame into shared MTLTexture + hardware DMA Blit to swapchain drawable.
        sharedOut.replace(
            region: MTLRegionMake2D(0, 0, outW, outH),
            mipmapLevel: 0,
            withBytes: finalBytesPtr,
            bytesPerRow: outStride
        )

        guard let copyOutCmd = commandQueue.makeCommandBuffer(),
              let blitOut = copyOutCmd.makeBlitCommandEncoder() else {
            return false
        }
        copyOutCmd.label = "MeloSX TPU DMA Present"
        blitOut.copy(
            from: sharedOut,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: outW, height: outH, depth: 1),
            to: destinationTexture,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: destinationX, y: destinationY, z: 0)
        )
        blitOut.endEncoding()
        copyOutCmd.commit()

        return true
    }

    private func encodeMpsHybrid(
        commandQueue: any MTLCommandQueue,
        inputTexture: any MTLTexture,
        destinationTexture: any MTLTexture,
        destinationX: Int,
        destinationY: Int,
        sharpenStrength: Float
    ) -> Bool {
        guard let mpsLanczos, let mpsIntermediate, let mpsOutput,
              let commandBuffer = commandQueue.makeCommandBuffer() else {
            return false
        }

        commandBuffer.label = "MeloSX TPU MPS FP16 Upscale"
        mpsLanczos.encode(commandBuffer: commandBuffer, sourceTexture: inputTexture, destinationTexture: mpsIntermediate)

        let sourceForBlit: any MTLTexture
        let clampedSharpen = min(max(sharpenStrength, 0.0), 1.0)
        if clampedSharpen > 0.05 {
            if mpsSharpen == nil || abs(lastSharpenStrength - clampedSharpen) > 0.02 {
                let k = clampedSharpen * 0.45
                let weights: [Float] = [
                    0, -k, 0,
                    -k, 1.0 + 4.0 * k, -k,
                    0, -k, 0,
                ]
                let conv = MPSImageConvolution(device: commandQueue.device, kernelWidth: 3, kernelHeight: 3, weights: weights)
                conv.edgeMode = .clamp
                mpsSharpen = conv
                lastSharpenStrength = clampedSharpen
            }

            if let mpsSharpen {
                mpsSharpen.encode(commandBuffer: commandBuffer, sourceTexture: mpsIntermediate, destinationTexture: mpsOutput)
                sourceForBlit = mpsOutput
            } else {
                sourceForBlit = mpsIntermediate
            }
        } else {
            sourceForBlit = mpsIntermediate
        }

        guard let blit = commandBuffer.makeBlitCommandEncoder() else {
            return false
        }
        blit.label = "MeloSX TPU MPS Present Copy"
        blit.copy(
            from: sourceForBlit,
            sourceSlice: 0,
            sourceLevel: 0,
            sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
            sourceSize: MTLSize(width: key.outputWidth, height: key.outputHeight, depth: 1),
            to: destinationTexture,
            destinationSlice: 0,
            destinationLevel: 0,
            destinationOrigin: MTLOrigin(x: destinationX, y: destinationY, z: 0)
        )
        blit.endEncoding()
        commandBuffer.commit()

        return true
    }
}

nonisolated enum TpuUpscaleBridge {
    private static let probeCallback = "TpuUpscaleProbe"
    private static let configureCallback = "TpuUpscaleConfigure"
    private static let encodeCallback = "TpuUpscaleEncode"
    private static let resetCallback = "TpuUpscaleReset"

    private static let lock = NSLock()
    private static var registered = false
    private static var state: TpuUpscalePipelineState?
    private static var framesOffloaded: UInt64 = 0
    private static var lastMs: Double = 0
    private static var avgMs: Double = 0
    private static var lastInputSize: (Int, Int) = (0, 0)
    private static var lastOutputSize: (Int, Int) = (0, 0)

    static var telemetrySnapshot: TpuTelemetrySnapshot {
        lock.lock()
        defer { lock.unlock() }
        return TpuTelemetrySnapshot(
            activeBackendName: state?.activeBackendName ?? "Idle",
            inputWidth: lastInputSize.0,
            inputHeight: lastInputSize.1,
            outputWidth: lastOutputSize.0,
            outputHeight: lastOutputSize.1,
            lastOffloadMs: lastMs,
            averageOffloadMs: avgMs,
            framesOffloaded: framesOffloaded
        )
    }

    static func registerCallbacks() {
        lock.lock()
        defer { lock.unlock() }

        guard !registered else { return }
        registered = true

        CallbackManager.register(name: probeCallback) { callbackData in
            autoreleasepool {
                withRequest(callbackData) { request in
                    request.pointee.result = metalDevice(from: request.pointee.device) != nil ? 1 : 0
                }
            }
        }

        CallbackManager.register(name: configureCallback) { callbackData in
            autoreleasepool {
                withRequest(callbackData) { request in
                    guard let device = metalDevice(from: request.pointee.device),
                          let inputTexture = metalTexture(from: request.pointee.inputTexture),
                          let destinationTexture = metalTexture(from: request.pointee.destinationTexture) else {
                        request.pointee.result = 0
                        return
                    }

                    let inW = Int(request.pointee.inputWidth)
                    let inH = Int(request.pointee.inputHeight)
                    let outW = Int(request.pointee.outputWidth)
                    let outH = Int(request.pointee.outputHeight)
                    let mode = request.pointee.backendMode

                    lock.lock()
                    defer { lock.unlock() }

                    if let existing = state,
                       existing.matches(
                           device: device,
                           inputTexture: inputTexture,
                           destinationTexture: destinationTexture,
                           inputWidth: inW,
                           inputHeight: inH,
                           outputWidth: outW,
                           outputHeight: outH,
                           backendMode: mode
                       ) {
                        request.pointee.result = 1
                        return
                    }

                    if let created = TpuUpscalePipelineState(
                        device: device,
                        inputTexture: inputTexture,
                        destinationTexture: destinationTexture,
                        inputWidth: inW,
                        inputHeight: inH,
                        outputWidth: outW,
                        outputHeight: outH,
                        backendMode: mode
                    ) {
                        state = created
                        lastInputSize = (inW, inH)
                        lastOutputSize = (outW, outH)
                        request.pointee.result = 1
                    } else {
                        state = nil
                        request.pointee.result = 0
                    }
                }
            }
        }

        CallbackManager.register(name: encodeCallback) { callbackData in
            autoreleasepool {
                withRequest(callbackData) { request in
                    guard let queue = metalCommandQueue(from: request.pointee.commandQueue),
                          let inputTexture = metalTexture(from: request.pointee.inputTexture),
                          let destinationTexture = metalTexture(from: request.pointee.destinationTexture) else {
                        request.pointee.result = 0
                        return
                    }

                    lock.lock()
                    let current = state
                    lock.unlock()

                    guard let current else {
                        request.pointee.result = 0
                        return
                    }

                    let outcome = current.encode(
                        commandQueue: queue,
                        inputTexture: inputTexture,
                        destinationTexture: destinationTexture,
                        destinationX: Int(request.pointee.destinationX),
                        destinationY: Int(request.pointee.destinationY),
                        sharpenStrength: request.pointee.sharpenStrength
                    )

                    if outcome.success {
                        lock.lock()
                        framesOffloaded &+= 1
                        lastMs = outcome.elapsedMs
                        avgMs = avgMs == 0 ? outcome.elapsedMs : (avgMs * 0.9 + outcome.elapsedMs * 0.1)
                        lock.unlock()
                    }

                    request.pointee.result = outcome.success ? 1 : 0
                }
            }
        }

        CallbackManager.register(name: resetCallback) { _ in
            autoreleasepool {
                lock.lock()
                state = nil
                framesOffloaded = 0
                lastMs = 0
                avgMs = 0
                lock.unlock()
            }
        }
    }

    private static func withRequest(_ callbackData: CallbackData, _ body: (UnsafeMutablePointer<TpuUpscaleInteropRequest>) -> Void) {
        guard callbackData.len >= MemoryLayout<TpuUpscaleInteropRequest>.size,
              let rawPointer = callbackData.ptr else {
            return
        }
        body(rawPointer.assumingMemoryBound(to: TpuUpscaleInteropRequest.self))
    }

    private static func metalDevice(from pointer: UnsafeMutableRawPointer?) -> (any MTLDevice)? {
        guard let pointer else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as? any MTLDevice
    }

    private static func metalCommandQueue(from pointer: UnsafeMutableRawPointer?) -> (any MTLCommandQueue)? {
        guard let pointer else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as? any MTLCommandQueue
    }

    private static func metalTexture(from pointer: UnsafeMutableRawPointer?) -> (any MTLTexture)? {
        guard let pointer else { return nil }
        return Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as? any MTLTexture
    }
}
