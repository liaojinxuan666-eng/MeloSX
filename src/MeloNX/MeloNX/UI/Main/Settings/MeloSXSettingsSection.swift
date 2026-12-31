//
//  MeloSXSettingsSection.swift
//  MeloSX
//
//  Reusable SwiftUI section for MeloSX ARM64 NCE, Google TPU-inspired GPU offload mode,
//  4GB / Apple A12 Low-RAM Survival controls, and one-tap hardware presets.
//

import Foundation
import SwiftUI

struct MeloSXSettingsSection: View {
    @Binding var options: Options
    @State private var presetBanner: String?

    private var tpuModeBinding: Binding<MeloSXTpuMode> {
        Binding(
            get: { options.tpuModeLevel },
            set: { newMode in
                options.tpuModeLevel = newMode
                if newMode != .off {
                    options.scalingFilter = .tpuOffload
                    options.enableTextureRecompression = true
                    if newMode == .ultra && options.resScale > 0.50 {
                        options.resScale = 0.50
                    } else if newMode == .balanced && options.resScale > 0.67 {
                        options.resScale = 0.67
                    }
                }
            }
        )
    }

    private var sharpenPercentBinding: Binding<Float> {
        Binding(
            get: { (options.tpuSharpenStrength * 100.0).rounded() },
            set: { options.tpuSharpenStrength = min(1.0, max(0.0, $0 / 100.0)) }
        )
    }

    private var physicalRamGiB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
    }

    var body: some View {
        Section {
            VStack(alignment: .leading, spacing: 8) {
                Text("One-Tap Hardware Presets")
                    .font(.caption)
                    .foregroundColor(.secondary)

                HStack(spacing: 10) {
                    Button {
                        options.applyMeloSXA12SurvivalPreset()
                        presetBanner = "Applied A12 / 4GB Survival (NCE + TPU Ultra 0.50x + CPU-AMX)"
                    } label: {
                        Label("A12 / 4GB Survival", systemImage: "flame.fill")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)

                    Button {
                        options.applyMeloSXBalancedTpuPreset()
                        presetBanner = "Applied Balanced TPU (NCE + 0.67x + Auto Offload)"
                    } label: {
                        Label("TPU Balanced", systemImage: "bolt.shield.fill")
                            .font(.subheadline.weight(.semibold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                }

                if let presetBanner {
                    Text(presetBanner)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
            }
            .padding(.vertical, 4)

            NativeToggleRow(
                "ARM64 NCE Engine",
                icon: "cpu.fill",
                isOn: $options.enableNce,
                info: "Executes 64-bit Nintendo Switch ARM64 code natively on Apple Silicon, cutting JIT RAM overhead and freeing CPU cores for TPU offload. Automatically falls back to LightningJIT for 32-bit titles."
            )

            Picker("TPU GPU Offload", selection: tpuModeBinding) {
                ForEach(MeloSXTpuMode.allCases) { mode in
                    Text(mode.displayName).tag(mode)
                }
            }
            .pickerStyle(.menu)

            if options.tpuModeLevel != .off || options.scalingFilter == .tpuOffload {
                Picker("TPU Offload Backend", selection: $options.tpuOffloadBackend) {
                    ForEach(MeloSXTpuBackend.allCases) { backend in
                        Text(backend.displayName).tag(backend)
                    }
                }
                .pickerStyle(.menu)

                SliderRow(
                    "TPU Edge Sharpen",
                    value: sharpenPercentBinding,
                    range: 0...100.0,
                    step: 5.0,
                    minLabel: "0%",
                    maxLabel: "100%",
                    format: "%.0f",
                    suffix: "%"
                )
            }

            NativeToggleRow(
                "4GB / A12 Low-RAM Survival",
                icon: "memorychip.fill",
                isOn: $options.enableLowMemorySurvival,
                info: "Enables aggressive anti-Jetsam memory survival: 64 MiB adaptive RAM Donor chunks, 256 KiB physical reclaim granularity, proactive pressure polling, and tighter GPU cache caps."
            )

            let snapshot = TpuUpscaleBridge.telemetrySnapshot
            if snapshot.framesOffloaded > 0 {
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Label("Last TPU Offload", systemImage: "waveform.path.ecg")
                            .font(.caption.weight(.semibold))
                        Spacer()
                        Text(String(format: "%.2f ms avg", snapshot.averageOffloadMs))
                            .font(.caption.monospacedDigit())
                            .foregroundColor(.secondary)
                    }
                    Text("\(snapshot.activeBackendName) • \(snapshot.inputWidth)×\(snapshot.inputHeight) → \(snapshot.outputWidth)×\(snapshot.outputHeight)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
                .padding(.vertical, 2)
            }
        } header: {
            Text("MeloSX Engine (NCE & TPU)")
        } footer: {
            Text(String(format: "Detected %.1f GiB RAM. TPU Mode offloads upscaling, sharpening, texture transcoding, and shader compilation onto idle NCE CPU cores to relieve mobile GPU pressure.", physicalRamGiB))
        }
    }
}
