using System;
using System.Threading;

namespace Ryujinx.Common.Configuration
{
    /// <summary>
    /// MeloSX Google TPU-inspired GPU offload &amp; deterministic dataflow profile.
    /// When NCE frees CPU headroom while mobile GPU (e.g. Apple A12 4-core GPU) is saturated,
    /// TPU Mode slashes GPU fillrate &amp; memory bandwidth by:
    ///   1. Lowering internal GPU render resolution and offloading spatial upscaling + sharpening
    ///      to idle CPU NEON/AMX systolic tile workers (Accelerate vImage) or MPS FP16.
    ///   2. Enforcing 4x compressed texture transcoding (BCn -> ETC2/ASTC, BC6H -> R11G11B10F) on idle CPU cores.
    ///   3. Enabling MoltenVK TPU dataflow pooling (MTLHeap, CommandPooling, Preallocated Descriptors,
    ///      Prefilled Command Buffers, MTLFence semaphores) and Vulkan suballocation pooling.
    ///   4. Expanding background shader compilation across idle NCE CPU cores to eliminate frame stalls.
    /// </summary>
    public enum TpuModeLevel
    {
        Off = 0,
        Balanced = 1, // 0.67x GPU render (~55% fewer fragments), 2x AF cap, TPU systolic upscale
        Ultra = 2,    // 0.50x GPU render (~75% fewer fragments), 1x AF cap, aggressive TPU pooling
    }

    public enum TpuOffloadBackend
    {
        Auto = 0,
        CpuSystolicVImage = 1, // Zero-GPU-shader parallel tiled Accelerate vImage Lanczos3 + sharpen
        NeuralMpsFp16 = 2,     // MPS FP16 Lanczos + 3x3 sharpening convolution
    }

    public readonly struct TpuEffectiveProfile
    {
        public TpuModeLevel Level { get; init; }
        public float EffectiveResScale { get; init; }
        public float EffectiveMaxAnisotropy { get; init; }
        public bool ForceTextureRecompression { get; init; }
        public bool EnableSuballocationPooling { get; init; }
        public bool EnableMoltenVkDataflowTuning { get; init; }
        public int BackgroundShaderWorkers { get; init; }
        public int EstimatedFragmentSavingsPercent { get; init; }
        public float UpscaleSharpenStrength { get; init; }
    }

    public static class TpuConfig
    {
        private static int _level;
        private static int _backend;
        private static float _sharpenStrength = 0.35f;

        public static TpuModeLevel Level
        {
            get => (TpuModeLevel)Volatile.Read(ref _level);
            set => Volatile.Write(ref _level, (int)value);
        }

        public static TpuOffloadBackend Backend
        {
            get => (TpuOffloadBackend)Volatile.Read(ref _backend);
            set => Volatile.Write(ref _backend, (int)value);
        }

        public static float SharpenStrength
        {
            get => Volatile.Read(ref _sharpenStrength);
            set => Volatile.Write(ref _sharpenStrength, Math.Clamp(value, 0.0f, 1.0f));
        }

        public static bool IsEnabled => Level != TpuModeLevel.Off;

        /// <summary>
        /// Resolves the effective GPU &amp; scheduling parameters for a given TPU profile level.
        /// Respects explicit user resolution scales lower than the TPU target so user downscaling is never overridden upward.
        /// </summary>
        public static TpuEffectiveProfile ResolveProfile(
            TpuModeLevel level,
            float requestedResScale,
            float requestedMaxAnisotropy,
            bool requestedTextureRecompression,
            int hostProcessorCount = 0)
        {
            int cores = hostProcessorCount > 0 ? hostProcessorCount : Environment.ProcessorCount;

            if (level == TpuModeLevel.Off)
            {
                return new TpuEffectiveProfile
                {
                    Level = TpuModeLevel.Off,
                    EffectiveResScale = requestedResScale,
                    EffectiveMaxAnisotropy = requestedMaxAnisotropy,
                    ForceTextureRecompression = requestedTextureRecompression,
                    EnableSuballocationPooling = false,
                    EnableMoltenVkDataflowTuning = false,
                    BackgroundShaderWorkers = Math.Max(1, Math.Min(2, cores / 4)),
                    EstimatedFragmentSavingsPercent = 0,
                    UpscaleSharpenStrength = 0.0f,
                };
            }

            float targetScale = level == TpuModeLevel.Ultra ? 0.50f : 0.67f;
            float effectiveScale = requestedResScale > 0f
                ? MathF.Min(requestedResScale, targetScale)
                : targetScale;

            float anisotropyCap = level == TpuModeLevel.Ultra ? 1.0f : 2.0f;
            float effectiveAniso = requestedMaxAnisotropy <= 0f
                ? anisotropyCap
                : MathF.Min(requestedMaxAnisotropy, anisotropyCap);

            int fragmentSavings = (int)MathF.Round((1.0f - (effectiveScale * effectiveScale)) * 100.0f);
            int workers = Math.Clamp(cores - 3, 2, 3);

            return new TpuEffectiveProfile
            {
                Level = level,
                EffectiveResScale = effectiveScale,
                EffectiveMaxAnisotropy = effectiveAniso,
                ForceTextureRecompression = true,
                EnableSuballocationPooling = true,
                EnableMoltenVkDataflowTuning = true,
                BackgroundShaderWorkers = workers,
                EstimatedFragmentSavingsPercent = Math.Clamp(fragmentSavings, 0, 95),
                UpscaleSharpenStrength = level == TpuModeLevel.Ultra ? 0.45f : 0.30f,
            };
        }
    }
}
