using Ryujinx.Common.Callbacks;
using Ryujinx.Common.Configuration;
using Ryujinx.Common.Logging;
using Ryujinx.Graphics.GAL;
using Ryujinx.Graphics.Vulkan.MoltenVK;
using Silk.NET.Vulkan;
using System;
using System.Runtime.InteropServices;
using Extent2D = Ryujinx.Graphics.GAL.Extents2D;
using Format = Silk.NET.Vulkan.Format;

namespace Ryujinx.Graphics.Vulkan.Effects
{
    /// <summary>
    /// MeloSX TPU Offload scaling filter.
    /// Bridges MoltenVK's MTLTexture directly into Swift's <c>TpuUpscaleBridge</c> so low-resolution
    /// Switch frames (e.g. 0.5x / 0.67x) are reconstructed to display resolution using parallel tiled
    /// CPU NEON/AMX Accelerate vImage (0 GPU shader cost on A12) or MPS FP16 sharpening.
    /// </summary>
    internal sealed class TpuUpscaleFilter : IDisposable
    {
        private const string ProbeCallback = "TpuUpscaleProbe";
        private const string ConfigureCallback = "TpuUpscaleConfigure";
        private const string EncodeCallback = "TpuUpscaleEncode";
        private const string ResetCallback = "TpuUpscaleReset";
        private const int MaxDimension = 8192;

        [StructLayout(LayoutKind.Sequential)]
        private struct TpuUpscaleInteropRequest
        {
            public nint Device;
            public nint CommandQueue;
            public nint InputTexture;
            public nint DestinationTexture;
            public int InputWidth;
            public int InputHeight;
            public int OutputWidth;
            public int OutputHeight;
            public int DestinationX;
            public int DestinationY;
            public int BackendMode;
            public float SharpenStrength;
            public int Result;
        }

        private readonly VulkanRenderer _renderer;
        private readonly nint _metalDevice;
        private readonly nint _metalCommandQueue;

        private TextureView _inputTexture;
        private TpuUpscaleInteropRequest _pendingRequest;
        private bool _hasPendingRequest;
        private bool _available;
        private bool _loggedActive;

        public TpuUpscaleFilter(VulkanRenderer renderer, PhysicalDevice physicalDevice)
        {
            _renderer = renderer;

            try
            {
                _metalDevice = MoltenVkMetalInterop.GetMetalDevice(physicalDevice);
                _metalCommandQueue = MoltenVkMetalInterop.GetMetalCommandQueue(renderer.Queue);

                TpuUpscaleInteropRequest request = new()
                {
                    Device = _metalDevice,
                    BackendMode = (int)TpuConfig.Backend,
                    SharpenStrength = TpuConfig.SharpenStrength,
                };

                _available = _metalDevice != nint.Zero &&
                    _metalCommandQueue != nint.Zero &&
                    Invoke(ProbeCallback, ref request);
            }
            catch (Exception ex)
            {
                Logger.Warning?.Print(LogClass.Gpu, $"MeloSX TPU Upscaler probe failed: {ex.Message}");
                _available = false;
            }

            if (_available)
            {
                Logger.Info?.Print(LogClass.Gpu, $"MeloSX TPU Offload Upscaler available (backend={TpuConfig.Backend}).");
            }
            else
            {
                Logger.Info?.Print(LogClass.Gpu, "MeloSX TPU Offload Upscaler unavailable on this host; falling back to bilinear present.");
            }
        }

        public bool Prepare(
            TextureView sourceTexture,
            CommandBufferScoped cbs,
            Image destinationImage,
            Format destinationFormat,
            Extent2D source,
            Extent2D destination)
        {
            _hasPendingRequest = false;

            if (!_available)
            {
                return false;
            }

            int sourceWidth = Math.Abs(source.X2 - source.X1);
            int sourceHeight = Math.Abs(source.Y2 - source.Y1);
            int outputWidth = Math.Abs(destination.X2 - destination.X1);
            int outputHeight = Math.Abs(destination.Y2 - destination.Y1);

            if (sourceWidth <= 0 || sourceHeight <= 0 ||
                outputWidth <= 0 || outputHeight <= 0 ||
                sourceWidth > MaxDimension || sourceHeight > MaxDimension ||
                outputWidth > MaxDimension || outputHeight > MaxDimension)
            {
                return false;
            }

            GAL.Format inputFormat = FormatTable.GetFormat(destinationFormat);

            if (_inputTexture == null ||
                _inputTexture.Width != sourceWidth ||
                _inputTexture.Height != sourceHeight ||
                _inputTexture.Info.Format != inputFormat)
            {
                _inputTexture?.Dispose();

                TextureCreateInfo info = new(
                    sourceWidth,
                    sourceHeight,
                    1,
                    1,
                    1,
                    1,
                    1,
                    4,
                    inputFormat,
                    DepthStencilMode.Depth,
                    Target.Texture2D,
                    SwizzleComponent.Red,
                    SwizzleComponent.Green,
                    SwizzleComponent.Blue,
                    SwizzleComponent.Alpha);

                _inputTexture = _renderer.CreateTexture(info) as TextureView;
            }

            if (_inputTexture == null)
            {
                return false;
            }

            Image inputImage = _inputTexture.GetImage().Get(cbs).Value;
            nint inputMetalTexture = MoltenVkMetalInterop.GetMetalTexture(inputImage);
            nint destinationMetalTexture = MoltenVkMetalInterop.GetMetalTexture(destinationImage);

            if (inputMetalTexture == nint.Zero || destinationMetalTexture == nint.Zero)
            {
                return false;
            }

            TpuUpscaleInteropRequest request = new()
            {
                Device = _metalDevice,
                CommandQueue = _metalCommandQueue,
                InputTexture = inputMetalTexture,
                DestinationTexture = destinationMetalTexture,
                InputWidth = sourceWidth,
                InputHeight = sourceHeight,
                OutputWidth = outputWidth,
                OutputHeight = outputHeight,
                DestinationX = Math.Min(destination.X1, destination.X2),
                DestinationY = Math.Min(destination.Y1, destination.Y2),
                BackendMode = (int)TpuConfig.Backend,
                SharpenStrength = TpuConfig.SharpenStrength,
            };

            if (!Invoke(ConfigureCallback, ref request))
            {
                return false;
            }

            Extent2D inputDestination = new(
                destination.X1 <= destination.X2 ? 0 : sourceWidth,
                destination.Y1 <= destination.Y2 ? 0 : sourceHeight,
                destination.X1 <= destination.X2 ? sourceWidth : 0,
                destination.Y1 <= destination.Y2 ? sourceHeight : 0);

            if (sourceTexture.Info.Target.IsMultisample)
            {
                _renderer.HelperShader.BlitColor(
                    _renderer,
                    cbs,
                    sourceTexture,
                    _inputTexture,
                    source,
                    inputDestination,
                    true,
                    true);
            }
            else
            {
                _renderer.HelperShader.PresentCopy(
                    _renderer,
                    cbs,
                    sourceTexture,
                    _inputTexture.GetImageViewForAttachment(),
                    source,
                    inputDestination,
                    true);
            }

            _pendingRequest = request;
            _hasPendingRequest = true;

            if (!_loggedActive)
            {
                _loggedActive = true;
                Logger.Info?.Print(LogClass.Gpu,
                    $"MeloSX TPU Offload Upscaler active: {sourceWidth}x{sourceHeight} -> {outputWidth}x{outputHeight} (backend={TpuConfig.Backend}, sharpen={TpuConfig.SharpenStrength:0.00}).");
            }

            return true;
        }

        public bool Encode()
        {
            if (!_hasPendingRequest)
            {
                return false;
            }

            _hasPendingRequest = false;
            TpuUpscaleInteropRequest request = _pendingRequest;
            return Invoke(EncodeCallback, ref request);
        }

        private static unsafe bool Invoke(string name, ref TpuUpscaleInteropRequest request)
        {
            request.Result = 0;

            fixed (TpuUpscaleInteropRequest* ptr = &request)
            {
                return CallbackRegistry.Invoke(name, (nint)ptr, sizeof(TpuUpscaleInteropRequest)) &&
                    request.Result != 0;
            }
        }

        public void Dispose()
        {
            _hasPendingRequest = false;
            _inputTexture?.Dispose();
            _inputTexture = null;

            CallbackRegistry.Invoke(ResetCallback);
        }
    }
}
