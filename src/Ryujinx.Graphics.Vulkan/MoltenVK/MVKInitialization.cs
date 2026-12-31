using Ryujinx.Common.Configuration;
using Silk.NET.Core.Loader;
using Silk.NET.Vulkan;
using System;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

namespace Ryujinx.Graphics.Vulkan.MoltenVK
{
    [SupportedOSPlatform("macos")]
    [SupportedOSPlatform("ios")]
    public static partial class MVKInitialization
    {
        private const string VulkanLib = "libvulkan.dylib";
        private const uint MaxActiveMetalCommandBuffersPerQueue = 32;
        private const uint TpuMaxActiveMetalCommandBuffersPerQueue = 64;

        [LibraryImport("libMoltenVK.dylib")]
        private static partial Result vkGetMoltenVKConfigurationMVK(nint unusedInstance, out MVKConfiguration config, in nint configSize);

        [LibraryImport("libMoltenVK.dylib")]
        private static partial Result vkSetMoltenVKConfigurationMVK(nint unusedInstance, in MVKConfiguration config, in nint configSize);

        public static void Initialize()
        {
            nint configSize = (nint)Marshal.SizeOf<MVKConfiguration>();

            vkGetMoltenVKConfigurationMVK(nint.Zero, out MVKConfiguration config, configSize);

            // Handled by Environment Variables.
            // config.UseMetalArgumentBuffers = true;
            config.FastMathEnabled = true;

            config.SemaphoreSupportStyle = MVKVkSemaphoreSupportStyle.MVK_CONFIG_VK_SEMAPHORE_SUPPORT_STYLE_SINGLE_QUEUE;
            config.SynchronousQueueSubmits = false;
            config.PresentWithCommandBuffer = true;
            config.MaxActiveMetalCommandBuffersPerQueue = TpuConfig.IsEnabled
                ? TpuMaxActiveMetalCommandBuffersPerQueue
                : MaxActiveMetalCommandBuffersPerQueue;

            if (TpuConfig.IsEnabled)
            {
                // MeloSX TPU Dataflow profile: deterministic pre-encoded Metal command streaming,
                // descriptor slab preallocation, command pooling, and MTLHeap suballocation to cut
                // per-draw CPU/GPU overhead and unified-memory fragmentation on Apple A12+.
                config.PrefillMetalCommandBuffers = true;
                config.UseCommandPooling = true;
                config.PreallocateDescriptors = true;
                config.UseMTLHeap = true;
                config.SemaphoreUseMTLFence = true;
            }

            config.ResumeLostDevice = true;

            vkSetMoltenVKConfigurationMVK(nint.Zero, config, configSize);
        }

        private static string[] Resolver(string path)
        {
            if (path.EndsWith(VulkanLib))
            {
                path = path[..^VulkanLib.Length] + "libMoltenVK.dylib";
                return [path];
            }

            return [];
        }

        public static void InitializeResolver()
        {
            ((DefaultPathResolver)PathResolver.Default).Resolvers.Insert(0, Resolver);
        }
    }
}
