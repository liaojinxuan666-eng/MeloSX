using System;
using System.Threading;

namespace Ryujinx.Memory
{
    public static class MemoryReclaim
    {
        private const ulong DefaultGuestPhysicalMinSize = 2UL * 1024 * 1024;
        private const ulong LowMemoryGuestPhysicalMinSize = 256UL * 1024;

        private static long _guestPhysicalBytes;
        private static long _privateAllocatorBytes;

        /// <summary>
        /// Whether freed guest physical pages should be decommitted from the backing DRAM block.
        /// </summary>
        public static bool GuestPhysicalEnabled { get; set; } = OperatingSystem.IsIOS();

        /// <summary>
        /// Smallest DRAM range worth decommitting. In MeloSX Low-RAM Survival Mode this drops to 256 KiB
        /// so 4GB devices hand freed assets back to iOS much faster.
        /// </summary>
        public static ulong GuestPhysicalMinimumSize { get; set; } =
            HostMemoryBudget.IsLowMemoryDevice ? LowMemoryGuestPhysicalMinSize : DefaultGuestPhysicalMinSize;

        /// <summary>
        /// Whether free ranges inside partially used private allocator blocks should be discarded.
        /// </summary>
        public static bool PrivateAllocatorEnabled { get; set; } = OperatingSystem.IsIOS();

        /// <summary>
        /// Smallest private allocator range worth discarding. Defaults to a single host page.
        /// </summary>
        public static ulong PrivateAllocatorMinimumSize { get; set; } = MemoryBlock.GetPageSize();

        /// <summary>
        /// Total guest physical memory decommitted since startup, in bytes.
        /// </summary>
        public static ulong GuestPhysicalBytes => (ulong)Interlocked.Read(ref _guestPhysicalBytes);

        /// <summary>
        /// Total private allocator memory discarded since startup, in bytes.
        /// </summary>
        public static ulong PrivateAllocatorBytes => (ulong)Interlocked.Read(ref _privateAllocatorBytes);

        /// <summary>
        /// Applies MeloSX Low-RAM Survival reclaim granularity.
        /// </summary>
        public static void ApplyLowMemoryProfile(bool lowMemory)
        {
            GuestPhysicalEnabled = lowMemory || OperatingSystem.IsIOS();
            PrivateAllocatorEnabled = lowMemory || OperatingSystem.IsIOS();
            GuestPhysicalMinimumSize = lowMemory ? LowMemoryGuestPhysicalMinSize : DefaultGuestPhysicalMinSize;
        }

        public static void AddGuestPhysicalBytes(ulong size)
        {
            Interlocked.Add(ref _guestPhysicalBytes, (long)size);
        }

        public static void AddPrivateAllocatorBytes(ulong size)
        {
            Interlocked.Add(ref _privateAllocatorBytes, (long)size);
        }
    }
}
