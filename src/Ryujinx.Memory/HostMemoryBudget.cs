using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace Ryujinx.Memory
{
    public static partial class HostMemoryBudget
    {
        private const ulong MiB = 1024 * 1024;
        private const ulong GiB = 1024 * MiB;
        private const ulong MinimumPlausibleBudget = 512 * MiB;
        private const ulong LowMemoryPhysicalThreshold = 4608 * MiB; // 4.5 GiB (covers 3GB/4GB A12-A14 devices)
        private const ulong LowMemoryBudgetThreshold = 3584 * MiB;   // 3.5 GiB effective jetsam budget

        [LibraryImport("libSystem.dylib", EntryPoint = "os_proc_available_memory")]
        private static partial long OsProcAvailableMemory();

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_task_self")]
        private static partial nint MachTaskSelf();

        [LibraryImport("libSystem.dylib", EntryPoint = "task_info")]
        private static unsafe partial int TaskInfo(nint task, uint flavor, ulong* info, uint* count);

        [LibraryImport("libSystem.dylib", EntryPoint = "sysctlbyname", StringMarshalling = StringMarshalling.Utf8)]
        private static unsafe partial int SysctlByName(string name, void* oldp, nuint* oldlenp, void* newp, nuint newlen);

        private const uint TaskVmInfo = 22;
        private const uint TaskVmInfoCount = 87;
        private const int PhysFootprintIndex = 144 / 8;

        private static long _cachedTotalBytes = -1;
        private static long _cachedPhysicalRamBytes = -1;
        private static int _lowMemoryOverride = -1; // -1 = auto, 0 = force off, 1 = force on

        public static bool IsConstrained => OperatingSystem.IsIOS();

        /// <summary>
        /// Explicit override for MeloSX 4GB / Low-RAM survival mode.
        /// Null restores automatic device detection.
        /// </summary>
        public static bool? LowMemoryModeOverride
        {
            get => Volatile.Read(ref _lowMemoryOverride) switch
            {
                0 => false,
                1 => true,
                _ => null,
            };
            set => Volatile.Write(ref _lowMemoryOverride, value switch
            {
                false => 0,
                true => 1,
                null => -1,
            });
        }

        /// <summary>
        /// Total physical RAM reported by the host OS.
        /// </summary>
        public static unsafe ulong PhysicalRamBytes
        {
            get
            {
                long cached = Interlocked.Read(ref _cachedPhysicalRamBytes);
                if (cached > 0)
                {
                    return (ulong)cached;
                }

                ulong ram = 0;

                if (OperatingSystem.IsIOS() || OperatingSystem.IsMacOS())
                {
                    try
                    {
                        ulong memSize = 0;
                        nuint size = (nuint)sizeof(ulong);
                        if (SysctlByName("hw.memsize", &memSize, &size, null, 0) == 0 && memSize > 0)
                        {
                            ram = memSize;
                        }
                    }
                    catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
                    {
                    }
                }

                if (ram == 0)
                {
                    long managedAvail = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
                    if (managedAvail > 0)
                    {
                        ram = (ulong)managedAvail;
                    }
                }

                if (ram > 0)
                {
                    Interlocked.Exchange(ref _cachedPhysicalRamBytes, (long)ram);
                }

                return ram;
            }
        }

        /// <summary>
        /// True when running on a constrained 3GB/4GB iOS device (e.g. A12/A13/A14) or when MeloSX Low-RAM Survival Mode is forced on.
        /// </summary>
        public static bool IsLowMemoryDevice
        {
            get
            {
                int ov = Volatile.Read(ref _lowMemoryOverride);
                if (ov == 1)
                {
                    return true;
                }

                if (ov == 0)
                {
                    return false;
                }

                if (!IsConstrained)
                {
                    return false;
                }

                ulong phys = PhysicalRamBytes;
                if (phys > 0 && phys <= LowMemoryPhysicalThreshold)
                {
                    return true;
                }

                ulong budget = TotalBytes;
                return budget > 0 && budget <= LowMemoryBudgetThreshold;
            }
        }

        public static ulong AvailableBytes
        {
            get
            {
                if (!OperatingSystem.IsIOS())
                {
                    return 0;
                }

                try
                {
                    long available = OsProcAvailableMemory();

                    return available > 0 ? (ulong)available : 0;
                }
                catch (EntryPointNotFoundException)
                {
                    return 0;
                }
            }
        }

        public static unsafe ulong FootprintBytes
        {
            get
            {
                if (!OperatingSystem.IsMacOS() && !OperatingSystem.IsIOS())
                {
                    return 0;
                }

                try
                {
                    ulong* info = stackalloc ulong[(int)(TaskVmInfoCount / 2 + 1)];
                    uint count = TaskVmInfoCount;

                    if (TaskInfo(MachTaskSelf(), TaskVmInfo, info, &count) != 0)
                    {
                        return 0;
                    }

                    return info[PhysFootprintIndex];
                }
                catch (EntryPointNotFoundException)
                {
                    return 0;
                }
            }
        }

        public static ulong TotalBytes
        {
            get
            {
                long cached = Interlocked.Read(ref _cachedTotalBytes);

                if (cached >= 0)
                {
                    return (ulong)cached;
                }

                return RefreshTotalBytes();
            }
        }

        /// <summary>
        /// Re-samples the process memory budget (useful after entitlements or RAM donors settle).
        /// </summary>
        public static ulong RefreshTotalBytes()
        {
            ulong total = 0;

            if (IsConstrained)
            {
                ulong available = AvailableBytes;

                if (available != 0)
                {
                    total = Math.Max(FootprintBytes + available, MinimumPlausibleBudget);
                }
            }

            Interlocked.Exchange(ref _cachedTotalBytes, (long)total);

            return total;
        }

        /// <summary>
        /// Computes proactive pressure directly from os_proc_available_memory so caches can be trimmed
        /// before iOS jetsam kills a 4GB device during rapid allocation spikes.
        /// </summary>
        public static MemoryPressureLevel EvaluateProactivePressure(ulong? availableBytesOverride = null)
        {
            ulong available = availableBytesOverride ?? AvailableBytes;
            if (available == 0)
            {
                return MemoryPressureLevel.Normal;
            }

            ulong criticalThreshold = IsLowMemoryDevice ? 192 * MiB : 256 * MiB;
            ulong warningThreshold = IsLowMemoryDevice ? 384 * MiB : 512 * MiB;

            if (available <= criticalThreshold)
            {
                return MemoryPressureLevel.Critical;
            }

            if (available <= warningThreshold)
            {
                return MemoryPressureLevel.Warning;
            }

            return MemoryPressureLevel.Normal;
        }

        public static ulong? GetShare(int divisor, ulong min, ulong max)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(divisor);

            ulong total = TotalBytes;

            if (total == 0)
            {
                return null;
            }

            return Math.Clamp(total / (ulong)divisor, min, max);
        }
    }
}
