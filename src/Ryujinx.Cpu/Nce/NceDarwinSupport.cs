using Ryujinx.Common;
using Ryujinx.Common.Logging;
using Ryujinx.Memory;
using System;
using System.Buffers;
using System.Runtime.InteropServices;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Low-level Darwin (iOS / macOS ARM64) virtual memory, instruction cache, and pthread TSD
    /// runtime probe powering MeloSX NCE.
    /// </summary>
    public static unsafe partial class NceDarwinSupport
    {
        private const int KernSuccess = 0;
        private const int VmFlagsAnywhere = 0x0001;
        private const int VmFlagsFixed = 0x0000;
        private const int VmFlagsOverwrite = 0x4000;
        private const int VmInheritShare = 0;
        private const int VmInheritCopy = 1;
        private const int VmProtNone = 0;
        private const int VmProtRead = 1;
        private const int VmProtWrite = 2;
        private const int VmProtExecute = 4;

        private const int MapMemLedgerTagged = 0x002000;
        private const int MapMemNamedCreate = 0x020000;
        private const int VmLedgerTagDefault = 0x00000001;
        private const int VmLedgerFlagNoFootprint = 0x00000001;
        private const uint TaskNull = 0;

        private const ulong Switch39BitLimit = 1UL << 39; // 512 GiB Switch 64-bit VA ceiling
        private const ulong TwoMiB = 2UL * 1024 * 1024;
        private const ulong MaxMachEntryChunkSize = 128UL * 1024 * 1024;

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_task_self")]
        private static partial uint MachTaskSelf();

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_vm_allocate")]
        private static partial int MachVmAllocate(uint target, ref ulong address, ulong size, int flags);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_vm_deallocate")]
        private static partial int MachVmDeallocate(uint target, ulong address, ulong size);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_vm_protect")]
        private static partial int MachVmProtect(uint target, ulong address, ulong size, int setMaximum, int newProtection);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_vm_remap")]
        private static partial int MachVmRemap(
            uint targetTask,
            ref ulong targetAddress,
            ulong size,
            ulong mask,
            int flags,
            uint srcTask,
            ulong srcAddress,
            int copy,
            out int curProtection,
            out int maxProtection,
            int inheritance);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_make_memory_entry_64")]
        private static partial int MachMakeMemoryEntry64(
            uint targetTask,
            ref ulong size,
            ulong offset,
            int permission,
            out uint objectHandle,
            uint parentEntry);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_memory_entry_ownership")]
        private static partial int MachMemoryEntryOwnership(
            uint memEntry,
            uint owner,
            int ledgerTag,
            int ledgerFlags);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_vm_map")]
        private static partial int MachVmMap(
            uint targetTask,
            ref ulong address,
            ulong size,
            ulong mask,
            int flags,
            uint objectHandle,
            ulong offset,
            int copy,
            int curProtection,
            int maxProtection,
            int inheritance);

        [LibraryImport("libSystem.dylib", EntryPoint = "mach_port_deallocate")]
        private static partial int MachPortDeallocate(uint task, uint name);

        [LibraryImport("libSystem.dylib", EntryPoint = "mprotect")]
        private static partial int MprotectNative(nint addr, nuint len, int prot);

        [LibraryImport("libSystem.dylib", EntryPoint = "sys_icache_invalidate")]
        private static partial void SysIcacheInvalidateNative(nint start, nuint len);

        [LibraryImport("libSystem.dylib", EntryPoint = "pthread_key_create")]
        private static partial int PthreadKeyCreate(out nuint key, nint destructor);

        [LibraryImport("libSystem.dylib", EntryPoint = "pthread_setspecific")]
        private static partial int PthreadSetSpecific(nuint key, nint value);

        [LibraryImport("libSystem.dylib", EntryPoint = "pthread_getspecific")]
        private static partial nint PthreadGetSpecific(nuint key);

        [LibraryImport("libSystem.dylib", EntryPoint = "pthread_self")]
        private static partial nuint PthreadSelf();

        private static readonly Lock _initLock = new();
        private static bool _initialized;
        private static bool _supported;
        private static nuint _tsdKey;
        private static int _tsdByteOffset = -1;
        private static ulong _hostCounterFreqHz = NceArm64Encoder.AppleCounterFrequencyHz;

        public static bool IsPlatformEligible =>
            (OperatingSystem.IsIOS() || OperatingSystem.IsMacOS()) &&
            RuntimeInformation.ProcessArchitecture == Architecture.Arm64;

        public static int TsdByteOffset => _tsdByteOffset;
        public static ulong HostCounterFrequencyHz => _hostCounterFreqHz;

        /// <summary>
        /// Initializes the pthread TSD key and verifies Apple Darwin's inline <c>TPIDRRO_EL0</c> TSD offset
        /// with a small ARM64 probe stub.
        /// </summary>
        public static bool EnsureInitialized(out string failureReason)
        {
            failureReason = null;

            if (!IsPlatformEligible)
            {
                failureReason = "NCE requires ARM64 iOS or macOS.";
                return false;
            }

            if (OperatingSystem.IsIOS() && MemoryBlock.DualMappedEnabled())
            {
                failureReason = "iOS Dual-Mapped TXM W^X mode requires LightningJIT.";
                return false;
            }

            if (_initialized)
            {
                if (!_supported)
                {
                    failureReason = "Darwin NCE runtime self-test failed on this OS build.";
                }

                return _supported;
            }

            lock (_initLock)
            {
                if (_initialized)
                {
                    if (!_supported)
                    {
                        failureReason = "Darwin NCE runtime self-test failed on this OS build.";
                    }

                    return _supported;
                }

                try
                {
                    if (PthreadKeyCreate(out nuint key, nint.Zero) != 0)
                    {
                        failureReason = "pthread_key_create failed.";
                        _initialized = true;
                        _supported = false;
                        return false;
                    }

                    _tsdKey = key;

                    // Verify Apple Darwin's fast pthread TSD slot layout at runtime:
                    // On Apple ARM64 Darwin, pthread_getspecific(k) == *(void**)((tpidrro_el0 & ~7) + k * 8).
                    int candidateOffset = checked((int)(key * 8));
                    nint sentinel = unchecked((nint)0x0000_5358_4E43_4531L); // "SXNCE1"
                    PthreadSetSpecific(key, sentinel);

                    if (ProbeDarwinTsdAndFreq(candidateOffset, out ulong probedTsdValue, out ulong probedFreq))
                    {
                        if (probedFreq > 0)
                        {
                            _hostCounterFreqHz = probedFreq;
                        }

                        if ((nint)probedTsdValue == sentinel)
                        {
                            _tsdByteOffset = candidateOffset;
                            _supported = true;
                            _initialized = true;

                            Logger.Info?.Print(LogClass.Cpu,
                                $"MeloSX NCE Darwin probe succeeded: TSD key={key} (offset=0x{candidateOffset:X}), host CNTFRQ={_hostCounterFreqHz} Hz.");
                        }
                        else
                        {
                            failureReason = $"Darwin TSD layout mismatch (expected 0x{sentinel:X}, got 0x{probedTsdValue:X}).";
                            _supported = false;
                            _initialized = true;
                        }
                    }
                    else
                    {
                        failureReason = "Could not execute ARM64 JIT probe (JIT not active or W^X denied).";
                        _supported = false;
                        _initialized = true;
                    }

                    PthreadSetSpecific(key, nint.Zero);
                }
                catch (Exception ex)
                {
                    failureReason = $"Darwin NCE initialization threw {ex.GetType().Name}: {ex.Message}";
                    _supported = false;
                    _initialized = true;
                }

                return _supported;
            }
        }

        private static bool ProbeDarwinTsdAndFreq(int candidateOffset, out ulong tsdValue, out ulong hostFreq)
        {
            tsdValue = 0;
            hostFreq = 0;

            ulong pageSize = MemoryBlock.GetPageSize();
            MemoryAllocationFlags flags = MemoryBlock.DualMappedEnabled()
                ? MemoryAllocationFlags.DualMapping
                : MemoryAllocationFlags.Jit;

            using MemoryBlock probeBlock = new(pageSize, flags);

            // Emit two tiny ARM64 leaf functions:
            // Func 0 (offset 0): ulong read_tsd_slot() -> mrs x0, tpidrro_el0; and x0, x0, #~7; ldr x0, [x0, #candidateOffset]; ret
            // Func 1 (offset 16): ulong read_cntfrq()  -> mrs x0, cntfrq_el0; ret
            uint[] words =
            [
                NceArm64Encoder.EncodeMrs(0, NceArm64Encoder.SysRegTpidrroEl0),
                NceArm64Encoder.EncodeAndClearLow3(0, 0),
                NceArm64Encoder.EncodeLdrImm64(0, 0, candidateOffset),
                NceArm64Encoder.EncodeRet(),
                NceArm64Encoder.EncodeMrs(0, NceArm64Encoder.SysRegCntfrqEl0),
                NceArm64Encoder.EncodeRet(),
            ];

            probeBlock.Write(0, MemoryMarshal.AsBytes(words.AsSpan()));

            if (!MemoryBlock.DualMappedEnabled())
            {
                probeBlock.Reprotect(0, pageSize, MemoryPermission.ReadAndExecute, throwOnFail: false);
            }

            nint rxBase = MemoryBlock.DualMappedEnabled() ? probeBlock.RxPointer : probeBlock.Pointer;
            SysIcacheInvalidate(rxBase, (nuint)(words.Length * 4));

            var readTsd = (delegate* unmanaged[Cdecl]<ulong>)rxBase;
            var readFreq = (delegate* unmanaged[Cdecl]<ulong>)(rxBase + 16);

            tsdValue = readTsd();
            hostFreq = readFreq();
            return true;
        }

        public static void SetCurrentThreadContext(NceThreadContext* ctx)
        {
            if (_supported)
            {
                PthreadSetSpecific(_tsdKey, (nint)ctx);
            }
        }

        public static nuint GetCurrentPthread() => IsPlatformEligible ? PthreadSelf() : 0;

        public static void SysIcacheInvalidate(nint address, nuint size)
        {
            if (IsPlatformEligible && size > 0)
            {
                SysIcacheInvalidateNative(address, size);
            }
        }

        /// <summary>
        /// Reserves a contiguous 2 MiB-aligned host VA window inside the Switch 39-bit guest ceiling
        /// (&lt; 0x80_0000_0000) so guest_va == host_va for 1:1 NCE execution.
        /// </summary>
        public static bool TryReserveDirectVaWindow(ulong preferredSize, out ulong hostBase, out ulong actualSize)
        {
            hostBase = 0;
            actualSize = 0;

            if (!IsPlatformEligible)
            {
                return false;
            }

            ulong[] candidates =
            [
                preferredSize,
                8UL * 1024 * 1024 * 1024,
                6UL * 1024 * 1024 * 1024,
                4UL * 1024 * 1024 * 1024,
            ];

            foreach (ulong candidate in candidates)
            {
                if (candidate == 0 || candidate > preferredSize)
                {
                    continue;
                }

                // Allocate extra 2 MiB so we can trim to an exact 2 MiB boundary required by Horizon KPageTable.
                ulong allocSize = candidate + TwoMiB;
                ulong rawAddr = 0;
                int kr = MachVmAllocate(MachTaskSelf(), ref rawAddr, allocSize, VmFlagsAnywhere);

                if (kr != KernSuccess)
                {
                    continue;
                }

                ulong alignedStart = BitUtils.AlignUp(rawAddr, TwoMiB);
                ulong alignedEnd = alignedStart + candidate;

                if (alignedEnd > Switch39BitLimit)
                {
                    MachVmDeallocate(MachTaskSelf(), rawAddr, allocSize);
                    continue;
                }

                // Release unaligned prefix/suffix slices and protect window PROT_NONE until guest maps pages.
                if (alignedStart > rawAddr)
                {
                    MachVmDeallocate(MachTaskSelf(), rawAddr, alignedStart - rawAddr);
                }

                ulong rawEnd = rawAddr + allocSize;
                if (rawEnd > alignedEnd)
                {
                    MachVmDeallocate(MachTaskSelf(), alignedEnd, rawEnd - alignedEnd);
                }

                MachVmProtect(MachTaskSelf(), alignedStart, candidate, 0, VmProtNone);

                hostBase = alignedStart;
                actualSize = candidate;
                return true;
            }

            return false;
        }

        public static void ReleaseDirectVaWindow(ulong hostBase, ulong size)
        {
            if (IsPlatformEligible && hostBase != 0 && size != 0)
            {
                MachVmDeallocate(MachTaskSelf(), hostBase, size);
            }
        }

        public static bool TryRemapShared(ulong dstVa, ulong srcHostAddr, ulong size)
        {
            if (!IsPlatformEligible)
            {
                return false;
            }

            ulong target = dstVa;
            int kr = MachVmRemap(
                MachTaskSelf(),
                ref target,
                size,
                0,
                VmFlagsFixed | VmFlagsOverwrite,
                MachTaskSelf(),
                srcHostAddr,
                0,
                out _,
                out _,
                VmInheritShare);

            return kr == KernSuccess;
        }

        public static bool TryAllocateOverwriteRw(ulong dstVa, ulong size)
        {
            if (!IsPlatformEligible)
            {
                return false;
            }

            ulong target = dstVa;
            int kr = MachVmAllocate(MachTaskSelf(), ref target, size, VmFlagsFixed | VmFlagsOverwrite);
            if (kr != KernSuccess)
            {
                return false;
            }

            return MachVmProtect(MachTaskSelf(), dstVa, size, 0, VmProtRead | VmProtWrite) == KernSuccess;
        }

        /// <summary>
        /// Allocates an executable-capable RW mapping at an exact host VA.
        /// On iOS, uses the Mach memory-entry ownership workaround (<c>MAP_MEM_NAMED_CREATE | MAP_MEM_LEDGER_TAGGED</c>,
        /// <c>VM_LEDGER_FLAG_NO_FOOTPRINT</c>, <c>max_protection = RWX</c>) so both RX and mixed-page RWX
        /// mappings execute cleanly without counting against Jetsam footprint.
        /// </summary>
        public static bool TryAllocateExecutableRw(ulong dstVa, ulong size)
        {
            if (!IsPlatformEligible || size == 0)
            {
                return false;
            }

            if (!OperatingSystem.IsIOS())
            {
                return TryAllocateOverwriteRw(dstVa, size);
            }

            uint selfTask = MachTaskSelf();
            ulong cursor = dstVa;
            ulong remaining = size;

            while (remaining > 0)
            {
                ulong chunkSize = Math.Min(remaining, MaxMachEntryChunkSize);
                ulong entrySize = chunkSize;

                int kr = MachMakeMemoryEntry64(
                    selfTask,
                    ref entrySize,
                    0,
                    MapMemNamedCreate | MapMemLedgerTagged | VmProtRead | VmProtWrite | VmProtExecute,
                    out uint memEntry,
                    0);

                if (kr != KernSuccess || entrySize != chunkSize)
                {
                    if (memEntry != 0)
                    {
                        MachPortDeallocate(selfTask, memEntry);
                    }

                    Logger.Warning?.Print(LogClass.Cpu,
                        $"MeloSX NCE: mach_make_memory_entry_64 failed at 0x{cursor:X16} (size=0x{chunkSize:X}, kr={kr}); falling back to mach_vm_allocate.");
                    return TryAllocateOverwriteRw(dstVa, size);
                }

                try
                {
                    int ownerKr = MachMemoryEntryOwnership(memEntry, TaskNull, VmLedgerTagDefault, VmLedgerFlagNoFootprint);
                    if (ownerKr != KernSuccess)
                    {
                        Logger.Warning?.Print(LogClass.Cpu,
                            $"MeloSX NCE: mach_memory_entry_ownership failed at 0x{cursor:X16} (kr={ownerKr}); continuing with default ledger.");
                    }

                    ulong mapAddr = cursor;
                    kr = MachVmMap(
                        selfTask,
                        ref mapAddr,
                        chunkSize,
                        0,
                        VmFlagsFixed | VmFlagsOverwrite,
                        memEntry,
                        0,
                        0,
                        VmProtRead | VmProtWrite,
                        VmProtRead | VmProtWrite | VmProtExecute,
                        VmInheritCopy);

                    if (kr != KernSuccess || mapAddr != cursor)
                    {
                        Logger.Warning?.Print(LogClass.Cpu,
                            $"MeloSX NCE: mach_vm_map executable overwrite failed at 0x{cursor:X16} (kr={kr}, mapped=0x{mapAddr:X16}); falling back to mach_vm_allocate.");
                        return TryAllocateOverwriteRw(dstVa, size);
                    }
                }
                finally
                {
                    MachPortDeallocate(selfTask, memEntry);
                }

                cursor += chunkSize;
                remaining -= chunkSize;
            }

            return true;
        }

        /// <summary>
        /// Promotes an already-populated host-page-aligned range into executable-capable iOS Mach JIT memory
        /// while preserving its exact byte contents (and leaving it RW ready for in-place patching).
        /// Processes in 256 KiB chunks to keep peak scratch memory tiny on 4GB iOS devices.
        /// </summary>
        public static bool TryReallocateExecutablePreservingContents(ulong dstVa, ulong size)
        {
            if (!IsPlatformEligible || size == 0)
            {
                return false;
            }

            if (!OperatingSystem.IsIOS())
            {
                return TryProtect(dstVa, size, MemoryPermission.ReadAndWrite);
            }

            const int MaxChunkBytes = 256 * 1024;
            int rentSize = (int)Math.Min(size, (ulong)MaxChunkBytes);
            byte[] backup = ArrayPool<byte>.Shared.Rent(rentSize);
            try
            {
                ulong cursor = dstVa;
                ulong remaining = size;

                while (remaining > 0)
                {
                    int chunkLen = (int)Math.Min(remaining, (ulong)MaxChunkBytes);

                    // Ensure current mapping is readable before snapshotting contents.
                    TryProtect(cursor, (ulong)chunkLen, MemoryPermission.ReadAndWrite);
                    new ReadOnlySpan<byte>((void*)cursor, chunkLen).CopyTo(backup.AsSpan(0, chunkLen));

                    if (!TryAllocateExecutableRw(cursor, (ulong)chunkLen))
                    {
                        return false;
                    }

                    backup.AsSpan(0, chunkLen).CopyTo(new Span<byte>((void*)cursor, chunkLen));

                    cursor += (ulong)chunkLen;
                    remaining -= (ulong)chunkLen;
                }

                return true;
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(backup);
            }
        }

        /// <summary>
        /// Creates a separate <c>rw-</c> virtual alias pointing to the exact same physical RAM pages
        /// as <paramref name="srcVa"/> (which can remain strictly <c>r-x</c> under iOS 18.5+ W^X).
        /// </summary>
        public static bool TryCreateRwMirror(ulong srcVa, ulong size, out ulong rwMirrorVa)
        {
            rwMirrorVa = 0;

            if (!IsPlatformEligible || size == 0)
            {
                return false;
            }

            const int VmInheritNone = 2;
            uint selfTask = MachTaskSelf();
            ulong target = 0;

            int kr = MachVmRemap(
                selfTask,
                ref target,
                size,
                0,
                VmFlagsAnywhere,
                selfTask,
                srcVa,
                0,
                out _,
                out _,
                VmInheritNone);

            if (kr != KernSuccess || target == 0)
            {
                Logger.Warning?.Print(LogClass.Cpu,
                    $"MeloSX NCE: mach_vm_remap RW mirror failed for 0x{srcVa:X16} (size=0x{size:X}, kr={kr}).");
                return false;
            }

            if (!TryProtect(target, size, MemoryPermission.ReadAndWrite))
            {
                MachVmDeallocate(selfTask, target, size);
                Logger.Warning?.Print(LogClass.Cpu,
                    $"MeloSX NCE: failed to protect RW mirror 0x{target:X16} as RW.");
                return false;
            }

            rwMirrorVa = target;
            return true;
        }

        public static void ReleaseMirror(ulong mirrorVa, ulong size)
        {
            if (IsPlatformEligible && mirrorVa != 0 && size != 0)
            {
                MachVmDeallocate(MachTaskSelf(), mirrorVa, size);
            }
        }

        public static bool TryProtect(ulong va, ulong size, MemoryPermission permission)
        {
            if (!IsPlatformEligible || size == 0)
            {
                return false;
            }

            int prot = permission switch
            {
                MemoryPermission.None => VmProtNone,
                MemoryPermission.Read => VmProtRead,
                MemoryPermission.ReadAndWrite => VmProtRead | VmProtWrite,
                MemoryPermission.ReadAndExecute => VmProtRead | VmProtExecute,
                MemoryPermission.ReadWriteExecute => VmProtRead | VmProtWrite | VmProtExecute,
                _ => VmProtRead | VmProtWrite,
            };

            if (MachVmProtect(MachTaskSelf(), va, size, 0, prot) == KernSuccess)
            {
                return true;
            }

            return MprotectNative((nint)va, (nuint)size, prot) == 0;
        }
    }
}
