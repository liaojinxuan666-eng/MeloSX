using ARMeilleure.Memory;
using Ryujinx.Common;
using Ryujinx.Common.Logging;
using Ryujinx.Common.Memory;
using Ryujinx.Memory;
using Ryujinx.Memory.Range;
using Ryujinx.Memory.Tracking;
using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// 1:1 Direct Host-VA memory manager for MeloSX ARM64 NCE on iOS/macOS.
    /// Reserves a contiguous 2 MiB-aligned host VA window inside Switch's 39-bit ceiling (&lt; 512 GiB):
    ///   [WindowBase, GuestRegionStart)   = 16 MiB NCE Trampoline &amp; Patch Arena (guaranteed within +-128 MiB of .text)
    ///   [GuestRegionStart, WindowEnd)    = 1:1 Guest Virtual Address Space (guest_va == host_va)
    ///
    /// Designed for strict W^X on Apple Silicon iOS 18.5+ (where XNU silently downgrades RWX to RW):
    /// - Pure code pages stay strictly <c>r-x</c> with Mach JIT ownership (<c>VM_LEDGER_FLAG_NO_FOOTPRINT</c>).
    /// - Pure data pages stay strictly <c>rw-</c> / <c>r--</c> / <c>---</c>.
    /// - Rare mixed 16 KiB host pages sharing Switch .text and .data (such as <c>nnrtld</c>) stay strictly
    ///   <c>r-x</c> at the guest VA while a dual-mapped <c>rw-</c> Mach mirror backs the same physical RAM;
    ///   writes to writable 4 KiB sub-pages are transparently serviced via <see cref="NceDarwinSignalHandler"/>
    ///   and <see cref="NceArm64StoreEmulator"/> without ever requesting RWX.
    /// </summary>
    public sealed unsafe class NceMemoryManager : VirtualMemoryManagerRefCountedBase, IMemoryManager, IVirtualMemoryManagerTracked
    {
        public const ulong PatchArenaSize = 16UL * 1024 * 1024; // 16 MiB reserved at head of NCE window
        private const ulong DefaultPreferredWindowSize = 8UL * 1024 * 1024 * 1024; // 8 GiB
        private const ulong LowRamPreferredWindowSize = 6UL * 1024 * 1024 * 1024;  // 6 GiB

        private readonly MemoryBlock _backingMemory;
        private readonly InvalidAccessHandler _invalidAccessHandler;
        private readonly PageTable<ulong> _pageTable;
        private readonly ManagedPageFlags _pages;
        private readonly NcePagePermissionTable _permTable;
        private readonly long[] _hostPageSharedPa; // per 16 KiB host page: backing PA base if shared-remapped, else -1
        private readonly ConcurrentDictionary<ulong, ulong> _mixedPageRwMirrors = new(); // hostPageVa -> rwMirrorVa
        private readonly ulong _hostPageSize;
        private readonly object _patchArenaLock = new();
        private readonly object _mapLock = new();
        private ulong _patchArenaCursor;
        private ulong _selfTestProbePageVa;
        private long _emulatedMixedWriteCount;
        private bool _signalRegistered;
        private bool _disposed;

        public ulong WindowBase { get; }
        public ulong WindowSize { get; }
        public ulong WindowEnd => WindowBase + WindowSize;
        public ulong GuestRegionStart => WindowBase + PatchArenaSize;
        public ulong GuestRegionEnd => WindowEnd;
        public bool StrictWx => _permTable.StrictWx;
        public long EmulatedMixedWriteCount => Interlocked.Read(ref _emulatedMixedWriteCount);

        public bool UsesPrivateAllocations => false;
        public int AddressSpaceBits { get; }
        public nint PageTablePointer => (nint)WindowBase;
        public MemoryManagerType Type => MemoryManagerType.HostMapped;
        public MemoryTracking Tracking { get; }

        public event Action<ulong, ulong> UnmapEvent;

        protected override ulong AddressSpaceSize { get; }

        private NceMemoryManager(
            MemoryBlock backingMemory,
            ulong windowBase,
            ulong windowSize,
            InvalidAccessHandler invalidAccessHandler)
        {
            _backingMemory = backingMemory;
            _invalidAccessHandler = invalidAccessHandler;
            WindowBase = windowBase;
            WindowSize = windowSize;
            _hostPageSize = MemoryBlock.GetPageSize();
            _patchArenaCursor = WindowBase;

            // Size AddressSpaceBits to cover WindowEnd (not full 39-bit) so ManagedPageFlags
            // uses ~2 MiB instead of 32 MiB on 4GB Apple A12 devices.
            ulong asSize = PageSize;
            int asBits = PageBits;

            while (asSize < WindowEnd)
            {
                asSize <<= 1;
                asBits++;
            }

            AddressSpaceSize = asSize;
            AddressSpaceBits = asBits;

            // On Apple Silicon iOS (e.g. iOS 18.5), XNU silently downgrades RWX -> RW.
            // Strict W^X mode keeps executable host pages strictly r-x and handles mixed .text+.data
            // pages via dual-mapped rw- mirrors + single-instruction store emulation.
            bool strictWx = OperatingSystem.IsIOS() || OperatingSystem.IsMacOS();

            _pageTable = new PageTable<ulong>();
            _pages = new ManagedPageFlags(asBits);
            _permTable = new NcePagePermissionTable(GuestRegionStart, GuestRegionEnd - GuestRegionStart, _hostPageSize, strictWx);
            _hostPageSharedPa = new long[_permTable.HostPageCount];
            Array.Fill(_hostPageSharedPa, -1L);

            Tracking = new MemoryTracking(this, (int)_hostPageSize, invalidAccessHandler);

            NceDarwinSignalHandler.RegisterManager(this);
            _signalRegistered = true;
        }

        public static bool TryCreate(
            MemoryBlock backingMemory,
            ulong requestedAddressSpaceSize,
            InvalidAccessHandler invalidAccessHandler,
            out NceMemoryManager manager,
            out string failureReason)
        {
            manager = null;
            failureReason = null;

            ulong preferred = HostMemoryBudget.IsLowMemoryDevice
                ? LowRamPreferredWindowSize
                : DefaultPreferredWindowSize;

            if (!NceDarwinSupport.TryReserveDirectVaWindow(preferred, out ulong hostBase, out ulong actualSize))
            {
                failureReason = "Could not reserve a contiguous 39-bit host VA window via mach_vm_allocate.";
                return false;
            }

            try
            {
                manager = new NceMemoryManager(backingMemory, hostBase, actualSize, invalidAccessHandler);
                return true;
            }
            catch (Exception ex)
            {
                NceDarwinSupport.ReleaseDirectVaWindow(hostBase, actualSize);
                failureReason = ex.Message;
                return false;
            }
        }

        /// <summary>
        /// Reserves a host-page-aligned executable-capable slice inside the 16 MiB NCE Patch Arena
        /// (allocated via iOS Mach JIT ownership workaround so <c>r-x</c> execution and <c>rw-</c> mirrors work cleanly).
        /// </summary>
        public bool TryAllocatePatchArena(ulong byteSize, out ulong va, out ulong alignedSize)
        {
            va = 0;
            alignedSize = BitUtils.AlignUp(Math.Max(byteSize, _hostPageSize), _hostPageSize);

            lock (_patchArenaLock)
            {
                if (_patchArenaCursor + alignedSize > GuestRegionStart)
                {
                    return false;
                }

                ulong targetVa = _patchArenaCursor;
                if (!NceDarwinSupport.TryAllocateExecutableRw(targetVa, alignedSize))
                {
                    return false;
                }

                _patchArenaCursor += alignedSize;
                va = targetVa;
                return true;
            }
        }

        /// <summary>
        /// Finalizes a Patch Arena range (trampolines or stub sections) as strictly <c>r-x</c>.
        /// </summary>
        public bool FinalizePatchArenaRange(ulong va, ulong size, MemoryPermission permission = MemoryPermission.ReadAndExecute)
        {
            ulong start = BitUtils.AlignDown(va, _hostPageSize);
            ulong end = BitUtils.AlignUp(va + size, _hostPageSize);
            ulong alignedSize = end - start;

            NceDarwinSupport.SysIcacheInvalidate((nint)start, (nuint)alignedSize);
            return NceDarwinSupport.TryProtect(start, alignedSize, permission);
        }

        /// <summary>
        /// Registers a temporary Patch Arena probe page and its <c>rw-</c> mirror so <see cref="NceCpuContext"/>
        /// can verify live hardware SIGBUS -> store-emulator -> <c>rw-</c> mirror round-trip before running guest code.
        /// </summary>
        internal void RegisterSelfTestMirror(ulong probePageVa, ulong rwMirrorVa)
        {
            _mixedPageRwMirrors[probePageVa] = rwMirrorVa;
            Volatile.Write(ref _selfTestProbePageVa, probePageVa);
        }

        internal void UnregisterSelfTestMirror(ulong probePageVa)
        {
            Volatile.Write(ref _selfTestProbePageVa, 0UL);
            _mixedPageRwMirrors.TryRemove(probePageVa, out _);
        }

        /// <summary>
        /// Promotes every 16 KiB host page overlapping a guest .text segment into iOS Mach JIT
        /// executable-capable RW memory (preserving all 16 KiB contents including adjacent .rodata/.data)
        /// so <see cref="NceCodePatcher"/> can rewrite instructions in-place.
        /// </summary>
        public bool PrepareExecutableRangeForPatching(ulong va, ulong size)
        {
            if (size == 0)
            {
                return true;
            }

            lock (_mapLock)
            {
                ulong start = BitUtils.AlignDown(va, _hostPageSize);
                ulong end = BitUtils.AlignUp(va + size, _hostPageSize);

                for (ulong pageVa = start; pageVa < end; pageVa += _hostPageSize)
                {
                    if (!_permTable.ContainsHostPage(pageVa))
                    {
                        return false;
                    }

                    if (!PromoteHostPageToMachJitLocked(pageVa))
                    {
                        return false;
                    }

                    // Ensure writable during patching.
                    if (!NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite))
                    {
                        return false;
                    }

                    _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                }

                return true;
            }
        }

        /// <summary>
        /// Marks the 4 KiB guest pages inside <c>[va, va + size)</c> as patched NCE executable code,
        /// creates dual-mapped <c>rw-</c> mirrors for any mixed .text+.data 16 KiB boundary pages under strict W^X,
        /// flushes the ARM64 instruction cache, and sets every executable host page strictly <c>r-x</c>.
        /// </summary>
        public bool FinalizePatchedCodeRange(ulong va, ulong size, out int rxPages, out int mirroredMixedPages)
        {
            rxPages = 0;
            mirroredMixedPages = 0;

            if (size == 0)
            {
                return true;
            }

            lock (_mapLock)
            {
                _permTable.SetGuestRangePermission(va, size, MemoryPermission.ReadAndExecute, markPatchedCode: true);

                ulong start = BitUtils.AlignDown(va, _hostPageSize);
                ulong end = BitUtils.AlignUp(va + size, _hostPageSize);

                NceDarwinSupport.SysIcacheInvalidate((nint)start, (nuint)(end - start));

                for (ulong pageVa = start; pageVa < end; pageVa += _hostPageSize)
                {
                    MemoryPermission effective = _permTable.GetEffectiveHostPermission(pageVa, out _, out _);

                    if (!ApplyHostPageProtectionLocked(pageVa, effective, forceApply: true))
                    {
                        Logger.Error?.Print(LogClass.Cpu,
                            $"MeloSX NCE failed to apply {effective} to patched host page 0x{pageVa:X16}.");
                        return false;
                    }

                    if (_mixedPageRwMirrors.ContainsKey(pageVa))
                    {
                        mirroredMixedPages++;
                    }
                    else
                    {
                        rxPages++;
                    }
                }

                return true;
            }
        }

        private bool PromoteHostPageToMachJitLocked(ulong hostPageVa)
        {
            if (_permTable.IsMachJitOwned(hostPageVa))
            {
                return true;
            }

            ReleaseMixedPageMirrorLocked(hostPageVa);

            if (!NceDarwinSupport.TryReallocateExecutablePreservingContents(hostPageVa, _hostPageSize))
            {
                return false;
            }

            int hostIdx = _permTable.GetHostPageIndex(hostPageVa);
            _hostPageSharedPa[hostIdx] = -1L;
            _permTable.SetMachJitOwned(hostPageVa, true);
            return true;
        }

        private bool EnsureMixedPageRwMirrorLocked(ulong hostPageVa)
        {
            if (_mixedPageRwMirrors.ContainsKey(hostPageVa))
            {
                return true;
            }

            if (!NceDarwinSupport.TryCreateRwMirror(hostPageVa, _hostPageSize, out ulong mirrorVa))
            {
                Logger.Error?.Print(LogClass.Cpu,
                    $"MeloSX NCE failed to create dual-mapped rw- mirror for mixed host page 0x{hostPageVa:X16}.");
                return false;
            }

            _mixedPageRwMirrors[hostPageVa] = mirrorVa;
            Logger.Info?.Print(LogClass.Cpu,
                $"MeloSX NCE attached strict-W^X rw- mirror 0x{mirrorVa:X16} for mixed .text+.data page 0x{hostPageVa:X16}.");
            return true;
        }

        private void ReleaseMixedPageMirrorLocked(ulong hostPageVa)
        {
            if (_mixedPageRwMirrors.TryRemove(hostPageVa, out ulong mirrorVa))
            {
                NceDarwinSupport.ReleaseMirror(mirrorVa, _hostPageSize);
            }
        }

        private bool ApplyHostPageProtectionLocked(ulong hostPageVa, MemoryPermission effective, bool forceApply = false)
        {
            if (!_permTable.ContainsHostPage(hostPageVa))
            {
                return false;
            }

            byte targetRwx = NcePagePermissionTable.ToRwxBits(effective);
            bool isExecTarget = (targetRwx & NcePagePermissionTable.PermExecute) != 0;
            bool isMixed = _permTable.IsHostPageMixedExecutableAndWritable(hostPageVa);

            // On iOS, any guest host page acquiring Execute permission must be backed by Mach JIT ownership.
            if (isExecTarget && !_permTable.IsMachJitOwned(hostPageVa))
            {
                if (!PromoteHostPageToMachJitLocked(hostPageVa))
                {
                    Logger.Warning?.Print(LogClass.Cpu,
                        $"MeloSX NCE failed to promote host page 0x{hostPageVa:X16} to Mach JIT ownership before setting {effective}.");
                }
            }

            // Under strict W^X, any mixed .text + .data host page MUST have a dual-mapped rw- mirror
            // BEFORE switching the guest VA to strictly r-x.
            if (StrictWx && isMixed)
            {
                if (!EnsureMixedPageRwMirrorLocked(hostPageVa))
                {
                    return false;
                }
            }

            if (!forceApply && _permTable.GetAppliedHardwareRwx(hostPageVa) == targetRwx)
            {
                return true;
            }

            if (isExecTarget)
            {
                NceDarwinSupport.SysIcacheInvalidate((nint)hostPageVa, (nuint)_hostPageSize);
            }

            if (!NceDarwinSupport.TryProtect(hostPageVa, _hostPageSize, effective))
            {
                return false;
            }

            _permTable.SetAppliedHardwarePermission(hostPageVa, effective);
            return true;
        }

        private bool TryResolveWritableForEmulation(ulong guestVa, int byteCount, out nint writableHostPtr)
        {
            writableHostPtr = 0;

            if (byteCount <= 0)
            {
                return false;
            }

            ulong hostPageVa = BitUtils.AlignDown(guestVa, _hostPageSize);
            ulong endHostPageVa = BitUtils.AlignDown(guestVa + (ulong)byteCount - 1UL, _hostPageSize);
            if (hostPageVa != endHostPageVa)
            {
                return false;
            }

            if (_mixedPageRwMirrors.TryGetValue(hostPageVa, out ulong mirrorVa))
            {
                bool isSelfTest = hostPageVa == Volatile.Read(ref _selfTestProbePageVa);
                if (isSelfTest || _permTable.IsGuestPageWritable(guestVa))
                {
                    writableHostPtr = (nint)(mirrorVa + (guestVa - hostPageVa));
                    return true;
                }

                return false;
            }

            // Allow secondary stores of a pair instruction (e.g. STP) landing on an adjacent pure rw- guest page.
            if (guestVa >= GuestRegionStart &&
                guestVa < GuestRegionEnd &&
                _permTable.IsGuestPageWritable(guestVa) &&
                (_permTable.GetAppliedHardwareRwx(hostPageVa) & NcePagePermissionTable.PermWrite) != 0)
            {
                writableHostPtr = (nint)guestVa;
                return true;
            }

            return false;
        }

        /// <summary>
        /// Native Darwin SIGBUS / SIGSEGV fault handler entry point invoked from <see cref="NceDarwinSignalHandler"/>.
        /// Handles:
        /// 1. Strict-W^X writes to writable 4 KiB sub-pages inside mixed <c>r-x</c> host pages (emulated via <c>rw-</c> mirror).
        /// 2. GPU MemoryTracking faults inside <c>[GuestRegionStart, GuestRegionEnd)</c>.
        /// 3. One-shot transient protection-race recovery (never infinite-loops).
        /// </summary>
        internal bool TryHandleDarwinFault(
            int sig,
            ulong faultAddr,
            bool isWrite,
            uint esr,
            ref NceArm64StoreEmulator.Arm64SignalState state)
        {
            ulong hostPageVa = BitUtils.AlignDown(faultAddr, _hostPageSize);

            // Path 1: Strict-W^X mixed-page write trap (also exercised by startup self-test).
            if (isWrite && _mixedPageRwMirrors.ContainsKey(hostPageVa))
            {
                bool isSelfTest = hostPageVa == Volatile.Read(ref _selfTestProbePageVa);
                if (isSelfTest || _permTable.IsGuestPageWritable(faultAddr))
                {
                    ulong pc = *state.Pc;
                    uint inst = *(uint*)pc;

                    if (NceArm64StoreEmulator.TryEmulateStore(inst, ref state, TryResolveWritableForEmulation))
                    {
                        Interlocked.Increment(ref _emulatedMixedWriteCount);

                        if (!isSelfTest &&
                            _permTable.ContainsHostPage(hostPageVa) &&
                            _permTable.GetHostTrackingMask(hostPageVa) != NcePagePermissionTable.TrackMaskRw)
                        {
                            Tracking.VirtualMemoryEvent(hostPageVa, _hostPageSize, write: true);
                        }

                        return true;
                    }

                    Logger.Error?.Print(LogClass.Cpu,
                        $"MeloSX NCE unsupported ARM64 store on strict-W^X mixed page: " +
                        $"inst=0x{inst:X8}, pc=0x{pc:X16}, faultAddr=0x{faultAddr:X16}, esr=0x{esr:X8}.");
                    return false;
                }
            }

            // Path 2: Guest region GPU tracking or transient race.
            if (!_permTable.ContainsHostPage(hostPageVa))
            {
                return false;
            }

            byte trackingMask = _permTable.GetHostTrackingMask(hostPageVa);
            if (trackingMask != NcePagePermissionTable.TrackMaskRw)
            {
                return Tracking.VirtualMemoryEvent(hostPageVa, _hostPageSize, isWrite);
            }

            MemoryPermission effective = _permTable.GetEffectiveHostPermission(hostPageVa, out byte unionRwx, out bool hasPatched);
            bool effectiveAllowsAccess = isWrite
                ? (NcePagePermissionTable.ToRwxBits(effective) & NcePagePermissionTable.PermWrite) != 0
                : effective != MemoryPermission.None;

            if (effectiveAllowsAccess && _permTable.TryConsumeOneShotRepair(hostPageVa))
            {
                if ((NcePagePermissionTable.ToRwxBits(effective) & NcePagePermissionTable.PermExecute) != 0)
                {
                    NceDarwinSupport.SysIcacheInvalidate((nint)hostPageVa, (nuint)_hostPageSize);
                }

                if (NceDarwinSupport.TryProtect(hostPageVa, _hostPageSize, effective))
                {
                    _permTable.SetAppliedHardwarePermission(hostPageVa, effective);
                    return true;
                }
            }

            Logger.Error?.Print(LogClass.Cpu,
                $"MeloSX NCE unhandled guest fault: sig={sig}, va=0x{faultAddr:X16}, pc=0x{*state.Pc:X16}, esr=0x{esr:X8}, " +
                $"write={isWrite}, mapped={IsMapped(faultAddr)}, unionRwx=0x{unionRwx:X}, patched={hasPatched}, " +
                $"hasMirror={_mixedPageRwMirrors.ContainsKey(hostPageVa)}, effective={effective}.");
            return false;
        }

        private void AssertMapped(ulong va, ulong size)
        {
            if (!ValidateAddressAndSize(va, size) || !_pages.IsRangeMapped(va, size))
            {
                throw new InvalidMemoryRegionException($"NCE not mapped: va=0x{va:X16}, size=0x{size:X16}");
            }
        }

        private bool IsAnyPageMapped(ulong pageVa, ulong size)
        {
            ulong end = pageVa + size;
            for (ulong p = pageVa; p < end; p += PageSize)
            {
                if (_pages.IsMapped(p))
                {
                    return true;
                }
            }

            return false;
        }

        public void Map(ulong va, ulong pa, ulong size, MemoryMapFlags flags)
        {
            AssertValidAddressAndSize(va, size);

            if (va < GuestRegionStart || va + size > GuestRegionEnd)
            {
                throw new InvalidMemoryRegionException($"NCE Map out of direct window: va=0x{va:X16}, size=0x{size:X16}, window=[0x{GuestRegionStart:X16}, 0x{GuestRegionEnd:X16})");
            }

            if (size == 0)
            {
                return;
            }

            lock (_mapLock)
            {
                ulong hostMask = _hostPageSize - 1;
                ulong curVa = va;
                ulong curPa = pa;
                ulong remaining = size;

                // 1. Optional leading unaligned head (before first 16 KiB boundary).
                if ((curVa & hostMask) != 0)
                {
                    ulong toNextHost = _hostPageSize - (curVa & hostMask);
                    ulong headLen = Math.Min(remaining, toNextHost);
                    MapSubHostPageLocked(curVa, curPa, headLen);
                    curVa += headLen;
                    curPa += headLen;
                    remaining -= headLen;
                }

                // 2. Full 16 KiB-aligned middle region.
                ulong alignedMidSize = BitUtils.AlignDown(remaining, _hostPageSize);
                if (alignedMidSize > 0)
                {
                    if ((curPa & hostMask) == 0)
                    {
                        ulong srcAddr = (ulong)_backingMemory.Pointer + curPa;
                        if (NceDarwinSupport.TryRemapShared(curVa, srcAddr, alignedMidSize))
                        {
                            ulong p = curVa;
                            ulong pPa = curPa;
                            for (ulong off = 0; off < alignedMidSize; off += _hostPageSize, p += _hostPageSize, pPa += _hostPageSize)
                            {
                                ReleaseMixedPageMirrorLocked(p);
                                int hIdx = _permTable.GetHostPageIndex(p);
                                _hostPageSharedPa[hIdx] = (long)pPa;
                                _permTable.SetMachJitOwned(p, false);
                                _permTable.SetAppliedHardwarePermission(p, MemoryPermission.ReadAndWrite);
                            }
                        }
                        else
                        {
                            MapPrivateRangeCopyLocked(curVa, curPa, alignedMidSize);
                        }
                    }
                    else
                    {
                        MapPrivateRangeCopyLocked(curVa, curPa, alignedMidSize);
                    }

                    curVa += alignedMidSize;
                    curPa += alignedMidSize;
                    remaining -= alignedMidSize;
                }

                // 3. Optional trailing unaligned tail (< 16 KiB).
                if (remaining > 0)
                {
                    MapSubHostPageLocked(curVa, curPa, remaining);
                }

                _pages.AddMapping(va, size);
                PtMap(va, pa, size);

                // Horizon maps guest pages readable/writable until SetProcessMemoryPermission/Reprotect narrows them.
                _permTable.SetGuestRangePermission(va, size, MemoryPermission.ReadAndWrite);

                // Re-apply effective protection on enclosing host pages (preserving Execute + mirror if neighbor is code!).
                ulong alignedStart = BitUtils.AlignDown(va, _hostPageSize);
                ulong alignedEnd = BitUtils.AlignUp(va + size, _hostPageSize);
                for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
                {
                    MemoryPermission effective = _permTable.GetEffectiveHostPermission(pageVa, out _, out _);
                    ApplyHostPageProtectionLocked(pageVa, effective);
                }
            }

            Tracking.Map(va, size);
        }

        private void MapPrivateRangeCopyLocked(ulong va, ulong pa, ulong alignedSize)
        {
            for (ulong p = va; p < va + alignedSize; p += _hostPageSize)
            {
                ReleaseMixedPageMirrorLocked(p);
            }

            if (!NceDarwinSupport.TryAllocateOverwriteRw(va, alignedSize))
            {
                throw new InvalidOperationException($"NCE failed to map region va=0x{va:X16}, size=0x{alignedSize:X16}.");
            }

            CopyFromBacking(va, pa, alignedSize);

            for (ulong p = va; p < va + alignedSize; p += _hostPageSize)
            {
                int hIdx = _permTable.GetHostPageIndex(p);
                _hostPageSharedPa[hIdx] = -1L;
                _permTable.SetMachJitOwned(p, false);
                _permTable.SetAppliedHardwarePermission(p, MemoryPermission.ReadAndWrite);
            }
        }

        private void MapSubHostPageLocked(ulong va, ulong pa, ulong len)
        {
            ulong hostMask = _hostPageSize - 1;
            ulong pageVa = BitUtils.AlignDown(va, _hostPageSize);
            int hostIdx = _permTable.GetHostPageIndex(pageVa);
            bool offsetsMatch = (va & hostMask) == (pa & hostMask);
            ulong alignedPaBase = BitUtils.AlignDown(pa, _hostPageSize);
            bool anyMapped = IsAnyPageMapped(pageVa, _hostPageSize);

            // Fast zero-copy coherent shared path: when nothing else is mapped in this 16 KiB host page
            // and sub-page offset matches (e.g. 4 KiB Time shared memory!), remap directly to _backingMemory.
            if (!anyMapped && offsetsMatch)
            {
                ReleaseMixedPageMirrorLocked(pageVa);
                ulong srcAddr = (ulong)_backingMemory.Pointer + alignedPaBase;
                if (NceDarwinSupport.TryRemapShared(pageVa, srcAddr, _hostPageSize))
                {
                    _hostPageSharedPa[hostIdx] = (long)alignedPaBase;
                    _permTable.SetMachJitOwned(pageVa, false);
                    _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                    return;
                }
            }

            // If this 16 KiB host page is ALREADY shared-remapped to the exact same backing base, it's already coherent!
            if (anyMapped && offsetsMatch && _hostPageSharedPa[hostIdx] == (long)alignedPaBase)
            {
                return;
            }

            // Otherwise, materialize a private RW host page (preserving any existing mapped sub-pages) and copy the slice.
            if (!anyMapped)
            {
                ReleaseMixedPageMirrorLocked(pageVa);
                if (!NceDarwinSupport.TryAllocateOverwriteRw(pageVa, _hostPageSize))
                {
                    throw new InvalidOperationException($"NCE failed to commit sub-page host frame at 0x{pageVa:X16}.");
                }

                _hostPageSharedPa[hostIdx] = -1L;
                _permTable.SetMachJitOwned(pageVa, false);
                _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
            }
            else if (_hostPageSharedPa[hostIdx] >= 0)
            {
                int frameLen = (int)_hostPageSize;
                byte[] saved = ArrayPool<byte>.Shared.Rent(frameLen);
                try
                {
                    NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                    new ReadOnlySpan<byte>((void*)pageVa, frameLen).CopyTo(saved.AsSpan(0, frameLen));

                    ReleaseMixedPageMirrorLocked(pageVa);
                    if (!NceDarwinSupport.TryAllocateOverwriteRw(pageVa, _hostPageSize))
                    {
                        throw new InvalidOperationException($"NCE failed to split shared sub-page host frame at 0x{pageVa:X16}.");
                    }

                    saved.AsSpan(0, frameLen).CopyTo(new Span<byte>((void*)pageVa, frameLen));
                    _hostPageSharedPa[hostIdx] = -1L;
                    _permTable.SetMachJitOwned(pageVa, false);
                    _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(saved);
                }
            }
            else if (!_mixedPageRwMirrors.ContainsKey(pageVa))
            {
                NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
            }

            if (_mixedPageRwMirrors.TryGetValue(pageVa, out ulong mirrorVa))
            {
                CopyFromBacking(mirrorVa + (va - pageVa), pa, len);
            }
            else
            {
                CopyFromBacking(va, pa, len);
            }
        }

        private void CopyFromBacking(ulong dstHostAddr, ulong srcPa, ulong length)
        {
            ulong remaining = length;
            ulong curDst = dstHostAddr;
            ulong curPa = srcPa;
            while (remaining > 0)
            {
                int chunk = (int)Math.Min(remaining, int.MaxValue);
                _backingMemory.GetSpan(curPa, chunk).CopyTo(new Span<byte>((void*)curDst, chunk));
                curDst += (ulong)chunk;
                curPa += (ulong)chunk;
                remaining -= (ulong)chunk;
            }
        }

        public override void MapForeign(ulong va, nuint hostPointer, ulong size)
        {
            AssertValidAddressAndSize(va, size);

            if (va < GuestRegionStart || va + size > GuestRegionEnd)
            {
                throw new InvalidMemoryRegionException($"NCE MapForeign out of direct window: va=0x{va:X16}, size=0x{size:X16}");
            }

            if (size == 0)
            {
                return;
            }

            lock (_mapLock)
            {
                ulong hostMask = _hostPageSize - 1;
                ulong alignedStart = BitUtils.AlignDown(va, _hostPageSize);
                ulong alignedEnd = BitUtils.AlignUp(va + size, _hostPageSize);
                bool hostAligned = (va & hostMask) == 0 && ((ulong)hostPointer & hostMask) == 0 && (size & hostMask) == 0;

                if (hostAligned && NceDarwinSupport.TryRemapShared(va, (ulong)hostPointer, size))
                {
                    for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
                    {
                        ReleaseMixedPageMirrorLocked(pageVa);
                        _hostPageSharedPa[_permTable.GetHostPageIndex(pageVa)] = -1L;
                        _permTable.SetMachJitOwned(pageVa, false);
                        _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                    }
                }
                else
                {
                    for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
                    {
                        if (!IsAnyPageMapped(pageVa, _hostPageSize))
                        {
                            ReleaseMixedPageMirrorLocked(pageVa);
                            if (!NceDarwinSupport.TryAllocateOverwriteRw(pageVa, _hostPageSize))
                            {
                                throw new InvalidOperationException($"NCE MapForeign failed to allocate frame at 0x{pageVa:X16}.");
                            }

                            _hostPageSharedPa[_permTable.GetHostPageIndex(pageVa)] = -1L;
                            _permTable.SetMachJitOwned(pageVa, false);
                            _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                        }
                        else if (!_mixedPageRwMirrors.ContainsKey(pageVa))
                        {
                            NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                            _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                        }
                    }

                    WriteBytesMirrorAware(va, new ReadOnlySpan<byte>((void*)hostPointer, checked((int)size)));
                }

                _pages.AddMapping(va, size);
                _permTable.SetGuestRangePermission(va, size, MemoryPermission.ReadAndWrite);

                for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
                {
                    MemoryPermission effective = _permTable.GetEffectiveHostPermission(pageVa, out _, out _);
                    ApplyHostPageProtectionLocked(pageVa, effective);
                }
            }

            Tracking.Map(va, size);
        }

        public void Unmap(ulong va, ulong size)
        {
            AssertValidAddressAndSize(va, size);

            UnmapEvent?.Invoke(va, size);
            Tracking.Unmap(va, size);

            lock (_mapLock)
            {
                _pages.RemoveMapping(va, size);
                PtUnmap(va, size);
                _permTable.ClearGuestRange(va, size);

                ulong alignedStart = BitUtils.AlignDown(va, _hostPageSize);
                ulong alignedEnd = BitUtils.AlignUp(va + size, _hostPageSize);

                for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
                {
                    if (!IsAnyPageMapped(pageVa, _hostPageSize))
                    {
                        ReleaseMixedPageMirrorLocked(pageVa);
                        _hostPageSharedPa[_permTable.GetHostPageIndex(pageVa)] = -1L;
                        ApplyHostPageProtectionLocked(pageVa, MemoryPermission.None);
                    }
                    else
                    {
                        MemoryPermission effective = _permTable.GetEffectiveHostPermission(pageVa, out _, out _);
                        ApplyHostPageProtectionLocked(pageVa, effective);
                    }
                }
            }
        }

        private void PtMap(ulong va, ulong pa, ulong size)
        {
            while (size != 0)
            {
                _pageTable.Map(va, pa);
                va += PageSize;
                pa += PageSize;
                size -= PageSize;
            }
        }

        private void PtUnmap(ulong va, ulong size)
        {
            while (size != 0)
            {
                _pageTable.Unmap(va);
                va += PageSize;
                size -= PageSize;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void* ResolveWritePointerFast(ulong va, int length)
        {
            if (_mixedPageRwMirrors.IsEmpty)
            {
                return (void*)va;
            }

            ulong hostPage = BitUtils.AlignDown(va, _hostPageSize);
            if (_mixedPageRwMirrors.TryGetValue(hostPage, out ulong mirrorVa) &&
                BitUtils.AlignDown(va + (ulong)Math.Max(length - 1, 0), _hostPageSize) == hostPage)
            {
                return (void*)(mirrorVa + (va - hostPage));
            }

            return (void*)va;
        }

        private void WriteBytesMirrorAware(ulong va, ReadOnlySpan<byte> data)
        {
            if (data.Length == 0)
            {
                return;
            }

            if (_mixedPageRwMirrors.IsEmpty)
            {
                data.CopyTo(new Span<byte>((void*)va, data.Length));
                return;
            }

            int offset = 0;
            while (offset < data.Length)
            {
                ulong curVa = va + (ulong)offset;
                ulong hostPage = BitUtils.AlignDown(curVa, _hostPageSize);
                int toPageEnd = (int)(hostPage + _hostPageSize - curVa);
                int chunk = Math.Min(data.Length - offset, toPageEnd);

                ulong dstAddr = _mixedPageRwMirrors.TryGetValue(hostPage, out ulong mirrorVa)
                    ? mirrorVa + (curVa - hostPage)
                    : curVa;

                data.Slice(offset, chunk).CopyTo(new Span<byte>((void*)dstAddr, chunk));
                offset += chunk;
            }
        }

        public override T Read<T>(ulong va)
        {
            try
            {
                AssertMapped(va, (ulong)Unsafe.SizeOf<T>());
                return Unsafe.ReadUnaligned<T>((void*)va);
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }

                return default;
            }
        }

        public override bool TryReadUnsafe(ulong va, int length, out Span<byte> data)
        {
            if (length < 0 || !ValidateAddressAndSize(va, (ulong)length) || !_pages.IsRangeMapped(va, (ulong)length))
            {
                data = default;
                return false;
            }

            data = new Span<byte>((void*)va, length);
            return true;
        }

        public override T ReadTracked<T>(ulong va)
        {
            try
            {
                return base.ReadTracked<T>(va);
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }

                return default;
            }
        }

        public override void Read(ulong va, Span<byte> data)
        {
            try
            {
                AssertMapped(va, (ulong)data.Length);
                new ReadOnlySpan<byte>((void*)va, data.Length).CopyTo(data);
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }
            }
        }

        public override void Write<T>(ulong va, T value)
        {
            try
            {
                int size = Unsafe.SizeOf<T>();
                SignalMemoryTracking(va, (ulong)size, write: true);
                Unsafe.WriteUnaligned(ResolveWritePointerFast(va, size), value);
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }
            }
        }

        public override void Write(ulong va, ReadOnlySpan<byte> data)
        {
            try
            {
                SignalMemoryTracking(va, (ulong)data.Length, write: true);
                WriteBytesMirrorAware(va, data);
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }
            }
        }

        public override void WriteUntracked(ulong va, ReadOnlySpan<byte> data)
        {
            try
            {
                AssertMapped(va, (ulong)data.Length);
                WriteBytesMirrorAware(va, data);
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }
            }
        }

        public override bool WriteWithRedundancyCheck(ulong va, ReadOnlySpan<byte> data)
        {
            try
            {
                SignalMemoryTracking(va, (ulong)data.Length, write: false);
                ReadOnlySpan<byte> existing = new((void*)va, data.Length);
                bool changed = !data.SequenceEqual(existing);
                if (changed)
                {
                    WriteBytesMirrorAware(va, data);
                }

                return changed;
            }
            catch (InvalidMemoryRegionException)
            {
                if (_invalidAccessHandler == null || !_invalidAccessHandler(va))
                {
                    throw;
                }

                return true;
            }
        }

        public override ReadOnlySequence<byte> GetReadOnlySequence(ulong va, int size, bool tracked = false)
        {
            if (tracked)
            {
                SignalMemoryTracking(va, (ulong)size, write: false);
            }
            else
            {
                AssertMapped(va, (ulong)size);
            }

            return new ReadOnlySequence<byte>(new NativeMemoryManager<byte>((nuint)va, size).Memory);
        }

        public override ReadOnlySpan<byte> GetSpan(ulong va, int size, bool tracked = false)
        {
            if (tracked)
            {
                SignalMemoryTracking(va, (ulong)size, write: false);
            }
            else
            {
                AssertMapped(va, (ulong)size);
            }

            return new ReadOnlySpan<byte>((void*)va, size);
        }

        public override WritableRegion GetWritableRegion(ulong va, int size, bool tracked = false)
        {
            if (tracked)
            {
                SignalMemoryTracking(va, (ulong)size, write: true);
            }
            else
            {
                AssertMapped(va, (ulong)size);
            }

            nuint ptr = (nuint)ResolveWritePointerFast(va, size);
            return new WritableRegion(null, va, new NativeMemoryManager<byte>(ptr, size).Memory);
        }

        public ref T GetRef<T>(ulong va) where T : unmanaged
        {
            int size = Unsafe.SizeOf<T>();
            SignalMemoryTracking(va, (ulong)size, write: true);
            return ref Unsafe.AsRef<T>(ResolveWritePointerFast(va, size));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public override bool IsMapped(ulong va) => ValidateAddress(va) && _pages.IsMapped(va);

        public bool IsRangeMapped(ulong va, ulong size)
        {
            AssertValidAddressAndSize(va, size);
            return _pages.IsRangeMapped(va, size);
        }

        public IEnumerable<HostMemoryRange> GetHostRegions(ulong va, ulong size)
        {
            AssertValidAddressAndSize(va, size);
            return Enumerable.Repeat(new HostMemoryRange((nuint)va, size), 1);
        }

        public IEnumerable<MemoryRange> GetPhysicalRegions(ulong va, ulong size)
        {
            int pages = GetPagesCount(va, (uint)size, out va);
            List<MemoryRange> regions = [];

            ulong regionStart = GetPhysicalAddressChecked(va);
            ulong regionSize = PageSize;

            for (int page = 0; page < pages - 1; page++)
            {
                if (!ValidateAddress(va + PageSize))
                {
                    return null;
                }

                ulong newPa = GetPhysicalAddressChecked(va + PageSize);
                if (GetPhysicalAddressChecked(va) + PageSize != newPa)
                {
                    regions.Add(new MemoryRange(regionStart, regionSize));
                    regionStart = newPa;
                    regionSize = 0;
                }

                va += PageSize;
                regionSize += PageSize;
            }

            regions.Add(new MemoryRange(regionStart, regionSize));
            return regions;
        }

        private ulong GetPhysicalAddressChecked(ulong va)
        {
            if (!IsMapped(va))
            {
                ThrowInvalidMemoryRegionException($"NCE not mapped: va=0x{va:X16}");
            }

            return _pageTable.Read(va) + (va & PageMask);
        }

        public override void SignalMemoryTracking(ulong va, ulong size, bool write, bool precise = false, int? exemptId = null)
        {
            AssertValidAddressAndSize(va, size);

            if (precise)
            {
                Tracking.VirtualMemoryEvent(va, size, write, precise: true, exemptId);
                return;
            }

            _pages.SignalMemoryTracking(Tracking, va, size, write, exemptId);
        }

        public void Reprotect(ulong va, ulong size, MemoryPermission protection)
        {
            if (size == 0)
            {
                return;
            }

            lock (_mapLock)
            {
                _permTable.SetGuestRangePermission(va, size, protection);

                ulong start = BitUtils.AlignDown(va, _hostPageSize);
                ulong end = BitUtils.AlignUp(va + size, _hostPageSize);

                for (ulong pageVa = start; pageVa < end; pageVa += _hostPageSize)
                {
                    if (!_permTable.ContainsHostPage(pageVa))
                    {
                        continue;
                    }

                    MemoryPermission effective = _permTable.GetEffectiveHostPermission(pageVa, out _, out _);
                    ApplyHostPageProtectionLocked(pageVa, effective);
                }
            }
        }

        public void TrackingReprotect(ulong va, ulong size, MemoryPermission protection, bool guest)
        {
            if (guest)
            {
                if (size == 0)
                {
                    return;
                }

                // Invoked from inside the POSIX signal handler via Tracking.VirtualMemoryEvent:
                // do NOT acquire _mapLock here — _permTable updates are single-byte atomic operations
                // and executable protection is always preserved under strict W^X.
                ulong start = BitUtils.AlignDown(va, _hostPageSize);
                ulong end = BitUtils.AlignUp(va + size, _hostPageSize);

                for (ulong pageVa = start; pageVa < end; pageVa += _hostPageSize)
                {
                    if (!_permTable.ContainsHostPage(pageVa))
                    {
                        continue;
                    }

                    _permTable.SetHostTrackingPermission(pageVa, protection);
                    MemoryPermission effective = _permTable.GetEffectiveHostPermission(pageVa, out _, out _);

                    if (NceDarwinSupport.TryProtect(pageVa, _hostPageSize, effective))
                    {
                        _permTable.SetAppliedHardwarePermission(pageVa, effective);
                    }
                }
            }
            else
            {
                _pages.TrackingReprotect(va, size, protection);
            }
        }

        public RegionHandle BeginTracking(ulong address, ulong size, int id, RegionFlags flags = RegionFlags.None) =>
            Tracking.BeginTracking(address, size, id, flags);

        public MultiRegionHandle BeginGranularTracking(ulong address, ulong size, IEnumerable<IRegionHandle> handles, ulong granularity, int id, RegionFlags flags = RegionFlags.None) =>
            Tracking.BeginGranularTracking(address, size, handles, granularity, id, flags);

        public SmartMultiRegionHandle BeginSmartGranularTracking(ulong address, ulong size, ulong granularity, int id) =>
            Tracking.BeginSmartGranularTracking(address, size, granularity, id);

        protected override void Destroy()
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;

            if (_signalRegistered)
            {
                NceDarwinSignalHandler.UnregisterManager(this);
                _signalRegistered = false;
            }

            foreach (KeyValuePair<ulong, ulong> pair in _mixedPageRwMirrors)
            {
                NceDarwinSupport.ReleaseMirror(pair.Value, _hostPageSize);
            }

            _mixedPageRwMirrors.Clear();
            NceDarwinSupport.ReleaseDirectVaWindow(WindowBase, WindowSize);
        }

        protected override Memory<byte> GetPhysicalAddressMemory(nuint pa, int size) =>
            _backingMemory.GetMemory(pa, size);

        protected override Span<byte> GetPhysicalAddressSpan(nuint pa, int size) =>
            _backingMemory.GetSpan(pa, size);

        protected override nuint TranslateVirtualAddressChecked(ulong va) =>
            (nuint)GetPhysicalAddressChecked(va);

        protected override nuint TranslateVirtualAddressUnchecked(ulong va) =>
            (nuint)(_pageTable.Read(va) + (va & PageMask));
    }
}
