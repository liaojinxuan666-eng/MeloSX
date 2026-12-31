using ARMeilleure.Memory;
using Ryujinx.Common;
using Ryujinx.Common.Logging;
using Ryujinx.Common.Memory;
using Ryujinx.Cpu.Signal;
using Ryujinx.Memory;
using Ryujinx.Memory.Range;
using Ryujinx.Memory.Tracking;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// 1:1 Direct Host-VA memory manager for MeloSX ARM64 NCE on iOS/macOS.
    /// Reserves a contiguous 2 MiB-aligned host VA window inside Switch's 39-bit ceiling (&lt; 512 GiB):
    ///   [WindowBase, GuestRegionStart)   = 16 MiB NCE Trampoline &amp; Patch Arena (guaranteed within +-128 MiB of .text)
    ///   [GuestRegionStart, WindowEnd)    = 1:1 Guest Virtual Address Space (guest_va == host_va)
    /// Supports zero-copy 16 KiB-aligned mach_vm_remap, coherent sub-16 KiB shared-memory mappings,
    /// per-4 KiB guest permission unions across 16 KiB Apple Silicon host pages, iOS Mach JIT
    /// ownership promotion for executable pages, and loop-safe GPU write-tracking via <see cref="NativeSignalHandler"/>.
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
        private readonly MemoryEhMeilleure.TrackingEventDelegate _trackingDelegate;
        private readonly ulong _hostPageSize;
        private readonly object _patchArenaLock = new();
        private readonly object _mapLock = new();
        private ulong _patchArenaCursor;
        private bool _signalRegistered;
        private bool _disposed;

        public ulong WindowBase { get; }
        public ulong WindowSize { get; }
        public ulong WindowEnd => WindowBase + WindowSize;
        public ulong GuestRegionStart => WindowBase + PatchArenaSize;
        public ulong GuestRegionEnd => WindowEnd;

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

            _pageTable = new PageTable<ulong>();
            _pages = new ManagedPageFlags(asBits);
            _permTable = new NcePagePermissionTable(GuestRegionStart, GuestRegionEnd - GuestRegionStart, _hostPageSize);
            _hostPageSharedPa = new long[_permTable.HostPageCount];
            Array.Fill(_hostPageSharedPa, -1L);

            Tracking = new MemoryTracking(this, (int)_hostPageSize, invalidAccessHandler);
            _trackingDelegate = HandleSignalTrackingEvent;

            NativeSignalHandler.InitializeSignalHandler();
            _signalRegistered = NativeSignalHandler.AddTrackedRegion(
                (nuint)GuestRegionStart,
                (nuint)GuestRegionEnd,
                Marshal.GetFunctionPointerForDelegate(_trackingDelegate));

            if (!_signalRegistered)
            {
                throw new InvalidOperationException("Failed to register NCE memory tracking signal region.");
            }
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
        /// (allocated via iOS Mach JIT ownership workaround so RX and RWX both work cleanly).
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
        /// Finalizes a Patch Arena range (trampolines or stub sections) as executable (RX).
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
        /// flushes the ARM64 instruction cache, and applies each enclosing 16 KiB host page's exact
        /// union permission (RX for pure code pages, RWX for mixed .text+.data boundary pages).
        /// </summary>
        public bool FinalizePatchedCodeRange(ulong va, ulong size, out int rxPages, out int rwxPages)
        {
            rxPages = 0;
            rwxPages = 0;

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

                    if (effective == MemoryPermission.ReadWriteExecute)
                    {
                        rwxPages++;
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

            if (!NceDarwinSupport.TryReallocateExecutablePreservingContents(hostPageVa, _hostPageSize))
            {
                return false;
            }

            int hostIdx = _permTable.GetHostPageIndex(hostPageVa);
            _hostPageSharedPa[hostIdx] = -1L;
            _permTable.SetMachJitOwned(hostPageVa, true);
            return true;
        }

        private bool ApplyHostPageProtectionLocked(ulong hostPageVa, MemoryPermission effective, bool forceApply = false)
        {
            if (!_permTable.ContainsHostPage(hostPageVa))
            {
                return false;
            }

            byte targetRwx = NcePagePermissionTable.ToRwxBits(effective);
            if (!forceApply && _permTable.GetAppliedHardwareRwx(hostPageVa) == targetRwx)
            {
                return true;
            }

            // On iOS, any guest host page acquiring Execute permission must be backed by Mach JIT ownership.
            if ((targetRwx & NcePagePermissionTable.PermExecute) != 0 && !_permTable.IsMachJitOwned(hostPageVa))
            {
                if (!PromoteHostPageToMachJitLocked(hostPageVa))
                {
                    Logger.Warning?.Print(LogClass.Cpu,
                        $"MeloSX NCE failed to promote host page 0x{hostPageVa:X16} to Mach JIT ownership before setting {effective}.");
                }
            }

            if ((targetRwx & NcePagePermissionTable.PermExecute) != 0)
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

        private ulong HandleSignalTrackingEvent(ulong offsetFromGuestStart, ulong size, bool write)
        {
            ulong guestVa = GuestRegionStart + offsetFromGuestStart;
            ulong hostPageVa = BitUtils.AlignDown(guestVa, _hostPageSize);

            if (!_permTable.ContainsHostPage(hostPageVa))
            {
                return 0;
            }

            byte trackingMask = _permTable.GetHostTrackingMask(hostPageVa);

            // Case 1: Genuine GPU tracking restriction is active on this host page.
            if (trackingMask != NcePagePermissionTable.TrackMaskRw)
            {
                ulong alignedEnd = BitUtils.AlignUp(guestVa + size, _hostPageSize);
                if (Tracking.VirtualMemoryEvent(hostPageVa, alignedEnd - hostPageVa, write))
                {
                    return guestVa;
                }

                return 0;
            }

            // Case 2: No GPU tracking restriction on this page!
            // Allow at most ONE transient-race repair if the page is mapped and has non-None effective permissions,
            // preventing any possibility of an infinite SIGBUS loop.
            MemoryPermission effective = _permTable.GetEffectiveHostPermission(hostPageVa, out byte unionRwx, out bool hasPatched);
            if (effective != MemoryPermission.None && _permTable.TryConsumeOneShotRepair(hostPageVa))
            {
                if ((NcePagePermissionTable.ToRwxBits(effective) & NcePagePermissionTable.PermExecute) != 0)
                {
                    NceDarwinSupport.SysIcacheInvalidate((nint)hostPageVa, (nuint)_hostPageSize);
                }

                if (NceDarwinSupport.TryProtect(hostPageVa, _hostPageSize, effective))
                {
                    _permTable.SetAppliedHardwarePermission(hostPageVa, effective);
                    return guestVa;
                }
            }

            // Unhandled guest memory/execution fault — log once and return 0 so NativeSignalHandler
            // chains cleanly to the crash handler instead of spinning forever.
            Logger.Error?.Print(LogClass.Cpu,
                $"MeloSX NCE unhandled guest fault: va=0x{guestVa:X16}, write={write}, mapped={IsMapped(guestVa)}, " +
                $"unionRwx=0x{unionRwx:X}, patched={hasPatched}, applied=0x{_permTable.GetAppliedHardwareRwx(hostPageVa):X}, effective={effective}.");
            return 0;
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

                // Re-apply effective protection on enclosing host pages (preserving Execute if a neighbor sub-page is code!).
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
                // Detach from shared backing into a private copy so we never overwrite unrelated _backingMemory bytes.
                int frameLen = (int)_hostPageSize;
                byte[] saved = ArrayPool<byte>.Shared.Rent(frameLen);
                try
                {
                    NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                    new ReadOnlySpan<byte>((void*)pageVa, frameLen).CopyTo(saved.AsSpan(0, frameLen));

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
            else
            {
                // Ensure temporarily writable for copy (caller restores union permission right after).
                NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
            }

            CopyFromBacking(va, pa, len);
        }

        private void CopyFromBacking(ulong dstVa, ulong srcPa, ulong length)
        {
            ulong remaining = length;
            ulong curVa = dstVa;
            ulong curPa = srcPa;
            while (remaining > 0)
            {
                int chunk = (int)Math.Min(remaining, int.MaxValue);
                _backingMemory.GetSpan(curPa, chunk).CopyTo(new Span<byte>((void*)curVa, chunk));
                curVa += (ulong)chunk;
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
                            if (!NceDarwinSupport.TryAllocateOverwriteRw(pageVa, _hostPageSize))
                            {
                                throw new InvalidOperationException($"NCE MapForeign failed to allocate frame at 0x{pageVa:X16}.");
                            }

                            _hostPageSharedPa[_permTable.GetHostPageIndex(pageVa)] = -1L;
                            _permTable.SetMachJitOwned(pageVa, false);
                        }
                        else
                        {
                            NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                        }

                        _permTable.SetAppliedHardwarePermission(pageVa, MemoryPermission.ReadAndWrite);
                    }

                    ulong remaining = size;
                    ulong curVa = va;
                    ulong curSrc = (ulong)hostPointer;
                    while (remaining > 0)
                    {
                        int chunk = (int)Math.Min(remaining, int.MaxValue);
                        new ReadOnlySpan<byte>((void*)curSrc, chunk).CopyTo(new Span<byte>((void*)curVa, chunk));
                        curVa += (ulong)chunk;
                        curSrc += (ulong)chunk;
                        remaining -= (ulong)chunk;
                    }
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
                SignalMemoryTracking(va, (ulong)Unsafe.SizeOf<T>(), write: true);
                Unsafe.WriteUnaligned((void*)va, value);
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
                data.CopyTo(new Span<byte>((void*)va, data.Length));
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
                data.CopyTo(new Span<byte>((void*)va, data.Length));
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
                Span<byte> target = new((void*)va, data.Length);
                bool changed = !data.SequenceEqual(target);
                if (changed)
                {
                    data.CopyTo(target);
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

            return new WritableRegion(null, va, new NativeMemoryManager<byte>((nuint)va, size).Memory);
        }

        public ref T GetRef<T>(ulong va) where T : unmanaged
        {
            SignalMemoryTracking(va, (ulong)Unsafe.SizeOf<T>(), write: true);
            return ref Unsafe.AsRef<T>((void*)va);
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

                // NOTE: TrackingReprotect can be invoked from inside the POSIX signal handler
                // (via Tracking.VirtualMemoryEvent), so do NOT acquire _mapLock here — _permTable
                // updates are single-byte atomic operations and executable protection is preserved.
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
                NativeSignalHandler.RemoveTrackedRegion((nuint)GuestRegionStart);
                _signalRegistered = false;
            }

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
