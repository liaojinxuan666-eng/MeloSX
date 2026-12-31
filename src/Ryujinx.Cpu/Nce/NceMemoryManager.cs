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
    /// Supports both zero-copy 16 KiB-aligned mach_vm_remap and safe 4 KiB sub-page mappings,
    /// plus GPU write-tracking via <see cref="NativeSignalHandler"/>.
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
        private readonly MemoryEhMeilleure.TrackingEventDelegate _trackingDelegate;
        private readonly ulong _hostPageSize;
        private readonly object _patchArenaLock = new();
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
            ulong addressSpaceSize,
            InvalidAccessHandler invalidAccessHandler)
        {
            _backingMemory = backingMemory;
            _invalidAccessHandler = invalidAccessHandler;
            WindowBase = windowBase;
            WindowSize = windowSize;
            _hostPageSize = MemoryBlock.GetPageSize();
            _patchArenaCursor = WindowBase;

            // AddressSpaceSize covers up to WindowEnd so ValidateAddress accepts guest VAs inside [GuestRegionStart, WindowEnd).
            ulong effectiveEnd = Math.Max(addressSpaceSize, WindowEnd);
            ulong asSize = PageSize;
            int asBits = PageBits;

            while (asSize < effectiveEnd)
            {
                asSize <<= 1;
                asBits++;
            }

            AddressSpaceSize = asSize;
            AddressSpaceBits = asBits;

            _pageTable = new PageTable<ulong>();
            _pages = new ManagedPageFlags(asBits);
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
                manager = new NceMemoryManager(backingMemory, hostBase, actualSize, requestedAddressSpaceSize, invalidAccessHandler);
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
        /// Reserves a host-page-aligned slice inside the 16 MiB NCE Patch Arena (writable until finalized as RX).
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
                if (!NceDarwinSupport.TryAllocateOverwriteRw(targetVa, alignedSize))
                {
                    return false;
                }

                _patchArenaCursor += alignedSize;
                va = targetVa;
                return true;
            }
        }

        public bool FinalizeExecutableRange(ulong va, ulong size, bool allowRwxFallback = false)
        {
            ulong start = BitUtils.AlignDown(va, _hostPageSize);
            ulong end = BitUtils.AlignUp(va + size, _hostPageSize);
            ulong alignedSize = end - start;

            NceDarwinSupport.SysIcacheInvalidate((nint)start, (nuint)alignedSize);

            if (NceDarwinSupport.TryProtect(start, alignedSize, MemoryPermission.ReadAndExecute))
            {
                return true;
            }

            if (allowRwxFallback && NceDarwinSupport.TryProtect(start, alignedSize, MemoryPermission.ReadWriteExecute))
            {
                return true;
            }

            return false;
        }

        private ulong HandleSignalTrackingEvent(ulong offsetFromGuestStart, ulong size, bool write)
        {
            ulong guestVa = GuestRegionStart + offsetFromGuestStart;
            ulong alignedStart = BitUtils.AlignDown(guestVa, _hostPageSize);
            ulong alignedEnd = BitUtils.AlignUp(guestVa + size, _hostPageSize);
            ulong alignedSize = alignedEnd - alignedStart;

            if (Tracking.VirtualMemoryEvent(alignedStart, alignedSize, write))
            {
                return guestVa;
            }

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

            ulong hostMask = _hostPageSize - 1;
            bool hostAligned = (va & hostMask) == 0 && (pa & hostMask) == 0 && (size & hostMask) == 0;

            if (hostAligned)
            {
                ulong srcAddr = (ulong)_backingMemory.Pointer + pa;
                if (!NceDarwinSupport.TryRemapShared(va, srcAddr, size))
                {
                    // Safe fallback: commit RW anonymous pages and copy initial backing data.
                    if (!NceDarwinSupport.TryAllocateOverwriteRw(va, size))
                    {
                        throw new InvalidOperationException($"NCE failed to map aligned region va=0x{va:X16}, size=0x{size:X16}.");
                    }

                    _backingMemory.GetSpan(pa, (int)size).CopyTo(new Span<byte>((void*)va, (int)size));
                }
            }
            else
            {
                // Sub-16 KiB guest mapping: ensure enclosing 16 KiB host pages are RW and copy backing slice.
                ulong alignedStart = BitUtils.AlignDown(va, _hostPageSize);
                ulong alignedEnd = BitUtils.AlignUp(va + size, _hostPageSize);

                for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
                {
                    if (!IsAnyPageMapped(pageVa, _hostPageSize))
                    {
                        if (!NceDarwinSupport.TryAllocateOverwriteRw(pageVa, _hostPageSize))
                        {
                            throw new InvalidOperationException($"NCE failed to commit sub-page host frame at 0x{pageVa:X16}.");
                        }
                    }
                    else
                    {
                        NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.ReadAndWrite);
                    }
                }

                // Copy any non-zero backing bytes into the direct host view.
                ulong remaining = size;
                ulong curVa = va;
                ulong curPa = pa;
                while (remaining > 0)
                {
                    int chunk = (int)Math.Min(remaining, int.MaxValue);
                    _backingMemory.GetSpan(curPa, chunk).CopyTo(new Span<byte>((void*)curVa, chunk));
                    curVa += (ulong)chunk;
                    curPa += (ulong)chunk;
                    remaining -= (ulong)chunk;
                }
            }

            _pages.AddMapping(va, size);
            PtMap(va, pa, size);
            Tracking.Map(va, size);
        }

        public void Unmap(ulong va, ulong size)
        {
            AssertValidAddressAndSize(va, size);

            UnmapEvent?.Invoke(va, size);
            Tracking.Unmap(va, size);

            _pages.RemoveMapping(va, size);
            PtUnmap(va, size);

            ulong alignedStart = BitUtils.AlignDown(va, _hostPageSize);
            ulong alignedEnd = BitUtils.AlignUp(va + size, _hostPageSize);

            for (ulong pageVa = alignedStart; pageVa < alignedEnd; pageVa += _hostPageSize)
            {
                if (!IsAnyPageMapped(pageVa, _hostPageSize))
                {
                    NceDarwinSupport.TryProtect(pageVa, _hostPageSize, MemoryPermission.None);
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
            ulong start = BitUtils.AlignDown(va, _hostPageSize);
            ulong end = BitUtils.AlignUp(va + size, _hostPageSize);
            NceDarwinSupport.TryProtect(start, end - start, protection);
        }

        public void TrackingReprotect(ulong va, ulong size, MemoryPermission protection, bool guest)
        {
            if (guest)
            {
                ulong start = BitUtils.AlignDown(va, _hostPageSize);
                ulong end = BitUtils.AlignUp(va + size, _hostPageSize);
                NceDarwinSupport.TryProtect(start, end - start, protection);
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
