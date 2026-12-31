using Ryujinx.Common;
using Ryujinx.Memory;
using System;
using System.Numerics;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Tracks per-4 KiB Nintendo Switch guest page permissions and maps them cleanly onto
    /// 16 KiB Apple Silicon host pages via permission union + executable-preserving GPU tracking.
    ///
    /// Eliminates two fatal 4 KiB / 16 KiB mismatch classes under NCE:
    /// 1. Adjacent 4 KiB guest pages with different permissions (e.g. rtld .text + .data,
    ///    or NSO1 .data/.bss + NSO2 .text, or svcMapMemory borrowed pages next to live heap)
    ///    never strip Write or Execute from neighbors sharing the same 16 KiB host page.
    /// 2. GPU MemoryTracking restrictions never strip Execute from host pages holding
    ///    patched NCE code, and never cause infinite SIGBUS retry loops on non-tracking faults.
    /// </summary>
    public sealed class NcePagePermissionTable
    {
        public const ulong GuestPageSize = 4096;
        public const int GuestPageShift = 12;

        public const byte PermNone = 0;
        public const byte PermRead = 1;
        public const byte PermWrite = 2;
        public const byte PermExecute = 4;
        public const byte PermRwxMask = PermRead | PermWrite | PermExecute;
        public const byte FlagPatchedCode = 8;

        public const byte TrackMaskNone = 0;
        public const byte TrackMaskRead = PermRead;
        public const byte TrackMaskRw = PermRead | PermWrite;

        private const byte HostFlagAppliedMask = 0x0F;
        private const byte HostFlagAppliedUnknown = 0x0F;
        private const byte HostFlagMachJitOwned = 0x10;
        private const byte HostFlagRepairedOnce = 0x20;

        private readonly ulong _guestRegionStart;
        private readonly ulong _guestRegionEnd;
        private readonly ulong _hostPageSize;
        private readonly int _hostPageShift;
        private readonly int _subPagesPerHostPage;

        // 4 bits per 4 KiB guest page (2 pages per byte): [bit 3: PatchedCode | bit 2: X | bit 1: W | bit 0: R].
        private readonly byte[] _guestNibbles;

        // Per-16 KiB host page GPU tracking permission cap (TrackMaskNone / TrackMaskRead / TrackMaskRw).
        private readonly byte[] _hostTrackingMask;

        // Per-16 KiB host page state flags (applied RWX nibble + MachJitOwned + RepairedOnce).
        private readonly byte[] _hostFlags;

        public ulong HostPageSize => _hostPageSize;
        public int HostPageCount => _hostTrackingMask.Length;
        public bool StrictWx { get; }

        public NcePagePermissionTable(ulong guestRegionStart, ulong guestRegionSize, ulong hostPageSize, bool strictWx = false)
        {
            if (hostPageSize < GuestPageSize || (hostPageSize & (hostPageSize - 1)) != 0)
            {
                throw new ArgumentOutOfRangeException(nameof(hostPageSize), "Host page size must be a power of two >= 4096.");
            }

            if ((guestRegionStart & (hostPageSize - 1)) != 0 || (guestRegionSize & (hostPageSize - 1)) != 0)
            {
                throw new ArgumentException("Guest region start and size must be aligned to hostPageSize.");
            }

            _guestRegionStart = guestRegionStart;
            _guestRegionEnd = guestRegionStart + guestRegionSize;
            _hostPageSize = hostPageSize;
            _hostPageShift = BitOperations.TrailingZeroCount(hostPageSize);
            _subPagesPerHostPage = (int)(hostPageSize >> GuestPageShift);
            StrictWx = strictWx;

            int guestPages = checked((int)(guestRegionSize >> GuestPageShift));
            int hostPages = checked((int)(guestRegionSize >> _hostPageShift));

            _guestNibbles = new byte[(guestPages + 1) >> 1];
            _hostTrackingMask = new byte[hostPages];
            _hostFlags = new byte[hostPages];

            Array.Fill(_hostTrackingMask, TrackMaskRw);
            Array.Fill(_hostFlags, HostFlagAppliedUnknown);
        }

        public static byte ToRwxBits(MemoryPermission permission) => permission switch
        {
            MemoryPermission.None => PermNone,
            MemoryPermission.Read => PermRead,
            MemoryPermission.ReadAndWrite => PermRead | PermWrite,
            MemoryPermission.ReadAndExecute => PermRead | PermExecute,
            MemoryPermission.ReadWriteExecute => PermRead | PermWrite | PermExecute,
            MemoryPermission.Execute => PermRead | PermExecute,
            _ => PermRead | PermWrite,
        };

        public static byte ToTrackingMask(MemoryPermission permission) => permission switch
        {
            MemoryPermission.None => TrackMaskNone,
            MemoryPermission.Read => TrackMaskRead,
            MemoryPermission.ReadAndExecute => TrackMaskRead,
            _ => TrackMaskRw,
        };

        /// <summary>
        /// Computes the exact hardware protection to apply to a 16 KiB host page from:
        /// - the bitwise OR of all 4 KiB guest page permissions inside the host page,
        /// - the active GPU tracking restriction on that host page, and
        /// - whether any 4 KiB sub-page contains patched NCE executable code.
        /// Under <paramref name="strictWx"/> (iOS 18.5+ where XNU silently downgrades RWX to RW),
        /// executable host pages ALWAYS stay strictly <c>r-x</c> while writable neighbor sub-pages
        /// are serviced via a dual-mapped <c>rw-</c> mirror + store-trap emulation.
        /// </summary>
        public static MemoryPermission ComputeEffectiveHostPermission(
            byte unionGuestRwx,
            byte trackingMask,
            bool hasPatchedCode,
            bool strictWx = false)
        {
            bool isExecutable = hasPatchedCode || (unionGuestRwx & PermExecute) != 0;

            if (isExecutable)
            {
                if (strictWx)
                {
                    return MemoryPermission.ReadAndExecute;
                }

                // ARM64 instruction fetches on iOS require Read + Execute.
                // Never strip Execute from a host page containing executable guest code.
                bool allowWrite = (unionGuestRwx & PermWrite) != 0 && (trackingMask & PermWrite) != 0;
                return allowWrite
                    ? MemoryPermission.ReadWriteExecute
                    : MemoryPermission.ReadAndExecute;
            }

            byte masked = (byte)(unionGuestRwx & trackingMask);
            if ((masked & PermWrite) != 0)
            {
                return MemoryPermission.ReadAndWrite;
            }

            if ((masked & PermRead) != 0)
            {
                return MemoryPermission.Read;
            }

            return MemoryPermission.None;
        }

        public bool ContainsHostPage(ulong va) => va >= _guestRegionStart && va < _guestRegionEnd;

        public int GetHostPageIndex(ulong va) => (int)((va - _guestRegionStart) >> _hostPageShift);

        public bool IsGuestPageWritable(ulong va)
        {
            if (va < _guestRegionStart || va >= _guestRegionEnd)
            {
                return false;
            }

            int guestIdx = (int)((va - _guestRegionStart) >> GuestPageShift);
            return (ReadGuestNibble(guestIdx) & PermWrite) != 0;
        }

        public bool IsHostPageMixedExecutableAndWritable(ulong hostPageVa)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return false;
            }

            GetHostPageUnionByIndex(GetHostPageIndex(hostPageVa), out byte unionRwx, out bool hasPatched);
            return (hasPatched || (unionRwx & PermExecute) != 0) && (unionRwx & PermWrite) != 0;
        }

        private byte ReadGuestNibble(int guestPageIndex)
        {
            byte packed = Volatile.Read(ref _guestNibbles[guestPageIndex >> 1]);
            return (guestPageIndex & 1) == 0
                ? (byte)(packed & 0x0F)
                : (byte)(packed >> 4);
        }

        private void WriteGuestNibble(int guestPageIndex, byte nibble)
        {
            int byteIndex = guestPageIndex >> 1;
            byte cur = _guestNibbles[byteIndex];
            byte updated = (guestPageIndex & 1) == 0
                ? (byte)((cur & 0xF0) | (nibble & 0x0F))
                : (byte)((cur & 0x0F) | ((nibble & 0x0F) << 4));
            Volatile.Write(ref _guestNibbles[byteIndex], updated);
        }

        /// <summary>
        /// Sets the 4 KiB guest permissions for <c>[va, va + size)</c>, preserving any sticky
        /// <see cref="FlagPatchedCode"/> bit unless explicitly cleared on unmap.
        /// </summary>
        public void SetGuestRangePermission(ulong va, ulong size, MemoryPermission permission, bool markPatchedCode = false)
        {
            if (size == 0)
            {
                return;
            }

            ulong start = Math.Max(BitUtils.AlignDown(va, GuestPageSize), _guestRegionStart);
            ulong end = Math.Min(BitUtils.AlignUp(va + size, GuestPageSize), _guestRegionEnd);
            if (start >= end)
            {
                return;
            }

            byte rwx = ToRwxBits(permission);
            int firstPage = (int)((start - _guestRegionStart) >> GuestPageShift);
            int lastPage = (int)((end - _guestRegionStart) >> GuestPageShift);

            for (int p = firstPage; p < lastPage; p++)
            {
                byte existingFlags = (byte)(ReadGuestNibble(p) & FlagPatchedCode);
                byte next = (byte)(rwx | existingFlags | (markPatchedCode ? FlagPatchedCode : 0));
                WriteGuestNibble(p, next);
            }

            int firstHost = (int)((BitUtils.AlignDown(start, _hostPageSize) - _guestRegionStart) >> _hostPageShift);
            int lastHost = (int)((BitUtils.AlignUp(end, _hostPageSize) - _guestRegionStart) >> _hostPageShift);
            for (int h = firstHost; h < lastHost; h++)
            {
                byte flags = _hostFlags[h];
                flags &= unchecked((byte)~HostFlagRepairedOnce);
                Volatile.Write(ref _hostFlags[h], flags);
            }
        }

        /// <summary>
        /// Clears 4 KiB guest permission entries for an unmapped range. Resets host tracking
        /// mask to unrestricted whenever an entire host page becomes unmapped.
        /// </summary>
        public void ClearGuestRange(ulong va, ulong size)
        {
            if (size == 0)
            {
                return;
            }

            ulong start = Math.Max(BitUtils.AlignDown(va, GuestPageSize), _guestRegionStart);
            ulong end = Math.Min(BitUtils.AlignUp(va + size, GuestPageSize), _guestRegionEnd);
            if (start >= end)
            {
                return;
            }

            int firstPage = (int)((start - _guestRegionStart) >> GuestPageShift);
            int lastPage = (int)((end - _guestRegionStart) >> GuestPageShift);
            for (int p = firstPage; p < lastPage; p++)
            {
                WriteGuestNibble(p, 0);
            }

            int firstHost = (int)((BitUtils.AlignDown(start, _hostPageSize) - _guestRegionStart) >> _hostPageShift);
            int lastHost = (int)((BitUtils.AlignUp(end, _hostPageSize) - _guestRegionStart) >> _hostPageShift);
            for (int h = firstHost; h < lastHost; h++)
            {
                GetHostPageUnionByIndex(h, out byte unionRwx, out bool hasPatched);
                byte flags = _hostFlags[h];
                flags &= unchecked((byte)~HostFlagRepairedOnce);
                if (unionRwx == 0 && !hasPatched)
                {
                    Volatile.Write(ref _hostTrackingMask[h], TrackMaskRw);
                    // Clear MachJitOwned because an unmapped host page may later be remapped fresh.
                    flags &= unchecked((byte)~HostFlagMachJitOwned);
                }
                Volatile.Write(ref _hostFlags[h], flags);
            }
        }

        public void SetHostTrackingPermission(ulong hostPageVa, MemoryPermission trackingPermission)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return;
            }

            int h = GetHostPageIndex(hostPageVa);
            byte mask = ToTrackingMask(trackingPermission);
            Volatile.Write(ref _hostTrackingMask[h], mask);

            byte flags = _hostFlags[h];
            flags &= unchecked((byte)~HostFlagRepairedOnce);
            Volatile.Write(ref _hostFlags[h], flags);
        }

        public byte GetHostTrackingMask(ulong hostPageVa)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return TrackMaskRw;
            }

            return Volatile.Read(ref _hostTrackingMask[GetHostPageIndex(hostPageVa)]);
        }

        public MemoryPermission GetEffectiveHostPermission(ulong hostPageVa, out byte unionGuestRwx, out bool hasPatchedCode)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                unionGuestRwx = 0;
                hasPatchedCode = false;
                return MemoryPermission.None;
            }

            int h = GetHostPageIndex(hostPageVa);
            GetHostPageUnionByIndex(h, out unionGuestRwx, out hasPatchedCode);
            byte trackingMask = Volatile.Read(ref _hostTrackingMask[h]);
            return ComputeEffectiveHostPermission(unionGuestRwx, trackingMask, hasPatchedCode, StrictWx);
        }

        private void GetHostPageUnionByIndex(int hostPageIndex, out byte unionGuestRwx, out bool hasPatchedCode)
        {
            int firstGuest = hostPageIndex * _subPagesPerHostPage;
            byte union = 0;
            bool patched = false;

            for (int i = 0; i < _subPagesPerHostPage; i++)
            {
                byte nibble = ReadGuestNibble(firstGuest + i);
                union |= (byte)(nibble & PermRwxMask);
                if ((nibble & FlagPatchedCode) != 0)
                {
                    patched = true;
                }
            }

            unionGuestRwx = union;
            hasPatchedCode = patched;
        }

        public bool IsMachJitOwned(ulong hostPageVa)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return false;
            }

            return (Volatile.Read(ref _hostFlags[GetHostPageIndex(hostPageVa)]) & HostFlagMachJitOwned) != 0;
        }

        public void SetMachJitOwned(ulong hostPageVa, bool owned)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return;
            }

            int h = GetHostPageIndex(hostPageVa);
            byte flags = _hostFlags[h];
            if (owned)
            {
                flags |= HostFlagMachJitOwned;
            }
            else
            {
                flags &= unchecked((byte)~HostFlagMachJitOwned);
            }

            // Reallocation resets hardware protection to RW, so mark applied state as RW.
            flags = (byte)((flags & ~HostFlagAppliedMask) | (PermRead | PermWrite));
            Volatile.Write(ref _hostFlags[h], flags);
        }

        public byte GetAppliedHardwareRwx(ulong hostPageVa)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return HostFlagAppliedUnknown;
            }

            return (byte)(Volatile.Read(ref _hostFlags[GetHostPageIndex(hostPageVa)]) & HostFlagAppliedMask);
        }

        public void SetAppliedHardwarePermission(ulong hostPageVa, MemoryPermission permission)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return;
            }

            int h = GetHostPageIndex(hostPageVa);
            byte rwx = ToRwxBits(permission);
            byte flags = (byte)((_hostFlags[h] & ~HostFlagAppliedMask) | (rwx & HostFlagAppliedMask));
            Volatile.Write(ref _hostFlags[h], flags);
        }

        public void MarkAppliedUnknown(ulong hostPageVa)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return;
            }

            int h = GetHostPageIndex(hostPageVa);
            byte flags = (byte)((_hostFlags[h] & ~HostFlagAppliedMask) | HostFlagAppliedUnknown);
            Volatile.Write(ref _hostFlags[h], flags);
        }

        /// <summary>
        /// Atomically checks and sets a one-shot non-tracking fault repair guard for a host page
        /// so <see cref="NceMemoryManager"/> can recover from a transient protection race once
        /// without ever entering an infinite SIGBUS loop.
        /// </summary>
        public bool TryConsumeOneShotRepair(ulong hostPageVa)
        {
            if (!ContainsHostPage(hostPageVa))
            {
                return false;
            }

            int h = GetHostPageIndex(hostPageVa);
            byte cur = Volatile.Read(ref _hostFlags[h]);
            if ((cur & HostFlagRepairedOnce) != 0)
            {
                return false;
            }

            Volatile.Write(ref _hostFlags[h], (byte)(cur | HostFlagRepairedOnce));
            return true;
        }
    }
}
