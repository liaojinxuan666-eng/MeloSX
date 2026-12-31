using ARMeilleure.Memory;
using Ryujinx.Common;
using Ryujinx.Common.Logging;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// CPU context executing Switch ARM64 NSO code natively on Apple Silicon via MeloSX NCE.
    /// Emits common ARM64 trampolines at the head of <see cref="NceMemoryManager"/>'s 16 MiB patch arena
    /// and rewrites each loaded .text segment in-place before finalizing it RX.
    /// </summary>
    public sealed unsafe class NceCpuContext : ICpuContext
    {
        private readonly NceMemoryManager _memory;
        private readonly NceCodePatcher _patcher;
        private readonly ulong _enterGuestVa;
        private readonly ulong _commonSvcVa;
        private readonly ulong _commonBrkVa;
        private readonly object _patchLock = new();
        private readonly HashSet<(ulong Start, ulong Size)> _patchedSegments = [];
        private bool _disposed;

        public NceCpuContext(NceMemoryManager memory)
        {
            _memory = memory;

            if (!NceDarwinSupport.EnsureInitialized(out string reason))
            {
                throw new PlatformNotSupportedException($"MeloSX NCE Darwin probe failed: {reason}");
            }

            byte[] trampolineBytes = NceTrampolineEmitter.Emit(NceDarwinSupport.TsdByteOffset, out NceTrampolineLayout layout);

            if (!_memory.TryAllocatePatchArena((ulong)trampolineBytes.Length, out ulong trampolineVa, out ulong alignedSize))
            {
                throw new OutOfMemoryException("Failed to allocate NCE common trampoline page inside patch arena.");
            }

            trampolineBytes.CopyTo(new Span<byte>((void*)trampolineVa, trampolineBytes.Length));

            if (!_memory.FinalizeExecutableRange(trampolineVa, alignedSize, allowRwxFallback: true))
            {
                throw new InvalidOperationException("Failed to protect NCE common trampoline as executable (RX).");
            }

            _enterGuestVa = trampolineVa + (ulong)layout.EnterGuestOffset;
            _commonSvcVa = trampolineVa + (ulong)layout.CommonSvcOffset;
            _commonBrkVa = trampolineVa + (ulong)layout.CommonBrkOffset;
            _patcher = new NceCodePatcher(NceDarwinSupport.TsdByteOffset, NceDarwinSupport.HostCounterFrequencyHz);

            NceConfig.MarkActive(
                _memory.WindowBase,
                _memory.WindowSize,
                $"Active (1:1 VA 0x{_memory.WindowBase:X}, {_memory.WindowSize / (1024 * 1024 * 1024)} GiB)");

            Logger.Info?.Print(LogClass.Cpu,
                $"MeloSX NCE initialized: window=[0x{_memory.WindowBase:X16}..0x{_memory.WindowEnd:X16}), enter=0x{_enterGuestVa:X16}, svc=0x{_commonSvcVa:X16}.");
        }

        public IExecutionContext CreateExecutionContext(ExceptionCallbacks exceptionCallbacks)
        {
            return new NceExecutionContext(exceptionCallbacks);
        }

        /// <summary>
        /// Patches a loaded Switch NSO .text segment in-place and marks it executable (RX).
        /// Called right after ProcessLoaderHelper writes .text into guest memory.
        /// </summary>
        public bool PatchExecutableSegment(ulong textStart, ulong textSize, ulong dataStart = ulong.MaxValue)
        {
            if (textSize == 0 || (textStart & 3) != 0 || (textSize & 3) != 0)
            {
                return true;
            }

            lock (_patchLock)
            {
                if (_patchedSegments.Contains((textStart, textSize)))
                {
                    return true;
                }

                // Ensure .text is temporarily RW while applying in-place ARM64 branch rewrites.
                _memory.Reprotect(textStart, textSize, Ryujinx.Memory.MemoryPermission.ReadAndWrite);

                Span<uint> guestWords = new((void*)textStart, (int)(textSize / 4));
                int requiredPatchBytes = _patcher.ComputeRequiredPatchBytes(guestWords, out _);

                if (!_memory.TryAllocatePatchArena((ulong)requiredPatchBytes, out ulong patchSectionVa, out ulong alignedPatchSize))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE: Patch arena exhausted for segment 0x{textStart:X16} ({textSize} bytes).");
                    return false;
                }

                Span<uint> patchWords = new((void*)patchSectionVa, (int)(alignedPatchSize / 4));
                if (!_patcher.TryPatch(
                        guestWords,
                        textStart,
                        patchWords,
                        patchSectionVa,
                        _commonSvcVa,
                        _commonBrkVa,
                        out NcePatchStats stats,
                        out string failureReason))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE patch failed at 0x{textStart:X16}: {failureReason}");
                    return false;
                }

                if (!_memory.FinalizeExecutableRange(patchSectionVa, alignedPatchSize, allowRwxFallback: true))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE failed to mark patch section RX at 0x{patchSectionVa:X16}.");
                    return false;
                }

                ulong hostPageSize = Ryujinx.Memory.MemoryBlock.GetPageSize();
                ulong textPageEnd = BitUtils.AlignUp(textStart + textSize, hostPageSize);
                bool overlapsDataPage = dataStart < textPageEnd;

                if (overlapsDataPage)
                {
                    // Boundary 16 KiB page shared between .text/.rodata and .data requires RWX on that single page.
                    ulong cleanEnd = BitUtils.AlignDown(dataStart, hostPageSize);
                    if (cleanEnd > textStart && !_memory.FinalizeExecutableRange(textStart, cleanEnd - textStart, allowRwxFallback: true))
                    {
                        return false;
                    }

                    if (!NceDarwinSupport.TryProtect(cleanEnd, hostPageSize, Ryujinx.Memory.MemoryPermission.ReadWriteExecute))
                    {
                        Logger.Warning?.Print(LogClass.Cpu, $"MeloSX NCE: .text/.data 16 KiB boundary page at 0x{cleanEnd:X16} could not be marked RWX.");
                        return false;
                    }

                    NceDarwinSupport.SysIcacheInvalidate((nint)cleanEnd, (nuint)hostPageSize);
                }
                else
                {
                    if (!_memory.FinalizeExecutableRange(textStart, textSize, allowRwxFallback: true))
                    {
                        Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE failed to mark .text RX at 0x{textStart:X16}.");
                        return false;
                    }
                }

                _patchedSegments.Add((textStart, textSize));
                NceConfig.RecordPatchStats(in stats);

                Logger.Info?.Print(LogClass.Cpu,
                    $"MeloSX NCE patched .text [0x{textStart:X16}..0x{textStart + textSize:X16}): " +
                    $"SVC={stats.SvcCount}, BRK={stats.BrkCount}, TLS={stats.TlsReadCount + stats.TlsWriteCount}, Timer={stats.TimerCount} ({stats.TotalStubBytes} B stubs).");

                return true;
            }
        }

        public void Execute(IExecutionContext context, ulong address)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);

            NceExecutionContext nceCtx = (NceExecutionContext)context;
            NceThreadContext* native = nceCtx.NativePtr;
            native->Pc = address;
            native->HostPthread = NceDarwinSupport.GetCurrentPthread();

            NceDarwinSupport.SetCurrentThreadContext(native);
            try
            {
                var enterFn = (delegate* unmanaged[Cdecl]<NceThreadContext*, ulong, void>)_enterGuestVa;
                enterFn(native, address);
            }
            finally
            {
                native->HostPthread = 0;
                NceDarwinSupport.SetCurrentThreadContext(null);
            }
        }

        public void InvalidateCacheRegion(ulong address, ulong size)
        {
            if (size == 0)
            {
                return;
            }

            // Re-patch dynamically generated/modified Switch code (e.g. NROs or guest JIT) if inside NCE window.
            if (address >= _memory.GuestRegionStart && address + size <= _memory.GuestRegionEnd && _memory.IsRangeMapped(address, size))
            {
                NceDarwinSupport.SysIcacheInvalidate((nint)address, (nuint)size);
            }
        }

        public IDiskCacheLoadState LoadDiskCache(string titleIdText, string displayVersion, bool enabled, string cacheSelector)
        {
            // NCE executes native ARM64 directly — zero JIT disk cache load delay!
            return new DummyDiskCacheLoadState();
        }

        public void PrepareCodeRange(ulong address, ulong size)
        {
            // Actual NSO code bytes are written during ProcessLoaderHelper.LoadIntoMemory,
            // which invokes PatchExecutableSegment once .text is populated.
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            NceConfig.ResetTelemetry("Stopped");
        }
    }
}
