using ARMeilleure.Memory;
using Ryujinx.Common;
using Ryujinx.Common.Logging;
using Ryujinx.Memory;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// CPU context executing Switch ARM64 NSO code natively on Apple Silicon via MeloSX NCE.
    /// Emits common ARM64 trampolines at the head of <see cref="NceMemoryManager"/>'s 16 MiB patch arena,
    /// verifies live RX + mixed-page RWX execution on the host before launching guest code,
    /// and rewrites each loaded .text segment in-place with iOS Mach JIT ownership promotion.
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
        private int _loggedFirstEntry;
        private bool _disposed;

        public NceCpuContext(NceMemoryManager memory)
        {
            _memory = memory;
            NceExecutionContext.ResetSvcTrace();

            if (!NceDarwinSupport.EnsureInitialized(out string reason))
            {
                throw new PlatformNotSupportedException($"MeloSX NCE Darwin probe failed: {reason}");
            }

            byte[] trampolineBytes = NceTrampolineEmitter.Emit(NceDarwinSupport.TsdByteOffset, out NceTrampolineLayout layout);

            // Append a tiny 2-instruction leaf self-test right after the common trampolines:
            //   movz x0, #0x5358
            //   ret
            int selfTestOffset = trampolineBytes.Length;
            ulong totalTrampolineBytes = (ulong)selfTestOffset + 8UL;

            if (!_memory.TryAllocatePatchArena(totalTrampolineBytes, out ulong trampolineVa, out ulong alignedSize))
            {
                throw new OutOfMemoryException("Failed to allocate NCE common trampoline page inside patch arena.");
            }

            trampolineBytes.CopyTo(new Span<byte>((void*)trampolineVa, trampolineBytes.Length));
            uint* selfTestWords = (uint*)(trampolineVa + (ulong)selfTestOffset);
            selfTestWords[0] = NceArm64Encoder.EncodeMovz(0, 0x5358, 0);
            selfTestWords[1] = NceArm64Encoder.EncodeRet();

            if (!_memory.FinalizePatchArenaRange(trampolineVa, alignedSize, MemoryPermission.ReadAndExecute))
            {
                throw new InvalidOperationException("Failed to protect NCE common trampoline as executable (RX).");
            }

            // Live RX self-test inside the actual NCE Patch Arena before launching any guest code.
            var rxProbeFn = (delegate* unmanaged[Cdecl]<ulong>)(trampolineVa + (ulong)selfTestOffset);
            ulong rxResult = rxProbeFn();
            if (rxResult != 0x5358UL)
            {
                throw new InvalidOperationException($"NCE Patch Arena RX self-test mismatch (expected 0x5358, got 0x{rxResult:X}).");
            }

            // Live mixed-page RWX self-test (required for 16 KiB host pages sharing Switch .text and .data, e.g. rtld).
            VerifyMixedPageRwxExecution();

            _enterGuestVa = trampolineVa + (ulong)layout.EnterGuestOffset;
            _commonSvcVa = trampolineVa + (ulong)layout.CommonSvcOffset;
            _commonBrkVa = trampolineVa + (ulong)layout.CommonBrkOffset;
            _patcher = new NceCodePatcher(NceDarwinSupport.TsdByteOffset, NceDarwinSupport.HostCounterFrequencyHz);

            NceConfig.MarkActive(
                _memory.WindowBase,
                _memory.WindowSize,
                $"Active (1:1 VA 0x{_memory.WindowBase:X}, {_memory.WindowSize / (1024 * 1024 * 1024)} GiB)");

            Logger.Info?.Print(LogClass.Cpu,
                $"MeloSX NCE initialized: window=[0x{_memory.WindowBase:X16}..0x{_memory.WindowEnd:X16}), " +
                $"enter=0x{_enterGuestVa:X16}, svc=0x{_commonSvcVa:X16}, selfTest=RX+RWX OK.");
        }

        private void VerifyMixedPageRwxExecution()
        {
            ulong pageSize = MemoryBlock.GetPageSize();
            if (!_memory.TryAllocatePatchArena(pageSize, out ulong probeVa, out ulong alignedSize))
            {
                throw new OutOfMemoryException("Failed to allocate NCE RWX probe page inside patch arena.");
            }

            uint* words = (uint*)probeVa;
            words[0] = NceArm64Encoder.EncodeMovz(0, 0x5257, 0); // "RW"
            words[1] = NceArm64Encoder.EncodeRet();

            if (!_memory.FinalizePatchArenaRange(probeVa, alignedSize, MemoryPermission.ReadWriteExecute))
            {
                throw new InvalidOperationException("Host OS denied RWX protection on Mach JIT page (W^X enforced); falling back to LightningJIT.");
            }

            Logger.Info?.Print(LogClass.Cpu, $"MeloSX NCE verifying mixed-page RWX execution at 0x{probeVa:X16}...");

            var rwxProbeFn = (delegate* unmanaged[Cdecl]<ulong>)probeVa;
            ulong rwxResult = rwxProbeFn();
            if (rwxResult != 0x5257UL)
            {
                throw new InvalidOperationException($"NCE mixed-page RWX self-test mismatch (expected 0x5257, got 0x{rwxResult:X}).");
            }

            // Also verify writing to data in the same 16 KiB RWX page succeeds without faulting.
            ulong* dataSlot = (ulong*)(probeVa + pageSize - 16);
            *dataSlot = 0x5358_4E43_4552_5758UL;
            if (*dataSlot != 0x5358_4E43_4552_5758UL)
            {
                throw new InvalidOperationException("NCE mixed-page RWX data write verification failed.");
            }
        }

        public IExecutionContext CreateExecutionContext(ExceptionCallbacks exceptionCallbacks)
        {
            return new NceExecutionContext(exceptionCallbacks);
        }

        /// <summary>
        /// Patches a loaded Switch NSO .text segment in-place, promotes its enclosing 16 KiB host pages
        /// to iOS Mach JIT ownership, and applies exact per-4 KiB union permissions (RX or RWX).
        /// Called right after ProcessLoaderHelper writes .text/.rodata/.data and sets section permissions.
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

                // Promote all overlapping 16 KiB host pages to executable-capable iOS Mach JIT memory
                // (preserving adjacent .rodata / .data / .bss bytes) and make temporarily RW for patching.
                if (!_memory.PrepareExecutableRangeForPatching(textStart, textSize))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE failed to prepare executable pages at 0x{textStart:X16} (size=0x{textSize:X}).");
                    return false;
                }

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

                if (!_memory.FinalizePatchArenaRange(patchSectionVa, alignedPatchSize, MemoryPermission.ReadAndExecute))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE failed to mark patch section RX at 0x{patchSectionVa:X16}.");
                    return false;
                }

                if (!_memory.FinalizePatchedCodeRange(textStart, textSize, out int rxPages, out int rwxPages))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE failed to finalize patched .text at 0x{textStart:X16}.");
                    return false;
                }

                _patchedSegments.Add((textStart, textSize));
                NceConfig.RecordPatchStats(in stats);

                Logger.Info?.Print(LogClass.Cpu,
                    $"MeloSX NCE patched .text [0x{textStart:X16}..0x{textStart + textSize:X16}): " +
                    $"SVC={stats.SvcCount}, BRK={stats.BrkCount}, TLS={stats.TlsReadCount + stats.TlsWriteCount}, Timer={stats.TimerCount} " +
                    $"({stats.TotalStubBytes} B stubs, {rxPages} RX + {rwxPages} RWX host pages).");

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

            if (Interlocked.CompareExchange(ref _loggedFirstEntry, 1, 0) == 0)
            {
                Logger.Info?.Print(LogClass.Cpu,
                    $"MeloSX NCE entering first guest thread: pc=0x{address:X16}, sp=0x{native->Sp:X16}, " +
                    $"x0=0x{native->X[0]:X16}, x1=0x{native->X[1]:X16}, tpidrro=0x{(ulong)native->TpidrroEl0:X16}.");
            }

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
