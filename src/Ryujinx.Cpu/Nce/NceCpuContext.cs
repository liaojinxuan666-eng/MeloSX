using ARMeilleure.Memory;
using Ryujinx.Common;
using Ryujinx.Common.Logging;
using Ryujinx.Memory;
using System;
using System.Collections.Generic;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// CPU context executing Switch ARM64 NSO code natively on Apple Silicon via MeloSX NCE.
    /// Emits common ARM64 trampolines at the head of <see cref="NceMemoryManager"/>'s 16 MiB patch arena,
    /// verifies strict-W^X <c>r-x</c> execution + dual-mapped <c>rw-</c> mirror SIGBUS store emulation
    /// live before launching guest code, and patches each loaded .text segment in-place.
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

            // 1. Live RX self-test inside the actual NCE Patch Arena before launching any guest code.
            var rxProbeFn = (delegate* unmanaged[Cdecl]<ulong>)(trampolineVa + (ulong)selfTestOffset);
            ulong rxResult = rxProbeFn();
            if (rxResult != 0x5358UL)
            {
                throw new InvalidOperationException($"NCE Patch Arena RX self-test mismatch (expected 0x5358, got 0x{rxResult:X}).");
            }

            // 2. Live strict-W^X dual-mapped RW mirror + SIGBUS store-trap self-test (no RWX ever requested!).
            VerifyStrictWxDualMirrorTrap();

            _enterGuestVa = trampolineVa + (ulong)layout.EnterGuestOffset;
            _commonSvcVa = trampolineVa + (ulong)layout.CommonSvcOffset;
            _commonBrkVa = trampolineVa + (ulong)layout.CommonBrkOffset;
            _patcher = new NceCodePatcher(NceDarwinSupport.TsdByteOffset, NceDarwinSupport.HostCounterFrequencyHz);

            NceConfig.MarkActive(
                _memory.WindowBase,
                _memory.WindowSize,
                $"Active (1:1 VA 0x{_memory.WindowBase:X}, {_memory.WindowSize / (1024 * 1024 * 1024)} GiB, W^X)");

            Logger.Info?.Print(LogClass.Cpu,
                $"MeloSX NCE initialized: window=[0x{_memory.WindowBase:X16}..0x{_memory.WindowEnd:X16}), " +
                $"enter=0x{_enterGuestVa:X16}, svc=0x{_commonSvcVa:X16}, selfTest=StrictW^X(RX+MirrorTrap) OK.");
        }

        private void VerifyStrictWxDualMirrorTrap()
        {
            ulong pageSize = MemoryBlock.GetPageSize();
            if (!_memory.TryAllocatePatchArena(pageSize, out ulong probeVa, out ulong alignedSize))
            {
                throw new OutOfMemoryException("Failed to allocate NCE strict-W^X probe page inside patch arena.");
            }

            // Create a separate rw- mirror backed by the exact same physical 16 KiB frame BEFORE marking probeVa r-x.
            if (!NceDarwinSupport.TryCreateRwMirror(probeVa, alignedSize, out ulong rwMirrorVa))
            {
                throw new InvalidOperationException("Host OS could not create dual-mapped rw- mirror for strict-W^X mixed pages.");
            }

            try
            {
                // Emit a 2-instruction store probe:
                //   +0: str x0, [x1, #0]
                //   +4: ret
                uint* words = (uint*)probeVa;
                words[0] = NceArm64Encoder.EncodeStrImm64(0, 1, 0);
                words[1] = NceArm64Encoder.EncodeRet();

                // Protect probeVa strictly r-x (NEVER rwx!).
                if (!_memory.FinalizePatchArenaRange(probeVa, alignedSize, MemoryPermission.ReadAndExecute))
                {
                    throw new InvalidOperationException("Failed to protect NCE strict-W^X probe page as RX.");
                }

                // Step A: Verify rw- mirror shares physical RAM with r-x probeVa.
                ulong dataOffset = alignedSize - 16;
                const ulong DirectSentinel = 0x5358_4D49_5252_4F52UL; // "SXMIRROR"
                *(ulong*)(rwMirrorVa + dataOffset) = DirectSentinel;
                if (*(ulong*)(probeVa + dataOffset) != DirectSentinel)
                {
                    throw new InvalidOperationException("NCE strict-W^X rw- mirror did not reflect into r-x page.");
                }

                // Step B: Verify live SIGBUS store trap -> NceDarwinSignalHandler -> NceArm64StoreEmulator -> rwMirror -> PC+=4!
                _memory.RegisterSelfTestMirror(probeVa, rwMirrorVa);
                try
                {
                    const ulong TrapSentinel = 0x1122_3344_5566_7788UL;
                    var trapStoreFn = (delegate* unmanaged[Cdecl]<ulong, ulong, void>)probeVa;
                    trapStoreFn(TrapSentinel, probeVa + dataOffset);

                    ulong observed = *(ulong*)(probeVa + dataOffset);
                    if (observed != TrapSentinel)
                    {
                        throw new InvalidOperationException(
                            $"NCE strict-W^X store-trap self-test mismatch (expected 0x{TrapSentinel:X16}, got 0x{observed:X16}).");
                    }
                }
                finally
                {
                    _memory.UnregisterSelfTestMirror(probeVa);
                }
            }
            finally
            {
                NceDarwinSupport.ReleaseMirror(rwMirrorVa, alignedSize);
            }
        }

        public IExecutionContext CreateExecutionContext(ExceptionCallbacks exceptionCallbacks)
        {
            return new NceExecutionContext(exceptionCallbacks);
        }

        /// <summary>
        /// Patches a loaded Switch NSO .text segment in-place, promotes its enclosing 16 KiB host pages
        /// to iOS Mach JIT ownership, attaches strict-W^X <c>rw-</c> mirrors for any mixed .text+.data pages,
        /// and finalizes every code page strictly <c>r-x</c>.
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

                if (!_memory.FinalizePatchedCodeRange(textStart, textSize, out int rxPages, out int mirroredMixedPages))
                {
                    Logger.Error?.Print(LogClass.Cpu, $"MeloSX NCE failed to finalize patched .text at 0x{textStart:X16}.");
                    return false;
                }

                _patchedSegments.Add((textStart, textSize));
                NceConfig.RecordPatchStats(in stats);

                Logger.Info?.Print(LogClass.Cpu,
                    $"MeloSX NCE patched .text [0x{textStart:X16}..0x{textStart + textSize:X16}): " +
                    $"SVC={stats.SvcCount}, BRK={stats.BrkCount}, TLS={stats.TlsReadCount + stats.TlsWriteCount}, Timer={stats.TimerCount} " +
                    $"({stats.TotalStubBytes} B stubs, {rxPages} RX + {mirroredMixedPages} W^X-mirrored host pages).");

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
