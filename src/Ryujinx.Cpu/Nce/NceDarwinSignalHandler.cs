using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Native AOT-friendly Darwin (iOS / macOS ARM64) SIGSEGV / SIGBUS dispatcher for MeloSX NCE.
    /// Registered with Darwin's exact 16-byte <c>struct sigaction</c> and <c>SA_SIGINFO (0x40)</c>
    /// so strict-W^X mixed-page store traps and GPU memory-tracking traps receive full <c>siginfo_t*</c>
    /// and <c>ucontext_t*</c>, while unhandled signals chain cleanly to the previous crash handler
    /// (e.g. MeloNX's <c>ExceptionHandler.swift</c>).
    /// </summary>
    internal static unsafe partial class NceDarwinSignalHandler
    {
        private const int SigBus = 10;
        private const int SigSegv = 11;
        private const int DarwinSaSigInfo = 0x0040;
        private const int DarwinSaNoDefer = 0x0010;
        private const nint SigDfl = 0;
        private const nint SigIgn = 1;

        // Darwin ARM64 siginfo_t / ucontext_t / _STRUCT_MCONTEXT64 offsets.
        private const int SigInfoAddrOffset = 24;    // siginfo_t.si_addr
        private const int UcontextMcontextOffset = 48; // ucontext_t.uc_mcontext
        private const int McontextFarOffset = 0;     // __es.__far
        private const int McontextEsrOffset = 8;     // __es.__esr
        private const int McontextGprOffset = 16;    // __ss.__x[0..28]
        private const int McontextFpOffset = 248;    // __ss.__fp (x29)
        private const int McontextLrOffset = 256;    // __ss.__lr (x30)
        private const int McontextSpOffset = 264;    // __ss.__sp
        private const int McontextPcOffset = 272;    // __ss.__pc
        private const int McontextSimdOffset = 288;  // __ns.__v[0..31]

        [StructLayout(LayoutKind.Sequential)]
        private struct DarwinSigAction
        {
            public nint SaHandler;
            public uint SaMask;
            public int SaFlags;
        }

        [LibraryImport("libSystem.dylib", EntryPoint = "sigaction", SetLastError = true)]
        private static partial int SigActionDarwin(int signum, ref DarwinSigAction act, out DarwinSigAction oldAct);

        [LibraryImport("libSystem.dylib", EntryPoint = "raise")]
        private static partial int RaiseSignal(int sig);

        private static readonly Lock _installLock = new();
        private static bool _installed;
        private static DarwinSigAction _prevSegv;
        private static DarwinSigAction _prevBus;
        private static NceMemoryManager _activeManager;

        public static void RegisterManager(NceMemoryManager manager)
        {
            EnsureInstalled();
            Volatile.Write(ref _activeManager, manager);
        }

        public static void UnregisterManager(NceMemoryManager manager)
        {
            Interlocked.CompareExchange(ref _activeManager, null, manager);
        }

        private static void EnsureInstalled()
        {
            if (_installed)
            {
                return;
            }

            lock (_installLock)
            {
                if (_installed)
                {
                    return;
                }

                if (!NceDarwinSupport.IsPlatformEligible)
                {
                    return;
                }

                nint handlerPtr = (nint)(delegate* unmanaged[Cdecl]<int, nint, nint, void>)&OnDarwinSignal;
                DarwinSigAction act = new()
                {
                    SaHandler = handlerPtr,
                    SaMask = 0,
                    SaFlags = DarwinSaSigInfo,
                };

                if (SigActionDarwin(SigSegv, ref act, out _prevSegv) != 0)
                {
                    throw new InvalidOperationException("MeloSX NCE failed to install Darwin SIGSEGV handler.");
                }

                if (SigActionDarwin(SigBus, ref act, out _prevBus) != 0)
                {
                    throw new InvalidOperationException("MeloSX NCE failed to install Darwin SIGBUS handler.");
                }

                _installed = true;
            }
        }

        [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
        private static void OnDarwinSignal(int sig, nint sigInfoPtr, nint ucontextPtr)
        {
            try
            {
                NceMemoryManager manager = Volatile.Read(ref _activeManager);
                if (manager != null && sigInfoPtr != 0 && ucontextPtr != 0)
                {
                    ulong mctx = *(ulong*)(ucontextPtr + UcontextMcontextOffset);
                    ulong faultAddr = *(ulong*)(sigInfoPtr + SigInfoAddrOffset);
                    if (faultAddr == 0 && mctx != 0)
                    {
                        faultAddr = *(ulong*)(mctx + McontextFarOffset);
                    }

                    if (mctx != 0 && faultAddr >= manager.WindowBase && faultAddr < manager.WindowEnd)
                    {
                        uint esr = *(uint*)(mctx + McontextEsrOffset);
                        uint ec = (esr >> 26) & 0x3Fu;
                        bool isExecFault = ec is 0x20u or 0x21u;
                        bool isWrite = !isExecFault && (esr & 0x40u) != 0;

                        NceArm64StoreEmulator.Arm64SignalState state = new()
                        {
                            Gpr = (ulong*)(mctx + McontextGprOffset),
                            Fp = (ulong*)(mctx + McontextFpOffset),
                            Lr = (ulong*)(mctx + McontextLrOffset),
                            Sp = (ulong*)(mctx + McontextSpOffset),
                            Pc = (ulong*)(mctx + McontextPcOffset),
                            Simd = (byte*)(mctx + McontextSimdOffset),
                        };

                        if (manager.TryHandleDarwinFault(sig, faultAddr, isWrite, esr, ref state))
                        {
                            return;
                        }
                    }
                }
            }
            catch
            {
                // Never allow a managed exception to escape a POSIX signal handler.
            }

            ChainToPreviousHandler(sig, sigInfoPtr, ucontextPtr);
        }

        private static void ChainToPreviousHandler(int sig, nint sigInfoPtr, nint ucontextPtr)
        {
            DarwinSigAction prev = (sig == SigBus) ? _prevBus : _prevSegv;
            nint handler = prev.SaHandler;

            if (handler != SigDfl && handler != SigIgn && handler != 0)
            {
                if ((prev.SaFlags & DarwinSaSigInfo) != 0)
                {
                    ((delegate* unmanaged[Cdecl]<int, nint, nint, void>)handler)(sig, sigInfoPtr, ucontextPtr);
                    return;
                }

                ((delegate* unmanaged[Cdecl]<int, void>)handler)(sig);
                return;
            }

            DarwinSigAction dfl = new()
            {
                SaHandler = SigDfl,
                SaMask = 0,
                SaFlags = DarwinSaNoDefer,
            };

            SigActionDarwin(sig, ref dfl, out _);
            RaiseSignal(sig);
        }
    }
}
