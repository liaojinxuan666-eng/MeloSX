using ARMeilleure.State;
using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Per-guest-thread execution context for MeloSX NCE.
    /// Owns a pinned 16-byte-aligned <see cref="NceThreadContext"/> block and dispatches native
    /// ARM64 SVC, BRK, and interrupt callbacks directly into Horizon OS HLE.
    /// </summary>
    public sealed unsafe class NceExecutionContext : IExecutionContext
    {
        private readonly NceThreadContext* _native;
        private readonly GCHandle _selfHandle;
        private readonly ExceptionCallbackNoArgs _interruptCallback;
        private readonly ExceptionCallback _breakCallback;
        private readonly ExceptionCallbackNoArgs _stepCallback;
        private readonly ExceptionCallback _supervisorCallback;
        private readonly ExceptionCallback _undefinedCallback;
        private bool _disposed;

        internal NceThreadContext* NativePtr => _native;

        public ulong Pc => _native->Pc;

        public long TpidrEl0
        {
            get => _native->TpidrEl0;
            set => _native->TpidrEl0 = value;
        }

        public long TpidrroEl0
        {
            get => _native->TpidrroEl0;
            set => _native->TpidrroEl0 = value;
        }

        public uint Pstate
        {
            get => _native->Pstate;
            set => _native->Pstate = value;
        }

        public uint Fpcr
        {
            get => _native->Fpcr;
            set => _native->Fpcr = value;
        }

        public uint Fpsr
        {
            get => _native->Fpsr;
            set => _native->Fpsr = value;
        }

        public bool IsAarch32 { get; set; }
        public ulong ThreadUid { get; set; }
        public ulong DebugPc { get; set; }

        public bool Running => Volatile.Read(ref _native->Running) != 0;

        public NceExecutionContext(ExceptionCallbacks callbacks)
        {
            _interruptCallback = callbacks.InterruptCallback;
            _breakCallback = callbacks.BreakCallback;
            _stepCallback = callbacks.StepCallback;
            _supervisorCallback = callbacks.SupervisorCallback;
            _undefinedCallback = callbacks.UndefinedCallback;

            _native = (NceThreadContext*)NativeMemory.AlignedAlloc((nuint)NceThreadContext.TotalSize, 16);
            NativeMemory.Clear(_native, (nuint)NceThreadContext.TotalSize);

            _selfHandle = GCHandle.Alloc(this, GCHandleType.Normal);
            _native->Running = 1;
            _native->ManagedHandle = GCHandle.ToIntPtr(_selfHandle);
            _native->SvcCallback = (nint)(delegate* unmanaged[Cdecl]<NceThreadContext*, uint, ulong, void>)&OnSupervisorCallNative;
            _native->BrkCallback = (nint)(delegate* unmanaged[Cdecl]<NceThreadContext*, uint, ulong, void>)&OnBreakNative;
            _native->IntCallback = (nint)(delegate* unmanaged[Cdecl]<NceThreadContext*, void>)&OnInterruptNative;
        }

        public ulong GetX(int index)
        {
            if (index == 31)
            {
                return _native->Sp;
            }

            if ((uint)index > 30)
            {
                throw new ArgumentOutOfRangeException(nameof(index));
            }

            return _native->X[index];
        }

        public void SetX(int index, ulong value)
        {
            if (index == 31)
            {
                _native->Sp = value;
                return;
            }

            if ((uint)index > 30)
            {
                throw new ArgumentOutOfRangeException(nameof(index));
            }

            _native->X[index] = value;
        }

        public V128 GetV(int index)
        {
            if ((uint)index > 31)
            {
                throw new ArgumentOutOfRangeException(nameof(index));
            }

            return _native->GetV(index);
        }

        public void SetV(int index, V128 value)
        {
            if ((uint)index > 31)
            {
                throw new ArgumentOutOfRangeException(nameof(index));
            }

            _native->SetV(index, value);
        }

        public void RequestInterrupt()
        {
            Volatile.Write(ref _native->Interrupted, 1);
        }

        public void StopRunning()
        {
            Volatile.Write(ref _native->Running, 0);
            Volatile.Write(ref _native->Interrupted, 1);
        }

        public void RequestDebugStep()
        {
            RequestInterrupt();
        }

        private static ulong RecoverGuestInstPcFromReturnPad(ulong returnPadPc)
        {
            if (returnPadPc == 0)
            {
                return 0;
            }

            // Return pad layout:
            //   +0: ldp x16, x17, [sp], #16
            //   +4: b (instPc + 4)
            uint branchBack = *(uint*)(returnPadPc + 4);
            ulong returnTarget = NceArm64Encoder.DecodeBranchTarget(returnPadPc + 4, branchBack);
            return returnTarget - 4;
        }

        private static int _svcTraceCount;

        internal static void ResetSvcTrace() => Interlocked.Exchange(ref _svcTraceCount, 0);

        [UnmanagedCallersOnly(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
        private static void OnSupervisorCallNative(NceThreadContext* ctx, uint imm, ulong returnPadPc)
        {
            try
            {
                ulong svcPc = RecoverGuestInstPcFromReturnPad(returnPadPc);
                ctx->Pc = svcPc + 4;

                int traceIdx = Interlocked.Increment(ref _svcTraceCount);
                if (traceIdx <= 8)
                {
                    Ryujinx.Common.Logging.Logger.Info?.Print(Ryujinx.Common.Logging.LogClass.Cpu,
                        $"MeloSX NCE SVC #{traceIdx}: id=0x{imm:X2} at pc=0x{svcPc:X16} (x0=0x{ctx->X[0]:X16}, x1=0x{ctx->X[1]:X16}).");
                }

                if (GCHandle.FromIntPtr(ctx->ManagedHandle).Target is NceExecutionContext managed)
                {
                    managed._supervisorCallback?.Invoke(managed, svcPc, (int)imm);
                }
            }
            catch (Exception ex)
            {
                Ryujinx.Common.Logging.Logger.Error?.Print(Ryujinx.Common.Logging.LogClass.Cpu,
                    $"MeloSX NCE unhandled exception in SVC 0x{imm:X2}: {ex}");
                Volatile.Write(ref ctx->Running, 0);
            }
        }

        [UnmanagedCallersOnly(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
        private static void OnBreakNative(NceThreadContext* ctx, uint imm, ulong returnPadPc)
        {
            try
            {
                ulong brkPc = RecoverGuestInstPcFromReturnPad(returnPadPc);
                ctx->Pc = brkPc + 4;

                if (GCHandle.FromIntPtr(ctx->ManagedHandle).Target is NceExecutionContext managed)
                {
                    managed._breakCallback?.Invoke(managed, brkPc, (int)imm);
                }
            }
            catch (Exception ex)
            {
                Ryujinx.Common.Logging.Logger.Error?.Print(Ryujinx.Common.Logging.LogClass.Cpu,
                    $"MeloSX NCE unhandled exception in BRK 0x{imm:X2}: {ex}");
                Volatile.Write(ref ctx->Running, 0);
            }
        }

        [UnmanagedCallersOnly(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
        private static void OnInterruptNative(NceThreadContext* ctx)
        {
            try
            {
                Volatile.Write(ref ctx->Interrupted, 0);

                if (GCHandle.FromIntPtr(ctx->ManagedHandle).Target is NceExecutionContext managed)
                {
                    managed._interruptCallback?.Invoke(managed);
                }
            }
            catch (Exception ex)
            {
                Ryujinx.Common.Logging.Logger.Error?.Print(Ryujinx.Common.Logging.LogClass.Cpu,
                    $"MeloSX NCE unhandled exception in InterruptHandler: {ex}");
                Volatile.Write(ref ctx->Running, 0);
            }
        }

        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;

            if (_selfHandle.IsAllocated)
            {
                _selfHandle.Free();
            }

            NativeMemory.AlignedFree(_native);
        }
    }
}
