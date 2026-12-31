using ARMeilleure.State;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Fixed-layout unmanaged register &amp; runtime state block shared between
    /// C# <see cref="NceExecutionContext"/> and emitted ARM64 NCE trampolines.
    /// Every offset is explicitly pinned so AArch64 loads/stores are deterministic and unit-tested.
    /// </summary>
    [StructLayout(LayoutKind.Explicit, Size = TotalSize)]
    public unsafe struct NceThreadContext
    {
        public const int OffsetX0 = 0x000;            // 31 * 8 = 0x0F8 (X0..X30)
        public const int OffsetSp = 0x0F8;            // ulong
        public const int OffsetPc = 0x100;            // ulong
        public const int OffsetPstate = 0x108;        // uint (NZCV bits 31..28)
        public const int OffsetFpcr = 0x10C;          // uint
        public const int OffsetFpsr = 0x110;          // uint
        public const int OffsetPadding0 = 0x114;      // uint
        public const int OffsetTpidrEl0 = 0x118;      // long
        public const int OffsetTpidrroEl0 = 0x120;    // long
        public const int OffsetPadding1 = 0x128;      // ulong (align Q0 to 16 bytes at 0x130)
        public const int OffsetQ0 = 0x130;            // 32 * 16 = 0x200 (Q0..Q31 -> ends at 0x330)
        public const int OffsetHostSp = 0x330;        // ulong
        public const int OffsetHostX18 = 0x338;       // ulong (Apple Darwin reserved platform register)
        public const int OffsetHostCallee = 0x340;    // 12 * 8 = 0x060 (X19..X30 -> ends at 0x3A0)
        public const int OffsetHostD8 = 0x3A0;        // 8 * 8 = 0x040 (D8..D15 -> ends at 0x3E0)
        public const int OffsetRunning = 0x3E0;       // int (1 = running, 0 = stop)
        public const int OffsetInterrupted = 0x3E4;   // int (1 = interrupt requested)
        public const int OffsetSvcCallback = 0x3E8;   // nint (void(*)(NceThreadContext*, uint imm, ulong returnPad))
        public const int OffsetBrkCallback = 0x3F0;   // nint (void(*)(NceThreadContext*, uint imm, ulong returnPad))
        public const int OffsetIntCallback = 0x3F8;   // nint (void(*)(NceThreadContext*))
        public const int OffsetManagedHandle = 0x400; // nint (GCHandle to NceExecutionContext)
        public const int OffsetReturnPadPc = 0x408;   // ulong (active stub return pad address)
        public const int OffsetAsyncResumePc = 0x410; // ulong (PC saved by SIGUSR2 async interrupt)
        public const int OffsetHostPthread = 0x418;   // nuint (pthread_t executing guest thread)
        public const int TotalSize = 0x420;

        [FieldOffset(OffsetX0)]
        public fixed ulong X[31];

        [FieldOffset(OffsetSp)]
        public ulong Sp;

        [FieldOffset(OffsetPc)]
        public ulong Pc;

        [FieldOffset(OffsetPstate)]
        public uint Pstate;

        [FieldOffset(OffsetFpcr)]
        public uint Fpcr;

        [FieldOffset(OffsetFpsr)]
        public uint Fpsr;

        [FieldOffset(OffsetTpidrEl0)]
        public long TpidrEl0;

        [FieldOffset(OffsetTpidrroEl0)]
        public long TpidrroEl0;

        [FieldOffset(OffsetQ0)]
        public fixed ulong QRaw[64];

        [FieldOffset(OffsetHostSp)]
        public ulong HostSp;

        [FieldOffset(OffsetHostX18)]
        public ulong HostX18;

        [FieldOffset(OffsetHostCallee)]
        public fixed ulong HostCallee[12];

        [FieldOffset(OffsetHostD8)]
        public fixed ulong HostD8[8];

        [FieldOffset(OffsetRunning)]
        public int Running;

        [FieldOffset(OffsetInterrupted)]
        public int Interrupted;

        [FieldOffset(OffsetSvcCallback)]
        public nint SvcCallback;

        [FieldOffset(OffsetBrkCallback)]
        public nint BrkCallback;

        [FieldOffset(OffsetIntCallback)]
        public nint IntCallback;

        [FieldOffset(OffsetManagedHandle)]
        public nint ManagedHandle;

        [FieldOffset(OffsetReturnPadPc)]
        public ulong ReturnPadPc;

        [FieldOffset(OffsetAsyncResumePc)]
        public ulong AsyncResumePc;

        [FieldOffset(OffsetHostPthread)]
        public nuint HostPthread;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public V128 GetV(int index)
        {
            int pair = index * 2;
            return new V128(QRaw[pair], QRaw[pair + 1]);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void SetV(int index, V128 value)
        {
            int pair = index * 2;
            QRaw[pair] = value.Extract<ulong>(0);
            QRaw[pair + 1] = value.Extract<ulong>(1);
        }
    }
}
