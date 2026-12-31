using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Minimal, verified AArch64 store-instruction emulator used on strict-W^X iOS (e.g. iOS 18.5+ Apple Silicon)
    /// when a guest instruction writes into a writable 4 KiB .data/.bss sub-page that shares a 16 KiB
    /// host page with executable .text code (such as Nintendo Switch's <c>nnrtld</c>).
    ///
    /// The host page remains strictly <c>r-x</c> (100% native execution speed) while a dual-mapped
    /// <c>rw-</c> Mach mirror backs the exact same physical 16 KiB RAM frame. When a store faults with
    /// SIGBUS, this emulator decodes the instruction at <c>pc</c>, executes the store into the <c>rw-</c>
    /// mirror, updates any pre/post-indexed base register, and advances <c>pc += 4</c>.
    /// </summary>
    public static unsafe class NceArm64StoreEmulator
    {
        /// <summary>
        /// Represents the live ARM64 register state from Darwin's <c>_STRUCT_MCONTEXT64</c>
        /// (or a synthetic buffer in unit tests).
        /// </summary>
        public unsafe struct Arm64SignalState
        {
            public ulong* Gpr;   // X0..X28 (29 entries)
            public ulong* Fp;    // X29
            public ulong* Lr;    // X30
            public ulong* Sp;    // SP
            public ulong* Pc;    // PC
            public byte* Simd;   // Q0..Q31 (32 * 16 = 512 bytes, 16-byte aligned)

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly ulong ReadXOrZero(int reg)
            {
                if (reg == 31) return 0;
                if (reg == 29) return *Fp;
                if (reg == 30) return *Lr;
                return Gpr[reg];
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly ulong ReadXOrSp(int reg)
            {
                if (reg == 31) return *Sp;
                if (reg == 29) return *Fp;
                if (reg == 30) return *Lr;
                return Gpr[reg];
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly void WriteXOrZero(int reg, ulong value)
            {
                if (reg == 31) return;
                if (reg == 29) { *Fp = value; return; }
                if (reg == 30) { *Lr = value; return; }
                Gpr[reg] = value;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly void WriteXOrSp(int reg, ulong value)
            {
                if (reg == 31) { *Sp = value; return; }
                if (reg == 29) { *Fp = value; return; }
                if (reg == 30) { *Lr = value; return; }
                Gpr[reg] = value;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            public readonly byte* GetQPtr(int qReg) => Simd + (qReg & 31) * 16;
        }

        public delegate bool TryResolveWritableDelegate(ulong guestVa, int byteCount, out nint writableHostPtr);

        /// <summary>
        /// Attempts to emulate the AArch64 store instruction at <c>*state.Pc</c> by redirecting
        /// its memory write through <paramref name="tryResolveWritable"/>, then advancing <c>*state.Pc += 4</c>.
        /// </summary>
        public static bool TryEmulateStore(
            uint inst,
            ref Arm64SignalState state,
            TryResolveWritableDelegate tryResolveWritable)
        {
            // 1. DC ZVA, Xt (0xD50B7420..0xD50B743F) — zeroes 64-byte cache line (used by memset / .bss init).
            if ((inst & 0xFFFF_FFE0u) == 0xD50B_7420u)
            {
                int rt = (int)(inst & 0x1Fu);
                ulong addr = state.ReadXOrZero(rt) & ~63UL;
                if (!tryResolveWritable(addr, 64, out nint dst))
                {
                    return false;
                }

                Unsafe.InitBlockUnaligned((void*)dst, 0, 64);
                *state.Pc += 4;
                return true;
            }

            // 2. Load/Store Pair (Integer & SIMD/FP) — STP / STNP (L == 0, bits [29:27] == 101).
            if ((inst & 0x3A40_0000u) == 0x2800_0000u)
            {
                return TryEmulateStorePair(inst, ref state, tryResolveWritable);
            }

            // 3. Load/Store Single Register (Integer & SIMD/FP) — bits [29:27] == 111.
            if ((inst & 0x3B00_0000u) is 0x3800_0000u or 0x3900_0000u or 0x3C00_0000u or 0x3D00_0000u)
            {
                return TryEmulateStoreSingle(inst, ref state, tryResolveWritable);
            }

            // 4. Store-Release (STLRB/STLRH/STLR) & Store-Exclusive (STXRB/H/W/X, STLXRB/H/W/X).
            if ((inst & 0x3F00_0000u) == 0x0800_0000u)
            {
                return TryEmulateStoreExclusiveOrRelease(inst, ref state, tryResolveWritable);
            }

            // 5. LSE Atomics (SWP, LDADD, LDCLR, LDEOR, LDSET, CAS) — bits [29:27] == 111 already checked? No, LSE has bits [29:27] == 111 & bit 24 == 0 (0x3820_0000)!
            // Handled inside TryEmulateStoreSingle -> TryEmulateLseAtomic when bit 21 == 1 and bits [11:10] == 00!
            return false;
        }

        private static bool TryEmulateStorePair(
            uint inst,
            ref Arm64SignalState state,
            TryResolveWritableDelegate tryResolveWritable)
        {
            bool isSimd = (inst & (1u << 26)) != 0;
            uint opc = (inst >> 30) & 3u;
            uint mode = (inst >> 23) & 7u; // 0=STNP, 1=post, 2=signed, 3=pre

            if (mode > 3u)
            {
                return false;
            }

            int elemBytes;
            if (!isSimd)
            {
                if (opc == 0u) elemBytes = 4;       // STP Wt1, Wt2
                else if (opc == 2u) elemBytes = 8;  // STP Xt1, Xt2
                else return false;
            }
            else
            {
                elemBytes = opc switch
                {
                    0u => 4,  // STP St1, St2
                    1u => 8,  // STP Dt1, Dt2
                    2u => 16, // STP Qt1, Qt2
                    _ => 0,
                };
                if (elemBytes == 0) return false;
            }

            int imm7 = SignExtend((int)((inst >> 15) & 0x7Fu), 7);
            long byteOffset = (long)imm7 * elemBytes;
            int rt2 = (int)((inst >> 10) & 0x1Fu);
            int rn = (int)((inst >> 5) & 0x1Fu);
            int rt1 = (int)(inst & 0x1Fu);

            ulong baseVal = state.ReadXOrSp(rn);
            ulong addr = (mode == 1u) ? baseVal : unchecked((ulong)((long)baseVal + byteOffset));

            if (!tryResolveWritable(addr, elemBytes, out nint dst1) ||
                !tryResolveWritable(addr + (ulong)elemBytes, elemBytes, out nint dst2))
            {
                return false;
            }

            if (!isSimd)
            {
                if (elemBytes == 4)
                {
                    Unsafe.WriteUnaligned((void*)dst1, (uint)state.ReadXOrZero(rt1));
                    Unsafe.WriteUnaligned((void*)dst2, (uint)state.ReadXOrZero(rt2));
                }
                else
                {
                    Unsafe.WriteUnaligned((void*)dst1, state.ReadXOrZero(rt1));
                    Unsafe.WriteUnaligned((void*)dst2, state.ReadXOrZero(rt2));
                }
            }
            else
            {
                Buffer.MemoryCopy(state.GetQPtr(rt1), (void*)dst1, elemBytes, elemBytes);
                Buffer.MemoryCopy(state.GetQPtr(rt2), (void*)dst2, elemBytes, elemBytes);
            }

            if (mode is 1u or 3u)
            {
                state.WriteXOrSp(rn, unchecked((ulong)((long)baseVal + byteOffset)));
            }

            *state.Pc += 4;
            return true;
        }

        private static bool TryEmulateStoreSingle(
            uint inst,
            ref Arm64SignalState state,
            TryResolveWritableDelegate tryResolveWritable)
        {
            uint size = (inst >> 30) & 3u;
            bool isSimd = (inst & (1u << 26)) != 0;
            bool isUnsignedImm = (inst & (1u << 24)) != 0;
            uint opc = (inst >> 22) & 3u;

            // Check LSE Atomics (V=0, bit24=0, bit21=1, bits[11:10]=00; bits[23:22] are A/R) before normal stores.
            if (!isSimd && !isUnsignedImm && (inst & 0x0020_0C00u) == 0x0020_0000u)
            {
                return TryEmulateLseAtomic(inst, ref state, tryResolveWritable);
            }

            int elemBytes;
            if (!isSimd)
            {
                if (opc != 0u) return false; // Only store (opc == 00)
                elemBytes = 1 << (int)size;  // 1, 2, 4, 8
            }
            else
            {
                if (opc == 0u) elemBytes = 1 << (int)size;            // B(1), H(2), S(4), D(8)
                else if (opc == 2u && size == 0u) elemBytes = 16;     // Q(16)
                else return false;
            }

            int rn = (int)((inst >> 5) & 0x1Fu);
            int rt = (int)(inst & 0x1Fu);
            ulong baseVal = state.ReadXOrSp(rn);
            ulong addr;
            bool writeback = false;
            ulong writebackVal = 0;

            if (isUnsignedImm)
            {
                ulong imm12 = (inst >> 10) & 0xFFFu;
                addr = baseVal + (imm12 * (ulong)elemBytes);
            }
            else if ((inst & (1u << 21)) != 0)
            {
                // Register-offset store: bits [11:10] must be 10.
                if (((inst >> 10) & 3u) != 2u)
                {
                    return false;
                }

                int rm = (int)((inst >> 16) & 0x1Fu);
                uint option = (inst >> 13) & 7u;
                bool shiftFlag = (inst & (1u << 12)) != 0;
                int shift = shiftFlag ? BitCountShift(elemBytes) : 0;

                ulong rmVal = state.ReadXOrZero(rm);
                ulong offset = ExtendRegister(rmVal, option) << shift;
                addr = unchecked(baseVal + offset);
            }
            else
            {
                // Unscaled (STUR, bits[11:10]==00), Post-index (01), Pre-index (11).
                uint idxMode = (inst >> 10) & 3u;
                if (idxMode == 2u) return false; // STTR not expected, or treat as unscaled

                int simm9 = SignExtend((int)((inst >> 12) & 0x1FFu), 9);
                if (idxMode == 0u)
                {
                    addr = unchecked((ulong)((long)baseVal + simm9));
                }
                else if (idxMode == 1u)
                {
                    addr = baseVal;
                    writeback = true;
                    writebackVal = unchecked((ulong)((long)baseVal + simm9));
                }
                else // idxMode == 3 (pre-index)
                {
                    addr = unchecked((ulong)((long)baseVal + simm9));
                    writeback = true;
                    writebackVal = addr;
                }
            }

            if (!tryResolveWritable(addr, elemBytes, out nint dst))
            {
                return false;
            }

            if (!isSimd)
            {
                ulong val = state.ReadXOrZero(rt);
                switch (elemBytes)
                {
                    case 1: Unsafe.WriteUnaligned((void*)dst, (byte)val); break;
                    case 2: Unsafe.WriteUnaligned((void*)dst, (ushort)val); break;
                    case 4: Unsafe.WriteUnaligned((void*)dst, (uint)val); break;
                    case 8: Unsafe.WriteUnaligned((void*)dst, val); break;
                    default: return false;
                }
            }
            else
            {
                Buffer.MemoryCopy(state.GetQPtr(rt), (void*)dst, elemBytes, elemBytes);
            }

            if (writeback)
            {
                state.WriteXOrSp(rn, writebackVal);
            }

            *state.Pc += 4;
            return true;
        }

        private static bool TryEmulateStoreExclusiveOrRelease(
            uint inst,
            ref Arm64SignalState state,
            TryResolveWritableDelegate tryResolveWritable)
        {
            uint size = (inst >> 30) & 3u;
            int elemBytes = 1 << (int)size;
            int rn = (int)((inst >> 5) & 0x1Fu);
            int rt = (int)(inst & 0x1Fu);

            // STLRB/STLRH/STLR: (inst & 0x3FFF_FC00) == 0x089F_FC00
            if ((inst & 0x3FFF_FC00u) == 0x089F_FC00u)
            {
                ulong addr = state.ReadXOrSp(rn);
                if (!tryResolveWritable(addr, elemBytes, out nint dst))
                {
                    return false;
                }

                Thread.MemoryBarrier();
                WriteInt(dst, elemBytes, state.ReadXOrZero(rt));
                *state.Pc += 4;
                return true;
            }

            // STXR / STLXR (non-pair): (inst & 0x3FE0_7C00) == 0x0800_7C00
            if ((inst & 0x3FE0_7C00u) == 0x0800_7C00u)
            {
                int rs = (int)((inst >> 16) & 0x1Fu);
                ulong addr = state.ReadXOrSp(rn);
                if (!tryResolveWritable(addr, elemBytes, out nint dst))
                {
                    return false;
                }

                Thread.MemoryBarrier();
                WriteInt(dst, elemBytes, state.ReadXOrZero(rt));
                Thread.MemoryBarrier();
                state.WriteXOrZero(rs, 0UL); // status = 0 (store succeeded)
                *state.Pc += 4;
                return true;
            }

            // CAS / CASA / CASL / CASAL: (inst & 0x3FA0_7C00) == 0x08A0_7C00
            if ((inst & 0x3FA0_7C00u) == 0x08A0_7C00u)
            {
                int rs = (int)((inst >> 16) & 0x1Fu);
                ulong addr = state.ReadXOrSp(rn);
                if (!tryResolveWritable(addr, elemBytes, out nint dst))
                {
                    return false;
                }

                Thread.MemoryBarrier();
                ulong current = ReadIntZeroExt(dst, elemBytes);
                ulong expected = MaskToBytes(state.ReadXOrZero(rs), elemBytes);
                if (current == expected)
                {
                    WriteInt(dst, elemBytes, state.ReadXOrZero(rt));
                }
                Thread.MemoryBarrier();
                state.WriteXOrZero(rs, current);
                *state.Pc += 4;
                return true;
            }

            return false;
        }

        private static bool TryEmulateLseAtomic(
            uint inst,
            ref Arm64SignalState state,
            TryResolveWritableDelegate tryResolveWritable)
        {
            uint size = (inst >> 30) & 3u;
            int elemBytes = 1 << (int)size;
            int rs = (int)((inst >> 16) & 0x1Fu);
            uint opc = (inst >> 12) & 7u;
            bool isSwap = (inst & (1u << 15)) != 0 && opc == 0u;
            bool isLdOp = (inst & (1u << 15)) == 0 && opc is 0u or 1u or 2u or 3u; // LDADD, LDCLR, LDEOR, LDSET

            if (!isSwap && !isLdOp)
            {
                return false;
            }

            int rn = (int)((inst >> 5) & 0x1Fu);
            int rt = (int)(inst & 0x1Fu);
            ulong addr = state.ReadXOrSp(rn);
            if (!tryResolveWritable(addr, elemBytes, out nint dst))
            {
                return false;
            }

            Thread.MemoryBarrier();
            ulong oldVal = ReadIntZeroExt(dst, elemBytes);
            ulong operand = state.ReadXOrZero(rs);
            ulong newVal = isSwap
                ? operand
                : opc switch
                {
                    0u => unchecked(oldVal + operand), // LDADD / STADD
                    1u => oldVal & ~operand,           // LDCLR / STCLR
                    2u => oldVal ^ operand,            // LDEOR / STEOR
                    3u => oldVal | operand,            // LDSET / STSET
                    _ => oldVal,
                };

            WriteInt(dst, elemBytes, newVal);
            Thread.MemoryBarrier();
            state.WriteXOrZero(rt, oldVal);
            *state.Pc += 4;
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void WriteInt(nint dst, int elemBytes, ulong value)
        {
            switch (elemBytes)
            {
                case 1: Unsafe.WriteUnaligned((void*)dst, (byte)value); break;
                case 2: Unsafe.WriteUnaligned((void*)dst, (ushort)value); break;
                case 4: Unsafe.WriteUnaligned((void*)dst, (uint)value); break;
                case 8: Unsafe.WriteUnaligned((void*)dst, value); break;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong ReadIntZeroExt(nint src, int elemBytes) => elemBytes switch
        {
            1 => Unsafe.ReadUnaligned<byte>((void*)src),
            2 => Unsafe.ReadUnaligned<ushort>((void*)src),
            4 => Unsafe.ReadUnaligned<uint>((void*)src),
            8 => Unsafe.ReadUnaligned<ulong>((void*)src),
            _ => 0,
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong MaskToBytes(ulong value, int elemBytes) => elemBytes switch
        {
            1 => (byte)value,
            2 => (ushort)value,
            4 => (uint)value,
            _ => value,
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int SignExtend(int value, int bits)
        {
            int shift = 32 - bits;
            return (value << shift) >> shift;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int BitCountShift(int elemBytes) => elemBytes switch
        {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            16 => 4,
            _ => 0,
        };

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong ExtendRegister(ulong value, uint option) => option switch
        {
            2u => (uint)value,                     // UXTW
            3u => value,                           // LSL / UXTX
            6u => unchecked((ulong)(long)(int)value), // SXTW
            7u => value,                           // SXTX
            _ => value,
        };
    }
}
