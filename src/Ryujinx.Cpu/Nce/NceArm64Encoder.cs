using System;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Minimal, verified AArch64 instruction decoder and encoder used by <see cref="NceCodePatcher"/>
    /// and <see cref="NceTrampolineEmitter"/>.
    /// </summary>
    public static class NceArm64Encoder
    {
        public const ulong SwitchCounterFrequencyHz = 19_200_000UL;
        public const ulong AppleCounterFrequencyHz = 24_000_000UL;
        public const long MaxBranchDistance = 128L * 1024 * 1024 - 4; // +-128 MiB for B/BL

        // System register encodings (15-bit op0:op1:CRn:CRm:op2 shifted to bits [19:5] of MRS/MSR)
        public const uint SysRegTpidrroEl0 = 0xDE83; // op0=3, op1=3, CRn=13, CRm=0, op2=3
        public const uint SysRegTpidrEl0   = 0xDE82; // op0=3, op1=3, CRn=13, CRm=0, op2=2
        public const uint SysRegCntfrqEl0  = 0xDF00; // op0=3, op1=3, CRn=14, CRm=0, op2=0
        public const uint SysRegCntpctEl0  = 0xDF01; // op0=3, op1=3, CRn=14, CRm=0, op2=1
        public const uint SysRegCntvctEl0  = 0xDF02; // op0=3, op1=3, CRn=14, CRm=0, op2=2
        public const uint SysRegNzcv       = 0xDA10; // op0=3, op1=3, CRn=4,  CRm=2, op2=0
        public const uint SysRegFpcr       = 0xDA20; // op0=3, op1=3, CRn=4,  CRm=4, op2=0
        public const uint SysRegFpsr       = 0xDA21; // op0=3, op1=3, CRn=4,  CRm=4, op2=1

        // Instruction decoders
        public static bool IsSvc(uint inst) => (inst & 0xFFE0_001Fu) == 0xD400_0001u;
        public static bool IsBrk(uint inst) => (inst & 0xFFE0_001Fu) == 0xD420_0000u;
        public static bool IsMrsTpidrroEl0(uint inst) => (inst & 0xFFFF_FFE0u) == 0xD53B_D060u;
        public static bool IsMrsTpidrEl0(uint inst) => (inst & 0xFFFF_FFE0u) == 0xD53B_D040u;
        public static bool IsMsrTpidrEl0(uint inst) => (inst & 0xFFFF_FFE0u) == 0xD51B_D040u;
        public static bool IsMrsCntfrqEl0(uint inst) => (inst & 0xFFFF_FFE0u) == 0xD53B_E000u;
        public static bool IsMrsCntpctEl0(uint inst) => (inst & 0xFFFF_FFE0u) == 0xD53B_E020u;
        public static bool IsMrsCntvctEl0(uint inst) => (inst & 0xFFFF_FFE0u) == 0xD53B_E040u;

        public static ushort ExtractImm16(uint inst) => (ushort)((inst >> 5) & 0xFFFFu);
        public static int ExtractRt(uint inst) => (int)(inst & 0x1Fu);

        /// <summary>
        /// Decodes the target PC of an unconditional AArch64 B instruction at <paramref name="instPc"/>.
        /// </summary>
        public static ulong DecodeBranchTarget(ulong instPc, uint branchInst)
        {
            int imm26 = (int)(branchInst & 0x03FF_FFFFu);
            // Sign-extend 26-bit value.
            if ((imm26 & 0x0200_0000) != 0)
            {
                imm26 |= unchecked((int)0xFC00_0000);
            }

            long byteOffset = (long)imm26 << 2;
            return unchecked((ulong)((long)instPc + byteOffset));
        }

        public static bool CanEncodeBranch(ulong fromPc, ulong toPc)
        {
            long delta = unchecked((long)toPc - (long)fromPc);
            return (delta & 3) == 0 && delta >= -134_217_728L && delta <= 134_217_724L;
        }

        /// <summary>
        /// Encodes unconditional PC-relative branch <c>B target</c> (0 registers clobbered, NZCV untouched).
        /// </summary>
        public static uint EncodeB(ulong fromPc, ulong toPc)
        {
            long delta = unchecked((long)toPc - (long)fromPc);
            if ((delta & 3) != 0 || delta < -134_217_728L || delta > 134_217_724L)
            {
                throw new ArgumentOutOfRangeException(nameof(toPc), $"Branch delta 0x{delta:X} exceeds +-128 MiB.");
            }

            uint imm26 = (uint)((delta >> 2) & 0x03FF_FFFFL);
            return 0x1400_0000u | imm26;
        }

        /// <summary>
        /// Encodes <c>ADR Xd, #byteOffset</c> (range +-1 MiB).
        /// </summary>
        public static uint EncodeAdr(int rd, int byteOffset)
        {
            if (byteOffset < -(1 << 20) || byteOffset >= (1 << 20))
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm = (uint)byteOffset & 0x001F_FFFFu;
            uint immlo = imm & 0x3u;
            uint immhi = (imm >> 2) & 0x7FFFFu;
            return 0x1000_0000u | (immlo << 29) | (immhi << 5) | (uint)(rd & 31);
        }

        public static uint EncodeBr(int rn) => 0xD61F_0000u | ((uint)(rn & 31) << 5);
        public static uint EncodeBlr(int rn) => 0xD63F_0000u | ((uint)(rn & 31) << 5);
        public static uint EncodeRet(int rn = 30) => 0xD65F_0000u | ((uint)(rn & 31) << 5);
        public static uint EncodeNop() => 0xD503_201Fu;

        /// <summary>
        /// Encodes <c>MOVZ Xd, #imm16, LSL #(hw * 16)</c>.
        /// </summary>
        public static uint EncodeMovz(int rd, ushort imm16, int hw = 0)
        {
            if (hw is < 0 or > 3)
            {
                throw new ArgumentOutOfRangeException(nameof(hw));
            }

            return 0xD280_0000u | ((uint)hw << 21) | ((uint)imm16 << 5) | (uint)(rd & 31);
        }

        /// <summary>
        /// Encodes <c>MOVK Xd, #imm16, LSL #(hw * 16)</c>.
        /// </summary>
        public static uint EncodeMovk(int rd, ushort imm16, int hw)
        {
            if (hw is < 0 or > 3)
            {
                throw new ArgumentOutOfRangeException(nameof(hw));
            }

            return 0xF280_0000u | ((uint)hw << 21) | ((uint)imm16 << 5) | (uint)(rd & 31);
        }

        /// <summary>
        /// Encodes <c>MOV Xd, Xm</c> (<c>ORR Xd, XZR, Xm</c>, or <c>ADD Xd, Xn, #0</c> when SP is involved).
        /// </summary>
        public static uint EncodeMovReg(int rd, int rm, bool spInvolved = false)
        {
            if (spInvolved)
            {
                return EncodeAddImm64(rd, rm, 0);
            }

            return 0xAA00_03E0u | ((uint)(rm & 31) << 16) | (uint)(rd & 31);
        }

        public static uint EncodeAddImm64(int rd, int rn, int imm12)
        {
            if (imm12 is < 0 or > 0xFFF)
            {
                throw new ArgumentOutOfRangeException(nameof(imm12));
            }

            return 0x9100_0000u | ((uint)imm12 << 10) | ((uint)(rn & 31) << 5) | (uint)(rd & 31);
        }

        public static uint EncodeSubImm64(int rd, int rn, int imm12)
        {
            if (imm12 is < 0 or > 0xFFF)
            {
                throw new ArgumentOutOfRangeException(nameof(imm12));
            }

            return 0xD100_0000u | ((uint)imm12 << 10) | ((uint)(rn & 31) << 5) | (uint)(rd & 31);
        }

        /// <summary>
        /// Encodes <c>AND Xd, Xn, #~7</c> (clears the low 3 CPU-ID bits of Darwin's TPIDRRO_EL0 TSD pointer).
        /// Bitmask immediate: N=1, immr=3, imms=60 (61 consecutive 1-bits rotated right by 3 -> 0xFFFF_FFFF_FFFF_FFF8).
        /// </summary>
        public static uint EncodeAndClearLow3(int rd, int rn)
        {
            const uint n = 1u;
            const uint immr = 3u;
            const uint imms = 60u;
            return 0x9200_0000u | (n << 22) | (immr << 16) | (imms << 10) | ((uint)(rn & 31) << 5) | (uint)(rd & 31);
        }

        public static uint EncodeLdrImm64(int rt, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < 0 || byteOffset > 32760)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            return 0xF940_0000u | ((uint)(byteOffset >> 3) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt & 31);
        }

        public static uint EncodeStrImm64(int rt, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < 0 || byteOffset > 32760)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            return 0xF900_0000u | ((uint)(byteOffset >> 3) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt & 31);
        }

        public static uint EncodeLdrImm32(int rt, int rn, int byteOffset)
        {
            if ((byteOffset & 3) != 0 || byteOffset < 0 || byteOffset > 16380)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            return 0xB940_0000u | ((uint)(byteOffset >> 2) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt & 31);
        }

        public static uint EncodeStrImm32(int rt, int rn, int byteOffset)
        {
            if ((byteOffset & 3) != 0 || byteOffset < 0 || byteOffset > 16380)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            return 0xB900_0000u | ((uint)(byteOffset >> 2) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt & 31);
        }

        /// <summary>
        /// Encodes <c>STP Xt1, Xt2, [Xn, #byteOffset]</c> (signed offset, -512..+504, multiple of 8).
        /// </summary>
        public static uint EncodeStp64(int rt1, int rt2, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < -512 || byteOffset > 504)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 3) & 0x7F);
            return 0xA900_0000u | (imm7 << 15) | ((uint)(rt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt1 & 31);
        }

        public static uint EncodeLdp64(int rt1, int rt2, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < -512 || byteOffset > 504)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 3) & 0x7F);
            return 0xA940_0000u | (imm7 << 15) | ((uint)(rt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt1 & 31);
        }

        /// <summary>
        /// Encodes <c>LDP Xt1, Xt2, [Xn], #byteOffset</c> (post-index).
        /// </summary>
        public static uint EncodeLdp64Post(int rt1, int rt2, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < -512 || byteOffset > 504)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 3) & 0x7F);
            return 0xA8C0_0000u | (imm7 << 15) | ((uint)(rt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(rt1 & 31);
        }

        public static uint EncodeLdr64Post(int rt, int rn, int byteOffset)
        {
            if (byteOffset < -256 || byteOffset > 255)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm9 = (uint)(byteOffset & 0x1FF);
            return 0xF840_0400u | (imm9 << 12) | ((uint)(rn & 31) << 5) | (uint)(rt & 31);
        }

        /// <summary>
        /// Encodes 128-bit SIMD <c>STP Qt1, Qt2, [Xn, #byteOffset]</c> (multiple of 16, -1024..+1008).
        /// </summary>
        public static uint EncodeStpQ(int qt1, int qt2, int rn, int byteOffset)
        {
            if ((byteOffset & 15) != 0 || byteOffset < -1024 || byteOffset > 1008)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 4) & 0x7F);
            return 0xAD00_0000u | (imm7 << 15) | ((uint)(qt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(qt1 & 31);
        }

        public static uint EncodeLdpQ(int qt1, int qt2, int rn, int byteOffset)
        {
            if ((byteOffset & 15) != 0 || byteOffset < -1024 || byteOffset > 1008)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 4) & 0x7F);
            return 0xAD40_0000u | (imm7 << 15) | ((uint)(qt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(qt1 & 31);
        }

        /// <summary>
        /// Encodes 64-bit FP <c>STP Dt1, Dt2, [Xn, #byteOffset]</c> (multiple of 8, -512..+504).
        /// </summary>
        public static uint EncodeStpD(int dt1, int dt2, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < -512 || byteOffset > 504)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 3) & 0x7F);
            return 0x6D00_0000u | (imm7 << 15) | ((uint)(dt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(dt1 & 31);
        }

        public static uint EncodeLdpD(int dt1, int dt2, int rn, int byteOffset)
        {
            if ((byteOffset & 7) != 0 || byteOffset < -512 || byteOffset > 504)
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm7 = (uint)((byteOffset >> 3) & 0x7F);
            return 0x6D40_0000u | (imm7 << 15) | ((uint)(dt2 & 31) << 10) | ((uint)(rn & 31) << 5) | (uint)(dt1 & 31);
        }

        public static uint EncodeMrs(int rt, uint sysReg15) => 0xD530_0000u | ((sysReg15 & 0x7FFFu) << 5) | (uint)(rt & 31);
        public static uint EncodeMsr(uint sysReg15, int rt) => 0xD510_0000u | ((sysReg15 & 0x7FFFu) << 5) | (uint)(rt & 31);

        public static uint EncodeUmulh(int rd, int rn, int rm) =>
            0x9BC0_7C00u | ((uint)(rm & 31) << 16) | ((uint)(rn & 31) << 5) | (uint)(rd & 31);

        public static uint EncodeCbz32(int rt, int byteOffset)
        {
            if ((byteOffset & 3) != 0 || byteOffset < -(1 << 20) || byteOffset >= (1 << 20))
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm19 = (uint)((byteOffset >> 2) & 0x7FFFF);
            return 0x3400_0000u | (imm19 << 5) | (uint)(rt & 31);
        }

        public static uint EncodeCbnz32(int rt, int byteOffset)
        {
            if ((byteOffset & 3) != 0 || byteOffset < -(1 << 20) || byteOffset >= (1 << 20))
            {
                throw new ArgumentOutOfRangeException(nameof(byteOffset));
            }

            uint imm19 = (uint)((byteOffset >> 2) & 0x7FFFF);
            return 0x3500_0000u | (imm19 << 5) | (uint)(rt & 31);
        }

        /// <summary>
        /// Computes the 64-bit unsigned fixed-point multiplier <c>M = ceil(2^64 * guestFreq / hostFreq)</c>
        /// such that <c>UMULH(ticks, M) == floor(ticks * guestFreq / hostFreq)</c>.
        /// For Apple Silicon 24 MHz -> Switch 19.2 MHz, this evaluates to <c>0xCCCCCCCCCCCCCCCD</c>.
        /// </summary>
        public static ulong ComputeCounterMultiplier(ulong hostFreqHz, ulong guestFreqHz = SwitchCounterFrequencyHz)
        {
            if (hostFreqHz == 0 || hostFreqHz <= guestFreqHz)
            {
                return 0;
            }

            UInt128 numerator = ((UInt128)guestFreqHz << 64) + (hostFreqHz - 1);
            return (ulong)(numerator / hostFreqHz);
        }
    }
}
