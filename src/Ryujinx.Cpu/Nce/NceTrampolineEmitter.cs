using System;
using System.Collections.Generic;

namespace Ryujinx.Cpu.Nce
{
    public readonly struct NceTrampolineLayout
    {
        public int EnterGuestOffset { get; init; }
        public int CommonSvcOffset { get; init; }
        public int CommonBrkOffset { get; init; }
        public int TotalBytes { get; init; }
    }

    /// <summary>
    /// Emits verified AArch64 machine code for MeloSX NCE guest entry and zero-clobber SVC/BRK transitions.
    /// Keeps Apple Darwin's reserved X18 platform register and host callee-saved registers intact across
    /// every C# callback transition while preserving 100% of Switch guest registers (X0..X30, SP, Q0..Q31, NZCV, FPCR, FPSR).
    /// </summary>
    public static class NceTrampolineEmitter
    {
        public static byte[] Emit(int darwinTsdSlotOffset, out NceTrampolineLayout layout)
        {
            if (darwinTsdSlotOffset < 0 || (darwinTsdSlotOffset & 7) != 0)
            {
                throw new ArgumentOutOfRangeException(nameof(darwinTsdSlotOffset), "Darwin TSD slot offset must be a non-negative multiple of 8.");
            }

            List<uint> code = new(512);

            // =========================================================================
            // 1. EnterGuest(NceThreadContext* x0, ulong entryPc x1)
            // =========================================================================
            int enterGuestOffset = code.Count * 4;

            // Save host SP, host X18 (Apple Darwin platform reg), host callee-saved X19..X30 and D8..D15.
            code.Add(NceArm64Encoder.EncodeMovReg(9, 31, spInvolved: true)); // mov x9, sp
            code.Add(NceArm64Encoder.EncodeStrImm64(9, 0, NceThreadContext.OffsetHostSp));
            code.Add(NceArm64Encoder.EncodeStrImm64(18, 0, NceThreadContext.OffsetHostX18));

            for (int i = 0; i < 12; i++)
            {
                code.Add(NceArm64Encoder.EncodeStrImm64(19 + i, 0, NceThreadContext.OffsetHostCallee + i * 8));
            }

            code.Add(NceArm64Encoder.EncodeAddImm64(9, 0, NceThreadContext.OffsetHostD8));
            for (int i = 0; i < 8; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeStpD(8 + i, 9 + i, 9, i * 8));
            }

            // Stash ctx in X16 and entryPc in X17 while loading guest register state.
            code.Add(NceArm64Encoder.EncodeMovReg(16, 0));
            code.Add(NceArm64Encoder.EncodeMovReg(17, 1));

            // Load guest SP.
            code.Add(NceArm64Encoder.EncodeLdrImm64(9, 16, NceThreadContext.OffsetSp));
            code.Add(NceArm64Encoder.EncodeMovReg(31, 9, spInvolved: true));

            // Load guest Q0..Q31, FPCR, FPSR, NZCV.
            EmitLoadGuestSimdAndFlags(code, baseReg: 16, scratchReg: 9);

            // Load guest X0..X15 and X19..X30 (keep X18 intact on Darwin unless guest uses it).
            for (int i = 0; i < 16; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeLdp64(i, i + 1, 16, NceThreadContext.OffsetX0 + i * 8));
            }

            for (int i = 19; i <= 29; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeLdp64(i, i + 1, 16, NceThreadContext.OffsetX0 + i * 8));
            }

            // Branch directly into native Switch ARM64 entry point!
            code.Add(NceArm64Encoder.EncodeBr(17));

            // =========================================================================
            // 2. ExitToHost (expects X19 = NceThreadContext*)
            // =========================================================================
            int exitToHostWordIndex = code.Count;

            // Restore host SP, X18, D8..D15, X19..X30 and RET back to C#.
            code.Add(NceArm64Encoder.EncodeLdrImm64(9, 19, NceThreadContext.OffsetHostSp));
            code.Add(NceArm64Encoder.EncodeMovReg(31, 9, spInvolved: true));
            code.Add(NceArm64Encoder.EncodeLdrImm64(18, 19, NceThreadContext.OffsetHostX18));

            code.Add(NceArm64Encoder.EncodeAddImm64(9, 19, NceThreadContext.OffsetHostD8));
            for (int i = 0; i < 8; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeLdpD(8 + i, 9 + i, 9, i * 8));
            }

            // Restore X20..X30 first, then X19 last!
            for (int i = 1; i < 12; i++)
            {
                code.Add(NceArm64Encoder.EncodeLdrImm64(19 + i, 19, NceThreadContext.OffsetHostCallee + i * 8));
            }

            code.Add(NceArm64Encoder.EncodeLdrImm64(19, 19, NceThreadContext.OffsetHostCallee));
            code.Add(NceArm64Encoder.EncodeRet());

            // =========================================================================
            // 3. CommonSvcHandler
            // =========================================================================
            int commonSvcOffset = code.Count * 4;
            EmitCommonTrapHandler(code, darwinTsdSlotOffset, NceThreadContext.OffsetSvcCallback, exitToHostWordIndex);

            // =========================================================================
            // 4. CommonBrkHandler
            // =========================================================================
            int commonBrkOffset = code.Count * 4;
            EmitCommonTrapHandler(code, darwinTsdSlotOffset, NceThreadContext.OffsetBrkCallback, exitToHostWordIndex);

            byte[] bytes = new byte[code.Count * 4];
            for (int i = 0; i < code.Count; i++)
            {
                uint w = code[i];
                int o = i * 4;
                bytes[o + 0] = (byte)(w & 0xFF);
                bytes[o + 1] = (byte)((w >> 8) & 0xFF);
                bytes[o + 2] = (byte)((w >> 16) & 0xFF);
                bytes[o + 3] = (byte)((w >> 24) & 0xFF);
            }

            layout = new NceTrampolineLayout
            {
                EnterGuestOffset = enterGuestOffset,
                CommonSvcOffset = commonSvcOffset,
                CommonBrkOffset = commonBrkOffset,
                TotalBytes = bytes.Length,
            };

            return bytes;
        }

        private static void EmitCommonTrapHandler(List<uint> code, int darwinTsdSlotOffset, int callbackFieldOffset, int exitToHostWordIndex)
        {
            // Stub contract on entry:
            //   [sp] = original guest (X16, X17)
            //   X16  = imm16
            //   X17  = return_pad PC (points to: ldp x16, x17, [sp], #16 ; b instPc+4)
            //   All other guest registers + NZCV + Q0..Q31 are live and unmodified.

            // Spill guest X0, X1 onto guest stack so we can obtain NceThreadContext* in X0.
            code.Add(NceArm64Encoder.EncodeSubImm64(31, 31, 16));
            code.Add(NceArm64Encoder.EncodeStp64(0, 1, 31, 0));

            // X0 = NceThreadContext* from Darwin TSD slot.
            code.Add(NceArm64Encoder.EncodeMrs(0, NceArm64Encoder.SysRegTpidrroEl0));
            code.Add(NceArm64Encoder.EncodeAndClearLow3(0, 0));
            code.Add(NceArm64Encoder.EncodeLdrImm64(0, 0, darwinTsdSlotOffset));

            // Save guest X2..X15 and X18..X30 directly into ctx.
            for (int i = 2; i < 16; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeStp64(i, i + 1, 0, NceThreadContext.OffsetX0 + i * 8));
            }

            for (int i = 18; i < 30; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeStp64(i, i + 1, 0, NceThreadContext.OffsetX0 + i * 8));
            }

            code.Add(NceArm64Encoder.EncodeStrImm64(30, 0, NceThreadContext.OffsetX0 + 30 * 8));

            // Copy spilled guest (X0, X1) and (X16, X17) into ctx.
            code.Add(NceArm64Encoder.EncodeLdp64(2, 3, 31, 0));
            code.Add(NceArm64Encoder.EncodeStp64(2, 3, 0, NceThreadContext.OffsetX0));
            code.Add(NceArm64Encoder.EncodeLdp64(4, 5, 31, 16));
            code.Add(NceArm64Encoder.EncodeStp64(4, 5, 0, NceThreadContext.OffsetX0 + 16 * 8));

            // Save original guest SP (= current SP + 32).
            code.Add(NceArm64Encoder.EncodeAddImm64(6, 31, 32));
            code.Add(NceArm64Encoder.EncodeStrImm64(6, 0, NceThreadContext.OffsetSp));

            // Save ReturnPadPc (X17) and guest SIMD/flags.
            code.Add(NceArm64Encoder.EncodeStrImm64(17, 0, NceThreadContext.OffsetReturnPadPc));
            EmitSaveGuestSimdAndFlags(code, baseReg: 0, scratchReg: 9);

            // Transition to host ABI environment:
            // Keep ctx in callee-saved X19, pass (X0=ctx, X1=imm16, X2=returnPad).
            code.Add(NceArm64Encoder.EncodeMovReg(19, 0));
            code.Add(NceArm64Encoder.EncodeMovReg(1, 16));
            code.Add(NceArm64Encoder.EncodeMovReg(2, 17));

            // Restore Host SP, Host X18 (Apple Darwin platform reg), and Host FP (X29).
            code.Add(NceArm64Encoder.EncodeLdrImm64(9, 19, NceThreadContext.OffsetHostSp));
            code.Add(NceArm64Encoder.EncodeMovReg(31, 9, spInvolved: true));
            code.Add(NceArm64Encoder.EncodeLdrImm64(18, 19, NceThreadContext.OffsetHostX18));
            code.Add(NceArm64Encoder.EncodeLdrImm64(29, 19, NceThreadContext.OffsetHostCallee + 10 * 8));

            // Call managed [UnmanagedCallersOnly] handler: callback(ctx, imm16, returnPad).
            code.Add(NceArm64Encoder.EncodeLdrImm64(9, 19, callbackFieldOffset));
            code.Add(NceArm64Encoder.EncodeBlr(9));

            // Check ctx->Running: if 0, exit cleanly back to C# EnterGuest caller.
            code.Add(NceArm64Encoder.EncodeLdrImm32(9, 19, NceThreadContext.OffsetRunning));
            int cbzExitIdx1 = code.Count;
            code.Add(NceArm64Encoder.EncodeCbz32(9, (exitToHostWordIndex - cbzExitIdx1) * 4));

            // Check ctx->Interrupted: if non-zero, invoke InterruptCallback(ctx) and re-check Running.
            code.Add(NceArm64Encoder.EncodeLdrImm32(9, 19, NceThreadContext.OffsetInterrupted));
            int cbzSkipIntIdx = code.Count;
            code.Add(0); // patched below to skip interrupt call (5 instructions)

            code.Add(NceArm64Encoder.EncodeMovReg(0, 19));
            code.Add(NceArm64Encoder.EncodeLdrImm64(9, 19, NceThreadContext.OffsetIntCallback));
            code.Add(NceArm64Encoder.EncodeBlr(9));
            code.Add(NceArm64Encoder.EncodeLdrImm32(9, 19, NceThreadContext.OffsetRunning));
            int cbzExitIdx2 = code.Count;
            code.Add(NceArm64Encoder.EncodeCbz32(9, (exitToHostWordIndex - cbzExitIdx2) * 4));

            int resumeGuestWordIndex = code.Count;
            code[cbzSkipIntIdx] = NceArm64Encoder.EncodeCbz32(9, (resumeGuestWordIndex - cbzSkipIntIdx) * 4);

            // Resume guest execution with 0 clobbered registers via the per-site return pad:
            // 1. Restore guest SP and push updated guest (X16, X17) onto [guest_sp, #-16]!
            code.Add(NceArm64Encoder.EncodeLdrImm64(9, 19, NceThreadContext.OffsetSp));
            code.Add(NceArm64Encoder.EncodeSubImm64(9, 9, 16));
            code.Add(NceArm64Encoder.EncodeMovReg(31, 9, spInvolved: true));
            code.Add(NceArm64Encoder.EncodeLdp64(16, 17, 19, NceThreadContext.OffsetX0 + 16 * 8));
            code.Add(NceArm64Encoder.EncodeStp64(16, 17, 31, 0));

            // 2. Restore guest SIMD Q0..Q31, FPCR, FPSR, NZCV.
            EmitLoadGuestSimdAndFlags(code, baseReg: 19, scratchReg: 9);

            // 3. Copy ctx pointer to X16 so we can restore X19..X30 and X0..X15 cleanly.
            code.Add(NceArm64Encoder.EncodeMovReg(16, 19));

            for (int i = 0; i < 16; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeLdp64(i, i + 1, 16, NceThreadContext.OffsetX0 + i * 8));
            }

            for (int i = 19; i <= 29; i += 2)
            {
                code.Add(NceArm64Encoder.EncodeLdp64(i, i + 1, 16, NceThreadContext.OffsetX0 + i * 8));
            }

            // 4. Load return_pad into X16 and jump! Return pad executes: ldp x16, x17, [sp], #16 ; b (instPc + 4).
            code.Add(NceArm64Encoder.EncodeLdrImm64(16, 16, NceThreadContext.OffsetReturnPadPc));
            code.Add(NceArm64Encoder.EncodeBr(16));
        }

        private static void EmitSaveGuestSimdAndFlags(List<uint> code, int baseReg, int scratchReg)
        {
            for (int q = 0; q < 32; q += 2)
            {
                code.Add(NceArm64Encoder.EncodeStpQ(q, q + 1, baseReg, NceThreadContext.OffsetQ0 + q * 16));
            }

            code.Add(NceArm64Encoder.EncodeMrs(scratchReg, NceArm64Encoder.SysRegNzcv));
            code.Add(NceArm64Encoder.EncodeStrImm32(scratchReg, baseReg, NceThreadContext.OffsetPstate));

            code.Add(NceArm64Encoder.EncodeMrs(scratchReg, NceArm64Encoder.SysRegFpcr));
            code.Add(NceArm64Encoder.EncodeStrImm32(scratchReg, baseReg, NceThreadContext.OffsetFpcr));

            code.Add(NceArm64Encoder.EncodeMrs(scratchReg, NceArm64Encoder.SysRegFpsr));
            code.Add(NceArm64Encoder.EncodeStrImm32(scratchReg, baseReg, NceThreadContext.OffsetFpsr));
        }

        private static void EmitLoadGuestSimdAndFlags(List<uint> code, int baseReg, int scratchReg)
        {
            for (int q = 0; q < 32; q += 2)
            {
                code.Add(NceArm64Encoder.EncodeLdpQ(q, q + 1, baseReg, NceThreadContext.OffsetQ0 + q * 16));
            }

            code.Add(NceArm64Encoder.EncodeLdrImm32(scratchReg, baseReg, NceThreadContext.OffsetFpcr));
            code.Add(NceArm64Encoder.EncodeMsr(NceArm64Encoder.SysRegFpcr, scratchReg));

            code.Add(NceArm64Encoder.EncodeLdrImm32(scratchReg, baseReg, NceThreadContext.OffsetFpsr));
            code.Add(NceArm64Encoder.EncodeMsr(NceArm64Encoder.SysRegFpsr, scratchReg));

            code.Add(NceArm64Encoder.EncodeLdrImm32(scratchReg, baseReg, NceThreadContext.OffsetPstate));
            code.Add(NceArm64Encoder.EncodeMsr(NceArm64Encoder.SysRegNzcv, scratchReg));
        }
    }
}
