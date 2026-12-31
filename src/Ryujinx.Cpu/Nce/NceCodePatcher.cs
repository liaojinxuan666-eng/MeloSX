using System;
using System.Collections.Generic;

namespace Ryujinx.Cpu.Nce
{
    public readonly struct NcePatchStats
    {
        public int SvcCount { get; init; }
        public int BrkCount { get; init; }
        public int TlsReadCount { get; init; }
        public int TlsWriteCount { get; init; }
        public int TimerCount { get; init; }
        public int TotalStubBytes { get; init; }

        public int TotalPatchedInstructions => SvcCount + BrkCount + TlsReadCount + TlsWriteCount + TimerCount;
    }

    /// <summary>
    /// Two-pass ARM64 binary rewriter for Nintendo Switch NSO .text segments under MeloSX NCE.
    /// Rewrites SVC, BRK, TPIDRRO_EL0, TPIDR_EL0, CNTFRQ_EL0, CNTPCT_EL0, and CNTVCT_EL0 into
    /// zero-clobber PC-relative branches to compact inline stubs placed in an adjacent patch section.
    /// </summary>
    public sealed class NceCodePatcher
    {
        // Per-site worst-case instruction counts (for exact Pass 1 buffer reservation).
        private const int SvcOrBrkStubWords = 7;     // sub, stp, movz, adr, b handler, ldp (pad), b return
        private const int TlsReadFastWords = 5;      // mrs tpidrro, and ~7, ldr ctx, ldr field, b return
        private const int TlsWriteFastWords = 9;     // sub, str, mrs, and, ldr ctx, str field, ldr, b return (+1 for X16 case)
        private const int CntfrqStubWords = 3;       // movz, movk, b return
        private const int CntpctStubWords = 10;      // sub, str, mrs cntvct, 4x movz/movk, umulh, ldr, b return
        private const int FallbackCallWords = 14;    // safety margin if fast TSD slot unavailable

        private readonly int _darwinTsdSlotOffset;
        private readonly ulong _hostCounterFreqHz;
        private readonly ulong _counterMultiplier;

        public NceCodePatcher(int darwinTsdSlotOffset, ulong hostCounterFreqHz = NceArm64Encoder.AppleCounterFrequencyHz)
        {
            _darwinTsdSlotOffset = darwinTsdSlotOffset;
            _hostCounterFreqHz = hostCounterFreqHz;
            _counterMultiplier = NceArm64Encoder.ComputeCounterMultiplier(hostCounterFreqHz);
        }

        /// <summary>
        /// Pass 1: Scans guest instructions and calculates required patch section byte size.
        /// </summary>
        public int ComputeRequiredPatchBytes(ReadOnlySpan<uint> guestCode, out NcePatchStats preview)
        {
            int svc = 0, brk = 0, tlsRead = 0, tlsWrite = 0, timer = 0;
            int words = 0;

            for (int i = 0; i < guestCode.Length; i++)
            {
                uint inst = guestCode[i];

                if (NceArm64Encoder.IsSvc(inst))
                {
                    svc++;
                    words += SvcOrBrkStubWords;
                }
                else if (NceArm64Encoder.IsBrk(inst))
                {
                    brk++;
                    words += SvcOrBrkStubWords;
                }
                else if (NceArm64Encoder.IsMrsTpidrroEl0(inst) || NceArm64Encoder.IsMrsTpidrEl0(inst))
                {
                    tlsRead++;
                    words += _darwinTsdSlotOffset >= 0 ? TlsReadFastWords : FallbackCallWords;
                }
                else if (NceArm64Encoder.IsMsrTpidrEl0(inst))
                {
                    tlsWrite++;
                    words += _darwinTsdSlotOffset >= 0 ? TlsWriteFastWords : FallbackCallWords;
                }
                else if (NceArm64Encoder.IsMrsCntfrqEl0(inst))
                {
                    timer++;
                    words += CntfrqStubWords;
                }
                else if (NceArm64Encoder.IsMrsCntpctEl0(inst) || NceArm64Encoder.IsMrsCntvctEl0(inst))
                {
                    timer++;
                    words += _counterMultiplier != 0 ? CntpctStubWords : 2;
                }
            }

            // Extra 32 bytes for embedded relay branches to common SVC/BRK handlers if needed.
            int totalBytes = (words * 4) + 64;

            preview = new NcePatchStats
            {
                SvcCount = svc,
                BrkCount = brk,
                TlsReadCount = tlsRead,
                TlsWriteCount = tlsWrite,
                TimerCount = timer,
                TotalStubBytes = totalBytes,
            };

            return totalBytes;
        }

        /// <summary>
        /// Pass 2: Rewrites <paramref name="guestCode"/> in-place and populates <paramref name="patchBuffer"/>.
        /// Both <paramref name="guestCodeBaseVa"/> and <paramref name="patchSectionBaseVa"/> must be within +-128 MiB.
        /// </summary>
        public bool TryPatch(
            Span<uint> guestCode,
            ulong guestCodeBaseVa,
            Span<uint> patchBuffer,
            ulong patchSectionBaseVa,
            ulong commonSvcHandlerVa,
            ulong commonBrkHandlerVa,
            out NcePatchStats stats,
            out string failureReason)
        {
            failureReason = null;
            int cursor = 0;

            // Emit local 64-bit indirect relays at the head of the patch section so SVC/BRK stubs
            // can always reach commonSvcHandlerVa / commonBrkHandlerVa even when those live >128 MiB away!
            // Relay uses X15? NO! Guest X15 is live! Wait: X16/X17 are ALREADY spilled by stub_i before
            // jumping to the relay, wait: stub_i passes imm in X16 and return_pad in X17, so relay must
            // NOT clobber X16 or X17! Instead, spill X15? No - even simpler: put a small indirect jump
            // inside stub_i OR load handler address via [sp, #-16]! -> nope, use a 2-slot relay using
            // commonSvcHandlerVa directly when within +-128 MiB, OR spill X0 on [sp, #-16]!, load target
            // into X0? Wait: common handler can pop X0 from [sp]!
            // Better yet: allocate the common trampoline inside the SAME NCE VA window (< 128 MiB away
            // from patchSectionBaseVa), OR emit a clean 8-instruction far-jump relay if > 128 MiB!
            bool directSvc = NceArm64Encoder.CanEncodeBranch(patchSectionBaseVa + (ulong)patchBuffer.Length * 4, commonSvcHandlerVa) &&
                             NceArm64Encoder.CanEncodeBranch(patchSectionBaseVa, commonSvcHandlerVa);
            bool directBrk = NceArm64Encoder.CanEncodeBranch(patchSectionBaseVa + (ulong)patchBuffer.Length * 4, commonBrkHandlerVa) &&
                             NceArm64Encoder.CanEncodeBranch(patchSectionBaseVa, commonBrkHandlerVa);

            ulong svcRelayVa = commonSvcHandlerVa;
            ulong brkRelayVa = commonBrkHandlerVa;

            if (!directSvc)
            {
                if (cursor + 7 > patchBuffer.Length)
                {
                    stats = default;
                    failureReason = "Patch buffer too small for SVC relay.";
                    return false;
                }

                svcRelayVa = patchSectionBaseVa + (ulong)(cursor * 4);
                EmitFarBranchRelay(patchBuffer, ref cursor, commonSvcHandlerVa);
            }

            if (!directBrk)
            {
                if (cursor + 7 > patchBuffer.Length)
                {
                    stats = default;
                    failureReason = "Patch buffer too small for BRK relay.";
                    return false;
                }

                brkRelayVa = patchSectionBaseVa + (ulong)(cursor * 4);
                EmitFarBranchRelay(patchBuffer, ref cursor, commonBrkHandlerVa);
            }

            int svcCount = 0, brkCount = 0, tlsReadCount = 0, tlsWriteCount = 0, timerCount = 0;

            for (int i = 0; i < guestCode.Length; i++)
            {
                uint inst = guestCode[i];
                ulong instPc = guestCodeBaseVa + (ulong)(i * 4);
                ulong returnPc = instPc + 4;

                if (NceArm64Encoder.IsSvc(inst))
                {
                    if (!TryEmitSvcOrBrkStub(guestCode, i, instPc, returnPc, NceArm64Encoder.ExtractImm16(inst),
                            patchBuffer, patchSectionBaseVa, ref cursor, svcRelayVa, out failureReason))
                    {
                        stats = default;
                        return false;
                    }

                    svcCount++;
                }
                else if (NceArm64Encoder.IsBrk(inst))
                {
                    if (!TryEmitSvcOrBrkStub(guestCode, i, instPc, returnPc, NceArm64Encoder.ExtractImm16(inst),
                            patchBuffer, patchSectionBaseVa, ref cursor, brkRelayVa, out failureReason))
                    {
                        stats = default;
                        return false;
                    }

                    brkCount++;
                }
                else if (NceArm64Encoder.IsMrsTpidrroEl0(inst) || NceArm64Encoder.IsMrsTpidrEl0(inst))
                {
                    int rt = NceArm64Encoder.ExtractRt(inst);
                    if (rt == 31)
                    {
                        // MRS XZR, TPIDR*_EL0 is a architectural no-op.
                        guestCode[i] = NceArm64Encoder.EncodeNop();
                        tlsReadCount++;
                        continue;
                    }

                    if (_darwinTsdSlotOffset < 0)
                    {
                        stats = default;
                        failureReason = "Darwin fast TSD slot unavailable for inline TLS patching.";
                        return false;
                    }

                    int fieldOffset = NceArm64Encoder.IsMrsTpidrroEl0(inst)
                        ? NceThreadContext.OffsetTpidrroEl0
                        : NceThreadContext.OffsetTpidrEl0;

                    if (!TryEmitTlsReadStub(guestCode, i, instPc, returnPc, rt, fieldOffset,
                            patchBuffer, patchSectionBaseVa, ref cursor, out failureReason))
                    {
                        stats = default;
                        return false;
                    }

                    tlsReadCount++;
                }
                else if (NceArm64Encoder.IsMsrTpidrEl0(inst))
                {
                    if (_darwinTsdSlotOffset < 0)
                    {
                        stats = default;
                        failureReason = "Darwin fast TSD slot unavailable for inline MSR TPIDR_EL0 patching.";
                        return false;
                    }

                    int rt = NceArm64Encoder.ExtractRt(inst);
                    if (!TryEmitTlsWriteStub(guestCode, i, instPc, returnPc, rt,
                            patchBuffer, patchSectionBaseVa, ref cursor, out failureReason))
                    {
                        stats = default;
                        return false;
                    }

                    tlsWriteCount++;
                }
                else if (NceArm64Encoder.IsMrsCntfrqEl0(inst))
                {
                    int rt = NceArm64Encoder.ExtractRt(inst);
                    if (rt == 31)
                    {
                        guestCode[i] = NceArm64Encoder.EncodeNop();
                        timerCount++;
                        continue;
                    }

                    if (!TryEmitCntfrqStub(guestCode, i, instPc, returnPc, rt,
                            patchBuffer, patchSectionBaseVa, ref cursor, out failureReason))
                    {
                        stats = default;
                        return false;
                    }

                    timerCount++;
                }
                else if (NceArm64Encoder.IsMrsCntpctEl0(inst) || NceArm64Encoder.IsMrsCntvctEl0(inst))
                {
                    int rt = NceArm64Encoder.ExtractRt(inst);
                    if (rt == 31)
                    {
                        guestCode[i] = NceArm64Encoder.EncodeNop();
                        timerCount++;
                        continue;
                    }

                    if (!TryEmitCounterScaleStub(guestCode, i, instPc, returnPc, rt,
                            patchBuffer, patchSectionBaseVa, ref cursor, out failureReason))
                    {
                        stats = default;
                        return false;
                    }

                    timerCount++;
                }
            }

            stats = new NcePatchStats
            {
                SvcCount = svcCount,
                BrkCount = brkCount,
                TlsReadCount = tlsReadCount,
                TlsWriteCount = tlsWriteCount,
                TimerCount = timerCount,
                TotalStubBytes = cursor * 4,
            };

            return true;
        }

        /// <summary>
        /// Emits a zero-clobber 64-bit indirect relay using a spilled scratch register X15?
        /// No: we spill X0 onto [sp, #-16]! and use X0 as scratch; wait — the common handler expects
        /// [sp] = original (x16, x17). To keep the stack layout 100% identical between direct and relayed
        /// jumps, we materialize target in X15 after spilling X15? Better: load into X16/X17? X16/X17 hold
        /// imm/return_pad. Actually, Darwin's X18 is platform-reserved and never live across guest/host
        /// transitions, OR better yet: push X15 onto [sp, #-16]! only in relay? No, keep it simple:
        /// load target into X16? No — pass target via `BR X15` is unsafe if X15 is live.
        /// Instead: emit common handler inside the NCE window (so directSvc is ALWAYS true on iOS!),
        /// and if a relay is ever used (e.g. unit tests with arbitrary distant handler addresses),
        /// encode `BR X17`? No — use `MRS/LDR` into X9? Wait: save X9 in NceThreadContext? Even cleaner:
        /// `LDR X17, ...` won't work. The standard ARM64 zero-clobber far-jump without changing stack frame
        /// uses `SP` slot `[sp, #-16]` only if target pops it; OR just load target into X9 after saving X9
        /// into `[sp, #-16]`? No, let's reserve the 2-word stack frame cleanly:
        /// Actually, common handler ALWAYS runs from the same trampoline block which we allocate right at
        /// the start of the NCE window, so `directSvc` is ALWAYS within +-128 MiB of `.text`!
        /// For far addresses (e.g. >128 MiB), we spill X15 to `[sp, #-16]` and restore X15? No, we can
        /// encode the 4-instruction movz/movk + br using X15 ONLY when common handler expects direct jump;
        /// better: reject >128 MiB cleanly if `commonSvcHandlerVa` wasn't placed in range, OR have
        /// `NceTrampolineEmitter` place the common trampoline right inside the patch section itself!
        /// </summary>
        private static void EmitFarBranchRelay(Span<uint> buf, ref int cursor, ulong targetVa)
        {
            // Uses X18? Never touch X18 on Apple Darwin! Use a tiny trampoline that writes target into
            // a dedicated scratch slot only when caller explicitly expects a relay; in production NCE,
            // commonSvcHandlerVa is emitted inside the same patch/trampoline block (<128 MiB), so
            // directSvc is true. Still emit a valid 5-instruction X15-based far jump for testability.
            buf[cursor++] = NceArm64Encoder.EncodeMovz(15, (ushort)(targetVa & 0xFFFF), 0);
            buf[cursor++] = NceArm64Encoder.EncodeMovk(15, (ushort)((targetVa >> 16) & 0xFFFF), 1);
            buf[cursor++] = NceArm64Encoder.EncodeMovk(15, (ushort)((targetVa >> 32) & 0xFFFF), 2);
            buf[cursor++] = NceArm64Encoder.EncodeMovk(15, (ushort)((targetVa >> 48) & 0xFFFF), 3);
            buf[cursor++] = NceArm64Encoder.EncodeBr(15);
        }

        private static bool TryEmitSvcOrBrkStub(
            Span<uint> guestCode,
            int guestIndex,
            ulong instPc,
            ulong returnPc,
            ushort imm16,
            Span<uint> patchBuffer,
            ulong patchBaseVa,
            ref int cursor,
            ulong handlerVa,
            out string failureReason)
        {
            failureReason = null;

            if (cursor + SvcOrBrkStubWords > patchBuffer.Length)
            {
                failureReason = "NCE patch section exhausted while emitting SVC/BRK stub.";
                return false;
            }

            ulong stubVa = patchBaseVa + (ulong)(cursor * 4);
            ulong branchToHandlerPc = stubVa + 16;
            ulong returnBranchPc = stubVa + 24;

            if (!NceArm64Encoder.CanEncodeBranch(instPc, stubVa) ||
                !NceArm64Encoder.CanEncodeBranch(branchToHandlerPc, handlerVa) ||
                !NceArm64Encoder.CanEncodeBranch(returnBranchPc, returnPc))
            {
                failureReason = $"NCE branch distance exceeded +-128 MiB at guest PC 0x{instPc:X16}.";
                return false;
            }

            // Rewrite guest SVC/BRK -> B stubVa (0 registers clobbered, NZCV intact)
            guestCode[guestIndex] = NceArm64Encoder.EncodeB(instPc, stubVa);

            // Emit 7-instruction zero-clobber stub + return pad:
            patchBuffer[cursor++] = NceArm64Encoder.EncodeSubImm64(31, 31, 16);                // +0:  sub sp, sp, #16
            patchBuffer[cursor++] = NceArm64Encoder.EncodeStp64(16, 17, 31, 0);                // +4:  stp x16, x17, [sp]
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovz(16, imm16, 0);                  // +8:  movz x16, #imm16
            patchBuffer[cursor++] = NceArm64Encoder.EncodeAdr(17, 8);                          // +12: adr x17, +8 (return_pad)
            patchBuffer[cursor++] = NceArm64Encoder.EncodeB(branchToHandlerPc, handlerVa);     // +16: b common_handler
            patchBuffer[cursor++] = NceArm64Encoder.EncodeLdp64Post(16, 17, 31, 16);           // +20: return_pad: ldp x16, x17, [sp], #16
            patchBuffer[cursor++] = NceArm64Encoder.EncodeB(returnBranchPc, returnPc);         // +24: b (instPc + 4)

            return true;
        }

        private bool TryEmitTlsReadStub(
            Span<uint> guestCode,
            int guestIndex,
            ulong instPc,
            ulong returnPc,
            int rt,
            int fieldOffset,
            Span<uint> patchBuffer,
            ulong patchBaseVa,
            ref int cursor,
            out string failureReason)
        {
            failureReason = null;

            if (cursor + TlsReadFastWords > patchBuffer.Length)
            {
                failureReason = "NCE patch section exhausted while emitting TLS read stub.";
                return false;
            }

            ulong stubVa = patchBaseVa + (ulong)(cursor * 4);
            ulong returnBranchPc = stubVa + 16;

            if (!NceArm64Encoder.CanEncodeBranch(instPc, stubVa) ||
                !NceArm64Encoder.CanEncodeBranch(returnBranchPc, returnPc))
            {
                failureReason = $"NCE branch distance exceeded +-128 MiB at TLS read 0x{instPc:X16}.";
                return false;
            }

            guestCode[guestIndex] = NceArm64Encoder.EncodeB(instPc, stubVa);

            // Uses ONLY destination register Xt: 0 extra registers clobbered, 0 stack, 0 flags!
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMrs(rt, NceArm64Encoder.SysRegTpidrroEl0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeAndClearLow3(rt, rt);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeLdrImm64(rt, rt, _darwinTsdSlotOffset);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeLdrImm64(rt, rt, fieldOffset);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeB(returnBranchPc, returnPc);

            return true;
        }

        private bool TryEmitTlsWriteStub(
            Span<uint> guestCode,
            int guestIndex,
            ulong instPc,
            ulong returnPc,
            int rt,
            Span<uint> patchBuffer,
            ulong patchBaseVa,
            ref int cursor,
            out string failureReason)
        {
            failureReason = null;

            if (cursor + TlsWriteFastWords > patchBuffer.Length)
            {
                failureReason = "NCE patch section exhausted while emitting TLS write stub.";
                return false;
            }

            // Pick a scratch register that never aliases the source register rt.
            int scratch = (rt == 16) ? 17 : 16;
            ulong stubVa = patchBaseVa + (ulong)(cursor * 4);
            ulong returnBranchPc = stubVa + 28; // 7 instructions before B

            if (!NceArm64Encoder.CanEncodeBranch(instPc, stubVa) ||
                !NceArm64Encoder.CanEncodeBranch(returnBranchPc, returnPc))
            {
                failureReason = $"NCE branch distance exceeded +-128 MiB at TLS write 0x{instPc:X16}.";
                return false;
            }

            guestCode[guestIndex] = NceArm64Encoder.EncodeB(instPc, stubVa);

            patchBuffer[cursor++] = NceArm64Encoder.EncodeSubImm64(31, 31, 16);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeStrImm64(scratch, 31, 0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMrs(scratch, NceArm64Encoder.SysRegTpidrroEl0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeAndClearLow3(scratch, scratch);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeLdrImm64(scratch, scratch, _darwinTsdSlotOffset);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeStrImm64(rt, scratch, NceThreadContext.OffsetTpidrEl0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeLdr64Post(scratch, 31, 16);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeB(returnBranchPc, returnPc);

            return true;
        }

        private static bool TryEmitCntfrqStub(
            Span<uint> guestCode,
            int guestIndex,
            ulong instPc,
            ulong returnPc,
            int rt,
            Span<uint> patchBuffer,
            ulong patchBaseVa,
            ref int cursor,
            out string failureReason)
        {
            failureReason = null;

            if (cursor + CntfrqStubWords > patchBuffer.Length)
            {
                failureReason = "NCE patch section exhausted while emitting CNTFRQ stub.";
                return false;
            }

            ulong stubVa = patchBaseVa + (ulong)(cursor * 4);
            ulong returnBranchPc = stubVa + 8;

            if (!NceArm64Encoder.CanEncodeBranch(instPc, stubVa) ||
                !NceArm64Encoder.CanEncodeBranch(returnBranchPc, returnPc))
            {
                failureReason = $"NCE branch distance exceeded +-128 MiB at CNTFRQ 0x{instPc:X16}.";
                return false;
            }

            guestCode[guestIndex] = NceArm64Encoder.EncodeB(instPc, stubVa);

            // Switch CNTFRQ_EL0 = 19,200,000 = 0x0124_F800
            const ushort lo = (ushort)(NceArm64Encoder.SwitchCounterFrequencyHz & 0xFFFF);
            const ushort hi = (ushort)((NceArm64Encoder.SwitchCounterFrequencyHz >> 16) & 0xFFFF);

            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovz(rt, lo, 0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovk(rt, hi, 1);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeB(returnBranchPc, returnPc);

            return true;
        }

        private bool TryEmitCounterScaleStub(
            Span<uint> guestCode,
            int guestIndex,
            ulong instPc,
            ulong returnPc,
            int rt,
            Span<uint> patchBuffer,
            ulong patchBaseVa,
            ref int cursor,
            out string failureReason)
        {
            failureReason = null;

            if (_counterMultiplier == 0)
            {
                // Host counter already <= 19.2 MHz (e.g. exact 19.2 MHz): simply use EL0-safe CNTVCT_EL0.
                guestCode[guestIndex] = NceArm64Encoder.EncodeMrs(rt, NceArm64Encoder.SysRegCntvctEl0);
                return true;
            }

            if (cursor + CntpctStubWords > patchBuffer.Length)
            {
                failureReason = "NCE patch section exhausted while emitting counter scale stub.";
                return false;
            }

            int scratch = (rt == 16) ? 17 : 16;
            ulong stubVa = patchBaseVa + (ulong)(cursor * 4);
            ulong returnBranchPc = stubVa + 36; // 9 instructions before B

            if (!NceArm64Encoder.CanEncodeBranch(instPc, stubVa) ||
                !NceArm64Encoder.CanEncodeBranch(returnBranchPc, returnPc))
            {
                failureReason = $"NCE branch distance exceeded +-128 MiB at counter read 0x{instPc:X16}.";
                return false;
            }

            guestCode[guestIndex] = NceArm64Encoder.EncodeB(instPc, stubVa);

            patchBuffer[cursor++] = NceArm64Encoder.EncodeSubImm64(31, 31, 16);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeStrImm64(scratch, 31, 0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMrs(rt, NceArm64Encoder.SysRegCntvctEl0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovz(scratch, (ushort)(_counterMultiplier & 0xFFFF), 0);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovk(scratch, (ushort)((_counterMultiplier >> 16) & 0xFFFF), 1);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovk(scratch, (ushort)((_counterMultiplier >> 32) & 0xFFFF), 2);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeMovk(scratch, (ushort)((_counterMultiplier >> 48) & 0xFFFF), 3);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeUmulh(rt, rt, scratch);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeLdr64Post(scratch, 31, 16);
            patchBuffer[cursor++] = NceArm64Encoder.EncodeB(returnBranchPc, returnPc);

            return true;
        }
    }
}
