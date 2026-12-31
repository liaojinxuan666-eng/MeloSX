using NUnit.Framework;
using Ryujinx.Common.Configuration;
using Ryujinx.Cpu.Nce;
using Ryujinx.Memory;
using System;
using System.Runtime.InteropServices;

namespace Ryujinx.Tests
{
    [TestFixture]
    public sealed class MeloSXTests
    {
        [Test]
        public void NceThreadContext_LayoutMatchesExactPinnedOffsets()
        {
            Assert.That(Marshal.SizeOf<NceThreadContext>(), Is.EqualTo(NceThreadContext.TotalSize));
            Assert.That(NceThreadContext.OffsetQ0 % 16, Is.EqualTo(0), "SIMD Q0 array must be 16-byte aligned");
            Assert.That(NceThreadContext.OffsetHostSp, Is.EqualTo(0x330));
            Assert.That(NceThreadContext.OffsetHostX18, Is.EqualTo(0x338));
            Assert.That(NceThreadContext.OffsetRunning, Is.EqualTo(0x3E0));
            Assert.That(NceThreadContext.OffsetReturnPadPc, Is.EqualTo(0x408));
        }

        [Test]
        public void NceArm64Encoder_InstructionDecodersAndBranchRoundTrip()
        {
            uint svc = 0xD400_0001u | (0x26u << 5); // SVC #0x26
            uint brk = 0xD420_0000u | (0x1234u << 5); // BRK #0x1234
            uint mrsTpidrro = NceArm64Encoder.EncodeMrs(8, NceArm64Encoder.SysRegTpidrroEl0);
            uint mrsTpidr = NceArm64Encoder.EncodeMrs(16, NceArm64Encoder.SysRegTpidrEl0);
            uint msrTpidr = NceArm64Encoder.EncodeMsr(NceArm64Encoder.SysRegTpidrEl0, 16);
            uint mrsCntfrq = NceArm64Encoder.EncodeMrs(0, NceArm64Encoder.SysRegCntfrqEl0);
            uint mrsCntpct = NceArm64Encoder.EncodeMrs(16, NceArm64Encoder.SysRegCntpctEl0);
            uint mrsCntvct = NceArm64Encoder.EncodeMrs(3, NceArm64Encoder.SysRegCntvctEl0);

            Assert.That(NceArm64Encoder.IsSvc(svc), Is.True);
            Assert.That(NceArm64Encoder.ExtractImm16(svc), Is.EqualTo(0x26));
            Assert.That(NceArm64Encoder.IsBrk(brk), Is.True);
            Assert.That(NceArm64Encoder.ExtractImm16(brk), Is.EqualTo(0x1234));
            Assert.That(NceArm64Encoder.IsMrsTpidrroEl0(mrsTpidrro), Is.True);
            Assert.That(NceArm64Encoder.ExtractRt(mrsTpidrro), Is.EqualTo(8));
            Assert.That(NceArm64Encoder.IsMrsTpidrEl0(mrsTpidr), Is.True);
            Assert.That(NceArm64Encoder.ExtractRt(mrsTpidr), Is.EqualTo(16));
            Assert.That(NceArm64Encoder.IsMsrTpidrEl0(msrTpidr), Is.True);
            Assert.That(NceArm64Encoder.ExtractRt(msrTpidr), Is.EqualTo(16));
            Assert.That(NceArm64Encoder.IsMrsCntfrqEl0(mrsCntfrq), Is.True);
            Assert.That(NceArm64Encoder.IsMrsCntpctEl0(mrsCntpct), Is.True);
            Assert.That(NceArm64Encoder.IsMrsCntvctEl0(mrsCntvct), Is.True);

            // Forward and backward branch encode/decode round-trip.
            const ulong fromPc = 0x10_0100_0000UL;
            const ulong fwdTarget = 0x10_05AB_C124UL;
            const ulong bwdTarget = 0x10_0010_0080UL;

            uint fwdBranch = NceArm64Encoder.EncodeB(fromPc, fwdTarget);
            uint bwdBranch = NceArm64Encoder.EncodeB(fromPc, bwdTarget);

            Assert.That(NceArm64Encoder.DecodeBranchTarget(fromPc, fwdBranch), Is.EqualTo(fwdTarget));
            Assert.That(NceArm64Encoder.DecodeBranchTarget(fromPc, bwdBranch), Is.EqualTo(bwdTarget));
            Assert.That(NceArm64Encoder.CanEncodeBranch(fromPc, fromPc + 200UL * 1024 * 1024), Is.False);
        }

        [Test]
        public void NceArm64Encoder_CounterMultiplier_Apple24MHzToSwitch19_2MHz()
        {
            ulong multiplier = NceArm64Encoder.ComputeCounterMultiplier(
                NceArm64Encoder.AppleCounterFrequencyHz,
                NceArm64Encoder.SwitchCounterFrequencyHz);

            Assert.That(multiplier, Is.EqualTo(0xCCCC_CCCC_CCCC_CCCDUL));

            ulong[] samples = [0UL, 1UL, 4UL, 5UL, 25UL, 24_000_000UL, 1_000_000_000UL, 123_456_789_012UL];
            foreach (ulong ticks in samples)
            {
                ulong umulh = (ulong)(((UInt128)ticks * multiplier) >> 64);
                ulong expected = (ulong)(((UInt128)ticks * NceArm64Encoder.SwitchCounterFrequencyHz) / NceArm64Encoder.AppleCounterFrequencyHz);
                Assert.That(umulh, Is.EqualTo(expected), $"Mismatch for host ticks={ticks}");
            }
        }

        [Test]
        public void NceCodePatcher_RewritesAllPrivilegedAndSystemInstructionsCleanly()
        {
            const ulong patchBaseVa = 0x10_0000_0000UL;
            const ulong guestBaseVa = 0x10_0100_0000UL;
            const ulong svcHandlerVa = 0x10_0000_0200UL;
            const ulong brkHandlerVa = 0x10_0000_0400UL;

            uint[] guestCode =
            [
                NceArm64Encoder.EncodeNop(),
                0xD400_0001u | (0x01u << 5),                                    // SVC #1
                NceArm64Encoder.EncodeMrs(8, NceArm64Encoder.SysRegTpidrroEl0), // MRS X8, TPIDRRO_EL0
                NceArm64Encoder.EncodeMrs(9, NceArm64Encoder.SysRegTpidrEl0),   // MRS X9, TPIDR_EL0
                NceArm64Encoder.EncodeMsr(NceArm64Encoder.SysRegTpidrEl0, 16),  // MSR TPIDR_EL0, X16 (scratch alias test!)
                NceArm64Encoder.EncodeMrs(0, NceArm64Encoder.SysRegCntfrqEl0),  // MRS X0, CNTFRQ_EL0
                NceArm64Encoder.EncodeMrs(16, NceArm64Encoder.SysRegCntpctEl0), // MRS X16, CNTPCT_EL0 (scratch alias test!)
                NceArm64Encoder.EncodeMrs(2, NceArm64Encoder.SysRegCntvctEl0),  // MRS X2, CNTVCT_EL0
                0xD420_0000u | (0x0042u << 5),                                  // BRK #0x42
                NceArm64Encoder.EncodeRet(),
            ];

            NceCodePatcher patcher = new(darwinTsdSlotOffset: 0x100, hostCounterFreqHz: 24_000_000UL);
            int requiredBytes = patcher.ComputeRequiredPatchBytes(guestCode, out NcePatchStats preview);

            Assert.That(preview.SvcCount, Is.EqualTo(1));
            Assert.That(preview.BrkCount, Is.EqualTo(1));
            Assert.That(preview.TlsReadCount, Is.EqualTo(2));
            Assert.That(preview.TlsWriteCount, Is.EqualTo(1));
            Assert.That(preview.TimerCount, Is.EqualTo(3));
            Assert.That(requiredBytes, Is.GreaterThan(0));

            uint[] patchBuffer = new uint[requiredBytes / 4];
            bool ok = patcher.TryPatch(
                guestCode,
                guestBaseVa,
                patchBuffer,
                patchBaseVa,
                svcHandlerVa,
                brkHandlerVa,
                out NcePatchStats actual,
                out string failure);

            Assert.That(ok, Is.True, failure);
            Assert.That(actual.TotalPatchedInstructions, Is.EqualTo(8));
            Assert.That(guestCode[0], Is.EqualTo(NceArm64Encoder.EncodeNop()));
            Assert.That(guestCode[9], Is.EqualTo(NceArm64Encoder.EncodeRet()));

            // Verify SVC instruction at index 1 was replaced by a B to patch arena, and its return pad jumps back to index 2.
            ulong svcSitePc = guestBaseVa + 4;
            ulong svcStubVa = NceArm64Encoder.DecodeBranchTarget(svcSitePc, guestCode[1]);
            Assert.That(svcStubVa, Is.GreaterThanOrEqualTo(patchBaseVa));
            Assert.That(svcStubVa, Is.LessThan(patchBaseVa + (ulong)requiredBytes));

            int stubWordIndex = (int)((svcStubVa - patchBaseVa) / 4);
            // Layout: [0] sub sp, [1] stp x16,x17, [2] movz x16,#imm, [3] adr x17,#8, [4] b svcHandler, [5] ldp x16,x17 (returnPad), [6] b nextPc
            ulong returnBranchPc = svcStubVa + 6 * 4;
            ulong resumedPc = NceArm64Encoder.DecodeBranchTarget(returnBranchPc, patchBuffer[stubWordIndex + 6]);
            Assert.That(resumedPc, Is.EqualTo(svcSitePc + 4));
        }

        [Test]
        public void NceCodePatcher_RejectsOutOfRangePatchArena()
        {
            uint[] guestCode = [0xD400_0001u]; // SVC #0
            uint[] patchBuffer = new uint[64];
            NceCodePatcher patcher = new(darwinTsdSlotOffset: 0x100);

            bool ok = patcher.TryPatch(
                guestCode,
                guestCodeBaseVa: 0x20_0000_0000UL,
                patchBuffer,
                patchSectionBaseVa: 0x10_0000_0000UL, // > 128 MiB away
                commonSvcHandlerVa: 0x10_0000_0000UL,
                commonBrkHandlerVa: 0x10_0000_0000UL,
                out _,
                out string failure);

            Assert.That(ok, Is.False);
            Assert.That(failure, Is.Not.Null.And.Not.Empty);
        }

        [Test]
        public void NceTrampolineEmitter_EmitsAlignedNonEmptyMachineCode()
        {
            byte[] code = NceTrampolineEmitter.Emit(darwinTsdSlotOffset: 0x100, out NceTrampolineLayout layout);

            Assert.That(code.Length, Is.EqualTo(layout.TotalBytes));
            Assert.That(code.Length % 4, Is.EqualTo(0));
            Assert.That(layout.EnterGuestOffset, Is.EqualTo(0));
            Assert.That(layout.CommonSvcOffset, Is.GreaterThan(0));
            Assert.That(layout.CommonBrkOffset, Is.GreaterThan(layout.CommonSvcOffset));
            Assert.That(layout.TotalBytes, Is.GreaterThan(layout.CommonBrkOffset));
        }

        [Test]
        public void TpuConfig_ResolveProfile_AppliesExpectedGpuFillrateSavings()
        {
            TpuEffectiveProfile off = TpuConfig.ResolveProfile(TpuModeLevel.Off, 1.0f, -1f, false, hostProcessorCount: 6);
            Assert.That(off.EffectiveResScale, Is.EqualTo(1.0f));
            Assert.That(off.EstimatedFragmentSavingsPercent, Is.EqualTo(0));
            Assert.That(off.EnableMoltenVkDataflowTuning, Is.False);

            TpuEffectiveProfile balanced = TpuConfig.ResolveProfile(TpuModeLevel.Balanced, 1.0f, 16f, false, hostProcessorCount: 6);
            Assert.That(balanced.EffectiveResScale, Is.EqualTo(0.67f).Within(0.001f));
            Assert.That(balanced.EffectiveMaxAnisotropy, Is.EqualTo(2.0f));
            Assert.That(balanced.ForceTextureRecompression, Is.True);
            Assert.That(balanced.EnableSuballocationPooling, Is.True);
            Assert.That(balanced.EnableMoltenVkDataflowTuning, Is.True);
            Assert.That(balanced.BackgroundShaderWorkers, Is.EqualTo(3));
            Assert.That(balanced.EstimatedFragmentSavingsPercent, Is.EqualTo(55));

            TpuEffectiveProfile ultra = TpuConfig.ResolveProfile(TpuModeLevel.Ultra, 1.0f, -1f, false, hostProcessorCount: 6);
            Assert.That(ultra.EffectiveResScale, Is.EqualTo(0.50f).Within(0.001f));
            Assert.That(ultra.EffectiveMaxAnisotropy, Is.EqualTo(1.0f));
            Assert.That(ultra.EstimatedFragmentSavingsPercent, Is.EqualTo(75));

            // User downscale below TPU cap must never be raised upward.
            TpuEffectiveProfile userLower = TpuConfig.ResolveProfile(TpuModeLevel.Balanced, 0.40f, 1.0f, true, hostProcessorCount: 6);
            Assert.That(userLower.EffectiveResScale, Is.EqualTo(0.40f).Within(0.001f));
            Assert.That(userLower.EffectiveMaxAnisotropy, Is.EqualTo(1.0f));
        }

        [Test]
        public void HostMemoryBudget_ProactivePressureThresholds_ScaleForLowMemoryMode()
        {
            const ulong MiB = 1024 * 1024;
            bool? originalOverride = HostMemoryBudget.LowMemoryModeOverride;

            try
            {
                HostMemoryBudget.LowMemoryModeOverride = true;
                Assert.That(HostMemoryBudget.IsLowMemoryDevice, Is.True);
                Assert.That(HostMemoryBudget.EvaluateProactivePressure(150 * MiB), Is.EqualTo(MemoryPressureLevel.Critical));
                Assert.That(HostMemoryBudget.EvaluateProactivePressure(300 * MiB), Is.EqualTo(MemoryPressureLevel.Warning));
                Assert.That(HostMemoryBudget.EvaluateProactivePressure(600 * MiB), Is.EqualTo(MemoryPressureLevel.Normal));

                HostMemoryBudget.LowMemoryModeOverride = false;
                Assert.That(HostMemoryBudget.IsLowMemoryDevice, Is.False);
                Assert.That(HostMemoryBudget.EvaluateProactivePressure(220 * MiB), Is.EqualTo(MemoryPressureLevel.Critical));
                Assert.That(HostMemoryBudget.EvaluateProactivePressure(450 * MiB), Is.EqualTo(MemoryPressureLevel.Warning));
                Assert.That(HostMemoryBudget.EvaluateProactivePressure(700 * MiB), Is.EqualTo(MemoryPressureLevel.Normal));
            }
            finally
            {
                HostMemoryBudget.LowMemoryModeOverride = originalOverride;
            }
        }

        [Test]
        public unsafe void DonatedMemory_AllocatesFreesAndCoalescesRangesCleanly()
        {
#pragma warning disable CA1416
            ulong page = MemoryBlock.GetPageSize();
            ulong totalSize = page * 16;
            void* backing = NativeMemory.AllocZeroed((nuint)totalSize);

            try
            {
                DonatedMemory.Offer((nint)backing, totalSize);
                Assert.That(DonatedMemory.Available, Is.True);
                Assert.That(DonatedMemory.OfferedSize, Is.EqualTo(totalSize));

                Assert.That(DonatedMemory.TryAllocate(page * 4, out nint a), Is.True);
                Assert.That(DonatedMemory.TryAllocate(page * 4, out nint b), Is.True);
                Assert.That(DonatedMemory.UsedBytes, Is.EqualTo(page * 8));

                // Write non-zero sentinel into block A, free both A and B, verify coalescing back to 1 range and zero-on-reuse.
                *(ulong*)a = 0xDEAD_BEEF_CAFE_BABEUL;
                Assert.That(DonatedMemory.Free(a), Is.True);
                Assert.That(DonatedMemory.Free(b), Is.True);
                Assert.That(DonatedMemory.UsedBytes, Is.EqualTo(0));
                Assert.That(DonatedMemory.FreeRangeCount, Is.EqualTo(1));

                Assert.That(DonatedMemory.TryAllocate(page * 16, out nint full), Is.True);
                Assert.That(*(ulong*)full, Is.EqualTo(0UL), "Reused donated memory must be zero-cleared");
                Assert.That(DonatedMemory.Free(full), Is.True);
            }
            finally
            {
                DonatedMemory.Withdraw();
                NativeMemory.Free(backing);
            }
#pragma warning restore CA1416
        }

        [Test]
        public void NcePagePermissionTable_PreservesMixed16KiBHostPagePermissions()
        {
            const ulong regionStart = 0x0000_0005_0100_0000UL;
            const ulong hostPage = 16 * 1024;
            const ulong guestPage = 4 * 1024;

            NcePagePermissionTable table = new(regionStart, 32 * 1024 * 1024, hostPage);

            // Case 1: rtld fits inside a single 16 KiB host page (.text RX + .rodata R + .data RW) -> RWX.
            table.SetGuestRangePermission(regionStart, 2 * guestPage, MemoryPermission.ReadAndExecute, markPatchedCode: true);
            table.SetGuestRangePermission(regionStart + 2 * guestPage, guestPage, MemoryPermission.Read);
            table.SetGuestRangePermission(regionStart + 3 * guestPage, guestPage, MemoryPermission.ReadAndWrite);

            Assert.That(
                table.GetEffectiveHostPermission(regionStart, out byte rtldUnion, out bool rtldPatched),
                Is.EqualTo(MemoryPermission.ReadWriteExecute));
            Assert.That(rtldPatched, Is.True);
            Assert.That(rtldUnion, Is.EqualTo(NcePagePermissionTable.PermRwxMask));

            // Case 2: Mii Maker Image 1 .data/.bss [0x501C20000..0x501C23000) + Image 2 .text [0x501C23000..0x501C24000).
            const ulong boundaryHostPage = 0x0000_0005_01C2_0000UL;
            table.SetGuestRangePermission(boundaryHostPage, 3 * guestPage, MemoryPermission.ReadAndWrite);
            table.SetGuestRangePermission(boundaryHostPage + 3 * guestPage, guestPage, MemoryPermission.ReadAndExecute, markPatchedCode: true);

            Assert.That(
                table.GetEffectiveHostPermission(boundaryHostPage, out _, out bool boundaryPatched),
                Is.EqualTo(MemoryPermission.ReadWriteExecute),
                "Image 2 .text must NEVER strip Write permission from Image 1 .data sharing the same 16 KiB host page.");
            Assert.That(boundaryPatched, Is.True);

            // Case 3: Pure .text + .rodata boundary stays RX (never needs Write).
            const ulong roBoundaryHostPage = 0x0000_0005_0139_0000UL;
            table.SetGuestRangePermission(roBoundaryHostPage, guestPage, MemoryPermission.ReadAndExecute, markPatchedCode: true);
            table.SetGuestRangePermission(roBoundaryHostPage + guestPage, 3 * guestPage, MemoryPermission.Read);
            Assert.That(
                table.GetEffectiveHostPermission(roBoundaryHostPage, out _, out _),
                Is.EqualTo(MemoryPermission.ReadAndExecute));

            // Case 4: svcMapMemory marking one 4 KiB sub-page None next to live RW heap keeps host page RW.
            const ulong heapHostPage = 0x0000_0005_0200_0000UL;
            table.SetGuestRangePermission(heapHostPage, 4 * guestPage, MemoryPermission.ReadAndWrite);
            table.SetGuestRangePermission(heapHostPage + guestPage, guestPage, MemoryPermission.None);
            Assert.That(
                table.GetEffectiveHostPermission(heapHostPage, out _, out _),
                Is.EqualTo(MemoryPermission.ReadAndWrite));
        }

        [Test]
        public void NcePagePermissionTable_GpuTrackingNeverStripsExecuteAndPreventsInfiniteFaultLoops()
        {
            const ulong regionStart = 0x0000_0005_0100_0000UL;
            const ulong hostPage = 16 * 1024;
            const ulong guestPage = 4 * 1024;

            NcePagePermissionTable table = new(regionStart, 4 * 1024 * 1024, hostPage);

            // Mixed RWX page under GPU write-tracking (Read) -> drops Write to RX, NEVER strips Execute!
            table.SetGuestRangePermission(regionStart, guestPage, MemoryPermission.ReadAndExecute, markPatchedCode: true);
            table.SetGuestRangePermission(regionStart + guestPage, guestPage, MemoryPermission.ReadAndWrite);

            table.SetHostTrackingPermission(regionStart, MemoryPermission.Read);
            Assert.That(
                table.GetEffectiveHostPermission(regionStart, out _, out _),
                Is.EqualTo(MemoryPermission.ReadAndExecute));

            // Even GPU None tracking on an executable host page must preserve RX so instruction fetch never deadlocks.
            table.SetHostTrackingPermission(regionStart, MemoryPermission.None);
            Assert.That(
                table.GetEffectiveHostPermission(regionStart, out _, out _),
                Is.EqualTo(MemoryPermission.ReadAndExecute));

            // Clearing GPU tracking restores full RWX (NOT RW!).
            table.SetHostTrackingPermission(regionStart, MemoryPermission.ReadAndWrite);
            Assert.That(
                table.GetEffectiveHostPermission(regionStart, out _, out _),
                Is.EqualTo(MemoryPermission.ReadWriteExecute));

            // Pure data page respects GPU tracking (RW -> Read -> None -> RW).
            ulong dataHostPage = regionStart + hostPage;
            table.SetGuestRangePermission(dataHostPage, hostPage, MemoryPermission.ReadAndWrite);
            table.SetHostTrackingPermission(dataHostPage, MemoryPermission.Read);
            Assert.That(table.GetEffectiveHostPermission(dataHostPage, out _, out _), Is.EqualTo(MemoryPermission.Read));
            table.SetHostTrackingPermission(dataHostPage, MemoryPermission.None);
            Assert.That(table.GetEffectiveHostPermission(dataHostPage, out _, out _), Is.EqualTo(MemoryPermission.None));
            table.SetHostTrackingPermission(dataHostPage, MemoryPermission.ReadAndWrite);
            Assert.That(table.GetEffectiveHostPermission(dataHostPage, out _, out _), Is.EqualTo(MemoryPermission.ReadAndWrite));

            // One-shot repair guard succeeds once and refuses infinite retries until permissions change.
            Assert.That(table.TryConsumeOneShotRepair(dataHostPage), Is.True);
            Assert.That(table.TryConsumeOneShotRepair(dataHostPage), Is.False);
            table.SetHostTrackingPermission(dataHostPage, MemoryPermission.Read);
            Assert.That(table.TryConsumeOneShotRepair(dataHostPage), Is.True);

            // Unmapping all sub-pages clears host page back to None.
            table.ClearGuestRange(dataHostPage, hostPage);
            Assert.That(table.GetEffectiveHostPermission(dataHostPage, out _, out _), Is.EqualTo(MemoryPermission.None));
            Assert.That(table.GetHostTrackingMask(dataHostPage), Is.EqualTo(NcePagePermissionTable.TrackMaskRw));
        }

        [Test]
        public void NcePagePermissionTable_StrictWx_NeverRequestsRwxAndIdentifiesMixedPages()
        {
            const ulong regionStart = 0x0000_0005_0100_0000UL;
            const ulong hostPage = 16 * 1024;
            const ulong guestPage = 4 * 1024;

            NcePagePermissionTable table = new(regionStart, 4 * 1024 * 1024, hostPage, strictWx: true);
            Assert.That(table.StrictWx, Is.True);

            // rtld mixed page: .text (RX) + .rodata (R) + .data (RW).
            table.SetGuestRangePermission(regionStart, 2 * guestPage, MemoryPermission.ReadAndExecute, markPatchedCode: true);
            table.SetGuestRangePermission(regionStart + 2 * guestPage, guestPage, MemoryPermission.Read);
            table.SetGuestRangePermission(regionStart + 3 * guestPage, guestPage, MemoryPermission.ReadAndWrite);

            // Under strict W^X (iOS 18.5+), hardware permission MUST be ReadAndExecute (never ReadWriteExecute!).
            Assert.That(
                table.GetEffectiveHostPermission(regionStart, out _, out _),
                Is.EqualTo(MemoryPermission.ReadAndExecute));
            Assert.That(table.IsHostPageMixedExecutableAndWritable(regionStart), Is.True);
            Assert.That(table.IsGuestPageWritable(regionStart), Is.False);
            Assert.That(table.IsGuestPageWritable(regionStart + 2 * guestPage), Is.False);
            Assert.That(table.IsGuestPageWritable(regionStart + 3 * guestPage), Is.True);
        }

        [Test]
        public unsafe void NceArm64StoreEmulator_EmulatesAllCommonSwitchStoresAndAdvancesPc()
        {
            const ulong guestBase = 0x0000_0005_0100_3000UL;
            byte[] backing = new byte[4096];
            ulong[] gpr = new ulong[29];
            byte[] simd = new byte[32 * 16];
            ulong fp = 0, lr = 0, sp = guestBase + 0x800, pc = 0x0000_0005_0100_0100UL;

            fixed (byte* pBacking = backing)
            fixed (ulong* pGpr = gpr)
            fixed (byte* pSimd = simd)
            {
                nint backingPtr = (nint)pBacking;
                NceArm64StoreEmulator.TryResolveWritableDelegate resolver = (ulong va, int count, out nint dst) =>
                {
                    if (va >= guestBase && va + (ulong)count <= guestBase + (ulong)backing.Length)
                    {
                        dst = backingPtr + (nint)(va - guestBase);
                        return true;
                    }

                    dst = 0;
                    return false;
                };

                NceArm64StoreEmulator.Arm64SignalState state = new()
                {
                    Gpr = pGpr,
                    Fp = &fp,
                    Lr = &lr,
                    Sp = &sp,
                    Pc = &pc,
                    Simd = pSimd,
                };

                // 1. STR X0, [X1, #16]
                gpr[0] = 0x0123_4567_89AB_CDEFUL;
                gpr[1] = guestBase;
                uint strX0 = NceArm64Encoder.EncodeStrImm64(0, 1, 16);
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(strX0, ref state, resolver), Is.True);
                Assert.That(*(ulong*)(pBacking + 16), Is.EqualTo(0x0123_4567_89AB_CDEFUL));
                Assert.That(pc, Is.EqualTo(0x0000_0005_0100_0104UL));

                // 2. STRB W2, [X1, #3] (0x39000C22)
                gpr[2] = 0xABUL;
                uint strb = 0x3900_0000u | (3u << 10) | (1u << 5) | 2u;
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(strb, ref state, resolver), Is.True);
                Assert.That(backing[3], Is.EqualTo(0xAB));

                // 3. STP X3, X4, [X5], #16 (post-index integer pair: opc=10, mode=001, imm7=2)
                gpr[3] = 0xAAAA_BBBB_CCCC_DDDDUL;
                gpr[4] = 0x1111_2222_3333_4444UL;
                gpr[5] = guestBase + 0x40;
                uint stpPost = 0xA880_0000u | (2u << 15) | (4u << 10) | (5u << 5) | 3u;
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(stpPost, ref state, resolver), Is.True);
                Assert.That(*(ulong*)(pBacking + 0x40), Is.EqualTo(0xAAAA_BBBB_CCCC_DDDDUL));
                Assert.That(*(ulong*)(pBacking + 0x48), Is.EqualTo(0x1111_2222_3333_4444UL));
                Assert.That(gpr[5], Is.EqualTo(guestBase + 0x50), "Post-index STP must advance base register");

                // 4. STP Q0, Q1, [X6], #32 (SIMD memset/.bss clearing: opc=10, V=1, mode=001, imm7=2)
                *(ulong*)(pSimd + 0) = 0xDEAD_BEEF_1234_5678UL;
                *(ulong*)(pSimd + 8) = 0xCAFE_BABE_8765_4321UL;
                *(ulong*)(pSimd + 16) = 0x5555_6666_7777_8888UL;
                *(ulong*)(pSimd + 24) = 0x9999_AAAA_BBBB_CCCCUL;
                gpr[6] = guestBase + 0x80;
                uint stpQPost = 0xAC80_0000u | (2u << 15) | (1u << 10) | (6u << 5) | 0u;
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(stpQPost, ref state, resolver), Is.True);
                Assert.That(*(ulong*)(pBacking + 0x80), Is.EqualTo(0xDEAD_BEEF_1234_5678UL));
                Assert.That(*(ulong*)(pBacking + 0x88), Is.EqualTo(0xCAFE_BABE_8765_4321UL));
                Assert.That(*(ulong*)(pBacking + 0x90), Is.EqualTo(0x5555_6666_7777_8888UL));
                Assert.That(*(ulong*)(pBacking + 0x98), Is.EqualTo(0x9999_AAAA_BBBB_CCCCUL));
                Assert.That(gpr[6], Is.EqualTo(guestBase + 0xA0));

                // 5. DC ZVA, X7 (zeroes 64-byte aligned cache line)
                Array.Fill(backing, (byte)0xFF, 0x100, 64);
                gpr[7] = guestBase + 0x120; // inside [0x100..0x140)
                uint dcZva = 0xD50B_7420u | 7u;
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(dcZva, ref state, resolver), Is.True);
                for (int i = 0; i < 64; i++)
                {
                    Assert.That(backing[0x100 + i], Is.EqualTo(0));
                }

                // 6. STLR X8, [X9] (64-bit store-release: size=11 -> 0xC89F_FC00)
                gpr[8] = 0xFEED_FACE_1234_9999UL;
                gpr[9] = guestBase + 0x180;
                uint stlr = 0xC89F_FC00u | (9u << 5) | 8u;
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(stlr, ref state, resolver), Is.True);
                Assert.That(*(ulong*)(pBacking + 0x180), Is.EqualTo(0xFEED_FACE_1234_9999UL));

                // 7. LDADDAL X10, X11, [X12] (64-bit LSE atomic fetch-add: size=11, A=1, R=1, opc=000 -> 0xF8E0_0000)
                *(ulong*)(pBacking + 0x1C0) = 100UL;
                gpr[10] = 25UL;
                gpr[11] = 0UL;
                gpr[12] = guestBase + 0x1C0;
                uint ldaddal = 0xF8E0_0000u | (10u << 16) | (12u << 5) | 11u;
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(ldaddal, ref state, resolver), Is.True);
                Assert.That(gpr[11], Is.EqualTo(100UL));
                Assert.That(*(ulong*)(pBacking + 0x1C0), Is.EqualTo(125UL));

                // 8. Non-writable target rejected cleanly without advancing PC.
                ulong pcBefore = pc;
                gpr[1] = 0x0000_0005_0100_0000UL; // outside backing
                Assert.That(NceArm64StoreEmulator.TryEmulateStore(strX0, ref state, resolver), Is.False);
                Assert.That(pc, Is.EqualTo(pcBefore));
            }
        }
    }
}
