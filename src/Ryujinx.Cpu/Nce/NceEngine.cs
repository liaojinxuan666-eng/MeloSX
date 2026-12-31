using ARMeilleure.Memory;
using System;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Native Code Execution (NCE) CPU engine for 64-bit Nintendo Switch titles on ARM64 iOS/macOS.
    /// </summary>
    public sealed class NceEngine : ICpuEngine
    {
        public ICpuContext CreateCpuContext(IMemoryManager memoryManager, bool for64Bit)
        {
            if (!for64Bit)
            {
                throw new NotSupportedException("MeloSX NCE only supports 64-bit ARM64 Switch executables.");
            }

            if (memoryManager is not NceMemoryManager nceMemory)
            {
                throw new ArgumentException("NceEngine requires a NceMemoryManager backing address space.", nameof(memoryManager));
            }

            return new NceCpuContext(nceMemory);
        }
    }
}
