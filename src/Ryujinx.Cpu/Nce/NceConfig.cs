using System;
using System.Threading;

namespace Ryujinx.Cpu.Nce
{
    /// <summary>
    /// Global configuration and live telemetry for the MeloSX ARM64 Native Code Execution (NCE) engine.
    /// </summary>
    public static class NceConfig
    {
        private static int _enabled;
        private static int _active;
        private static long _patchedSvcCount;
        private static long _patchedBrkCount;
        private static long _patchedTlsCount;
        private static long _patchedTimerCount;
        private static ulong _guestWindowBase;
        private static ulong _guestWindowSize;
        private static string _statusMessage = "Idle";

        /// <summary>
        /// Master toggle for NCE (64-bit ARM64 games on Apple Silicon iOS/macOS).
        /// </summary>
        public static bool EnableNce
        {
            get => Volatile.Read(ref _enabled) != 0;
            set => Volatile.Write(ref _enabled, value ? 1 : 0);
        }

        /// <summary>
        /// True when the active game process is executing natively under NCE rather than JIT.
        /// </summary>
        public static bool IsActive => Volatile.Read(ref _active) != 0;

        public static long PatchedSvcCount => Interlocked.Read(ref _patchedSvcCount);
        public static long PatchedBrkCount => Interlocked.Read(ref _patchedBrkCount);
        public static long PatchedTlsCount => Interlocked.Read(ref _patchedTlsCount);
        public static long PatchedTimerCount => Interlocked.Read(ref _patchedTimerCount);
        public static ulong GuestWindowBase => _guestWindowBase;
        public static ulong GuestWindowSize => _guestWindowSize;
        public static string StatusMessage => _statusMessage;

        public static void ResetTelemetry(string status = "Idle")
        {
            Volatile.Write(ref _active, 0);
            Interlocked.Exchange(ref _patchedSvcCount, 0);
            Interlocked.Exchange(ref _patchedBrkCount, 0);
            Interlocked.Exchange(ref _patchedTlsCount, 0);
            Interlocked.Exchange(ref _patchedTimerCount, 0);
            _guestWindowBase = 0;
            _guestWindowSize = 0;
            _statusMessage = status;
        }

        public static void MarkActive(ulong windowBase, ulong windowSize, string status)
        {
            _guestWindowBase = windowBase;
            _guestWindowSize = windowSize;
            _statusMessage = status;
            Volatile.Write(ref _active, 1);
        }

        public static void MarkFallback(string reason)
        {
            Volatile.Write(ref _active, 0);
            _statusMessage = $"Fallback to LightningJIT: {reason}";
        }

        public static void RecordPatchStats(in NcePatchStats stats)
        {
            Interlocked.Add(ref _patchedSvcCount, stats.SvcCount);
            Interlocked.Add(ref _patchedBrkCount, stats.BrkCount);
            Interlocked.Add(ref _patchedTlsCount, stats.TlsReadCount + stats.TlsWriteCount);
            Interlocked.Add(ref _patchedTimerCount, stats.TimerCount);
        }
    }
}
