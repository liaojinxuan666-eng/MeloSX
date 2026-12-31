using System;
using System.Runtime.InteropServices;

namespace Ryujinx.Cpu.Signal
{
    static partial class UnixSignalHandlerRegistration
    {
        [StructLayout(LayoutKind.Sequential, Pack = 1)]
        public unsafe struct SigSet
        {
            fixed long sa_mask[16];
        }

        [StructLayout(LayoutKind.Sequential, Pack = 1)]
        public struct SigAction
        {
            public nint sa_handler;
            public SigSet sa_mask;
            public int sa_flags;
            public nint sa_restorer;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct DarwinSigAction
        {
            public nint sa_handler;
            public uint sa_mask;
            public int sa_flags;
        }

        private const int SIGSEGV = 11;
        private const int SIGBUS = 10;
        private const int LinuxSaSigInfo = 0x00000004;
        private const int DarwinSaSigInfo = 0x00000040;

        private static bool IsDarwin => OperatingSystem.IsMacOS() || OperatingSystem.IsIOS();

        [LibraryImport("libc", SetLastError = true)]
        private static partial int sigaction(int signum, ref SigAction sigAction, out SigAction oldAction);

        [LibraryImport("libc", SetLastError = true)]
        private static partial int sigaction(int signum, nint sigAction, out SigAction oldAction);

        [LibraryImport("libc", EntryPoint = "sigaction", SetLastError = true)]
        private static partial int sigaction_darwin(int signum, ref DarwinSigAction sigAction, out DarwinSigAction oldAction);

        [LibraryImport("libc", EntryPoint = "sigaction", SetLastError = true)]
        private static partial int sigaction_darwin(int signum, nint sigAction, out DarwinSigAction oldAction);

        [LibraryImport("libc", SetLastError = true)]
        private static partial int sigemptyset(ref SigSet set);

        private static SigAction FromDarwin(DarwinSigAction darwin)
        {
            return new SigAction
            {
                sa_handler = darwin.sa_handler,
                // Normalize Darwin SA_SIGINFO (0x40) into Linux bit (0x4) expected by NativeSignalHandler.
                sa_flags = (darwin.sa_flags & DarwinSaSigInfo) != 0 ? LinuxSaSigInfo : 0,
            };
        }

        private static DarwinSigAction ToDarwin(SigAction generic)
        {
            return new DarwinSigAction
            {
                sa_handler = generic.sa_handler,
                sa_mask = 0,
                sa_flags = (generic.sa_flags & LinuxSaSigInfo) != 0 ? DarwinSaSigInfo : 0,
            };
        }

        public static SigAction GetSegfaultExceptionHandler()
        {
            if (IsDarwin)
            {
                int darwinResult = sigaction_darwin(SIGSEGV, nint.Zero, out DarwinSigAction darwinOld);

                if (darwinResult != 0)
                {
                    throw new InvalidOperationException($"Could not get SIGSEGV sigaction. Error: {darwinResult}");
                }

                return FromDarwin(darwinOld);
            }

            int result = sigaction(SIGSEGV, nint.Zero, out SigAction old);

            if (result != 0)
            {
                throw new InvalidOperationException($"Could not get SIGSEGV sigaction. Error: {result}");
            }

            return old;
        }

        public static SigAction RegisterExceptionHandler(nint action)
        {
            if (IsDarwin)
            {
                DarwinSigAction darwinSig = new()
                {
                    sa_handler = action,
                    sa_mask = 0,
                    sa_flags = DarwinSaSigInfo,
                };

                int darwinResult = sigaction_darwin(SIGSEGV, ref darwinSig, out DarwinSigAction darwinOld);

                if (darwinResult != 0)
                {
                    throw new InvalidOperationException($"Could not register SIGSEGV sigaction. Error: {darwinResult}");
                }

                darwinResult = sigaction_darwin(SIGBUS, ref darwinSig, out _);

                if (darwinResult != 0)
                {
                    throw new InvalidOperationException($"Could not register SIGBUS sigaction. Error: {darwinResult}");
                }

                return FromDarwin(darwinOld);
            }

            SigAction sig = new()
            {
                sa_handler = action,
                sa_flags = LinuxSaSigInfo,
            };

            sigemptyset(ref sig.sa_mask);

            int result = sigaction(SIGSEGV, ref sig, out SigAction old);

            if (result != 0)
            {
                throw new InvalidOperationException($"Could not register SIGSEGV sigaction. Error: {result}");
            }

            return old;
        }

        public static bool RestoreExceptionHandler(SigAction oldAction)
        {
            if (IsDarwin)
            {
                DarwinSigAction darwinOld = ToDarwin(oldAction);
                return sigaction_darwin(SIGSEGV, ref darwinOld, out _) == 0 &&
                       sigaction_darwin(SIGBUS, ref darwinOld, out _) == 0;
            }

            return sigaction(SIGSEGV, ref oldAction, out SigAction _) == 0;
        }
    }
}
