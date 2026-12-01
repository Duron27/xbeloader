# PowerPC test harness (qemu-ppc)

Runs PowerPC code built on the PC under `qemu-ppc` (Linux user mode), so the
JIT and the interpreter are tested on a big-endian PowerPC without the 360.

The xsdk compiler always adds `-mpowerpc64` and the 360's `-mcall-xsdk` ABI,
which qemu-ppc (32-bit CPUs only) can't run. So:

- `gcc750` runs the xsdk compiler's own commands (`-###`) with those two
  removed and `-mno-powerpc64 -mcall-sysv` added: plain 32-bit PowerPC, the
  Linux ABI.
- `360_OS/tmp/ppc750/sysroot` holds newlib (built from
  `~/xsdk-gcc-work/src/newlib-*` with gcc750, `-mcpu=750`) and
  `libgcc750.a` (libgcc2.c routines compiled the same way).
- `linux_sys.c` supplies the system calls newlib needs (write, sbrk, mmap...)
  through Linux `sc`, plus `_start`. `include/sys/mman.h` declares mmap.
- `build.sh out.elf a.c b.c -Idir -DX` compiles and links one program.

Check: `build.sh replay.elf ../../host/x86_replay.c ../../core/{x86,x86_fpu,x86_sse,x86_vec,guest}.c -I../../core -ffp-contract=off`
then `qemu-ppc replay.elf ../../build-host/x86vec.bin` -> 11864 vectors, 0 failures.

JIT code must use only 32-bit PowerPC instructions (qemu-ppc rejects 64-bit
ones), keep addresses clean with `rlwinm` (it clears the upper word in the
360's 64-bit mode), and never touch cr2-cr7 (reserved by the xsdk ABI).
