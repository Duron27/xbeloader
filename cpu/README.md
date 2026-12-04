# xbox360

Runs original Xbox games on the Xbox 360 (RGH/JTAG, built with xsdk).

Xbox games are x86 code and the 360 has a PowerPC CPU, so they can't run natively. This repo holds the CPU side: a portable x86-32 interpreter, and an x86→PowerPC JIT that does most of the work on the console. It also has the console tooling: the xsdk toolchain file, the deploy scripts and the remote control/screenshot scripts.

The rest of the emulator (kernel, GPU, audio, USB) is the [xboxrecomp](https://github.com/Duron27/xboxrecomp) runtime. The program that ties everything together, and that builds the 360 XEX, is [xbeloader](https://github.com/Duron27/xbeloader). See its README for building and running games.

## Status

Ur-Quan Masters and Morrowind run on hardware. Morrowind gets about 9–12 fps on loading and video screens, and its menus still have 300 ms+ stalls in SSE/x87-heavy audio code. The JIT passes 11,864 test vectors and 200k fuzzed programs under qemu-ppc.

## Layout

| Path | What it is |
|---|---|
| `core/x86*.c` | Portable x86-32 interpreter: integer, x87, MMX, SSE. Differential-tested against the real CPU (`host/x86_test.c`). |
| `core/le.h`, `core/guest.c` | Little-endian guest memory accessors (byte-reversed loads on PowerPC) and the 64 MB guest RAM model |
| `core/xbe*.c` | XBE parsing, loading and reporting |
| `jit/jit.c` | x86→PowerPC block JIT: lazy flags, block chaining, x87 stack cached in FPRs, XMM in VMX registers; falls back to the interpreter one instruction at a time |
| `jit/jit_test.c` | JIT tests: vectors, fuzzing, benchmarks, block dumps |
| `jit/qemu/` | Harness for running PowerPC builds on the PC under `qemu-ppc` (see its README). `check.sh` runs every JIT check. |
| `cmake/xeloader-toolchain.cmake` | xsdk toolchain for building xbeloader as a XEX |
| `scripts/push-xeloader.sh` | Upload `xeloader.xex`, its config and optionally a game to the console over FTP |
| `scripts/xbdm.py` | Launch titles on the console over XBDM |
| `scripts/shot360.py` | Grab a console screenshot |
| `xenon/main.c` | Standalone XEX game browser (lists games, loads an XBE, shows a report) |
| `core/xk*.c`, `core/nv2a_*.c`, `gfx/` | Earlier self-contained kernel/GPU experiment. Kept as reference only; the live path uses xboxrecomp. |

## Building

**PC tools and tests:**

```sh
cmake -S . -B build-host
cmake --build build-host -j
```

**Standalone 360 XEX** (`xenon/main.c`):

```sh
export VULKAN4XENON_DIR=/path/to/vulkan4xenon   # optional, for TV rendering
cmake -S . -B build-xenon -DCMAKE_TOOLCHAIN_FILE=<xsdk>/cmake/xsdk.cmake
cmake --build build-xenon -j
```

The toolchain file looks for openmw-xenon at `~/AndroidStudioProjects/openmw-xenon` by default. Override it with `-DOPENMW_XENON=...`.

**JIT tests** (needs `qemu-ppc` and the PowerPC sysroot described in `jit/qemu/README.md`):

```sh
jit/qemu/check.sh
```

## Console scripts

The console address defaults to `192.168.1.65`. Override it with `XENON_FTP` / `XENON_HOST`, and the FTP login with `XENON_FTP_LOGIN` (default `xboxftp:xboxftp`).

```sh
scripts/push-xeloader.sh <game> [--with-game]
scripts/xbdm.py run xeloader.xex
```
