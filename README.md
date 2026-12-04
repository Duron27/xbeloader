# xbeloader

Runs original Xbox games (`default.xbe`) directly, with no per-game recompile step. One binary loads any XBE.

The game's x86 code runs on the host CPU or in an interpreter/JIT. The [xboxrecomp](https://github.com/Duron27/xboxrecomp) runtime supplies everything under it: the Xbox kernel, the file system, the NV2A GPU (pushbuffer executor and Vulkan), MCPX audio, USB pads and the network adapter.

There are three builds from the same source:

| Binary | CPU | Runs on |
|---|---|---|
| `bin/xbeloader` | Native: the game's x86 runs on the host CPU (32-bit compat mode) | Linux x86-64 |
| `bin/xbeloader-interp` | Portable x86 interpreter (`cpu/core`) | Linux x86-64 (tests the 360 CPU path on the PC) |
| `bin/xeloader.xex` | Interpreter + x86→PowerPC JIT (`cpu/jit`) | Xbox 360 (RGH/JTAG, xsdk) |

## Status

Black, Morrowind, Conker, Need for Speed Underground 2, Ur-Quan Masters, Crash Nitro Kart and The Simpsons Hit & Run all boot on the PC. On the 360, Ur-Quan and Morrowind run. Morrowind gets about 9–12 fps on loading and video screens, and its menus still stutter. Treat it as a work in progress.

## Layout

The build expects [xboxrecomp](https://github.com/Duron27/xboxrecomp) beside this repo:

```
360_OS/
├── xbeloader/    this repo
└── xboxrecomp/   https://github.com/Duron27/xboxrecomp  (branch 360os-work)
```

```sh
git clone git@github.com:Duron27/xbeloader.git
git clone -b 360os-work git@github.com:Duron27/xboxrecomp.git
```

Use `-DXBOXRECOMP_DIR=...` to point elsewhere.

| Path | What it is |
|---|---|
| `src/` | The loader: XBE loading, guest setup, and the native and interpreter CPU back ends |
| `cpu/core/` | Portable x86-32 interpreter: integer, x87, MMX, SSE. Little-endian guest accessors (`le.h`) so it runs on the PowerPC too. |
| `cpu/jit/jit.c` | x86→PowerPC JIT for the 360: lazy flags, block chaining, x87 stack in FPRs, XMM in VMX registers |
| `cpu/jit/jit_x64.c` | x86-32→x86-64 JIT for the PC and PS4 interpreter builds |
| `cpu/jit/xdk_hooks.c` | Native replacements for hot XDK library functions, shared by both JITs |
| `cpu/jit/jit_test.c`, `cpu/jit/qemu/` | JIT tests, run on the PC under `qemu-ppc` (see `cpu/jit/qemu/README.md`) |
| `cpu/host/` | Interpreter tests: `x86_test` (differential against the real CPU), `x86_replay`, `x86_lock_test` |
| `cmake/xeloader-toolchain.cmake` | xsdk toolchain for the 360 build |
| `scripts/` | Console tools: `push-xeloader.sh` (FTP upload), `xbdm.py` (launch/reboot), `shot360.py` (screenshot), `prof360.py` (profiler) |
| `ps4native/` | PS4 native loader (stub eboot + PRX) |

The interpreter and JITs used to be a separate repo, [xbox360](https://github.com/Duron27/xbox360); its history is merged here.

## Building

**PC (native + interpreter):**

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

**PC, 360 memory model** (guest memory through the address table, as on the console):

```sh
cmake -B build-table -DXBOXRECOMP_GUEST_TABLE=ON
cmake --build build-table -j        # -> bin/xbeloader-interp-table
```

**Xbox 360** (needs the xsdk toolchain and an openmw-xenon checkout for vulkan4xenon and SDL):

```sh
export VULKAN4XENON_DIR=/path/to/vulkan4xenon
cmake -B build-xsdk -DCMAKE_TOOLCHAIN_FILE=cmake/xeloader-toolchain.cmake \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build-xsdk -j         # -> bin/xeloader.xex
```

**CPU tests:**

```sh
build/x86_test                         # interpreter vs the real CPU
build/x86_test --vec build/x86vec.bin  # write test vectors
build/x86_replay build/x86vec.bin
cpu/jit/qemu/check.sh                  # PowerPC JIT under qemu-ppc (reads build/x86vec.bin; XB_VECS=... to change)
```

## Running

```sh
RECOMP_XBOX_ROOT=/path/to/xbox-root bin/xbeloader /path/to/game/default.xbe
```

`RECOMP_XBOX_ROOT` is the folder that holds the emulated hard disk (`C/`, `E/`, `System/`...). Without it, a fresh one is created in `~/.local/share/xboxrecomp`.

Settings are environment variables (`RECOMP_*`). They're read from the real environment, then the game's `xbeloader.env`, then `<RECOMP_XBOX_ROOT>/System/xbeloader.env`, with earlier sources winning. Useful ones:

| Variable | Effect |
|---|---|
| `RECOMP_VULKAN=0` | CPU rasterizer instead of Vulkan |
| `RECOMP_VK_SCALE=N` | Vulkan render scale (default 4) |
| `RECOMP_WINDOW_SCALE=N` | Window size multiplier |
| `RECOMP_USB=0` | Disable the emulated controller |
| `RECOMP_HOST_SHM=<file>` | No window; frames go to shared memory (used by [Theseus](https://github.com/Duron27/Theseus) to show games inside the dashboard) |
| `RECOMP_INTERP_STATS=1` | Interpreter/JIT speed and per-thread stats |
| `RECOMP_LOG=quiet` | Turn off the diagnostic logging (kernel call trace, file opens, heap, GPU reports, lock contention). Errors, crashes, missing files and the fps line still print. Debug switches still work when set. |

Keyboard: Z/X/C/V = A/B/X/Y, Enter = Start, WASD/IJKL = sticks.

**On the 360:** put `xeloader.xex` next to a `xeloader.cfg`. Its first line that isn't `KEY=VALUE` is the path of the XBE to load. `KEY=VALUE` lines become environment variables. `scripts/push-xeloader.sh` uploads everything over FTP, and `scripts/xbdm.py run xeloader.xex` launches it. The console address defaults to `192.168.1.65`; override it with `XENON_FTP` / `XENON_HOST`.

## Source

- `src/main.c`: loads the XBE, sets up guest memory, the disk and environment defaults, then starts the runtime.
- `src/native_cpu.c`: runs guest x86 on the host CPU (gate page at `0xFE400000`, threads via the GS base, signal-based kernel calls).
- `src/interp_cpu.c`: the same API backed by the `cpu/` interpreter, and on the 360 also by the JIT.
