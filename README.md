# xbeloader

Runs original Xbox games (`default.xbe`) directly, with no per-game recompile step. One binary loads any XBE.

The game's x86 code runs on the host CPU or in an interpreter/JIT. The [xboxrecomp](https://github.com/Duron27/xboxrecomp) runtime supplies everything under it: the Xbox kernel, the file system, the NV2A GPU (pushbuffer executor and Vulkan), MCPX audio, USB pads and the network adapter.

There are three builds from the same source:

| Binary | CPU | Runs on |
|---|---|---|
| `bin/xbeloader` | Native: the game's x86 runs on the host CPU (32-bit compat mode) | Linux x86-64 |
| `bin/xbeloader-interp` | Portable x86 interpreter from [xbox360](https://github.com/Duron27/xbox360) `core/` | Linux x86-64 (tests the 360 CPU path on the PC) |
| `bin/xeloader.xex` | Interpreter + x86→PowerPC JIT (`xbox360/jit`) | Xbox 360 (RGH/JTAG, xsdk) |

## Status

Black, Morrowind, Conker, Need for Speed Underground 2, Ur-Quan Masters, Crash Nitro Kart and The Simpsons Hit & Run all boot on the PC. On the 360, Ur-Quan and Morrowind run. Morrowind gets about 9–12 fps on loading and video screens, and its menus still stutter. Treat it as a work in progress.

## Layout

The build expects these repos side by side:

```
360_OS/
├── xbeloader/    this repo
├── xboxrecomp/   https://github.com/Duron27/xboxrecomp  (branch 360os-work)
└── xbox360/      https://github.com/Duron27/xbox360     (interpreter + JIT)
```

```sh
git clone git@github.com:Duron27/xbeloader.git
git clone -b 360os-work git@github.com:Duron27/xboxrecomp.git
git clone git@github.com:Duron27/xbox360.git
```

Use `-DXBOXRECOMP_DIR=...` or `-DXB360_CORE_DIR=...` to point elsewhere.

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
cmake -B build-xsdk -DCMAKE_TOOLCHAIN_FILE=../xbox360/cmake/xeloader-toolchain.cmake \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build-xsdk -j         # -> bin/xeloader.xex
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

Keyboard: Z/X/C/V = A/B/X/Y, Enter = Start, WASD/IJKL = sticks.

**On the 360:** put `xeloader.xex` next to a `xeloader.cfg`. Its first line that isn't `KEY=VALUE` is the path of the XBE to load. `KEY=VALUE` lines become environment variables. `xbox360/scripts/push-xeloader.sh` uploads everything over FTP.

## Source

- `src/main.c`: loads the XBE, sets up guest memory, the disk and environment defaults, then starts the runtime.
- `src/native_cpu.c`: runs guest x86 on the host CPU (gate page at `0xFE400000`, threads via the GS base, signal-based kernel calls).
- `src/interp_cpu.c`: the same API backed by the `xbox360` interpreter, and on the 360 also by the JIT.
