# Handoff: Morrowind menu stalls on the Xbox 360 (x86 → PowerPC JIT speed)

Written 2026-12-01 for the next agent. Everything here was measured on the real console unless it says otherwise.

## 1. The goal

Run original Xbox (x86) games on an RGH Xbox 360 (PowerPC, Xenon CPU). The test game is **Morrowind GOTY**.

It boots and runs on the console. Loading and video screens run at ~9–12 fps. The **main menu stutters**: 4–7 frames per 60 take **300–450 ms each** (median ~350 ms).

The task is to find out why those frames are slow and make them fast, in a way that helps every game, not just Morrowind (see Rules).

## 2. How the pieces fit

```
360_OS/
├── xbeloader/   the program. src/interp_cpu.c runs guest x86 with the interpreter + JIT;
│                builds the 360 XEX (bin/xbeloader-interp.xex, uploaded as xeloader.xex)
├── xboxrecomp/  the runtime: Xbox kernel, NV2A GPU (Vulkan), APU, USB (branch 360os-work)
└── xbox360/
    ├── core/    portable x86 interpreter (x86.c, x86_fpu.c, x86_sse.c)
    ├── jit/     jit.c = the x86 → PowerPC JIT (this file's subject), jit_test.c, qemu/
    └── scripts/ push-xeloader.sh, xbdm.py, shot360.py
```

Repos: github.com/Duron27/{xbeloader,xbox360,xboxrecomp} (push over SSH; run `ssh-add ~/.ssh/id_rsa` first if it fails).

### JIT design (top of jit.c has the full comment)
- **GPRs:** x86 eax..edi live in r20–r27. Flags are lazy (r16–r19).
- **Memory:** a 4 KB page table in r30. Guest memory is little-endian; the 360 is big-endian.
- **Blocks:** hashed dispatch, with block chaining (Link table).
- **x87:** the stack lives in f14–f21 by stack position. TOP is in r14; empty/exact/single bits are in r15.
- **SSE:** xmm0–7 live in v20–v27 (VMX). v28 = byte-swap pattern; v29–v31 = constants.
- **MMX:** inline integer code.
- **Fallback:** anything untranslated runs one instruction in the interpreter (h_step), or the block bails at that instruction.

**Hard rules for emitted code:**
- 32-bit PowerPC instructions only (qemu-ppc must run them).
- Clean addresses with `rlwinm` (the 360 runs in 64-bit mode).
- **Never touch cr2–cr7** (the xsdk ABI reserves them; cr6 is used only for VMX record compares, as the existing code does).

## 3. Build, test, deploy

```sh
# PC tests under qemu-ppc (big-endian PowerPC), ~35 s, all checks in parallel:
cd 360_OS/xbox360 && jit/qemu/check.sh
#   want: every "jit_test fuzz ... 0 failures", "jit_test vec: 11864 vectors, 0 failures",
#   chain round 2 eax 34000, x87 single bits line
JIT_FAST_FP=1 jit/qemu/check.sh     # fast-FP mode: x87sgl reports WRONG and ~10 vec
                                    # mismatches (all after a non-default MXCSR/FCW) -- expected
# Inspect generated PPC for guest blocks:
#   jit_test dump <xbe> <eip...>  then  ~/xsdk-gcc/bin/powerpc-xsdk-elf-objdump

# 360 build:
cd 360_OS/xbeloader && cmake --build build-xsdk -j      # -> bin/xbeloader-interp.xex
# (fresh build dir: see xbeloader/README.md; needs VULKAN4XENON_DIR)

# Deploy + run on the console (192.168.1.65, FTP xboxftp:xboxftp):
cd 360_OS
python3 -I ~/AndroidStudioProjects/openmw-xenon/sources/xenosworks/xsdk/tools/net_log.py \
    --out tmp/console/net_log --seconds 400 &          # live log over UDP 7371
XENON_NO_REBOOT=1 XELOADER_SECONDS=160 \
XELOADER_ENV="RECOMP_INTERP_STATS=1 RECOMP_STALL_PROF=1 RECOMP_VK_STATS=1" \
  bash xbox360/scripts/push-xeloader.sh 'hdd:\Games\Morrowind Game of the Year\Default.xbe'
python3 xbox360/scripts/xbdm.py run xeloader.xex
```

**Console quirks:**
- The push script's automatic reboot (without `XENON_NO_REBOOT=1`) often gives a **black screen**. Have the user reboot by hand to Aurora, then push with `XENON_NO_REBOOT=1`.
- Uploads hang while a title is running.
- Only one net_log listener can hold port 7371. Kill the old one **by PID**: `pkill -f` matches your own shell.
- Morrowind is already on the console. **Never upload it** (976 MB).
- The menu is reached ~100 s in, so use XELOADER_SECONDS ≥ 150.
- Logs land in `tmp/console/net_log/<date>-<time>-192.168.1.65.log`.

**Useful env switches** (in XELOADER_ENV):

| Switch | What it does |
|---|---|
| `RECOMP_STALL_PROF=1` | One `[stall]` line per slow frame: JIT lock holds plus time-weighted "ms by region" of guest code |
| `RECOMP_INTERP_STATS=1` | MIPS per thread, interpreted-instruction counts, registers |
| `RECOMP_VK_STATS=1` | GPU-side ms split, fps, pacing |
| `RECOMP_ISR_STATS=1` | Interrupt/DPC handler cost |
| `RECOMP_JIT_BENCH=1` | Before the game starts, times Morrowind's loop 0x73FF6 under JIT variants, an LHS microbench, compare-branch costs, and gcc's version of the math (see `jit_bench` in interp_cpu.c) |
| `RECOMP_JIT_FAST_FP=1` | New, see §5 |
| `RECOMP_JIT=0` | Interpreter only |
| `RECOMP_JIT_DEBUG=1` | Block ring dump on crash |

## 4. What we know about the stalls

- **Not the GPU, not USB, not lock contention.** The GPU is idle during stalls. The main guest thread t0 holds the JIT lock ~94% of the stall window. Interpreted instructions are ~0.04%.
- **It is raw JIT code speed:** ~20M guest instructions at only ~40–115 MIPS.
- **Where stall time goes** (fast-FP run, 54 stall frames, time-weighted guest regions):

| Region | Share | Identified as |
|---|---|---|
| 0x74000 | 18.9% | x87 MDCT/twiddle loops (0x73F92, 0x73FF6) |
| 0x73D00 | 16.4% | SSE FFT, inner loops 0x73D31 / 0x73DA8 (movaps/addps/subps/mulps/shufps) |
| 0x37400 | 12.5% | D3D pushbuffer throttle spin (0x37497, reads 0x80002000) |
| 0x73F00 | 10.1% | audio decode (same family) |
| 0x74F00 | 10.1% | audio decode (same family) |
| 0x6FC00 | 8.2% | x87-heavy code (0x6EE00–0x74F00 region: flds/fstps/fmuls/fistpl, fsin/fcos) |
| 0x71F00 | 5.0% | |
| 0x72000 | 3.2% | |

Probably the WMA audio decode. Other measured costs:
- ~24% of guest time is WMA decode.
- ~37% is the Bink YUV→RGB MMX conversion and ~21% the XGRPH texture swizzle, but those are mostly the loading/video screens.

**Measured Xenon costs** (bench on hardware):

| Operation | Cycles |
|---|---|
| Load-hit-store (store then load the same word) | 37 |
| fcmpu + branch | ~30 |
| 8 compares joined into one branch | ~60 |
| Dependent fmul | ~10 |
| mffs | ~36 |

**Loop 0x73FF6** (24 x86 instructions per iteration) on hardware:

| Variant | Cycles/iter |
|---|---|
| JIT, game's double precision | 2347 |
| JIT, fast FP | 1684 |
| gcc, same math | **26** |

Per-op checks were ~28% of the time. The rest is still ~65x off native.

## 5. What has been tried

The full log is in the memory file `xbox-dash-port-goal.md`. The items, in order:
- Block chaining.
- Inline MMX.
- mem_n (one page check per 8/16-byte access).
- Fair ticket JIT lock, then a turn-based lock (no visible change).
- x87 cache in FPRs, then resident across blocks.
- XMM cache in VMX (menu longest frame 500 → ~360 ms; 10–11 → 12.5–13 fps).
- Per-block precision specialization.
- Single-precision tracking bits.
- One branch per x87 range check (loop 3245 → 2450 cycles).

**Lesson:** static stall counting mispredicted twice. **Time it on hardware** (`RECOMP_JIT_BENCH`, `RECOMP_STALL_PROF`).

**2026-12-01: `JIT_OPT_FAST_FP`** (jit.c `FAST_FP`, jit.h; env `RECOMP_JIT_FAST_FP=1`; off by default). Float checks lowered to Microsoft's level:
- x87 arithmetic, loads and stores: no NaN/Inf/range checks.
- SSE packed (VMX): NaN-only result check, no MXCSR check.
- Scalar SSE: unchecked.
- Conversions still check the MXCSR rounding mode (the test vectors showed dropping it changes integer results).

**Results:**
- Loop: 2347 → 1684 cycles.
- **Game: no visible change.** Stall median 370 ms vs 300–350 ms in the four previous runs; fps about the same.
- Also fixed: `jit/qemu/linux_sys.c` now sets `environ`. Before, `getenv` never worked under qemu.

All of this is **uncommitted**. Backups: `tmp/jit.c.pre-fastfp`, `tmp/interp_cpu.c.pre-fastfp`.

## 6. Microsoft's own 360 emulator (xefu): reference only

Pulled from the console's HddX and unpacked:
- Originals: `360_OS/tmp/hddx/HddX/Compatibility/XefuBackup/`
- Unpacked PE images: `360_OS/tmp/xexunpack/out/*.pe` (base 0x82000000)
- Notes: `360_OS/tmp/xefu_re/FINDINGS.md`, plus `syms.txt` (248 named runtime routines → addresses) and `data0.dis` / `xefu7.dis`

**Seen in the disassembly:**
- Same overall design as ours: hashed LRU dispatch with chaining.
- x87 stack in f24–f31, compiled per block for an entry TOP, with a rotate-on-mismatch glue (`FPVMismatchGlue`).
- A second x87 mode ("FV") keeps the stack in **VMX registers as single precision**.
- SSE on VMX, with a NaN-only result check (`XMM128ValidationGlue`) and exact scalar fallbacks (`Expanded*Glue`).
- Hand-written native routines for XMV video, MMX memcpy, FastCopy/ZeroMemory and D3D buffer helpers.
- Several MMX multiply variants chosen per game.

**Not yet read:** the x87/SSE code their compiler *emits* (the emitter is in .text, called from `Compile` at 0x821604d8). How a guest function gets redirected to their native routines (probably per-title addresses in the encrypted `config.bin`).

**Never copy Microsoft code or tables into the repos.** Learn the technique, write our own.

## 7. Leading hypotheses for what's next

1. **Load-hit-store on every float memory operand.**
   - Our x87/SSE scalar memory operands go: guest load into a GPR (byte-swapped) → `stw` to frame scratch (FSCR) → `lfs/lfd`. Stores go the reverse way (`stfs` → `lwz` → store). That's ~37 cycles each way.
   - A loop with ~10 float memory operands pays hundreds of cycles per iteration.
   - Possible fixes: load guest floats straight into VMX with `lvlx`/`lvrx` (or `lvx`) + `vperm` byte-swap, and do x87/scalar math in VMX (that may be why Microsoft has the FV mode). Or keep a byte-reversed float path that avoids GPR round trips.
   - Measure with `RECOMP_JIT_BENCH` first.
2. **Look at the actual PPC emitted for 0x73FF6 and 0x73D31/0x73DA8** (`jit_test dump`), count loads, stores and dependent chains, and compare with gcc's 26-cycle loop. That will show what dominates.
3. **Native replacements for shared XDK/library routines** (WMA decode, Bink YUV→RGB, XGRPH swizzle, FFT), matched by code bytes so they work for every game that links them. This is how Microsoft got speed for its hot paths.
4. The 0x37497 pushbuffer throttle spin (12.5%) is the guest waiting on the GPU fence at 0x80002000. Check whether the fence/pushbuffer progress could be reported sooner.

## 8. Rules from the user

- **No game-specific fixes.** Fixes must model the hardware or a shared library generically. Goal: all games load and look right.
- **Always show the game window** when testing on the PC (no headless runs). On the console the game is on the TV.
- Running a game plays audio on the user's speakers.
- Scratch files go in `360_OS/tmp` so the user can see them.
- Commit/push only when asked.

## 9. More context

The memory directory has the full dated history of this work:

`/home/arinmal/.claude/projects/-home-arinmal-AndroidStudioProjects-360-OS/memory/`

Start with `MEMORY.md` (index), then:
- `xbox-dash-port-goal.md`: the long log of every JIT step
- `xefu-reference.md`
- `xenon-toolchain-facts.md`
- `console-test-game.md`
- `feedback-no-game-specific-fixes.md`
