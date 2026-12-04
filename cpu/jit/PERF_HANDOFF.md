# Handoff: Morrowind menu stalls on the Xbox 360 (x86 → PowerPC JIT speed)

Written 2026-12-01 for the next agent. Everything here was measured on the real console unless it says otherwise.

## 0. Update 2026-12-02 (read this first)

Claude did a day of console work after this handoff was written. What changed and what was learned:

**Fixed (all pushed: xboxrecomp 360os-work 637e9e1, xbeloader main fae364a, xbox360 main 5bb4d4a)**
- **New Game crashed.** Morrowind relaunches from Default.xbe into morrowind.xbe (HalReturnToFirmware → quick reboot). On the 360 this now goes through `xsdk_launch` with the launch page packed into launch data. The code is `relaunch_xsdk` in kernel_bridge.c, and the other end is `xsdk_take_relaunch` in xbeloader main.c.
- **Black screen in morrowind.xbe.** xost refuses `gl_FragCoord.zw`, so the W-buffer depth fallback in nv2a_vk_shader.c now writes 1.0.
- **Loading crawled at 0.7 MIPS.** Two causes:
  - Every NtReadFile printed a `[READ]` line plus an fflush, and on the 360 that goes to disk and UDP. It is now behind `RECOMP_READ_LOG=1`.
  - CreateThread workers sat on hw5. `xbox_GuestThreadPin` now places them, round-robin over `RECOMP_XSDK_GUEST_HW` (use `0,3,1`).
  - After both fixes the main thread runs at 80–120 MIPS while loading, and New Game reaches gameplay in about 3–4 minutes.
- **Fixed-function vertex transforms** now run on the worker pool (`RECOMP_FFP_MT`). On the 360 the pool workers are placed by `RECOMP_XSDK_POOL_HW` (default `3,1`). This made no measurable fps gain.
- **Profiling tools:**
  - `RECOMP_GPU_PROF` now also prints `xform X% for N vertices`.
  - `scripts/shot360.py` grabs the whole frame (getmem of the xsdk `present` struct, then untile).
  - `scripts/prof360.py` lists title threads. PC sampling through xbdm getcontext only returns kernel addresses, so it is useless for samples.

**Where in-game time goes now (Morrowind exterior, 1.0–1.3 fps)**
- The GPU thread walk is only ~50% busy. CPU FFP transforms are ~36% (about 68k vertices per frame), and the backend draw is ~8%.
- The main guest thread runs at only 7–9 MIPS in-game, against 80–120 while loading. About 40% of its samples spin on GPU state 1, and 2–3 other guest threads run at 3–5 MIPS.
- **Leading hypothesis:** the JIT lock (interp_cpu.c, one guest thread in JIT code at a time) serialises the game's threads in-game. The parallel JIT is the next big step:
  - atomic 64-bit hash entries
  - a translate mutex
  - stop-the-world for jit_flush
  - DISPATCH-level code exclusive
  - Get an in-game `RECOMP_STALL_PROF=1` run first to confirm the jitwait share.
- **After that:** do FFP on the GPU (generate a vertex shader, as xemu does) instead of CPU transforms.
- **Still open:** xost refuses the vertex-program SPIR-V 4CADDBF468699F76 ("part of %730 stored before the whole of it"), so those programs run on the CPU.
- **Not a problem:** the garbled menu text is fine in-game, per the user.

**Run recipe used today**
```
XELOADER_SECONDS=3600 XELOADER_ENV='RECOMP_INTERP_STATS=1 RECOMP_VK_STATS=1 RECOMP_XSDK_GUEST_HW=0,3,1 RECOMP_GPU_PROF=1 RECOMP_PAD_SCRIPT=@game:\press360.pad' \
  bash xbeloader/scripts/push-xeloader.sh 'hdd:\Games\Morrowind Game of the Year\Default.xbe'
python3 -I ~/AndroidStudioProjects/openmw-xenon/sources/xenosworks/xsdk/tools/net_log.py --out tmp/overnight/runs/<name> &
python3 xbeloader/scripts/xbdm.py run xeloader.xex
```
- The pad script starts New Game by itself.
- The log after the relaunch is the file containing `quick reboot: running`.
- Run logs: `tmp/overnight/runs/mw_prof1` to `mw_prof6`.

**Other state (not JIT)**
- **Windows build:** `xbeloader.exe` builds with clang-cl and runs interpreted at ~38 MIPS.
  - Native compat-mode notes: `tmp/win_port/NATIVE_NOTES.md`.
  - The JIT is not needed on Windows if native works.
- **All-in-one build:** on the Theseus branch `allinone`.
- **PC:** xbeloader runs games from XISO, folders and SMB.
- **Conker freeze:** Conker from the SMB share froze on the PC at flip 8649, with one guest thread spinning. Not investigated.
- **Log location bug:** xbeloader writes `xbox_kernel.log` into the game folder, which can be a NAS share. It should go to a local folder.


## 1. The goal

Run original Xbox (x86) games on an RGH Xbox 360 (PowerPC, Xenon CPU). The test game is **Morrowind GOTY**.

It boots and runs on the console. Loading and video screens run at ~9–12 fps. The **main menu stutters**: 4–7 frames per 60 take **300–450 ms each** (median ~350 ms).

The task is to find out why those frames are slow and make them fast, in a way that helps every game, not just Morrowind (see Rules).

## 2. How the pieces fit

```
360_OS/
├── xbeloader/   the program. src/interp_cpu.c runs guest x86 with the interpreter + JIT;
│   │            builds the 360 XEX (bin/xbeloader-interp.xex, uploaded as xeloader.xex)
│   ├── cpu/core/  portable x86 interpreter (x86.c, x86_fpu.c, x86_sse.c)
│   ├── cpu/jit/   jit.c = the x86 → PowerPC JIT (this file's subject), jit_test.c, qemu/
│   └── scripts/   push-xeloader.sh, xbdm.py, shot360.py
└── xboxrecomp/  the runtime: Xbox kernel, NV2A GPU (Vulkan), APU, USB (branch 360os-work)
```

Repos: github.com/Duron27/{xbeloader,xboxrecomp} (push over SSH; run `ssh-add ~/.ssh/id_rsa` first if it fails).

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
cd 360_OS/xbeloader && cpu/jit/qemu/check.sh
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
  bash xbeloader/scripts/push-xeloader.sh 'hdd:\Games\Morrowind Game of the Year\Default.xbe'
python3 xbeloader/scripts/xbdm.py run xeloader.xex
```

**Console quirks:**
- The push script's automatic reboot (without `XENON_NO_REBOOT=1`) often gives a **black screen**. Have the user reboot by hand to Aurora, then push with `XENON_NO_REBOOT=1`.
- Uploads hang while a title is running.
- Only one net_log listener can hold port 7371. Kill the old one **by PID**: `pkill -f` matches your own shell.
- Morrowind is already on the console. **Never upload it** (976 MB).
- The menu is reached ~100 s in, so use XELOADER_SECONDS ≥ 150.
- Logs land in `tmp/console/net_log/<date>-<time>-192.168.1.65.log`.

### Console access reference

**The console:**
- RGH Xbox 360 running the Aurora dashboard, at **192.168.1.65**.
- Every script takes `XENON_HOST` / `XENON_FTP` to override the address, and `XENON_FTP_LOGIN` for the login.
- Aurora must be running for FTP to work.

**FTP:**
- Port 21, login `xboxftp:xboxftp`.
- The root lists `Hdd1 HddX Game System OnBoardMU`.
- Filenames with spaces must be URL-encoded (`%20`).

```sh
curl -s --user xboxftp:xboxftp ftp://192.168.1.65/Hdd1/Games/OG%20XboX/           # list
curl -s --user xboxftp:xboxftp -o xeloader.log \
     "ftp://192.168.1.65/Hdd1/Games/OG%20XboX/xeloader.log"                        # pull the on-console log
curl -s --user xboxftp:xboxftp -T file "ftp://192.168.1.65/Hdd1/Games/OG%20XboX/"  # upload
```

**Folders on the console:**
- **`Hdd1\Games\OG XboX`** is our work folder. On the console it's `game:` and the loader's `RECOMP_XBOX_ROOT`. It holds:
  - `xeloader.xex` (the build)
  - `xeloader.cfg` (what to run)
  - `net_log.txt` (where to send the live log)
  - `xeloader.log` (the full log, written on the console)
  - the emulated disk folders `C/ E/ F/ G/ System/`
  - `Games/<name>/game/` for uploaded games
- **Don't touch anything outside it.**
- **Morrowind:** `Hdd1\Games\Morrowind Game of the Year\Default.xbe`. It's the user's own copy and **read only**. Refer to it as `hdd:\Games\Morrowind Game of the Year\Default.xbe`.
- `HddX\Compatibility` holds Microsoft's emulator (see §6).

**`xeloader.cfg`** is written by push-xeloader.sh, CRLF line endings:
- The first line that isn't `KEY=VALUE` is the XBE to run.
- `KEY=VALUE` lines become environment variables.

The script always adds:
```
RECOMP_XBOX_ROOT=game: RECOMP_FB_WINDOW=1 RECOMP_VULKAN=1 RECOMP_PB_EXEC=1
RECOMP_VK_SCALE=1 RECOMP_FXAA=0 RECOMP_USB=1 RECOMP_GUEST_CPUS=one RECOMP_EXIT_AFTER=$XELOADER_SECONDS
```
and then whatever is in `$XELOADER_ENV`. The run exits by itself after `XELOADER_SECONDS` (default 90). It's not a crash when it stops there.

**`push-xeloader.sh`:**
- Usage: `push-xeloader.sh <game|console XBE path> [--with-game]`.
- `<game>` is a folder under `360_OS/OG XboX/Games` and gets uploaded with `--with-game`. **Never upload Morrowind this way**; use its console path.
- Without `XENON_NO_REBOOT=1` it first reboots to Aurora over XBDM. This often leads to a black-screen launch.

**openxbdm** (debug monitor, TCP 730), via `xbeloader/scripts/xbdm.py`:
```sh
python3 xbeloader/scripts/xbdm.py run xeloader.xex      # magicboot Hdd:\Games\OG XboX\xeloader.xex
python3 xbeloader/scripts/xbdm.py reboot                # back to Aurora
python3 xbeloader/scripts/xbdm.py cmd "<xbdm command>"  # raw command, prints the reply
```
- XBDM paths use `Hdd:`, not `Hdd1`.
- `getfile` returns "access denied", so pull files over FTP.
- `run` replies `200- OK` when the launch was accepted. That doesn't mean it started. Watch the net_log for `[jit] x86 -> PowerPC JIT on`. If nothing arrives within ~30 s, it's the black screen: have the user reboot by hand and run `xbdm.py run` again (no re-upload needed).

**Screenshot:** `python3 xbeloader/scripts/shot360.py [out.png]` (default `tmp/console/shot.png`). It only captures the top 240 rows of the 1280-wide front buffer.

**Live log:** the console sends each log line over UDP to the PC named in `net_log.txt` (written by the push script), port 7371. `net_log.py` writes one file per run in `tmp/console/net_log/`.

**Reading results:**
```sh
L=tmp/console/net_log/<run>.log
# bench numbers (RECOMP_JIT_BENCH=1)
grep -E '\[bench\]|\[jit\]' $L
# stall-frame distribution (RECOMP_STALL_PROF=1)
grep -oE '^\[stall\] [0-9]+ ms' $L | awk '{print $2}' | sort -n | awk '{a[NR]=$1} END{printf "n=%d median=%d p90=%d max=%d\n",NR,a[int(NR/2)+1],a[int(NR*0.9)+1],a[NR]}'
# where stall time goes, summed over all stall frames
grep '^\[stall\]' $L | grep -oE '000[0-9A-F]{5}:[0-9]+' | awk -F: '{a[$1]+=$2;t+=$2} END{for(k in a) printf "%s %d %.1f%%\n",k,a[k],100*a[k]/t}' | sort -k2 -rn | head
# fps / GPU split (RECOMP_VK_STATS=1)
grep '\[nv2a-vk\]' $L
```

Baselines without fast FP (same build otherwise):
- Runs `20261201-085840`, `091741`, `092907`, `093521`.
- Stall median 300–351 ms, p90 392–466 ms.

Fast-FP run: `20261201-120657` and `120755` (one run split across two files).

**Pulling Microsoft's emulator again** (already done; the files are in `tmp/hddx/`):
1. `curl --user xboxftp:xboxftp ftp://192.168.1.65/HddX/Compatibility/` lists it.
2. Unpack with `tmp/xexunpack/xexunpack in.xex out.pe` (LZX via libmspack's lzxd.c, in `tmp/xexunpack/mspack/`).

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
