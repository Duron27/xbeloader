# Handoff: Morrowind performance on the Xbox 360 (GPU + x86 → PowerPC JIT)

Written 2026-12-01, updated 2026-12-09. Everything here was measured on the real console (`192.168.1.65`) unless noted.

## 000. LATEST Update 2026-12-09 (agy — Full 20 fps Feasibility Audit & Action Plan)

### Current Pushed Baseline (Commits `xbeloader` `edadaaa`..`e913a65`, `xboxrecomp` `a3c8000`..`486eeab`)
- **Intro video (`Default.xbe`)**: Now **57–60.9 fps steady** (verified live 2026-12-09 in `tmp/prof_balmora_dec9.log`, 6.2M Bink/WMA hooks, 0 frames >100 ms in most 60f windows). *Note:* Because the intro runs 3.3× faster now, `tmp/load_balmora.pad` timings (`25000:start`, `48000:start`) missed the "Press START" → menu transition and need re-timing for automated Balmora boots.
- **Balmora exterior (`tmp/run-2026-12-09/log.txt`, `tmp/balmora_live3.log`)**: **3.1–3.8 fps** (`263–322 ms/frame`, 2,100–2,733 draws/frame, 24 native hooks active including `d3dpt`/`d3dmm`/`d3dinv`/`d3dvtx`).

### Exact Forensic Breakdown (Balmora at ~2,733 draws/frame, 3.1 fps = 322 ms/frame)
1. **GPU Backend (Core 2): `123 ms/frame` total** (`98 ms/frame` at 2,100 draws) — caps FPS at **8–10 fps** even with infinite CPU:
   - **`gather`: `62.6 ms/frame`** (`4035 ms / 60f`, `fast40` 148,647 / `full160` 12,052 / `vsh256` 3,288) — **~400 ns (~1,300 cycles) per vertex!**
   - **`setup` (unaccounted inside `vk_draw_body`): `21.5 ms/frame`** (`recording 91.2 - gather 62.6 - desc 1.85 - pass 2.25 - rec 3.0`)
   - **`wait` (Xenos GPU): `18.2 ms/frame`** (14.9 KB monolithic 8-light + 4-bone + 4-texgen `s_vs_ffp`)
   - **`submit` (vulkan4xenon replay): `9.5 ms/frame`**
   - `desc + pass + rec`: `7.1 ms/frame`; `texhash + surfhash + display`: `4.1 ms/frame`; `surface copies`: `9.0/frame`.
2. **Guest CPU `t0` (Core 0): ~62–67 MIPS (~49 Xenon cycles / x86 insn)** across 1,352 Balmora EIP samples in `tmp/run-2026-12-09/log.txt`:
   - **27.7% (`~86 ms/frame`) = GPU fence spin!** (`00336940` = `IDirect3DDevice8_GetVisibilityTestResult` returning `D3DERR_TESTINCOMPLETE` `0x88760828` + caller loop `000B2484`). Core 0 (`t0`) and Core 2 (GPU backend) are serialized at the occlusion/visibility query; cutting GPU backend time cuts this spin 1:1.
   - **3.6% = non-spin `D3D`** (mostly `0033C400`, pushbuffer bookkeeping — D3D matrix/vtx hooks already removed most of the rest).
   - **66.3% (`~205–224 ms/frame`) = `.text` non-spin (`~14.3M` real x86 insns/frame, NOT 28M!)** + `2.4%` `TAKEOUT_`.
   - **Revised 20 fps CPU target:** Running **~14.3M real x86 insns in 50 ms** requires **~286 effective MIPS (~11 Xenon cycles/x86 insn)** — a **4.4× speedup** over today's 64 MIPS (not 8×). **14–16 fps is high-confidence; 18–20 fps is reachable if all waves below land.**

### Critical Bugs & Discoveries Found in Code Audit (2026-12-09)
1. **BUG in `xbeloader/cpu/jit/jit.c:5285`**:
   ```c
   case K_X87:
       if (s_gen_fv <= 0 && o->mod != 3) mc_kill_all(em);
       break;
   ```
   In default double mode (`s_gen_fv <= 0`), **every `K_X87` memory op (including READS like `fld`/`fmul`) unconditionally calls `mc_kill_all(em)` right after `emit_x87()` calls `mc_fpr_put()`**, completely wiping the FPR forwarding cache (`f10..f13`) and `gmc` on every float op! In hot functions like `00046D10` (16 LHS) and `00041C70` (loads `[esp+0x30]` 9× in a row -> 27 LHS!), this defeats store-to-load forwarding and repeated-load caching.
2. **Instruction mix across the top 24 hot `.text` regions in Balmora (2,058 static insns disassembled from `tmp/mwxbe/morrowind.xbe`)**:
   - **x87 ops: `23.6%` (`380` `m32` `DWORD PTR` ops vs ONLY `3` `m64` ops — and all 3 `m64` ops are inside MSVC CRT `_ftol2`!)**. The top 8 3D math regions (`00046D00`, `00041C00`, `00041D00`, `0007A500..700`, `0004A200`, `00047E00`) are 50–91% pure `m32` x87 with **ZERO `m64` ops**.
   - **Memory ops (`PTR [` + `push`/`pop`): `~55%` of all instructions** (`0007FE00` is 39% `push`/`pop`!). Every `mem_op` (`jit.c:861–929`) emits 6–7 PPC insns + branch + 12-word inline cold stub.
   - **Standard MSVC 7.0 CRT functions in top 15 hotspots**: `00251358` = **`_ftol2` (`2.37%` of Balmora!)** and `00259410` = **`_stricmp` (`1.18%` of Balmora!)**. Both are 100% generic `libc.lib` routines hookable by byte signature in `xdk_hooks.c`.
   - **Inline cold stubs destroy Xenon's 32 KB L1I cache**: `translate()` (`jit.c:5474`) appends `emit_stubs()` directly after each block's hot code (~75–85% of each ~900-byte block is never-executed stubs!), spacing hot blocks ~1 KB apart.
   - **`K_CALL`/`K_RET` (`jit.c:5190–5215`)**: Current 1-deep leaf predictor uses `mfctr` (high-latency SPR move on Xenon) and clears `CTR=0` on return, so **every non-leaf `ret` and every `K_CALLI` (C++ virtual call)** misses into `s_dispatch` (`mtctr`/`bctr` = 23-cycle mispredict).
   - **`nv2a_vk.c` `setup` (`21.5 ms/frame`)**: Copies 1.6 KB `Nv2aVkFfpUniforms` **3× per draw** (`ffp_f → fu → vm → V.vsh_last` = 12.6 MB/frame), runs 40 int→float `fu.k` conversions even when `ffp_k` didn't change, zeroes 1.1 KB `un` and runs `target()`/`get_tex()`/`get_shader()` linear scans every draw.
   - **`x360_gather_ffp_fast` (`nv2a_vk.c:3872`, `62.6 ms/frame`)**: Re-gathers and re-byteswaps ~150k static vertices every frame; does 4 separate `ix * stride` multiplies (`mullw` = 11 cycles each on Xenon) even for single-VB interleaved attributes; rejects `a_col->type == 4` (`UBYTE4`) into the slow `x360_decode_vec4` loop even though `x360_vl = 1` allows it (`nv2a_vk.c:4096` vs `3899`!).

### Prioritized 100% Generic Roadmap to 15–20 fps

| Wave | Scope & Exact Files | Target Impact |
|---|---|---|
| **Wave 5A** *(Quick wins)* | 1. Fix `jit.c:5285` `mc_kill_all` bug (only kill on actual stores / non-m32 ops, NOT `fld`/`fmul` reads).<br>2. Add generic MSVC CRT hooks in `xbeloader/cpu/jit/xdk_hooks.c`: **`_ftol2`** (`00251358`, `fctiwz`), **`_stricmp`** (`00259410`), plus `memcpy`/`memset` if matched.<br>3. `xboxrecomp/src/vulkan/nv2a_vk.c` (`vk_draw_body`): write `ffp_f` + cached `fu.k` directly into `vm` (1 copy instead of 3, skip 40 int→float conversions when `ffp_k` unchanged); 1-entry last-hit cache for `target()` (`color_va`/`zeta_va`), `get_tex()`, `get_shader()`; fix `a_col->type == 4` mismatch in `x360_gather_ffp_fast` + add single-VB interleaved fast loop with `dcbt`. | GPU `123 → ~70 ms`<br>`t0` `224 → ~185 ms`<br>**~4.5–5.5 fps** |
| **Wave 5B** *(GPU < 30 ms)* | 1. **Persistent GPU Static VB/IB Cache (`nv2a_vk.c`)**: 8–12 MB `VkBuffer` in `MEMORY_TYPE_GPU` caching gathered 40-byte vertex buffers + 16-bit index buffers across frames keyed by `(attr VAs/formats/strides, idx_hash / nu)` with cheap sample-hash or dirty-page validation (like `texhash`, <1 ms/frame) — **OR** evaluate Xenos direct `vfetch` (`ENDIAN_8IN32`) if guest contiguous RAM can be imported in `vulkan4xenon`. Cuts `gather` `62.6 → ~3–5 ms`!<br>2. **Specialize `s_vs_ffp` (`nv2a_vk_shader.c`)**: split into 3 generic variants (`unlit`, `lit no-skin`, `full skinned+texgen`) based on `ffp_k` flags. Cuts Xenos `wait` `18.2 → ~7–9 ms`.<br>3. Fast compact gather for `vsh256` (avoiding per-attr `XBOX_VA8` in `gather_run`). | GPU **`123 → ~25–30 ms`**<br>Eliminates ~86 ms `GetVisibilityTestResult` spin!<br>**~5.2–6.0 fps** |
| **Wave 6A** *(Hybrid VMX x87 FV)* | **Per-block Hybrid FV / Double x87 (`xbeloader/cpu/jit/jit.c`)**: Keep 1 mode bit in `r15` (`X87_META`: 0=FV in `v12..v19`, 1=Double in `f14..f21`). At `translate()`, scan `ops[0..n-1]`: blocks with **no** `m64`/`FILD`/`FISTP`/`FCW` ops compile with `emit_x87_fv` (`mem_fv` `lvx+lvsl+vperm`, **0 LHS!**); blocks touching `m64`/`FILD`/`FISTP` compile with exact 53-bit `emit_x87`. At block's first x87 op, if `full == 0` just set mode bit (0 cost); only if non-empty stack mismatches mode, call shared 8-slot `s_fv_to_dbl` / `s_dbl_to_fv` trampoline. Keeps 64-bit timers 100% exact while eliminating 37-cycle LHS across all 3D math! Must pass full `cpu/jit/qemu/check.sh`. | `t0` `185 → ~115 ms`<br>(~125 MIPS)<br>**~8.5–9.5 fps** |
| **Wave 6B** *(JIT Memory + L1I)* | 1. **Hot/Cold code pool split (`jit.c`)**: Carve `.jit` into 24 KB chunks (8 KB hot code arena + 16 KB cold stub arena within ±32 KB `bc` reach) — packs hot blocks 4–6× denser in Xenon's 32 KB L1I with zero extra hot insns.<br>2. **Per-block base-register range hoisting (`jit.c`)**: Pre-scan `ops[]` for `[B + disp]` (`ESP`/`EBP`/struct bases) and `push`/`pop` sequences; emit **one** `[min_disp, max_disp]` RAM check per unmodified base run, then emit `addi` + `lwbrx`/`stwbrx` (2 insns, 0 branches, 0 stubs instead of 7 insns + branch + 12-word stub!).<br>3. **Tighten unchecked `mem_op` + `RBUD`**: Keep guest GPRs 32-bit clean or hoist `clr32` before `cmplw`; compare against a register holding `0x03FE0000` (`addis`+`cmplw` = 2 insns); only emit `RBUD` check on backward branches / `CALL` / `RET` / indirect jumps (not straight-line blocks). | `t0` `115 → ~68 ms`<br>(~210 MIPS)<br>**~14–16 fps** |
| **Wave 6C** *(Control Flow & Final Push)* | 1. **8-entry inline Return Address Stack** in `X86` / stack frame (replaces 1-deep `mfctr`/`beqlr` that misses on every non-leaf `ret`) + **1-entry monomorphic inline cache on `K_CALLI`** (C++ virtual methods: compare target EIP to cached EIP, direct `b` on hit).<br>2. **Inter-block flag liveness peek**: peek 1–2 insns at static `JMP`/`CALL` targets to avoid saving dead `LK/LA/LB/LR` before jumps/calls.<br>3. **Short superblocks / tail-inlining** for hot short `JMP`/taken branches (reduces `x87_end` flushes).<br>4. **Parallel JIT** (remove `t0` lock waits/handoffs) + remaining generic D3D8/CRT math hooks (`sin`/`cos`/`sqrt` if hot after Wave 6A). | `t0` `68 → ~48–55 ms`<br>(~260–300 MIPS)<br>**~18–21 fps** |

### Console Hardware Microbenchmark (`tmp/jit_bench_dec9_full.log`, 2026-12-09 on real Xenon 3.2 GHz)
- Loop `0x73FF6` (24 x86 insns/iter, x87 float math):
  - `double precision (strict)`: **1,628 cycles/iter** (`508.7 ns`)
  - `double, fast FP (current default RECOMP_JIT_FAST_FP=1)`: **1,042 cycles/iter** (`325.5 ns`)
  - **`VMX splatted x87 (FV mode)`**: **555 cycles/iter** (`173.5 ns`) — **1.88× faster right out of the box**! (Remaining ~555 cycles = `mem_fv`'s per-op 12-insn range/align check + `lvx`/`lvsl`/`vperm`, which Wave 6B's base-check hoisting shrinks further.)
  - `gcc, similar math`: **26 cycles/iter** (`8.0 ns`)
  - Load-hit-store (`stw` + `lfs` same word): **38 cycles** (`15.0 ns` vs `3.1 ns`).

### Console State & Next Session Quick-Start
- **Console is clean in Aurora** (`192.168.1.65`, XBDM + FTP verified working) with original clean `xeloader.cfg` restored (`RECOMP_EXIT_AFTER=0`, `RECOMP_VK_STATS=1`, `RECOMP_INTERP_STATS=1`, no pad script).
- **Recommended first task for next session:** Implement **Wave 5A** (takes ~30 min, immediate verifiable FPS gain on `jit.c:5285` + `_ftol2`/`_stricmp` + `nv2a_vk.c` setup/gather), verify with `cpu/jit/qemu/check.sh` and real console Balmora run, then move straight into **Wave 5B** (GPU Static VB Cache) and **Wave 6A** (Hybrid VMX x87 FV mode).

---

## 00. LATEST Update 2026-12-07 late (Claude, continuing agy) -- read first

**What agy did after section 0 (never written up by it):**
- Wave 2A/2B: `fast40` 40-byte FFP vertex layout (`x360_gather_ffp_fast`, ~92% of Balmora draws), surface copies via `vkCmdBlitImage`, `submit`/`wait` split in stats. Run `tmp/wave2b_balmora_full.log`: still **2.5 fps**; backend ~115 ms/frame; t0 guest 96% busy => **CPU-bound on guest code**.
- `RECOMP_JIT_FAST_FP=2` run (`tmp/wave2b_fv_full.log`): intro 18-24 fps but never reached Balmora inside 160 s (not investigated).
- Wave 3 (untested by agy): jit.c store fast path (`s_ram_wr_lo` write limit, skips the page table), VMX MINPS/MAXPS, FFREE, FSQRT/FILD m64 in the x87-VMX path, vector FCOM; interp_cpu.c new atomic JIT lock (spin then condvar, no ticket queue), clock kcalls (126/127/128) answered in `cs_fast`, more ordinals kept across the lock, INTERP_SLICE 100k; host_time.c Xenon timebase `xbox_HostNowNs`; main.c 360 defaults (`RECOMP_CS_MODE=guest`, `RECOMP_LOG=quiet`, `RECOMP_XSDK_GUEST_HW=0,3`).

**Claude 2026-12-07 ~21:30:**
- qemu checks pass: vec 11864/0, fuzz 0 failures (all seeds), chain, x87sgl. JIT bails in fuzz 61k -> 22k vs HEAD. FAST_FP=1 fuzz failures (~400/seed) are the same as HEAD (expected).
- **Platform guards fixed** (agy's edits leaked into PS4/desktop): interp_cpu.c lock block, `jit_keep_across_ordinal`, `cs_fast_setup`, clock fast path, `stall_prof_enabled`, `run_slice`, `run_level`, timers now `#if __XSDK__` new / `#else` HEAD code; nv2a_vk.c texture decode (non-360 branch restored to HEAD), combiner `nst`, `need_bump`, display_stop fence wait; nv2a_pb_exec.c memcpy; nv2a_pb_scan.c 4 KB clamp. Verified with a mini-unifdef diff vs HEAD (scratch `guardcheck.sh`): PS4 + desktop identical except stats lines. Desktop + 360 build clean.
- Console run (`tmp/wave3_balmora_full.log`, same cfg `tmp/xeloader_balmora.cfg`): reaches Balmora, no crash. **2.2-2.3 fps**, but the view drew **~6,170 draws/frame vs 2,440** in wave2b (not the same scene; per-draw recording 28 us vs 33 us). Kernel calls/window 13,470 -> ~120, t0 52 -> 67-72 MIPS. t0 holds the JIT lock ~400 ms of a ~445 ms frame; t1 jitwait 77%, t2/t3 guest 91%. Hot spin region 00336900 (GPU fence wait) ~35 ms/frame. Remaining interp: D9/7 30%, DD/0 21%, 0F.AE 15%, DD/3 12%, D9/6 8%.
- **Conclusion:** t0 guest code (~400 ms/frame JIT) is the wall. Next big lever = parallel JIT (other guest threads off t0's lock) + faster codegen for t0's hot regions (00044700, 00048000, 0002D800, 00338D00); gather (111 ms/frame at 6k draws) is #2.

- **Later 2026-12-07 (Claude):**
  - New `RECOMP_JIT_PROF=1` (360): per-block entry counters, `[jprof]` top-40 blocks by guest insns in each jit_report. Costs ~10% speed; off by default. Logs: `tmp/wave3p_balmora_full.log`.
  - **Balmora profile is flat**: ~15% spin-waits on the GPU (00336940 D3D, 000B2484, 0033C9A0), D3D library (003351A0-00349F7C) ~25-30% incl. spins, game engine ~60-70%, no block over 2%. t0 runs ~28M x86 insns/frame at ~70-75 MIPS (~45 PPC cycles per x86 insn).
  - x87 float loads cost a load-hit-store each (lwbrx, stw, lfs). Added **x87 operand preload** (jit.c `x87_preload`): a block's leading pure-x87 run loads up to 6 memory operands at block start into f4-f9 (one LHS for all). Bails at block start. `RECOMP_JIT_PRELOAD=0` disables. qemu: all checks pass. Console (`tmp/wave4/log.txt`): t0 67-72 -> 72-76 MIPS, fps unchanged 2.3. LHS on loads is not the wall.
  - **FV mode (`RECOMP_JIT_FAST_FP=2`) is not usable**: stuck at "Press START" (input/timer broken -- single-precision 64-bit tick math, as jit.h warns). Same as agy's fv run.
  - Intro: Bink YUV->RGB MMX blocks 00090F71/00091087 (~17%), ~1240 PPC words per 48-insn block (MMX scalarised); ~46% of intro insns are the idle wait 00037497, so the intro is not CPU-starved on average; hitches are spikes (150-370 ms).
  - **Reality check:** 20 fps needs ~560 MIPS on t0 (8x now). Realistic levers: (1) HLE of D3D (native pushbuffer building, removes ~15-20% + the spins), (2) general codegen quality (flag/x87 bookkeeping), (3) MMX->VMX for Bink. Each is days of work; together maybe 2-3x, not 8x.

## 0. Update 2026-12-07 (agy)

**Goal:** Reach **>= 20 fps steady in Balmora** (loading first saved game `1B22410A51D3`) and eliminate heavy hitches/stutters in the **intro video**. All fixes must be **100% generic** (no game-specific hacks), tested on real Xbox 360 hardware, and **uncommitted** until the user asks to commit/push.

### Xbox 360 Memory & GPU Architecture Audit (answering the user's 256/256/10 MB question)
- **Hardware reality:** Xbox 360 has **512 MB unified GDDR3 RAM** shared by CPU and Xenos GPU (split by page attributes: cached `PAGE_READWRITE` CPU memory vs write-combined `PAGE_WRITECOMBINE` physical GPU memory via `xsdk_gpu_alloc`/`MmAllocatePhysicalMemoryEx`), plus **10 MB on-die eDRAM** (`XSDK_EDRAM_TILES`).
- **What was ALREADY using GPU memory & eDRAM:** `vulkan4xenon` already places color/depth render targets in the **10 MB eDRAM**, and allocates Vulkan images, `V.vbuf`, `V.ubuf`, `D.up`, and command buffers in physical GPU WC memory (`MEMORY_TYPE_GPU`).
- **Actual CPU-memory / CPU-path bugs found & fixed:**
  1. `V.stage` had `VK_BUFFER_USAGE_TRANSFER_DST_BIT`, forcing `MEMORY_TYPE_CACHED` (CPU RAM), which **disabled `vulkan4xenon`'s hardware GPU `drawn_upload()`** and forced CPU texture tiling on every upload (including 640×480 Bink intro frames). **Fixed:** Split into `V.up_stage` (`4 MB`, `TRANSFER_SRC_BIT` only → `MEMORY_TYPE_GPU`, 4 KB-aligned for `drawn_upload`) + `V.stage` (`4 MB`, cached fallback).
  2. Fixed-function vertex shader `s_vs_ffp` **failed to compile in `xost`** (`integer Load must be a foldable local`, multi-return helper, `out`/bool/int params), forcing **all ~121k FFP vertices/frame onto the CPU (`xform 30%`)**. **Fixed:** Added `__XSDK__` pure-float `s_vs_ffp` (`vec4 k[10]`, individual `a_in0..a_in12`, single-return `do_light`, no `bool`/`out`/`int` params); verified offline with `tmp/xostcheck/xostcheck` (`OK, 14896 bytes of microcode container`) and visually on console (`tmp/shot_balmora_wave1.png`).
  3. PS4 Vulkan/pipeline fast paths were gated behind `#if defined(__ORBIS__)` only. **Fixed:** Enabled on `__XSDK__`: 3-core GPU pipeline (`RECOMP_GPU_PIPELINE`, 8 MB ring; Core 0 `hw 0,1` guest, Core 1 `hw 2,3` PB walker/services, Core 2 `hw 4,5` Vulkan backend/audio), deferred vertex gather, burst index ingestion (4 KB page-clamped), quiet `note()` bypass, `ds_ht[2048]` descriptor cache, pipeline & dynamic-state bind elision (`s_bind_gen`), once-per-frame `surf_refresh`, async display fence `s_disp_inflight`, hardware timebase `vt_now()`, PFB-flush back-pressure, software z-clear skip, and `v4x_set_shader_cache("game:\\shadercache")` (~1 ms load vs 32.6 s cold compile).
  4. `SEGMENT_DRAWS` was `128` (21 eDRAM resolve+reload `kick()` stalls/frame = 60 ms/frame). **Fixed:** Raised to `4096` on `__XSDK__` (`kicks` dropped to `0 ms`).
  5. `VBUF_BYTES = 32 MB` + `UP_STAGE = 8 MB` + `PIPE_RING = 16 MB` caused `vkAllocateMemory failed: -2` (OOM) in Balmora. **Fixed:** Tuned to `VBUF=16 MB`, `UBUF=8 MB`, `STAGE=4 MB`, `UP_STAGE=4 MB`, `PIPE_RING=8 MB` (0 OOM errors).
  6. `.jit` pool was `16 MB`, causing **50 full JIT flushes in ~60 s** (~1 flush/1.5 s) because Balmora's working set (~24k blocks) uses ~32 MB. **Fixed:** Enlarged `.jit` in `xbeloader/src/interp_cpu.c:102` from `0x1000000` (16 MB) to `0x2000000` (32 MB) → dropped from 50 flushes to **1 flush in 60 s**.
  7. JIT-compiled top interpreted x87 opcodes in `xbeloader/cpu/jit/jit.c` (verified **0 failures** on 11,864 vectors + 10,000 fuzz programs + chain + x87sgl under `qemu-ppc`):
     - Step 4A: `FNSTSW AX` (`DF E0`), `FNSTCW m16` (`D9/7`), `FCOM`/`FCOMP` (`D8/2,3`, `DC/2,3`), `FUCOM`/`FUCOMP` (`DD/4,5`), `FCOMPP` (`DE D9`), `FUCOMPP` (`DA E9`), `FCOMI`/`FCOMIP`/`FUCOMI`/`FUCOMIP` (`DB/5,6`, `DF/5,6`).
     - Wave 1: `FWAIT` (`9B`), `FLDCW m16` (`D9/5`, clears `em->xc.fcw = 0`), `FILD m64` (`DF/5`, uses `fcfid` on `PPC64` + writes `c->fint` + sets `fint_ok`), `FSQRT` (`D9 FA`, uses `fsqrt`/`fsqrts` on `PPC64`).
     - Note: `QEMU_CPU=7400` in `cpu/jit/qemu/check.sh` is 32-bit G4 (no `fcfid`/`fsqrt`), so `fcfid`/`fsqrt` are `#if PPC64` guarded with 32-bit exact fallbacks for `qemu-ppc`.

### Modified Uncommitted Files (on top of pre-existing dirty tree)
- `xboxrecomp/src/vulkan/nv2a_vk_internal.h` (`__XSDK__` float `Nv2aVkFfpUniforms`)
- `xboxrecomp/src/vulkan/nv2a_vk_shader.c` (`__XSDK__` pure-float `s_vs_ffp`)
- `xboxrecomp/src/vulkan/nv2a_vk.c` (shader cache, `V.up_stage`, `SEGMENT_DRAWS=4096`, ring sizes, `un_last` dedup, `s_bind_gen` dynamic-state elision, `s_dt_gather`/`s_dt_rec` timers, PS4 fast paths enabled on `__XSDK__`)
- `xboxrecomp/src/kernel/nv2a_backend_pipe.c` (`RECOMP_GPU_PIPELINE` default on `__XSDK__`, `8 MB` ring, `XBOX_THREAD_RENDER`)
- `xboxrecomp/src/kernel/nv2a_pb_exec.c` (fast `decode_le32` memcpy, deferred `gather_run`, skip software z-clear, queued sem release)
- `xboxrecomp/src/kernel/nv2a_pb_scan.c` (`idx16`/`idx32` burst with 4 KB clamp, quiet `note()`, live PUT)
- `xboxrecomp/src/kernel/xbox_memory_layout.c` (PFB-flush back-pressure on `__XSDK__`)
- `xboxrecomp/src/platform/host_time.c` & `xbeloader/src/main.c` (3-core thread placement: Core 0 guest `0,1`, Core 1 walker/services `2,3`, Core 2 Vulkan/audio `4,5`)
- `xbeloader/src/interp_cpu.c` (`.jit` pool `16 MB → 32 MB`)
- `xbeloader/cpu/jit/jit.c` (x87 compares, `FNSTSW`/`FNSTCW`/`FLDCW`, `FWAIT`, `FILD m64`, `FSQRT`, flush logging)

### Measured Console Progression (Real Xbox 360)
- **Baseline (`tmp/baseline_balmora_full.log`):**
  - Balmora exterior: **0.78–0.81 fps** (~1,218 ms/frame); `xform 30%`; `t0` 35–40 MIPS, 53% blocked in `ord159`, ~300k interp exits/frame, 20 flushes.
  - Intro/title: 8–33 fps with 160–380 ms hitches.
- **After Step 3 + 4A (`tmp/step4a_balmora_full.log`):**
  - Balmora exterior: **2.1–2.4 fps** (~476 ms/frame); `xform 0.0%`; `t0` 53–68 MIPS, ~105k interp exits/2s, 50 flushes, `-2` OOM.
  - Intro/title: 30–58.6 fps on lighter frames; heavy Bink scenes still ~8–14 fps.
- **After Wave 1 (`tmp/wave1_balmora_full.log`, visually verified `tmp/shot_balmora_wave1.png`):**
  - Balmora exterior: **2.5–2.8 fps** (~357 ms/frame); **0 OOM**, **1 JIT flush/60s**, `t0` **68–73 MIPS**, interp exits dropped **105k → ~1k–14k / 2s** (and as low as 353–411 in quiet windows!).
  - Exact 60-frame Balmora breakdown (`138,918 draws = 2,315 draws/frame`, `121k verts/frame`, `9 surface copies/frame`):
    - **`gather` (`gather_run` + indices): `5,580 ms` = `93.0 ms/frame`** ← **#1 GPU bottleneck!**
    - **`submit+wait`: `4,861–5,894 ms` = `81–98 ms/frame`** ← **#2 GPU bottleneck!** (Need to split `vkQueueSubmit` CPU replay vs `vkWaitForFences` Xenos GPU time.)
    - **Unaccounted `setup` inside `vk_draw_body`: `2,295 ms` = `38.3 ms/frame`** ← **#3 GPU bottleneck!** (`memset/memcmp/memcpy` of 1.1 KB `un` + 1.6 KB `fu` 3×/draw, 40 int→float `fu.k` conversions/draw, 9,260 `get_tex()` calls/frame, `get_surf`/`get_zsurf` linear scans.)
    - `descriptors`: `107 ms` (`1.8 ms/frame`), `pass+pipeline`: `134 ms` (`2.2 ms/frame`), `rec`: `134 ms` (`2.2 ms/frame`), `kicks`: `0 ms`, `texhash`: `1.7 ms`, `surfhash`: `2.3 ms`, `display`: `2.1 ms`.
    - **Total GPU backend = `225 ms/frame`**.
    - **Guest CPU `t0` = `~130 ms/frame`** active work + spinning ~55–60% at `0033694A..7E` / `0033C9AA` waiting on GPU fence (`0x80002000`), so total frame time = `225 + 130 ≈ 355 ms` (**2.8 fps**).
  - **Intro video (`tmp/wave1_default.log`, `tmp/wave1_ship.log`):**
    - Vulkan GPU time is only **~14 ms/frame**, yet heavy Bink frames take **125–290 ms (7.9–14 fps)**!
    - CPU is running 85–100 MIPS inside Bink decode + YUV→RGB (`00090F74..00091162` in `Default.xbe`, `00324567..0032BECB` in `morrowind.xbe`) using scalar-inlined MMX (`emit_mmx_lanes` in `jit.c`) and `D9/6`/`D9/7` x87 trig/transcendentals.

### Next Steps — Wave 2 & Wave 3 Roadmap (to push toward 20+ fps steady)
1. **Wave 2A — Compact FFP Vertex Format (`40 B` vs `256 B`) + Fast Hoisted `gather_ffp_fast` + `UINT16` Indices (target: `gather` `93 ms → ~3–8 ms/frame`!):**
   - `gather_fetch()` currently writes **256 B/vert** (31 MB/frame, overflowing 16 MB `V.vbuf` mid-frame → 2 syncs/frame!) with scattered writes to WC memory + calls `guest_span_ok`/`XBOX_VA8`/type-switch **~850,000×/frame**!
   - Confirmed `vulkan4xenon/src/format.c` supports `R32G32B32A32_SFLOAT`, `R32G32B32_SFLOAT`, `B8G8R8A8_UNORM` (exact OG Xbox D3DCOLOR layout `{Y,Z,W,X}`!), `R32G32_SFLOAT` — and **DO NOT** use `VK_VERTEX_INPUT_RATE_INSTANCE` for unused attrs because `vulkan4xenon`'s `plain()` fast-path (`queue.c:1906`) requires `!pipeline->vertex.instanced`! Instead point unused attr locations (`1,4,5,10,11,12`) at `binding 0, offset 0` (`VERTEX` rate) so `stream_count == 1` and `plain() == true`.
   - Define 40-byte `FfpVertFast { float pos[4]; float nrm[3]; uint32_t bgra; float tc0[2]; }` (`pk.vlayout = 1` on `__XSDK__`, 6.4× smaller → **4.8 MB/frame**, 0 mid-frame `V.vbuf` syncs!) and 160-byte `FfpVertFull` (`pk.vlayout = 2`) for skinned/multi-tex draws.
   - Hoist `XBOX_VA8` base + contiguous 64 MB RAM range check + `type`/`stride` switch outside `for (u = 0; u < nu; u++)`; write sequentially to saturate Xenon's 128-byte WC write-combine buffers.
   - Use `VK_INDEX_TYPE_UINT16` whenever `vsh->ninputs <= 65535` (cuts index bandwidth 2×).
2. **Wave 2B — Split `submit` vs `wait` timing + Slash `setup` (`38.3 ms → ~5–10 ms/frame`):**
   - Split `VT_SUBMIT` in `nv2a_vk.c:sync()` into `vkQueueSubmit` (CPU replay) vs `vkWaitForFences` (Xenos GPU) so we know whether the 81 ms/frame is CPU replay or GPU shading!
   - Also inspect the **9 surface copies/frame** (`surf_as_texture` ending render pass + resolving eDRAM 9×/frame — likely 128×128 water ripple / minimap ping-pong!).
   - In `vk_draw_body`: compare raw `vsh->ffp_k` before converting 40 ints→floats (`fu.k`), write `fu` directly into `vm` (1 copy instead of 3), cache last `tex[st]` lookups, and cache last `get_surf`/`get_zsurf` hit.
3. **Wave 2C — Shrink `s_vs_ffp` Xenos GPU cost (if `vkWaitForFences` is high):**
   - `s_vs_ffp` is currently `14,896 bytes` of Xenos microcode (~1,000+ ALU ops/vert) evaluating an 8-light loop + 4 texgens + 4-bone skinning on every vertex. Splitting into 2–3 generic specialized FFP shaders (e.g., `unlit/simple`, `lit no-skin`, `full skinned+texgen`) cuts ALU ops & register pressure 5–10×!
4. **Wave 3 — CPU & Bink Intro Optimization (target: `t0` `130 ms → <35 ms/frame` & intro video steady 30–60 fps):**
   - **Balmora CPU (`t0`):**
     - Enable/test `RECOMP_JIT_FAST_FP=1` (removes per-op NaN/single-range checks).
     - Investigate remaining `~130 ms/frame` of `t0` CPU work in Balmora (`SPROF` wasn't logged in `wave1_balmora_full.log` because env var is `RECOMP_STALL_PROF=1`, NOT `RECOMP_STALL_PROFILE=1`! Use `RECOMP_STALL_PROF=1` next run!).
     - JIT remaining hot ops (`0F.5D` `MINSS`, `0F.5F` `MAXSS`, `D9/7` `FSIN`/`FCOS`/`FRNDINT`, `D9/6` `FPATAN`, `DD/0` `FFREE`, `DD/3` `FSTP`? Check exact sub-opcodes) + fast-path `ord 128` (`KeQueryPerformanceCounter`, 3,893/s) + parallel JIT if `jitwait` still hurts.
     - Note `jit.c` `.jit` pool: 24,823 blocks hit 32 MB once; inspect why blocks average ~1.3–2.4 KB (possibly stub/link overhead or SMC page invalidation leaking dead blocks — reclaiming or compacting codegen would also improve i-cache hit rate!).
   - **Intro video (Bink 7.9–14 fps → 30+ fps stutter-free):**
     - Accelerate hot MMX 16-bit/pack/unpack/shift ops in `jit.c` using Xenon **VMX128** SIMD (instead of scalar lane-by-lane integer loops) AND/OR add generic signature-matched native Bink YUV→RGB hook in `xbeloader/cpu/jit/xdk_hooks.c`.

### Console Test Recipe (Verified Working 2026-12-07)
- **Console state:** Rebooted cleanly to **Aurora** (`192.168.1.65`, FTP `xboxftp:xboxftp`, XBDM reachable via `xbox360` MCP server).
- **Balmora autosave** already installed at `/Hdd1/Games/OG XboX/E/UDATA/42530005/1B22410A51D3/` (and cached Xenos shaders in `/Hdd1/Games/OG XboX/shadercache/`).
- **Working pad script** at `tmp/load_balmora.pad` (uploaded to `/Hdd1/Games/OG XboX/load_balmora.pad`):
  `25000:start:300`, `44000:start:300`, `49000:down:400`, `53000:a:400`, `57000:a:400`, `61000:a:400`, `65000:a:400`.
- **Important `xeloader.cfg` rules:**
  - Always include **`RECOMP_XBOX_ROOT=game:`** (without it, saves look in `.local\share\xboxrecomp\UDATA` and show "No Saved Games"!).
  - Use **`RECOMP_PAD_SCRIPT=@game:\load_balmora.pad`** (with `@`!) and **`RECOMP_STALL_PROF=1`** (NOT `RECOMP_STALL_PROFILE=1`!), **`RECOMP_GPU_PROF=1`** (NOT `RECOMP_GPU_PROFILE=1`!).
  - Keep `xbox360_netlog_capture` `duration_seconds <= 115` (MCP timeout is 3 min). Download `/Hdd1/Games/OG XboX/xeloader.log` after exit/reboot for clean unfragmented logs.
  - Only upload via FTP while in **Aurora**; never touch files outside `/Hdd1/Games/OG XboX`.

---

## 0b. Update 2026-12-02 (historical)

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
