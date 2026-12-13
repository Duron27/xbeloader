/* x86 -> PowerPC JIT for the Xbox 360 (and 32-bit PowerPC under qemu-ppc,
 * its PC test harness: jit/qemu). Translates basic blocks of integer x86 code
 * into PowerPC in a caller-supplied executable pool; whatever it doesn't
 * translate (x87, SSE, string ops, locked ops...) runs one instruction at a
 * time on the interpreter (x86.h), so jit_run is a drop-in for x86_run with
 * the same X86 state and X86Stop results.
 *
 * Guest memory goes through a 4 KB page table filled lazily from guest_ptr
 * (any guest model: ram base, flat, table). Device registers, unmapped pages
 * and pages holding translated code (stores there drop the stale blocks) take
 * a C slow path. Code written by C (file reads, the loader) must be reported
 * with jit_invalidate; memory the runtime unmaps with jit_mem_changed.
 *
 * Not thread-safe by itself: one guest thread at a time in jit_run (the
 * caller holds a lock). */
#ifndef XB360_JIT_H
#define XB360_JIT_H

#include <stddef.h>
#include <stdint.h>

#include "x86.h"

/* pool: writable and executable memory (xsdk: the .jit section). 0 on success. */
int jit_init(void *pool, size_t bytes);
/* Dual-mapped RW/RX code pool (e.g. PS4 sceKernelJitCreateSharedMemory). */
int jit_init_dual(void *rw_pool, void *rx_pool, size_t bytes);
/* As x86_run. */
X86Stop jit_run(X86 *c, uint64_t max_insns);
/* Guest bytes [va, va+len) changed behind the JIT's back. */
void jit_invalidate(uint32_t va, uint32_t len);
/* Guest mappings changed (unmapped or moved): forget the page table. */
void jit_mem_changed(void);
/* Before jit_init: every block returns to C, which keeps the last 64 block
 * starts and registers; jit_debug_dump prints them (after a crash). */
void jit_set_debug(int on);
void jit_debug_dump(void (*out)(const char *line));
/* The opcodes the interpreter ran for the JIT since the last report, most first. */
void jit_report(void (*out)(const char *line));
/* Drops every translation. */
void jit_flush(void);

typedef struct JitStats {
    uint64_t blocks, insns_jit, insns_interp, enters, flushes, smc, refound;
    uint64_t slow, mmio;        /* memory accesses on the C slow path; of those, MMIO */
    uint64_t hooks;             /* native hook hits */
} JitStats;
extern JitStats g_jit_stats;

/* Native C hook registered at a guest function entry VA (e.g., byte-signature-
 * matched shared XDK library routine). Returns non-zero if handled (updating
 * c->r[], c->eip, and guest RAM), or 0 to fall back to the translated x86
 * block with no side effects. */
typedef int (*JitHookFn)(X86 *c, void *user);
void jit_hook_clear(void);
int  jit_hook_add(uint32_t eip, JitHookFn fn, void *user);
int  jit_hook_add_x87(uint32_t eip, JitHookFn fn, void *user);
/* Timing experiments only (results may be wrong): code translated after a
 * change leaves out these checks. */
#define JIT_BENCH_NO_RESCHK 1   /* x87 single results' range */
#define JIT_BENCH_NO_OPCHK 2    /* x87 operands' single / NaN checks */
#define JIT_BENCH_NO_PRELOAD 4  /* x87 operand preload (RECOMP_JIT_PRELOAD=0) */
extern unsigned jit_bench_flags;

/* Options; code translated after a change uses them (jit_flush to apply now).
 * JIT_OPT_FAST_FP: float exactness at the level of Microsoft's own 360
 * emulator instead of the interpreter's. x87 arithmetic, loads and stores run
 * on the host's double with no NaN/infinity/range checks (a NaN result keeps
 * PowerPC's sign, not x86's); SSE packed math stays on VMX with only a NaN
 * check of the result (VMX flushes denormals), no MXCSR rounding-mode check,
 * and scalar results go unchecked. The x87 precision-control check per block
 * and integer conversion overflow still bail. */
#define JIT_OPT_FAST_FP 1
/* JIT_OPT_X87_VMX (RECOMP_JIT_FAST_FP=2): keep the x87 stack splatted in VMX
 * (v12-v19) as single precision, whatever the control word says. Known loss
 * (qemu fuzz, 2026-12-01): FILD of an integer past 2^24 is rounded (vcfsx for
 * m32; m64 is interpreted but rounded again when the stack reloads into VMX),
 * so 64-bit tick counts, fild/fistp qword copies and big integer math lose
 * precision; FDIV is vrefp + one Newton step, not correctly rounded; values
 * beyond float range overflow where x87 keeps them. Opt-in per game only,
 * until blocks can switch between double (FPR) and VMX x87 (as Microsoft's
 * emulator does with FPVMismatchGlue). */
#define JIT_OPT_X87_VMX 2
/* JIT_OPT_PROF (RECOMP_JIT_PROF=1): each block counts its entries; jit_report
 * then lists the blocks with the most guest instructions run (entries x ops). */
#define JIT_OPT_PROF 4
/* JIT_OPT_X87_HYBRID (RECOMP_JIT_FAST_FP=3, 360 default): per-block hybrid x87.
 * Pure 32-bit float blocks keep the x87 stack splatted in VMX (v12-v19, zero
 * Xenon load-hit-store stalls), while blocks with m64/FILD/FISTP/FLDCW/MMX or
 * transcendentals run in exact 53-bit double FPRs (f14-f21). Bit 31 of r15
 * tracks the live register file across blocks with shared conversion glue. */
#define JIT_OPT_X87_HYBRID 8
extern unsigned jit_options;
#if defined(__XSDK__) || defined(JIT_QEMU)
/* RECOMP_JIT_PTIME=1 with JIT_OPT_PROF: per-block time from the timebase (jit_report) */
extern int jit_ptime;
#endif

#endif
