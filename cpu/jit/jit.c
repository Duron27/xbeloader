/* x86 -> PowerPC JIT. See jit.h.
 *
 * Generated code keeps the guest in PowerPC registers and runs block after
 * block without returning to C:
 *   r20-r27  eax ecx edx ebx esp ebp esi edi
 *   r16-r19  lazy flags: kind | size << 8, a, b, result (X86.lf_*)
 *   r28      the block hash table (helpers and the page table just below it)
 *   r29      instructions left (each block takes its count on entry)
 *   r30      the page table: per 4 KB guest page, host - guest, bit 0 set
 *            when loads and stores must take the C path, bit 1 when stores
 *            must (the page holds translated code)
 *   r31      X86 *
 *   r3-r10   temporaries, kept across the C slow paths (spilled)
 *   r0 r11 r12  scratch
 * Only cr0 is touched (xsdk keeps cr2-cr7), no record forms whose result is
 * wider than 16 bits and no carry bit (both read all 64 bits on the 360),
 * and every host address is cut to 32 bits before use (PPC64 builds).
 *
 * Flags are lazy: a flag-setting instruction leaves its kind and operands in
 * r16-r19, and a reader works out just what it needs -- inline for the usual
 * cmp/test + jcc pairs, else through h_flags, the C fold the interpreter's
 * rules are copied into. Within a block, a flag result nothing reads before
 * the next full flag write isn't kept. Faults abort the guest (interp_cpu.c),
 * so flags at a faulting instruction needn't be exact. */
#include "jit.h"

unsigned jit_options;
#define FAST_FP (jit_options & JIT_OPT_FAST_FP)   /* jit.h */
#define X87_VMX (jit_options & JIT_OPT_X87_VMX)   /* jit.h */
#define X87_HYB (jit_options & JIT_OPT_X87_HYBRID)/* jit.h */
static int s_gen_fv = -1;       /* X87_VMX mode gen_shared() was emitted for */
static int s_gen_hyb = -1;      /* X87_HYBRID mode gen_shared() was emitted for */
static int s_gen_ffp = -1;      /* FAST_FP mode gen_shared() was emitted for */
static int s_gen_prof = -1;     /* JIT_OPT_PROF counters in the shared code */
#define USE_FV(em) (s_gen_fv > 0 || (em)->fv)

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "le.h"

#if defined(JIT_QEMU) || !defined(__XSDK__)
#define PPC64 0
#else
#define PPC64 1
#include <xsdk/jit.h>
#endif

JitStats g_jit_stats;

/* ── Lazy flag kinds (X86.lf_kind & 0xFF) ───────────────────── */

enum { LF_EXACT, LF_ADD, LF_SUB, LF_LOGIC, LF_INC, LF_DEC, LF_NEG, LF_SHL, LF_SHR, LF_SAR, LF_MUL };
/* the translator also knows when a/b are a plain add or compare's operands */
enum { S_UNKNOWN = 100, S_ADC, S_SBB };

static uint32_t parity8(uint32_t v)
{
    v &= 0xFF;
    v ^= v >> 4; v ^= v >> 2; v ^= v >> 1;
    return (v & 1) ? 0 : X86_PF;
}

/* Folds the lazy flags into eflags (exactly as x86.c computes them). */
/* JIT_OPT_PROF: C helper calls by kind (rd wr flags step mmx hook x87) and slow memory pages */
static volatile uint32_t s_hcnt[8];
static uint32_t s_hpage[2][64];
static volatile uint32_t s_flags_eip;   /* JIT_OPT_PROF: the instruction that called flags_call */
#define FEH 4096
static struct { uint32_t eip, n; } s_feh[FEH];
static uint32_t h_flags(X86 *c)
{
    s_hcnt[2]++;
    if (s_flags_eip) {
        unsigned h = (s_flags_eip * 2654435761u) >> 20 & (FEH - 1), k;
        for (k = 0; k < 8; k++, h = (h + 1) & (FEH - 1))
            if (s_feh[h].eip == s_flags_eip || !s_feh[h].eip) { s_feh[h].eip = s_flags_eip; s_feh[h].n++; break; }
        s_flags_eip = 0;
    }
    uint32_t k = c->lf_kind & 0xFF, sz = (c->lf_kind >> 8) & 7;
    uint32_t m = sz == 1 ? 0xFFu : sz == 2 ? 0xFFFFu : 0xFFFFFFFFu, msb = (m >> 1) + 1, bits = sz * 8;
    uint32_t a = c->lf_a & m, b = c->lf_b, res = c->lf_res & m, f, cf = 0, of = 0, af = 0;
    if (!k)
        return c->eflags;
    f = parity8(res) | (res ? 0 : X86_ZF) | ((res & msb) ? X86_SF : 0);
    switch (k) {
    case LF_ADD:
        b &= m;
        cf = res < a || (res == a && b);
        of = (a ^ res) & (b ^ res) & msb;
        af = (a ^ b ^ res) & X86_AF;
        break;
    case LF_SUB:
        b &= m;
        cf = res > a || (res == a && b);
        of = (a ^ b) & (a ^ res) & msb;
        af = (a ^ b ^ res) & X86_AF;
        break;
    case LF_INC: a = (res - 1) & m; cf = b & 1; of = res == msb; af = (a ^ 1 ^ res) & X86_AF; break;
    case LF_DEC: a = (res + 1) & m; cf = b & 1; of = a == msb; af = (a ^ 1 ^ res) & X86_AF; break;
    case LF_NEG: cf = a != 0; of = a == msb; af = (a ^ res) & X86_AF; break;
    case LF_SHL:
        cf = b <= bits ? (a >> (bits - b)) & 1 : 0;
        of = ((res & msb) != 0) ^ cf;
        af = c->eflags & X86_AF;
        break;
    case LF_SHR:
        cf = b <= bits ? (a >> (b - 1)) & 1 : 0;
        of = a & msb;
        af = c->eflags & X86_AF;
        break;
    case LF_SAR: {
        uint32_t s = sz == 1 ? (uint32_t)(int32_t)(int8_t)a : sz == 2 ? (uint32_t)(int32_t)(int16_t)a : a;
        cf = b < bits ? ((int32_t)s >> (b - 1)) & 1 : (s >> 31) & 1;
        af = c->eflags & X86_AF;
        break;
    }
    case LF_MUL: cf = of = b & 1; break;
    default: break;   /* LF_LOGIC */
    }
    f |= (cf ? X86_CF : 0) | (of ? X86_OF : 0) | af;
    c->eflags = (c->eflags & ~(uint32_t)X86_STATUS) | f | 2;
    c->lf_kind = 0;
    return c->eflags;
}

/* ── Guest pages ───────────────────────────────────────────── */

#define PT_SLOW 1u
#define PT_CODE 2u
static uint32_t *s_pt;          /* 1 << 20 entries */

static uint32_t pt_compute(const Guest *g, uint32_t page)
{
    uint32_t va = page << 12, off;
    uint8_t *p0, *p1;
    if (va < 0x10000u || va >= 0xFD000000u)
        return PT_SLOW;
    p0 = guest_ptr(g, va, 1);
    p1 = guest_ptr(g, va + 0xFFF, 1);
    if (!p0 || !p1 || p1 - p0 != 0xFFF)
        return PT_SLOW;
    off = (uint32_t)(uintptr_t)p0 - va;
    return (off & 0xFFF) ? PT_SLOW : off;
}

static void pt_refresh(const Guest *g, uint32_t va)
{
    uint32_t page = va >> 12;
    s_pt[page] = pt_compute(g, page) | (s_pt[page] & PT_CODE);
}

static void invalidate_page(uint32_t page);
static int h_step(X86 *c);

/* An MMX operation's lanes: key = op | destination << 8 | ModRM reg << 12 | imm << 16 */
static void h_mmx(X86 *c, uint32_t key, uint32_t lo, uint32_t hi)
{
    s_hcnt[4]++;
    uint32_t d = (key >> 8) & 7;
    c->mm[d] = x86_mmx_op(key & 0xFF, (key >> 12) & 7, key >> 16, c->mm[d], (uint64_t)hi << 32 | lo);
}

/* x87 transcendentals / rounding helper (matches x86_fpu.c bit-for-bit) */
enum {
    X87H_F2XM1, X87H_FYL2X, X87H_FPATAN, X87H_FYL2XP1,
    X87H_FSQRT, X87H_FRNDINT, X87H_FSCALE, X87H_FSIN, X87H_FCOS
};
static uint64_t j_dbits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
static double j_bitsd(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
static double j_quiet(double v) { return j_bitsd(j_dbits(v) | 0x0008000000000000ull); }
static double j_round24(const X86 *c, double r)
{
    uint64_t b = j_dbits(r), low = b & 0x1FFFFFFFull, base = b & ~0x1FFFFFFFull;
    uint32_t e = (uint32_t)(b >> 52) & 0x7FF;
    int neg = (int)(b >> 63), up;
    if (e == 0 || e == 0x7FF || low == 0)
        return r;
    switch ((c->fcw >> 10) & 3) {
    case 1: up = neg; break;
    case 2: up = !neg; break;
    case 3: up = 0; break;
    default:
        if (low != 0x10000000ull) up = low > 0x10000000ull;
        else up = (int)((base >> 29) & 1);
        break;
    }
    return j_bitsd(up ? base + 0x20000000ull : base);
}
static double j_fix1(const X86 *c, double r, double a)
{
    if (isnan(a)) return j_quiet(a);
    if (isnan(r)) return j_bitsd(0xFFF8000000000000ull);
    if (((c->fcw >> 8) & 3) == 0) return j_round24(c, r);
    return r;
}
static double j_fix2(const X86 *c, double r, double a, double b)
{
    int na = isnan(a), nb = isnan(b);
    if (na || nb) {
        if (na && nb) {
            uint64_t ma = j_dbits(a) & 0x000FFFFFFFFFFFFFull, mb = j_dbits(b) & 0x000FFFFFFFFFFFFFull;
            return j_quiet((ma | 0x0008000000000000ull) >= (mb | 0x0008000000000000ull) ? a : b);
        }
        return j_quiet(na ? a : b);
    }
    if (isnan(r)) return j_bitsd(0xFFF8000000000000ull);
    if (((c->fcw >> 8) & 3) == 0) return j_round24(c, r);
    return r;
}
static double j_round_rc(double v, int rc)
{
    double f;
    if (isnan(v) || isinf(v)) return v;
    switch (rc) {
    case 1: return copysign(floor(v), v);
    case 2: return copysign(ceil(v), v);
    case 3: return copysign(trunc(v), v);
    default:
        f = floor(v);
        if (v - f > 0.5) f += 1;
        else if (v - f == 0.5 && fmod(f, 2.0) != 0) f += 1;
        return copysign(f, v);
    }
}
static double h_x87(X86 *c, uint32_t op, double a, double b)
{
    s_hcnt[6]++;
    double r = a;
    switch (op) {
    case X87H_F2XM1:   r = j_fix1(c, expm1(a * 0.693147180559945309417), a); break;
    case X87H_FYL2X:   r = j_fix2(c, b * log2(a), a, b); break;
    case X87H_FPATAN:  r = j_fix2(c, atan2(b, a), b, a); break;
    case X87H_FYL2XP1: r = j_fix2(c, b * (log1p(a) * 1.44269504088896340736), a, b); break;
    case X87H_FSQRT:   r = j_fix1(c, sqrt(a), a); break;
    case X87H_FRNDINT: r = j_round_rc(a, (c->fcw >> 10) & 3); break;
    case X87H_FSCALE:  r = j_fix2(c, ldexp(a, isnan(b) ? 0 : (int)fmax(fmin(trunc(b), 65536), -65536)), a, b); break;
    case X87H_FSIN:    r = j_fix1(c, sin(a), a); c->fsw &= (uint16_t)~0x4700u; break;
    case X87H_FCOS:    r = j_fix1(c, cos(a), a); c->fsw &= (uint16_t)~0x4700u; break;
    }
    return r;
}
static void ring_add(const X86 *c);

#ifdef JIT_QEMU
/* the test harness: a C call keeps no volatile FPRs, so neither do the slow paths here */
static void clobber_fprs(void)
{
    static volatile double junk = -12345.678;
    double j = junk;
    __asm__ volatile("fmr 0,%0\n fmr 1,%0\n fmr 2,%0\n fmr 3,%0\n fmr 4,%0\n fmr 5,%0\n fmr 6,%0\n"
                     "fmr 7,%0\n fmr 8,%0\n fmr 9,%0\n fmr 10,%0\n fmr 11,%0\n fmr 12,%0\n fmr 13,%0"
                     :: "f"(j) : "fr0", "fr1", "fr2", "fr3", "fr4", "fr5", "fr6", "fr7", "fr8", "fr9", "fr10",
                       "fr11", "fr12", "fr13");
}
#else
#define clobber_fprs() ((void)0)
#endif

static uint32_t h_rd(X86 *c, uint32_t va, uint32_t sz)
{
    s_hcnt[0]++;
    if (jit_options & JIT_OPT_PROF) { unsigned h = va >= 0x03000000u ? 48 + (va >> 28) : va >> 20; s_hpage[0][h]++; }
    const uint8_t *p = guest_ptr(c->g, va, sz);
    uint32_t v = 0;
    clobber_fprs();
    g_jit_stats.slow++;
#ifdef JIT_TRACE
    fprintf(stderr, "[jit] h_rd %08X sz %u -> %X\n", va, sz, p ? (sz == 1 ? p[0] : sz == 2 ? le16(p) : le32(p)) : 0);
#endif
    if (p) {
        pt_refresh(c->g, va);
        return sz == 1 ? p[0] : sz == 2 ? le16(p) : le32(p);
    }
    g_jit_stats.mmio++;
    if (c->g->mmio_read && c->g->mmio_read(c->g->mmio_user, va, (int)sz, &v))
        return sz == 1 ? v & 0xFF : sz == 2 ? v & 0xFFFF : v;
    c->fault_addr = va;
    c->stop = X86_STOP_FAULT;
    c->stop_info = va;
    return 0;
}

static uint32_t h_wr(X86 *c, uint32_t va, uint32_t v, uint32_t sz)
{
    s_hcnt[1]++;
    if (jit_options & JIT_OPT_PROF) { unsigned h = va >= 0x03000000u ? 48 + (va >> 28) : va >> 20; s_hpage[1][h]++; }
    uint8_t *p = guest_ptr(c->g, va, sz);
    clobber_fprs();
    g_jit_stats.slow++;
    if (p) {
        if (sz == 1) p[0] = (uint8_t)v;
        else if (sz == 2) st_le16(p, (uint16_t)v);
        else st_le32(p, v);
        if (s_pt[va >> 12] & PT_CODE)
            invalidate_page(va >> 12);
        pt_refresh(c->g, va);
        return 0;
    }
    g_jit_stats.mmio++;
    if (c->g->mmio_write && c->g->mmio_write(c->g->mmio_user, va, (int)sz,
                                             sz == 1 ? v & 0xFF : sz == 2 ? v & 0xFFFF : v))
        return 0;
    c->fault_addr = va;
    c->stop = X86_STOP_FAULT;
    c->stop_info = va;
    return 0;
}

/* ── Code pool, block table ────────────────────────────────── */

typedef struct JitShared {
    uint32_t helper[8];         /* -64: h_rd, h_wr, h_flags, h_step, h_mmx, h_hook */
    uint32_t pt;                /* -32: the page table */
    uint32_t ram;               /* -28: host address of guest VA 0 (guest RAM, 0-64 MB, one block) */
    uint32_t pad[6];
    struct { uint32_t eip, code; } hash[1u << 16];
} JitShared;
enum { H_RD = -64, H_WR = -60, H_FLAGS = -56, H_STEP = -52, H_MMX = -48, H_HOOK = -44, H_X87 = -40, H_PT = -32, H_RAM = -28 };

#define MAX_HOOKS 64
typedef struct JitHook { uint32_t eip; JitHookFn fn; void *user; uint8_t x87; } JitHook;
static JitHook s_hooks[MAX_HOOKS];
static uint32_t s_nhooks;
static int hook_find(uint32_t eip)
{
    uint32_t i;
    for (i = 0; i < s_nhooks; i++)
        if (s_hooks[i].eip == eip && s_hooks[i].fn)
            return (int)i;
    return -1;
}
/* A kernel import thunk with a hook (jit_hook_add on its VA) gets a block of
 * its own that calls the hook without leaving the JIT; when the hook
 * declines, the block exits and the thunk goes to the kernel as before. */
static uint32_t s_kdecline;
static int s_test_maxops;   /* JIT_QEMU: JIT_MAXOPS */
static int s_test_pad;      /* RECOMP_JIT_PAD */
static uint32_t h_hook(X86 *c, uint32_t hi)
{
    int ok;
    if (hi >= s_nhooks || !s_hooks[hi].fn)
        return 0;
    s_hcnt[5]++;
    ok = s_hooks[hi].fn(c, s_hooks[hi].user);
    if (ok)
        g_jit_stats.hooks++;
    else if (s_hooks[hi].eip - c->kernel_base < c->kernel_size)
        s_kdecline = s_hooks[hi].eip;   /* jit_run: take the kernel path this time */
    return (uint32_t)(ok != 0);
}
/* the page table follows JitShared: RPT = &hash + HASH_BYTES */
#define HASH_BYTES 0x80000

typedef struct Block { uint32_t start, end, code; } Block;
#define MAX_BLOCKS 65536
static Block *s_blocks;
static uint32_t s_nblocks;
/* JIT_OPT_PROF: entries per block index (bumped by the block itself, racy:
 * a profile, not a count), its ops, and the totals by eip across flushes. */
static uint32_t s_prof_cnt[MAX_BLOCKS];
static uint16_t s_prof_ops[MAX_BLOCKS];
static uint32_t s_prof_eip[MAX_BLOCKS], s_prof_end[MAX_BLOCKS];   /* kept: invalidation clears s_blocks */
/* RECOMP_JIT_PTIME=1 (with RECOMP_JIT_PROF): each block entry reads the
 * timebase and charges the ticks since the previous entry to the previous
 * block (its own code, then the stubs, helpers and dispatcher it led to); a
 * gap of PT_CAP ticks or more (a thread switch, a long C call) is counted, not
 * charged. s_ptstate[0] the last timebase, s_ptstate[1] the last block's tick words. */
int jit_ptime;
#define PT_CAP 2000
static uint32_t s_ptl[MAX_BLOCKS][2];    /* per block: ticks charged, long gaps */
static uint16_t s_prof_hot[MAX_BLOCKS];
static uint32_t s_pt_dummy[2];
static uint32_t s_ptstate[2] = { 0, 0 };
#define PROF_H 32768
static struct { uint32_t eip, end, hot, ops; uint64_t ins, ent, tick, nlong; } s_prof_h[PROF_H];
static void prof_fold(void)
{
    uint32_t i;
    for (i = 0; i < s_nblocks; i++) {
        uint32_t n = s_prof_cnt[i], h, k, tk = s_ptl[i][0], nl = s_ptl[i][1];
        if (!n && !tk) continue;
        s_prof_cnt[i] = 0;
        s_ptl[i][0] = s_ptl[i][1] = 0;
        h = (s_prof_eip[i] * 2654435761u) >> 17;
        for (k = 0; k < PROF_H; k++, h = (h + 1) & (PROF_H - 1))
            if (s_prof_h[h].eip == s_prof_eip[i] || !s_prof_h[h].ent) break;
        if (k == PROF_H) continue;
        s_prof_h[h].eip = s_prof_eip[i];
        s_prof_h[h].end = s_prof_end[i];
        s_prof_h[h].ent += n;
        s_prof_h[h].ins += (uint64_t)n * s_prof_ops[i];
        s_prof_h[h].tick += tk;
        s_prof_h[h].nlong += nl;
        s_prof_h[h].hot = s_prof_hot[i];
        s_prof_h[h].ops = s_prof_ops[i];
    }
}
/* Every block by its start, open addressing (block index + 1, 0 empty): the
 * dispatch table holds one block per low 16 bits of eip, and two hot blocks
 * sharing a slot found their translations here rather than being made again
 * and again until the pool filled (one title's menu: a flush every few
 * seconds). A block made dead (SMC) keeps its entry; start 0 matches none. */
#define IDX_SIZE (MAX_BLOCKS * 2)
static uint32_t *s_idx;
static int idx_find(uint32_t eip)
{
    uint32_t h = (eip * 2654435761u) & (IDX_SIZE - 1);
    for (;;) {
        uint32_t v = s_idx[h];
        if (!v) return -1;
        if (s_blocks[v - 1].start == eip) return (int)(v - 1);
        h = (h + 1) & (IDX_SIZE - 1);
    }
}
static void idx_add(uint32_t eip, uint32_t block)
{
    uint32_t h = (eip * 2654435761u) & (IDX_SIZE - 1);
    while (s_idx[h]) h = (h + 1) & (IDX_SIZE - 1);
    s_idx[h] = block + 1;
}

/* Block chaining: a direct exit's branch to the dispatcher, patched to jump
 * straight into its target's block (whose first act is the budget check, as
 * from the dispatcher). Links are chained by target eip, so a new block finds
 * the exits waiting for it and a dead one (SMC) the exits to unhook. */
/* An exit's site is its first instruction (the eip load before its branch
 * to the dispatcher: patched, a chained exit is one branch); orig is that
 * word, put back when the target dies. A call's site is its bl (orig 0). */
typedef struct Link { uint32_t *site; uint32_t eip; int32_t to; uint32_t next, orig; } Link;
#define MAX_LINKS (MAX_BLOCKS * 3)
#define LINK_HEADS 65536
static Link *s_links;
static uint32_t s_nlinks, *s_link_head;     /* head: link index + 1, 0 none */
static uint32_t link_hash(uint32_t eip) { return (eip * 2654435761u) >> 16; }
static void flush_code(void *p, size_t n);
static uint32_t *s_next;
static void link_patch(Link *l, const uint32_t *to)
{
    uint32_t lk = *l->site & 1u;        /* keep LK bit for bl (K_CALL) */
    if (l->orig) {
        *l->site = to == s_next ? l->orig : 18u << 26 | ((uint32_t)((to - l->site) * 4) & 0x3FFFFFCu);
        flush_code(l->site, 4);
        return;
    }
    *l->site = 18u << 26 | ((uint32_t)((to - l->site) * 4) & 0x3FFFFFCu) | lk;
    flush_code(l->site, 4);
}

static JitShared *s_sh;
static uint32_t *s_pool, *s_pool_end, *s_code0, *s_cur;
#define CHUNK_HOT   2048        /* 8 KB hot code arena per 24 KB chunk */
#define CHUNK_COLD  4096        /* 16 KB cold stub arena (max bc dist 24 KB < 32 KB) */
#define CHUNK_WORDS (CHUNK_HOT + CHUNK_COLD)
static uint32_t *s_chunk, *s_hot_cur, *s_hot_end, *s_cold_cur, *s_cold_end;
static uint32_t *s_entry_fn, *s_dispatch, *s_exit, *s_miss, *s_mmx_top0, *s_spill, *s_unspill, *s_hook, *s_hook_x87;
static uint32_t *s_dbl_to_fv, *s_fv_to_dbl;
static uint32_t *s_next;         /* (declared above) where blocks go next: s_dispatch, or s_miss when debugging */
static int s_debug;
/* RECOMP_JIT_NO=ras,peek,hoist,rep: turn off one optimization each, to bisect */
static int s_no_ras, s_no_peek, s_no_hoist, s_no_rep, s_no_cfinl;
static int s_no_crf;       /* RECOMP_JIT_NO=crf: hoist one base into cr1 only, as before */

enum { EXIT_MISS = 1, EXIT_INTERP, EXIT_BUDGET, EXIT_FAULT };

static void flush_code(void *p, size_t n)
{
#if PPC64
    xsdk_code_flush(p, n);
    __asm__ volatile("isync" : : : "memory");
#else
    __builtin___clear_cache((char *)p, (char *)p + n);
#endif
}

/* ── PowerPC encoding ──────────────────────────────────────── */

typedef struct Em Em;
#define E(w) (*em->p++ = (uint32_t)(w))
static uint32_t D_(unsigned op, unsigned rt, unsigned ra, int imm)
{
    return op << 26 | rt << 21 | ra << 16 | ((uint32_t)imm & 0xFFFF);
}
static uint32_t X_(unsigned rt, unsigned ra, unsigned rb, unsigned xo)
{
    return 31u << 26 | rt << 21 | ra << 16 | rb << 11 | xo << 1;
}

/* What the translator knows of the x87 stack in registers (see x87_flush):
 * how far it has turned in this block, the slots known full or empty, and
 * whether the control word was checked. */
struct XC {
    uint8_t rot, full, empty, fcw;
    uint8_t sgl;            /* slots known to hold a single (so not a NaN) */
    uint8_t mmx;            /* x87_mmx(0) already ensured TOP==0, full==0xFF, sgl==0 */
    uint8_t mm_live;        /* bit d: v12+d holds live mm[d] (only when s_gen_fv == 0) */
    uint8_t mm_dirty;       /* bit d: v12+d was modified and must flush to c->mm[d] */
    uint32_t xb_clr, xb_set;/* pending lazy updates to XBITS (r15): (r15 & ~clr) | set */
};
struct Stub {
    uint32_t *br, *back;
    uint32_t eip;
    uint8_t store, sz, ra, rv, k, n;   /* n words (mem_n), else 1 */
    uint8_t vec;            /* 16 bytes to or from VMX register rv (mem_vec); 2 = aligned RAM fast path */
    uint8_t ram;            /* a load tried as guest RAM first: the page table comes next */
    uint8_t cr1;            /* 0, else the CR field (1-4) whose GT holds this base's hoisted check */
    struct XC xc;           /* the x87 state at the instruction's start, for the fault path */
};
#define MAX_STUBS 256
#define OP_STUBS 40         /* the most stubs one op takes, with room to spare */
struct Em {
    uint32_t *p;
    int kind, ksz;              /* what r16-r19 hold, as the translator knows it */
    int n, k;                   /* instructions in the block, done before this one */
    uint32_t eip;               /* this instruction */
    struct XC xc, xsnap;        /* the x87 cache now, and at this instruction's start */
    uint8_t xsingle;            /* the block is for x87 precision single (else double / extended) */
    uint8_t fv;                 /* hybrid mode: this block keeps x87 in VMX (v12-v19) */
    uint8_t fv_checked;         /* hybrid mode: runtime x87 mode guard already emitted in this block */
    uint8_t esp_ok, esp_al4_ok; /* ESP verified in writable guest RAM [wr_lo+64KB, 64MB-192KB) */
    uint8_t ebp_ok, ebp_al4_ok; /* EBP verified in writable guest RAM [wr_lo+64KB, 64MB-192KB) */
    int32_t esp_delta;          /* cumulative ESP shift since esp_ok was verified */
    int cur_base;               /* base GPR of current simple [base+disp] op, or -1 */
    int32_t cur_disp;           /* displacement of current simple [base+disp] op */
    int cur_ear;                /* EA register for cur_op */
    /* hoisted base checks: CR field j+1's GT is clear when GPR cr_reg[j] is
     * in RAM (cr1 dies at a C call; cr2-cr4 are callee-saved), else -1 */
    int8_t cr_reg[4];
    uint8_t cr_wr[4];           /* the check used the writable range (>= s_ram_wr_lo+1) */
    uint8_t cr_al4[4];          /* the check also verified 4-byte alignment */
    uint8_t fs;                 /* f0-f3 known to hold a single, within an x87 instruction */
    int8_t fsrc[4];             /* the stack slot f0-f3 were read from (x87_get), else -1 */
    uint8_t pre[48];            /* x87_preload: the FPR holding op k's memory operand, 0 none (MAX_OPS) */
    struct Stub st[MAX_STUBS];
    int xst;                    /* stub words beyond 40 apiece (mem_n) */
    int nst;
    struct Bail { uint32_t *br, *back; uint32_t eip; uint8_t k, bo, bi, zero_ok; struct XC xc; } bl[MAX_STUBS];
    int nbl;
    /* this block's direct exits (go): the branch to the dispatcher, its eip */
    uint32_t *ex_site[16];
    uint8_t ex_lim[16];         /* the site is the eip load (go), not a bl */
    uint32_t ex_eip[16];
    int nex;
    /* intra-block guest-memory load/store forwarding cache (32-bit simple [base+disp]) */
    struct { uint8_t valid, base; uint32_t disp; unsigned age; } gmc[2]; /* T6 (r9), T7 (r10) */
#define FMC_N 7
#define FMC0 4
    struct { uint8_t valid, base; uint32_t disp; unsigned age; } fmc[FMC_N]; /* v4-v10 (X87_VMX) */
    struct { uint8_t valid, base; uint32_t disp; unsigned age; } fpr_mc[4]; /* f10-f13 (!X87_VMX m32) */
    unsigned mc_tick;
};

#define addi(rt, ra, i) E(D_(14, rt, ra, i))
#define addis(rt, ra, i) E(D_(15, rt, ra, i))
#define li(rt, i) addi(rt, 0, i)
#define lis(rt, i) addis(rt, 0, i)
#define ori(ra, rs, i) E(D_(24, rs, ra, i))
#define andi_(ra, rs, i) E(D_(28, rs, ra, i))
#define xori_(ra, rs, i) E(D_(26, rs, ra, i))
#define lwz(rt, d, ra) E(D_(32, rt, ra, d))
#define stw(rs, d, ra) E(D_(36, rs, ra, d))
#define lbz(rt, d, ra) E(D_(34, rt, ra, d))
#define stb(rs, d, ra) E(D_(38, rs, ra, d))
#define stwu(rs, d, ra) E(D_(37, rs, ra, d))
#define std_(rs, d, ra) E(D_(62, rs, ra, (d) & ~3))
#define ld_(rt, d, ra) E(D_(58, rt, ra, (d) & ~3))
#define cmpwi(ra, i) E(D_(11, 0, ra, i))
#define cmplwi(ra, i) E(D_(10, 0, ra, i))
#define cmplwi_cr(cr, ra, i) E(D_(10, (cr) << 2, ra, i))
#define cmpwi_cr(cr, ra, i) E(D_(11, (cr) << 2, ra, i))
#define cmpw(ra, rb) E(X_(0, ra, rb, 0))
#define cmplw(ra, rb) E(X_(0, ra, rb, 32))
#define add(rt, ra, rb) E(X_(rt, ra, rb, 266))
#define subf(rt, ra, rb) E(X_(rt, ra, rb, 40))      /* rt = rb - ra */
#define neg(rt, ra) E(X_(rt, ra, 0, 104))
#define and_(ra, rs, rb) E(X_(rs, ra, rb, 28))
#define or_(ra, rs, rb) E(X_(rs, ra, rb, 444))
#define xor_(ra, rs, rb) E(X_(rs, ra, rb, 316))
#define nor_(ra, rs, rb) E(X_(rs, ra, rb, 124))
#define srawi(ra, rs, sh) E(X_(rs, ra, sh, 824))
#define extsb(ra, rs) E(X_(rs, ra, 0, 954))
#define extsh(ra, rs) E(X_(rs, ra, 0, 922))
#define mullw(rt, ra, rb) E(X_(rt, ra, rb, 235))
#define mulhw(rt, ra, rb) E(X_(rt, ra, rb, 75))
#define mulhwu(rt, ra, rb) E(X_(rt, ra, rb, 11))
#define lwzx(rt, ra, rb) E(X_(rt, ra, rb, 23))
#define lwbrx(rt, ra, rb) E(X_(rt, ra, rb, 534))
#define lhbrx(rt, ra, rb) E(X_(rt, ra, rb, 790))
#define stwbrx(rs, ra, rb) E(X_(rs, ra, rb, 662))
#define sthbrx(rs, ra, rb) E(X_(rs, ra, rb, 918))
#define stbx(rs, ra, rb) E(X_(rs, ra, rb, 215))
#define rlwinm(ra, rs, sh, mb, me) E(21u << 26 | (rs) << 21 | (ra) << 16 | (sh) << 11 | (mb) << 6 | (me) << 1)
#define rlwinm_(ra, rs, sh, mb, me) E(21u << 26 | (rs) << 21 | (ra) << 16 | (sh) << 11 | (mb) << 6 | (me) << 1 | 1u)
#define lbzx(rt, ra, rb) E(X_(rt, ra, rb, 87))
#define stwx(rs, ra, rb) E(X_(rs, ra, rb, 151))
#define rlwimi(ra, rs, sh, mb, me) E(20u << 26 | (rs) << 21 | (ra) << 16 | (sh) << 11 | (mb) << 6 | (me) << 1)
#define mr(ra, rs) do { int _ra_ = (ra), _rs_ = (rs); if (_ra_ != _rs_) or_(_ra_, _rs_, _rs_); } while (0)
#define clr32(r) do { if (PPC64) rlwinm(r, r, 0, 0, 31); } while (0)
#define slw(ra, rs, rb) E(X_(rs, ra, rb, 24))
#define srw(ra, rs, rb) E(X_(rs, ra, rb, 536))
#define sraw(ra, rs, rb) E(X_(rs, ra, rb, 792))
#define andc(ra, rs, rb) E(X_(rs, ra, rb, 60))
#define divw(rt, ra, rb) E(X_(rt, ra, rb, 491))
#define divwu(rt, ra, rb) E(X_(rt, ra, rb, 459))
#define cntlzw(ra, rs) E(X_(rs, ra, 0, 26))
#define subfic(rt, ra, i) E(D_(8, rt, ra, i))
#define subfe(rt, ra, rb) E(X_(rt, ra, rb, 136))   /* rt = rb - ra - !CA */
#define subfc(rt, ra, rb) E(X_(rt, ra, rb, 8))     /* rt = rb - ra, CA = no borrow */
#define xoris(ra, rs, i) E(D_(27, rs, ra, i))
#define lfd(ft, d, ra) E(D_(50, ft, ra, d))
#define fsub(t, a, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(a) << 16 | (unsigned)(b) << 11 | 20u << 1)
#define frsp(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 12u << 1)
#define lhz(rt, d, ra) E(D_(40, rt, ra, d))
#define sth(rs, d, ra) E(D_(44, rs, ra, d))
#define lfdx(ft, ra, rb) E(X_(ft, ra, rb, 599))
#define stfdx(fs, ra, rb) E(X_(fs, ra, rb, 727))
#define FD_(xo, t, a, b, c) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(a) << 16 | (unsigned)(b) << 11 | (unsigned)(c) << 6 | (xo) << 1)
#define fadd(t, a, b) FD_(21u, t, a, b, 0)
#define fmul(t, a, c) FD_(25u, t, a, 0, c)
#define fdiv(t, a, b) FD_(18u, t, a, b, 0)
#define fneg(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 40u << 1)
#define fmr(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 72u << 1)
/* VMX */
#define VX_(xo, d, a, b) E(4u << 26 | (unsigned)(d) << 21 | (unsigned)(a) << 16 | (unsigned)(b) << 11 | (unsigned)(xo))
#define VA_(xo, d, a, b, c) E(4u << 26 | (unsigned)(d) << 21 | (unsigned)(a) << 16 | (unsigned)(b) << 11 | (unsigned)(c) << 6 | (unsigned)(xo))
#define vaddfp(d, a, b) VX_(10, d, a, b)
#define vsubfp(d, a, b) VX_(74, d, a, b)
#define vmaddfp(d, a, c, b) VA_(46, d, a, b, c)    /* d = a * c + b */
#define vnmsubfp(d, a, c, b) VA_(47, d, a, b, c)   /* d = -(a * c - b) = b - a * c */
#define vperm(d, a, b, c) VA_(43, d, a, b, c)
#define vsel(d, a, b, c) VA_(42, d, a, b, c)       /* (a & ~c) | (b & c) */
#define vand(d, a, b) VX_(1028, d, a, b)
#define vandc(d, a, b) VX_(1092, d, a, b)          /* a & ~b */
#define vor(d, a, b) VX_(1156, d, a, b)
#define vxor(d, a, b) VX_(1220, d, a, b)
#define vnor(d, a, b) VX_(1284, d, a, b)
#define vmrghw(d, a, b) VX_(140, d, a, b)
#define vmrglw(d, a, b) VX_(396, d, a, b)
#define vcmpequw(d, a, b) VX_(134, d, a, b)
#define vcmpequw_(d, a, b) VX_(134 | 1024, d, a, b)  /* CR6: bit 24 all true */
#define vcmpgtuw(d, a, b) VX_(646, d, a, b)
#define vcmpeqfp(d, a, b) VX_(198, d, a, b)
#define vcmpeqfp_(d, a, b) VX_(198 | 1024, d, a, b)  /* CR6: bit 24 all true (no NaN lane) */
#define vcmpgtfp(d, a, b) VX_(710, d, a, b)
#define vcmpgtfp_(d, a, b) VX_(710 | 1024, d, a, b)  /* CR6: bit 24 all true */
#define vslw(d, a, b) VX_(388, d, a, b)
#define vsrw(d, a, b) VX_(644, d, a, b)
#define vsraw(d, a, b) VX_(900, d, a, b)
#define vslh(d, a, b) VX_(324, d, a, b)
#define vsrh(d, a, b) VX_(580, d, a, b)
#define vsrah(d, a, b) VX_(836, d, a, b)
#define vsl(d, a, b) VX_(452, d, a, b)
#define vsr(d, a, b) VX_(708, d, a, b)
#define vaddubm(d, a, b) VX_(0, d, a, b)
#define vadduhm(d, a, b) VX_(64, d, a, b)
#define vadduwm(d, a, b) VX_(128, d, a, b)
#define vsububm(d, a, b) VX_(1024, d, a, b)
#define vsubuhm(d, a, b) VX_(1088, d, a, b)
#define vsubuwm(d, a, b) VX_(1152, d, a, b)
#define vaddsbs(d, a, b) VX_(768, d, a, b)
#define vaddshs(d, a, b) VX_(832, d, a, b)
#define vaddubs(d, a, b) VX_(512, d, a, b)
#define vadduhs(d, a, b) VX_(576, d, a, b)
#define vsubsbs(d, a, b) VX_(1792, d, a, b)
#define vsubshs(d, a, b) VX_(1856, d, a, b)
#define vsububs(d, a, b) VX_(1536, d, a, b)
#define vsubuhs(d, a, b) VX_(1600, d, a, b)
#define vcmpequb(d, a, b) VX_(6, d, a, b)
#define vcmpequh(d, a, b) VX_(70, d, a, b)
#define vcmpgtsb(d, a, b) VX_(774, d, a, b)
#define vcmpgtsh(d, a, b) VX_(838, d, a, b)
#define vcmpgtsw(d, a, b) VX_(902, d, a, b)
#define vminub(d, a, b) VX_(514, d, a, b)
#define vmaxub(d, a, b) VX_(2, d, a, b)
#define vminsh(d, a, b) VX_(834, d, a, b)
#define vmaxsh(d, a, b) VX_(322, d, a, b)
#define vavgub(d, a, b) VX_(1026, d, a, b)
#define vavguh(d, a, b) VX_(1090, d, a, b)
#define vmulesh(d, a, b) VX_(840, d, a, b)
#define vmulosh(d, a, b) VX_(328, d, a, b)
#define vmuleuh(d, a, b) VX_(584, d, a, b)
#define vmulouh(d, a, b) VX_(72, d, a, b)
#define vpkshss(d, a, b) VX_(398, d, a, b)
#define vpkshus(d, a, b) VX_(270, d, a, b)
#define vpkswss(d, a, b) VX_(462, d, a, b)
#define vsldoi(d, a, b, sh) VA_(44, d, a, b, (unsigned)(sh) & 15)
#define vspltw(d, b, u) VX_(652, d, u, b)
#define vspltisw(d, i) VX_(908, d, (unsigned)(i) & 31, 0)
#define vspltish(d, i) VX_(844, d, (unsigned)(i) & 31, 0)
#define vspltisb(d, i) VX_(780, d, (unsigned)(i) & 31, 0)
#define VMM(i) (12 + (i))       /* block-local MMX registers in v12-v19 when !X87_VMX */
#define vrefp(d, b) VX_(266, d, 0, b)
#define vrfin(d, b) VX_(522, d, 0, b)
#define vcfsx(d, b, u) VX_(842, d, u, b)
#define vctsxs(d, b, u) VX_(970, d, u, b)
#define lvx(vd, ra, rb) E(X_(vd, ra, rb, 103))
#define stvx(vs, ra, rb) E(X_(vs, ra, rb, 231))
#define lvewx(vd, ra, rb) E(X_(vd, ra, rb, 71))
#define stvewx(vs, ra, rb) E(X_(vs, ra, rb, 199))
#define lvsl(vd, ra, rb) E(X_(vd, ra, rb, 6))
#define XVF 12                  /* x87 stack in v12-v19 when X87_VMX (splatted singles) */
#define VXR(i) (20 + (i))       /* xmm i lives in v20+i inside JIT code */
#define VSWAP 28
#define VABS 29         /* 0x7FFFFFFF in every word */
#define VINF 30         /* 0x7F800000 (normal mode) / -0.0f (FAST_FP) */
#define VTHR 31         /* 0x20000000 (normal mode) / byte 3 splat (FAST_FP) */
#define VNEG0 30        /* -0.0f in FAST_FP */
#define V3 31           /* {3,3,...,3} in FAST_FP */
#define fabs_(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 264u << 1)
#define mfcr(rt) E(0x7C000026u | (unsigned)(rt) << 21)
#define mtcrf(fxm, rs) E(0x7C000120u | (unsigned)(rs) << 21 | (unsigned)(fxm) << 12)
#define lfs(ft, d, ra) E(D_(48, ft, ra, d))
#define stfs(fs, d, ra) E(D_(52, fs, ra, d))
#define stfd(fs, d, ra) E(D_(54, fs, ra, d))
#define FA_(xo, t, a, b, c) E(59u << 26 | (unsigned)(t) << 21 | (unsigned)(a) << 16 | (unsigned)(b) << 11 | (unsigned)(c) << 6 | (xo) << 1)
#define fadds(t, a, b) FA_(21u, t, a, b, 0)
#define fsubs(t, a, b) FA_(20u, t, a, b, 0)
#define fmuls(t, a, c) FA_(25u, t, a, 0, c)
#define fdivs(t, a, b) FA_(18u, t, a, b, 0)
#define fcmpu0(a, b) E(63u << 26 | (unsigned)(a) << 16 | (unsigned)(b) << 11)
#define fcmpu_cr(cr, a, b) E(63u << 26 | (unsigned)(cr) << 23 | (unsigned)(a) << 16 | (unsigned)(b) << 11)
#define XL_(bt, ba, bb, xo) E(19u << 26 | (unsigned)(bt) << 21 | (unsigned)(ba) << 16 | (unsigned)(bb) << 11 | (unsigned)(xo) << 1)
#define crorc(bt, ba, bb) XL_(bt, ba, bb, 417)     /* bt = ba | ~bb */
#define crandc(bt, ba, bb) XL_(bt, ba, bb, 129)    /* bt = ba & ~bb */
#define cror(bt, ba, bb) XL_(bt, ba, bb, 449)
#define crnor(bt, ba, bb) XL_(bt, ba, bb, 33)
#define oris(ra, rs, i) E(D_(25, rs, ra, i))
#define andis_(ra, rs, i) E(D_(29, rs, ra, i))
#define fctiw(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 14u << 1)
#define fctiwz(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 15u << 1)
#define fcfid(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 846u << 1)
#define fsqrt(t, b) E(63u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 22u << 1)
#define fsqrts(t, b) E(59u << 26 | (unsigned)(t) << 21 | (unsigned)(b) << 11 | 22u << 1)
#define mflr(rt) E(0x7C0802A6u | (unsigned)(rt) << 21)
#define mtlr(rs) E(0x7C0803A6u | (unsigned)(rs) << 21)
#define mfctr(rt) E(0x7C0902A6u | (unsigned)(rt) << 21)
#define mtctr(rs) E(0x7C0903A6u | (unsigned)(rs) << 21)
#define bctr() E(0x4E800420u)
#define bctrl() E(0x4E800421u)
#define blr() E(0x4E800020u)
#define beqlr() E(0x4D820020u)

/* branch condition: BO 12 = if the CR bit is set, 4 = if clear; bits of cr0 */
enum { BO_T = 12, BO_F = 4, CR_LT = 0, CR_GT = 1, CR_EQ = 2 };

static void b_to(Em *em, const uint32_t *t)
{
    uint32_t w = 18u << 26 | ((uint32_t)((t - em->p) * 4) & 0x3FFFFFCu);
    E(w);
}
static void bl_to(Em *em, const uint32_t *t)
{
    uint32_t w = 18u << 26 | ((uint32_t)((t - em->p) * 4) & 0x3FFFFFCu) | 1u;
    E(w);
}
static void patch_bc(uint32_t *at, int bo, int bi, const uint32_t *t)
{
    *at = 16u << 26 | (uint32_t)bo << 21 | (uint32_t)bi << 16 | ((uint32_t)((t - at) * 4) & 0xFFFCu);
}
static void patch_b(uint32_t *at, const uint32_t *t)
{
    *at = 18u << 26 | ((uint32_t)((t - at) * 4) & 0x3FFFFFCu);
}
/* bc over the next instruction */
static void bc_skip1(Em *em, int bo, int bi) { E(16u << 26 | (uint32_t)bo << 21 | (uint32_t)bi << 16 | 8u); }

static void limm(Em *em, int rt, uint32_t v)
{
    if ((int32_t)v == (int16_t)v) {
        li(rt, (int)v);
    } else {
        lis(rt, (int)(v >> 16));
        if (v & 0xFFFF)
            ori(rt, rt, (int)(v & 0xFFFF));
    }
}

static void addimm(Em *em, int rt, int ra, uint32_t d)
{
    int16_t lo = (int16_t)d;
    uint32_t hi = (d - (uint32_t)(int32_t)lo) >> 16;
    if (hi) {
        addis(rt, ra, (int)hi);
        if (lo) addi(rt, rt, lo);
    } else if (lo) {
        addi(rt, ra, lo);
    } else {
        mr(rt, ra);
    }
}

/* ── Registers ─────────────────────────────────────────────── */

#define RG(i) (20 + (i))
enum { LK = 16, LA = 17, LB = 18, LR = 19, RBUD = 29, RPT = 30, RC = 31, RRAM = 28 };
enum { T0 = 3, T1, T2, T3, T4, T5, T6, T7 };
#define EAX RG(0)
#define EDX RG(2)
#define ESP RG(4)
#define EBP RG(5)

#define FRAME 1040
#define VSPILL 640     /* v4-v10 (112 B) + v12-v19 (128 B) spilled across C helper calls */
#define VSPILL_XVF (VSPILL + 16 * FMC_N) /* 752: v12-v19 (128 B) -> ends at 880 */
#define RAS_SP 880     /* 4 B: r1 offset of the word the "LR was clobbered" paths zero (RAS_DUMMY) */
#define RAS_BASE 896   /* 16 * 8 B: {guest return eip, host return site} by the guest ESP -> 1024 */
#define RAS_DUMMY 1024 /* 8 B */
#define CRSAVE 1032    /* 4 B: the caller's CR (cr2-cr4 hold hoisted range checks) */
#define F2SAVE 608     /* f22-f24: the x87 range check's constants */
#define FSAVE 336      /* f14-f21, the x87 cache */
#define VSAVE 400      /* v20-v31 (16-aligned) */
#define VADDR 592      /* a vector slow path's address */
#define SPILL 128
#define SAVE 176
#define FSCR 160        /* 16 bytes of scratch between the spill and save areas */
#define LRSAVE 320
#define OFF(f) ((int)offsetof(X86, f))

static void spill(Em *em) { bl_to(em, s_spill); }
static void unspill(Em *em) { bl_to(em, s_unspill); }
/* a register's value after spill(): temporaries from the spill area */
static void arg_from(Em *em, int dst, int src)
{
    if (src >= 3 && src <= 10) lwz(dst, SPILL + 4 * (src - 3), 1);
    else mr(dst, src);
}
static void call_helper(Em *em, int off)
{
    em->cr_reg[0] = -1;                         /* C helper clobbers volatile CR1 */
    lwz(12, RAS_SP, 1);
    li(0, 0);
    stwx(0, 1, 12);                             /* bctrl clobbers LR: invalidate RAS top */
    addis(12, RPT, -(HASH_BYTES >> 16));        /* &hash: JitShared's words below it */
    lwz(0, off, 12);
    mtctr(0);
    bctrl();
}

/* zero-extended value of an x86 register; 32-bit ones are used in place */
static int getreg(Em *em, int i, int sz, int t)
{
    if (sz == 4) return RG(i);
    if (sz == 2) { rlwinm(t, RG(i), 0, 16, 31); return t; }
    if (i < 4) { rlwinm(t, RG(i), 0, 24, 31); return t; }
    rlwinm(t, RG(i - 4), 24, 24, 31);
    return t;
}
static void mc_kill_all(Em *em)
{
    int i;
    em->gmc[0].valid = em->gmc[1].valid = 0;
    for (i = 0; i < FMC_N; i++) em->fmc[i].valid = 0;
    em->fpr_mc[0].valid = em->fpr_mc[1].valid = em->fpr_mc[2].valid = em->fpr_mc[3].valid = 0;
}
static void mc_kill_reg(Em *em, int r)
{
    int i;
    for (i = 0; i < 2; i++) if (em->gmc[i].valid && em->gmc[i].base == r) em->gmc[i].valid = 0;
    for (i = 0; i < FMC_N; i++) if (em->fmc[i].valid && em->fmc[i].base == r) em->fmc[i].valid = 0;
    for (i = 0; i < 4; i++) if (em->fpr_mc[i].valid && em->fpr_mc[i].base == r) em->fpr_mc[i].valid = 0;
}
static int mc_gpr_find(Em *em, int base, uint32_t disp)
{
    int i;
    for (i = 0; i < 2; i++)
        if (em->gmc[i].valid && em->gmc[i].base == base && em->gmc[i].disp == disp) {
            em->gmc[i].age = ++em->mc_tick;
            return T6 + i;
        }
    return -1;
}
static void mc_gpr_put(Em *em, int base, uint32_t disp, int vreg)
{
    int i, slot = 0;
    for (i = 0; i < 2; i++)
        if (em->gmc[i].valid && em->gmc[i].base == base && em->gmc[i].disp == disp) { slot = i; goto use; }
    if (!em->gmc[0].valid) slot = 0;
    else if (!em->gmc[1].valid) slot = 1;
    else slot = em->gmc[0].age <= em->gmc[1].age ? 0 : 1;
use:
    mr(T6 + slot, vreg);
    em->gmc[slot].valid = 1;
    em->gmc[slot].base = (uint8_t)base;
    em->gmc[slot].disp = disp;
    em->gmc[slot].age = ++em->mc_tick;
}
static int mc_fv_find(Em *em, int base, uint32_t disp)
{
    int i;
    for (i = 0; i < FMC_N; i++)
        if (em->fmc[i].valid && em->fmc[i].base == base && em->fmc[i].disp == disp) {
            em->fmc[i].age = ++em->mc_tick;
            return FMC0 + i;
        }
    return -1;
}
static void mc_fv_put(Em *em, int base, uint32_t disp, int vreg)
{
    int i, slot = 0;
    for (i = 0; i < FMC_N; i++)
        if (em->fmc[i].valid && em->fmc[i].base == base && em->fmc[i].disp == disp) { slot = i; goto use; }
    for (i = 0; i < FMC_N; i++)
        if (!em->fmc[i].valid) { slot = i; goto use; }
    for (i = 1; i < FMC_N; i++)
        if (em->fmc[i].age < em->fmc[slot].age) slot = i;
use:
    vor(FMC0 + slot, vreg, vreg);
    em->fmc[slot].valid = 1;
    em->fmc[slot].base = (uint8_t)base;
    em->fmc[slot].disp = disp;
    em->fmc[slot].age = ++em->mc_tick;
}
#define FPR_MC0 10
static int mc_fpr_find(Em *em, int base, uint32_t disp)
{
    int i;
    for (i = 0; i < 4; i++)
        if (em->fpr_mc[i].valid && em->fpr_mc[i].base == base && em->fpr_mc[i].disp == disp) {
            em->fpr_mc[i].age = ++em->mc_tick;
            return FPR_MC0 + i;
        }
    return -1;
}
static void mc_fpr_put(Em *em, int base, uint32_t disp, int fr)
{
    int i, slot = 0;
    for (i = 0; i < 4; i++)
        if (em->fpr_mc[i].valid && em->fpr_mc[i].base == base && em->fpr_mc[i].disp == disp) { slot = i; goto use; }
    for (i = 0; i < 4; i++)
        if (!em->fpr_mc[i].valid) { slot = i; goto use; }
    for (i = 1; i < 4; i++)
        if (em->fpr_mc[i].age < em->fpr_mc[slot].age) slot = i;
use:
    fmr(FPR_MC0 + slot, fr);
    em->fpr_mc[slot].valid = 1;
    em->fpr_mc[slot].base = (uint8_t)base;
    em->fpr_mc[slot].disp = disp;
    em->fpr_mc[slot].age = ++em->mc_tick;
}

static void setreg(Em *em, int i, int sz, int v)
{
    if (sz == 4) mr(RG(i), v);
    else if (sz == 2) rlwimi(RG(i), v, 0, 16, 31);
    else if (i < 4) rlwimi(RG(i), v, 0, 24, 31);
    else rlwimi(RG(i - 4), v, 8, 16, 23);
    mc_kill_reg(em, sz == 1 && i >= 4 ? i - 4 : i);
}

/* ── Memory ────────────────────────────────────────────────── */

static int x87_flush_words(const struct XC *x);
static int s_ram_ok;             /* guest 0-64 MB is the one host block at JitShared.ram */
static uint32_t s_ram_wr_lo = 0x0010u; /* in 64 KB units: grows past translated code end */
static int base_hoist_ok(const Em *em, int ra, int sz, int need_al4)
{
    int32_t ed;
    if (!s_ram_ok || em->cur_base < 0 || ra != em->cur_ear)
        return 0;
    if (em->cur_base == 4) {
        if (!em->esp_ok || (need_al4 && !em->esp_al4_ok)) return 0;
        ed = em->esp_delta + em->cur_disp;
    } else if (em->cur_base == 5) {
        if (!em->ebp_ok || (need_al4 && !em->ebp_al4_ok)) return 0;
        ed = em->cur_disp;
    } else {
        return 0;
    }
    if (ed < -4096 || ed > 4096 - sz) return 0;
    if (need_al4 && (ed & 3)) return 0;
    return 1;
}
/* the CR field (1-4) holding a usable hoisted check for this access, else 0 */
static int cr1_hoist_ok(const Em *em, int store, int ra, int sz, int need_al4)
{
    int j;
    if (!s_ram_ok || em->cur_base < 0 || ra != em->cur_ear)
        return 0;
    if (em->cur_disp < -4096 || em->cur_disp > 4096 - sz) return 0;
    if (need_al4 && (em->cur_disp & 3)) return 0;
    for (j = 0; j < 4; j++) {
        if (em->cr_reg[j] != em->cur_base) continue;
        if (store && !em->cr_wr[j]) return 0;
        if (need_al4 && !em->cr_al4[j]) return 0;
        return j + 1;
    }
    return 0;
}
static void mem_op(Em *em, int store, int sz, int rv, int ra)
{
    if (base_hoist_ok(em, ra, sz, 0)) {
        if (PPC64) {
            rlwinm(12, ra, 0, 0, 31);
            if (!store) {
                if (sz == 4) lwbrx(rv, RRAM, 12);
                else if (sz == 2) lhbrx(rv, RRAM, 12);
                else lbzx(rv, RRAM, 12);
            } else {
                if (sz == 4) stwbrx(rv, RRAM, 12);
                else if (sz == 2) sthbrx(rv, RRAM, 12);
                else stbx(rv, RRAM, 12);
            }
        } else {
            if (!store) {
                if (sz == 4) lwbrx(rv, RRAM, ra);
                else if (sz == 2) lhbrx(rv, RRAM, ra);
                else lbzx(rv, RRAM, ra);
            } else {
                if (sz == 4) stwbrx(rv, RRAM, ra);
                else if (sz == 2) sthbrx(rv, RRAM, ra);
                else stbx(rv, RRAM, ra);
            }
        }
        return;
    }
    struct Stub *s = &em->st[em->nst++];
    s->xc = em->xsnap;
    em->xst += x87_flush_words(&s->xc);
    s->ram = 0;
    s->cr1 = 0;
    if (!store && s_ram_ok) {
        if ((s->cr1 = (uint8_t)cr1_hoist_ok(em, 0, ra, sz, 0)) != 0) {
            
        } else {
            /* guest RAM (64 KB to 64 MB, as the interpreter's guest_ptr): straight
             * at RRAM + va; the rest (mirrors, devices, the NULL page) the page
             * table in the stub, then C */
            addis(0, ra, -1);
            rlwinm(12, 0, 16, 16, 31);
            cmplwi(12, 0x03FE);
        }
        s->br = em->p;
        E(0);
        if (PPC64) {
            rlwinm(12, ra, 0, 0, 31);
            if (sz == 4) lwbrx(rv, RRAM, 12);
            else if (sz == 2) lhbrx(rv, RRAM, 12);
            else lbzx(rv, RRAM, 12);
        } else {
            if (sz == 4) lwbrx(rv, RRAM, ra);
            else if (sz == 2) lhbrx(rv, RRAM, ra);
            else lbzx(rv, RRAM, ra);
        }
        s->back = em->p;
        s->ram = 1;
        s->store = 0;
        s->sz = (uint8_t)sz;
        s->ra = (uint8_t)ra;
        s->rv = (uint8_t)rv;
        s->eip = em->eip;
        s->k = (uint8_t)em->k;
        s->n = 1;
        s->vec = 0;
        em->xst += 16;
        return;
    }
    if (store && s_ram_ok && s_ram_wr_lo < 0x03FDu) {
        if ((s->cr1 = (uint8_t)cr1_hoist_ok(em, 1, ra, sz, 0)) != 0) {
            
        } else {
            /* guest stack/heap stores (>= s_ram_wr_lo*64KB and < 64MB-64KB): no
             * translated code lives here, so skip the 4 MB s_pt lookup entirely. */
            addis(0, ra, -(int)s_ram_wr_lo);
            rlwinm(12, 0, 16, 16, 31);
            cmplwi(12, (int)(0x03FDu - s_ram_wr_lo));
        }
        s->br = em->p;
        E(0);
        if (PPC64) {
            rlwinm(12, ra, 0, 0, 31);
            if (sz == 4) stwbrx(rv, RRAM, 12);
            else if (sz == 2) sthbrx(rv, RRAM, 12);
            else stbx(rv, RRAM, 12);
        } else {
            if (sz == 4) stwbrx(rv, RRAM, ra);
            else if (sz == 2) sthbrx(rv, RRAM, ra);
            else stbx(rv, RRAM, ra);
        }
        s->back = em->p;
        s->ram = 1;
        s->store = 1;
        s->sz = (uint8_t)sz;
        s->ra = (uint8_t)ra;
        s->rv = (uint8_t)rv;
        s->eip = em->eip;
        s->k = (uint8_t)em->k;
        s->n = 1;
        s->vec = 0;
        em->xst += 16;
        return;
    }
    rlwinm(12, ra, 22, 10, 29);
    lwzx(11, RPT, 12);
    andi_(0, 11, store ? 3 : 1);
    s->br = em->p;
    E(0);
    if (!store)
        rlwinm(11, 11, 0, 0, 29);   /* a load may see PT_CODE: not part of the offset */
    add(12, 11, ra);
    clr32(12);
    if (!store) {
        if (sz == 4) lwbrx(rv, 0, 12);
        else if (sz == 2) lhbrx(rv, 0, 12);
        else lbz(rv, 0, 12);
    } else {
        if (sz == 4) stwbrx(rv, 0, 12);
        else if (sz == 2) sthbrx(rv, 0, 12);
        else stb(rv, 0, 12);
    }
    s->back = em->p;
    s->store = (uint8_t)store;
    s->sz = (uint8_t)sz;
    s->ra = (uint8_t)ra;
    s->rv = (uint8_t)rv;
    s->eip = em->eip;
    s->k = (uint8_t)em->k;
    s->n = 1;
    s->vec = 0;
}
#define load(sz, rd, ra) mem_op(em, 0, sz, rd, ra)
#define store(sz, rv, ra) mem_op(em, 1, sz, rv, ra)

/* n little-endian words at [ra] into (or from) temporaries rv..rv+n-1: one
 * page check for the lot. A run that crosses into the next page takes the
 * slow path, which goes a word at a time. */
static void mem_n(Em *em, int store, int n, int rv, int ra)
{
    struct Stub *s = &em->st[em->nst++];
    s->xc = em->xsnap;
    s->cr1 = 0;
    em->xst += x87_flush_words(&s->xc);
    int k;
    rlwinm(12, ra, 22, 10, 29);
    lwzx(11, RPT, 12);
    addi(0, ra, 4 * n - 1);
    xor_(0, 0, ra);
    rlwinm(0, 0, 22, 29, 29);       /* the last byte on another page: bit 2 (entries keep it clear) */
    or_(0, 0, 11);
    andi_(0, 0, (store ? 3 : 1) | 4);
    s->br = em->p;
    E(0);
    if (!store)
        rlwinm(11, 11, 0, 0, 29);
    add(12, 11, ra);
    clr32(12);
    for (k = 0; k < n; k++) {
        if (k) addi(12, 12, 4);
        if (store) stwbrx(rv + k, 0, 12);
        else lwbrx(rv + k, 0, 12);
    }
    s->back = em->p;
    s->store = (uint8_t)store;
    s->sz = 4;
    s->ra = (uint8_t)ra;
    s->rv = (uint8_t)rv;
    s->eip = em->eip;
    s->k = (uint8_t)em->k;
    s->n = (uint8_t)n;
    s->vec = 0;
    s->ram = 0;
    em->xst += 12 * n;
}

static void x87_stub_flush(Em *em, const struct XC *x);
static void x87_mmx(Em *em, int emms);
static void x87_flush(Em *em, const struct XC *x);
static void mm_spill_mask(Em *em, uint8_t mask);
static void mm_unspill_mask(Em *em, uint8_t mask);
static void mm_flush_mask(Em *em, uint8_t mask, int from_spill);
static void mm_flush(Em *em, int clear_live);

static void emit_stubs(Em *em)
{
    int i;
    for (i = 0; i < em->nst; i++) {
        struct Stub *s = &em->st[i];
        uint32_t *fault_br;
        patch_bc(s->br, s->ram ? BO_T : BO_F, s->ram ? 4 * s->cr1 + CR_GT : CR_EQ, em->p);
        if (s->vec == 3) {          /* 4-byte splatted VMX load (X87_VMX) */
            if (s->ram) {
                uint32_t *slow;
                rlwinm(12, s->ra, 22, 10, 29);
                lwzx(11, RPT, 12);
                rlwinm(0, 11, 0, 31, 31);        /* PT_SLOW */
                rlwinm(12, s->ra, 0, 30, 31);    /* 4-byte align */
                or_(0, 0, 12);
                cmpwi(0, 0);
                slow = em->p;
                E(0);
                rlwinm(11, 11, 0, 0, 29);
                add(12, 11, s->ra);
                clr32(12);
                lvx(1, 0, 12);
                lvsl(2, 0, 12);
                if (s_gen_ffp > 0) vxor(2, 2, V3);
                else { vspltisb(3, 3); vxor(2, 2, 3); }
                vspltw(2, 2, 0);
                vperm(s->rv, 1, 1, 2);
                b_to(em, s->back);
                patch_bc(slow, BO_F, CR_EQ, em->p);
            }
            spill(em);
            arg_from(em, 4, s->ra);
            li(5, 4);
            mr(3, RC);
            call_helper(em, H_RD);
            stw(3, FSCR, 1);
            lwz(0, OFF(stop), RC);
            cmpwi(0, 0);
            fault_br = em->p;
            E(0);
            unspill(em);
            if (s->cr1 == 1) { li(0, 1); cmplwi_cr(1, 0, 0); }   /* cr2-cr4 survived the call */
            li(11, FSCR);
            lvewx(s->rv, 1, 11);
            vspltw(s->rv, s->rv, 0);
            b_to(em, s->back);
            patch_bc(fault_br, BO_F, CR_EQ, em->p);
            x87_stub_flush(em, &s->xc);
            addi(RBUD, RBUD, em->n - s->k);
            limm(em, 3, s->eip);
            li(4, EXIT_FAULT);
            b_to(em, s_exit);
            continue;
        }
        if (s->vec == 4) {          /* 4-byte splatted VMX store (X87_VMX, guest LE bytes in v0) */
            if (s->ram) {
                uint32_t *slow;
                rlwinm(12, s->ra, 22, 10, 29);
                lwzx(11, RPT, 12);
                or_(0, 11, s->ra);
                andi_(0, 0, 3);
                slow = em->p;
                E(0);
                add(12, 11, s->ra);
                clr32(12);
                stvewx(0, 0, 12);
                b_to(em, s->back);
                patch_bc(slow, BO_F, CR_EQ, em->p);
            }
            li(11, FSCR);
            stvewx(0, 1, 11);
            spill(em);
            arg_from(em, 4, s->ra);
            li(11, FSCR);
            lwbrx(5, 1, 11);
            li(6, 4);
            mr(3, RC);
            call_helper(em, H_WR);
            lwz(0, OFF(stop), RC);
            cmpwi(0, 0);
            fault_br = em->p;
            E(0);
            unspill(em);
            if (s->cr1 == 1) { li(0, 1); cmplwi_cr(1, 0, 0); }   /* cr2-cr4 survived the call */
            b_to(em, s->back);
            patch_bc(fault_br, BO_F, CR_EQ, em->p);
            x87_stub_flush(em, &s->xc);
            addi(RBUD, RBUD, em->n - s->k);
            limm(em, 3, s->eip);
            li(4, EXIT_FAULT);
            b_to(em, s_exit);
            continue;
        }
        if (s->ram && s->vec == 2) {    /* not aligned guest RAM: page table unaligned vector path */
            uint32_t *slow;
            rlwinm(12, s->ra, 22, 10, 29);
            lwzx(11, RPT, 12);
            addi(0, s->ra, 15);
            xor_(0, 0, s->ra);
            rlwinm(0, 0, 22, 29, 29);
            or_(0, 0, 11);
            andi_(0, 0, 1 | 4);
            slow = em->p;
            E(0);
            rlwinm(11, 11, 0, 0, 29);
            add(12, 11, s->ra);
            clr32(12);
            lvx(1, 0, 12);
            addi(11, 12, 15);
            lvx(2, 0, 11);
            lvsl(3, 0, 12);
            vperm(s->rv, 1, 2, 3);
            b_to(em, s->back);
            patch_bc(slow, BO_F, CR_EQ, em->p);
        } else if (s->ram) {        /* not guest RAM (or store below s_ram_wr_lo): the page table */
            uint32_t *slow;
            rlwinm(12, s->ra, 22, 10, 29);
            lwzx(11, RPT, 12);
            andi_(0, 11, s->store ? 3 : 1);
            slow = em->p;
            E(0);
            if (!s->store)
                rlwinm(11, 11, 0, 0, 29);
            add(12, 11, s->ra);
            clr32(12);
            if (!s->store) {
                if (s->sz == 4) lwbrx(s->rv, 0, 12);
                else if (s->sz == 2) lhbrx(s->rv, 0, 12);
                else lbz(s->rv, 0, 12);
            } else {
                if (s->sz == 4) stwbrx(s->rv, 0, 12);
                else if (s->sz == 2) sthbrx(s->rv, 0, 12);
                else stb(s->rv, 0, 12);
            }
            b_to(em, s->back);
            patch_bc(slow, BO_F, CR_EQ, em->p);
        }
        if (s->vec == 5 || s->vec == 6) {   /* 8-byte (5) or 4-byte (6) MMX VMX load into v0 */
            int sz = s->vec == 5 ? 8 : 4, nw = sz / 4, k;
            uint32_t *fb[2];
            if (s->ram) {
                uint32_t *slow;
                rlwinm(12, s->ra, 22, 10, 29);
                lwzx(11, RPT, 12);
                addi(0, s->ra, sz - 1);
                xor_(0, 0, s->ra);
                rlwinm(0, 0, 22, 29, 29);
                or_(0, 0, 11);
                andi_(0, 0, 1 | 4);
                slow = em->p;
                E(0);
                rlwinm(11, 11, 0, 0, 29);
                add(12, 11, s->ra);
                clr32(12);
                lvx(0, 0, 12);
                addi(11, 12, sz - 1);
                lvx(1, 0, 11);
                lvsl(2, 0, 12);
                vperm(0, 0, 1, 2);
                b_to(em, s->back);
                patch_bc(slow, BO_F, CR_EQ, em->p);
            }
            mm_spill_mask(em, s->xc.mm_live);
            spill(em);
            arg_from(em, 4, s->ra);
            stw(4, VADDR, 1);
            for (k = 0; k < nw; k++) {
                lwz(4, VADDR, 1);
                if (k) addi(4, 4, 4 * k);
                li(5, 4);
                mr(3, RC);
                call_helper(em, H_RD);
                li(11, FSCR + 4 * k);
                stwbrx(3, 1, 11);
                lwz(0, OFF(stop), RC);
                cmpwi(0, 0);
                fb[k] = em->p;
                E(0);
            }
            unspill(em);
            mm_unspill_mask(em, s->xc.mm_live);
            li(11, FSCR);
            lvx(0, 1, 11);
            b_to(em, s->back);
            for (k = 0; k < nw; k++) patch_bc(fb[k], BO_F, CR_EQ, em->p);
            mm_flush_mask(em, s->xc.mm_dirty, 1);
            x87_stub_flush(em, &s->xc);
            addi(RBUD, RBUD, em->n - s->k);
            limm(em, 3, s->eip);
            li(4, EXIT_FAULT);
            b_to(em, s_exit);
            continue;
        }
        if (s->vec) {               /* 16 bytes a word at a time, through FSCR as guest (LE) bytes */
            uint32_t *fb[4];
            int k;
            if (s->store) { li(11, FSCR); stvx(s->rv, 1, 11); }
            mm_spill_mask(em, s->xc.mm_live);
            spill(em);
            arg_from(em, 4, s->ra);
            stw(4, VADDR, 1);
            for (k = 0; k < 4; k++) {
                lwz(4, VADDR, 1);
                if (k) addi(4, 4, 4 * k);
                if (s->store) {
                    li(11, FSCR + 4 * k);
                    lwbrx(5, 1, 11);
                    li(6, 4);
                    mr(3, RC);
                    call_helper(em, H_WR);
                } else {
                    li(5, 4);
                    mr(3, RC);
                    call_helper(em, H_RD);
                    li(11, FSCR + 4 * k);
                    stwbrx(3, 1, 11);
                }
                lwz(0, OFF(stop), RC);
                cmpwi(0, 0);
                fb[k] = em->p;
                E(0);
            }
            if (!s->store) { li(11, FSCR); lvx(s->rv, 1, 11); }
            unspill(em);
            mm_unspill_mask(em, s->xc.mm_live);
            b_to(em, s->back);
            for (k = 0; k < 4; k++) patch_bc(fb[k], BO_F, CR_EQ, em->p);
            mm_flush_mask(em, s->xc.mm_dirty, 1);
            x87_stub_flush(em, &s->xc);
            addi(RBUD, RBUD, em->n - s->k);
            limm(em, 3, s->eip);
            li(4, EXIT_FAULT);
            b_to(em, s_exit);
            continue;
        }
        if (s->n > 1) {             /* a word at a time; loads land in the spill area */
            uint32_t *fb[4];
            int k;
            mm_spill_mask(em, s->xc.mm_live);
            spill(em);
            arg_from(em, 4, s->ra);
            stw(4, FSCR, 1);
            for (k = 0; k < s->n; k++) {
                lwz(4, FSCR, 1);
                if (k) addi(4, 4, 4 * k);
                if (s->store) {
                    arg_from(em, 5, s->rv + k);
                    li(6, 4);
                    mr(3, RC);
                    call_helper(em, H_WR);
                } else {
                    li(5, 4);
                    mr(3, RC);
                    call_helper(em, H_RD);
                    stw(3, SPILL + 4 * (s->rv + k - 3), 1);
                }
                lwz(0, OFF(stop), RC);
                cmpwi(0, 0);
                fb[k] = em->p;
                E(0);
            }
            unspill(em);
            mm_unspill_mask(em, s->xc.mm_live);
            b_to(em, s->back);
            for (k = 0; k < s->n; k++) patch_bc(fb[k], BO_F, CR_EQ, em->p);
            mm_flush_mask(em, s->xc.mm_dirty, 1);
            x87_stub_flush(em, &s->xc);
            addi(RBUD, RBUD, em->n - s->k);
            limm(em, 3, s->eip);
            li(4, EXIT_FAULT);
            b_to(em, s_exit);
            continue;
        }
        mm_spill_mask(em, s->xc.mm_live);
        spill(em);
        arg_from(em, 4, s->ra);
        if (s->store) {
            arg_from(em, 5, s->rv);
            li(6, s->sz);
            mr(3, RC);
            call_helper(em, H_WR);
        } else {
            li(5, s->sz);
            mr(3, RC);
            call_helper(em, H_RD);
        }
        mr(11, 3);
        lwz(0, OFF(stop), RC);
        cmpwi(0, 0);
        fault_br = em->p;
        E(0);
        unspill(em);
        mm_unspill_mask(em, s->xc.mm_live);
        if (s->cr1 == 1) { li(0, 1); cmplwi_cr(1, 0, 0); }   /* cr2-cr4 survived the call */
        if (!s->store)
            mr(s->rv, 11);
        b_to(em, s->back);
        patch_bc(fault_br, BO_F, CR_EQ, em->p);
        mm_flush_mask(em, s->xc.mm_dirty, 1);
        x87_stub_flush(em, &s->xc);
        addi(RBUD, RBUD, em->n - s->k);
        limm(em, 3, s->eip);
        li(4, EXIT_FAULT);
        b_to(em, s_exit);
    }
    for (i = 0; i < em->nbl; i++) {
        struct Bail *b = &em->bl[i];
        patch_bc(b->br, b->bo, b->bi, em->p);
        if (b->zero_ok) {           /* a float result of +-0 is fine after all */
            rlwinm(0, T4, 0, 1, 31);
            cmpwi(0, 0);
            patch_bc(em->p, BO_T, CR_EQ, b->back);
            em->p++;
        }
        mm_flush_mask(em, b->xc.mm_dirty, 0);
        x87_flush(em, &b->xc);
        addi(RBUD, RBUD, em->n - b->k);
        limm(em, 3, b->eip);
        li(4, EXIT_INTERP);
        b_to(em, s_exit);
    }
}

/* 16 bytes of guest memory at ra to or from VMX register v, as four
 * little-endian lanes (v's word k = lane k). A load may be unaligned (two
 * lvx and a permute within the page); a store takes the fast path only
 * 16-aligned. Off the page, across it, MMIO, a code page or an unaligned
 * store: the slow path a word at a time. A load writes v only once it has
 * all 16 bytes; a store's v is a scratch register it may byte-swap. */
static void mem_vec(Em *em, int store, int v, int ra, int aligned)
{
    struct Stub *s = &em->st[em->nst++];
    s->xc = em->xsnap;
    s->cr1 = 0;
    em->xst += x87_flush_words(&s->xc) + 20;
    if (!store && aligned && s_ram_ok) {
        addis(0, ra, -1);
        rlwinm(12, 0, 16, 16, 31);
        rlwimi(12, ra, 16, 12, 15);         /* also require ra & 15 == 0 */
        cmplwi(12, 0x03FE);
        s->br = em->p;
        E(0);
        if (PPC64) {
            rlwinm(12, ra, 0, 0, 31);
            lvx(v, RRAM, 12);
        } else {
            lvx(v, RRAM, ra);
        }
        s->back = em->p;
        vperm(v, v, v, VSWAP);
        s->store = 0;
        s->sz = 4;
        s->ra = (uint8_t)ra;
        s->rv = (uint8_t)v;
        s->n = 4;
        s->vec = 2;
        s->ram = 1;
        s->eip = em->eip;
        s->k = (uint8_t)em->k;
        em->xst += 20;
        return;
    }
    if (store) {
        vperm(0, v, v, VSWAP);              /* guest byte order in v0, before the check (the slow path stores v0) */
        v = 0;
    }
    rlwinm(12, ra, 22, 10, 29);
    lwzx(11, RPT, 12);
    if (store) {
        or_(0, 11, ra);
        andi_(0, 0, 15);                    /* flags 0-1 and the alignment */
    } else {
        addi(0, ra, 15);
        xor_(0, 0, ra);
        rlwinm(0, 0, 22, 29, 29);
        or_(0, 0, 11);
        andi_(0, 0, 1 | 4);
    }
    s->br = em->p;
    E(0);
    if (!store)
        rlwinm(11, 11, 0, 0, 29);
    add(12, 11, ra);
    clr32(12);
    if (store) {
        stvx(v, 0, 12);
        s->back = em->p;
    } else {
        lvx(1, 0, 12);
        addi(11, 12, 15);
        lvx(2, 0, 11);
        lvsl(3, 0, 12);
        vperm(v, 1, 2, 3);
        s->back = em->p;
        vperm(v, v, v, VSWAP);
    }
    s->store = (uint8_t)store;
    s->sz = 4;
    s->ra = (uint8_t)ra;
    s->rv = (uint8_t)v;
    s->n = 4;
    s->vec = 1;
    s->ram = 0;
    s->eip = em->eip;
    s->k = (uint8_t)em->k;
}

/* 4 bytes of little-endian guest memory at ra to/from splatted VMX register v (X87_VMX).
 * Zero GPR/FSCR round trip on the fast path (4-byte aligned RAM). */
static void mem_fv(Em *em, int store, int v, int ra)
{
    if (base_hoist_ok(em, ra, 4, 1)) {
        if (!store) {
            if (PPC64) {
                rlwinm(12, ra, 0, 0, 31);
                lvx(1, RRAM, 12);
                lvsl(2, RRAM, 12);
            } else {
                lvx(1, RRAM, ra);
                lvsl(2, RRAM, ra);
            }
            if (s_gen_ffp > 0) vxor(2, 2, V3);
            else { vspltisb(3, 3); vxor(2, 2, 3); }
            vspltw(2, 2, 0);
            vperm(v, 1, 1, 2);
        } else {
            vperm(0, v, v, VSWAP);
            if (PPC64) {
                rlwinm(12, ra, 0, 0, 31);
                stvewx(0, RRAM, 12);
            } else {
                stvewx(0, RRAM, ra);
            }
        }
        return;
    }
    struct Stub *s = &em->st[em->nst++];
    s->xc = em->xsnap;
    s->cr1 = 0;
    em->xst += x87_flush_words(&s->xc) + 32;
    if (!store) {
        if (s_ram_ok) {
            if ((s->cr1 = (uint8_t)cr1_hoist_ok(em, 0, ra, 4, 1)) != 0) {
                
            } else {
                addis(0, ra, -1);
                rlwinm(12, 0, 16, 16, 31);
                rlwimi(12, ra, 16, 14, 15);     /* also require 4-byte align */
                cmplwi(12, 0x03FE);
            }
            s->br = em->p;
            E(0);
            if (PPC64) {
                rlwinm(12, ra, 0, 0, 31);
                lvx(1, RRAM, 12);
                lvsl(2, RRAM, 12);
            } else {
                lvx(1, RRAM, ra);
                lvsl(2, RRAM, ra);
            }
            if (s_gen_ffp > 0) vxor(2, 2, V3);
            else { vspltisb(3, 3); vxor(2, 2, 3); }
            vspltw(2, 2, 0);
            vperm(v, 1, 1, 2);
            s->back = em->p;
            s->ram = 1;
        } else {
            rlwinm(12, ra, 22, 10, 29);
            lwzx(11, RPT, 12);
            rlwinm(0, 11, 0, 31, 31);
            rlwinm(12, ra, 0, 30, 31);
            or_(0, 0, 12);
            cmpwi(0, 0);
            s->br = em->p;
            E(0);
            rlwinm(11, 11, 0, 0, 29);
            add(12, 11, ra);
            clr32(12);
            lvx(1, 0, 12);
            lvsl(2, 0, 12);
            if (s_gen_ffp > 0) vxor(2, 2, V3);
            else { vspltisb(3, 3); vxor(2, 2, 3); }
            vspltw(2, 2, 0);
            vperm(v, 1, 1, 2);
            s->back = em->p;
            s->ram = 0;
        }
        s->store = 0;
        s->sz = 4;
        s->ra = (uint8_t)ra;
        s->rv = (uint8_t)v;
        s->n = 1;
        s->vec = 3;
        s->eip = em->eip;
        s->k = (uint8_t)em->k;
        return;
    }
    vperm(0, v, v, VSWAP);
    if (s_ram_ok && s_ram_wr_lo < 0x03FDu) {
        if ((s->cr1 = (uint8_t)cr1_hoist_ok(em, 1, ra, 4, 1)) != 0) {
            
        } else {
            addis(0, ra, -(int)s_ram_wr_lo);
            rlwinm(12, 0, 16, 16, 31);
            rlwimi(12, ra, 16, 14, 15);     /* also require 4-byte align */
            cmplwi(12, (int)(0x03FDu - s_ram_wr_lo));
        }
        s->br = em->p;
        E(0);
        if (PPC64) {
            rlwinm(12, ra, 0, 0, 31);
            stvewx(0, RRAM, 12);
        } else {
            stvewx(0, RRAM, ra);
        }
        s->back = em->p;
        s->ram = 1;
    } else {
        rlwinm(12, ra, 22, 10, 29);
        lwzx(11, RPT, 12);
        or_(0, 11, ra);
        andi_(0, 0, 3);                         /* PT_SLOW, PT_CODE, and 4-byte align */
        s->br = em->p;
        E(0);
        add(12, 11, ra);
        clr32(12);
        stvewx(0, 0, 12);
        s->back = em->p;
        s->ram = 0;
    }
    s->store = 1;
    s->sz = 4;
    s->ra = (uint8_t)ra;
    s->rv = 0;
    s->n = 1;
    s->vec = 4;
    s->eip = em->eip;
    s->k = (uint8_t)em->k;
}

/* run this instruction on the interpreter instead when cr0 says so (bo, bi) */
static struct Bail *bail_if(Em *em, int bo, int bi)
{
    struct Bail *b = &em->bl[em->nbl++];
    b->br = em->p;
    E(0);
    b->back = em->p;
    b->eip = em->eip;
    b->k = (uint8_t)em->k;
    b->bo = (uint8_t)bo;
    b->bi = (uint8_t)bi;
    b->zero_ok = 0;
    b->xc = em->xsnap;
    em->xst += x87_flush_words(&b->xc);
    return b;
}

/* ── Decoding ──────────────────────────────────────────────── */

enum {
    K_ALU, K_TEST, K_MOV, K_LEA, K_INCDEC, K_NOT, K_NEG, K_PUSH, K_POP, K_MUL, K_IMUL, K_SHIFT,
    K_MOVX, K_JCC, K_JMP, K_CALL, K_RET, K_JMPI, K_CALLI, K_SETCC, K_CMOV, K_NOP, K_XCHG,
    K_CDQ, K_CWDE, K_LEAVE, K_BSWAP, K_SHIFTCL, K_SSE,
    K_INTERP, K_STR, K_DIV, K_BSF, K_LAHF, K_SAHF, K_FLAGOP, K_MMX, K_X87,
};
enum { A_ADD, A_OR, A_ADC, A_SBB, A_AND, A_SUB, A_XOR, A_CMP };

typedef struct Op {
    uint32_t eip, next, disp, imm, target;
    uint8_t k, sz, sub, dir;    /* dir 0: r/m <- reg, 1: reg <- r/m, 2: r/m <- imm */
    uint8_t mod, reg, rm, seg, scale, srcsz;
    int8_t base, index;
    uint8_t fr, fw, flive, end;
} Op;

typedef struct Dec { uint8_t b[16]; int n, pos; } Dec;

static int need(Dec *d, int k) { return d->pos + k <= d->n; }
static uint32_t u8(Dec *d) { return d->b[d->pos++]; }
static uint32_t u16(Dec *d) { uint32_t v = d->b[d->pos] | (uint32_t)d->b[d->pos + 1] << 8; d->pos += 2; return v; }
static uint32_t u32(Dec *d) { uint32_t v = le32(d->b + d->pos); d->pos += 4; return v; }

static int dmodrm(Dec *d, Op *o)
{
    uint32_t m;
    if (!need(d, 1)) return 0;
    m = u8(d);
    o->mod = (uint8_t)(m >> 6);
    o->reg = (uint8_t)((m >> 3) & 7);
    o->rm = (uint8_t)(m & 7);
    o->base = o->index = -1;
    o->scale = 0;
    o->disp = 0;
    if (o->mod == 3) return 1;
    if (o->rm == 4) {
        uint32_t sib;
        if (!need(d, 1)) return 0;
        sib = u8(d);
        o->scale = (uint8_t)(sib >> 6);
        if (((sib >> 3) & 7) != 4) o->index = (int8_t)((sib >> 3) & 7);
        if ((sib & 7) == 5 && o->mod == 0) {
            if (!need(d, 4)) return 0;
            o->disp = u32(d);
        } else {
            o->base = (int8_t)(sib & 7);
        }
    } else if (o->rm == 5 && o->mod == 0) {
        if (!need(d, 4)) return 0;
        o->disp = u32(d);
    } else {
        o->base = (int8_t)o->rm;
    }
    if (o->mod == 1) {
        if (!need(d, 1)) return 0;
        o->disp += (uint32_t)(int32_t)(int8_t)u8(d);
    } else if (o->mod == 2) {
        if (!need(d, 4)) return 0;
        o->disp += u32(d);
    }
    return 1;
}

static int dimm(Dec *d, Op *o, int sz)
{
    if (!need(d, sz)) return 0;
    o->imm = sz == 1 ? u8(d) : sz == 2 ? u16(d) : u32(d);
    return 1;
}
static int dimm_s8(Dec *d, Op *o)
{
    if (!need(d, 1)) return 0;
    o->imm = (uint32_t)(int32_t)(int8_t)u8(d);
    return 1;
}
static void regform(Op *o, int r) { o->mod = 3; o->rm = (uint8_t)r; o->base = o->index = -1; }

/* 1 when the instruction at eip is one the translator handles */
static int decode(const Guest *g, uint32_t eip, Op *o)
{
    Dec dd, *d = &dd;
    uint32_t op;
    int sz = 4, i, rep = 0;
    for (i = 0; i < 16; i++) {
        const uint8_t *p = guest_ptr(g, eip + (uint32_t)i, 1);
        if (!p) break;
        d->b[i] = *p;
    }
    d->n = i;
    d->pos = 0;
    memset(o, 0, sizeof *o);
    o->eip = eip;
    o->base = o->index = -1;
    o->mod = 3;     /* no memory operand unless a ModRM or moffs says so */
    for (;;) {
        if (!need(d, 1)) return 0;
        op = u8(d);
        if (op == 0x66) sz = 2;
        else if (op == 0x64) o->seg = 1;
        else if (op == 0x65) o->seg = 2;
        else if (op == 0x2E || op == 0x36 || op == 0x3E || op == 0x26) { }
        else if (op == 0xF3) rep = 1;
        else break;
    }
    o->sz = (uint8_t)sz;
    if (op < 0x40 && (op & 7) < 6) {
        int form = (int)(op & 7);
        o->k = K_ALU;
        o->sub = (uint8_t)(op >> 3);
        if (!(form & 1)) o->sz = 1;
        if (form < 4) {
            if (!dmodrm(d, o)) return 0;
            o->dir = (uint8_t)(form >> 1);
        } else {
            regform(o, 0);
            o->dir = 2;
            if (!dimm(d, o, o->sz)) return 0;
        }
        o->fw = 1;
        o->fr = o->sub == A_ADC || o->sub == A_SBB;
        goto done;
    }
    if (op >= 0x40 && op <= 0x4F) {
        o->k = K_INCDEC; o->sub = (uint8_t)((op >> 3) & 1); regform(o, (int)(op & 7));
        o->fw = o->fr = 1;
        goto done;
    }
    if (op >= 0x50 && op <= 0x57) {
        if (sz != 4) return 0;
        o->k = K_PUSH; regform(o, (int)(op & 7));
        goto done;
    }
    if (op >= 0x58 && op <= 0x5F) {
        if (sz != 4) return 0;
        o->k = K_POP; o->reg = (uint8_t)(op & 7);
        goto done;
    }
    if (op >= 0x70 && op <= 0x7F) {
        if (sz != 4 || !dimm_s8(d, o)) return 0;
        o->k = K_JCC; o->sub = (uint8_t)(op & 15); o->fr = 1;
        o->target = eip + (uint32_t)d->pos + o->imm;
        goto done;
    }
    if (op >= 0x91 && op <= 0x97) {
        o->k = K_XCHG; o->reg = 0; regform(o, (int)(op & 7));
        goto done;
    }
    if (op >= 0xB0 && op <= 0xBF) {
        o->k = K_MOV; o->dir = 2;
        if (op < 0xB8) o->sz = 1;
        regform(o, (int)(op & 7));
        if (!dimm(d, o, o->sz)) return 0;
        goto done;
    }
    switch (op) {
    case 0x68: case 0x6A:
        if (sz != 4) return 0;
        o->k = K_PUSH; o->dir = 2;
        if (!(op == 0x68 ? dimm(d, o, 4) : dimm_s8(d, o))) return 0;
        goto done;
    case 0x69: case 0x6B:
        if (sz != 4 || !dmodrm(d, o)) return 0;
        if (!(op == 0x69 ? dimm(d, o, 4) : dimm_s8(d, o))) return 0;
        o->k = K_IMUL; o->dir = 2; o->fw = 1;
        goto done;
    case 0x80: case 0x81: case 0x82: case 0x83:
        if (!dmodrm(d, o)) return 0;
        if (op != 0x81) o->sz = op == 0x83 ? o->sz : 1;
        if (!(op == 0x83 ? dimm_s8(d, o) : dimm(d, o, o->sz))) return 0;
        o->k = K_ALU; o->sub = o->reg; o->dir = 2; o->fw = 1;
        o->fr = o->sub == A_ADC || o->sub == A_SBB;
        goto done;
    case 0x84: case 0x85:
        if (!dmodrm(d, o)) return 0;
        if (op == 0x84) o->sz = 1;
        o->k = K_TEST; o->fw = 1;
        goto done;
    case 0x86: case 0x87:
        if (!dmodrm(d, o) || o->mod != 3) return 0;
        if (op == 0x86) o->sz = 1;
        o->k = K_XCHG;
        goto done;
    case 0x88: case 0x89: case 0x8A: case 0x8B:
        if (!dmodrm(d, o)) return 0;
        if (!(op & 1)) o->sz = 1;
        o->k = K_MOV; o->dir = (uint8_t)((op >> 1) & 1);
        goto done;
    case 0x8D:
        if (!dmodrm(d, o) || o->mod == 3 || sz != 4 || o->seg) return 0;
        o->k = K_LEA;
        goto done;
    case 0x90: if (rep) return 0; o->k = K_NOP; goto done;   /* F3 90: pause, the interpreter's */
    case 0xA4: case 0xA5: case 0xAA: case 0xAB:   /* MOVS, STOS (and rep) */
        if (o->seg) return 0;
        if (!(op & 1)) o->sz = 1;
        o->k = K_STR; o->sub = (uint8_t)op; o->dir = (uint8_t)rep;
        goto done;
    case 0x9E: o->k = K_SAHF; o->fr = o->fw = 1; goto done;
    case 0x9F: o->k = K_LAHF; o->fr = 1; goto done;
    case 0xF5: case 0xF8: case 0xF9:                /* CMC CLC STC */
        o->k = K_FLAGOP; o->sub = (uint8_t)op; o->fr = o->fw = 1;
        goto done;
    case 0x98: if (sz != 4) return 0; o->k = K_CWDE; goto done;
    case 0x99: if (sz != 4) return 0; o->k = K_CDQ; goto done;
    case 0xA0: case 0xA1: case 0xA2: case 0xA3:
        if (!need(d, 4)) return 0;
        o->k = K_MOV; o->mod = 0; o->reg = 0; o->disp = u32(d);
        if (!(op & 1)) o->sz = 1;
        o->dir = op < 0xA2 ? 1 : 0;
        goto done;
    case 0xA8: case 0xA9:
        if (op == 0xA8) o->sz = 1;
        o->k = K_TEST; o->dir = 2; regform(o, 0);
        if (!dimm(d, o, o->sz)) return 0;
        o->fw = 1;
        goto done;
    case 0xC0: case 0xC1: case 0xD0: case 0xD1:
        if (!dmodrm(d, o)) return 0;
        if (!(op & 1)) o->sz = 1;
        if (o->reg < 4 || o->reg == 6) return 0;   /* rotates keep flags: interpreter */
        if (op <= 0xC1) { if (!dimm(d, o, 1)) return 0; }
        else o->imm = 1;
        o->imm &= 31;
        o->k = o->imm ? K_SHIFT : K_NOP;
        o->sub = o->reg;
        o->fw = o->imm != 0;
        goto done;
    case 0x9B:                                  /* FWAIT: no-op (exceptions are masked) */
        o->k = K_NOP;
        goto done;
    case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF: {
        /* the common x87 forms (emit_x87); the rest, the interpreter */
        int ok;
        if (rep || !dmodrm(d, o)) return 0;
        if (o->mod != 3) {
            switch (op) {
            case 0xD8: case 0xDC: ok = 1; break;                            /* arith + FCOM/FCOMP m32/m64 */
            case 0xD9: ok = o->reg == 0 || o->reg == 2 || o->reg == 3 || o->reg == 5 || o->reg == 7; break; /* FLD/FST(P)/FLDCW/FNSTCW */
            case 0xDD: case 0xDB: ok = o->reg == 0 || o->reg == 2 || o->reg == 3; break;
            case 0xDF: ok = o->reg == 5 || o->reg == 7; break;              /* FILD m64 / FISTP m64 */
            default: ok = 0; break;
            }
        } else {
            switch (op) {
            case 0xD8: ok = 1; break;                                       /* arith + FCOM/FCOMP ST(i) */
            case 0xDC: ok = o->reg != 2 && o->reg != 3; break;
            case 0xDE: ok = o->reg != 2 && (o->reg != 3 || o->rm == 1); break; /* arith + FCOMPP */
            case 0xDA: ok = o->reg == 5 && o->rm == 1; break;               /* FUCOMPP */
            case 0xD9: ok = o->reg <= 1 || (o->reg == 4 && o->rm <= 1)
                            || (o->reg == 5 && o->rm <= 6)
                            || (o->reg == 6 && (o->rm == 0 || o->rm == 1 || o->rm == 3))
                            || (o->reg == 7 && o->rm >= 1); break;          /* FLD/FXCH/FCHS/FABS/consts/F2XM1/FYL2X/FPATAN/D9.7 */
            case 0xDD: ok = o->reg == 0 || o->reg == 2 || o->reg == 3 || o->reg == 4 || o->reg == 5; break; /* FFREE/FST(P)/FUCOM(P) */
            case 0xDB: ok = o->reg == 5 || o->reg == 6; break;              /* FUCOMI / FCOMI */
            case 0xDF: ok = (o->reg == 4 && o->rm == 0) || o->reg == 5 || o->reg == 6; break; /* FNSTSW AX / FUCOMIP / FCOMIP */
            default: ok = 0; break;
            }
        }
        if (!ok) return 0;
        o->k = K_X87; o->sub = (uint8_t)op;
        o->fr = 1;      /* it may hand itself to the interpreter: an exit */
        if (o->mod == 3 && (op == 0xDB || op == 0xDF) && (o->reg == 5 || o->reg == 6))
            o->fw = 1;  /* FUCOMI(P) / FCOMI(P) writes EFLAGS */
        goto done;
    }
    case 0xD2: case 0xD3:
        if (!dmodrm(d, o)) return 0;
        if (op == 0xD2) o->sz = 1;
        if (o->reg < 4 || o->reg == 6) return 0;
        o->k = K_SHIFTCL;
        o->sub = o->reg;
        goto done;   /* a count of 0 keeps the flags: neither reads nor writes them for liveness */
    case 0xC2: case 0xC3:
        if (sz != 4) return 0;
        o->k = K_RET;
        if (op == 0xC2 && !dimm(d, o, 2)) return 0;
        goto done;
    case 0xC6: case 0xC7:
        if (!dmodrm(d, o) || o->reg != 0) return 0;
        if (op == 0xC6) o->sz = 1;
        if (!dimm(d, o, o->sz)) return 0;
        o->k = K_MOV; o->dir = 2;
        goto done;
    case 0xC9: if (sz != 4) return 0; o->k = K_LEAVE; goto done;
    case 0xE8: case 0xE9: case 0xEB:
        if (sz != 4) return 0;
        if (!(op == 0xEB ? dimm_s8(d, o) : dimm(d, o, 4))) return 0;
        o->k = op == 0xE8 ? K_CALL : K_JMP;
        o->target = eip + (uint32_t)d->pos + o->imm;
        goto done;
    case 0xF6: case 0xF7:
        if (!dmodrm(d, o)) return 0;
        if (op == 0xF6) o->sz = 1;
        switch (o->reg) {
        case 0: case 1:
            if (!dimm(d, o, o->sz)) return 0;
            o->k = K_TEST; o->dir = 2; o->fw = 1;
            goto done;
        case 2: o->k = K_NOT; goto done;
        case 3: o->k = K_NEG; o->fw = 1; goto done;
        case 4: case 5:
            if (o->sz != 4) return 0;
            o->k = K_MUL; o->sub = o->reg; o->fw = 1;
            goto done;
        case 6: case 7:                         /* DIV IDIV: flags kept */
            if (o->sz != 4) return 0;
            o->k = K_DIV; o->sub = o->reg;
            goto done;
        default: return 0;
        }
    case 0xFE: case 0xFF:
        if (!dmodrm(d, o)) return 0;
        if (op == 0xFE) o->sz = 1;
        if (o->reg < 2) { o->k = K_INCDEC; o->sub = o->reg; o->fw = o->fr = 1; goto done; }
        if (op == 0xFE || sz != 4) return 0;
        if (o->reg == 2) { o->k = K_CALLI; goto done; }
        if (o->reg == 4) { o->k = K_JMPI; goto done; }
        if (o->reg == 6) { o->k = K_PUSH; goto done; }
        return 0;
    case 0x0F:
        if (!need(d, 1)) return 0;
        op = u8(d);
        if (op >= 0x40 && op <= 0x4F) {
            if (sz != 4 || !dmodrm(d, o)) return 0;
            o->k = K_CMOV; o->sub = (uint8_t)(op & 15); o->fr = 1;
            goto done;
        }
        if (op >= 0x80 && op <= 0x8F) {
            if (sz != 4 || !dimm(d, o, 4)) return 0;
            o->k = K_JCC; o->sub = (uint8_t)(op & 15); o->fr = 1;
            o->target = eip + (uint32_t)d->pos + o->imm;
            goto done;
        }
        if (op >= 0x90 && op <= 0x9F) {
            if (!dmodrm(d, o)) return 0;
            o->k = K_SETCC; o->sub = (uint8_t)(op & 15); o->sz = 1; o->fr = 1;
            goto done;
        }
        if (op >= 0xC8 && op <= 0xCF) {
            if (sz != 4) return 0;
            o->k = K_BSWAP; o->reg = (uint8_t)(op & 7);
            goto done;
        }
        switch (op) {
        case 0x18: case 0x1F:                   /* prefetch, nop r/m */
            if (rep || !dmodrm(d, o)) return 0;
            regform(o, 0);
            o->k = K_NOP;
            goto done;
        case 0xBC: case 0xBD:
            if (sz != 4 || !dmodrm(d, o)) return 0;
            o->k = K_BSF; o->sub = (uint8_t)op; o->fr = 1;   /* ZF only: a partial write */
            goto done;
        case 0x2A:                              /* CVTSI2SS */
            if (!rep || sz != 4 || !dmodrm(d, o)) return 0;
            o->k = K_SSE; o->sub = (uint8_t)op; o->dir = 1;
            goto done;
        case 0x60: case 0x61: case 0x63: case 0x64: case 0x65: case 0x66: case 0x67: case 0x68: case 0x69:
        case 0x6B: case 0x74: case 0x75: case 0x76: case 0x70:
        case 0xD1: case 0xD2: case 0xD3: case 0xD5: case 0xD8: case 0xD9: case 0xDA: case 0xDB:
        case 0xDC: case 0xDD: case 0xDE: case 0xDF: case 0xE0: case 0xE1: case 0xE2: case 0xE3:
        case 0xE4: case 0xE5: case 0xE8: case 0xE9: case 0xEA: case 0xEB: case 0xEC: case 0xED:
        case 0xEE: case 0xEF: case 0xF1: case 0xF2: case 0xF3: case 0xF5: case 0xF6: case 0xF8:
        case 0xF9: case 0xFA: case 0xFC: case 0xFD: case 0xFE:
            /* MMX arithmetic: the logic and 32-bit adds inline, the rest
             * through the interpreter's own lane code (x86_mmx_op) */
            if (rep || sz != 4 || !dmodrm(d, o)) return 0;
            if (op == 0x70 && !dimm(d, o, 1)) return 0;
            o->k = K_MMX; o->sub = (uint8_t)op; o->dir = 1;
            goto done;
        case 0x71: case 0x72: case 0x73:            /* shifts by an immediate */
            if (rep || sz != 4 || !dmodrm(d, o) || o->mod != 3) return 0;
            if (!(o->reg == 2 || o->reg == 6 || (o->reg == 4 && op != 0x73))) return 0;
            if (!dimm(d, o, 1)) return 0;
            o->k = K_MMX; o->sub = (uint8_t)op; o->dir = 1;
            goto done;
        case 0x62: case 0x6A: case 0x6E: case 0x6F: case 0x7E: case 0x7F: case 0xE7: case 0x77:
            /* MMX moves (the memcpy kind); 66 would be SSE2 */
            if (rep || sz != 4) return 0;
            if (op != 0x77 && !dmodrm(d, o)) return 0;
            if (op == 0xE7 && o->mod == 3) return 0;
            o->k = K_MMX; o->sub = (uint8_t)op;
            goto done;
        case 0x14: case 0x15: case 0xC6:                  /* UNPCKLPS UNPCKHPS SHUFPS */
            if (rep || sz != 4 || !dmodrm(d, o)) return 0;
            if (op == 0xC6 && !dimm(d, o, 1)) return 0;
            o->k = K_SSE; o->sub = (uint8_t)op;
            goto done;
        case 0x12: case 0x13: case 0x16: case 0x17:       /* MOVLPS MOVHPS (MOVHLPS MOVLHPS) */
            if (rep || sz != 4 || !dmodrm(d, o)) return 0;
            if ((op & 1) && o->mod == 3) return 0;          /* the stores have no register form */
            o->k = K_SSE; o->sub = (uint8_t)op;
            goto done;
        case 0x10: case 0x11: case 0x28: case 0x29: case 0x2B: case 0x2C: case 0x2D: case 0x2E: case 0x2F:
        case 0x54: case 0x55: case 0x56: case 0x57: case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F:
            /* SSE1: no 66 (SSE2: #UD on a Pentium III); F3 only on the scalar forms */
            if (sz != 4 || !dmodrm(d, o)) return 0;
            if (rep && !(op == 0x10 || op == 0x11 || op == 0x2C || op == 0x2D || op >= 0x58))
                return 0;
            if (op == 0x2B && o->mod == 3) return 0;
            o->k = K_SSE; o->sub = (uint8_t)op; o->dir = (uint8_t)rep;
            o->fw = op == 0x2E || op == 0x2F;
            goto done;
        case 0xAF:
            if (sz != 4 || !dmodrm(d, o)) return 0;
            o->k = K_IMUL; o->dir = 1; o->fw = 1;
            goto done;
        case 0xB6: case 0xB7: case 0xBE: case 0xBF:
            if (!dmodrm(d, o)) return 0;
            o->k = K_MOVX;
            o->srcsz = (op & 1) ? 2 : 1;
            o->sub = op >= 0xBE;
            goto done;
        default:
            return 0;
        }
    default:
        return 0;
    }
done:
    if (rep && o->k != K_SSE && o->k != K_STR) return 0;
    /* an instruction that may hand itself to the interpreter (an exit) needs the flags */
    if (o->k == K_DIV || o->k == K_STR
        || (o->k == K_SSE && ((o->sub >= 0x58 && o->sub <= 0x5F) || o->sub == 0x2A || o->sub == 0x2D)))
        o->fr = 1;
    o->next = eip + (uint32_t)d->pos;
    o->end = o->k == K_JCC || o->k == K_JMP || o->k == K_CALL || o->k == K_RET
             || o->k == K_JMPI || o->k == K_CALLI;
    return 1;
}

/* ── Translation ───────────────────────────────────────────── */

typedef struct Cond { int konst; int bo, bi; } Cond;   /* konst -1: test cr0 */

static int ea(Em *em, const Op *o, int rt)
{
    if (o->base >= 0 && o->index < 0 && !o->disp && !o->seg)
        return RG(o->base);
    if (o->base >= 0) addimm(em, rt, RG(o->base), o->disp);
    else limm(em, rt, o->disp);
    if (o->index >= 0) {
        if (o->scale) {
            rlwinm(0, RG(o->index), o->scale, 0, 31 - o->scale);
            add(rt, rt, 0);
        } else {
            add(rt, rt, RG(o->index));
        }
    }
    if (o->seg) {
        lwz(0, o->seg == 1 ? OFF(fs_base) : OFF(gs_base), RC);
        add(rt, rt, 0);
    }
    return rt;
}

static int mc_simple(const Op *o)
{
    return o->mod != 3 && o->base >= 0 && o->index < 0 && !o->seg;
}
static void mc_on_store(Em *em, const Op *o, int sz)
{
    int i;
    if (!mc_simple(o)) { mc_kill_all(em); return; }
    for (i = 0; i < 2; i++) {
        if (!em->gmc[i].valid) continue;
        if (em->gmc[i].base != o->base) { em->gmc[i].valid = 0; continue; }
        {
            int32_t d = (int32_t)(o->disp - em->gmc[i].disp);
            if (!(d >= 4 || d + sz <= 0)) em->gmc[i].valid = 0;
        }
    }
    for (i = 0; i < FMC_N; i++) {
        if (!em->fmc[i].valid) continue;
        if (em->fmc[i].base != o->base) { em->fmc[i].valid = 0; continue; }
        {
            int32_t d = (int32_t)(o->disp - em->fmc[i].disp);
            if (!(d >= 4 || d + sz <= 0)) em->fmc[i].valid = 0;
        }
    }
    for (i = 0; i < 4; i++) {
        if (!em->fpr_mc[i].valid) continue;
        if (em->fpr_mc[i].base != o->base) { em->fpr_mc[i].valid = 0; continue; }
        {
            int32_t d = (int32_t)(o->disp - em->fpr_mc[i].disp);
            if (!(d >= 4 || d + sz <= 0)) em->fpr_mc[i].valid = 0;
        }
    }
}

static int rd_rm(Em *em, const Op *o, int sz, int t, int ear)
{
    if (o->mod == 3) return getreg(em, o->rm, sz, t);
    if (sz == 4 && mc_simple(o)) {
        int r = mc_gpr_find(em, o->base, o->disp);
        if (r >= 0) return r;
    }
    load(sz, t, ear);
    return t;
}
static void wr_rm(Em *em, const Op *o, int sz, int v, int ear)
{
    if (o->mod == 3) setreg(em, o->rm, sz, v);
    else {
        store(sz, v, ear);
        mc_on_store(em, o, sz);
        if (sz == 4 && mc_simple(o))
            mc_gpr_put(em, o->base, o->disp, v);
    }
}

static void flags_call(Em *em)
{
    mm_flush(em, 1);
    if (jit_options & JIT_OPT_PROF) {
        limm(em, 12, em->eip ? em->eip : 1);
        limm(em, 11, (uint32_t)(uintptr_t)&s_flags_eip);
        stw(12, 0, 11);
    }
    spill(em);
    stw(LK, OFF(lf_kind), RC);
    stw(LA, OFF(lf_a), RC);
    stw(LB, OFF(lf_b), RC);
    stw(LR, OFF(lf_res), RC);
    mr(3, RC);
    call_helper(em, H_FLAGS);
    mr(11, 3);
    unspill(em);
    li(LK, 0);
    em->kind = LF_EXACT;
}
/* eflags in r11 */
static void eflags_r11(Em *em)
{
    if (em->kind == LF_EXACT) lwz(11, OFF(eflags), RC);
    else flags_call(em);
}

static Cond mk(int bo, int bi) { Cond c; c.konst = -1; c.bo = bo; c.bi = bi; return c; }
static Cond konst(int v) { Cond c; c.konst = v; c.bo = c.bi = 0; return c; }

/* x86 condition cc (0-15) into cr0 or a constant */
static Cond cond(Em *em, int cc)
{
    int base = cc >> 1, k = em->kind, sz = em->ksz;
    Cond r;
    uint32_t m = sz == 1 ? 0xFF : 0xFFFF, msb = sz == 1 ? 0x80 : 0x8000;
    if (k == LF_SUB && sz == 4 && base != 0 && base != 5) {
        switch (base) {
        case 1: cmplw(LA, LB); r = mk(BO_T, CR_LT); break;
        case 2: cmpw(LA, LB); r = mk(BO_T, CR_EQ); break;
        case 3: cmplw(LA, LB); r = mk(BO_F, CR_GT); break;
        case 4: cmpwi(LR, 0); r = mk(BO_T, CR_LT); break;
        case 6: cmpw(LA, LB); r = mk(BO_T, CR_LT); break;
        default: cmpw(LA, LB); r = mk(BO_F, CR_GT); break;
        }
        goto out;
    }
    if (k == LF_LOGIC && sz == 4) {
        switch (base) {
        case 0: case 1: r = konst(0); goto out;
        case 2: case 3: cmpwi(LR, 0); r = mk(BO_T, CR_EQ); goto out;
        case 4: case 6: cmpwi(LR, 0); r = mk(BO_T, CR_LT); goto out;
        case 7: cmpwi(LR, 0); r = mk(BO_F, CR_GT); goto out;
        default: break;
        }
    }
    if (k == LF_ADD && sz == 4 && base == 1) {
        cmplw(LR, LA);
        r = mk(BO_T, CR_LT);
        goto out;
    }
    if (base == 5 && k != LF_EXACT && k != S_UNKNOWN && !s_no_cfinl) {
        /* PF: the low byte of the result has even parity (fnstsw ax;
         * test ah, n; jp: how compilers branch on an x87 compare) */
        rlwinm(0, LR, 0, 24, 31);
        rlwinm(11, 0, 28, 4, 31);
        xor_(0, 0, 11);
        rlwinm(11, 0, 30, 2, 31);
        xor_(0, 0, 11);
        rlwinm(11, 0, 31, 1, 31);
        xor_(0, 0, 11);
        andi_(0, 0, 1);
        r = mk(BO_T, CR_EQ);
        goto out;
    }
    if (k == LF_SUB && (sz == 1 || sz == 2) && base != 0 && base != 4 && base != 5 && !s_no_cfinl) {
        /* an 8 / 16-bit cmp or sub: the operands at their width */
        if (base == 6 || base == 7) {
            if (sz == 2) { extsh(0, LA); extsh(11, LB); }
            else { extsb(0, LA); extsb(11, LB); }
        } else {
            rlwinm(0, LA, 0, sz == 2 ? 16 : 24, 31);
            rlwinm(11, LB, 0, sz == 2 ? 16 : 24, 31);
        }
        switch (base) {
        case 1: cmplw(0, 11); r = mk(BO_T, CR_LT); break;
        case 2: cmplw(0, 11); r = mk(BO_T, CR_EQ); break;
        case 3: cmplw(0, 11); r = mk(BO_F, CR_GT); break;
        case 6: cmpw(0, 11); r = mk(BO_T, CR_LT); break;
        default: cmpw(0, 11); r = mk(BO_F, CR_GT); break;
        }
        goto out;
    }
    if (k != LF_EXACT && k != S_UNKNOWN && (base == 2 || base == 4)) {
        if (sz == 4) {
            cmpwi(LR, 0);
            r = base == 2 ? mk(BO_T, CR_EQ) : mk(BO_T, CR_LT);
        } else {
            andi_(0, LR, (int)(base == 2 ? m : msb));
            r = base == 2 ? mk(BO_T, CR_EQ) : mk(BO_F, CR_EQ);
        }
        goto out;
    }
    if (k == S_UNKNOWN && !s_no_cfinl && base != 0 && base != 5) {
        /* The kind is known only at run time (a block's start: the second
         * jcc of a compare chain, ...). Inline: ZF / SF from the result for
         * every lazy kind, and the rest for a 32-bit sub / cmp; only other
         * kinds through the helper. Each path leaves cr0.eq = the condition. */
        uint32_t *b_done[4], *b_other, *b_exact;
        int nd = 0, j;
        mm_flush(em, 1);                /* not in one branch only: the translator's MMX view */
        if (base == 2 || base == 4) {
            cmplwi(LK, LF_EXACT);
            b_exact = em->p; E(0);
            rlwinm(11, LK, 27, 26, 28); /* the size in bits: 8, 16 or 32 */
            subfic(11, 11, 32);
            slw(0, LR, 11);             /* the result's bits at the top */
            cmpwi(0, 0);
            if (base == 4) cror(2, 0, 0);
            b_done[nd++] = em->p; E(0);
            patch_bc(b_exact, BO_T, CR_EQ, em->p);
            lwz(11, OFF(eflags), RC);
            andi_(0, 11, base == 2 ? X86_ZF : X86_SF);
            crnor(2, 2, 2);
        } else {
            cmplwi(LK, LF_SUB | 4 << 8);
            b_other = em->p; E(0);
            /* as h_flags: an sbb is a sub here too (the borrow folded in) */
            if (base == 1 || base == 3) {
                cmplw(LR, LA);          /* CF = res > a || (res == a && b) */
                cmpwi_cr(1, LB, 0);
                crandc(2, 2, 6);
                cror(2, 2, 1);
                if (base == 3) {
                    cmpwi_cr(1, LR, 0);
                    cror(2, 2, 6);
                }
            } else {                    /* SF != OF: the top of ((a ^ b) & (a ^ res)) ^ res */
                xor_(0, LA, LB);
                xor_(11, LA, LR);
                and_(0, 0, 11);
                xor_(0, 0, LR);
                cmpwi(0, 0);
                if (base == 6) {
                    cror(2, 0, 0);
                } else {
                    cmpwi_cr(1, LR, 0);
                    cror(2, 0, 6);
                }
            }
            b_done[nd++] = em->p; E(0);
            patch_bc(b_other, BO_F, CR_EQ, em->p);
            flags_call(em);
            switch (base) {
            case 1: andi_(0, 11, X86_CF); break;
            case 3: andi_(0, 11, X86_CF | X86_ZF); break;
            case 6:
                rlwinm(0, 11, 28, 0, 31);
                xor_(0, 0, 11);
                andi_(0, 0, X86_SF);
                break;
            default:
                rlwinm(0, 11, 28, 0, 31);
                xor_(0, 0, 11);
                rlwinm(0, 0, 0, 24, 24);
                rlwinm(12, 11, 0, 25, 25);
                or_(0, 0, 12);
                cmpwi(0, 0);
                break;
            }
            crnor(2, 2, 2);
        }
        for (j = 0; j < nd; j++)
            patch_b(b_done[j], em->p);
        em->kind = k;                   /* flags_call ran in one branch only */
        r = mk(BO_T, CR_EQ);
        goto out;
    }
    eflags_r11(em);
    switch (base) {
    case 0: andi_(0, 11, X86_OF); break;
    case 1: andi_(0, 11, X86_CF); break;
    case 2: andi_(0, 11, X86_ZF); break;
    case 3: andi_(0, 11, X86_CF | X86_ZF); break;
    case 4: andi_(0, 11, X86_SF); break;
    case 5: andi_(0, 11, X86_PF); break;
    case 6:
        rlwinm(0, 11, 28, 0, 31);
        xor_(0, 0, 11);
        andi_(0, 0, X86_SF);
        break;
    default:
        rlwinm(0, 11, 28, 0, 31);
        xor_(0, 0, 11);
        rlwinm(0, 0, 0, 24, 24);
        rlwinm(12, 11, 0, 25, 25);
        or_(0, 0, 12);
        cmpwi(0, 0);
        break;
    }
    r = mk(BO_F, CR_EQ);
out:
    if (cc & 1) {
        if (r.konst >= 0) r.konst = !r.konst;
        else r.bo = r.bo == BO_T ? BO_F : BO_T;
    }
    return r;
}

/* rd = CF (0 or 1) */
static void get_cf(Em *em, int rd)
{
    int k = em->kind;
    if ((k == LF_SUB || k == LF_ADD) && em->ksz == 4) {
        if (k == LF_SUB) cmplw(LA, LB);
        else cmplw(LR, LA);
        li(rd, 0);
        bc_skip1(em, BO_F, CR_LT);
        li(rd, 1);
    } else if (k == LF_LOGIC) {
        li(rd, 0);
    } else if (k == LF_INC || k == LF_DEC || k == LF_MUL) {
        rlwinm(rd, LB, 0, 31, 31);
    } else if (k == LF_EXACT || s_no_cfinl) {
        eflags_r11(em);
        rlwinm(rd, 11, 0, 31, 31);
    } else {
        /* The kind is known only at run time (a block's start, after
         * adc/sbb): the common kinds inline, as h_flags computes CF, and
         * only the rest through the helper (a spill and C call, ~250
         * cycles; an inc/dec at a block's start paid it every time). */
        uint32_t *b_logic, *b_inc, *b_dec, *b_mul, *b_sub, *b_add, *b_exact, *b_done[8];
        uint32_t *b_one[4], *b_zero[4];
        int nd = 0, no = 0, nz = 0, j;
        mm_flush(em, 1);                /* not in one branch only: the translator's MMX view */
        li(rd, 0);
        rlwinm(11, LK, 0, 24, 31);
        cmplwi(11, LF_LOGIC); b_logic = em->p; E(0);
        cmplwi(11, LF_INC); b_inc = em->p; E(0);
        cmplwi(11, LF_DEC); b_dec = em->p; E(0);
        cmplwi(11, LF_MUL); b_mul = em->p; E(0);
        cmplwi(LK, LF_SUB | 4 << 8); b_sub = em->p; E(0);
        cmplwi(LK, LF_ADD | 4 << 8); b_add = em->p; E(0);
        cmplwi(11, LF_EXACT); b_exact = em->p; E(0);
        flags_call(em);                 /* the rest: r11 = eflags, LK = 0 */
        rlwinm(rd, 11, 0, 31, 31);
        b_done[nd++] = em->p; E(0);
        patch_bc(b_exact, BO_T, CR_EQ, em->p);
        lwz(11, OFF(eflags), RC);
        rlwinm(rd, 11, 0, 31, 31);
        b_done[nd++] = em->p; E(0);
        patch_bc(b_inc, BO_T, CR_EQ, em->p);
        patch_bc(b_dec, BO_T, CR_EQ, em->p);
        patch_bc(b_mul, BO_T, CR_EQ, em->p);
        rlwinm(rd, LB, 0, 31, 31);
        b_done[nd++] = em->p; E(0);
        patch_bc(b_sub, BO_T, CR_EQ, em->p);     /* res > a || (res == a && b) */
        cmplw(LR, LA);
        b_one[no++] = em->p; E(0);               /* bgt */
        b_zero[nz++] = em->p; E(0);              /* bne */
        b_done[nd++] = em->p; E(0);              /* -> test b (shared below) */
        patch_bc(b_add, BO_T, CR_EQ, em->p);     /* res < a || (res == a && b) */
        cmplw(LR, LA);
        b_one[no++] = em->p; E(0);               /* blt */
        b_zero[nz++] = em->p; E(0);              /* bne */
        /* res == a: CF = b != 0 */
        patch_b(b_done[nd - 1], em->p);
        nd--;
        cmpwi(LB, 0);
        b_zero[nz++] = em->p; E(0);              /* beq */
        {
            uint32_t *one = em->p;
            li(rd, 1);
            patch_bc(b_one[0], BO_T, CR_GT, one);
            patch_bc(b_one[1], BO_T, CR_LT, one);
        }
        for (j = 0; j < nz; j++)
            patch_bc(b_zero[j], j == 2 ? BO_T : BO_F, CR_EQ, em->p);
        patch_bc(b_logic, BO_T, CR_EQ, em->p);
        for (j = 0; j < nd; j++)
            patch_b(b_done[j], em->p);
        em->kind = k;                   /* flags_call ran in one branch only */
    }
}

/* the instruction's flag result: kind as the translator knows it, a, b
 * (-1: not needed) and the result register */
static void setflags(Em *em, const Op *o, int kind, int sz, int a, int b, int res)
{
    if (o->flive) {
        int lk = kind == S_ADC ? LF_ADD : kind == S_SBB ? LF_SUB : kind;
        /* a logic op's flags come from the result alone (h_flags, cond,
         * get_cf): its operands need no copies */
        if (a >= 0 && a != LA && lk != LF_LOGIC) mr(LA, a);
        if (b >= 0 && b != LB && lk != LF_LOGIC) mr(LB, b);
        if (res != LR) mr(LR, res);
        li(LK, lk | sz << 8);
    }
    em->kind = kind;
    em->ksz = sz;
}

static void go(Em *em, uint32_t eip)
{
    if (!s_debug && em->nex < 16) {     /* chained to its block once there is one (link_block) */
        em->ex_site[em->nex] = em->p;
        em->ex_lim[em->nex] = 1;
        em->ex_eip[em->nex++] = eip;
    }
    limm(em, 3, eip);
    b_to(em, s_next);
}

static void push_val(Em *em, int v)
{
    if (s_ram_ok && em->esp_ok && em->esp_delta - 4 >= -4096) {
        addi(ESP, ESP, -4);
        if (PPC64) {
            rlwinm(12, ESP, 0, 0, 31);
            stwbrx(v, RRAM, 12);
        } else {
            stwbrx(v, RRAM, ESP);
        }
        em->esp_delta -= 4;
        return;
    }
    addi(T1, ESP, -4);
    store(4, v, T1);
    mr(ESP, T1);
    em->esp_ok = em->esp_al4_ok = 0;
}

/* The return stack: a call stores {its return eip, the host address after
 * its bl} in the slot its ESP (after the push) picks, and the ret with the
 * same ESP compares and branches there (blr: the hardware link stack
 * predicts it). No running index in memory: the old ring's index was
 * stored at the call and loaded again at the ret, a load-hit-store each
 * way (~38 cycles) besides the slot's own. A slot another frame took, or
 * one gone stale, fails the compare: the ret takes the dispatcher. Every
 * JIT entry clears the slots. */
static void ras_slot(Em *em)            /* r12 = r1 + the slot's offset - RAS_BASE */
{
    rlwinm(12, ESP, 1, 25, 28);         /* (ESP >> 2 & 15) * 8 */
    add(12, 12, 1);
}
static uint32_t *ras_push(Em *em, int eip_reg)  /* r11, r12; returns the site to patch */
{
    uint32_t *pl;
    ras_slot(em);
    stw(eip_reg, RAS_BASE, 12);
    pl = em->p;
    E(0);
    E(0);                               /* r11 = the return site: ras_site() */
    stw(11, RAS_BASE + 4, 12);
    return pl;
}
static void ras_site(Em *em, uint32_t *pl)
{
    uint32_t *save = em->p, site = (uint32_t)(uintptr_t)em->p;
    em->p = pl;
    lis(11, (int)(int16_t)(site >> 16));
    ori(11, 11, site & 0xFFFF);
    em->p = save;
}

static void emit_cond_exits(Em *em, Cond c, uint32_t taken, uint32_t fall)
{
    uint32_t *br;
    if (c.konst >= 0) {
        go(em, c.konst ? taken : fall);
        return;
    }
    br = em->p;
    E(0);
    go(em, fall);
    patch_bc(br, c.bo, c.bi, em->p);
    go(em, taken);
}

#define XO(r, k) (OFF(xmm) + 16 * (r) + 4 * (k))
#define MLO(r) (OFF(mm) + 8 * (r) + 4)     /* host-endian uint64: big-endian halves */
#define MHI(r) (OFF(mm) + 8 * (r))

/* lane k of an SSE source operand (xmm rm or memory at ear) into rt */
static void sse_lane(Em *em, const Op *o, int k, int rt, int ear)
{
    if (o->mod == 3) {
        lwz(rt, XO(o->rm, k), RC);
    } else if (k) {
        addi(T3, ear, 4 * k);
        load(4, rt, T3);
    } else {
        load(4, rt, ear);
    }
}
/* all four lanes of an SSE source operand into T4-T7 (memory: one page check) */
static void sse_src4(Em *em, const Op *o, int ear)
{
    int k;
    if (o->mod == 3)
        for (k = 0; k < 4; k++) lwz(T4 + k, XO(o->rm, k), RC);
    else
        mem_n(em, 0, 4, T4, ear);
}
/* the scalar source operand into fr (via the frame scratch for memory) */
static void sse_lfs(Em *em, const Op *o, int fr, int ear)
{
    if (o->mod == 3) {
        lfs(fr, XO(o->rm, 0), RC);
    } else {
        load(4, T4, ear);
        stw(T4, FSCR, 1);
        lfs(fr, FSCR, 1);
    }
}
/* MXCSR rounding other than nearest: the interpreter (the host stays at nearest) */
static void sse_need_rn(Em *em)
{
    lwz(0, OFF(mxcsr), RC);
    andi_(0, 0, 0x6000);
    bail_if(em, BO_F, CR_EQ);
}
/* arithmetic only: fast FP rounds to nearest whatever MXCSR says (conversions still check) */
static void sse_need_rn_arith(Em *em)
{
    if (!FAST_FP) sse_need_rn(em);
}

/* bail unless T4 holds a normal single (or +-0): the interpreter has the rest */
static void sse_normal_or_bail(Em *em)
{
    struct Bail *b;
    if (FAST_FP) return;
    rlwinm(11, T4, 0, 1, 8);
    addis(11, 11, -0x80);
    lis(12, 0x7F00);
    cmplw(11, 12);
    b = bail_if(em, BO_F, CR_LT);
    b->zero_ok = 1;
}

/* The packed forms (no F3): ADD/MUL/SUB/DIVPS lane by lane as the scalar
 * ones, nothing written until every lane is known good; SHUFPS and
 * UNPCK[LH]PS (all 16 source bytes read, as the interpreter does);
 * CVT(T)PS2PI into an MMX register. */
static void emit_sse_packed(Em *em, const Op *o, int ear)
{
    int op = o->sub, r = o->reg, k;
    switch (op) {
    case 0x14: case 0x15: case 0xC6: {
        int d0, d1, s2, s3;
        sse_src4(em, o, ear);
        if (op == 0xC6) { d0 = o->imm & 3; d1 = (o->imm >> 2) & 3; s2 = (o->imm >> 4) & 3; s3 = (o->imm >> 6) & 3; }
        else if (op == 0x14) { d0 = 0; d1 = 1; s2 = 0; s3 = 1; }
        else { d0 = 2; d1 = 3; s2 = 2; s3 = 3; }
        lwz(11, XO(r, d0), RC);
        lwz(12, XO(r, d1), RC);
        if (op == 0xC6) {                       /* d[i0] d[i1] s[i2] s[i3] */
            stw(11, XO(r, 0), RC);
            stw(12, XO(r, 1), RC);
            stw(T4 + s2, XO(r, 2), RC);
            stw(T4 + s3, XO(r, 3), RC);
        } else {                                /* d s d s, of the low or high halves */
            stw(11, XO(r, 0), RC);
            stw(T4 + s2, XO(r, 1), RC);
            stw(12, XO(r, 2), RC);
            stw(T4 + s3, XO(r, 3), RC);
        }
        return;
    }
    case 0x2C: case 0x2D:                       /* CVTTPS2PI / CVTPS2PI */
        if (op == 0x2D) sse_need_rn(em);
        if (o->mod == 3) {
            lfs(0, XO(o->rm, 0), RC);
            lfs(1, XO(o->rm, 1), RC);
        } else {
            load(4, T4, ear);
            addi(T3, ear, 4);
            load(4, T5, T3);
            stw(T4, FSCR, 1);
            stw(T5, FSCR + 4, 1);
            lfs(0, FSCR, 1);
            lfs(1, FSCR + 4, 1);
        }
        for (k = 0; k < 2; k++) {
            if (op == 0x2C) fctiwz(2, k); else fctiw(2, k);
            stfd(2, FSCR + 8, 1);
            lwz(T4 + k, FSCR + 12, 1);
            lis(0, 0x7FFF);
            ori(0, 0, 0xFFFF);
            cmpw(T4 + k, 0);
            bc_skip1(em, BO_F, CR_EQ);
            lis(T4 + k, -0x8000);               /* too big: the integer indefinite */
        }
        x87_mmx(em, 0);                         /* MMX use: top 0, all valid */
        mm_flush(em, 1);
        stw(T4, MLO(r), RC);
        stw(T5, MHI(r), RC);
        return;
    default:                                    /* ADDPS MULPS SUBPS DIVPS */
        sse_need_rn_arith(em);
        sse_src4(em, o, ear);   /* memory first: a slow path keeps no FPRs */
        for (k = 0; k < 4; k++) stw(T4 + k, FSCR + 4 * k, 1);
        for (k = 0; k < 4; k++) lfs(1 + k, FSCR + 4 * k, 1);
        for (k = 0; k < 4; k++) lfs(5 + k, XO(r, k), RC);
        for (k = 0; k < 4; k++) {
            if (op == 0x58) fadds(0, 5 + k, 1 + k);
            else if (op == 0x59) fmuls(0, 5 + k, 1 + k);
            else if (op == 0x5C) fsubs(0, 5 + k, 1 + k);
            else fdivs(0, 5 + k, 1 + k);
            stfs(0, FSCR, 1);
            lwz(T4, FSCR, 1);
            sse_normal_or_bail(em);
            if (k < 3) mr(T5 + k, T4);
        }
        stw(T5, XO(r, 0), RC);
        stw(T6, XO(r, 1), RC);
        stw(T7, XO(r, 2), RC);
        stw(T4, XO(r, 3), RC);
        return;
    }
}

/* xmm i between its VMX register and X86 (in: X86 to the register) */
static void vsync(Em *em, int i, int in)
{
    li(11, OFF(xmm) + 16 * i);
    if (in) lvx(VXR(i), RC, 11);
    else stvx(VXR(i), RC, 11);
}

/* the permute vectors (16-aligned): SHUFPS by its immediate, then MOVHLPS, MOVLHPS */
static uint8_t s_vperm[258][16] __attribute__((aligned(16)));
static void vperm_init(void)
{
    int imm, l, j;
    for (imm = 0; imm < 256; imm++)
        for (l = 0; l < 4; l++)
            for (j = 0; j < 4; j++)
                s_vperm[imm][4 * l + j] = (uint8_t)((l < 2 ? 0 : 16) + 4 * ((imm >> (2 * l)) & 3) + j);
    for (j = 0; j < 4; j++) {
        /* MOVHLPS d, s: s2 s3 d2 d3 (vperm d, s) */
        s_vperm[256][j] = (uint8_t)(16 + 8 + j); s_vperm[256][4 + j] = (uint8_t)(16 + 12 + j);
        s_vperm[256][8 + j] = (uint8_t)(8 + j);  s_vperm[256][12 + j] = (uint8_t)(12 + j);
        /* MOVLHPS d, s: d0 d1 s0 s1 */
        s_vperm[257][j] = (uint8_t)j;            s_vperm[257][4 + j] = (uint8_t)(4 + j);
        s_vperm[257][8 + j] = (uint8_t)(16 + j); s_vperm[257][12 + j] = (uint8_t)(20 + j);
    }
}
static void vperm_load(Em *em, int vd, int idx)
{
    limm(em, 11, (uint32_t)(uintptr_t)s_vperm[idx]);
    lvx(vd, 0, 11);
}

/* v9 |= the lanes of x the vector unit may not match SSE on as an operand:
 * NaN or infinity, or nonzero below 2^-63 (VTHR: then no sum or product of
 * two operands is denormal). v13 = 0. */
static void vbad_in(Em *em, int x)
{
    vand(4, x, VABS);
    vcmpgtuw(5, VTHR, 4);       /* below the threshold */
    vcmpequw(6, 4, 10);         /* zero */
    vandc(5, 5, 6);
    vand(6, x, VINF);
    vcmpequw(6, 6, VINF);       /* exponent all ones */
    vor(9, 9, 5);
    vor(9, 9, 6);
}

/* The SSE forms that matter to speed, on the vector unit with xmm in
 * v20-v27 (VXR): the moves, the logic, ADD/SUB/MULPS, SHUFPS, UNPCK[LH]PS,
 * MOVHLPS/MOVLHPS. Before, every one went lane by lane through X86 and the
 * frame scratch -- a load-hit-store stall per lane or two on the Xenon, and
 * one title's audio FFT (0x73C88) is little else.
 * The arithmetic is bit-exact where the vector unit and SSE round alike:
 * round to nearest, and no NaN, infinity or denormal among the operands or
 * results (vbad_in's thresholds keep a result of two normal operands
 * normal or an exact zero); the rest, and MXCSR rounding other than
 * nearest, go to the interpreter. An instruction writes its destination
 * only after its last bail. 0: not one of these. */
static int emit_sse_vmx(Em *em, const Op *o, int ear)
{
    int op = o->sub, r = o->reg, d = VXR(o->reg), src;
    if (o->dir) return 0;               /* F3: the scalar forms */
    switch (op) {
    case 0x10: case 0x28:               /* MOVUPS / MOVAPS load: try aligned RAM fast path for both */
        if (o->mod == 3) vor(d, VXR(o->rm), VXR(o->rm));
        else mem_vec(em, 0, d, ear, 1);
        return 1;
    case 0x11: case 0x29: case 0x2B:    /* the stores */
        if (o->mod == 3) { vor(VXR(o->rm), d, d); return 1; }
        mem_vec(em, 1, d, ear, op != 0x11);
        mc_on_store(em, o, 16);
        return 1;
    case 0x12: case 0x16:               /* MOVHLPS / MOVLHPS (the half loads: X86 memory) */
        if (o->mod != 3) return 0;
        vperm_load(em, 1, op == 0x12 ? 256 : 257);
        vperm(d, d, VXR(o->rm), 1);
        return 1;
    case 0x14: case 0x15: case 0xC6: case 0x54: case 0x55: case 0x56: case 0x57:
    case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5F:
        break;
    default:
        return 0;
    }
    if (op == 0x57 && o->mod == 3 && o->rm == r) { vxor(d, d, d); return 1; }
    if (o->mod == 3) src = VXR(o->rm);
    else { mem_vec(em, 0, 7, ear, 1); src = 7; }   /* first: a slow path keeps no volatile VRs */
    switch (op) {
    case 0x14: vmrghw(d, d, src); return 1;     /* d0 s0 d1 s1 */
    case 0x15: vmrglw(d, d, src); return 1;     /* d2 s2 d3 s3 */
    case 0xC6: vperm_load(em, 1, o->imm & 0xFF); vperm(d, d, src, 1); return 1;
    case 0x54: vand(d, d, src); return 1;
    case 0x55: vandc(d, src, d); return 1;
    case 0x56: vor(d, d, src); return 1;
    case 0x57: vxor(d, d, src); return 1;
    default: break;
    }
    /* MINPS / MAXPS: x86 returns second operand if either is NaN or equal */
    if (op == 0x5D || op == 0x5F) {
        if (!FAST_FP) {
            vxor(10, 10, 10);
            vxor(9, 9, 9);
            vbad_in(em, d);
            vbad_in(em, src);
            vcmpequw_(9, 9, 10);
            bail_if(em, BO_F, 24);
        }
        if (op == 0x5D) vcmpgtfp(0, src, d);
        else vcmpgtfp(0, d, src);
        vsel(d, src, d, 0);
        return 1;
    }
    /* ADDPS SUBPS MULPS */
    if (FAST_FP) {
        /* VMX directly, no per-op CR6 stall */
        if (op == 0x58) vaddfp(d, d, src);
        else if (op == 0x5C) vsubfp(d, d, src);
        else vmaddfp(d, d, src, VNEG0);
        return 1;
    }
    lwz(0, OFF(mxcsr), RC);
    andi_(0, 0, 0x6000);
    bail_if(em, BO_F, CR_EQ);
    vxor(10, 10, 10);
    vxor(9, 9, 9);
    vbad_in(em, d);
    vbad_in(em, src);
    if (op == 0x58) vaddfp(8, d, src);
    else if (op == 0x5C) vsubfp(8, d, src);
    else {
        vnor(6, VABS, VABS);                    /* -0.0: a * c + -0 is the product, a zero signed right */
        vmaddfp(8, d, src, 6);
    }
    vand(6, 8, VINF);
    vcmpequw(6, 6, VINF);               /* overflow */
    vor(9, 9, 6);
    vcmpequw_(9, 9, 10);
    bail_if(em, BO_F, 24);              /* CR6: not every lane clear */
    vor(d, 8, 8);
    return 1;
}

/* the xmm registers an SSE instruction left to the X86-memory code uses */
static int sse_xmm_regs(const Op *o)
{
    int m = 0;
    if (o->sub != 0x2C && o->sub != 0x2D) m |= 1 << o->reg;    /* CVT(T)SS2SI / PS2PI: reg is not an xmm */
    if (o->mod == 3 && o->sub != 0x2A) m |= 1 << o->rm;        /* CVTSI2SS: rm is a GPR */
    return m;
}

static void emit_sse_mem(Em *em, const Op *o, int ear);
static void emit_sse(Em *em, const Op *o, int ear)
{
    int m, i;
    if (emit_sse_vmx(em, o, ear))
        return;
    m = sse_xmm_regs(o);
    for (i = 0; i < 8; i++) if (m >> i & 1) vsync(em, i, 0);
    emit_sse_mem(em, o, ear);
    for (i = 0; i < 8; i++) if (m >> i & 1) vsync(em, i, 1);
}

/* the rest, on the xmm registers in X86 (emit_sse stores and reloads them around it) */
static void emit_sse_mem(Em *em, const Op *o, int ear)
{
    int op = o->sub, k, r = o->reg;
    if (!o->dir && (op == 0x14 || op == 0x15 || op == 0xC6 || op == 0x2C || op == 0x2D || op >= 0x58)) {
        emit_sse_packed(em, o, ear);
        return;
    }
    switch (op) {
    case 0x10: case 0x28:
        if (op == 0x10 && o->dir) {                 /* MOVSS load */
            if (o->mod == 3) {
                lwz(T4, XO(o->rm, 0), RC);
                stw(T4, XO(r, 0), RC);
            } else {
                load(4, T4, ear);
                li(T5, 0);
                stw(T4, XO(r, 0), RC);
                for (k = 1; k < 4; k++) stw(T5, XO(r, k), RC);
            }
            break;
        }
        sse_src4(em, o, ear);   /* MOVUPS / MOVAPS load */
        for (k = 0; k < 4; k++) stw(T4 + k, XO(r, k), RC);
        break;
    case 0x11: case 0x29: case 0x2B: {
        int n = op == 0x11 && o->dir ? 1 : 4;       /* MOVSS store, or 4 lanes */
        if (n == 4 && o->mod != 3) {
            for (k = 0; k < 4; k++) lwz(T4 + k, XO(r, k), RC);
            mem_n(em, 1, 4, T4, ear);
            mc_on_store(em, o, 16);
            break;
        }
        for (k = 0; k < n; k++) {
            lwz(T4, XO(r, k), RC);
            if (o->mod == 3) stw(T4, XO(o->rm, k), RC);
            else if (k) { addi(T3, ear, 4 * k); store(4, T4, T3); }
            else store(4, T4, ear);
        }
        if (o->mod != 3) mc_on_store(em, o, 4 * n);
        break;
    }
    case 0x54: case 0x55: case 0x56: case 0x57:
        if (op == 0x57 && o->mod == 3 && o->rm == r) {      /* xorps x,x */
            li(T4, 0);
            for (k = 0; k < 4; k++) stw(T4, XO(r, k), RC);
            break;
        }
        sse_src4(em, o, ear);
        for (k = 0; k < 4; k++) {
            lwz(0, XO(r, k), RC);
            if (op == 0x54) and_(T4 + k, T4 + k, 0);
            else if (op == 0x55) andc(T4 + k, T4 + k, 0);
            else if (op == 0x56) or_(T4 + k, T4 + k, 0);
            else xor_(T4 + k, T4 + k, 0);
            stw(T4 + k, XO(r, k), RC);
        }
        break;
    case 0x2E: case 0x2F:                           /* UCOMISS / COMISS */
        sse_lfs(em, o, 1, ear);
        lfs(0, XO(r, 0), RC);
        if (!o->flive) { em->kind = S_UNKNOWN; break; }
        fcmpu0(0, 1);
        mfcr(12);
        rlwinm(11, 12, 1, 31, 31);                  /* CF: less */
        rlwimi(11, 12, 9, 25, 25);                  /* ZF: equal */
        rlwinm(0, 12, 4, 31, 31);                   /* unordered: ZF PF CF */
        neg(0, 0);
        andi_(0, 0, X86_ZF | X86_PF | X86_CF);
        or_(11, 11, 0);
        lwz(12, OFF(eflags), RC);
        limm(em, 0, ~(uint32_t)X86_STATUS);
        and_(12, 12, 0);
        or_(11, 11, 12);
        ori(11, 11, 2);
        stw(11, OFF(eflags), RC);
        li(LK, 0);
        em->kind = LF_EXACT;
        break;
    case 0x12: case 0x16: {                         /* two lanes in: low (12) or high (16) half */
        int dl = op == 0x12 ? 0 : 2, sl = o->mod == 3 ? (op == 0x12 ? 2 : 0) : 0;
        if (o->mod == 3) {
            sse_lane(em, o, sl, T4, ear);
            sse_lane(em, o, sl + 1, T5, ear);
        } else {
            mem_n(em, 0, 2, T4, ear);
        }
        stw(T4, XO(r, dl), RC);
        stw(T5, XO(r, dl + 1), RC);
        break;
    }
    case 0x13: case 0x17: {                         /* two lanes out to memory */
        int sl = op == 0x13 ? 0 : 2;
        lwz(T4, XO(r, sl), RC);
        lwz(T5, XO(r, sl + 1), RC);
        mem_n(em, 1, 2, T4, ear);
        mc_on_store(em, o, 8);
        break;
    }
    case 0x2A:                                      /* CVTSI2SS: exact double, then one rounding */
        sse_need_rn(em);
        k = rd_rm(em, o, 4, T4, ear);
        xoris(T5, k, 0x8000);
        lis(0, 0x4330);
        stw(0, FSCR, 1);
        lis(0, -0x8000);
        stw(0, FSCR + 4, 1);
        lfd(1, FSCR, 1);                            /* 2^52 + 2^31 */
        stw(T5, FSCR + 4, 1);
        lfd(0, FSCR, 1);
        fsub(0, 0, 1);
        frsp(0, 0);
        stfs(0, FSCR, 1);
        lwz(T4, FSCR, 1);
        stw(T4, XO(r, 0), RC);
        break;
    case 0x2C: case 0x2D:                           /* CVTTSS2SI / CVTSS2SI */
        if (op == 0x2D) sse_need_rn(em);
        sse_lfs(em, o, 0, ear);
        if (op == 0x2C) fctiwz(0, 0); else fctiw(0, 0);
        stfd(0, FSCR, 1);
        lwz(T4, FSCR + 4, 1);
        lis(0, 0x7FFF);
        ori(0, 0, 0xFFFF);
        cmpw(T4, 0);
        bc_skip1(em, BO_F, CR_EQ);
        lis(T4, -0x8000);                           /* too big: the integer indefinite */
        mr(RG(r), T4);
        break;
    case 0x5D: case 0x5F: {                         /* MINSS / MAXSS */
        uint32_t *skip;
        sse_lane(em, o, 0, T4, ear);
        stw(T4, FSCR, 1);
        lfs(1, FSCR, 1);
        lfs(0, XO(r, 0), RC);
        fcmpu0(0, 1);
        skip = em->p; E(0);
        stw(T4, XO(r, 0), RC);
        patch_bc(skip, BO_T, op == 0x5D ? CR_LT : CR_GT, em->p);
        break;
    }
    default: {                                      /* ADDSS MULSS SUBSS DIVSS */
        struct Bail *b;
        sse_need_rn_arith(em);
        sse_lfs(em, o, 1, ear);                     /* the memory operand first: a slow path's call keeps no FPRs */
        lfs(0, XO(r, 0), RC);
        if (op == 0x58) fadds(0, 0, 1);
        else if (op == 0x59) fmuls(0, 0, 1);
        else if (op == 0x5C) fsubs(0, 0, 1);
        else fdivs(0, 0, 1);
        if (FAST_FP) {                              /* unchecked: straight into the register */
            stfs(0, XO(r, 0), RC);
            break;
        }
        stfs(0, FSCR, 1);
        lwz(T4, FSCR, 1);
        /* only a normal result is certain to match (NaN, infinity, tiny: interpreter) */
        rlwinm(11, T4, 0, 1, 8);
        addis(11, 11, -0x80);
        lis(12, 0x7F00);
        cmplw(11, 12);
        b = bail_if(em, BO_F, CR_LT);
        b->zero_ok = 1;
        stw(T4, XO(r, 0), RC);
        break;
    }
    }
}


/* ── MMX lanes in integer registers ──────────────────────────
 * mm registers are host uint64s: MLO/MHI words, lane 0 in the low bits of
 * the low word. A lane of w bits is moved with one rotate-and-mask. */

/* lane k (w bits) of word ws into rd, sign- or zero-extended */
static void lane_get(Em *em, int rd, int ws, int w, int k, int sgn)
{
    rlwinm(rd, ws, (32 - w * k) & 31, 32 - w, 31);
    if (sgn && w == 8) extsb(rd, rd);
    else if (sgn && w == 16) extsh(rd, rd);
}
/* the low w bits of rs into lane k of rd */
static void lane_put(Em *em, int rd, int rs, int w, int k)
{
    rlwimi(rd, rs, w * k, 32 - w - w * k, 31 - w * k);
}
/* lane ks of word rs straight into lane kd of rd */
static void lane_move(Em *em, int rd, int rs, int w, int ks, int kd)
{
    rlwimi(rd, rs, (w * kd - w * ks) & 31, 32 - w - w * kd, 31 - w * kd);
}
/* v to the signed range of w bits, without a branch (temporaries r0, T4, T7) */
static void sat_signed(Em *em, int v, int w)
{
    srawi(T4, v, w - 1);
    addi(T4, T4, 1);                /* 0 or 1 when v fits */
    subfic(T4, T4, 1);              /* CA: it fits */
    subfe(0, 0, 0);                 /* 0 fits, -1 not */
    srawi(T7, v, 31);
    xori_(T7, T7, (1 << (w - 1)) - 1);  /* the bound on v's side */
    andc(v, v, 0);
    and_(T7, T7, 0);
    or_(v, v, T7);
}

/* the element-wise ops: width, and whether lanes are read signed; 0 none */
static int mmx_lane_kind(int op, int *sgn)
{
    *sgn = 0;
    switch (op) {
    case 0xEC: case 0xE8: case 0x64: *sgn = 1; return 8;
    case 0xFC: case 0xF8: case 0xDC: case 0xD8: case 0x74: case 0xDA: case 0xDE: case 0xE0: return 8;
    case 0xED: case 0xE9: case 0x65: case 0xEA: case 0xEE: case 0xE5: case 0xD5: *sgn = 1; return 16;
    case 0xFD: case 0xF9: case 0xDD: case 0xD9: case 0x75: case 0xE3: case 0xE4: return 16;
    case 0x76: case 0x66: return 32;
    }
    return 0;
}

/* lane op: r11 = r11 op r12 */
static void mmx_lane_op(Em *em, int op, int w)
{
    switch (op) {
    case 0xFC: case 0xFD: add(11, 11, 12); break;
    case 0xF8: case 0xF9: subf(11, 12, 11); break;
    case 0xEC: case 0xED: add(11, 11, 12); sat_signed(em, 11, w); break;
    case 0xE8: case 0xE9: subf(11, 12, 11); sat_signed(em, 11, w); break;
    case 0xDC: case 0xDD:                       /* unsigned saturate: any carry out makes all ones */
        add(11, 11, 12);
        rlwinm(0, 11, 32 - w, w, 31);
        neg(0, 0);
        or_(11, 11, 0);
        break;
    case 0xD8: case 0xD9:
        subf(11, 12, 11);
        srawi(0, 11, 31);
        andc(11, 11, 0);
        break;
    case 0x74: case 0x75: case 0x76:
        xor_(11, 11, 12);
        cntlzw(11, 11);
        rlwinm(11, 11, 27, 31, 31);             /* 1: equal */
        neg(11, 11);
        break;
    case 0x64: case 0x65:                       /* lanes sign-extended: b - a cannot overflow */
        subf(11, 11, 12);
        srawi(11, 11, 31);
        break;
    case 0x66:                                  /* a > b signed: as unsigned with the signs flipped */
        xoris(11, 11, 0x8000);
        xoris(0, 12, 0x8000);
        subfc(11, 11, 0);                       /* CA: b' >= a' */
        subfe(11, 11, 11);                      /* -1: a > b */
        break;
    case 0xDA: case 0xEA:                       /* min: a + ((b - a) & (a > b)) */
        subf(T4, 11, 12);
        srawi(0, T4, 31);
        and_(T4, T4, 0);
        add(11, 11, T4);
        break;
    case 0xDE: case 0xEE:                       /* max: b - ((b - a) & (a > b)) */
        subf(T4, 11, 12);
        srawi(0, T4, 31);
        and_(T4, T4, 0);
        subf(11, T4, 12);
        break;
    case 0xE0: case 0xE3:
        add(11, 11, 12);
        addi(11, 11, 1);
        rlwinm(11, 11, 31, 1, 31);
        break;
    case 0xD5: mullw(11, 11, 12); break;
    case 0xE5: mullw(11, 11, 12); srawi(11, 11, 16); break;
    case 0xE4: mullw(11, 11, 12); rlwinm(11, 11, 16, 16, 31); break;
    }
}

/* An MMX op with its source in T5 (low) / T6 (high), destination mm d, in
 * integer registers; 0: not one of these (the C helper has it). */
static int emit_mmx_lanes(Em *em, const Op *o, int d)
{
    int op = o->sub, w, sgn, kw, k, c = o->imm & 0xFF;
    if ((w = mmx_lane_kind(op, &sgn))) {
        for (kw = 0; kw < 2; kw++) {
            lwz(T0, kw ? MHI(d) : MLO(d), RC);
            for (k = 0; k < 32 / w; k++) {
                lane_get(em, 11, T0, w, k, sgn);
                lane_get(em, 12, kw ? T6 : T5, w, k, sgn);
                mmx_lane_op(em, op, w);
                lane_put(em, T1, 11, w, k);
            }
            stw(T1, kw ? MHI(d) : MLO(d), RC);
        }
        return 1;
    }
    switch (op) {
    case 0xF5:                                      /* PMADDWD */
        for (kw = 0; kw < 2; kw++) {
            lwz(T0, kw ? MHI(d) : MLO(d), RC);
            lane_get(em, 11, T0, 16, 0, 1);
            lane_get(em, 12, kw ? T6 : T5, 16, 0, 1);
            mullw(11, 11, 12);
            lane_get(em, T4, T0, 16, 1, 1);
            lane_get(em, T7, kw ? T6 : T5, 16, 1, 1);
            mullw(T4, T4, T7);
            add(T1, 11, T4);
            stw(T1, kw ? MHI(d) : MLO(d), RC);
        }
        return 1;
    case 0x70:                                      /* PSHUFW: T1 low, T2 high */
        for (k = 0; k < 4; k++) {
            int sel = (c >> (2 * k)) & 3;
            lane_move(em, k < 2 ? T1 : T2, sel < 2 ? T5 : T6, 16, sel & 1, k & 1);
        }
        stw(T1, MLO(d), RC);
        stw(T2, MHI(d), RC);
        return 1;
    case 0x60: case 0x61: case 0x68: case 0x69: {  /* PUNPCKL/H BW WD: d's lanes even, the source's odd */
        int n;
        w = op & 1 ? 16 : 8;
        n = 32 / w;
        lwz(T0, op >= 0x68 ? MHI(d) : MLO(d), RC);
        for (k = 0; k < n; k++) {
            lane_move(em, 2 * k < n ? T1 : T2, T0, w, k, (2 * k) % n);
            lane_move(em, 2 * k + 1 < n ? T1 : T2, op >= 0x68 ? T6 : T5, w, k, (2 * k + 1) % n);
        }
        stw(T1, MLO(d), RC);
        stw(T2, MHI(d), RC);
        return 1;
    }
    case 0x63: case 0x67: case 0x6B: {             /* PACKSSWB PACKUSWB PACKSSDW: d's lanes low, the source's high */
        int win = op == 0x6B ? 32 : 16, n = 64 / win;
        lwz(T0, MLO(d), RC);
        lwz(T3, MHI(d), RC);
        for (k = 0; k < 2 * n; k++) {
            int i = k % n, word = k < n ? (i < n / 2 ? T0 : T3) : (i < n / 2 ? T5 : T6);
            lane_get(em, 11, word, win, i % (n / 2), 1);
            if (op == 0x67) {                       /* to 0..255 */
                srawi(0, 11, 31);
                andc(11, 11, 0);
                subfic(0, 11, 255);
                srawi(0, 0, 31);
                or_(11, 11, 0);
            } else {
                sat_signed(em, 11, win / 2);
            }
            lane_put(em, k < n ? T1 : T2, 11, win / 2, i);
        }
        stw(T1, MLO(d), RC);
        stw(T2, MHI(d), RC);
        return 1;
    }
    case 0x71:                                      /* PSRLW PSRAW PSLLW imm */
    case 0x72:                                      /* PSRLD PSRAD PSLLD imm */
        w = op == 0x71 ? 16 : 32;
        if (c >= w) {
            if (o->reg != 4) { li(T1, 0); stw(T1, MLO(d), RC); stw(T1, MHI(d), RC); return 1; }
            c = w - 1;
        }
        for (kw = 0; kw < 2; kw++) {
            lwz(T0, kw ? MHI(d) : MLO(d), RC);
            if (w == 32) {
                if (o->reg == 2) rlwinm(T1, T0, (32 - c) & 31, c, 31);
                else if (o->reg == 4) srawi(T1, T0, c);
                else rlwinm(T1, T0, c, 0, 31 - c);
            } else if (o->reg == 2) {
                rlwinm(T1, T0, (32 - c) & 31, c, 15);
                rlwimi(T1, T0, (32 - c) & 31, 16 + c, 31);
            } else if (o->reg == 4) {
                srawi(T1, T0, c);
                extsh(11, T0);
                srawi(11, 11, c);
                rlwimi(T1, 11, 0, 16, 31);
            } else {
                rlwinm(T1, T0, c, 0, 15 - c);
                rlwimi(T1, T0, c, 16, 31 - c);
            }
            stw(T1, kw ? MHI(d) : MLO(d), RC);
        }
        return 1;
    case 0x73:                                      /* PSRLQ PSLLQ imm: T0 low, T3 high */
        if (!c) return 1;
        if (c >= 64) { li(T1, 0); stw(T1, MLO(d), RC); stw(T1, MHI(d), RC); return 1; }
        lwz(T0, MLO(d), RC);
        lwz(T3, MHI(d), RC);
        if (o->reg == 6) {
            if (c >= 32) { rlwinm(T2, T0, c - 32, 0, 63 - c); li(T1, 0); }
            else {
                rlwinm(T2, T3, c, 0, 31 - c);
                rlwimi(T2, T0, c, 32 - c, 31);
                rlwinm(T1, T0, c, 0, 31 - c);
            }
        } else {
            if (c >= 32) { rlwinm(T1, T3, (64 - c) & 31, c - 32, 31); li(T2, 0); }
            else {
                rlwinm(T1, T0, 32 - c, c, 31);
                rlwimi(T1, T3, 32 - c, 0, c - 1);
                rlwinm(T2, T3, 32 - c, c, 31);
            }
        }
        stw(T1, MLO(d), RC);
        stw(T2, MHI(d), RC);
        return 1;
    }
    return 0;
}

enum {
    MM_VP_PAIR = 0, MM_VP_LO, MM_VP_BSWAP64, MM_VP_MOVD32,
    MM_VP_UNPCKLBW, MM_VP_UNPCKHBW, MM_VP_UNPCKLWD, MM_VP_UNPCKHWD,
    MM_VP_UNPCKLDQ, MM_VP_UNPCKHDQ, MM_VP_MULHI, MM_VP_MULLO, MM_VP_PACK,
    MM_VP_N
};
static const uint8_t s_mm_vperm[MM_VP_N][16] __attribute__((aligned(16))) = {
    { 0,1,2,3,4,5,6,7, 16,17,18,19,20,21,22,23 },          /* PAIR: hi64(A), hi64(B) */
    { 0,1,2,3,4,5,6,7, 24,25,26,27,28,29,30,31 },          /* LO: hi64(A), lo64(B) */
    { 7,6,5,4,3,2,1,0, 7,6,5,4,3,2,1,0 },                  /* BSWAP64 */
    { 16,16,16,16, 3,2,1,0, 16,16,16,16, 16,16,16,16 },    /* MOVD32: 0, bswap32(A[0..3]) */
    { 20,4, 21,5, 22,6, 23,7, 0,0,0,0,0,0,0,0 },           /* UNPCKLBW */
    { 16,0, 17,1, 18,2, 19,3, 0,0,0,0,0,0,0,0 },           /* UNPCKHBW */
    { 20,21, 4,5, 22,23, 6,7, 0,0,0,0,0,0,0,0 },           /* UNPCKLWD */
    { 16,17, 0,1, 18,19, 2,3, 0,0,0,0,0,0,0,0 },           /* UNPCKHWD */
    { 20,21,22,23, 4,5,6,7, 0,0,0,0,0,0,0,0 },             /* UNPCKLDQ */
    { 16,17,18,19, 0,1,2,3, 0,0,0,0,0,0,0,0 },             /* UNPCKHDQ */
    { 0,1, 16,17, 4,5, 20,21, 0,0,0,0,0,0,0,0 },           /* MULHI */
    { 2,3, 18,19, 6,7, 22,23, 0,0,0,0,0,0,0,0 },           /* MULLO */
    { 0,1,2,3, 8,9,10,11, 0,0,0,0,0,0,0,0 },               /* PACK */
};
static uint8_t s_mm_shufw[256][16] __attribute__((aligned(16)));

static void mm_vperm_init(void)
{
    int imm, k;
    for (imm = 0; imm < 256; imm++) {
        memset(s_mm_shufw[imm], 0, 16);
        for (k = 0; k < 4; k++) {
            int sel = (imm >> (2 * k)) & 3;
            int so = 2 * (3 - sel), doff = 2 * (3 - k);
            s_mm_shufw[imm][doff] = (uint8_t)so;
            s_mm_shufw[imm][doff + 1] = (uint8_t)(so + 1);
        }
    }
}

static void mm_load_vpat(Em *em, int vd, const uint8_t *pat)
{
    limm(em, 11, (uint32_t)(uintptr_t)pat);
    clr32(11);
    lvx(vd, 0, 11);
}

static void mm_spill_mask(Em *em, uint8_t mask)
{
    int d;
    for (d = 0; d < 8; d++)
        if ((mask >> d) & 1) {
            li(12, VSPILL_XVF + 16 * d);
            stvx(VMM(d), 1, 12);
        }
}

static void mm_unspill_mask(Em *em, uint8_t mask)
{
    int d;
    for (d = 0; d < 8; d++)
        if ((mask >> d) & 1) {
            li(12, VSPILL_XVF + 16 * d);
            lvx(VMM(d), 1, 12);
        }
}

/* Flush dirty VMX MMX regs in `mask` back to c->mm[0..7]. Uses r11, r12, v0, v1. */
static void mm_flush_mask(Em *em, uint8_t mask, int from_spill)
{
    int p;
    if (!mask) return;
    if (from_spill) {
        for (p = 0; p < 8; p++)
            if ((mask >> p) & 1) {
                li(12, VSPILL_XVF + 16 * p);
                lvx(VMM(p), 1, 12);
            }
    }
    for (p = 0; p < 8; p += 2) {
        int d0 = (mask >> p) & 1, d1 = (mask >> (p + 1)) & 1;
        if (!d0 && !d1) continue;
        if (d0 && d1) {
            mm_load_vpat(em, 1, s_mm_vperm[MM_VP_PAIR]);
            vperm(0, VMM(p), VMM(p + 1), 1);
        } else if (d0) {
            li(12, OFF(mm) + 8 * p);
            lvx(0, RC, 12);
            mm_load_vpat(em, 1, s_mm_vperm[MM_VP_LO]);
            vperm(0, VMM(p), 0, 1);
        } else {
            li(12, OFF(mm) + 8 * p);
            lvx(0, RC, 12);
            mm_load_vpat(em, 1, s_mm_vperm[MM_VP_PAIR]);
            vperm(0, 0, VMM(p + 1), 1);
        }
        li(12, OFF(mm) + 8 * p);
        stvx(0, RC, 12);
    }
}

static void mm_flush(Em *em, int clear_live)
{
    if (em->xc.mm_dirty) {
        mm_flush_mask(em, em->xc.mm_dirty, 0);
        em->xc.mm_dirty = 0;
        em->xsnap.mm_dirty = 0;
    }
    if (clear_live) {
        em->xc.mm_live = 0;
        em->xsnap.mm_live = 0;
    }
}

static void mm_load(Em *em, int d)
{
    uint8_t bit = (uint8_t)(1u << d);
    if (em->xc.mm_live & bit)
        return;
    li(11, OFF(mm) + 8 * (d & ~1));
    lvx(VMM(d), RC, 11);
    if (d & 1)
        vsldoi(VMM(d), VMM(d), VMM(d), 8);
    em->xc.mm_live |= bit;
    em->xsnap.mm_live |= bit;
}

/* Read 4 or 8 guest LE bytes at [ra] into VMX register `vd` (big-endian uint64 in bytes 0..7). */
static void mem_mm_rd(Em *em, int vd, int ra, int sz)
{
    struct Stub *s = &em->st[em->nst++];
    s->xc = em->xsnap;
    s->cr1 = 0;
    em->xst += x87_flush_words(&s->xc) + 48;
    if (s_ram_ok) {
        addis(0, ra, -1);
        rlwinm(12, 0, 16, 16, 31);
        cmplwi(12, 0x03FE);
        s->br = em->p;
        E(0);
        if (PPC64) {
            rlwinm(12, ra, 0, 0, 31);
            lvx(0, RRAM, 12);
            addi(11, 12, sz - 1);
            lvx(1, RRAM, 11);
            lvsl(2, RRAM, 12);
        } else {
            lvx(0, RRAM, ra);
            addi(11, ra, sz - 1);
            lvx(1, RRAM, 11);
            lvsl(2, RRAM, ra);
        }
        vperm(0, 0, 1, 2);
        s->ram = 1;
    } else {
        rlwinm(12, ra, 22, 10, 29);
        lwzx(11, RPT, 12);
        addi(0, ra, sz - 1);
        xor_(0, 0, ra);
        rlwinm(0, 0, 22, 29, 29);
        or_(0, 0, 11);
        andi_(0, 0, 1 | 4);
        s->br = em->p;
        E(0);
        rlwinm(11, 11, 0, 0, 29);
        add(12, 11, ra);
        clr32(12);
        lvx(0, 0, 12);
        addi(11, 12, sz - 1);
        lvx(1, 0, 11);
        lvsl(2, 0, 12);
        vperm(0, 0, 1, 2);
        s->ram = 0;
    }
    s->back = em->p;
    if (sz == 8) {
        mm_load_vpat(em, 1, s_mm_vperm[MM_VP_BSWAP64]);
        vperm(vd, 0, 0, 1);
    } else {
        vxor(1, 1, 1);
        mm_load_vpat(em, 2, s_mm_vperm[MM_VP_MOVD32]);
        vperm(vd, 0, 1, 2);
    }
    s->store = 0;
    s->sz = (uint8_t)sz;
    s->ra = (uint8_t)ra;
    s->rv = 0;
    s->n = (uint8_t)(sz / 4);
    s->vec = sz == 8 ? 5 : 6;
    s->eip = em->eip;
    s->k = (uint8_t)em->k;
}

/* VMX128-accelerated MMX path (when s_gen_fv <= 0). Returns 1 if handled. */
static int emit_mmx_vmx(Em *em, const Op *o, int ear)
{
    int op = o->sub, r = o->reg;
    if (op == 0x77) {                               /* EMMS */
        mm_flush(em, 1);
        x87_mmx(em, 1);
        return 1;
    }
    x87_mmx(em, 0);
    if (!o->dir) {
        switch (op) {
        case 0x6E:                                  /* MOVD mm, r/m32 */
            if (o->mod == 3) {
                li(0, 0);
                stw(0, FSCR, 1);
                stw(RG(o->rm), FSCR + 4, 1);
                li(11, FSCR);
                lvx(VMM(r), 1, 11);
            } else {
                mem_mm_rd(em, VMM(r), ear, 4);
            }
            em->xc.mm_live |= (uint8_t)(1u << r);
            em->xc.mm_dirty |= (uint8_t)(1u << r);
            return 1;
        case 0x7E:                                  /* MOVD r/m32, mm */
            mm_load(em, r);
            li(11, FSCR);
            stvx(VMM(r), 1, 11);
            lwz(T4, FSCR + 4, 1);
            wr_rm(em, o, 4, T4, ear);
            return 1;
        case 0x6F:                                  /* MOVQ mm, mm/m64 */
            if (o->mod == 3) {
                if (o->rm != r) {
                    mm_load(em, o->rm);
                    vor(VMM(r), VMM(o->rm), VMM(o->rm));
                    em->xc.mm_live |= (uint8_t)(1u << r);
                    em->xc.mm_dirty |= (uint8_t)(1u << r);
                }
            } else {
                mem_mm_rd(em, VMM(r), ear, 8);
                em->xc.mm_live |= (uint8_t)(1u << r);
                em->xc.mm_dirty |= (uint8_t)(1u << r);
            }
            return 1;
        case 0x7F: case 0xE7:                       /* MOVQ mm/m64, mm; MOVNTQ */
            mm_load(em, r);
            if (o->mod == 3) {
                if (o->rm != r) {
                    vor(VMM(o->rm), VMM(r), VMM(r));
                    em->xc.mm_live |= (uint8_t)(1u << o->rm);
                    em->xc.mm_dirty |= (uint8_t)(1u << o->rm);
                }
            } else {
                li(11, FSCR);
                stvx(VMM(r), 1, 11);
                lwz(T5, FSCR, 1);
                lwz(T4, FSCR + 4, 1);
                mem_n(em, 1, 2, T4, ear);
                mc_on_store(em, o, 8);
            }
            return 1;
        case 0x62: case 0x6A: {                     /* PUNPCKLDQ / PUNPCKHDQ */
            int src = 3;
            if (o->mod == 3) { mm_load(em, o->rm); src = VMM(o->rm); }
            else mem_mm_rd(em, 3, ear, 8);
            mm_load(em, r);
            mm_load_vpat(em, 1, s_mm_vperm[op == 0x62 ? MM_VP_UNPCKLDQ : MM_VP_UNPCKHDQ]);
            vperm(VMM(r), VMM(r), src, 1);
            em->xc.mm_dirty |= (uint8_t)(1u << r);
            return 1;
        }
        }
        return 0;
    }
    /* o->dir == 1: arithmetic / unpack / pack / shift imm / pshufw */
    if (op >= 0x71 && op <= 0x73) {
        int d = o->rm, c = o->imm & 0xFF;
        if (!c) return 1;
        if (op == 0x71) {
            if (c >= 16) {
                if (r != 4) {
                    vxor(VMM(d), VMM(d), VMM(d));
                    em->xc.mm_live |= (uint8_t)(1u << d);
                    em->xc.mm_dirty |= (uint8_t)(1u << d);
                    return 1;
                }
                c = 15;
            }
            mm_load(em, d);
            vspltish(0, c);
            if (r == 2) vsrh(VMM(d), VMM(d), 0);
            else if (r == 4) vsrah(VMM(d), VMM(d), 0);
            else vslh(VMM(d), VMM(d), 0);
            em->xc.mm_dirty |= (uint8_t)(1u << d);
            return 1;
        }
        if (op == 0x72) {
            if (c >= 32) {
                if (r != 4) {
                    vxor(VMM(d), VMM(d), VMM(d));
                    em->xc.mm_live |= (uint8_t)(1u << d);
                    em->xc.mm_dirty |= (uint8_t)(1u << d);
                    return 1;
                }
                c = 31;
            }
            mm_load(em, d);
            if (c < 16) vspltisw(0, c);
            else if (c == 31) vspltisw(0, -1);
            else { vspltisw(0, 15); vspltisw(1, c - 15); vadduwm(0, 0, 1); }
            if (r == 2) vsrw(VMM(d), VMM(d), 0);
            else if (r == 4) vsraw(VMM(d), VMM(d), 0);
            else vslw(VMM(d), VMM(d), 0);
            em->xc.mm_dirty |= (uint8_t)(1u << d);
            return 1;
        }
        /* 0x73: PSRLQ (r==2) / PSLLQ (r==6) */
        if (c >= 64) {
            vxor(VMM(d), VMM(d), VMM(d));
            em->xc.mm_live |= (uint8_t)(1u << d);
            em->xc.mm_dirty |= (uint8_t)(1u << d);
            return 1;
        }
        mm_load(em, d);
        vxor(1, 1, 1);
        mm_load_vpat(em, 2, s_mm_vperm[MM_VP_PAIR]);
        vperm(0, VMM(d), 1, 2);                     /* bytes 0..7 = mm[d], bytes 8..15 = 0 */
        {
            int bs = c >> 3, bsh = c & 7;
            if (r == 6) {
                if (bs) vsldoi(0, 0, 1, bs);
                if (bsh) { vspltisb(2, bsh); vsl(0, 0, 2); }
            } else {
                if (bs) vsldoi(0, 1, 0, 16 - bs);
                if (bsh) { vspltisb(2, bsh); vsr(0, 0, 2); }
            }
        }
        vor(VMM(d), 0, 0);
        em->xc.mm_dirty |= (uint8_t)(1u << d);
        return 1;
    }
    /* Check if this opcode is supported in VMX before loading operands */
    switch (op) {
    case 0x60: case 0x61: case 0x63: case 0x64: case 0x65: case 0x66: case 0x67:
    case 0x68: case 0x69: case 0x6B: case 0x70: case 0x74: case 0x75: case 0x76:
    case 0xD5: case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD:
    case 0xDE: case 0xDF: case 0xE0: case 0xE3: case 0xE4: case 0xE5: case 0xE8:
    case 0xE9: case 0xEA: case 0xEB: case 0xEC: case 0xED: case 0xEE: case 0xEF:
    case 0xF5: case 0xF8: case 0xF9: case 0xFA: case 0xFC: case 0xFD: case 0xFE:
        break;
    default:
        mm_flush(em, 1);
        return 0;
    }
    {
        int d = r, src = 3;
        if (op == 0xEF && o->mod == 3 && o->rm == d) {  /* PXOR mm, mm -> zero */
            vxor(VMM(d), VMM(d), VMM(d));
            em->xc.mm_live |= (uint8_t)(1u << d);
            em->xc.mm_dirty |= (uint8_t)(1u << d);
            return 1;
        }
        if (o->mod == 3) { mm_load(em, o->rm); src = VMM(o->rm); }
        else mem_mm_rd(em, 3, ear, 8);
        if (op == 0x70) {                               /* PSHUFW: overwrites d */
            mm_load_vpat(em, 1, s_mm_shufw[o->imm & 0xFF]);
            vperm(VMM(d), src, src, 1);
            em->xc.mm_live |= (uint8_t)(1u << d);
            em->xc.mm_dirty |= (uint8_t)(1u << d);
            return 1;
        }
        mm_load(em, d);
        switch (op) {
        case 0xFC: vaddubm(VMM(d), VMM(d), src); break;
        case 0xFD: vadduhm(VMM(d), VMM(d), src); break;
        case 0xFE: vadduwm(VMM(d), VMM(d), src); break;
        case 0xF8: vsububm(VMM(d), VMM(d), src); break;
        case 0xF9: vsubuhm(VMM(d), VMM(d), src); break;
        case 0xFA: vsubuwm(VMM(d), VMM(d), src); break;
        case 0xEC: vaddsbs(VMM(d), VMM(d), src); break;
        case 0xED: vaddshs(VMM(d), VMM(d), src); break;
        case 0xE8: vsubsbs(VMM(d), VMM(d), src); break;
        case 0xE9: vsubshs(VMM(d), VMM(d), src); break;
        case 0xDC: vaddubs(VMM(d), VMM(d), src); break;
        case 0xDD: vadduhs(VMM(d), VMM(d), src); break;
        case 0xD8: vsububs(VMM(d), VMM(d), src); break;
        case 0xD9: vsubuhs(VMM(d), VMM(d), src); break;
        case 0x74: vcmpequb(VMM(d), VMM(d), src); break;
        case 0x75: vcmpequh(VMM(d), VMM(d), src); break;
        case 0x76: vcmpequw(VMM(d), VMM(d), src); break;
        case 0x64: vcmpgtsb(VMM(d), VMM(d), src); break;
        case 0x65: vcmpgtsh(VMM(d), VMM(d), src); break;
        case 0x66: vcmpgtsw(VMM(d), VMM(d), src); break;
        case 0xDA: vminub(VMM(d), VMM(d), src); break;
        case 0xDE: vmaxub(VMM(d), VMM(d), src); break;
        case 0xEA: vminsh(VMM(d), VMM(d), src); break;
        case 0xEE: vmaxsh(VMM(d), VMM(d), src); break;
        case 0xE0: vavgub(VMM(d), VMM(d), src); break;
        case 0xE3: vavguh(VMM(d), VMM(d), src); break;
        case 0xDB: vand(VMM(d), VMM(d), src); break;
        case 0xDF: vandc(VMM(d), src, VMM(d)); break;
        case 0xEB: vor(VMM(d), VMM(d), src); break;
        case 0xEF: vxor(VMM(d), VMM(d), src); break;
        case 0xD5:                                      /* PMULLW */
            vmulesh(0, VMM(d), src);
            vmulosh(1, VMM(d), src);
            mm_load_vpat(em, 2, s_mm_vperm[MM_VP_MULLO]);
            vperm(VMM(d), 0, 1, 2);
            break;
        case 0xE5:                                      /* PMULHW */
            vmulesh(0, VMM(d), src);
            vmulosh(1, VMM(d), src);
            mm_load_vpat(em, 2, s_mm_vperm[MM_VP_MULHI]);
            vperm(VMM(d), 0, 1, 2);
            break;
        case 0xE4:                                      /* PMULHUW */
            vmuleuh(0, VMM(d), src);
            vmulouh(1, VMM(d), src);
            mm_load_vpat(em, 2, s_mm_vperm[MM_VP_MULHI]);
            vperm(VMM(d), 0, 1, 2);
            break;
        case 0xF5:                                      /* PMADDWD */
            vmulesh(0, VMM(d), src);
            vmulosh(1, VMM(d), src);
            vadduwm(VMM(d), 0, 1);
            break;
        case 0x60: case 0x61: case 0x68: case 0x69: {
            int vp = op == 0x60 ? MM_VP_UNPCKLBW : op == 0x61 ? MM_VP_UNPCKLWD
                   : op == 0x68 ? MM_VP_UNPCKHBW : MM_VP_UNPCKHWD;
            mm_load_vpat(em, 1, s_mm_vperm[vp]);
            vperm(VMM(d), VMM(d), src, 1);
            break;
        }
        case 0x63: case 0x67: case 0x6B:
            if (op == 0x63) vpkshss(0, src, VMM(d));
            else if (op == 0x67) vpkshus(0, src, VMM(d));
            else vpkswss(0, src, VMM(d));
            mm_load_vpat(em, 1, s_mm_vperm[MM_VP_PACK]);
            vperm(VMM(d), 0, 0, 1);
            break;
        }
        em->xc.mm_dirty |= (uint8_t)(1u << d);
        return 1;
    }
}

static void x87_ensure_mode(Em *em, int want_fv);
static void emit_mmx(Em *em, const Op *o, int ear)
{
    int op = o->sub, r = o->reg;
    x87_ensure_mode(em, 0);                         /* MMX uses v12-v19: ensure x87 is in FPRs */
    if (s_gen_fv <= 0 && emit_mmx_vmx(em, o, ear))
        return;
    if (op == 0x77) {                               /* EMMS */
        x87_mmx(em, 1);
        return;
    }
    x87_mmx(em, 0);                                 /* MMX use: top 0, all valid */
    if (o->dir) {                                   /* arithmetic: source in T5 (low), T6 (high) */
        int d = op >= 0x71 && op <= 0x73 ? o->rm : r;
        if (op >= 0x71 && op <= 0x73) { li(T5, 0); li(T6, 0); }
        else if (o->mod == 3) { lwz(T5, MLO(o->rm), RC); lwz(T6, MHI(o->rm), RC); }
        else mem_n(em, 0, 2, T5, ear);
        if (op == 0xDB || op == 0xDF || op == 0xEB || op == 0xEF || op == 0xFE || op == 0xFA) {
            int k, off;
            for (k = 0; k < 2; k++) {
                off = k ? MHI(d) : MLO(d);
                lwz(T4, off, RC);
                if (op == 0xDB) and_(T4, T4, T5 + k);
                else if (op == 0xDF) andc(T4, T5 + k, T4);
                else if (op == 0xEB) or_(T4, T4, T5 + k);
                else if (op == 0xEF) xor_(T4, T4, T5 + k);
                else if (op == 0xFE) add(T4, T4, T5 + k);
                else subf(T4, T5 + k, T4);
                stw(T4, off, RC);
            }
            return;
        }
        if (emit_mmx_lanes(em, o, d))
            return;
        if (s_gen_fv > 0) {
            int k;
            for (k = 0; k < 8; k++) { li(12, VSPILL + 16 * k); stvx(XVF + k, 1, 12); }
        }
        limm(em, 4, (uint32_t)op | (uint32_t)d << 8 | (uint32_t)o->reg << 12 | (o->imm & 0xFF) << 16);
        mr(5, T5);
        mr(6, T6);
        mr(3, RC);
        call_helper(em, H_MMX);                     /* temporaries are dead between instructions */
        mc_kill_all(em);
        if (s_gen_fv > 0) {
            int k;
            for (k = 0; k < 8; k++) { li(12, VSPILL + 16 * k); lvx(XVF + k, 1, 12); }
        }
        return;
    }
    switch (op) {
    case 0x6E:                                      /* MOVD mm, r/m32 */
        stw(rd_rm(em, o, 4, T4, ear), MLO(r), RC);
        li(0, 0);
        stw(0, MHI(r), RC);
        break;
    case 0x7E:                                      /* MOVD r/m32, mm */
        lwz(T4, MLO(r), RC);
        wr_rm(em, o, 4, T4, ear);
        break;
    case 0x6F:                                      /* MOVQ mm, mm/m64 */
        if (o->mod == 3) { lwz(T4, MLO(o->rm), RC); lwz(T5, MHI(o->rm), RC); }
        else mem_n(em, 0, 2, T4, ear);
        stw(T4, MLO(r), RC);
        stw(T5, MHI(r), RC);
        break;
    case 0x7F: case 0xE7:                           /* MOVQ mm/m64, mm; MOVNTQ */
        lwz(T4, MLO(r), RC);
        lwz(T5, MHI(r), RC);
        if (o->mod == 3) { stw(T4, MLO(o->rm), RC); stw(T5, MHI(o->rm), RC); }
        else { mem_n(em, 1, 2, T4, ear); mc_on_store(em, o, 8); }
        break;
    default:                                        /* PUNPCKLDQ / PUNPCKHDQ */
        if (o->mod == 3) { lwz(T4, MLO(o->rm), RC); lwz(T5, MHI(o->rm), RC); }
        else mem_n(em, 0, 2, T4, ear);
        if (op == 0x62) {
            stw(T4, MHI(r), RC);
        } else {
            lwz(T6, MHI(r), RC);
            stw(T6, MLO(r), RC);
            stw(T5, MHI(r), RC);
        }
        break;
    }
}

/* ── x87 ─────────────────────────────────────────────────────
 * T6 holds TOP. The fast path needs round-to-nearest; precision control
 * single takes single-precision operations on operands a single holds, with a
 * normal result (then one rounding of the exact result, as the interpreter's
 * round24); double and extended take double operations. NaNs, empty
 * registers and the rest go to the interpreter. */
/* ── The x87 stack in registers ──────────────────────────────
 * Inside JIT code the stack lives in f14-f21 by stack position, TOP in r14,
 * and r15 holds the empty bits (0-7) and the exact-fild bits (8-15) by
 * stack position too; X86's st/fpu_top/fempty/fint_ok are stale meanwhile.
 * The entry loads them, the exit stores them back (x87_load_all,
 * x87_store_all), and so does anything in between that runs C code reading
 * them (the interpreter's single step). Before, every x87 instruction loaded
 * TOP, the empty bits and its operands from X86 and stored them back, and
 * the next loaded them again: a load-hit-store stall or several apiece on
 * the Xenon, and one title's audio decode is x87 loops.
 *
 * Within a block a push or pop is free: em->xc.rot says where the stack has
 * turned to -- ST(k) is in slot (k + rot) & 7, f14 + slot and r15 bit slot,
 * and TOP is r14 + rot. Block ends, the interpreter's step, and every bail
 * or fault on the way out (with the rot at that instruction's start) turn it
 * back (x87_norm): eight register moves at most, no memory. An instruction
 * changes the stack only after its last bail. */
#define XF 14                   /* f14-f21 */
#define XTOP 14                 /* r14: TOP */
#define XBITS 15                /* r15: empty bits 0-7, exact-fild bits 8-15, single bits 16-23 */
#define XMIN 22                 /* f22: 2^-126 */
#define XINF 23                 /* f23: +infinity */
#define XZERO 24                /* f24: 0 */

static int x87_flush_words(const struct XC *x)
{
    return (x->rot ? 32 : 0) + ((x->xb_clr || x->xb_set) ? 6 : 0) + (x->mm_live ? 128 : 0);
}

static void x87_bits_upd(struct XC *xc, uint32_t clr, uint32_t set)
{
    xc->xb_clr |= clr | set;
    xc->xb_set = (xc->xb_set & ~clr) | set;
}
/* apply pending XBITS (r15) updates without modifying x */
static void x87_emit_bits(Em *em, const struct XC *x)
{
    uint32_t clr = x->xb_clr & ~x->xb_set;
    uint32_t set = x->xb_set;
    if (clr) {
        limm(em, 0, clr);
        andc(XBITS, XBITS, 0);
    }
    if (set & 0xFFFFu)
        ori(XBITS, XBITS, (int)(set & 0xFFFFu));
    if (set >> 16)
        oris(XBITS, XBITS, (int)(set >> 16));
}
static void x87_sync_bits(Em *em)
{
    if (!em->xc.xb_clr && !em->xc.xb_set) return;
    x87_emit_bits(em, &em->xc);
    em->xc.xb_clr = em->xc.xb_set = 0;
}

/* r_out = the byte at bit 0 of r_in rotated right by rot within 8 bits */
static void x87_rotr8(Em *em, int rd, int rs, int rot)
{
    rlwinm(rd, rs, 0, 24, 31);
    rlwimi(rd, rd, 8, 16, 23);
    rlwinm(rd, rd, 32 - rot, 24, 31);
}
static void x87_ensure_mode(Em *em, int want_fv)
{
    if (s_gen_hyb <= 0 || em->fv_checked)
        return;
    cmpwi(XBITS, 0);
    bc_skip1(em, want_fv ? BO_T : BO_F, CR_LT);
    bl_to(em, want_fv ? s_dbl_to_fv : s_fv_to_dbl);
    em->fv_checked = 1;
}
/* the code that flushes pending XBITS and turns the stack back to rot 0; x unchanged */
static void x87_flush(Em *em, const struct XC *x)
{
    int rot = x->rot, start, k, g, len;
    int fv = USE_FV(em);
    x87_emit_bits(em, x);
    if (!rot) return;
    /* f14/v12 + k = + ((k + rot) & 7): cycles of the permutation */
    for (g = rot, len = 8; g; ) { int t = len % g; len = g; g = t; }   /* len = gcd(rot, 8) */
    for (start = 0; start < len; start++) {
        if (fv) vor(11, XVF + start, XVF + start);
        else fmr(13, XF + start);
        k = start;
        for (;;) {
            int next = (k + rot) & 7;
            if (next == start) {
                if (fv) vor(XVF + k, 11, 11);
                else fmr(XF + k, 13);
                break;
            }
            if (fv) vor(XVF + k, XVF + next, XVF + next);
            else fmr(XF + k, XF + next);
            k = next;
        }
    }
    x87_rotr8(em, 11, XBITS, rot);
    rlwinm(12, XBITS, 24, 24, 31);
    x87_rotr8(em, 12, 12, rot);
    rlwimi(11, 12, 8, 16, 23);
    rlwinm(12, XBITS, 16, 24, 31);
    x87_rotr8(em, 12, 12, rot);
    rlwimi(11, 12, 16, 8, 15);
    mr(XBITS, 11);
    if (fv && s_gen_hyb > 0)
        oris(XBITS, XBITS, 0x8000);
    addi(XTOP, XTOP, rot);
    rlwinm(XTOP, XTOP, 0, 29, 31);
}
static void x87_stub_flush(Em *em, const struct XC *x) { x87_flush(em, x); }
static uint8_t rotr8c(unsigned m, int r) { m &= 0xFF; return (uint8_t)((m >> r | m << (8 - r)) & 0xFF); }
/* turn the stack back to rot 0 now (code, and the translator's view) */
static void x87_norm(Em *em)
{
    int r = em->xc.rot;
    if (!r && !em->xc.xb_clr && !em->xc.xb_set) return;
    x87_flush(em, &em->xc);
    if (r) {
        em->xc.full = rotr8c(em->xc.full, r);
        em->xc.empty = rotr8c(em->xc.empty, r);
        em->xc.sgl = rotr8c(em->xc.sgl, r);
        em->xc.rot = 0;
    }
    em->xc.xb_clr = em->xc.xb_set = 0;
    em->xsnap.rot = 0;          /* the same state: a later bail in this instruction needs no turn */
    em->xsnap.xb_clr = em->xsnap.xb_set = 0;
    em->xsnap.full = em->xc.full;
    em->xsnap.empty = em->xc.empty;
    em->xsnap.sgl = em->xc.sgl;
}
/* X86 into the registers (rot 0): r11, r12, r0 only */
static void x87_load_all(Em *em)
{
    int k;
    lwz(XTOP, OFF(fpu_top), RC);
    for (k = 0; k < 8; k++) {
        addi(11, XTOP, k);
        rlwinm(11, 11, 3, 26, 28);
        addi(11, 11, OFF(st));
        if (s_gen_fv > 0) {
            lfdx(0, RC, 11);
            frsp(0, 0);
            stfs(0, FSCR, 1);
            li(11, FSCR);
            lvewx(XVF + k, 1, 11);
            vspltw(XVF + k, XVF + k, 0);
        } else {
            lfdx(XF + k, RC, 11);
        }
    }
    /* by position: (bits | bits << 8) >> TOP */
    lbz(11, OFF(fempty), RC);
    rlwimi(11, 11, 8, 16, 23);
    srw(11, 11, XTOP);
    rlwinm(11, 11, 0, 24, 31);
    lbz(12, OFF(fint_ok), RC);
    rlwimi(12, 12, 8, 16, 23);
    srw(12, 12, XTOP);
    rlwimi(11, 12, 8, 16, 23);
    mr(XBITS, 11);
}
/* the registers (rot 0) into X86: r11, r12, r0 only */
static void x87_store_all(Em *em)
{
    int k;
    if (s_gen_hyb > 0) {
        uint32_t *br_dbl;
        cmpwi(XBITS, 0);
        br_dbl = em->p; E(0);
        for (k = 0; k < 8; k++) {
            li(11, FSCR);
            stvewx(XVF + k, 1, 11);
            lfs(XF + k, FSCR, 1);
        }
        rlwinm(XBITS, XBITS, 0, 1, 31);
        patch_bc(br_dbl, BO_F, CR_LT, em->p);
    }
    for (k = 0; k < 8; k++) {
        if (s_gen_fv > 0) {
            li(11, FSCR);
            stvewx(XVF + k, 1, 11);
            lfs(0, FSCR, 1);
        }
        addi(11, XTOP, k);
        rlwinm(11, 11, 3, 26, 28);
        addi(11, 11, OFF(st));
        stfdx(s_gen_fv > 0 ? 0 : XF + k, RC, 11);
    }
    /* physical: ((bits | bits << 8) << TOP) >> 8 */
    rlwinm(11, XBITS, 0, 24, 31);
    rlwimi(11, 11, 8, 16, 23);
    slw(11, 11, XTOP);
    rlwinm(11, 11, 24, 24, 31);
    stb(11, OFF(fempty), RC);
    rlwinm(12, XBITS, 24, 24, 31);
    rlwimi(12, 12, 8, 16, 23);
    slw(12, 12, XTOP);
    rlwinm(12, 12, 24, 24, 31);
    stb(12, OFF(fint_ok), RC);
    stw(XTOP, OFF(fpu_top), RC);
}
/* an MMX instruction: TOP 0 and every register valid (EMMS: all empty).
 * TOP already 0 (MMX code runs that way): the bits only, once per block. */
static void x87_mmx(Em *em, int emms)
{
    if (emms) {
        x87_norm(em);
        ori(XBITS, XBITS, 0xFF);
        em->xc.empty = 0xFF;
        em->xc.full = 0;
        em->xc.sgl = 0;
        em->xc.mmx = 0;
        return;
    }
    if (em->xc.mmx)
        return;
    x87_norm(em);
    cmpwi(XTOP, 0);
    bc_skip1(em, BO_T, CR_EQ);
    bl_to(em, s_mmx_top0);
    rlwinm(XBITS, XBITS, 0, 16, 23);    /* all valid; the exact-fild bits stay */
    em->xc.full = 0xFF;
    em->xc.empty = 0;
    em->xc.sgl = 0;
    em->xc.mmx = 1;
    em->xsnap = em->xc;
}
/* check ST(k) is non-empty and return its physical slot (FPR XF + s) */
static int x87_slot(Em *em, int k)
{
    int s = (em->xc.rot + k) & 7;
    unsigned b = 1u << s;
    if (em->xc.empty & b) {
        bail_if(em, 20, 0);             /* emptied in this block: always the interpreter */
        return s;
    }
    if (!(em->xc.full & b)) {
        andi_(0, XBITS, b);
        bail_if(em, BO_F, CR_EQ);
        em->xc.full |= (uint8_t)b;
    }
    return s;
}
/* mark slot for ST(k) full, not exact-fild, and update single bit lazily */
static void x87_mark_set(Em *em, int k, int is_sgl)
{
    int s = (em->xc.rot + k) & 7;
    uint32_t clr = (1u << s) | (1u << (8 + s)) | (is_sgl ? 0u : (1u << (16 + s)));
    uint32_t set = is_sgl ? (1u << (16 + s)) : 0u;
    x87_bits_upd(&em->xc, clr, set);
    em->xc.full |= (uint8_t)(1u << s);
    em->xc.empty &= (uint8_t)~(1u << s);
    em->xc.mmx = 0;
    if (is_sgl) em->xc.sgl |= (uint8_t)(1u << s);
    else em->xc.sgl &= (uint8_t)~(1u << s);
}
/* the value stays (and goes back to X86): MMX reads a popped register's bits */
static void x87_pop(Em *em)
{
    int s = em->xc.rot;
    x87_bits_upd(&em->xc, 0, 1u << s);
    em->xc.empty |= (uint8_t)(1u << s);
    em->xc.full &= (uint8_t)~(1u << s);
    em->xc.sgl &= (uint8_t)~(1u << s);
    em->xc.mmx = 0;
    em->xc.rot = (uint8_t)((em->xc.rot + 1) & 7);
}
static void x87_free(Em *em, int k)
{
    int s = (em->xc.rot + k) & 7;
    x87_bits_upd(&em->xc, 0, 1u << s);
    em->xc.empty |= (uint8_t)(1u << s);
    em->xc.full &= (uint8_t)~(1u << s);
    em->xc.sgl &= (uint8_t)~(1u << s);
    em->xc.mmx = 0;
}
/* once a block (FLDCW ends one): the fast path needs round-to-nearest, and
 * the precision the block was translated for (translate: the one X86 had
 * then; another sends the block's x87 code to the interpreter, which runs
 * one instruction and enters the JIT again at a block of its own) */
static void x87_begin(Em *em)
{
    lhz(0, OFF(fcw), RC);
    if (USE_FV(em)) {
        andi_(0, 0, 0x0C00);            /* FV mode: round-to-nearest only */
        bail_if(em, BO_F, CR_EQ);
    } else if (em->xsingle) {
        andi_(0, 0, 0x0F00);
        bail_if(em, BO_F, CR_EQ);
    } else {
        andi_(11, 0, 0x0C00);
        bail_if(em, BO_F, CR_EQ);
        andi_(0, 0, 0x0300);
        bail_if(em, BO_T, CR_EQ);
    }
    em->xc.fcw = 1;
}
/* the constants the x87 code compares and loads: 2^-126 (the least normal
 * single), +infinity, 0, 1, 2^52 + 2^31 (FILD's), plus D9/5 constants */
static const double s_x87k[10] = {
    0x1p-126, __builtin_inf(), 0.0, 1.0, 0x1.00000800p52,
    3.321928094887362348, 1.442695040888963407, 3.141592653589793116,
    0.301029995663981199, 0.693147180559945286
};
#define X87K(i) (8 * (i))
static void x87_end(Em *em) { mm_flush(em, 1); x87_norm(em); }

/* bail when fr is a NaN */
static void x87_not_nan(Em *em, int fr)
{
    if (FAST_FP) return;
    fcmpu0(fr, fr);
    bail_if(em, BO_F, CR_EQ);
}
/* f0 = f1 op f2, op as the interpreter's arith: 0 add 1 mul 4 sub 5 subr 6 div 7 divr.
 * Only the block's precision is emitted (x87_begin checked it). Single:
 * operands a single holds (no check for those known to, em->fs) and a
 * normal single result -- then one rounding of the exact result, as the
 * interpreter's round24 -- checked by float compares (no store and reload:
 * a load-hit-store stall apiece on the Xenon). Double and extended: the
 * host's double, NaNs to the interpreter. */
unsigned jit_bench_flags;
/* bail unless fr holds a single (and so not a NaN). Known at translation
 * (em->fs): nothing. A stack register: r15's single bit for its slot, an
 * integer test, and the float check only when that is clear (which then
 * sets it). */
static void x87_single_op_r(Em *em, int fr, int s, int known_sgl)
{
    uint32_t *br = NULL;
    if (known_sgl || FAST_FP || (jit_bench_flags & JIT_BENCH_NO_OPCHK)) return;
    if (s >= 0) {
        if ((em->xc.xb_clr >> (16 + s)) & 1u)
            x87_sync_bits(em);
        andis_(0, XBITS, 1u << s);
        br = em->p;
        E(0);
    }
    frsp(3, fr);
    fcmpu0(fr, 3);
    bail_if(em, BO_F, CR_EQ);
    if (s >= 0) {
        oris(XBITS, XBITS, 1u << s);
        patch_bc(br, BO_F, CR_EQ, em->p);
    }
}
/* bail when the single in r holds a NaN (integer: no float compare) */
static void x87_nan32(Em *em, int r)
{
    if (FAST_FP) return;
    rlwinm(11, r, 0, 1, 31);
    lis(12, 0x7F80);
    cmplw(11, 12);
    bail_if(em, BO_T, CR_GT);
}
/* bail when the double whose high word is in r is a NaN or an infinity */
static void x87_naninf64(Em *em, int r)
{
    if (FAST_FP) return;
    rlwinm(11, r, 0, 1, 31);
    lis(12, 0x7FF0);
    cmplw(11, 12);
    bail_if(em, BO_F, CR_LT);
}
/* dst = fa op fb; returns 1 if result is guaranteed single, 0 otherwise */
static int x87_arith_r(Em *em, int op, int dst, int fa, int fb, int sa, int sb, int sgl_a, int sgl_b)
{
    if (op == 5 || op == 7) {
        int t = fa; fa = fb; fb = t;
        t = sa; sa = sb; sb = t;
        t = sgl_a; sgl_a = sgl_b; sgl_b = t;
        op--;
    }
    if (!em->xsingle) {
        /* no operand checks: a NaN operand makes a NaN result, which bails
         * before anything is written (a compare-and-branch apiece is ~30
         * cycles on the Xenon) */
        if (op == 0) fadd(dst, fa, fb);
        else if (op == 1) fmul(dst, fa, fb);
        else if (op == 4) fsub(dst, fa, fb);
        else fdiv(dst, fa, fb);
        x87_not_nan(em, dst);
        return 0;
    }
    x87_single_op_r(em, fa, sa, sgl_a);
    x87_single_op_r(em, fb, sb, sgl_b);
    if (op == 0) fadds(dst, fa, fb);
    else if (op == 1) fmuls(dst, fa, fb);
    else if (op == 4) fsubs(dst, fa, fb);
    else fdivs(dst, fa, fb);
    /* 2^-126 <= |dst| < infinity (a NaN fails the second); a sum of zero is
     * exact, a product or quotient may have underflowed. */
    if ((jit_bench_flags & JIT_BENCH_NO_RESCHK) || FAST_FP) return 1;
    fabs_(3, dst);
    fcmpu_cr(1, 3, XMIN);
    em->cr_reg[0] = -1;
    fcmpu_cr(0, 3, XINF);
    if (op == 0 || op == 4) {
        fcmpu_cr(7, 3, XZERO);
        crandc(4, 4, 30);               /* below the least normal, and not zero */
    }
    crorc(0, 4, 0);                     /* ... or not below infinity */
    bail_if(em, BO_T, CR_LT);
    return 1;
}

/* FV mode (X87_VMX): x87 stack splatted in v12-v19 as single precision.
 * Zero GPR/FSCR load-hit-store stalls on m32 loads/stores and FILD m32. */
static void x87_arith_fv(Em *em, int op, int dst, int va, int vb)
{
    int neg0 = s_gen_ffp > 0 ? VNEG0 : 6;
    if (op == 5 || op == 7) { int t = va; va = vb; vb = t; op--; }
    if (op == 0) {
        vaddfp(dst, va, vb);
    } else if (op == 1) {
        if (neg0 == 6) vnor(6, VABS, VABS);
        vmaddfp(dst, va, vb, neg0);
    } else if (op == 4) {
        vsubfp(dst, va, vb);
    } else {                            /* fdiv: vrefp + NR + residual, fallback for /0 */
        vrefp(2, vb);                   /* y0 ~= 1/b */
        vspltisw(3, 1);
        vcfsx(3, 3, 0);                 /* 1.0f */
        vnmsubfp(4, vb, 2, 3);          /* 1.0 - b*y0 */
        vmaddfp(3, 2, 4, 2);            /* y1 = y0 + y0*(1 - b*y0) */
        if (neg0 == 6) vnor(6, VABS, VABS);
        vmaddfp(5, va, 3, neg0);        /* q0 = a * y1 */
        vnmsubfp(4, 5, vb, va);         /* r = a - q0*b */
        vmaddfp(7, 4, 3, 5);            /* q1 = q0 + r*y1 */
        vmaddfp(2, va, 2, neg0);        /* raw a * vrefp(b) for b==0 -> +-Inf */
        vcmpeqfp(6, 7, 7);              /* all-1s if q1 is not NaN */
        vsel(dst, 2, 7, 6);
    }
}

/* x87 compare helpers: FCOM/FUCOM sets C0/C2/C3 in fsw (clears C1);
 * FCOMI/FUCOMI sets ZF/PF/CF in EFLAGS (clears OF/SF/AF and fsw C1). */
static void x87_emit_fcom(Em *em, int fa, int fb)
{
    fcmpu0(fa, fb);
    mfcr(12);
    rlwinm(11, 12, 9, 23, 23);                  /* LT (PPC bit 0) -> FC0 (0x0100, PPC bit 23) */
    rlwimi(11, 12, 17, 17, 17);                 /* EQ (PPC bit 2) -> FC3 (0x4000, PPC bit 17) */
    rlwinm(0, 12, 4, 31, 31);                   /* SO (PPC bit 3) -> bit 0 */
    neg(0, 0);
    andi_(0, 0, 0x4500);                        /* unordered: FC0 | FC2 | FC3 */
    or_(11, 11, 0);
    lhz(12, OFF(fsw), RC);
    andi_(12, 12, 0xB8FF);                      /* clear FC0|FC1|FC2|FC3 (0x4700) */
    or_(12, 12, 11);
    sth(12, OFF(fsw), RC);
}

static void x87_emit_fcomi(Em *em, int fa, int fb)
{
    fcmpu0(fa, fb);
    mfcr(12);
    rlwinm(11, 12, 1, 31, 31);                  /* CF: less */
    rlwimi(11, 12, 9, 25, 25);                  /* ZF: equal */
    rlwinm(0, 12, 4, 31, 31);                   /* unordered: ZF PF CF */
    neg(0, 0);
    andi_(0, 0, X86_ZF | X86_PF | X86_CF);
    or_(11, 11, 0);
    lwz(12, OFF(eflags), RC);
    limm(em, 0, ~(uint32_t)X86_STATUS);
    and_(12, 12, 0);
    or_(11, 11, 12);
    ori(11, 11, 2);
    stw(11, OFF(eflags), RC);
    li(LK, 0);
    em->kind = LF_EXACT;
    lhz(12, OFF(fsw), RC);
    andi_(12, 12, 0xFDFF);                      /* clear FC1 (0x0200) */
    sth(12, OFF(fsw), RC);
}

static void x87_emit_fnstsw_ax(Em *em)
{
    lhz(11, OFF(fsw), RC);
    andi_(11, 11, 0xC7FF);                      /* clear TOP (bits 11..13) */
    addi(12, XTOP, em->xc.rot);
    rlwimi(11, 12, 11, 18, 20);                 /* insert (eff_top & 7) << 11 */
    rlwimi(RG(X86_EAX), 11, 0, 16, 31);
}

/* Zero-LHS VMX compare for FV mode (splatted float32 VMX regs va, vb). */
static void x87_emit_fcom_fv(Em *em, int va, int vb, int is_fcomi)
{
    uint32_t *b_eq, *b_lt, *b_gt, *j_un, *j_eq, *j_lt;
    vcmpeqfp_(0, va, vb);
    b_eq = em->p; E(0);
    vcmpgtfp_(0, vb, va);
    b_lt = em->p; E(0);
    vcmpgtfp_(0, va, vb);
    b_gt = em->p; E(0);
    li(11, is_fcomi ? (X86_ZF | X86_PF | X86_CF) : 0x4500);
    j_un = em->p; E(0);
    patch_bc(b_eq, BO_T, 24, em->p);
    li(11, is_fcomi ? X86_ZF : 0x4000);
    j_eq = em->p; E(0);
    patch_bc(b_lt, BO_T, 24, em->p);
    li(11, is_fcomi ? X86_CF : 0x0100);
    j_lt = em->p; E(0);
    patch_bc(b_gt, BO_T, 24, em->p);
    li(11, 0);
    patch_b(j_un, em->p);
    patch_b(j_eq, em->p);
    patch_b(j_lt, em->p);
    if (is_fcomi) {
        lwz(12, OFF(eflags), RC);
        limm(em, 0, ~(uint32_t)X86_STATUS);
        and_(12, 12, 0);
        or_(11, 11, 12);
        ori(11, 11, 2);
        stw(11, OFF(eflags), RC);
        li(LK, 0);
        em->kind = LF_EXACT;
        lhz(12, OFF(fsw), RC);
        andi_(12, 12, 0xFDFF);                  /* clear FC1 (0x0200) */
        sth(12, OFF(fsw), RC);
    } else {
        lhz(12, OFF(fsw), RC);
        andi_(12, 12, 0xB8FF);                  /* clear FC0|FC1|FC2|FC3 (0x4700) */
        or_(12, 12, 11);
        sth(12, OFF(fsw), RC);
    }
}

static void emit_x87_fv(Em *em, const Op *o, int ear)
{
    static const int dmap[8] = { 0, 1, 2, 3, 5, 4, 7, 6 };
    int esc = o->sub, reg = o->reg, i = o->rm;
    if (o->mod == 3 && esc == 0xDF && reg == 4 && i == 0) {
        x87_emit_fnstsw_ax(em);
        return;
    }
    if (o->mod == 3 && esc == 0xDD && reg == 0) {
        x87_free(em, i);
        return;
    }
    if (o->mod != 3 && esc == 0xD9 && reg == 5) {
        load(2, T4, ear);
        sth(T4, OFF(fcw), RC);
        em->xc.fcw = 0;
        return;
    }
    if (o->mod != 3 && esc == 0xD9 && reg == 7) {
        lhz(T4, OFF(fcw), RC);
        store(2, T4, ear);
        mc_on_store(em, o, 2);
        return;
    }
    if (!em->xc.fcw)
        x87_begin(em);
    if (o->mod != 3) {
        switch (esc) {
        case 0xD8: case 0xDC: {                 /* ST0 = ST0 op m32/m64, or FCOM/FCOMP m32/m64 */
            int s0, vb = 1;
            if (reg == 2 || reg == 3) {
                s0 = x87_slot(em, 0);
                if (esc == 0xD8) {
                    int hit = mc_simple(o) ? mc_fv_find(em, o->base, o->disp) : -1;
                    if (hit >= 0) {
                        vb = hit;
                    } else {
                        mem_fv(em, 0, 1, ear);
                        if (mc_simple(o)) mc_fv_put(em, o->base, o->disp, 1);
                    }
                    x87_emit_fcom_fv(em, XVF + s0, vb, 0);
                } else {
                    load(4, T4, ear);
                    addi(T3, ear, 4);
                    load(4, T5, T3);
                    stw(T5, FSCR, 1);
                    stw(T4, FSCR + 4, 1);
                    lfd(2, FSCR, 1);
                    li(11, FSCR);
                    stvewx(XVF + s0, 1, 11);
                    lfs(0, FSCR, 1);
                    x87_emit_fcom(em, 0, 2);
                }
                if (reg == 3) x87_pop(em);
                return;
            }
            if (esc == 0xD8) {
                int hit = mc_simple(o) ? mc_fv_find(em, o->base, o->disp) : -1;
                if (hit >= 0) {
                    vb = hit;
                } else {
                    mem_fv(em, 0, 1, ear);
                    if (mc_simple(o)) mc_fv_put(em, o->base, o->disp, 1);
                }
            } else {
                load(4, T4, ear);
                addi(T3, ear, 4);
                load(4, T5, T3);
                stw(T5, FSCR, 1);
                stw(T4, FSCR + 4, 1);
                lfd(2, FSCR, 1);
                frsp(2, 2);
                stfs(2, FSCR, 1);
                li(11, FSCR);
                lvewx(1, 1, 11);
                vspltw(1, 1, 0);
            }
            s0 = x87_slot(em, 0);
            x87_arith_fv(em, reg, XVF + s0, XVF + s0, vb);
            x87_mark_set(em, 0, 1);
            return;
        }
        case 0xD9: case 0xDD: {
            int s0;
            if (reg == 0) {                     /* FLD m32 / m64 */
                int ns = (em->xc.rot - 1) & 7;
                if (esc == 0xD9) {
                    int hit = mc_simple(o) ? mc_fv_find(em, o->base, o->disp) : -1;
                    if (hit >= 0) {
                        vor(XVF + ns, hit, hit);
                    } else {
                        mem_fv(em, 0, XVF + ns, ear);
                        if (mc_simple(o)) mc_fv_put(em, o->base, o->disp, XVF + ns);
                    }
                } else {
                    load(4, T4, ear);
                    addi(T3, ear, 4);
                    load(4, T5, T3);
                    stw(T5, FSCR, 1);
                    stw(T4, FSCR + 4, 1);
                    lfd(0, FSCR, 1);
                    frsp(0, 0);
                    stfs(0, FSCR, 1);
                    li(11, FSCR);
                    lvewx(XVF + ns, 1, 11);
                    vspltw(XVF + ns, XVF + ns, 0);
                }
                em->xc.rot = (uint8_t)ns;
                x87_mark_set(em, 0, 1);
                return;
            }
            s0 = x87_slot(em, 0);               /* FST(P) m32 / m64 */
            if (esc == 0xD9) {
                mem_fv(em, 1, XVF + s0, ear);
                mc_on_store(em, o, 4);
                if (mc_simple(o)) mc_fv_put(em, o->base, o->disp, XVF + s0);
            } else {
                li(11, FSCR);
                stvewx(XVF + s0, 1, 11);
                lfs(0, FSCR, 1);
                stfd(0, FSCR, 1);
                lwz(T5, FSCR, 1);
                lwz(T4, FSCR + 4, 1);
                store(4, T4, ear);
                addi(T3, ear, 4);
                store(4, T5, T3);
                mc_on_store(em, o, 8);
            }
            if (reg == 3) x87_pop(em);
            return;
        }
        case 0xDF: {                            /* FILD m64 / FISTP m64 */
            if (reg == 5) {                     /* FILD m64 */
#if PPC64
                int ns = (em->xc.rot - 1) & 7;
                load(4, T4, ear);
                addi(T3, ear, 4);
                load(4, T5, T3);
                stw(T5, FSCR, 1);
                stw(T4, FSCR + 4, 1);
                lfd(1, FSCR, 1);
                addi(11, XTOP, ns);
                rlwinm(11, 11, 3, 26, 28);
                addi(11, 11, OFF(fint));
                stfdx(1, RC, 11);
                fcfid(0, 1);
                frsp(0, 0);
                stfs(0, FSCR, 1);
                li(11, FSCR);
                lvewx(XVF + ns, 1, 11);
                vspltw(XVF + ns, XVF + ns, 0);
                em->xc.rot = (uint8_t)ns;
                x87_mark_set(em, 0, 1);
                x87_bits_upd(&em->xc, 0, 1u << (8 + ns));
#else
                bail_if(em, 20, 0);
#endif
                return;
            }
            int s0 = x87_slot(em, 0);
            li(11, FSCR);
            stvewx(XVF + s0, 1, 11);
            lfs(0, FSCR, 1);
            fctiw(1, 0);
            stfd(1, FSCR, 1);
            lwz(T4, FSCR + 4, 1);
            addis(11, T4, -0x8000);
            addi(11, 11, 1);
            cmplwi(11, 1);
            bail_if(em, BO_F, CR_GT);
            srawi(T5, T4, 31);
            store(4, T4, ear);
            addi(T3, ear, 4);
            store(4, T5, T3);
            mc_on_store(em, o, 8);
            x87_pop(em);
            return;
        }
        default: {                              /* DB: FILD m32, FIST(P) m32 */
            int s0;
            if (reg == 0) {
                int ns = (em->xc.rot - 1) & 7;
                mem_fv(em, 0, XVF + ns, ear);
                vcfsx(XVF + ns, XVF + ns, 0);
                em->xc.rot = (uint8_t)ns;
                x87_mark_set(em, 0, 1);
                return;
            }
            s0 = x87_slot(em, 0);
            li(11, FSCR);
            stvewx(XVF + s0, 1, 11);
            lfs(0, FSCR, 1);
            fctiw(1, 0);
            stfd(1, FSCR, 1);
            lwz(T4, FSCR + 4, 1);
            lis(0, 0x7FFF);
            ori(0, 0, 0xFFFF);
            cmpw(T4, 0);
            bail_if(em, BO_T, CR_EQ);
            store(4, T4, ear);
            mc_on_store(em, o, 4);
            if (reg == 3) x87_pop(em);
            return;
        }
        }
    }
    switch (esc) {
    case 0xD8: {                                /* ST0 = ST0 op ST(i), or FCOM/FCOMP ST(i) */
        int s0 = x87_slot(em, 0), si = x87_slot(em, i);
        if (reg == 2 || reg == 3) {
            x87_emit_fcom_fv(em, XVF + s0, XVF + si, 0);
            if (reg == 3) x87_pop(em);
            return;
        }
        x87_arith_fv(em, reg, XVF + s0, XVF + s0, XVF + si);
        x87_mark_set(em, 0, 1);
        return;
    }
    case 0xDA: {                                /* FUCOMPP */
        int s0 = x87_slot(em, 0), s1 = x87_slot(em, 1);
        x87_emit_fcom_fv(em, XVF + s0, XVF + s1, 0);
        x87_pop(em);
        x87_pop(em);
        return;
    }
    case 0xDB: case 0xDF: {                     /* FUCOMI(P) / FCOMI(P) */
        int s0 = x87_slot(em, 0), si = x87_slot(em, i);
        x87_emit_fcom_fv(em, XVF + s0, XVF + si, 1);
        if (esc == 0xDF) x87_pop(em);
        return;
    }
    case 0xDC: case 0xDE: {                     /* ST(i) = ST(i) op ST0 (and pop), or FCOMPP */
        if (esc == 0xDE && reg == 3) {
            int s0 = x87_slot(em, 0), s1 = x87_slot(em, 1);
            x87_emit_fcom_fv(em, XVF + s0, XVF + s1, 0);
            x87_pop(em);
            x87_pop(em);
            return;
        }
        int si = x87_slot(em, i), s0 = x87_slot(em, 0);
        x87_arith_fv(em, dmap[reg], XVF + si, XVF + si, XVF + s0);
        x87_mark_set(em, i, 1);
        if (esc == 0xDE) x87_pop(em);
        return;
    }
    case 0xDD: {                                /* FST / FSTP / FUCOM / FUCOMP ST(i) */
        if (reg == 4 || reg == 5) {
            int s0 = x87_slot(em, 0), si = x87_slot(em, i);
            x87_emit_fcom_fv(em, XVF + s0, XVF + si, 0);
            if (reg == 5) x87_pop(em);
            return;
        }
        int s0 = x87_slot(em, 0);
        if (i != 0) {
            int si = (em->xc.rot + i) & 7;
            vor(XVF + si, XVF + s0, XVF + s0);
            x87_mark_set(em, i, 1);
        } else {
            x87_bits_upd(&em->xc, 1u << (8 + s0), 0);
        }
        if (reg == 3) x87_pop(em);
        return;
    }
    default:                                    /* D9 */
        if (reg == 0) {                         /* FLD ST(i) */
            int si = x87_slot(em, i);
            int ns = (em->xc.rot - 1) & 7;
            vor(XVF + ns, XVF + si, XVF + si);
            em->xc.rot = (uint8_t)ns;
            x87_mark_set(em, 0, 1);
        } else if (reg == 1) {                  /* FXCH */
            int s0 = x87_slot(em, 0), si = x87_slot(em, i);
            if (i != 0) {
                vor(0, XVF + s0, XVF + s0);
                vor(XVF + s0, XVF + si, XVF + si);
                vor(XVF + si, 0, 0);
            }
            x87_mark_set(em, 0, 1);
            x87_mark_set(em, i, 1);
        } else if (reg == 4) {                  /* FCHS / FABS */
            int s0 = x87_slot(em, 0);
            if (i == 0) { vnor(0, VABS, VABS); vxor(XVF + s0, XVF + s0, 0); }
            else vand(XVF + s0, XVF + s0, VABS);
            x87_mark_set(em, 0, 1);
        } else if (reg == 7 && i == 2) {        /* FSQRT */
#if PPC64
            int s0 = x87_slot(em, 0);
            li(11, FSCR);
            stvewx(XVF + s0, 1, 11);
            lfs(0, FSCR, 1);
            fsqrts(0, 0);
            stfs(0, FSCR, 1);
            lvewx(XVF + s0, 1, 11);
            vspltw(XVF + s0, XVF + s0, 0);
            x87_mark_set(em, 0, 1);
#else
            bail_if(em, 20, 0);                 /* 32-bit 7400 lacks fsqrt */
#endif
        } else if (reg == 5 && (i == 0 || i == 6)) { /* FLD1 / FLDZ */
            int ns = (em->xc.rot - 1) & 7;
            if (i == 0) { vspltisw(XVF + ns, 1); vcfsx(XVF + ns, XVF + ns, 0); }
            else vxor(XVF + ns, XVF + ns, XVF + ns);
            em->xc.rot = (uint8_t)ns;
            x87_mark_set(em, 0, 1);
        } else {
            bail_if(em, 20, 0);
        }
        return;
    }
}

/* ── x87 operand preload ──────────────────────────────────────
 * A float load from guest memory is lwbrx, stw, lfs: the lfs hits the store
 * still in the queue, a load-hit-store stall (~40 cycles) per operand on the
 * Xenon. A block's leading run of x87 instructions that write neither guest
 * memory nor GPRs loads all its memory operands at the block's start: the
 * integer loads, then the checks, then the stores, then the FPR loads, so
 * one stall covers them all. Nothing in the run moves an address register or
 * writes memory, so the values are what the instructions would read. A check
 * or fault on one bails at the block's start, where nothing has run yet.
 * The operands go to f4-f9; no x87 code in the run calls C, so they last.
 * RECOMP_JIT_PRELOAD=0 (JIT_BENCH_NO_PRELOAD) turns it off. */
#define PRE_F0 4
#define PRE_MAX 7               /* words: T0, T1, T3..T7 (T2 makes addresses) */
static int x87_pre_kind(const Op *o)    /* 1: m32, 2: m64, 0: no load but may run, -1: stop */
{
    int esc = o->sub, reg = o->reg, i = o->rm;
    if (o->k != K_X87) return -1;
    if (o->mod != 3) {
        if (esc == 0xD8 || (esc == 0xD9 && reg == 0)) return 1;
        if (esc == 0xDC || (esc == 0xDD && reg == 0)) return 2;
        return -1;
    }
    if (esc == 0xD8 || esc == 0xDC || esc == 0xDE) return 0;
    if (esc == 0xD9 && (reg == 0 || reg == 1 || (reg == 4 && (i == 0 || i == 1)))) return 0;
    if (esc == 0xDD && (reg == 2 || reg == 3)) return 0;
    return -1;
}
static int x87_preload_run(Em *em, const Op *ops, int n, int start_k)
{
    static const int wr[PRE_MAX] = { T0, T1, T3, T4, T5, T6, T7 };
    int k, j, nw = 0, np = 0, idx[6], wbase[6], kind[6], need_nan[6];
    int map_op[48], map_slot[48], nmap = 0;
    if (USE_FV(em)) return n;
    if (em->nst > MAX_STUBS - OP_STUBS - 16 || em->nbl > MAX_STUBS - OP_STUBS - 16)
        return start_k + 1;
    for (k = start_k; k < n; k++) {
        const Op *o = &ops[k];
        int kd = x87_pre_kind(o);
        int dup = -1, m;
        if (kd < 0) break;
        if (kd == 0) continue;
        /* Skip operands already forwarded in f10..f13 (m32 only) */
        if (kd == 1 && mc_simple(o) && mc_fpr_find(em, o->base, o->disp) >= 0)
            continue;
        /* Deduplicate identical m32 [base+disp] within the same preload batch */
        if (kd == 1 && mc_simple(o)) {
            for (m = 0; m < np; m++) {
                const Op *p = &ops[idx[m]];
                if (kind[m] == 1 && mc_simple(p) && p->base == o->base && p->disp == o->disp) {
                    dup = m;
                    break;
                }
            }
        }
        if (dup >= 0) {
            if (o->sub == 0xD9 || (o->sub == 0xD8 && o->reg != 2 && o->reg != 3))
                need_nan[dup] = 1;
            map_op[nmap] = k;
            map_slot[nmap] = dup;
            nmap++;
            continue;
        }
        if (np >= 6 || nw + kd > PRE_MAX) break;
        if (em->nst + nw + kd > MAX_STUBS - OP_STUBS - 8) break;
        idx[np] = k; wbase[np] = nw; kind[np] = kd;
        need_nan[np] = (o->sub == 0xD9 || (o->sub == 0xD8 && o->reg != 2 && o->reg != 3) || o->sub == 0xDD) ? 1 : 0;
        map_op[nmap] = k;
        map_slot[nmap] = np;
        nmap++;
        nw += kd;
        np++;
    }
    if (np < 2) return k > start_k ? k : start_k + 1; /* one operand: no stall to share */
    if (nw > 5) em->gmc[0].valid = em->gmc[1].valid = 0; /* T6/T7 clobbered */
    em->k = start_k;
    em->eip = ops[start_k].eip;
    em->xsnap = em->xc;
    for (j = 0; j < np; j++) {          /* the loads (a slow path keeps r3-r10) */
        const Op *o = &ops[idx[j]];
        int ear = ea(em, o, T2);
        load(4, wr[wbase[j]], ear);
        if (kind[j] == 2) {
            addi(T2, ear, 4);
            load(4, wr[wbase[j] + 1], T2);
        }
    }
    for (j = 0; j < np; j++) {          /* the checks the instructions make */
        if (!need_nan[j]) continue;
        if (kind[j] == 1)
            x87_nan32(em, wr[wbase[j]]);
        else
            x87_naninf64(em, wr[wbase[j] + 1]);
    }
    for (j = 0; j < np; j++) {          /* SPILL+FSCR: no C call from here on */
        if (kind[j] == 1) {
            stw(wr[wbase[j]], SPILL + 8 * j, 1);
        } else {
            stw(wr[wbase[j] + 1], SPILL + 8 * j, 1);
            stw(wr[wbase[j]], SPILL + 8 * j + 4, 1);
        }
    }
    for (j = 0; j < np; j++) {
        if (kind[j] == 1) lfs(PRE_F0 + j, SPILL + 8 * j, 1);
        else lfd(PRE_F0 + j, SPILL + 8 * j, 1);
    }
    for (j = 0; j < nmap; j++)
        em->pre[map_op[j]] = (uint8_t)(PRE_F0 + map_slot[j]);
    return k;
}

/* Batch 2..4 consecutive FST/FSTP m32 stores so they share one Xenon LHS stall.
 * Returns number of instructions emitted (0 if not batched). */
static int x87_store_m32_batch(Em *em, const Op *ops, int n, int start_k)
{
    static const int wr[4] = { T0, T1, T4, T5 };
    int cnt = 0, j, depth = 0;
    int s_slot[4], s_sgl[4];
    if (USE_FV(em)) return 0;
    for (j = start_k; j < n && cnt < 4; j++) {
        const Op *o = &ops[j];
        if (o->end) break;
        if (o->k != K_X87 || o->mod == 3 || o->sub != 0xD9 || (o->reg != 2 && o->reg != 3))
            break;
        cnt++;
    }
    if (cnt < 2) return 0;
    if (em->nst + cnt > MAX_STUBS - OP_STUBS - 4 || em->nbl + cnt + 6 > MAX_STUBS - OP_STUBS - 4)
        return 0;

    em->k = start_k;
    em->eip = ops[start_k].eip;
    em->xsnap = em->xc;
    x87_ensure_mode(em, 0);
    if (!em->xc.fcw)
        x87_begin(em);
    for (j = 0; j < cnt; j++) {
        s_slot[j] = x87_slot(em, depth);
        s_sgl[j] = (em->xc.sgl >> s_slot[j]) & 1;
        if (ops[start_k + j].reg == 3) depth++;
    }
    for (j = 0; j < cnt; j++) {
        if (s_sgl[j]) {
            stfs(XF + s_slot[j], SPILL + 8 * j, 1);
        } else {
            frsp(1, XF + s_slot[j]);
            stfs(1, SPILL + 8 * j, 1);
        }
    }
    for (j = 0; j < cnt; j++) {
        lwz(wr[j], SPILL + 8 * j, 1);
        if (!s_sgl[j]) x87_nan32(em, wr[j]);
    }
    for (j = 0; j < cnt; j++) {
        const Op *o = &ops[start_k + j];
        int ear;
        em->k = start_k + j;
        em->eip = o->eip;
        em->xsnap = em->xc;
        ear = ea(em, o, T2);
        store(4, wr[j], ear);
        mc_on_store(em, o, 4);
        if (mc_simple(o)) {
            if (s_sgl[j]) {
                mc_fpr_put(em, o->base, o->disp, XF + s_slot[j]);
            } else {
                frsp(1, XF + s_slot[j]);
                mc_fpr_put(em, o->base, o->disp, 1);
            }
        }
        if (o->reg == 3) x87_pop(em);
    }
    return cnt;
}

static void emit_x87(Em *em, const Op *o, int ear)
{
    static const int dmap[8] = { 0, 1, 2, 3, 5, 4, 7, 6 };   /* DC/DE register forms: ST(i) = ST(i) op ST(0) */
    int esc = o->sub, reg = o->reg, i = o->rm;
    x87_ensure_mode(em, USE_FV(em));
    if (USE_FV(em)) { emit_x87_fv(em, o, ear); return; }
    if (o->mod == 3 && esc == 0xDF && reg == 4 && i == 0) {
        x87_emit_fnstsw_ax(em);
        return;
    }
    if (o->mod == 3 && esc == 0xDD && reg == 0) {
        x87_free(em, i);
        return;
    }
    if (o->mod != 3 && esc == 0xD9 && reg == 5) {
        load(2, T4, ear);
        sth(T4, OFF(fcw), RC);
        em->xc.fcw = 0;
        return;
    }
    if (o->mod != 3 && esc == 0xD9 && reg == 7) {
        lhz(T4, OFF(fcw), RC);
        store(2, T4, ear);
        mc_on_store(em, o, 2);
        return;
    }
    if (o->mod == 3 && esc == 0xD9 && reg == 7 && i == 4) { /* FRNDINT: works in any rounding/precision mode */
        int s0 = x87_slot(em, 0);
        mm_flush(em, 1);
        fmr(1, XF + s0);
        mr(3, RC);
        li(4, X87H_FRNDINT);
        call_helper(em, H_X87);
        mc_kill_all(em);
        fmr(XF + s0, 1);
        x87_mark_set(em, 0, 0);
        return;
    }
    /* Compares don't depend on FCW rounding/precision, only stack occupancy. */
    if (o->mod != 3 && (esc == 0xD8 || esc == 0xDC) && (reg == 2 || reg == 3)) {
        int s0, fb = 2;
        if (em->pre[em->k]) {
            fb = em->pre[em->k];
        } else if (esc == 0xD8) {
            int hit = mc_simple(o) ? mc_fpr_find(em, o->base, o->disp) : -1;
            if (hit >= 0) {
                fb = hit;
            } else {
                load(4, T4, ear);
                stw(T4, FSCR, 1);
                lfs(2, FSCR, 1);
                if (FAST_FP && mc_simple(o)) mc_fpr_put(em, o->base, o->disp, 2);
            }
        } else {
            load(4, T4, ear);
            addi(T3, ear, 4);
            load(4, T5, T3);
            stw(T5, FSCR, 1);
            stw(T4, FSCR + 4, 1);
            lfd(2, FSCR, 1);
        }
        s0 = x87_slot(em, 0);
        x87_emit_fcom(em, XF + s0, fb);
        if (reg == 3) x87_pop(em);
        return;
    }
    if (o->mod == 3 && ((esc == 0xD8 && (reg == 2 || reg == 3))
                        || (esc == 0xDD && (reg == 4 || reg == 5))
                        || (esc == 0xDA && reg == 5)
                        || (esc == 0xDE && reg == 3)
                        || ((esc == 0xDB || esc == 0xDF) && (reg == 5 || reg == 6)))) {
        int s0 = x87_slot(em, 0);
        int idx = (esc == 0xDA || esc == 0xDE) ? 1 : i;
        int si = x87_slot(em, idx);
        if (esc == 0xDB || esc == 0xDF) {
            x87_emit_fcomi(em, XF + s0, XF + si);
            if (esc == 0xDF) x87_pop(em);
        } else {
            x87_emit_fcom(em, XF + s0, XF + si);
            if (esc == 0xDA || esc == 0xDE) {
                x87_pop(em);
                x87_pop(em);
            } else if ((esc == 0xD8 && reg == 3) || (esc == 0xDD && reg == 5)) {
                x87_pop(em);
            }
        }
        return;
    }
    if (!em->xc.fcw)
        x87_begin(em);
    if (o->mod != 3) {
        switch (esc) {
        case 0xD8: case 0xDC: {                 /* ST0 = ST0 op m32/m64: the operand first (a slow path's call keeps no FPRs) */
            int s0, dst, res_sgl, fb = 2;
            if (em->pre[em->k]) {
                fb = em->pre[em->k];
                if (esc == 0xD8 && mc_simple(o)) mc_fpr_put(em, o->base, o->disp, fb);
            } else if (esc == 0xD8) {
                int hit = mc_simple(o) ? mc_fpr_find(em, o->base, o->disp) : -1;
                if (hit >= 0) {
                    fb = hit;
                } else {
                    load(4, T4, ear);
                    x87_nan32(em, T4);
                    stw(T4, FSCR, 1);
                    lfs(2, FSCR, 1);
                    if (mc_simple(o)) mc_fpr_put(em, o->base, o->disp, 2);
                }
            } else {
                load(4, T4, ear);
                addi(T3, ear, 4);
                load(4, T5, T3);
                stw(T5, FSCR, 1);
                stw(T4, FSCR + 4, 1);
                lfd(2, FSCR, 1);
            }
            s0 = x87_slot(em, 0);
            dst = FAST_FP ? XF + s0 : 0;
            res_sgl = x87_arith_r(em, reg, dst, XF + s0, fb, s0, -1, (em->xc.sgl >> s0) & 1, esc == 0xD8);
            if (dst != XF + s0) fmr(XF + s0, dst);
            x87_mark_set(em, 0, res_sgl);
            return;
        }
        case 0xD9: case 0xDD: {
            int s0;
            if (reg == 0) {                     /* FLD m32 / m64: a NaN is quieted -- the interpreter */
                int ns = (em->xc.rot - 1) & 7;
                if (em->pre[em->k]) {
                    fmr(XF + ns, em->pre[em->k]);
                    if (esc == 0xD9 && mc_simple(o)) mc_fpr_put(em, o->base, o->disp, XF + ns);
                } else if (esc == 0xD9) {
                    int hit = mc_simple(o) ? mc_fpr_find(em, o->base, o->disp) : -1;
                    if (hit >= 0) {
                        fmr(XF + ns, hit);
                    } else {
                        load(4, T4, ear);
                        x87_nan32(em, T4);
                        stw(T4, FSCR, 1);
                        lfs(XF + ns, FSCR, 1);
                        if (mc_simple(o)) mc_fpr_put(em, o->base, o->disp, XF + ns);
                    }
                } else {
                    load(4, T4, ear);
                    addi(T3, ear, 4);
                    load(4, T5, T3);
                    x87_naninf64(em, T5);
                    stw(T5, FSCR, 1);
                    stw(T4, FSCR + 4, 1);
                    lfd(XF + ns, FSCR, 1);
                }
                em->xc.rot = (uint8_t)ns;
                x87_mark_set(em, 0, esc == 0xD9);
                return;
            }
            s0 = x87_slot(em, 0);               /* FST(P) m32 / m64: a NaN is the interpreter's */
            if (esc == 0xD9) {
                int sgl0 = (em->xc.sgl >> s0) & 1;
                if (sgl0) {
                    stfs(XF + s0, FSCR, 1);
                } else {
                    frsp(1, XF + s0);
                    stfs(1, FSCR, 1);
                }
                lwz(T4, FSCR, 1);
                if (!sgl0) x87_nan32(em, T4);
                store(4, T4, ear);
                mc_on_store(em, o, 4);
                if (mc_simple(o)) {
                    if (sgl0) mc_fpr_put(em, o->base, o->disp, XF + s0);
                    else { frsp(1, XF + s0); mc_fpr_put(em, o->base, o->disp, 1); }
                }
            } else {
                stfd(XF + s0, FSCR, 1);
                lwz(T5, FSCR, 1);
                lwz(T4, FSCR + 4, 1);
                if (!((em->xc.sgl >> s0) & 1)) x87_naninf64(em, T5);
                store(4, T4, ear);
                addi(T3, ear, 4);
                store(4, T5, T3);
                mc_on_store(em, o, 8);
            }
            if (reg == 3) x87_pop(em);
            return;
        }
        case 0xDF: {                            /* FILD m64 / FISTP m64 */
            if (reg == 5) {                     /* FILD m64 */
                int ns = (em->xc.rot - 1) & 7;
                load(4, T4, ear);
                addi(T3, ear, 4);
                load(4, T5, T3);
#if PPC64
                stw(T5, FSCR, 1);
                stw(T4, FSCR + 4, 1);
                lfd(0, FSCR, 1);
                fcfid(XF + ns, 0);              /* exact 64-bit signed int -> double (RN) */
#else
                srawi(0, T4, 31);
                cmpw(T5, 0);
                bail_if(em, BO_F, CR_EQ);       /* 32-bit PPC (no fcfid): >32-bit values to interpreter */
                xoris(0, T4, 0x8000);
                lis(11, 0x4330);
                stw(11, FSCR, 1);
                stw(0, FSCR + 4, 1);
                limm(em, 11, (uint32_t)(uintptr_t)s_x87k);
                lfd(1, X87K(4), 11);            /* 2^52 + 2^31 */
                lfd(0, FSCR, 1);
                fsub(XF + ns, 0, 1);
#endif
                addi(11, XTOP, ns);
                rlwinm(11, 11, 3, 26, 28);      /* ((XTOP + ns) & 7) * 8 */
                addi(11, 11, OFF(fint));
                add(11, 11, RC);
                stw(T5, 0, 11);
                stw(T4, 4, 11);
                em->xc.rot = (uint8_t)ns;
                x87_bits_upd(&em->xc, (1u << ns) | (1u << (16 + ns)), 1u << (8 + ns));
                em->xc.full |= (uint8_t)(1u << ns);
                em->xc.empty &= (uint8_t)~(1u << ns);
                em->xc.mmx = 0;
                em->xc.sgl &= (uint8_t)~(1u << ns);
                return;
            }
            int s0 = x87_slot(em, 0);           /* FISTP m64, of what fits 32 bits */
            fctiw(1, XF + s0);                  /* to nearest, as RC is; NaN and too big: an end value */
            stfd(1, FSCR, 1);
            lwz(T4, FSCR + 4, 1);
            addis(11, T4, -0x8000);             /* 0x80000000 and 0x7FFFFFFF: the interpreter */
            addi(11, 11, 1);
            cmplwi(11, 1);
            bail_if(em, BO_F, CR_GT);
            srawi(T5, T4, 31);
            store(4, T4, ear);
            addi(T3, ear, 4);
            store(4, T5, T3);
            mc_on_store(em, o, 8);
            x87_pop(em);
            return;
        }
        default: {                              /* DB: FILD m32, FIST(P) m32 */
            int s0;
            if (reg == 0) {
                int ns = (em->xc.rot - 1) & 7;
                load(4, T4, ear);
                xoris(T5, T4, 0x8000);
                lis(0, 0x4330);
                stw(0, FSCR, 1);
                limm(em, 11, (uint32_t)(uintptr_t)s_x87k);
                lfd(1, X87K(4), 11);            /* 2^52 + 2^31 */
                stw(T5, FSCR + 4, 1);
                lfd(0, FSCR, 1);
                fsub(XF + ns, 0, 1);            /* exact */
                em->xc.rot = (uint8_t)ns;
                x87_mark_set(em, 0, 0);
                return;
            }
            s0 = x87_slot(em, 0);
            fctiw(1, XF + s0);                  /* to nearest, as RC is */
            stfd(1, FSCR, 1);
            lwz(T4, FSCR + 4, 1);
            lis(0, 0x7FFF);
            ori(0, 0, 0xFFFF);
            cmpw(T4, 0);
            bail_if(em, BO_T, CR_EQ);           /* 2^31 - 1, or too big (the indefinite): the interpreter tells them apart */
            store(4, T4, ear);
            mc_on_store(em, o, 4);
            if (reg == 3) x87_pop(em);
            return;
        }
        }
    }
    switch (esc) {
    case 0xD8: {                                /* ST0 = ST0 op ST(i) */
        int s0 = x87_slot(em, 0), si = x87_slot(em, i);
        int dst = FAST_FP ? XF + s0 : 0;
        int res_sgl = x87_arith_r(em, reg, dst, XF + s0, XF + si, s0, si, (em->xc.sgl >> s0) & 1, (em->xc.sgl >> si) & 1);
        if (dst != XF + s0) fmr(XF + s0, dst);
        x87_mark_set(em, 0, res_sgl);
        return;
    }
    case 0xDC: case 0xDE: {                     /* ST(i) = ST(i) op ST0 (and pop) */
        int si = x87_slot(em, i), s0 = x87_slot(em, 0);
        int dst = FAST_FP ? XF + si : 0;
        int res_sgl = x87_arith_r(em, dmap[reg], dst, XF + si, XF + s0, si, s0, (em->xc.sgl >> si) & 1, (em->xc.sgl >> s0) & 1);
        if (dst != XF + si) fmr(XF + si, dst);
        x87_mark_set(em, i, res_sgl);
        if (esc == 0xDE) x87_pop(em);
        return;
    }
    case 0xDD: {                                /* FST / FSTP ST(i) */
        int s0 = x87_slot(em, 0);
        int sgl0 = (em->xc.sgl >> s0) & 1;
        if (i != 0) {
            int si = (em->xc.rot + i) & 7;
            fmr(XF + si, XF + s0);
            x87_mark_set(em, i, sgl0);
        } else {
            x87_bits_upd(&em->xc, 1u << (8 + s0), 0);   /* FST(P) ST(0): no longer exact-fild */
        }
        if (reg == 3) x87_pop(em);
        return;
    }
    default:                                    /* D9 */
        if (reg == 0) {                         /* FLD ST(i) */
            int si = x87_slot(em, i);
            int sgl_i = (em->xc.sgl >> si) & 1;
            int ns = (em->xc.rot - 1) & 7;
            fmr(XF + ns, XF + si);
            em->xc.rot = (uint8_t)ns;
            x87_mark_set(em, 0, sgl_i);
        } else if (reg == 1) {                  /* FXCH */
            int s0 = x87_slot(em, 0), si = x87_slot(em, i);
            int sgl0 = (em->xc.sgl >> s0) & 1, sgli = (em->xc.sgl >> si) & 1;
            if (i != 0) {
                fmr(0, XF + s0);
                fmr(XF + s0, XF + si);
                fmr(XF + si, 0);
            }
            x87_mark_set(em, 0, sgli);
            x87_mark_set(em, i, sgl0);
        } else if (reg == 4) {                  /* FCHS / FABS */
            int s0 = x87_slot(em, 0);
            int sgl0 = (em->xc.sgl >> s0) & 1;
            if (i == 0) fneg(XF + s0, XF + s0); else fabs_(XF + s0, XF + s0);
            x87_mark_set(em, 0, sgl0);
        } else if (reg == 6) {                  /* F2XM1 / FYL2X / FPATAN */
            if (i == 0) {
                int s0 = x87_slot(em, 0);
                mm_flush(em, 1);
                fmr(1, XF + s0);
                mr(3, RC);
                li(4, X87H_F2XM1);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + s0, 1);
                x87_mark_set(em, 0, 0);
            } else {
                int s0 = x87_slot(em, 0), s1 = x87_slot(em, 1);
                mm_flush(em, 1);
                fmr(1, XF + s0);
                fmr(2, XF + s1);
                mr(3, RC);
                li(4, i == 1 ? X87H_FYL2X : X87H_FPATAN);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + s1, 1);
                x87_pop(em);
                x87_mark_set(em, 0, 0);
            }
        } else if (reg == 7) {                  /* FYL2XP1 / FSQRT / FSINCOS / FSCALE / FSIN / FCOS */
            if (i == 1) {                       /* FYL2XP1 */
                int s0 = x87_slot(em, 0), s1 = x87_slot(em, 1);
                mm_flush(em, 1);
                fmr(1, XF + s0);
                fmr(2, XF + s1);
                mr(3, RC);
                li(4, X87H_FYL2XP1);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + s1, 1);
                x87_pop(em);
                x87_mark_set(em, 0, 0);
            } else if (i == 2) {                /* FSQRT */
#if PPC64
                int s0 = x87_slot(em, 0);
                int dst = FAST_FP ? XF + s0 : 0;
                if (em->xsingle) {
                    x87_single_op_r(em, XF + s0, s0, (em->xc.sgl >> s0) & 1);
                    fsqrts(dst, XF + s0);
                    x87_not_nan(em, dst);
                } else {
                    fsqrt(dst, XF + s0);
                    x87_not_nan(em, dst);
                }
                if (dst != XF + s0) fmr(XF + s0, dst);
                x87_mark_set(em, 0, em->xsingle);
#else
                int s0 = x87_slot(em, 0);
                mm_flush(em, 1);
                fmr(1, XF + s0);
                mr(3, RC);
                li(4, X87H_FSQRT);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + s0, 1);
                x87_mark_set(em, 0, 0);
#endif
            } else if (i == 3) {                /* FSINCOS */
                int s0 = x87_slot(em, 0);
                int ns = (em->xc.rot - 1) & 7;
                mm_flush(em, 1);
                stfd(XF + s0, FSCR, 1);         /* keep original ST0 across sin() call */
                fmr(1, XF + s0);
                mr(3, RC);
                li(4, X87H_FSIN);
                call_helper(em, H_X87);
                fmr(XF + s0, 1);
                lfd(1, FSCR, 1);
                mr(3, RC);
                li(4, X87H_FCOS);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + ns, 1);
                x87_mark_set(em, 0, 0);
                em->xc.rot = (uint8_t)ns;
                x87_mark_set(em, 0, 0);
            } else if (i == 5) {                /* FSCALE */
                int s0 = x87_slot(em, 0), s1 = x87_slot(em, 1);
                mm_flush(em, 1);
                fmr(1, XF + s0);
                fmr(2, XF + s1);
                mr(3, RC);
                li(4, X87H_FSCALE);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + s0, 1);
                x87_mark_set(em, 0, 0);
            } else {                            /* FSIN (6) / FCOS (7) */
                int s0 = x87_slot(em, 0);
                mm_flush(em, 1);
                fmr(1, XF + s0);
                mr(3, RC);
                li(4, i == 6 ? X87H_FSIN : X87H_FCOS);
                call_helper(em, H_X87);
                mc_kill_all(em);
                fmr(XF + s0, 1);
                x87_mark_set(em, 0, 0);
            }
        } else {                                /* D9/5: FLD1 / FLDL2T / FLDL2E / FLDPI / FLDLG2 / FLDLN2 / FLDZ */
            static const int kmap[7] = { 3, 5, 6, 7, 8, 9, 2 };
            int ns = (em->xc.rot - 1) & 7;
            limm(em, 11, (uint32_t)(uintptr_t)s_x87k);
            lfd(XF + ns, X87K(kmap[i]), 11);
            em->xc.rot = (uint8_t)ns;
            x87_mark_set(em, 0, i == 0 || i == 6);
        }
        return;
    }
}

static void emit_interp(Em *em, const Op *o)
{
    int i;
    uint32_t *br;
    limm(em, T0, o->eip);
    stw(T0, OFF(eip), RC);
    for (i = 0; i < 8; i++) stw(RG(i), OFF(r) + 4 * i, RC);
    stw(LK, OFF(lf_kind), RC);
    stw(LA, OFF(lf_a), RC);
    stw(LB, OFF(lf_b), RC);
    stw(LR, OFF(lf_res), RC);
    for (i = 0; i < 8; i++) vsync(em, i, 0);
    x87_norm(em);
    x87_store_all(em);
    mr(3, RC);
    call_helper(em, H_STEP);
    for (i = 0; i < 8; i++) vsync(em, i, 1);
    x87_load_all(em);
    for (i = 0; i < 8; i++) lwz(RG(i), OFF(r) + 4 * i, RC);
    li(LK, 0);
    cmpwi(3, 0);
    br = em->p;
    E(0);
    lwz(3, OFF(eip), RC);
    b_to(em, s_next);
    patch_bc(br, BO_F, CR_EQ, em->p);   /* stopped: c->stop says why */
    addi(RBUD, RBUD, em->n - em->k);
    lwz(3, OFF(eip), RC);
    li(4, EXIT_FAULT);
    b_to(em, s_exit);
}

/* MOVS / STOS, rep or not; DF set: the interpreter */
static void emit_str(Em *em, const Op *o)
{
    int sz = o->sz, v;
    uint32_t *loop = NULL, *br = NULL;
    lwz(0, OFF(eflags), RC);
    andi_(0, 0, X86_DF);
    bail_if(em, BO_F, CR_EQ);
    if (!s_no_rep && o->dir && s_ram_ok && s_ram_wr_lo < 0x03FCu && (sz == 4 || sz == 1)) {
        /* Fast unchecked RAM loop for REP MOVS/STOS (ECX <= 16384 -> <= 64 KB span). */
        uint32_t *br_zero, *br_slow1, *br_slow2, *br_slow3 = NULL, *floop, *br_done;
        cmpwi(RG(1), 0);
        br_zero = em->p; E(0);
        cmplwi(RG(1), 0x4000);
        br_slow1 = em->p; E(0);
        addis(0, RG(7), -(int)s_ram_wr_lo);
        rlwinm(12, 0, 16, 16, 31);
        cmplwi(12, (int)(0x03FCu - s_ram_wr_lo));
        br_slow2 = em->p; E(0);
        if (o->sub <= 0xA5) {
            addis(0, RG(6), -1);
            rlwinm(12, 0, 16, 16, 31);
            cmplwi(12, 0x03FC);
            br_slow3 = em->p; E(0);
            rlwinm(T0, RG(6), 0, 0, 31);
            add(T0, RRAM, T0);
            if (PPC64) clr32(T0);
        } else if (sz == 4) {
            rlwinm(T4, EAX, 8, 24, 31);
            rlwimi(T4, EAX, 24, 16, 23);
            rlwimi(T4, EAX, 24, 0, 7);
            rlwimi(T4, EAX, 8, 8, 15);
        } else {
            mr(T4, EAX);
        }
        rlwinm(T1, RG(7), 0, 0, 31);
        add(T1, RRAM, T1);
        if (PPC64) clr32(T1);
        if (sz == 4) rlwinm(12, RG(1), 2, 0, 29);
        else mr(12, RG(1));
        if (o->sub <= 0xA5) add(RG(6), RG(6), 12);
        add(RG(7), RG(7), 12);
        floop = em->p;
        if (o->sub <= 0xA5) {
            if (sz == 4) { lwz(0, 0, T0); stw(0, 0, T1); }
            else         { lbz(0, 0, T0); stb(0, 0, T1); }
            addi(T0, T0, sz);
        } else {
            if (sz == 4) stw(T4, 0, T1);
            else         stb(T4, 0, T1);
        }
        addi(T1, T1, sz);
        addi(RG(1), RG(1), -1);
        cmpwi(RG(1), 0);
        patch_bc(em->p, BO_F, CR_EQ, floop);
        em->p++;
        br_done = em->p; E(0);
        patch_bc(br_slow1, BO_T, CR_GT, em->p);
        patch_bc(br_slow2, BO_T, CR_GT, em->p);
        if (br_slow3) patch_bc(br_slow3, BO_T, CR_GT, em->p);
        loop = em->p;
        cmpwi(RG(1), 0);
        br = em->p; E(0);
        if (o->sub <= 0xA5) {
            load(sz, T4, RG(6));
            store(sz, T4, RG(7));
            addi(RG(6), RG(6), sz);
        } else {
            v = getreg(em, 0, sz, T4);
            store(sz, v, RG(7));
        }
        addi(RG(7), RG(7), sz);
        addi(RG(1), RG(1), -1);
        b_to(em, loop);
        patch_bc(br, BO_T, CR_EQ, em->p);
        patch_bc(br_zero, BO_T, CR_EQ, em->p);
        patch_b(br_done, em->p);
        return;
    }
    if (o->dir) {
        loop = em->p;
        cmpwi(RG(1), 0);
        br = em->p;
        E(0);
    }
    if (o->sub <= 0xA5) {
        load(sz, T4, RG(6));
        store(sz, T4, RG(7));
        addi(RG(6), RG(6), sz);
    } else {
        v = getreg(em, 0, sz, T4);
        store(sz, v, RG(7));
    }
    addi(RG(7), RG(7), sz);
    if (o->dir) {
        addi(RG(1), RG(1), -1);
        b_to(em, loop);
        patch_bc(br, BO_T, CR_EQ, em->p);
    }
}

/* fold the flags into r11 (eflags); the caller stores r11 back */
static void flags_partial_end(Em *em)
{
    stw(11, OFF(eflags), RC);
    li(LK, 0);
    em->kind = LF_EXACT;
}

static int op_kills_gpr(const Op *o, int r)
{
    int sz = o->sz;
    int gr_reg = (sz == 1 && o->reg >= 4) ? o->reg - 4 : o->reg;
    int gr_rm  = (sz == 1 && o->rm  >= 4) ? o->rm  - 4 : o->rm;
    switch (o->k) {
    case K_MOV:
        if (o->dir == 1) return gr_reg == r;
        return o->mod == 3 && gr_rm == r;
    case K_ALU:
        if (o->sub == A_CMP) return 0;
        if (o->dir == 1) return gr_reg == r;
        return o->mod == 3 && gr_rm == r;
    case K_LEA: case K_MOVX: case K_CMOV: case K_BSF: case K_BSWAP: case K_IMUL:
        return o->reg == r;
    case K_INCDEC: case K_NOT: case K_NEG: case K_SHIFT: case K_SHIFTCL: case K_SETCC:
        return o->mod == 3 && gr_rm == r;
    case K_POP:
        return o->reg == r || r == 4;
    case K_PUSH:
        return r == 4;
    case K_TEST: case K_NOP: case K_SAHF: case K_FLAGOP:
        return 0;
    case K_X87:
        return (o->sub == 0xDF && o->mod == 3 && o->reg == 4 && o->rm == 0) ? (r == 0) : 0;
    case K_LAHF: case K_CWDE:
        return r == 0;
    case K_CDQ:
        return r == 2;
    case K_MUL: case K_DIV:
        return r == 0 || r == 2;
    default:
        return 1;
    }
}

static void emit_op(Em *em, const Op *o)
{
    int sz = o->sz, ear = o->mod != 3 && o->k != K_LEA ? ea(em, o, T2) : -1;
    int d, s, a;
    em->cur_base = (o->mod != 3 && o->k != K_LEA && o->index < 0 && !o->seg) ? o->base : -1;
    em->cur_disp = (int32_t)o->disp;
    em->cur_ear = ear;
    switch (o->k) {
    case K_ALU: {
        static const int kinds[8] = { LF_ADD, LF_LOGIC, S_ADC, S_SBB, LF_LOGIC, LF_SUB, LF_LOGIC, LF_SUB };
        /* a cmp whose flags live: operands and result straight into LA, LB, LR */
        int cf = o->sub == A_CMP && o->flive && !s_no_cfinl
                 && !(o->dir == 1 && sz != 4 && o->mod != 3);   /* LA written before a load that may fault */
        int ta = cf ? LA : T0, tb = cf ? LB : T1;
        if (o->dir == 1) { d = getreg(em, o->reg, sz, ta); s = rd_rm(em, o, sz, tb, ear); }
        else { d = rd_rm(em, o, sz, ta, ear); s = o->dir == 2 ? (limm(em, tb, o->imm), tb) : getreg(em, o->reg, sz, tb); }
        if (o->sub == A_ADC || o->sub == A_SBB) get_cf(em, T3);
        switch (o->sub) {
        case A_ADD: add(T4, d, s); break;
        case A_OR: or_(T4, d, s); break;
        case A_ADC: add(T4, d, s); add(T4, T4, T3); break;
        case A_SBB: subf(T4, s, d); subf(T4, T3, T4); break;
        case A_AND: and_(T4, d, s); break;
        case A_XOR: xor_(T4, d, s); break;
        default: subf(cf ? LR : T4, s, d); break;
        }
        setflags(em, o, kinds[o->sub], sz, d, s, cf ? LR : T4);
        if (o->sub != A_CMP) {
            if (o->dir == 1) setreg(em, o->reg, sz, T4);
            else wr_rm(em, o, sz, T4, ear);
        }
        break;
    }
    case K_TEST:
        d = rd_rm(em, o, sz, T0, ear);
        s = o->dir == 2 ? (limm(em, T1, o->imm), T1) : getreg(em, o->reg, sz, T1);
        and_(o->flive ? LR : T4, d, s);
        setflags(em, o, LF_LOGIC, sz, -1, -1, o->flive ? LR : T4);
        break;
    case K_MOV:
        if (o->dir == 1) {
            if (o->mod != 3 && sz == 4) {
                int hit = mc_simple(o) ? mc_gpr_find(em, o->base, o->disp) : -1;
                if (hit >= 0) mr(RG(o->reg), hit);
                else load(4, RG(o->reg), ear);
                mc_kill_reg(em, o->reg);
            } else {
                d = rd_rm(em, o, sz, T0, ear);
                setreg(em, o->reg, sz, d);
            }
        } else if (o->dir == 0) {
            wr_rm(em, o, sz, getreg(em, o->reg, sz, T0), ear);
        } else if (o->mod == 3 && sz == 4) {
            limm(em, RG(o->rm), o->imm);
            mc_kill_reg(em, o->rm);
        } else {
            limm(em, T0, o->imm);
            wr_rm(em, o, sz, T0, ear);
        }
        break;
    case K_LEA:
        mr(RG(o->reg), ea(em, o, T0));
        mc_kill_reg(em, o->reg);
        break;
    case K_INCDEC:
        d = rd_rm(em, o, sz, T0, ear);
        if (o->flive) get_cf(em, T3);
        addi(T4, d, o->sub ? -1 : 1);
        setflags(em, o, o->sub ? LF_DEC : LF_INC, sz, -1, T3, T4);
        wr_rm(em, o, sz, T4, ear);
        break;
    case K_NOT:
        d = rd_rm(em, o, sz, T0, ear);
        nor_(T4, d, d);
        wr_rm(em, o, sz, T4, ear);
        break;
    case K_NEG:
        d = rd_rm(em, o, sz, T0, ear);
        neg(T4, d);
        setflags(em, o, LF_NEG, sz, d, -1, T4);
        wr_rm(em, o, sz, T4, ear);
        break;
    case K_PUSH:
        if (o->dir == 2) { limm(em, T0, o->imm); s = T0; }
        else s = rd_rm(em, o, 4, T0, ear);
        push_val(em, s);
        break;
    case K_POP:
        if (s_ram_ok && em->esp_ok && em->esp_delta + 4 <= 4096) {
            if (PPC64) {
                rlwinm(12, ESP, 0, 0, 31);
                lwbrx(T0, RRAM, 12);
            } else if (o->reg != 4) {
                lwbrx(RG(o->reg), RRAM, ESP);   /* straight into the register */
                addi(ESP, ESP, 4);
                em->esp_delta += 4;
                break;
            } else {
                lwbrx(T0, RRAM, ESP);
            }
            addi(ESP, ESP, 4);
            mr(RG(o->reg), T0);
            em->esp_delta += 4;
        } else {
            load(4, T0, ESP);
            addi(ESP, ESP, 4);
            mr(RG(o->reg), T0);
            em->esp_ok = em->esp_al4_ok = 0;
        }
        break;
    case K_MUL:
        s = rd_rm(em, o, 4, T1, ear);
        mullw(T4, EAX, s);
        if (o->sub == 4) {
            mulhwu(T5, EAX, s);
            cmpwi(T5, 0);
        } else {
            mulhw(T5, EAX, s);
            srawi(T6, T4, 31);
            cmpw(T6, T5);
        }
        li(T3, 0);
        bc_skip1(em, BO_T, CR_EQ);
        li(T3, 1);
        setflags(em, o, LF_MUL, 4, -1, T3, T4);
        mr(EAX, T4);
        mr(EDX, T5);
        break;
    case K_IMUL:
        a = rd_rm(em, o, 4, T0, ear);
        if (o->dir == 2) { limm(em, T1, o->imm); s = T1; }
        else s = RG(o->reg);
        mullw(T4, a, s);
        mulhw(T5, a, s);
        srawi(T6, T4, 31);
        cmpw(T6, T5);
        li(T3, 0);
        bc_skip1(em, BO_T, CR_EQ);
        li(T3, 1);
        setflags(em, o, LF_MUL, 4, -1, T3, T4);
        mr(RG(o->reg), T4);
        break;
    case K_SHIFT: {
        int n = (int)o->imm;
        d = rd_rm(em, o, sz, T0, ear);
        if (o->sub == 4) rlwinm(T4, d, n, 0, 31 - n);
        else if (o->sub == 5) rlwinm(T4, d, 32 - n, n, 31);
        else if (sz == 4) srawi(T4, d, n);
        else { if (sz == 1) extsb(T5, d); else extsh(T5, d); srawi(T4, T5, n); }
        li(T3, n);
        setflags(em, o, o->sub == 4 ? LF_SHL : o->sub == 5 ? LF_SHR : LF_SAR, sz, d, T3, T4);
        wr_rm(em, o, sz, T4, ear);
        break;
    }
    case K_SHIFTCL: {
        d = rd_rm(em, o, sz, T0, ear);
        andi_(T3, RG(1), 31);       /* slw/srw/sraw by 0 leave the value as it is */
        if (o->sub == 4) slw(T4, d, T3);
        else if (o->sub == 5) srw(T4, d, T3);
        else if (sz == 4) sraw(T4, d, T3);
        else { if (sz == 1) extsb(T5, d); else extsh(T5, d); sraw(T4, T5, T3); }
        if (o->flive) {             /* count 0: the flags stay as they were */
            uint32_t *br = em->p;
            E(0);
            mr(LA, d);
            mr(LB, T3);
            mr(LR, T4);
            li(LK, (o->sub == 4 ? LF_SHL : o->sub == 5 ? LF_SHR : LF_SAR) | sz << 8);
            patch_bc(br, BO_T, CR_EQ, em->p);
        }
        em->kind = S_UNKNOWN;
        wr_rm(em, o, sz, T4, ear);
        break;
    }
    case K_SSE:
        emit_sse(em, o, ear);
        break;
    case K_MMX:
        emit_mmx(em, o, ear);
        break;
    case K_INTERP:
        emit_interp(em, o);
        break;
    case K_X87:
        emit_x87(em, o, ear);
        break;
    case K_STR:
        emit_str(em, o);
        break;
    case K_DIV: {
        uint32_t *br;
        a = rd_rm(em, o, 4, T0, ear);
        cmpwi(a, 0);
        bail_if(em, BO_T, CR_EQ);               /* #DE: the interpreter raises it */
        if (o->sub == 6) {
            cmpwi(EDX, 0);                      /* a 64-bit dividend: interpreter */
            bail_if(em, BO_F, CR_EQ);
            divwu(T4, EAX, a);
        } else {
            srawi(T5, EAX, 31);
            cmpw(T5, EDX);
            bail_if(em, BO_F, CR_EQ);
            cmpwi(a, -1);
            br = em->p;
            E(0);
            lis(0, -0x8000);
            cmpw(EAX, 0);
            bail_if(em, BO_T, CR_EQ);           /* INT_MIN / -1 */
            patch_bc(br, BO_F, CR_EQ, em->p);
            divw(T4, EAX, a);
        }
        mullw(T5, T4, a);
        subf(EDX, T5, EAX);
        mr(EAX, T4);
        break;
    }
    case K_BSF: {
        uint32_t *br1, *br2;
        a = rd_rm(em, o, 4, T0, ear);
        eflags_r11(em);
        rlwinm(11, 11, 0, 26, 24);              /* ZF off */
        cmpwi(a, 0);
        br1 = em->p;
        E(0);
        ori(11, 11, X86_ZF);                    /* zero: ZF, destination unchanged */
        br2 = em->p;
        E(0);
        patch_bc(br1, BO_F, CR_EQ, em->p);
        if (o->sub == 0xBC) {
            neg(T1, a);
            and_(T1, T1, a);
            cntlzw(T1, T1);
        } else {
            cntlzw(T1, a);
        }
        subfic(RG(o->reg), T1, 31);
        patch_b(br2, em->p);
        flags_partial_end(em);
        break;
    }
    case K_LAHF:
        eflags_r11(em);
        andi_(0, 11, 0xD5);
        ori(0, 0, 2);
        rlwimi(EAX, 0, 8, 16, 23);
        break;
    case K_SAHF:
        eflags_r11(em);
        rlwinm(0, EAX, 24, 24, 31);
        andi_(0, 0, 0xD5);
        limm(em, 12, ~0xD5u);
        and_(11, 11, 12);
        or_(11, 11, 0);
        ori(11, 11, 2);
        flags_partial_end(em);
        break;
    case K_FLAGOP:
        eflags_r11(em);
        if (o->sub == 0xF5) xori_(11, 11, X86_CF);
        else if (o->sub == 0xF8) rlwinm(11, 11, 0, 0, 30);
        else ori(11, 11, X86_CF);
        flags_partial_end(em);
        break;
    case K_MOVX:
        s = rd_rm(em, o, o->srcsz, T0, ear);
        if (o->sub) {
            if (o->srcsz == 1) extsb(T1, s); else extsh(T1, s);
            s = T1;
        }
        setreg(em, o->reg, sz, s);
        break;
    case K_JCC:
        emit_cond_exits(em, cond(em, o->sub), o->target, o->next);
        break;
    case K_JMP:
        go(em, o->target);
        break;
    case K_CALL:
        limm(em, T0, o->next);
        push_val(em, T0);
        if (!s_debug && !s_no_ras && em->nex < 15) {
            uint32_t *pl = ras_push(em, T0);
            limm(em, 3, o->target);
            em->ex_site[em->nex] = em->p;
            em->ex_lim[em->nex] = 0;
            em->ex_eip[em->nex++] = o->target;
            bl_to(em, s_next);
            ras_site(em, pl);           /* a matching ret lands here */
            go(em, o->next);
        } else {
            go(em, o->target);
        }
        break;
    case K_RET:
        if (s_ram_ok && em->esp_ok && em->esp_delta >= -4096 && em->esp_delta <= 4092) {
            if (PPC64) {
                rlwinm(12, ESP, 0, 0, 31);
                lwbrx(3, RRAM, 12);
            } else {
                lwbrx(3, RRAM, ESP);
            }
        } else {
            load(4, 3, ESP);
        }
        if (!s_debug && !s_no_ras) {
            uint32_t *br;
            ras_slot(em);               /* the ESP the call left */
            lwz(11, RAS_BASE, 12);
            addimm(em, ESP, ESP, 4 + o->imm);
            cmplw(3, 11);
            br = em->p; E(0);
            lwz(0, RAS_BASE + 4, 12);
            mtlr(0);
            blr();
            patch_bc(br, BO_F, CR_EQ, em->p);
        } else {
            addimm(em, ESP, ESP, 4 + o->imm);
        }
        b_to(em, s_next);
        break;
    case K_JMPI:
        mr(3, rd_rm(em, o, 4, 3, ear));
        b_to(em, s_next);
        break;
    case K_CALLI:
        mr(T6, rd_rm(em, o, 4, T6, ear));
        limm(em, T0, o->next);
        push_val(em, T0);
        if (!s_debug && !s_no_ras) {
            uint32_t *pl = ras_push(em, T0);
            mr(3, T6);
            bl_to(em, s_next);
            ras_site(em, pl);
            go(em, o->next);
        } else {
            mr(3, T6);
            b_to(em, s_next);
        }
        break;
    case K_SETCC: {
        Cond c = cond(em, o->sub);
        if (c.konst >= 0) {
            li(T0, c.konst);
        } else {
            li(T0, 1);
            bc_skip1(em, c.bo, c.bi);
            li(T0, 0);
        }
        wr_rm(em, o, 1, T0, ear);
        break;
    }
    case K_CMOV: {
        Cond c;
        s = rd_rm(em, o, 4, T1, ear);
        c = cond(em, o->sub);
        if (c.konst == 1) mr(RG(o->reg), s);
        else if (c.konst < 0 && RG(o->reg) != s) {
            bc_skip1(em, c.bo == BO_T ? BO_F : BO_T, c.bi);
            mr(RG(o->reg), s);
        }
        break;
    }
    case K_NOP:
        break;
    case K_XCHG:
        if (sz == 4) {
            mr(T0, RG(o->reg));
            mr(RG(o->reg), RG(o->rm));
            mr(RG(o->rm), T0);
        } else {
            d = getreg(em, o->reg, sz, T0);
            s = getreg(em, o->rm, sz, T1);
            setreg(em, o->reg, sz, s);
            setreg(em, o->rm, sz, d);
        }
        break;
    case K_CDQ: srawi(EDX, EAX, 31); break;
    case K_CWDE: extsh(EAX, EAX); break;
    case K_LEAVE:
        load(4, T0, EBP);
        addi(ESP, EBP, 4);
        mr(EBP, T0);
        break;
    case K_BSWAP: {
        int r = RG(o->reg);
        rlwinm(T0, r, 8, 0, 31);
        rlwimi(T0, r, 24, 0, 7);
        rlwimi(T0, r, 24, 16, 23);
        mr(r, T0);
        break;
    }
    }
    em->cur_base = -1;
    em->cur_ear = -1;
    {
        int j;
        for (j = 0; j < 4; j++)
            if (em->cr_reg[j] >= 0 && op_kills_gpr(o, em->cr_reg[j]))
                em->cr_reg[j] = -1;
    }
    /* Update hoisted ESP/EBP validity after any GPR modification. */
    switch (o->k) {
    case K_MOV:
        if (o->dir == 1) {
            if (o->reg == 5 && o->mod == 3 && o->rm == 4 && o->sz == 4
                && em->esp_ok && em->esp_delta >= -2048 && em->esp_delta <= 2048) {
                em->ebp_ok = 1;
                em->ebp_al4_ok = em->esp_al4_ok;
            } else {
                if (o->reg == 4) em->esp_ok = em->esp_al4_ok = 0;
                if (o->reg == 5) em->ebp_ok = em->ebp_al4_ok = 0;
            }
        } else if (o->mod == 3) {
            if (o->rm == 4) em->esp_ok = em->esp_al4_ok = 0;
            if (o->rm == 5) em->ebp_ok = em->ebp_al4_ok = 0;
        }
        break;
    case K_ALU:
        if (o->sub != A_CMP) {
            if (o->dir == 2 && o->mod == 3 && o->rm == 4 && o->sz == 4
                && (o->sub == A_ADD || o->sub == A_SUB) && em->esp_ok) {
                int32_t imm = (int32_t)o->imm;
                int64_t nd = (int64_t)em->esp_delta + (o->sub == A_ADD ? imm : -(int64_t)imm);
                if (nd < -2048 || nd > 2048) em->esp_ok = em->esp_al4_ok = 0;
                else {
                    em->esp_delta = (int32_t)nd;
                    if (imm & 3) em->esp_al4_ok = 0;
                }
            } else {
                int dst = o->dir == 1 ? o->reg : (o->mod == 3 ? o->rm : -1);
                if (dst == 4) em->esp_ok = em->esp_al4_ok = 0;
                if (dst == 5) em->ebp_ok = em->ebp_al4_ok = 0;
            }
        }
        break;
    case K_LEA: case K_MOVX: case K_CMOV: case K_BSF: case K_BSWAP: case K_IMUL:
        if (o->reg == 4) em->esp_ok = em->esp_al4_ok = 0;
        if (o->reg == 5) em->ebp_ok = em->ebp_al4_ok = 0;
        break;
    case K_INCDEC: case K_NOT: case K_NEG: case K_SHIFT: case K_SHIFTCL: case K_SETCC:
        if (o->mod == 3) {
            if (o->rm == 4) em->esp_ok = em->esp_al4_ok = 0;
            if (o->rm == 5) em->ebp_ok = em->ebp_al4_ok = 0;
        }
        break;
    case K_POP:
        if (o->reg == 4) em->esp_ok = em->esp_al4_ok = 0;
        if (o->reg == 5) em->ebp_ok = em->ebp_al4_ok = 0;
        break;
    case K_PUSH: case K_TEST: case K_NOP: case K_X87:
    case K_LAHF: case K_SAHF: case K_FLAGOP: case K_MUL: case K_DIV: case K_CDQ: case K_CWDE:
        break;
    default:
        em->esp_ok = em->esp_al4_ok = em->ebp_ok = em->ebp_al4_ok = 0;
        break;
    }
    switch (o->k) {
    case K_ALU: case K_TEST: case K_MOV: case K_LEA: case K_INCDEC: case K_NOT:
    case K_NEG: case K_SHIFT: case K_SHIFTCL: case K_MOVX: case K_NOP:
        break;
    case K_X87:
        /* Every store in emit_x87 calls mc_on_store and every C helper calls
         * mc_kill_all, so x87 reads preserve gmc/fpr_mc store-to-load caching. */
        break;
    default:
        mc_kill_all(em);
        break;
    }
}

#define MAX_OPS 48
#define BLOCK_WORDS 6000    /* code and stubs: the first bc must reach the last stub (8192 words) */
static Em s_em;
/* x87 blocks translated, by the precision control they were made for; the last control word */
static unsigned s_x87_pc[4], s_x87_cw;

static void block_insert(uint32_t eip, uint32_t end, uint32_t *code)
{
    uint32_t pg;
    s_sh->hash[eip & 0xFFFF].eip = eip;
    s_sh->hash[eip & 0xFFFF].code = (uint32_t)(uintptr_t)code;
    s_blocks[s_nblocks].start = eip;
    s_blocks[s_nblocks].end = end;
    s_blocks[s_nblocks].code = (uint32_t)(uintptr_t)code;
    idx_add(eip, s_nblocks);
    s_nblocks++;
    /* the exits waiting for this block, from blocks made before it */
    {
        uint32_t li = s_link_head[link_hash(eip)];
        while (li) {
            Link *l = &s_links[li - 1];
            if (l->eip == eip && l->to < 0) {
                l->to = (int32_t)(s_nblocks - 1);
                link_patch(l, code);
            }
            li = l->next;
        }
    }
    for (pg = eip >> 12; pg <= (end - 1) >> 12; pg++)
        s_pt[pg] |= PT_CODE;
}

volatile int g_jit_translating;     /* for samplers on other threads */
/* Is guest 64 KB..64 MB one host block (va -> base + va), as mem_op's RAM
 * path takes it? Checked by the 1 MB (the 360's guest address table's
 * granule; finer layouts fail it at a chunk's edges). */
static int s_ram_checked;
static const Guest *s_ram_g;
static void ram_check(const Guest *g)
{
    uint8_t *p = guest_ptr(g, 0x10000u, 1), *base;
    uint32_t m;
    s_ram_checked = 1;
    s_ram_g = g;
    s_ram_ok = 0;
    if (!p) return;
    base = p - 0x10000u;
    if ((uintptr_t)base & 15) return;
    for (m = 0; m < 64; m++) {
        uint32_t lo = m ? m << 20 : 0x10000u, hi = (m << 20) + 0xFFFFFu;
        if (guest_ptr(g, lo, 1) != base + lo || guest_ptr(g, hi, 1) != base + hi)
            return;
    }
    s_sh->ram = (uint32_t)(uintptr_t)base;
    s_ram_ok = 1;
}

/* RECOMP_JIT_HYB_RANGE=lo-hi (hex): hybrid single-precision blocks only for
 * guest code in [lo, hi), to find code that must stay in double precision */
static uint32_t s_hyb_lo, s_hyb_hi = 0xFFFFFFFFu;
/* JIT_OPT_PROF, hybrid: register-file conversions double->single and back
 * (stack not empty), blocks translated single / double with x87 */
static volatile uint32_t s_hyb_cnt[4];
static volatile uint32_t s_ndispatch;   /* JIT_OPT_PROF: dispatcher lookups */
static void hyb_count(Em *em, int i)   /* r0, r11 */
{
    if (!(jit_options & JIT_OPT_PROF)) return;
    limm(em, 11, (uint32_t)(uintptr_t)&s_hyb_cnt[i]);
    lwz(0, 0, 11);
    addi(0, 0, 1);
    stw(0, 0, 11);
}
static int block_wants_fv(const Op *ops, int n)
{
    int i, has_x87 = 0;
    if (s_gen_fv > 0) return 1;
    if (s_gen_hyb <= 0) return 0;
    if (n && (ops[0].eip < s_hyb_lo || ops[0].eip >= s_hyb_hi)) return 0;
    for (i = 0; i < n; i++) {
        const Op *o = &ops[i];
        if (o->k == K_MMX) return 0;
        /* Interpreted ops and SSE (cvtps2pi & co. write MMX registers, which
         * alias the x87 stack) see the stack in memory as doubles: keep the
         * block in exact double FPRs (else the stack comes back scrambled). */
        if (o->k == K_INTERP || o->k == K_SSE) return 0;
        if (o->k != K_X87) continue;
        has_x87 = 1;
        if (o->mod != 3) {
            /* Keep m64 doubles, integer FILD/FIST(P), and FLDCW in exact double FPRs */
            if (o->sub == 0xDC || o->sub == 0xDD || o->sub == 0xDF || o->sub == 0xDB)
                return 0;
            if (o->sub == 0xD9 && o->reg == 5)
                return 0;
        } else {
            /* Keep transcendentals & special constants (except FSQRT, FLD1, FLDZ) in double FPRs */
            if (o->sub == 0xD9 && o->reg == 7 && o->rm != 2) return 0;
            if (o->sub == 0xD9 && o->reg == 5 && o->rm != 0 && o->rm != 6) return 0;
        }
    }
    return has_x87;
}

static void pool_reset_chunks(void)
{
    s_chunk = s_code0;
    s_hot_cur = s_chunk;
    s_hot_end = s_chunk + CHUNK_HOT;
    s_cold_cur = s_hot_end;
    s_cold_end = s_chunk + CHUNK_WORDS;
    s_cur = s_chunk;
}

static void translate(X86 *c, uint32_t eip)
{
    static Op ops[MAX_OPS];
    Em *em = &s_em;
    int n = 0, i, live;
    uint32_t pc = eip, *start, *hot_end, *cold_start;

    if (s_hot_end - s_hot_cur < 768 || s_cold_end - s_cold_cur < 2048) {
        if (s_chunk + CHUNK_WORDS * 2 > s_pool_end) {
            fprintf(stderr, "[jit] flush: %u blocks, %u/%u KB used\n",
                    s_nblocks, (unsigned)((s_chunk + CHUNK_WORDS - s_code0) * 4 / 1024),
                    (unsigned)((s_pool_end - s_code0) * 4 / 1024));
            jit_flush();
        } else {
            s_chunk += CHUNK_WORDS;
            s_hot_cur = s_chunk;
            s_hot_end = s_chunk + CHUNK_HOT;
            s_cold_cur = s_hot_end;
            s_cold_end = s_chunk + CHUNK_WORDS;
            s_cur = s_chunk;
        }
    }
    if (s_nblocks >= MAX_BLOCKS) {
        fprintf(stderr, "[jit] flush: %u blocks (table full)\n", s_nblocks);
        jit_flush();
    }
#ifdef JIT_QEMU
    {   /* tests: JIT_MAXOPS=n cuts blocks short, so x87 runs cross many
         * block boundaries (hybrid mode switches between them) */
        static int lim = -1;
        if (lim < 0) lim = getenv("JIT_MAXOPS") ? atoi(getenv("JIT_MAXOPS")) : 0;
        s_test_maxops = lim;
    }
#endif
    while (n < MAX_OPS && (!s_test_maxops || n < s_test_maxops)) {
        if (pc - c->kernel_base < c->kernel_size) break;
        if (!decode(c->g, pc, &ops[n])) {
            /* the interpreter runs it from inside the block, which then dispatches on */
            memset(&ops[n], 0, sizeof ops[n]);
            ops[n].eip = pc;
            ops[n].k = K_INTERP;
            ops[n].mod = 3;
            ops[n].fr = ops[n].end = 1;
            n++;
            break;
        }
        pc = ops[n].next;
        if (ops[n++].end) break;
    }
again:
    /* flag liveness: peek up to 3 ops at static JMP/CALL target to kill dead flags */
    live = 1;
    if (!s_no_peek && n > 0 && (ops[n - 1].k == K_JMP || ops[n - 1].k == K_CALL)
        && ops[n - 1].target - c->kernel_base >= c->kernel_size) {
        Op peek;
        uint32_t tpc = ops[n - 1].target;
        int pk;
        for (pk = 0; pk < 8; pk++) {
            if (!decode(c->g, tpc, &peek)) break;
            if (peek.fr) break;
            if (peek.fw) { live = 0; break; }
            if (peek.end) break;
            tpc = peek.next;
        }
    }
    for (i = n - 1; i >= 0; i--) {
        ops[i].flive = (uint8_t)live;
        if (ops[i].fw && !ops[i].fr) live = 0;
        if (ops[i].fr) live = 1;
    }

    if (!s_ram_checked)
        ram_check(c->g);
    {
        uint32_t bend = pc > eip ? pc : eip + 1;
        if (s_ram_ok && eip < 0x04000000u && bend > (s_ram_wr_lo << 16)) {
            uint32_t need = (bend + 0xFFFFu) >> 16;
            if (need < 0x03FDu) need += 0x10u;
            if (need > 0x03FDu) need = 0x03FDu;
            if (need > s_ram_wr_lo) {
                s_ram_wr_lo = need;
                jit_flush();
            }
        }
    }
    memset(em, 0, offsetof(Em, st));
    em->xsingle = ((c->fcw >> 8) & 3) == 0;
    em->fv = (uint8_t)block_wants_fv(ops, n);
    if ((jit_options & JIT_OPT_PROF) && s_gen_hyb > 0) {
        int k;
        for (k = 0; k < n && ops[k].k != K_X87; k++) ;
        if (em->fv) s_hyb_cnt[2]++;
        else if (k < n) s_hyb_cnt[3]++;
    }
    em->fv_checked = 0;
    em->cur_base = -1;
    em->cur_ear = -1;
    em->cr_reg[0] = em->cr_reg[1] = em->cr_reg[2] = em->cr_reg[3] = -1;
    em->nst = 0;
    em->xst = 0;
    em->nbl = 0;
    em->nex = 0;
    mc_kill_all(em);
    em->mc_tick = 0;
    em->p = start = s_hot_cur;
    em->n = n;
    em->kind = S_UNKNOWN;
    {
        int hi = hook_find(eip);
        if (hi >= 0) {
            li(4, hi);
            bl_to(em, s_hooks[hi].x87 ? s_hook_x87 : s_hook);
        }
    }
    if (n && (jit_options & JIT_OPT_PROF) && s_nblocks < MAX_BLOCKS) {
        s_prof_cnt[s_nblocks] = 0;
        s_prof_ops[s_nblocks] = (uint16_t)n;   /* redone below if the block is cut */
        s_prof_eip[s_nblocks] = eip;
        limm(em, 12, (uint32_t)(uintptr_t)&s_prof_cnt[s_nblocks]);
        clr32(12);
        lwz(11, 0, 12);
        addi(11, 11, 1);
        stw(11, 0, 12);
        if (jit_ptime) {
            if (!s_ptstate[1]) s_ptstate[1] = (uint32_t)(uintptr_t)s_pt_dummy;
            s_ptl[s_nblocks][0] = s_ptl[s_nblocks][1] = 0;
            E(0x7C0C42A6u);                     /* mftb r0 (mfspr r0,268) */
            limm(em, 12, (uint32_t)(uintptr_t)s_ptstate);
            clr32(12);
            lwz(11, 0, 12);
            stw(0, 0, 12);
            subf(11, 11, 0);                    /* ticks since the last entry */
            lwz(3, 4, 12);                      /* the last block's tick word */
            clr32(3);
            cmplwi(11, PT_CAP);
            E(16u << 26 | (uint32_t)BO_T << 21 | (uint32_t)CR_LT << 16 | 20u);  /* short: charge it */
            lwz(4, 4, 3);                       /* long: count it */
            addi(4, 4, 1);
            stw(4, 4, 3);
            E(0x48000010u);                     /* b over the charge */
            lwz(4, 0, 3);
            add(4, 4, 11);
            stw(4, 0, 3);
            limm(em, 4, (uint32_t)(uintptr_t)s_ptl[s_nblocks]);
            stw(4, 4, 12);
        }
    }
    if (n) {
        uint32_t *br;
        int pre_end = 0;
        cmpwi(RBUD, n);
        br = em->p;
        E(0);
        addi(RBUD, RBUD, -n);
        {   /* RECOMP_JIT_PAD=n: n nops on every block's path (an experiment:
             * what code size costs, instruction cache against issue) */
            int k2, np = s_test_pad < 0 ? -s_test_pad : s_test_pad;
            if (s_test_pad < 0)         /* negative: jumped over (same size, never fetched) */
                E(0x48000000u | (uint32_t)(4 * (np + 1)));
            for (k2 = 0; k2 < np; k2++) E(0x60000000u);
        }
        /* Pre-scan for repeated ESP accesses and hoist one check at block start.
         * Never hoist EBP at block start: frame-pointer-omitted code uses EBP
         * as a general-purpose register (integers, .rdata pointers < s_ram_wr_lo). */
        if (!s_no_hoist && s_ram_ok && s_ram_wr_lo < 0x03FBu) {
            int esp_cnt = 0, esp_fv = 0;
            for (i = 0; i < n; i++) {
                const Op *op = &ops[i];
                if (op->k == K_PUSH || op->k == K_POP || op->k == K_RET || op->k == K_CALL || op->k == K_CALLI)
                    esp_cnt++;
                if (op->mod != 3 && op->k != K_LEA && op->index < 0 && !op->seg && op->base == 4) {
                    int is_fv = USE_FV(em) && op->k == K_X87 && (op->sub == 0xD8 || op->sub == 0xD9);
                    esp_cnt++;
                    if (is_fv) esp_fv++;
                }
            }
            em->k = 0;
            em->eip = ops[0].eip;
            em->xsnap = em->xc;
            if (esp_cnt >= 2) {
                addis(0, ESP, -(int)(s_ram_wr_lo + 1u));
                rlwinm(12, 0, 16, 16, 31);
                if (esp_fv) rlwimi(12, ESP, 16, 14, 15);
                cmplwi(12, (int)(0x03FBu - s_ram_wr_lo));
                bail_if(em, BO_T, CR_GT);
                em->esp_ok = 1;
                em->esp_al4_ok = (uint8_t)(esp_fv != 0);
                em->esp_delta = 0;
            }
            /* Hoist the hottest non-ESP base GPR's RAM range check into CR1_GT
             * (zero bails: out-of-range/unaligned cleanly falls into the cold stub). */
            {
                int cnt[8] = {0}, wr[8] = {0}, fv[8] = {0}, dead[8] = {0};
                int best_r = -1, best_c = 1, r;
                dead[4] = 1;
                for (i = 0; i < n; i++) {
                    const Op *op = &ops[i];
                    if (op->k == K_INTERP || (!USE_FV(em) && op->k == K_X87))
                        break;
                    if (op->mod != 3 && op->k != K_LEA && op->index < 0 && !op->seg
                        && op->base >= 0 && op->base < 8 && !dead[op->base]
                        && op->disp >= -4096 && op->disp <= 4092) {
                        int b = op->base;
                        int is_rd = (op->k == K_MOV && op->dir == 1)
                                 || (op->k == K_ALU && (op->dir == 1 || op->sub == A_CMP))
                                 || op->k == K_TEST || op->k == K_MOVX || op->k == K_CMOV
                                 || op->k == K_IMUL || op->k == K_BSF || op->k == K_PUSH
                                 || (op->k == K_X87 && (op->sub == 0xD8 || (op->sub == 0xD9 && op->reg == 0)));
                        int is_fv = USE_FV(em) && op->k == K_X87 && (op->sub == 0xD8 || op->sub == 0xD9);
                        cnt[b]++;
                        if (!is_rd) wr[b] = 1;
                        if (is_fv) fv[b] = 1;
                    }
                    for (r = 0; r < 8; r++)
                        if (!dead[r] && op_kills_gpr(op, r))
                            dead[r] = 1;
                }
                /* the most used bases (2+ accesses) into cr2, cr3, cr4, then cr1 */
                {
                    static const int fld[4] = { 2, 3, 4, 1 };
                    int nf = s_no_crf ? 1 : 4, f;
                    for (f = 0; f < nf; f++) {
                        int fi = s_no_crf ? 1 : fld[f];
                        best_r = -1;
                        best_c = 1;
                        for (r = 0; r < 8; r++) {
                            if (cnt[r] > best_c) {
                                best_c = cnt[r];
                                best_r = r;
                            }
                        }
                        if (best_r < 0) break;
                        cnt[best_r] = 0;
                        if (wr[best_r]) {
                            addis(0, RG(best_r), -(int)(s_ram_wr_lo + 1u));
                            rlwinm(12, 0, 16, 16, 31);
                            if (fv[best_r]) rlwimi(12, RG(best_r), 16, 14, 15);
                            cmplwi_cr(fi, 12, (int)(0x03FBu - s_ram_wr_lo));
                        } else {
                            addis(0, RG(best_r), -2);
                            rlwinm(12, 0, 16, 16, 31);
                            if (fv[best_r]) rlwimi(12, RG(best_r), 16, 14, 15);
                            cmplwi_cr(fi, 12, 0x03FC);
                        }
                        em->cr_reg[fi - 1] = (int8_t)best_r;
                        em->cr_wr[fi - 1] = (uint8_t)(wr[best_r] != 0);
                        em->cr_al4[fi - 1] = (uint8_t)(fv[best_r] != 0);
                    }
                }
            }
        }
        for (i = 0; i < n; i++) {
            /* room for one more op's hot code and cold stubs inside the current chunk */
            if (i > 0 && (em->nst > MAX_STUBS - OP_STUBS || em->nbl > MAX_STUBS - OP_STUBS ||
                          (em->p - start) > (s_hot_end - s_hot_cur) - 128 ||
                          40 * em->nst + em->xst + 12 * em->nbl > (s_cold_end - s_cold_cur) - 64)) {
                n = i;
                pc = ops[n - 1].next;
                if (s_nblocks < MAX_BLOCKS) s_prof_ops[s_nblocks] = (uint16_t)n;
                goto again;
            }
            if (!(jit_bench_flags & JIT_BENCH_NO_PRELOAD) && i >= pre_end && !em->pre[i]
                && x87_pre_kind(&ops[i]) > 0) {
                pre_end = x87_preload_run(em, ops, n, i);
            }
            if (!(jit_bench_flags & JIT_BENCH_NO_PRELOAD) && !ops[i].end
                && ops[i].k == K_X87 && ops[i].mod != 3 && ops[i].sub == 0xD9
                && (ops[i].reg == 2 || ops[i].reg == 3)) {
                int bc = x87_store_m32_batch(em, ops, n, i);
                if (bc > 0) {
                    i += bc - 1;
                    continue;
                }
            }
            em->k = i;
            em->eip = ops[i].eip;
            if (ops[i].end)
                x87_end(em);            /* the stack as X86 has it, for the next block */
            em->xsnap = em->xc;
            emit_op(em, &ops[i]);
        }
        x87_end(em);
        if (!ops[n - 1].end) {
            go(em, pc);
        }
        hot_end = em->p;
        cold_start = em->p = s_cold_cur;
        patch_bc(br, BO_T, CR_LT, em->p);
        limm(em, 3, eip);
        li(4, EXIT_BUDGET);
        b_to(em, s_exit);
        emit_stubs(em);
        s_hot_cur = hot_end;
        s_cold_cur = em->p;
    } else {
        limm(em, 3, eip);
        li(4, eip - c->kernel_base < c->kernel_size ? EXIT_MISS : EXIT_INTERP);
        b_to(em, s_exit);
        hot_end = em->p;
        cold_start = s_cold_cur;
        s_hot_cur = hot_end;
    }
    s_cur = s_hot_cur;
#ifdef JIT_TRACE
    {
        char path[512];
        FILE *f;
        snprintf(path, sizeof path, "%s/block_%08X.bin", getenv("JIT_TRACE_DIR") ? getenv("JIT_TRACE_DIR") : ".", eip);
        f = fopen(path, "wb");
        if (f) { fwrite(start, 4, (size_t)(hot_end - start), f); fclose(f); }
        snprintf(path, sizeof path, "%s/cold_%08X.bin", getenv("JIT_TRACE_DIR") ? getenv("JIT_TRACE_DIR") : ".", eip);
        f = fopen(path, "wb");
        if (f) { fwrite(cold_start, 4, (size_t)(s_cold_cur - cold_start), f); fclose(f); }
        fprintf(stderr, "[jit] block %08X: %d ops, %u hot + %u cold words\n",
                eip, n, (unsigned)(hot_end - start), (unsigned)(s_cold_cur - cold_start));
    }
#endif
    flush_code(start, (size_t)(hot_end - start) * 4);
    if (s_cold_cur > cold_start)
        flush_code(cold_start, (size_t)(s_cold_cur - cold_start) * 4);
    if (em->xc.fcw) {
        s_x87_pc[(c->fcw >> 8) & 3]++;
        s_x87_cw = c->fcw;
    }
    if (s_nblocks < MAX_BLOCKS) s_prof_end[s_nblocks] = pc > eip ? pc : eip + 1;
    if (s_nblocks < MAX_BLOCKS) s_prof_hot[s_nblocks] = (uint16_t)(hot_end - start);
    block_insert(eip, pc > eip ? pc : eip + 1, start);
    for (i = 0; i < em->nex && s_nlinks < MAX_LINKS; i++) {
        Link *l = &s_links[s_nlinks];
        uint32_t h = link_hash(em->ex_eip[i]);
        int b = idx_find(em->ex_eip[i]);
        l->site = em->ex_site[i];
        l->orig = em->ex_lim[i] ? *l->site : 0;
        l->eip = em->ex_eip[i];
        l->to = -1;
        l->next = s_link_head[h];
        s_link_head[h] = ++s_nlinks;
        if (b >= 0) {
            l->to = b;
            link_patch(l, (const uint32_t *)(uintptr_t)s_blocks[b].code);
        }
    }
    g_jit_stats.blocks++;
}

/* ── Shared code: entry, dispatch, exit ────────────────────── */

static void gen_shared(void)
{
    Em *em = &s_em;
    int r, i;
    uint32_t *miss_br;
    s_gen_fv = !!X87_VMX;
    s_gen_hyb = !s_gen_fv && !!X87_HYB;
    s_gen_ffp = !!FAST_FP;
    s_gen_prof = !!(jit_options & JIT_OPT_PROF);
    em->p = s_pool;

    /* int entry(X86 *c, uint32_t eip, JitShared hash *) */
    s_entry_fn = em->p;
    mflr(0);
    stwu(1, -FRAME, 1);
    for (r = 14; r <= 31; r++) {
        if (PPC64) std_(r, SAVE + 8 * (r - 14), 1);
        else stw(r, SAVE + 8 * (r - 14), 1);
    }
    for (r = 14; r <= 21; r++) stfd(r, FSAVE + 8 * (r - 14), 1);
    for (r = 22; r <= 24; r++) stfd(r, F2SAVE + 8 * (r - 22), 1);
    for (r = 20; r <= 31; r++) { li(11, VSAVE + 16 * (r - 20)); stvx(r, 1, 11); }
    stw(0, LRSAVE, 1);
    mfcr(0);
    stw(0, CRSAVE, 1);
    rlwinm(RC, 3, 0, 0, 31);
    for (i = 0; i < 8; i++) { li(11, OFF(xmm) + 16 * i); lvx(VXR(i), RC, 11); }
    x87_load_all(em);
    limm(em, 11, (uint32_t)(uintptr_t)s_x87k);
    lfd(XMIN, X87K(0), 11);
    lfd(XINF, X87K(1), 11);
    lfd(XZERO, X87K(2), 11);
    /* emit_sse_vmx / X87_VMX constants, for the whole run */
    vspltisw(VABS, -1);
    vspltisw(0, 1);
    vsrw(VABS, VABS, 0);        /* 0x7FFFFFFF */
    if (s_gen_ffp > 0) {
        vnor(VNEG0, VABS, VABS);/* 0x80000000 (-0.0f) */
        vspltisb(V3, 3);        /* {3,3,...,3} for mem_fv byte-swap */
    } else {
        vspltisw(VINF, -1);
        vspltisw(0, -8);
        vslw(VINF, VINF, 0);
        vspltisw(0, 1);
        vsrw(VINF, VINF, 0);    /* 0x7F800000 */
        vspltisw(VTHR, 1);
        vspltisw(0, -3);
        vslw(VTHR, VTHR, 0);    /* 0x20000000: 2^-63 */
    }
    li(11, 0);
    lvsl(VSWAP, 0, 11);         /* 0 1 2 ... 15 */
    vspltisb(0, 3);
    vxor(VSWAP, VSWAP, 0);      /* 3 2 1 0 7 6 5 4 ... */
    addis(RPT, 5, HASH_BYTES >> 16);
    lwz(RRAM, H_RAM, 5);
    lwz(RBUD, OFF(jit_left), RC);
    for (i = 0; i < 8; i++) lwz(RG(i), OFF(r) + 4 * i, RC);
    lwz(LK, OFF(lf_kind), RC);
    lwz(LA, OFF(lf_a), RC);
    lwz(LB, OFF(lf_b), RC);
    lwz(LR, OFF(lf_res), RC);
    li(12, RAS_DUMMY);
    stw(12, RAS_SP, 1);
    li(0, 0);
    for (i = 0; i < 16; i++) stw(0, RAS_BASE + 8 * i, 1); /* initialize empty RAS */
    mr(3, 4);

    /* dispatch: r3 = eip */
    s_dispatch = em->p;
    if (jit_options & JIT_OPT_PROF) {       /* lookups by hash: r0, r11 */
        limm(em, 11, (uint32_t)(uintptr_t)&s_ndispatch);
        lwz(0, 0, 11);
        addi(0, 0, 1);
        stw(0, 0, 11);
    }
    rlwinm(12, 3, 3, 13, 28);
    add(12, 12, RPT);
    addis(12, 12, -(HASH_BYTES >> 16));
    lwz(11, 0, 12);
    cmplw(11, 3);
    miss_br = em->p;
    E(0);
    lwz(12, 4, 12);
    mtctr(12);
    bctr();
    s_miss = em->p;
    patch_bc(miss_br, BO_F, CR_EQ, s_miss);
    li(4, EXIT_MISS);

    /* exit: r3 = eip, r4 = why */
    s_exit = em->p;
    stw(3, OFF(eip), RC);
    for (i = 0; i < 8; i++) { li(11, OFF(xmm) + 16 * i); stvx(VXR(i), RC, 11); }
    x87_store_all(em);
    for (i = 0; i < 8; i++) stw(RG(i), OFF(r) + 4 * i, RC);
    stw(LK, OFF(lf_kind), RC);
    stw(LA, OFF(lf_a), RC);
    stw(LB, OFF(lf_b), RC);
    stw(LR, OFF(lf_res), RC);
    stw(RBUD, OFF(jit_left), RC);
    mr(3, 4);
    lwz(0, CRSAVE, 1);
    mtcrf(0x38, 0);             /* cr2-cr4 back as the caller had them */
    lwz(0, LRSAVE, 1);
    mtlr(0);
    for (r = 14; r <= 31; r++) {
        if (PPC64) ld_(r, SAVE + 8 * (r - 14), 1);
        else lwz(r, SAVE + 8 * (r - 14), 1);
    }
    for (r = 14; r <= 21; r++) lfd(r, FSAVE + 8 * (r - 14), 1);
    for (r = 22; r <= 24; r++) lfd(r, F2SAVE + 8 * (r - 22), 1);
    for (r = 20; r <= 31; r++) { li(11, VSAVE + 16 * (r - 20)); lvx(r, 1, 11); }
    addi(1, 1, FRAME);
    blr();

    /* MMX entry when XTOP != 0: store x87 stack, reset fpu_top = 0, reload */
    s_mmx_top0 = em->p;
    x87_store_all(em);
    lwz(12, RAS_SP, 1);
    li(0, 0);
    stwx(0, 1, 12);             /* LR was clobbered by bl s_mmx_top0 */
    stw(0, OFF(fpu_top), RC);
    x87_load_all(em);
    blr();

    /* Shared cold spill/unspill around C helper calls (keeps blocks small) */
    s_spill = em->p;
    lwz(12, RAS_SP, 1);
    li(0, 0);
    stwx(0, 1, 12);             /* LR was clobbered by bl s_spill */
    for (r = 3; r <= 10; r++) stw(r, SPILL + 4 * (r - 3), 1);
    if (s_gen_fv > 0) {
        for (r = 0; r < FMC_N; r++) { li(12, VSPILL + 16 * r); stvx(FMC0 + r, 1, 12); }
        for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); stvx(XVF + r, 1, 12); }
    } else if (s_gen_hyb > 0) {
        uint32_t *br_dbl, *br_done;
        cmpwi(XBITS, 0);
        br_dbl = em->p; E(0);
        for (r = 0; r < FMC_N; r++) { li(12, VSPILL + 16 * r); stvx(FMC0 + r, 1, 12); }
        for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); stvx(XVF + r, 1, 12); }
        br_done = em->p; E(0);
        patch_bc(br_dbl, BO_F, CR_LT, em->p);
        for (r = 0; r < 4; r++) stfd(FPR_MC0 + r, VSPILL + 8 * r, 1);
        patch_b(br_done, em->p);
    } else {
        for (r = 0; r < 4; r++) stfd(FPR_MC0 + r, VSPILL + 8 * r, 1);
    }
    blr();

    s_unspill = em->p;
    for (r = 3; r <= 10; r++) lwz(r, SPILL + 4 * (r - 3), 1);
    if (s_gen_fv > 0) {
        for (r = 0; r < FMC_N; r++) { li(12, VSPILL + 16 * r); lvx(FMC0 + r, 1, 12); }
        for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); lvx(XVF + r, 1, 12); }
    } else if (s_gen_hyb > 0) {
        uint32_t *br_dbl, *br_done;
        cmpwi(XBITS, 0);
        br_dbl = em->p; E(0);
        for (r = 0; r < FMC_N; r++) { li(12, VSPILL + 16 * r); lvx(FMC0 + r, 1, 12); }
        for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); lvx(XVF + r, 1, 12); }
        br_done = em->p; E(0);
        patch_bc(br_dbl, BO_F, CR_LT, em->p);
        for (r = 0; r < 4; r++) lfd(FPR_MC0 + r, VSPILL + 8 * r, 1);
        patch_b(br_done, em->p);
    } else {
        for (r = 0; r < 4; r++) lfd(FPR_MC0 + r, VSPILL + 8 * r, 1);
    }
    blr();

    /* Hybrid x87 register-file conversion trampolines (r0, r11, f0 only) */
    if (s_gen_hyb > 0) {
        uint32_t *br_empty;
        s_dbl_to_fv = em->p;
        lwz(11, RAS_SP, 1);
        li(0, 0);
        stwx(0, 1, 11);
        andi_(11, XBITS, 0xFF);
        cmplwi(11, 0xFF);
        br_empty = em->p; E(0);
        hyb_count(em, 0);
        for (i = 0; i < 8; i++) {
            frsp(0, XF + i);
            stfs(0, FSCR, 1);
            li(11, FSCR);
            lvewx(XVF + i, 1, 11);
            vspltw(XVF + i, XVF + i, 0);
        }
        patch_bc(br_empty, BO_T, CR_EQ, em->p);
        oris(XBITS, XBITS, 0x8000);
        blr();

        s_fv_to_dbl = em->p;
        lwz(11, RAS_SP, 1);
        li(0, 0);
        stwx(0, 1, 11);
        andi_(11, XBITS, 0xFF);
        cmplwi(11, 0xFF);
        br_empty = em->p; E(0);
        hyb_count(em, 1);
        for (i = 0; i < 8; i++) {
            li(11, FSCR);
            stvewx(XVF + i, 1, 11);
            lfs(XF + i, FSCR, 1);
        }
        patch_bc(br_empty, BO_T, CR_EQ, em->p);
        rlwinm(XBITS, XBITS, 0, 1, 31);
        blr();
    }

    s_next = s_debug ? s_miss : s_dispatch;

    /* Shared native hook trampoline: r4 = hook index, LR = fallback translated block */
    {
        uint32_t *br_fb, *br_bud;
        s_hook = em->p;
        mflr(0);
        stw(0, SPILL + 0, 1);
        lwz(12, RAS_SP, 1);
        li(0, 0);
        stwx(0, 1, 12);             /* LR was clobbered by bl s_hook */
        for (i = 0; i < 8; i++) stw(RG(i), OFF(r) + 4 * i, RC);
        if (s_gen_fv > 0) {
            for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); stvx(XVF + r, 1, 12); }
        } else if (s_gen_hyb > 0) {
            uint32_t *br_sk;
            cmpwi(XBITS, 0);
            br_sk = em->p; E(0);
            for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); stvx(XVF + r, 1, 12); }
            patch_bc(br_sk, BO_F, CR_LT, em->p);
        }
        mr(3, RC);
        call_helper(em, H_HOOK);
        if (s_gen_fv > 0) {
            for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); lvx(XVF + r, 1, 12); }
        } else if (s_gen_hyb > 0) {
            uint32_t *br_sk;
            cmpwi(XBITS, 0);
            br_sk = em->p; E(0);
            for (r = 0; r < 8; r++) { li(12, VSPILL_XVF + 16 * r); lvx(XVF + r, 1, 12); }
            patch_bc(br_sk, BO_F, CR_LT, em->p);
        }
        cmpwi(3, 0);
        br_fb = em->p; E(0);
        for (i = 0; i < 8; i++) lwz(RG(i), OFF(r) + 4 * i, RC);
        lwz(3, OFF(eip), RC);
        addi(RBUD, RBUD, -1);
        cmpwi(RBUD, 0);
        br_bud = em->p; E(0);
        b_to(em, s_next);
        patch_bc(br_bud, BO_F, CR_GT, em->p);
        li(4, EXIT_BUDGET);
        b_to(em, s_exit);
        patch_bc(br_fb, BO_T, CR_EQ, em->p);
        lwz(0, SPILL + 0, 1);
        mtlr(0);
        blr();
    }

    /* Native hook trampoline for hooks that read/modify the x87 stack. */
    {
        uint32_t *br_fb, *br_bud;
        s_hook_x87 = em->p;
        mflr(0);
        stw(0, SPILL + 0, 1);
        lwz(12, RAS_SP, 1);
        li(0, 0);
        stwx(0, 1, 12);
        for (i = 0; i < 8; i++) stw(RG(i), OFF(r) + 4 * i, RC);
        x87_store_all(em);
        mr(3, RC);
        call_helper(em, H_HOOK);
        cmpwi(3, 0);
        br_fb = em->p; E(0);
        for (i = 0; i < 8; i++) lwz(RG(i), OFF(r) + 4 * i, RC);
        x87_load_all(em);
        lwz(3, OFF(eip), RC);
        addi(RBUD, RBUD, -1);
        cmpwi(RBUD, 0);
        br_bud = em->p; E(0);
        b_to(em, s_next);
        patch_bc(br_bud, BO_F, CR_GT, em->p);
        li(4, EXIT_BUDGET);
        b_to(em, s_exit);
        patch_bc(br_fb, BO_T, CR_EQ, em->p);
        if (s_gen_fv > 0)
            x87_load_all(em);
        lwz(0, SPILL + 0, 1);
        mtlr(0);
        blr();
    }

    s_code0 = em->p;
    flush_code(s_pool, (size_t)(em->p - s_pool) * 4);
}

/* ── Public ────────────────────────────────────────────────── */

void jit_flush(void)
{
    uint32_t i;
    if (s_gen_fv != !!X87_VMX || s_gen_hyb != (!X87_VMX && !!X87_HYB) || s_gen_ffp != !!FAST_FP || s_gen_prof != !!(jit_options & JIT_OPT_PROF))
        gen_shared();
    for (i = 0; i < (1u << 16); i++) {
        s_sh->hash[i].eip = 0xFFFFFFFFu;
        s_sh->hash[i].code = (uint32_t)(uintptr_t)s_miss;
    }
    for (i = 0; i < (1u << 20); i++)
        s_pt[i] &= ~PT_CODE;
    memset(s_idx, 0, IDX_SIZE * sizeof *s_idx);
    memset(s_link_head, 0, LINK_HEADS * sizeof *s_link_head);
    s_nlinks = 0;
    if (jit_options & JIT_OPT_PROF) prof_fold();
    s_nblocks = 0;
    pool_reset_chunks();
    g_jit_stats.flushes++;
}

static void invalidate_page_ex(uint32_t page, int smc)
{
    uint32_t i, lo = page << 12, hi = lo + 0x1000;
    for (i = 0; i < s_nblocks; i++) {
        Block *b = &s_blocks[i];
        if (b->start < hi && b->end > lo) {
            uint32_t h = b->start & 0xFFFF;
            uint32_t li = s_link_head[link_hash(b->start)];
            if (s_sh->hash[h].eip == b->start && s_sh->hash[h].code == b->code) {
                s_sh->hash[h].eip = 0xFFFFFFFFu;
                s_sh->hash[h].code = (uint32_t)(uintptr_t)s_miss;
            }
            while (li) {                /* exits chained into it: back to the dispatcher */
                Link *l = &s_links[li - 1];
                if (l->to == (int32_t)i) {
                    l->to = -1;
                    link_patch(l, s_next);
                }
                li = l->next;
            }
            b->start = b->end = 0;
        }
    }
    if (smc) {
        for (i = 0; i < s_nhooks; i++)
            if (s_hooks[i].eip >= lo && s_hooks[i].eip < hi)
                s_hooks[i].fn = NULL;
    }
    s_pt[page] &= ~PT_CODE;
    g_jit_stats.smc++;
}
static void invalidate_page(uint32_t page) { invalidate_page_ex(page, 1); }

void jit_hook_clear(void)
{
    s_nhooks = 0;
    if (s_pool)
        jit_flush();
}

static int jit_hook_add_ex(uint32_t eip, JitHookFn fn, void *user, uint8_t x87)
{
    uint32_t i;
    if (!eip || !fn)
        return -1;
    for (i = 0; i < s_nhooks; i++) {
        if (s_hooks[i].eip == eip) {
            s_hooks[i].fn = fn;
            s_hooks[i].user = user;
            s_hooks[i].x87 = x87;
            if (s_pt && (s_pt[eip >> 12] & PT_CODE))
                invalidate_page_ex(eip >> 12, 0);
            return (int)i;
        }
    }
    if (s_nhooks >= MAX_HOOKS)
        return -1;
    i = s_nhooks++;
    s_hooks[i].eip = eip;
    s_hooks[i].fn = fn;
    s_hooks[i].user = user;
    s_hooks[i].x87 = x87;
    if (s_pt && (s_pt[eip >> 12] & PT_CODE))
        invalidate_page_ex(eip >> 12, 0);
    return (int)i;
}

int jit_hook_add(uint32_t eip, JitHookFn fn, void *user)
{
    return jit_hook_add_ex(eip, fn, user, 0);
}

int jit_hook_add_x87(uint32_t eip, JitHookFn fn, void *user)
{
    return jit_hook_add_ex(eip, fn, user, 1);
}

void jit_invalidate(uint32_t va, uint32_t len)
{
    uint32_t pg;
    if (!len) return;
    for (pg = va >> 12; pg <= (va + len - 1) >> 12; pg++)
        if (s_pt[pg] & PT_CODE)
            invalidate_page(pg);
}

void jit_mem_changed(void)
{
    uint32_t i;
    if (s_ram_ok) {
        /* blocks take guest RAM as one block at s_sh->ram: should that have
         * moved, none of them may run again */
        uint32_t old = s_sh->ram;
        ram_check(s_ram_g);
        if (!s_ram_ok || s_sh->ram != old) {
            fprintf(stderr, "[jit] guest RAM is no longer one block at %08X: every translation dropped\n", old);
            jit_flush();
        }
    }
    for (i = 0; i < (1u << 20); i++)
        s_pt[i] = PT_SLOW | (s_pt[i] & PT_CODE);
}

#ifdef JIT_QEMU
/* the test harness: [va, va+len) back to the slow path, so its next accesses take the C call */
void jit_test_forget(uint32_t va, uint32_t len)
{
    uint32_t pg;
    for (pg = va >> 12; pg <= (va + len - 1) >> 12; pg++)
        s_pt[pg] = PT_SLOW | (s_pt[pg] & PT_CODE);
}

/* the test harness: translate one block, report where its code went and the x86 it covers */
uint32_t jit_test_xlate(X86 *c, uint32_t eip, uint32_t **code, uint32_t *end)
{
    uint32_t *before;
    if (s_gen_fv != !!X87_VMX || s_gen_hyb != (!X87_VMX && !!X87_HYB) || s_gen_ffp != !!FAST_FP || s_gen_prof != !!(jit_options & JIT_OPT_PROF))
        jit_flush();
    translate(c, eip);
    before = (uint32_t *)(uintptr_t)s_blocks[s_nblocks - 1].code;
    *code = before;
    *end = s_blocks[s_nblocks - 1].end;
    return (uint32_t)(s_hot_cur - before);
}
#endif

int jit_init(void *pool, size_t bytes)
{
    uint32_t i;
    {
        const char *pd = getenv("RECOMP_JIT_PAD");
        const char *hr = getenv("RECOMP_JIT_HYB_RANGE");
        if (pd) {
            s_test_pad = atoi(pd);
            fprintf(stderr, "[jit] RECOMP_JIT_PAD=%d: nops in every block (experiment)\n", s_test_pad);
        }
        if (hr) {
            char *end;
            s_hyb_lo = (uint32_t)strtoul(hr, &end, 16);
            s_hyb_hi = *end == '-' ? (uint32_t)strtoul(end + 1, NULL, 16) : 0xFFFFFFFFu;
            fprintf(stderr, "[jit] hybrid x87 only for %08X-%08X\n", s_hyb_lo, s_hyb_hi);
        }
    }
    {
        const char *no = getenv("RECOMP_JIT_NO");
        if (no) {
            s_no_ras = strstr(no, "ras") != NULL;
            s_no_peek = strstr(no, "peek") != NULL;
            s_no_hoist = strstr(no, "hoist") != NULL;
            s_no_rep = strstr(no, "rep") != NULL;
            s_no_cfinl = strstr(no, "cfinl") != NULL;
            s_no_crf = strstr(no, "crf") != NULL;
            fprintf(stderr, "[jit] RECOMP_JIT_NO=%s: ras %d peek %d hoist %d rep %d\n",
                    no, !s_no_ras, !s_no_peek, !s_no_hoist, !s_no_rep);
        }
    }
    /* JitShared and the page table in one block: JIT code reaches both from RPT */
    s_sh = (JitShared *)malloc(sizeof *s_sh + (1u << 20) * 4);
    s_pt = s_sh ? (uint32_t *)(s_sh + 1) : NULL;
    s_blocks = (Block *)malloc(MAX_BLOCKS * sizeof *s_blocks);
    s_idx = (uint32_t *)calloc(IDX_SIZE, sizeof *s_idx);
    s_links = (Link *)malloc(MAX_LINKS * sizeof *s_links);
    s_link_head = (uint32_t *)calloc(LINK_HEADS, sizeof *s_link_head);
    if (!s_idx || !s_links || !s_link_head)
        return -1;
    if (!s_sh || !s_pt || !s_blocks || bytes < (1u << 20))
        return -1;
    for (i = 0; i < (1u << 20); i++) s_pt[i] = PT_SLOW;
    memset(s_sh, 0, sizeof *s_sh);
    vperm_init();
    mm_vperm_init();
    s_sh->helper[0] = (uint32_t)(uintptr_t)h_rd;
    s_sh->helper[1] = (uint32_t)(uintptr_t)h_wr;
    s_sh->helper[2] = (uint32_t)(uintptr_t)h_flags;
    s_sh->helper[3] = (uint32_t)(uintptr_t)h_step;
    s_sh->helper[4] = (uint32_t)(uintptr_t)h_mmx;
    s_sh->helper[5] = (uint32_t)(uintptr_t)h_hook;
    s_sh->helper[6] = (uint32_t)(uintptr_t)h_x87;
    s_sh->pt = (uint32_t)(uintptr_t)s_pt;
    s_pool = (uint32_t *)pool;
    s_pool_end = s_pool + bytes / 4;
    gen_shared();
    jit_flush();
    g_jit_stats.flushes = 0;
    return 0;
}

typedef int (*EntryFn)(X86 *c, uint32_t eip, void *hash);

/* RECOMP_JIT_DEBUG: every block returns here, and the last 64 are kept */
#define RING 8192
static struct { uint32_t eip, r[8], lf_kind, eflags; } s_ring[RING];
static unsigned s_ring_n;

void jit_set_debug(int on) { s_debug = on; }

/* What the interpreter runs for the JIT, by opcode: key = prefixes (bit 16
 * 66, 17 F3, 18 F2, 19 F0) | first byte << 8 | second byte for 0F xx, else
 * the ModRM reg field for group opcodes (80-83 C0 C1 D0-D3 F6 F7 FE FF D8-DF) */
#define OPH 1024
static struct { uint32_t key, n; } s_oph[OPH];

static void oph_count(const X86 *c)
{
    uint32_t key = 0, op, i, h;
    const uint8_t *p = guest_ptr(c->g, c->eip, 1);
    if (!p) return;
    for (i = 0; i < 8; i++) {
        p = guest_ptr(c->g, c->eip + i, 1);
        if (!p) return;
        op = *p;
        if (op == 0x66) key |= 1u << 16;
        else if (op == 0xF3) key |= 1u << 17;
        else if (op == 0xF2) key |= 1u << 18;
        else if (op == 0xF0) key |= 1u << 19;
        else if (op == 0x64 || op == 0x65 || op == 0x2E || op == 0x36 || op == 0x3E || op == 0x26) { }
        else break;
    }
    p = guest_ptr(c->g, c->eip + i + 1, 1);
    key |= op << 8;
    if (p && (op == 0x0F || (op >= 0x80 && op <= 0x83) || op == 0xC0 || op == 0xC1 || (op >= 0xD0 && op <= 0xDF)
              || op == 0xF6 || op == 0xF7 || op == 0xFE || op == 0xFF))
        key |= op == 0x0F ? *p : 0x100000u | ((*p >> 3) & 7);
    for (h = (key * 2654435761u) >> 22, i = 0; i < OPH; i++, h = (h + 1) % OPH) {
        if (s_oph[h].key == key || !s_oph[h].n) {
            s_oph[h].key = key;
            s_oph[h].n++;
            return;
        }
    }
}

void jit_report(void (*out)(const char *line))
{
    char line[200];
    int shown = 0, pos = 0;
    uint64_t total = 0;
    unsigned i;
    for (i = 0; i < OPH; i++) total += s_oph[i].n;
    pos = snprintf(line, sizeof line, "[jit] interpreted (%llu):", (unsigned long long)total);
    while (shown < 24) {
        unsigned best = OPH;
        for (i = 0; i < OPH; i++)
            if (s_oph[i].n && (best == OPH || s_oph[i].n > s_oph[best].n)) best = i;
        if (best == OPH) break;
        pos += snprintf(line + pos, sizeof line - (size_t)pos, " %s%s%s%02X%s%X=%u%%",
                        s_oph[best].key & 0x10000 ? "66." : "", s_oph[best].key & 0x20000 ? "F3." : "",
                        s_oph[best].key & 0x40000 ? "F2." : "", (s_oph[best].key >> 8) & 0xFF,
                        (s_oph[best].key & 0x100000) ? "/" : ((s_oph[best].key >> 8) & 0xFF) == 0x0F ? "." : "",
                        (s_oph[best].key & 0x100000) ? s_oph[best].key & 7 : s_oph[best].key & 0xFF,
                        (unsigned)(s_oph[best].n * 100 / (total ? total : 1)));
        s_oph[best].n = 0;
        shown++;
        if (pos > 150 || shown == 24) { out(line); pos = snprintf(line, sizeof line, "[jit]  "); if (shown == 24) pos = 0; }
    }
    if (pos > 8) out(line);
    memset(s_oph, 0, sizeof s_oph);
    snprintf(line, sizeof line, "[jit] x87 blocks by precision: single %u, double %u, extended %u (last control word %04X)",
             s_x87_pc[0], s_x87_pc[2], s_x87_pc[3], s_x87_cw);
    out(line);
    if (jit_options & JIT_OPT_PROF) {
        uint64_t tot = 0;
        int k;
        prof_fold();
        for (i = 0; i < PROF_H; i++) tot += s_prof_h[i].ins;
        {
            uint64_t ent = 0;
            for (i = 0; i < PROF_H; i++) ent += s_prof_h[i].ent;
            snprintf(line, sizeof line, "[jprof] %llu block entries, %u dispatcher lookups since the last report",
                     (unsigned long long)ent, s_ndispatch);
            out(line);
            s_ndispatch = 0;
            snprintf(line, sizeof line, "[jprof] C helpers: rd %u wr %u flags %u step %u mmx %u hook %u x87 %u",
                     s_hcnt[0], s_hcnt[1], s_hcnt[2], s_hcnt[3], s_hcnt[4], s_hcnt[5], s_hcnt[6]);
            out(line);
            memset((void *)s_hcnt, 0, sizeof s_hcnt);
            {
                int pos = snprintf(line, sizeof line, "[jprof] flags helper by eip:"), t;
                for (t = 0; t < 9 && pos < 170; t++) {
                    unsigned b = FEH, h2;
                    for (h2 = 0; h2 < FEH; h2++)
                        if (s_feh[h2].n && (b == FEH || s_feh[h2].n > s_feh[b].n)) b = h2;
                    if (b == FEH) break;
                    pos += snprintf(line + pos, sizeof line - pos, " %08X:%u", s_feh[b].eip, s_feh[b].n);
                    s_feh[b].n = 0;
                }
                out(line);
                memset(s_feh, 0, sizeof s_feh);
            }
            for (i = 0; i < 2; i++) {
                int pos = snprintf(line, sizeof line, "[jprof] slow %s by MB:", i ? "writes" : "reads"), h2;
                for (h2 = 0; h2 < 64; h2++)
                    if (s_hpage[i][h2] > 1000 && pos < (int)sizeof line - 24)
                        pos += snprintf(line + pos, sizeof line - pos, h2 < 48 ? " %02X.xMB:%u" : " %Xxxxxxxx:%u", h2 < 48 ? h2 : h2 - 48, s_hpage[i][h2]);
                out(line);
            }
            memset(s_hpage, 0, sizeof s_hpage);
        }
        snprintf(line, sizeof line, "[jprof] %llu guest insns in JIT blocks since the last report; top blocks:",
                 (unsigned long long)tot);
        out(line);
        for (k = 0; k < 40 && tot; k++) {
            unsigned best = PROF_H;
            for (i = 0; i < PROF_H; i++)
                if (s_prof_h[i].ins && (best == PROF_H || s_prof_h[i].ins > s_prof_h[best].ins)) best = i;
            if (best == PROF_H) break;
            snprintf(line, sizeof line, "[jprof] %08X-%08X %5.2f%% %llu entries %llu insns",
                     s_prof_h[best].eip, s_prof_h[best].end, s_prof_h[best].ins * 100.0 / tot,
                     (unsigned long long)s_prof_h[best].ent, (unsigned long long)s_prof_h[best].ins);
            out(line);
            s_prof_h[best].ins = 0;     /* shown: out of the next pick */
        }
        if (jit_ptime) {
            /* time per block: a tick is 64 CPU cycles (3.2 GHz over the 50 MHz timebase) */
            uint64_t tt = 0, tl = 0;
            for (i = 0; i < PROF_H; i++) { tt += s_prof_h[i].tick; tl += s_prof_h[i].nlong; }
            snprintf(line, sizeof line, "[jptime] %llu ticks (%.1f ms) charged to blocks, %llu long gaps; top blocks by time:",
                     (unsigned long long)tt, tt / 50000.0, (unsigned long long)tl);
            out(line);
            for (k = 0; k < 40 && tt; k++) {
                unsigned best = PROF_H;
                for (i = 0; i < PROF_H; i++)
                    if (s_prof_h[i].tick && (best == PROF_H || s_prof_h[i].tick > s_prof_h[best].tick)) best = i;
                if (best == PROF_H) break;
                {
                    double cyc = s_prof_h[best].ent ? s_prof_h[best].tick * 64.0 / s_prof_h[best].ent : 0;
                    snprintf(line, sizeof line, "[jptime] %08X-%08X %5.2f%% %llu entries %.0f cyc/entry %u ops %u hot words %.1f cyc/op %.2f cyc/word %llu long",
                             s_prof_h[best].eip, s_prof_h[best].end, s_prof_h[best].tick * 100.0 / tt,
                             (unsigned long long)s_prof_h[best].ent, cyc, s_prof_h[best].ops, s_prof_h[best].hot,
                             s_prof_h[best].ops ? cyc / s_prof_h[best].ops : 0, s_prof_h[best].hot ? cyc / s_prof_h[best].hot : 0,
                             (unsigned long long)s_prof_h[best].nlong);
                }
                out(line);
                s_prof_h[best].tick = 0;
            }
        }
        memset(s_prof_h, 0, sizeof s_prof_h);
        if (s_gen_hyb > 0) {
            snprintf(line, sizeof line, "[jprof] hybrid x87: %u double->single and %u single->double conversions; blocks %u single, %u double",
                     s_hyb_cnt[0], s_hyb_cnt[1], s_hyb_cnt[2], s_hyb_cnt[3]);
            out(line);
            s_hyb_cnt[0] = s_hyb_cnt[1] = 0;
        }
    }
}

void jit_debug_dump(void (*out)(const char *line))
{
    unsigned i, n = s_ring_n < RING ? s_ring_n : RING, skip = 0, last;
    char line[200];
    if (!s_debug || !out || !n) return;
    /* the run of blocks in the last block's 1 MB, then the 48 before it:
     * how the guest got where it crashed */
    last = s_ring[(s_ring_n - 1) % RING].eip >> 20;
    while (skip + 1 < n && s_ring[(s_ring_n - 2 - skip) % RING].eip >> 20 == last) skip++;
    if (skip > 8) {
        snprintf(line, sizeof line, "[jit] (%u blocks in %03X00000 before the crash; the ones before them:)", skip, last);
        out(line);
        n -= skip;
    } else {
        skip = 0;
    }
    if (n > 48 + 8) n = 48 + 8;
    for (i = n; i > 0; i--) {
        unsigned k = (s_ring_n - skip - i) % RING;
        snprintf(line, sizeof line,
                 "[jit] -%03u eip %08X eax %08X ecx %08X edx %08X ebx %08X esp %08X ebp %08X esi %08X edi %08X lf %X ef %X",
                 i + skip, s_ring[k].eip, s_ring[k].r[0], s_ring[k].r[1], s_ring[k].r[2], s_ring[k].r[3], s_ring[k].r[4],
                 s_ring[k].r[5], s_ring[k].r[6], s_ring[k].r[7], s_ring[k].lf_kind, s_ring[k].eflags);
        out(line);
    }
}

/* An instruction the translator doesn't know, run from inside a block: the
 * block stored the registers, eip and lazy flags. 0: carry on at c->eip
 * (the instruction is already counted in the block's budget); else c->stop. */
static int h_step(X86 *c)
{
    s_hcnt[3]++;
    uint64_t before = c->icount;
    X86Stop st;
    if (s_debug) ring_add(c);
    oph_count(c);
    h_flags(c);
    st = x86_run(c, 1);
    g_jit_stats.insns_interp++;
    if (st == X86_STOP_BUDGET) {
        c->icount = before;
        c->stop = X86_STOP_NONE;
        return 0;
    }
    return 1;
}

static void ring_add(const X86 *c)
{
    unsigned k = s_ring_n++ % RING;
    s_ring[k].eip = c->eip;
    memcpy(s_ring[k].r, c->r, sizeof c->r);
    s_ring[k].lf_kind = c->lf_kind;
    s_ring[k].eflags = c->eflags;
}

X86Stop jit_run(X86 *c, uint64_t max_insns)
{
    uint64_t left = max_insns;
    EntryFn entry;
    if (s_gen_fv != !!X87_VMX || s_gen_ffp != !!FAST_FP || s_gen_prof != !!(jit_options & JIT_OPT_PROF))
        jit_flush();
    entry = (EntryFn)(uintptr_t)s_entry_fn;
    if ((uintptr_t)c->xmm & 15) {       /* the entry's lvx would quietly read the wrong bytes */
        fprintf(stderr, "[jit] X86 at %p: xmm not 16-aligned\n", (void *)c);
        abort();
    }
#if PPC64
    __asm__ volatile("isync" : : : "memory");   /* blocks another thread wrote */
#endif
    c->stop = X86_STOP_NONE;
    for (;;) {
        uint32_t chunk, used;
        int why;
        X86Stop st;
        if (!left) {
            h_flags(c);
            c->stop = X86_STOP_BUDGET;
            c->stop_eip = c->eip;
            return c->stop;
        }
        if (c->eip - c->kernel_base < c->kernel_size
            && (s_kdecline == c->eip || hook_find(c->eip) < 0)) {
            s_kdecline = 0;
            h_flags(c);
            c->stop = X86_STOP_KERNEL;
            c->stop_eip = c->eip;
            return c->stop;
        }
        chunk = left > 0x40000000u ? 0x40000000u : (uint32_t)left;
        c->jit_left = chunk;
        g_jit_stats.enters++;
        why = entry(c, c->eip, s_sh->hash);
        used = chunk - c->jit_left;
#ifdef JIT_TRACE
        fprintf(stderr, "[jit] exit %d eip %08X chunk %u left %u lf %X/%X/%X/%X ef %X\n", why, c->eip, chunk,
                c->jit_left, c->lf_kind, c->lf_a, c->lf_b, c->lf_res, c->eflags);
#endif
        left -= used;
        c->icount += used;
        g_jit_stats.insns_jit += used;
        switch (why) {
        case EXIT_MISS:
            if (s_debug) {
                const uint8_t *z = guest_ptr(c->g, c->eip, 4);
                ring_add(c);
                /* debugging: stop at a jump into zeroed memory (add [eax],al
                 * over and over), not megabytes later */
                if (z && !z[0] && !z[1] && !z[2] && !z[3]) {
                    h_flags(c);
                    c->stop = X86_STOP_FAULT;
                    c->stop_info = c->fault_addr = c->stop_eip = c->eip;
                    return c->stop;
                }
            }
            if ((c->eip - c->kernel_base >= c->kernel_size || hook_find(c->eip) >= 0)
                    && s_sh->hash[c->eip & 0xFFFF].eip != c->eip) {
                int b = idx_find(c->eip);
                if (b >= 0) {           /* made before, its slot taken since */
                    s_sh->hash[c->eip & 0xFFFF].eip = c->eip;
                    s_sh->hash[c->eip & 0xFFFF].code = s_blocks[b].code;
                    g_jit_stats.refound++;
                } else {
                    g_jit_translating = 1;
                    translate(c, c->eip);
                    g_jit_translating = 0;
                }
            }
            break;
        case EXIT_INTERP:
            if (s_debug) ring_add(c);
            oph_count(c);
            h_flags(c);
            st = x86_run(c, 1);
            left--;
            g_jit_stats.insns_interp++;
            if (st != X86_STOP_BUDGET)
                return st;
            c->stop = X86_STOP_NONE;    /* the slow paths read a nonzero stop as their fault */
            break;
        case EXIT_BUDGET: {
            uint64_t before = c->icount;
            h_flags(c);
            st = x86_run(c, left);
            g_jit_stats.insns_interp += c->icount - before;
            return st;
        }
        default:    /* EXIT_FAULT: c->stop and fault_addr are set */
            h_flags(c);
            c->stop_eip = c->eip;
            return c->stop;
        }
    }
}
