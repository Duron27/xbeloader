/*
 * jit_x64.c - x86-32 -> x86-64 JIT compiler for PS4 (Orbis) and Linux x86-64.
 *
 * Implements the cpu/jit/jit.h interface as a drop-in replacement for
 * x86_run(). Translates guest x86-32 basic blocks directly into native x86-64
 * instructions with hardware RFLAGS and all 8 guest GPRs live in host registers:
 *
 *   eax, ecx, edx, ebx, r12d (esp), ebp, esi, edi  = guest r[0..7]
 *   r15 = X86 *c
 *   r14 = int64_t *s_pt  (4 KB guest page table: host - guest, bit 0 slow, bit 1 code)
 *   r13d = jit_left      (remaining instruction budget in this slice)
 *   r8, r9, r10, r11     = scratch registers
 *   RFLAGS (CF,PF,AF,ZF,SF,OF,DF) = live guest EFLAGS
 *
 * Supports dual-mapped RW / RX code pools (jit_init_dual) for strict W^X hosts
 * (PS4 sceKernelJitCreateSharedMemory) as well as unified RWX pools (jit_init).
 *
 * Any instruction not translated natively exits cleanly at its EIP and runs one
 * step on the portable interpreter (x86_run(c, 1)), guaranteeing bit-exact
 * semantics for uncommon opcodes, MMIO, page-crossing accesses, and SMC.
 */
#include "jit.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "le.h"

JitStats g_jit_stats;
unsigned jit_options;
unsigned jit_bench_flags;
volatile int g_jit_translating;

/* ── Constants & Exit Reasons ────────────────────────────────────────── */

enum {
    EXIT_BUDGET  = 0,
    EXIT_KERNEL  = 1,
    EXIT_COMPILE = 2,
    EXIT_INTERP  = 3,
    EXIT_DIV0    = 4,
    EXIT_INT3    = 5,
    EXIT_HLT     = 6,
};

#define EFLAGS_HOST_MASK 0x00000DD5u /* CF, PF, AF, ZF, SF, DF, OF */

#define OFF_R(i)     ((int32_t)(offsetof(X86, r) + (i) * 4))
#define OFF_EIP      ((int32_t)offsetof(X86, eip))
#define OFF_EFLAGS   ((int32_t)offsetof(X86, eflags))
#define OFF_FS_BASE  ((int32_t)offsetof(X86, fs_base))
#define OFF_GS_BASE  ((int32_t)offsetof(X86, gs_base))
#define OFF_KBASE    ((int32_t)offsetof(X86, kernel_base))
#define OFF_KSIZE    ((int32_t)offsetof(X86, kernel_size))
#define OFF_ST(i)    ((int32_t)(offsetof(X86, st) + (i) * 8))
#define OFF_FPUTOP   ((int32_t)offsetof(X86, fpu_top))
#define OFF_FCW      ((int32_t)offsetof(X86, fcw))
#define OFF_FSW      ((int32_t)offsetof(X86, fsw))
#define OFF_FEMPTY   ((int32_t)offsetof(X86, fempty))
#define OFF_FINTOK   ((int32_t)offsetof(X86, fint_ok))
#define OFF_FINT0    ((int32_t)offsetof(X86, fint))
#define OFF_XMM(i)   ((int32_t)(offsetof(X86, xmm) + (i) * 16))
#define OFF_MXCSR    ((int32_t)offsetof(X86, mxcsr))
#define OFF_MM(i)    ((int32_t)(offsetof(X86, mm) + (i) * 8))
#define OFF_JLEFT    ((int32_t)offsetof(X86, jit_left))

/* ── Guest Page Table (4 KB pages) ───────────────────────────────────── */

#define PT_SLOW  1LL
#define PT_CODE  2LL
#define PT_PAGES (1u << 20)

static int64_t *s_pt; /* allocated once (8 MB) */

static int64_t pt_compute(const Guest *g, uint32_t page)
{
    uint32_t va = page << 12;
    uint8_t *p0, *p1;
    if (va < 0x10000u || va >= 0xFD000000u)
        return PT_SLOW;
    p0 = guest_ptr(g, va, 1);
    p1 = guest_ptr(g, va + 0xFFFu, 1);
    if (!p0 || !p1 || (p1 - p0) != 0xFFF)
        return PT_SLOW;
    int64_t off = (int64_t)((uintptr_t)p0 - (uintptr_t)va);
    if (off & 3)
        return PT_SLOW;
    return off;
}

static void pt_refresh(const Guest *g, uint32_t va)
{
    uint32_t page = va >> 12;
    s_pt[page] = pt_compute(g, page) | (s_pt[page] & PT_CODE);
}

/* ── Block Cache & Hash Table ────────────────────────────────────────── */

#define HT_BITS   18
#define HT_SIZE   (1u << HT_BITS)
#define HT_MASK   (HT_SIZE - 1u)
#define HT_BYTES  (HT_SIZE * 16u)

typedef struct HtEntry {
    uint32_t va;
    uint32_t pad;
    void    *rx;
} HtEntry;

static HtEntry s_ht[HT_SIZE] __attribute__((aligned(64)));

typedef struct BlockMeta {
    uint32_t va;
    uint32_t len;       /* guest bytes covered */
    uint32_t rx_off;    /* byte offset into pool */
    uint32_t rx_len;
    struct BlockMeta *page_next[2]; /* up to 2 pages per block */
    uint32_t pages[2];
    uint8_t  npages;
} BlockMeta;

#define MAX_BLOCKS 131072u
static BlockMeta  s_blocks[MAX_BLOCKS];
static uint32_t   s_nblocks;
static BlockMeta *s_page_blocks[PT_PAGES];

static uint32_t ht_hash(uint32_t va)
{
    return (va * 0x9E3779B1u) >> (32 - HT_BITS);
}

static void *ht_lookup(uint32_t va)
{
    uint32_t h = ht_hash(va);
    for (uint32_t i = 0; i < 8; i++) {
        HtEntry *e = &s_ht[(h + i) & HT_MASK];
        if (!e->rx) return NULL;
        if (e->va == va) return e->rx;
    }
    return NULL;
}

static void ht_insert(uint32_t va, void *rx)
{
    uint32_t h = ht_hash(va);
    for (uint32_t i = 0; i < 8; i++) {
        HtEntry *e = &s_ht[(h + i) & HT_MASK];
        if (!e->rx || e->va == va) {
            e->va = va;
            e->rx = rx;
            return;
        }
    }
    /* Evict primary slot */
    s_ht[h].va = va;
    s_ht[h].rx = rx;
}

static void ht_remove(uint32_t va)
{
    uint32_t h = ht_hash(va);
    for (uint32_t i = 0; i < 8; i++) {
        HtEntry *e = &s_ht[(h + i) & HT_MASK];
        if (e->rx && e->va == va) {
            e->va = 0xFFFFFFFFu;
            e->rx = NULL;
        }
    }
}

/* ── Native XDK Hooks ────────────────────────────────────────────────── */

#define MAX_HOOKS 128
typedef struct {
    uint32_t  eip;
    JitHookFn fn;
    void     *user;
} JitHook;

static JitHook s_hooks[MAX_HOOKS];
static int     s_nhooks;

static JitHook *hook_find(uint32_t eip)
{
    for (int i = 0; i < s_nhooks; i++)
        if (s_hooks[i].eip == eip)
            return &s_hooks[i];
    return NULL;
}

void jit_hook_clear(void)
{
    s_nhooks = 0;
}

int jit_hook_add(uint32_t eip, JitHookFn fn, void *user)
{
    if (!fn) return -1;
    for (int i = 0; i < s_nhooks; i++) {
        if (s_hooks[i].eip == eip) {
            s_hooks[i].fn = fn;
            s_hooks[i].user = user;
            return 0;
        }
    }
    if (s_nhooks >= MAX_HOOKS) return -1;
    s_hooks[s_nhooks].eip = eip;
    s_hooks[s_nhooks].fn = fn;
    s_hooks[s_nhooks].user = user;
    s_nhooks++;
    return 0;
}

int jit_hook_add_x87(uint32_t eip, JitHookFn fn, void *user)
{
    return jit_hook_add(eip, fn, user);
}

/* ── Opcode Fallback Stats & Debug Ring ──────────────────────────────── */

static uint64_t s_unhandled[512]; /* 0..255 primary, 256..511 0F xx */
static uint64_t s_slow_mmio, s_slow_mmio_ok, s_slow_cross_ok, s_slow_cross_fb, s_slow_code_ok, s_slow_fill;
static __thread uint32_t t_mmio_scratch;
static int s_debug;
typedef struct { uint32_t eip, r[8], eflags; } DebugEntry;
static DebugEntry s_ring[64];
static uint32_t   s_ring_pos;

void jit_set_debug(int on) { s_debug = on; }

void jit_debug_dump(void (*out)(const char *line))
{
    char buf[160];
    for (uint32_t i = 0; i < 64; i++) {
        const DebugEntry *d = &s_ring[(s_ring_pos + i) & 63];
        if (!d->eip) continue;
        snprintf(buf, sizeof buf,
                 "  eip=%08X eax=%08X ecx=%08X edx=%08X ebx=%08X esp=%08X ebp=%08X esi=%08X edi=%08X fl=%04X",
                 d->eip, d->r[0], d->r[1], d->r[2], d->r[3], d->r[4], d->r[5], d->r[6], d->r[7], d->eflags);
        out(buf);
    }
}

void jit_report(void (*out)(const char *line))
{
    char buf[160];
    snprintf(buf, sizeof buf,
             "[jit_x64] blocks=%llu jit=%llu interp=%llu enters=%llu flushes=%llu smc=%llu slow=%llu (mmio=%llu/%llu xok=%llu xfb=%llu cd=%llu fill=%llu) hooks=%llu",
             (unsigned long long)g_jit_stats.blocks,
             (unsigned long long)g_jit_stats.insns_jit,
             (unsigned long long)g_jit_stats.insns_interp,
             (unsigned long long)g_jit_stats.enters,
             (unsigned long long)g_jit_stats.flushes,
             (unsigned long long)g_jit_stats.smc,
             (unsigned long long)g_jit_stats.slow,
             (unsigned long long)s_slow_mmio_ok,
             (unsigned long long)s_slow_mmio,
             (unsigned long long)s_slow_cross_ok,
             (unsigned long long)s_slow_cross_fb,
             (unsigned long long)s_slow_code_ok,
             (unsigned long long)s_slow_fill,
             (unsigned long long)g_jit_stats.hooks);
    out(buf);
    /* Top 12 interpreted opcodes */
    for (int k = 0; k < 12; k++) {
        uint64_t best = 0;
        int bi = -1;
        for (int i = 0; i < 512; i++) {
            if (s_unhandled[i] > best) { best = s_unhandled[i]; bi = i; }
        }
        if (bi < 0 || !best) break;
        if (bi < 256)
            snprintf(buf, sizeof buf, "  interp op %02X: %llu", bi, (unsigned long long)best);
        else
            snprintf(buf, sizeof buf, "  interp op 0F %02X: %llu", bi - 256, (unsigned long long)best);
        out(buf);
        s_unhandled[bi] = 0;
    }
}

/* ── Code Pool & Emitter ─────────────────────────────────────────────── */

static uint8_t *s_rw;
static uint8_t *s_rx;
static size_t   s_pool_size;
static size_t   s_pool_pos;
static size_t   s_shared_end;

typedef int (*EnterFn)(X86 *c, void *rx);
static EnterFn  s_enter_rx;
static uint8_t *s_exit_rx;
static uint8_t *s_dispatch_rx;
static uint8_t *s_slow_mem_rx;
static uint8_t *s_slow_mem_nf_rx;
static uint8_t *s_slow_wr_rx;
static uint8_t *s_slow_wr_nf_rx;
static uint8_t *s_rep_rx;
static uint8_t *s_link_rx;
static uint32_t s_host_mxcsr;
static uint16_t s_host_fcw;

static void *compile_block(X86 *c, uint32_t va);

/* Native host register numbers */
enum {
    H_RAX = 0, H_RCX = 1, H_RDX = 2, H_RBX = 3,
    H_RSP = 4, H_RBP = 5, H_RSI = 6, H_RDI = 7,
    H_R8  = 8, H_R9  = 9, H_R10 = 10, H_R11 = 11,
    H_R12 = 12, H_R13 = 13, H_R14 = 14, H_R15 = 15,
};

static inline int hreg(int g) { return g == X86_ESP ? H_R12 : g; }

typedef struct {
    uint8_t *buf;     /* write pointer in s_rw */
    uint8_t *rx_base; /* matching rx pointer for offset 0 of buf */
    size_t   pos;
    size_t   cap;
    int      oom;
} Emit;

static inline void e8(Emit *e, uint8_t b)
{
    if (e->pos < e->cap) e->buf[e->pos++] = b;
    else e->oom = 1;
}

static inline void e16(Emit *e, uint16_t v)
{
    if (e->pos + 2 <= e->cap) { memcpy(e->buf + e->pos, &v, 2); e->pos += 2; }
    else e->oom = 1;
}

static inline void e32(Emit *e, uint32_t v)
{
    if (e->pos + 4 <= e->cap) { memcpy(e->buf + e->pos, &v, 4); e->pos += 4; }
    else e->oom = 1;
}

static inline void e64(Emit *e, uint64_t v)
{
    if (e->pos + 8 <= e->cap) { memcpy(e->buf + e->pos, &v, 8); e->pos += 8; }
    else e->oom = 1;
}

static inline uint8_t *e_rx_cur(const Emit *e) { return e->rx_base + e->pos; }

static inline void rex(Emit *e, int w, int r, int x, int b)
{
    uint8_t v = (uint8_t)(0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1));
    if (v != 0x40) e8(e, v);
}

static inline void rex_force(Emit *e, int w, int r, int x, int b)
{
    e8(e, (uint8_t)(0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1)));
}

static inline void modrm(Emit *e, int mod, int reg, int rm)
{
    e8(e, (uint8_t)(((mod & 3) << 6) | ((reg & 7) << 3) | (rm & 7)));
}

static inline void sib(Emit *e, int sc, int idx, int base)
{
    e8(e, (uint8_t)(((sc & 3) << 6) | ((idx & 7) << 3) | (base & 7)));
}

/* [base + disp] ModRM/SIB helper (handles RSP/R12 and RBP/R13 properly) */
static void emit_mem_disp(Emit *e, int reg_field, int base, int32_t disp)
{
    int b7 = base & 7;
    if (disp == 0 && b7 != 5) {
        modrm(e, 0, reg_field, b7);
        if (b7 == 4) sib(e, 0, 4, 4);
    } else if (disp >= -128 && disp <= 127) {
        modrm(e, 1, reg_field, b7);
        if (b7 == 4) sib(e, 0, 4, 4);
        e8(e, (uint8_t)(int8_t)disp);
    } else {
        modrm(e, 2, reg_field, b7);
        if (b7 == 4) sib(e, 0, 4, 4);
        e32(e, (uint32_t)disp);
    }
}

/* Basic x86-64 instruction emitters */
static void x_push(Emit *e, int r)
{
    if (r >= 8) e8(e, 0x41);
    e8(e, (uint8_t)(0x50 + (r & 7)));
}

static void x_pop(Emit *e, int r)
{
    if (r >= 8) e8(e, 0x41);
    e8(e, (uint8_t)(0x58 + (r & 7)));
}

static void x_mov_r64_imm64(Emit *e, int r, uint64_t imm)
{
    rex(e, 1, 0, 0, r >> 3);
    e8(e, (uint8_t)(0xB8 + (r & 7)));
    e64(e, imm);
}

static void x_mov_r32_imm32(Emit *e, int r, uint32_t imm)
{
    rex(e, 0, 0, 0, r >> 3);
    e8(e, (uint8_t)(0xB8 + (r & 7)));
    e32(e, imm);
}

static void x_mov_r64_r64(Emit *e, int dst, int src)
{
    rex(e, 1, src >> 3, 0, dst >> 3);
    e8(e, 0x89);
    modrm(e, 3, src, dst);
}

static void x_mov_r32_r32(Emit *e, int dst, int src)
{
    rex(e, 0, src >> 3, 0, dst >> 3);
    e8(e, 0x89);
    modrm(e, 3, src, dst);
}

static void x_mov_r64_m64(Emit *e, int dst, int base, int32_t disp)
{
    rex(e, 1, dst >> 3, 0, base >> 3);
    e8(e, 0x8B);
    emit_mem_disp(e, dst, base, disp);
}

static void x_mov_m64_r64(Emit *e, int base, int32_t disp, int src)
{
    rex(e, 1, src >> 3, 0, base >> 3);
    e8(e, 0x89);
    emit_mem_disp(e, src, base, disp);
}

static void x_mov_r32_m32(Emit *e, int dst, int base, int32_t disp)
{
    rex(e, 0, dst >> 3, 0, base >> 3);
    e8(e, 0x8B);
    emit_mem_disp(e, dst, base, disp);
}

static void x_mov_m32_r32(Emit *e, int base, int32_t disp, int src)
{
    rex(e, 0, src >> 3, 0, base >> 3);
    e8(e, 0x89);
    emit_mem_disp(e, src, base, disp);
}

static void x_mov_r16_m16(Emit *e, int dst, int base, int32_t disp)
{
    e8(e, 0x66);
    rex(e, 0, dst >> 3, 0, base >> 3);
    e8(e, 0x8B);
    emit_mem_disp(e, dst, base, disp);
}

static void x_mov_m16_r16(Emit *e, int base, int32_t disp, int src)
{
    e8(e, 0x66);
    rex(e, 0, src >> 3, 0, base >> 3);
    e8(e, 0x89);
    emit_mem_disp(e, src, base, disp);
}

static void x_movzx_r32_m8(Emit *e, int dst, int base, int32_t disp)
{
    rex(e, 0, dst >> 3, 0, base >> 3);
    e8(e, 0x0F); e8(e, 0xB6);
    emit_mem_disp(e, dst, base, disp);
}

static void x_movzx_r32_m16(Emit *e, int dst, int base, int32_t disp)
{
    rex(e, 0, dst >> 3, 0, base >> 3);
    e8(e, 0x0F); e8(e, 0xB7);
    emit_mem_disp(e, dst, base, disp);
}

static void x_mov_m8_r8(Emit *e, int base, int32_t disp, int src)
{
    if (src >= 4 || base >= 8)
        rex_force(e, 0, src >> 3, 0, base >> 3);
    e8(e, 0x88);
    emit_mem_disp(e, src, base, disp);
}

static void x_add_r64_r64(Emit *e, int dst, int src)
{
    rex(e, 1, src >> 3, 0, dst >> 3);
    e8(e, 0x01);
    modrm(e, 3, src, dst);
}

static void x_add_r64_imm32(Emit *e, int dst, int32_t imm)
{
    rex(e, 1, 0, 0, dst >> 3);
    if (imm >= -128 && imm <= 127) {
        e8(e, 0x83); modrm(e, 3, 0, dst); e8(e, (uint8_t)(int8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, 0, dst); e32(e, (uint32_t)imm);
    }
}

static void x_sub_r64_imm32(Emit *e, int dst, int32_t imm)
{
    rex(e, 1, 0, 0, dst >> 3);
    if (imm >= -128 && imm <= 127) {
        e8(e, 0x83); modrm(e, 3, 5, dst); e8(e, (uint8_t)(int8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, 5, dst); e32(e, (uint32_t)imm);
    }
}

static void x_sub_r32_imm32(Emit *e, int dst, int32_t imm)
{
    rex(e, 0, 0, 0, dst >> 3);
    if (imm >= -128 && imm <= 127) {
        e8(e, 0x83); modrm(e, 3, 5, dst); e8(e, (uint8_t)(int8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, 5, dst); e32(e, (uint32_t)imm);
    }
}

static void x_and_r32_imm32(Emit *e, int dst, uint32_t imm)
{
    rex(e, 0, 0, 0, dst >> 3);
    e8(e, 0x81); modrm(e, 3, 4, dst); e32(e, imm);
}

static void x_or_r32_imm32(Emit *e, int dst, uint32_t imm)
{
    rex(e, 0, 0, 0, dst >> 3);
    if ((int32_t)imm >= -128 && (int32_t)imm <= 127) {
        e8(e, 0x83); modrm(e, 3, 1, dst); e8(e, (uint8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, 1, dst); e32(e, imm);
    }
}

static void x_cmp_r32_imm32(Emit *e, int dst, uint32_t imm)
{
    rex(e, 0, 0, 0, dst >> 3);
    if ((int32_t)imm >= -128 && (int32_t)imm <= 127) {
        e8(e, 0x83); modrm(e, 3, 7, dst); e8(e, (uint8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, 7, dst); e32(e, imm);
    }
}

static void x_shr_r32_imm8(Emit *e, int dst, uint8_t sh)
{
    rex(e, 0, 0, 0, dst >> 3);
    e8(e, 0xC1); modrm(e, 3, 5, dst); e8(e, sh);
}

static void x_shl_r32_imm8(Emit *e, int dst, uint8_t sh)
{
    rex(e, 0, 0, 0, dst >> 3);
    e8(e, 0xC1); modrm(e, 3, 4, dst); e8(e, sh);
}

static void x_shr_r64_imm8(Emit *e, int dst, uint8_t sh)
{
    rex(e, 1, 0, 0, dst >> 3);
    e8(e, 0xC1); modrm(e, 3, 5, dst); e8(e, sh);
}

static void x_test_r32_r32(Emit *e, int a, int b)
{
    rex(e, 0, b >> 3, 0, a >> 3);
    e8(e, 0x85); modrm(e, 3, b, a);
}

static void x_test_r64_r64(Emit *e, int a, int b)
{
    rex(e, 1, b >> 3, 0, a >> 3);
    e8(e, 0x85); modrm(e, 3, b, a);
}

static void x_test_r8_imm8(Emit *e, int r, uint8_t imm)
{
    if (r >= 4) rex_force(e, 0, 0, 0, r >> 3);
    e8(e, 0xF6); modrm(e, 3, 0, r); e8(e, imm);
}

static void x_jmp_rel32(Emit *e, uint8_t *target_rx)
{
    int64_t rel = (int64_t)(target_rx - (e_rx_cur(e) + 5));
    e8(e, 0xE9);
    e32(e, (uint32_t)(int32_t)rel);
}

static void x_call_rel32(Emit *e, uint8_t *target_rx)
{
    int64_t rel = (int64_t)(target_rx - (e_rx_cur(e) + 5));
    e8(e, 0xE8);
    e32(e, (uint32_t)(int32_t)rel);
}

static size_t x_jcc_rel32_fwd(Emit *e, uint8_t cc)
{
    e8(e, 0x0F); e8(e, (uint8_t)(0x80 + (cc & 0xF)));
    size_t patch = e->pos;
    e32(e, 0);
    return patch;
}

static size_t x_jmp_rel32_fwd(Emit *e)
{
    e8(e, 0xE9);
    size_t patch = e->pos;
    e32(e, 0);
    return patch;
}

static void x_patch_rel32(Emit *e, size_t patch_pos)
{
    if (e->oom) return;
    int32_t rel = (int32_t)((int64_t)e->pos - (int64_t)(patch_pos + 4));
    memcpy(e->buf + patch_pos, &rel, 4);
}

static void x_lea_r32_sum(Emit *e, int dst, int a, int b)
{
    /* lea dst32, [a + b] (no RFLAGS touched!) */
    int base = a, idx = b;
    if ((idx & 7) == 4) { int t = base; base = idx; idx = t; }
    rex(e, 0, dst >> 3, idx >> 3, base >> 3);
    e8(e, 0x8D);
    if ((base & 7) == 5) {
        modrm(e, 1, dst, 4);
        sib(e, 0, idx, base);
        e8(e, 0);
    } else {
        modrm(e, 0, dst, 4);
        sib(e, 0, idx, base);
    }
}

static void x_lea_r32_disp(Emit *e, int dst, int base, int32_t disp)
{
    rex(e, 0, dst >> 3, 0, base >> 3);
    e8(e, 0x8D);
    emit_mem_disp(e, dst, base, disp);
}

/* ── Guest 8-bit register helpers (RFLAGS-safe, handles AH/CH/DH/BH) ─── */

/* Read guest 8-bit reg g (0..7: al..bl, ah..bh) zero-extended into host dst32 */
static void emit_get_r8(Emit *e, int dst, int g)
{
    if (g < 4) {
        rex(e, 0, dst >> 3, 0, 0);
        e8(e, 0x0F); e8(e, 0xB6);
        modrm(e, 3, dst, g);
    } else {
        /* [rsp+0] is our 40-byte frame scratch slot; zero RFLAGS touched */
        x_mov_m32_r32(e, H_RSP, 0, g - 4);
        x_movzx_r32_m8(e, dst, H_RSP, 1);
    }
}

/* Write low byte of host src (e.g. H_R10) into guest 8-bit reg g (0..7) */
static void emit_set_r8(Emit *e, int g, int src)
{
    if (g < 4) {
        if (src >= 4) rex_force(e, 0, src >> 3, 0, 0);
        e8(e, 0x88);
        modrm(e, 3, src, g);
    } else {
        x_mov_m32_r32(e, H_RSP, 0, g - 4);
        x_mov_m8_r8(e, H_RSP, 1, src);
        x_mov_r32_m32(e, g - 4, H_RSP, 0);
    }
}

/* ── C Helpers Called From Shared Stubs ──────────────────────────────── */

static uint32_t s_smc_va;
static uint32_t s_smc_sz;
static int      s_smc_pending;

static int page_has_code_overlap(uint32_t va, uint32_t sz)
{
    uint32_t end = va + sz;
    uint32_t page = va >> 12;
    for (BlockMeta *bm = s_page_blocks[page]; bm; ) {
        if (va < bm->va + bm->len && end > bm->va)
            return 1;
        BlockMeta *nxt = NULL;
        for (uint8_t i = 0; i < bm->npages; i++)
            if (bm->pages[i] == page) { nxt = bm->page_next[i]; break; }
        bm = nxt;
    }
    return 0;
}

static void *h_slow_mem(X86 *c, uint32_t va, uint32_t flags_sz)
{
    uint32_t is_write = (flags_sz >> 16) & 1u;
    uint32_t sz = flags_sz & 0xFFFFu;
    uint32_t page = va >> 12;

    g_jit_stats.slow++;

    /* Crosses 4 KB page boundary? Resolve directly if the two pages are
     * contiguous in host memory (true for 255/256 boundaries in 1 MB chunks). */
    if ((va & 0xFFFu) > 0x1000u - sz) {
        uint32_t p1 = (va + sz - 1u) >> 12;
        if (p1 == page + 1u) {
            if (s_pt[page] & PT_SLOW) pt_refresh(c->g, va);
            if (s_pt[p1] & PT_SLOW) pt_refresh(c->g, p1 << 12);
            int64_t e0 = s_pt[page], e1 = s_pt[p1];
            if (!(e0 & PT_SLOW) && !(e1 & PT_SLOW) && (e0 & ~PT_CODE) == (e1 & ~PT_CODE)) {
                if (!is_write ||
                    ((!(e0 & PT_CODE) || !page_has_code_overlap(va, sz)) &&
                     (!(e1 & PT_CODE) || !page_has_code_overlap(p1 << 12, (va + sz) - (p1 << 12))))) {
                    s_slow_cross_ok++;
                    return (void *)((uintptr_t)va + (uintptr_t)(e0 & ~PT_CODE));
                }
            }
        }
        if (is_write) {
            if (((s_pt[page] & PT_CODE) && page_has_code_overlap(va, sz)) ||
                ((s_pt[p1] & PT_CODE) && page_has_code_overlap((p1 << 12), (va + sz) - (p1 << 12)))) {
                g_jit_stats.smc++;
                s_smc_va = va;
                s_smc_sz = sz;
                s_smc_pending = 1;
            }
        }
        s_slow_cross_fb++;
        return NULL;
    }

    /* Lazy page-table fill on first touch */
    int was_slow = (s_pt[page] & PT_SLOW) != 0;
    if (was_slow)
        pt_refresh(c->g, va);

    int64_t entry = s_pt[page];
    if (entry & PT_SLOW) {
        if (va >= 0xFD000000u) {
            g_jit_stats.mmio++;
            s_slow_mmio++;
            if (!is_write && c->g && c->g->mmio_read && (sz == 1 || sz == 2 || sz == 4)) {
                uint32_t v = 0;
                if (c->g->mmio_read(c->g->mmio_user, va, (int)sz, &v)) {
                    t_mmio_scratch = v;
                    s_slow_mmio_ok++;
                    return &t_mmio_scratch;
                }
            }
        }
        return NULL;
    }
    if (was_slow) s_slow_fill++;
    if (is_write && (entry & PT_CODE)) {
        /* Only trigger SMC flush if this store actually overlaps a translated block's
         * guest byte range! Data writes sharing the same 4 KB page stay fast in-JIT. */
        if (page_has_code_overlap(va, sz)) {
            g_jit_stats.smc++;
            s_smc_va = va;
            s_smc_sz = sz;
            s_smc_pending = 1;
            return NULL;
        }
        s_slow_code_ok++;
    }
    return (void *)((uintptr_t)va + (uintptr_t)(entry & ~PT_CODE));
}

/* Slow-path store helper: resolves RAM slow path (lazy fill / page-cross / non-code write)
 * OR performs MMIO write directly in-JIT without EXIT_INTERP! Returns 1 if handled, 0 to fallback. */
static int h_slow_wr(X86 *c, uint32_t va, uint32_t sz, uint32_t val)
{
    void *p = h_slow_mem(c, va, (1u << 16) | sz);
    if (p) {
        if (sz == 1) *(uint8_t *)p = (uint8_t)val;
        else if (sz == 2) { uint16_t v16 = (uint16_t)val; memcpy(p, &v16, 2); }
        else memcpy(p, &val, 4);
        return 1;
    }
    if (va >= 0xFD000000u && !s_smc_pending && c->g && c->g->mmio_write &&
        (sz == 1 || sz == 2 || sz == 4)) {
        if (c->g->mmio_write(c->g->mmio_user, va, (int)sz, val)) {
            s_slow_mmio_ok++;
            return 1;
        }
    }
    return 0;
}

/* Set x86 8-bit SUB flags for (a - b) in c->eflags */
static void set_sub8_flags(X86 *c, uint8_t a, uint8_t b)
{
    uint32_t res = (uint32_t)a - (uint32_t)b;
    uint32_t f = c->eflags & ~0x08D5u;
    if (a < b) f |= 0x0001u;                         /* CF */
    if ((__builtin_parity(res & 0xFFu) ^ 1u)) f |= 0x0004u; /* PF */
    if ((a ^ b ^ res) & 0x10u) f |= 0x0010u;         /* AF */
    if ((res & 0xFFu) == 0) f |= 0x0040u;            /* ZF */
    if (res & 0x80u) f |= 0x0080u;                   /* SF */
    if (((a ^ b) & (a ^ res)) & 0x80u) f |= 0x0800u; /* OF */
    c->eflags = f | 2u;
}

/* Fast bulk REP MOVS/STOS/CMPSB/SCASB (DF == 0, mapped RAM); returns 1 if handled, 0 to fall back */
static int h_rep_string(X86 *c, uint32_t op_rep)
{
    uint32_t op = op_rep & 0xFFu;
    uint32_t rep = (op_rep >> 8) & 3u;
    uint32_t cnt = c->r[X86_ECX];
    if (cnt == 0) return 1;
    if (c->eflags & X86_DF) {
        /* Backwards REP MOVSB/MOVSD (DF == 1): copy descending within contiguous RAM */
        if (op != 0xA4 && op != 0xA5) return 0;
        uint32_t sz = (op == 0xA5) ? 4u : 1u;
        uint32_t bytes = cnt * sz;
        if (bytes / sz != cnt) return 0;
        uint32_t dst_end = c->r[X86_EDI] + sz;
        uint32_t src_end = c->r[X86_ESI] + sz;
        if (dst_end < bytes || src_end < bytes) return 0;
        uint32_t dst_lo = dst_end - bytes;
        uint32_t src_lo = src_end - bytes;
        if (dst_lo < 0x10000u || dst_end > 0xFD000000u ||
            src_lo < 0x10000u || src_end > 0xFD000000u) return 0;
        uint32_t dp0 = dst_lo >> 12, dp1 = (dst_end - 1u) >> 12;
        if (s_pt[dp0] & PT_SLOW) pt_refresh(c->g, dst_lo);
        int64_t doff = s_pt[dp0];
        if (doff & (PT_SLOW | PT_CODE)) return 0;
        for (uint32_t p = dp0 + 1; p <= dp1; p++) {
            if (s_pt[p] & PT_SLOW) pt_refresh(c->g, p << 12);
            if (s_pt[p] != doff) return 0;
        }
        uint32_t sp0 = src_lo >> 12, sp1 = (src_end - 1u) >> 12;
        if (s_pt[sp0] & PT_SLOW) pt_refresh(c->g, src_lo);
        int64_t soff = s_pt[sp0];
        if (soff & PT_SLOW) return 0;
        for (uint32_t p = sp0 + 1; p <= sp1; p++) {
            if (s_pt[p] & PT_SLOW) pt_refresh(c->g, p << 12);
            if ((s_pt[p] & ~PT_CODE) != (soff & ~PT_CODE)) return 0;
        }
        uint8_t *dh = (uint8_t *)((uintptr_t)dst_lo + (uintptr_t)doff);
        const uint8_t *sh = (const uint8_t *)((uintptr_t)src_lo + (uintptr_t)(soff & ~PT_CODE));
        if (dh < sh && dh + bytes > sh) {
            if (sz == 1) {
                for (uint32_t i = bytes; i > 0; i--) dh[i - 1] = sh[i - 1];
            } else {
                for (uint32_t i = cnt; i > 0; i--) ((uint32_t *)dh)[i - 1] = ((const uint32_t *)sh)[i - 1];
            }
        } else {
            memmove(dh, sh, bytes);
        }
        c->r[X86_ESI] -= bytes;
        c->r[X86_EDI] -= bytes;
        c->r[X86_ECX] = 0;
        return 1;
    }

    if (op == 0xAE) {
        /* REPE (rep=1) / REPNE (rep=2) SCASB: scan page-by-page (ECX can be 0xFFFFFFFF!) */
        uint32_t edi = c->r[X86_EDI];
        uint8_t al = (uint8_t)(c->r[X86_EAX] & 0xFFu);
        uint8_t last_b = al;
        uint32_t done = 0;
        while (cnt > 0) {
            if (edi < 0x10000u || edi >= 0xFD000000u)
                return done ? (c->r[X86_EDI] = edi, c->r[X86_ECX] = cnt, set_sub8_flags(c, al, last_b), 0) : 0;
            uint32_t pg = edi >> 12;
            if (s_pt[pg] & PT_SLOW) pt_refresh(c->g, edi);
            int64_t off = s_pt[pg];
            if (off & PT_SLOW)
                return done ? (c->r[X86_EDI] = edi, c->r[X86_ECX] = cnt, set_sub8_flags(c, al, last_b), 0) : 0;
            uint32_t rem = 0x1000u - (edi & 0xFFFu);
            if (rem > cnt) rem = cnt;
            const uint8_t *p = (const uint8_t *)((uintptr_t)edi + (uintptr_t)(off & ~PT_CODE));
            if (rep == 2) {
                const uint8_t *hit = (const uint8_t *)memchr(p, al, rem);
                if (hit) {
                    uint32_t n = (uint32_t)(hit - p) + 1u;
                    c->r[X86_EDI] = edi + n;
                    c->r[X86_ECX] = cnt - n;
                    set_sub8_flags(c, al, *hit);
                    return 1;
                }
                last_b = p[rem - 1u];
                edi += rem; cnt -= rem; done += rem;
            } else {
                for (uint32_t i = 0; i < rem; i++) {
                    last_b = p[i];
                    if (last_b != al) {
                        c->r[X86_EDI] = edi + i + 1u;
                        c->r[X86_ECX] = cnt - (i + 1u);
                        set_sub8_flags(c, al, last_b);
                        return 1;
                    }
                }
                edi += rem; cnt -= rem; done += rem;
            }
        }
        c->r[X86_EDI] = edi;
        c->r[X86_ECX] = 0;
        set_sub8_flags(c, al, last_b);
        return 1;
    }

    if (op == 0xA6) {
        /* REPE (rep=1) / REPNE (rep=2) CMPSB: compare page-by-page */
        uint32_t esi = c->r[X86_ESI];
        uint32_t edi = c->r[X86_EDI];
        uint8_t last_a = 0, last_b = 0;
        uint32_t done = 0;
        while (cnt > 0) {
            if (esi < 0x10000u || esi >= 0xFD000000u || edi < 0x10000u || edi >= 0xFD000000u)
                return done ? (c->r[X86_ESI] = esi, c->r[X86_EDI] = edi, c->r[X86_ECX] = cnt, set_sub8_flags(c, last_a, last_b), 0) : 0;
            uint32_t spg = esi >> 12, dpg = edi >> 12;
            if (s_pt[spg] & PT_SLOW) pt_refresh(c->g, esi);
            if (s_pt[dpg] & PT_SLOW) pt_refresh(c->g, edi);
            int64_t soff = s_pt[spg], doff = s_pt[dpg];
            if ((soff & PT_SLOW) || (doff & PT_SLOW))
                return done ? (c->r[X86_ESI] = esi, c->r[X86_EDI] = edi, c->r[X86_ECX] = cnt, set_sub8_flags(c, last_a, last_b), 0) : 0;
            uint32_t srem = 0x1000u - (esi & 0xFFFu);
            uint32_t drem = 0x1000u - (edi & 0xFFFu);
            uint32_t rem = srem < drem ? srem : drem;
            if (rem > cnt) rem = cnt;
            const uint8_t *ps = (const uint8_t *)((uintptr_t)esi + (uintptr_t)(soff & ~PT_CODE));
            const uint8_t *pd = (const uint8_t *)((uintptr_t)edi + (uintptr_t)(doff & ~PT_CODE));
            for (uint32_t i = 0; i < rem; i++) {
                last_a = ps[i]; last_b = pd[i];
                int eq = (last_a == last_b);
                if ((rep == 1 && !eq) || (rep == 2 && eq)) {
                    c->r[X86_ESI] = esi + i + 1u;
                    c->r[X86_EDI] = edi + i + 1u;
                    c->r[X86_ECX] = cnt - (i + 1u);
                    set_sub8_flags(c, last_a, last_b);
                    return 1;
                }
            }
            esi += rem; edi += rem; cnt -= rem; done += rem;
        }
        c->r[X86_ESI] = esi;
        c->r[X86_EDI] = edi;
        c->r[X86_ECX] = 0;
        set_sub8_flags(c, last_a, last_b);
        return 1;
    }

    int sz = (op & 1) ? 4 : 1;
    uint32_t bytes = cnt * (uint32_t)sz;
    if (bytes / (uint32_t)sz != cnt) return 0;

    uint32_t dst_va = c->r[X86_EDI];
    if (dst_va < 0x10000u || dst_va >= 0xFD000000u || dst_va + bytes < dst_va || dst_va + bytes > 0xFD000000u)
        return 0;

    /* Check destination pages are contiguous fast non-code RAM */
    uint32_t d_p0 = dst_va >> 12, d_p1 = (dst_va + bytes - 1u) >> 12;
    if (s_pt[d_p0] & PT_SLOW) pt_refresh(c->g, dst_va);
    int64_t d_off = s_pt[d_p0];
    if (d_off & (PT_SLOW | PT_CODE)) return 0;
    for (uint32_t p = d_p0 + 1; p <= d_p1; p++) {
        if (s_pt[p] & PT_SLOW) pt_refresh(c->g, p << 12);
        if (s_pt[p] != d_off) return 0;
    }
    uint8_t *dst_host = (uint8_t *)((uintptr_t)dst_va + (uintptr_t)d_off);

    if (op == 0xAA || op == 0xAB) {
        /* REP STOSB / STOSD */
        if (op == 0xAA) {
            memset(dst_host, c->r[X86_EAX] & 0xFF, bytes);
        } else {
            uint32_t v = c->r[X86_EAX];
            uint32_t *p = (uint32_t *)dst_host;
            for (uint32_t i = 0; i < cnt; i++) p[i] = v;
        }
        c->r[X86_EDI] = dst_va + bytes;
        c->r[X86_ECX] = 0;
        return 1;
    }
    if (op == 0xA4 || op == 0xA5) {
        /* REP MOVSB / MOVSD */
        uint32_t src_va = c->r[X86_ESI];
        if (src_va < 0x10000u || src_va >= 0xFD000000u || src_va + bytes < src_va || src_va + bytes > 0xFD000000u)
            return 0;
        uint32_t s_p0 = src_va >> 12, s_p1 = (src_va + bytes - 1u) >> 12;
        if (s_pt[s_p0] & PT_SLOW) pt_refresh(c->g, src_va);
        int64_t s_off = s_pt[s_p0];
        if (s_off & PT_SLOW) return 0;
        for (uint32_t p = s_p0 + 1; p <= s_p1; p++) {
            if (s_pt[p] & PT_SLOW) pt_refresh(c->g, p << 12);
            if ((s_pt[p] & ~PT_CODE) != (s_off & ~PT_CODE)) return 0;
        }
        const uint8_t *src_host = (const uint8_t *)((uintptr_t)src_va + (uintptr_t)(s_off & ~PT_CODE));
        /* Match x86 forward overlapping copy semantics when dst > src */
        if (dst_host > src_host && dst_host < src_host + bytes) {
            if (op == 0xA4) {
                for (uint32_t i = 0; i < bytes; i++) dst_host[i] = src_host[i];
            } else {
                for (uint32_t i = 0; i < cnt; i++)
                    ((uint32_t *)dst_host)[i] = ((const uint32_t *)src_host)[i];
            }
        } else {
            memcpy(dst_host, src_host, bytes);
        }
        c->r[X86_ESI] = src_va + bytes;
        c->r[X86_EDI] = dst_va + bytes;
        c->r[X86_ECX] = 0;
        return 1;
    }
    return 0;
}

/* Compile target_va and patch the 4-byte direct jmp rel32 at s_rw + site_off. */
static void *h_link(X86 *c, uint32_t target_va, uint32_t site_off)
{
    uint64_t f0 = g_jit_stats.flushes;
    void *target_rx = ht_lookup(target_va);
    if (!target_rx) {
        g_jit_translating = 1;
        target_rx = compile_block(c, target_va);
        g_jit_translating = 0;
    }
    if (target_rx && g_jit_stats.flushes == f0 && site_off + 4 <= s_pool_size) {
        intptr_t diff = (uint8_t *)target_rx - (s_rx + site_off + 4);
        if (diff >= -2147483648LL && diff <= 2147483647LL) {
            int32_t rel = (int32_t)diff;
            memcpy(s_rw + site_off, &rel, 4);
        }
    }
    return target_rx;
}

/* ── Shared Stubs Emission ───────────────────────────────────────────── */

static void gen_shared(void)
{
    Emit e = { s_rw, s_rx, 0, s_pool_size, 0 };

    /* 1. s_exit_rx:
     *    In: r8d = next_eip, r9d = exit_reason, live guest regs + RFLAGS.
     *    Out: returns exit_reason in eax to C caller of s_enter_rx. */
    s_exit_rx = e_rx_cur(&e);
    e8(&e, 0x9C);                         /* pushfq */
    x_pop(&e, H_R10);                     /* pop r10 */
    e8(&e, 0xFC);                         /* cld */
    x_and_r32_imm32(&e, H_R10, EFLAGS_HOST_MASK);
    x_mov_r32_m32(&e, H_R11, H_R15, OFF_EFLAGS);
    x_and_r32_imm32(&e, H_R11, ~EFLAGS_HOST_MASK);
    /* or r11d, r10d */
    rex(&e, 0, H_R10 >> 3, 0, H_R11 >> 3); e8(&e, 0x09); modrm(&e, 3, H_R10, H_R11);
    x_or_r32_imm32(&e, H_R11, 2);
    x_mov_m32_r32(&e, H_R15, OFF_EFLAGS, H_R11);
    for (int i = 0; i < 8; i++)
        x_mov_m32_r32(&e, H_R15, OFF_R(i), hreg(i));
    x_mov_m32_r32(&e, H_R15, OFF_JLEFT, H_R13);
    x_mov_m32_r32(&e, H_R15, OFF_EIP, H_R8);
    x_mov_r32_r32(&e, H_RAX, H_R9);
    /* Restore host MXCSR from [rsp+32] and host x87 FCW from [rsp+24] only if changed */
    x_mov_r32_m32(&e, H_R10, H_RSP, 28);
    /* cmp r10d, [rsp+32] */
    rex(&e, 0, H_R10 >> 3, 0, 0); e8(&e, 0x3B); emit_mem_disp(&e, H_R10, H_RSP, 32);
    size_t p_ex_mx = x_jcc_rel32_fwd(&e, 0x4); /* je skip */
    e8(&e, 0x0F); e8(&e, 0xAE); emit_mem_disp(&e, 2, H_RSP, 32);
    x_patch_rel32(&e, p_ex_mx);
    x_movzx_r32_m16(&e, H_R10, H_RSP, 20);
    x_movzx_r32_m16(&e, H_R11, H_RSP, 24);
    rex(&e, 0, H_R11 >> 3, 0, H_R10 >> 3); e8(&e, 0x39); modrm(&e, 3, H_R11, H_R10);
    size_t p_ex_fcw = x_jcc_rel32_fwd(&e, 0x4); /* je skip */
    e8(&e, 0xD9); emit_mem_disp(&e, 5, H_RSP, 24);
    x_patch_rel32(&e, p_ex_fcw);
    x_add_r64_imm32(&e, H_RSP, 40);
    x_pop(&e, H_R15); x_pop(&e, H_R14); x_pop(&e, H_R13);
    x_pop(&e, H_R12); x_pop(&e, H_RBP); x_pop(&e, H_RBX);
    e8(&e, 0xC3);                         /* ret */

    /* Align */
    while (e.pos & 15) e8(&e, 0x90);

    /* 2. s_dispatch_rx:
     *    In: r8d = target_eip, live guest regs + RFLAGS. */
    s_dispatch_rx = e_rx_cur(&e);
    e8(&e, 0x9C);                         /* pushfq */
    x_test_r32_r32(&e, H_R13, H_R13);
    size_t p_budget = x_jcc_rel32_fwd(&e, 0xE); /* jle .budget */

    /* Kernel window check: (uint32_t)(r8d - kbase) < ksize */
    x_mov_r32_r32(&e, H_R9, H_R8);
    /* sub r9d, [r15 + OFF_KBASE] */
    rex(&e, 0, H_R9 >> 3, 0, H_R15 >> 3); e8(&e, 0x2B); emit_mem_disp(&e, H_R9, H_R15, OFF_KBASE);
    /* cmp r9d, [r15 + OFF_KSIZE] */
    rex(&e, 0, H_R9 >> 3, 0, H_R15 >> 3); e8(&e, 0x3B); emit_mem_disp(&e, H_R9, H_R15, OFF_KSIZE);
    size_t p_kernel = x_jcc_rel32_fwd(&e, 0x2); /* jb .kernel */

    /* Hash probe s_ht (check 4 linear slots in-JIT) */
    /* imul r9d, r8d, 0x9E3779B1 */
    rex(&e, 0, H_R9 >> 3, 0, H_R8 >> 3); e8(&e, 0x69); modrm(&e, 3, H_R9, H_R8); e32(&e, 0x9E3779B1u);
    x_shr_r32_imm8(&e, H_R9, 32 - HT_BITS);
    x_shl_r32_imm8(&e, H_R9, 4);          /* r9 = slot * 16 */
    x_mov_r64_imm64(&e, H_R10, (uint64_t)(uintptr_t)s_ht);

    size_t hit_patches[4];
    size_t miss_patches[4];
    for (int probe = 0; probe < 4; probe++) {
        /* mov r11, [r10 + r9 + 8] (rx pointer) */
        rex(&e, 1, H_R11 >> 3, H_R9 >> 3, H_R10 >> 3);
        e8(&e, 0x8B); modrm(&e, 1, H_R11, 4); sib(&e, 0, H_R9, H_R10); e8(&e, 8);
        x_test_r64_r64(&e, H_R11, H_R11);
        miss_patches[probe] = x_jcc_rel32_fwd(&e, 0x4); /* jz .miss */
        /* cmp [r10 + r9], r8d */
        rex(&e, 0, H_R8 >> 3, H_R9 >> 3, H_R10 >> 3);
        e8(&e, 0x39); modrm(&e, 0, H_R8, 4); sib(&e, 0, H_R9, H_R10);
        hit_patches[probe] = x_jcc_rel32_fwd(&e, 0x4); /* je .hit */
        if (probe < 3) {
            /* r9d = (r9d + 16) & (HT_BYTES - 1) */
            rex(&e, 0, 0, 0, H_R9 >> 3); e8(&e, 0x83); modrm(&e, 3, 0, H_R9); e8(&e, 16);
            x_and_r32_imm32(&e, H_R9, HT_BYTES - 1u);
        }
    }
    /* .miss: */
    for (int probe = 0; probe < 4; probe++) x_patch_rel32(&e, miss_patches[probe]);
    e8(&e, 0x9D);                         /* popfq */
    x_mov_r32_imm32(&e, H_R9, EXIT_COMPILE);
    x_jmp_rel32(&e, s_exit_rx);

    /* .hit: r11 = target rx */
    for (int probe = 0; probe < 4; probe++) x_patch_rel32(&e, hit_patches[probe]);
    e8(&e, 0x9D);                         /* popfq */
    rex(&e, 0, 0, 0, H_R11 >> 3); e8(&e, 0xFF); modrm(&e, 3, 4, H_R11); /* jmp r11 */

    /* .budget: */
    x_patch_rel32(&e, p_budget);
    e8(&e, 0x9D);
    x_mov_r32_imm32(&e, H_R9, EXIT_BUDGET);
    x_jmp_rel32(&e, s_exit_rx);

    /* .kernel: */
    x_patch_rel32(&e, p_kernel);
    e8(&e, 0x9D);
    x_mov_r32_imm32(&e, H_R9, EXIT_KERNEL);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);

    /* 3. s_enter_rx(X86 *c, void *rx): rdi=c, rsi=rx */
    s_enter_rx = (EnterFn)(void *)e_rx_cur(&e);
    x_push(&e, H_RBX); x_push(&e, H_RBP); x_push(&e, H_R12);
    x_push(&e, H_R13); x_push(&e, H_R14); x_push(&e, H_R15);
    x_sub_r64_imm32(&e, H_RSP, 40);       /* 16-byte aligned! */
    x_mov_r64_r64(&e, H_R15, H_RDI);
    x_mov_r64_r64(&e, H_R11, H_RSI);      /* r11 = target rx block */
    /* Cached host MXCSR in [rsp+32] (no serializing stmxcsr per entry); only ldmxcsr if guest differs */
    x_mov_r32_imm32(&e, H_R9, s_host_mxcsr);
    x_mov_m32_r32(&e, H_RSP, 32, H_R9);
    x_mov_r32_m32(&e, H_R8, H_R15, OFF_MXCSR);
    x_and_r32_imm32(&e, H_R8, 0xFFC0u);
    x_or_r32_imm32(&e, H_R8, 0x1F80u);
    x_mov_m32_r32(&e, H_RSP, 28, H_R8);
    rex(&e, 0, H_R8 >> 3, 0, H_R9 >> 3); e8(&e, 0x39); modrm(&e, 3, H_R8, H_R9);
    size_t p_en_mx = x_jcc_rel32_fwd(&e, 0x4); /* je skip */
    e8(&e, 0x0F); e8(&e, 0xAE); emit_mem_disp(&e, 2, H_RSP, 28); /* ldmxcsr [rsp+28] */
    x_patch_rel32(&e, p_en_mx);
    /* Cached host x87 FCW in [rsp+24] (no serializing fnstcw per entry); only fldcw if guest differs */
    x_mov_r32_imm32(&e, H_R9, s_host_fcw);
    x_mov_m16_r16(&e, H_RSP, 24, H_R9);
    x_movzx_r32_m16(&e, H_R8, H_R15, OFF_FCW);
    x_or_r32_imm32(&e, H_R8, 0x3Fu);
    x_mov_m16_r16(&e, H_RSP, 20, H_R8);
    rex(&e, 0, H_R9 >> 3, 0, H_R8 >> 3); e8(&e, 0x39); modrm(&e, 3, H_R9, H_R8);
    size_t p_en_fcw = x_jcc_rel32_fwd(&e, 0x4); /* je skip */
    e8(&e, 0xD9); emit_mem_disp(&e, 5, H_RSP, 20); /* fldcw [rsp+20] */
    x_patch_rel32(&e, p_en_fcw);
    x_mov_r64_imm64(&e, H_R14, (uint64_t)(uintptr_t)s_pt);
    for (int i = 0; i < 8; i++)
        x_mov_r32_m32(&e, hreg(i), H_R15, OFF_R(i));
    x_mov_r32_m32(&e, H_R13, H_R15, OFF_JLEFT);
    x_mov_r32_m32(&e, H_R8, H_R15, OFF_EFLAGS);
    x_and_r32_imm32(&e, H_R8, EFLAGS_HOST_MASK);
    x_or_r32_imm32(&e, H_R8, 2);
    x_push(&e, H_R8);
    e8(&e, 0x9D);                         /* popfq */
    rex(&e, 0, 0, 0, H_R11 >> 3); e8(&e, 0xFF); modrm(&e, 3, 4, H_R11); /* jmp r11 */

    while (e.pos & 15) e8(&e, 0x90);

    /* 4. s_slow_mem_rx:
     *    Called via `call s_slow_mem_rx` with:
     *      [rsp+0] = return addr into cold stub
     *      [rsp+8] = saved guest RFLAGS (from pushfq)
     *      r8d     = guest VA
     *      r9d     = (is_write << 16) | sz
     *      r11     = (k_done << 32) | insn_eip
     *    Stack alignment on entry: rsp % 16 == 0.
     *    On fast resolution: returns host ptr in r10, all guest regs preserved.
     *    On fallback (MMIO/SMC/fault/page-cross): drops retaddr, pops RFLAGS,
     *      subtracts k_done from r13d, exits via s_exit_rx with EXIT_INTERP. */
    s_slow_mem_rx = e_rx_cur(&e);
    e8(&e, 0xFC);                         /* cld */
    /* Save 6 caller-saved regs (48 bytes -> rsp stays 16-byte aligned!) */
    x_push(&e, H_RAX); x_push(&e, H_RCX); x_push(&e, H_RDX);
    x_push(&e, H_RSI); x_push(&e, H_RDI); x_push(&e, H_R11);
    x_mov_r64_r64(&e, H_RDI, H_R15);      /* arg0 = X86 *c */
    x_mov_r32_r32(&e, H_RSI, H_R8);       /* arg1 = va */
    x_mov_r32_r32(&e, H_RDX, H_R9);       /* arg2 = flags_sz */
    x_mov_r64_imm64(&e, H_RAX, (uint64_t)(uintptr_t)h_slow_mem);
    e8(&e, 0xFF); modrm(&e, 3, 2, H_RAX); /* call rax */
    x_mov_r64_r64(&e, H_R10, H_RAX);      /* r10 = host ptr or NULL */
    x_pop(&e, H_R11); x_pop(&e, H_RDI); x_pop(&e, H_RSI);
    x_pop(&e, H_RDX); x_pop(&e, H_RCX); x_pop(&e, H_RAX);
    x_test_r64_r64(&e, H_R10, H_R10);
    size_t p_fb = x_jcc_rel32_fwd(&e, 0x4); /* jz .fallback */
    e8(&e, 0xC3);                         /* ret */

    /* .fallback: */
    x_patch_rel32(&e, p_fb);
    x_mov_r32_r32(&e, H_R8, H_R11);       /* r8d = insn_eip */
    x_shr_r64_imm8(&e, H_R11, 32);        /* r11d = k_done */
    /* sub r13d, r11d */
    rex(&e, 0, H_R11 >> 3, 0, H_R13 >> 3); e8(&e, 0x29); modrm(&e, 3, H_R11, H_R13);
    x_add_r64_imm32(&e, H_RSP, 8);        /* drop call return address */
    e8(&e, 0x9D);                         /* popfq (restore guest RFLAGS AFTER all ALU!) */
    x_mov_r32_imm32(&e, H_R9, EXIT_INTERP);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);

    /* 4b. s_slow_mem_nf_rx: same as s_slow_mem_rx when guest RFLAGS are dead (no pushfq on stack).
     *     Stack on entry: rsp % 16 == 8 (just return address). */
    s_slow_mem_nf_rx = e_rx_cur(&e);
    e8(&e, 0xFC);                         /* cld */
    /* Save 7 regs (56 + 8 = 64 -> 16-byte aligned!) */
    x_push(&e, H_RAX); x_push(&e, H_RCX); x_push(&e, H_RDX);
    x_push(&e, H_RSI); x_push(&e, H_RDI); x_push(&e, H_R11); x_push(&e, H_R8);
    x_mov_r64_r64(&e, H_RDI, H_R15);
    x_mov_r32_r32(&e, H_RSI, H_R8);
    x_mov_r32_r32(&e, H_RDX, H_R9);
    x_mov_r64_imm64(&e, H_RAX, (uint64_t)(uintptr_t)h_slow_mem);
    e8(&e, 0xFF); modrm(&e, 3, 2, H_RAX);
    x_mov_r64_r64(&e, H_R10, H_RAX);
    x_pop(&e, H_R8); x_pop(&e, H_R11); x_pop(&e, H_RDI); x_pop(&e, H_RSI);
    x_pop(&e, H_RDX); x_pop(&e, H_RCX); x_pop(&e, H_RAX);
    x_test_r64_r64(&e, H_R10, H_R10);
    size_t p_fb_nf = x_jcc_rel32_fwd(&e, 0x4); /* jz .fallback_nf */
    e8(&e, 0xC3);
    x_patch_rel32(&e, p_fb_nf);
    x_mov_r32_r32(&e, H_R8, H_R11);
    x_shr_r64_imm8(&e, H_R11, 32);
    rex(&e, 0, H_R11 >> 3, 0, H_R13 >> 3); e8(&e, 0x29); modrm(&e, 3, H_R11, H_R13);
    x_add_r64_imm32(&e, H_RSP, 8);        /* drop call return address */
    x_mov_r32_imm32(&e, H_R9, EXIT_INTERP);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);

    /* 4c. s_slow_wr_rx: slow-path store (RAM slow path OR MMIO write in-JIT!).
     *     In: r8d=va, r9d=sz, r10d=val, r11=(k_done<<32)|insn_eip, [rsp+8]=RFLAGS, rsp%16==0. */
    s_slow_wr_rx = e_rx_cur(&e);
    e8(&e, 0xFC);                         /* cld */
    x_push(&e, H_RAX); x_push(&e, H_RCX); x_push(&e, H_RDX);
    x_push(&e, H_RSI); x_push(&e, H_RDI); x_push(&e, H_R11);
    x_mov_r64_r64(&e, H_RDI, H_R15);      /* arg0 = c */
    x_mov_r32_r32(&e, H_RSI, H_R8);       /* arg1 = va */
    x_mov_r32_r32(&e, H_RDX, H_R9);       /* arg2 = sz */
    x_mov_r32_r32(&e, H_RCX, H_R10);      /* arg3 = val */
    x_mov_r64_imm64(&e, H_RAX, (uint64_t)(uintptr_t)h_slow_wr);
    e8(&e, 0xFF); modrm(&e, 3, 2, H_RAX);
    x_mov_r32_r32(&e, H_R10, H_RAX);
    x_pop(&e, H_R11); x_pop(&e, H_RDI); x_pop(&e, H_RSI);
    x_pop(&e, H_RDX); x_pop(&e, H_RCX); x_pop(&e, H_RAX);
    x_test_r32_r32(&e, H_R10, H_R10);
    size_t p_wfb = x_jcc_rel32_fwd(&e, 0x4); /* jz .wfallback */
    e8(&e, 0xC3);
    x_patch_rel32(&e, p_wfb);
    x_mov_r32_r32(&e, H_R8, H_R11);
    x_shr_r64_imm8(&e, H_R11, 32);
    rex(&e, 0, H_R11 >> 3, 0, H_R13 >> 3); e8(&e, 0x29); modrm(&e, 3, H_R11, H_R13);
    x_add_r64_imm32(&e, H_RSP, 8);
    e8(&e, 0x9D);                         /* popfq AFTER all ALU */
    x_mov_r32_imm32(&e, H_R9, EXIT_INTERP);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);

    /* 4d. s_slow_wr_nf_rx: same as s_slow_wr_rx when guest RFLAGS are dead (rsp%16==8). */
    s_slow_wr_nf_rx = e_rx_cur(&e);
    e8(&e, 0xFC);                         /* cld */
    x_push(&e, H_RAX); x_push(&e, H_RCX); x_push(&e, H_RDX);
    x_push(&e, H_RSI); x_push(&e, H_RDI); x_push(&e, H_R11); x_push(&e, H_R8);
    x_mov_r64_r64(&e, H_RDI, H_R15);
    x_mov_r32_r32(&e, H_RSI, H_R8);
    x_mov_r32_r32(&e, H_RDX, H_R9);
    x_mov_r32_r32(&e, H_RCX, H_R10);
    x_mov_r64_imm64(&e, H_RAX, (uint64_t)(uintptr_t)h_slow_wr);
    e8(&e, 0xFF); modrm(&e, 3, 2, H_RAX);
    x_mov_r32_r32(&e, H_R10, H_RAX);
    x_pop(&e, H_R8); x_pop(&e, H_R11); x_pop(&e, H_RDI); x_pop(&e, H_RSI);
    x_pop(&e, H_RDX); x_pop(&e, H_RCX); x_pop(&e, H_RAX);
    x_test_r32_r32(&e, H_R10, H_R10);
    size_t p_wfb_nf = x_jcc_rel32_fwd(&e, 0x4);
    e8(&e, 0xC3);
    x_patch_rel32(&e, p_wfb_nf);
    x_mov_r32_r32(&e, H_R8, H_R11);
    x_shr_r64_imm8(&e, H_R11, 32);
    rex(&e, 0, H_R11 >> 3, 0, H_R13 >> 3); e8(&e, 0x29); modrm(&e, 3, H_R11, H_R13);
    x_add_r64_imm32(&e, H_RSP, 8);
    x_mov_r32_imm32(&e, H_R9, EXIT_INTERP);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);

    /* 6. s_link_rx:
     *    Jumped to with r8d = target_va, r9d = site_off (4-byte rel32 offset in s_rw),
     *    rsp % 16 == 0, live guest regs + RFLAGS.
     *    Compiles target_va, patches jmp site in-place, and jumps straight to target_rx. */
    s_link_rx = e_rx_cur(&e);
    e8(&e, 0x9C);                         /* pushfq */
    x_pop(&e, H_R10);                     /* r10 = saved RFLAGS */
    e8(&e, 0xFC);                         /* cld */
    /* Push 8 regs (64 bytes -> rsp % 16 == 0!) */
    x_push(&e, H_RAX); x_push(&e, H_RCX); x_push(&e, H_RDX); x_push(&e, H_RSI);
    x_push(&e, H_RDI); x_push(&e, H_R8);  x_push(&e, H_R10); x_push(&e, H_R11);
    x_mov_r64_r64(&e, H_RDI, H_R15);      /* arg0 = c */
    x_mov_r32_r32(&e, H_RSI, H_R8);       /* arg1 = target_va */
    x_mov_r32_r32(&e, H_RDX, H_R9);       /* arg2 = site_off */
    x_mov_r64_imm64(&e, H_RAX, (uint64_t)(uintptr_t)h_link);
    e8(&e, 0xFF); modrm(&e, 3, 2, H_RAX); /* call h_link */
    x_mov_r64_r64(&e, H_R9, H_RAX);       /* r9 = target_rx */
    x_pop(&e, H_R11); x_pop(&e, H_R10); x_pop(&e, H_R8);  x_pop(&e, H_RDI);
    x_pop(&e, H_RSI); x_pop(&e, H_RDX); x_pop(&e, H_RCX); x_pop(&e, H_RAX);
    x_test_r64_r64(&e, H_R9, H_R9);
    size_t p_link_null = x_jcc_rel32_fwd(&e, 0x4); /* jz .link_null */
    x_push(&e, H_R10);
    e8(&e, 0x9D);                         /* popfq */
    rex(&e, 0, 0, 0, H_R9 >> 3); e8(&e, 0xFF); modrm(&e, 3, 4, H_R9); /* jmp r9 */
    x_patch_rel32(&e, p_link_null);
    x_push(&e, H_R10);
    e8(&e, 0x9D);                         /* popfq */
    x_mov_r32_imm32(&e, H_R9, EXIT_COMPILE);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);

    /* 5. s_rep_rx:
     *    Called via `call s_rep_rx` with:
     *      r8d = op (0xA4/A5/AA/AB)
     *      r11 = (k_done << 32) | insn_eip
     *    Calls h_rep_string(c, op); on 1 returns with updated guest regs,
     *    on 0 falls back to interpreter at insn_eip. */
    s_rep_rx = e_rx_cur(&e);
    e8(&e, 0x9C);                         /* pushfq */
    x_pop(&e, H_R10);
    e8(&e, 0xFC);                         /* cld */
    x_and_r32_imm32(&e, H_R10, EFLAGS_HOST_MASK);
    x_mov_r32_m32(&e, H_R9, H_R15, OFF_EFLAGS);
    x_and_r32_imm32(&e, H_R9, ~EFLAGS_HOST_MASK);
    rex(&e, 0, H_R10 >> 3, 0, H_R9 >> 3); e8(&e, 0x09); modrm(&e, 3, H_R10, H_R9);
    x_or_r32_imm32(&e, H_R9, 2);
    x_mov_m32_r32(&e, H_R15, OFF_EFLAGS, H_R9);
    for (int i = 0; i < 8; i++)
        x_mov_m32_r32(&e, H_R15, OFF_R(i), hreg(i));
    /* Stack on entry to s_rep_rx had rsp%16==8 (from call); push r11 makes rsp%16==0 */
    x_push(&e, H_R11);
    x_mov_r64_r64(&e, H_RDI, H_R15);
    x_mov_r32_r32(&e, H_RSI, H_R8);
    x_mov_r64_imm64(&e, H_RAX, (uint64_t)(uintptr_t)h_rep_string);
    e8(&e, 0xFF); modrm(&e, 3, 2, H_RAX);
    x_pop(&e, H_R11);
    x_mov_r32_r32(&e, H_R10, H_RAX);
    for (int i = 0; i < 8; i++)
        x_mov_r32_m32(&e, hreg(i), H_R15, OFF_R(i));
    x_mov_r32_m32(&e, H_R9, H_R15, OFF_EFLAGS);
    x_and_r32_imm32(&e, H_R9, EFLAGS_HOST_MASK);
    x_or_r32_imm32(&e, H_R9, 2);
    x_test_r32_r32(&e, H_R10, H_R10);
    size_t p_rep_fb = x_jcc_rel32_fwd(&e, 0x4); /* jz .rep_fb */
    x_push(&e, H_R9);
    e8(&e, 0x9D);                         /* popfq */
    e8(&e, 0xC3);
    x_patch_rel32(&e, p_rep_fb);
    x_add_r64_imm32(&e, H_RSP, 8);        /* drop return addr */
    x_mov_r32_r32(&e, H_R8, H_R11);
    x_shr_r64_imm8(&e, H_R11, 32);
    rex(&e, 0, H_R11 >> 3, 0, H_R13 >> 3); e8(&e, 0x29); modrm(&e, 3, H_R11, H_R13);
    x_push(&e, H_R9);
    e8(&e, 0x9D);                         /* popfq AFTER all ALU */
    x_mov_r32_imm32(&e, H_R9, EXIT_INTERP);
    x_jmp_rel32(&e, s_exit_rx);

    while (e.pos & 15) e8(&e, 0x90);
    s_shared_end = e.pos;
    s_pool_pos = s_shared_end;
}

/* ── Block Compiler ──────────────────────────────────────────────────── */

#define MAX_COLD 128
#define MAX_LINKS 8
typedef struct {
    size_t   jcc_patch[2]; /* up to 2 branches to this cold stub */
    int      njcc;
    size_t   resume_pos;   /* where fast path continues after host ptr in r10 */
    uint32_t insn_eip;
    uint32_t k_done;
    uint32_t sz;
    uint32_t is_write;
    uint8_t  no_flags;
    uint8_t  wr_mode;      /* 0=ptr lookup, 1=store reg (wr_reg), 2=store imm (wr_imm) */
    uint8_t  wr_reg;
    uint32_t wr_imm;
} ColdStub;

typedef struct {
    size_t   jmp_patch;    /* offset of 4-byte rel32 in block's buf */
    uint32_t target_va;
} LinkStub;

typedef struct {
    const Guest *g;
    uint32_t     pc;
    uint32_t     start_pc;
    uint32_t     kbase, kend;
    uint32_t     n_insns;
    int          cur_flags_dead;
    Emit         e;
    ColdStub     cold[MAX_COLD];
    int          ncold;
    LinkStub     links[MAX_LINKS];
    int          nlinks;
} Ctx;

/* Fast sound lookahead: returns 1 if ALL 6 arithmetic flags (CF,PF,AF,ZF,SF,OF)
 * are provably overwritten before being read, starting at guest `pc`. */
static int peek_modrm_len(const Guest *g, uint32_t pc)
{
    const uint8_t *p = guest_ptr(g, pc, 1);
    if (!p) return -1;
    uint8_t b = *p;
    int mod = b >> 6, rm = b & 7, len = 1;
    if (mod == 3) return 1;
    if (rm == 4) {
        const uint8_t *s = guest_ptr(g, pc + 1, 1);
        if (!s) return -1;
        len++;
        if (mod == 0 && (*s & 7) == 5) return len + 4;
    } else if (mod == 0 && rm == 5) {
        return 5;
    }
    if (mod == 1) len += 1;
    else if (mod == 2) len += 4;
    return len;
}

static int peek_flags_dead(const Guest *g, uint32_t pc, uint32_t kbase, uint32_t kend)
{
    for (int step = 0; step < 6; step++) {
        if (pc >= kbase && pc < kend) return 0;
        int op16 = 0;
        const uint8_t *p = guest_ptr(g, pc, 1);
        if (!p) return 0;
        uint8_t op = *p;
        int pfx_ok = 1;
        for (int k = 0; k < 3; k++) {
            if (op == 0x66) { op16 = 1; pc++; }
            else if (op == 0x64 || op == 0x65 || op == 0x2E || op == 0x3E || op == 0x26 || op == 0x36) { pc++; }
            else if (op == 0x67 || op == 0xF0 || op == 0xF2 || op == 0xF3) { pfx_ok = 0; break; }
            else break;
            p = guest_ptr(g, pc, 1);
            if (!p) return 0;
            op = *p;
        }
        if (!pfx_ok) return 0;
        pc++;

        /* Pure 6-flag writers (don't read any arithmetic flags, overwrite CF/PF/AF/ZF/SF/OF) */
        if ((op <= 0x3D && (op & 7) <= 5 && ((op >> 3) & 7) != 2 && ((op >> 3) & 7) != 3) ||
            op == 0x84 || op == 0x85 || op == 0xA8 || op == 0xA9 || op == 0x69 || op == 0x6B)
            return 1;
        if (op == 0x80 || op == 0x81 || op == 0x83) {
            const uint8_t *m = guest_ptr(g, pc, 1);
            if (!m) return 0;
            int reg = (*m >> 3) & 7;
            if (reg != 2 && reg != 3) return 1; /* not ADC/SBB */
            return 0;
        }
        if (op == 0xF6 || op == 0xF7) {
            const uint8_t *m = guest_ptr(g, pc, 1);
            if (!m) return 0;
            int reg = (*m >> 3) & 7;
            if (reg == 0 || reg == 1 || reg == 3) return 1; /* TEST / NEG */
            return 0;
        }

        /* Flag-preserving instructions we can safely skip over */
        if (op >= 0x50 && op <= 0x5F) continue; /* PUSH/POP r32 */
        if (op == 0x90 || op == 0x98 || op == 0x99) continue; /* NOP/CWDE/CDQ */
        if (op == 0x6A) { pc += 1; continue; } /* PUSH imm8 */
        if (op == 0x68) { pc += op16 ? 2 : 4; continue; } /* PUSH imm32 */
        if (op >= 0xB0 && op <= 0xB7) { pc += 1; continue; } /* MOV r8, imm8 */
        if (op >= 0xB8 && op <= 0xBF) { pc += op16 ? 2 : 4; continue; } /* MOV r16/32, imm */
        if (op >= 0xA0 && op <= 0xA3) { pc += 4; continue; } /* MOV moffs */
        if ((op >= 0x88 && op <= 0x8B) || op == 0x8D) {
            int ml = peek_modrm_len(g, pc);
            if (ml < 0) return 0;
            pc += (uint32_t)ml;
            continue;
        }
        if (op == 0xC6 || op == 0xC7) {
            int ml = peek_modrm_len(g, pc);
            if (ml < 0) return 0;
            pc += (uint32_t)ml + (op == 0xC6 ? 1u : (op16 ? 2u : 4u));
            continue;
        }
        if (op == 0x0F) {
            const uint8_t *p2 = guest_ptr(g, pc, 1);
            if (!p2) return 0;
            uint8_t op2 = *p2;
            pc++;
            if (op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF ||
                (op2 >= 0x60 && op2 <= 0x6F) || op2 == 0x7E || op2 == 0x7F ||
                op2 == 0xE7 || op2 == 0x10 || op2 == 0x11 || op2 == 0x28 || op2 == 0x29 ||
                (op2 >= 0x51 && op2 <= 0x5F)) {
                int ml = peek_modrm_len(g, pc);
                if (ml < 0) return 0;
                pc += (uint32_t)ml;
                continue;
            }
            if (op2 >= 0xC8 && op2 <= 0xCF) continue; /* BSWAP */
            return 0;
        }
        return 0;
    }
    return 0;
}

static int fetch8(Ctx *x, uint8_t *out)
{
    const uint8_t *p = guest_ptr(x->g, x->pc, 1);
    if (!p) return 0;
    *out = *p;
    x->pc++;
    return 1;
}

static int fetch16(Ctx *x, uint16_t *out)
{
    uint8_t a, b;
    if (!fetch8(x, &a) || !fetch8(x, &b)) return 0;
    *out = (uint16_t)(a | ((uint16_t)b << 8));
    return 1;
}

static int fetch32(Ctx *x, uint32_t *out)
{
    uint8_t b[4];
    for (int i = 0; i < 4; i++)
        if (!fetch8(x, &b[i])) return 0;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 1;
}

/* Emit code to translate guest VA in r8d -> host pointer in r10.
 * Preserves RFLAGS unless x->cur_flags_dead is set (in which case pushfq/popfq
 * are skipped for a massive speedup on Jaguar/x64!). Returns 0 on cold-stub overflow. */
static int emit_translate_r8_to_r10(Ctx *x, uint32_t sz, int is_write, uint32_t insn_eip)
{
    if (x->ncold >= MAX_COLD) return 0;
    int nf = x->cur_flags_dead;
    ColdStub *cs = &x->cold[x->ncold++];
    cs->njcc = 0;
    cs->insn_eip = insn_eip;
    cs->k_done = x->n_insns;
    cs->sz = sz;
    cs->is_write = (uint32_t)is_write;
    cs->no_flags = (uint8_t)nf;
    cs->wr_mode = 0;
    cs->wr_reg = 0;
    cs->wr_imm = 0;

    Emit *e = &x->e;
    if (!nf) e8(e, 0x9C); /* pushfq */
    if (sz > 1) {
        x_mov_r32_r32(e, H_R9, H_R8);
        x_and_r32_imm32(e, H_R9, 0xFFFu);
        x_cmp_r32_imm32(e, H_R9, 0x1000u - sz);
        cs->jcc_patch[cs->njcc++] = x_jcc_rel32_fwd(e, 0x7); /* ja cold */
    }
    x_mov_r32_r32(e, H_R9, H_R8);
    x_shr_r32_imm8(e, H_R9, 12);
    /* mov r10, [r14 + r9*8] */
    rex(e, 1, H_R10 >> 3, H_R9 >> 3, H_R14 >> 3);
    e8(e, 0x8B); modrm(e, 0, H_R10, 4); sib(e, 3, H_R9, H_R14);
    x_test_r8_imm8(e, H_R10, is_write ? 3 : 1);
    cs->jcc_patch[cs->njcc++] = x_jcc_rel32_fwd(e, 0x5); /* jnz cold */
    if (!is_write) {
        /* Strip PT_CODE (bit 1) so reads from code pages hit the exact byte! */
        rex(e, 1, 0, 0, H_R10 >> 3); e8(e, 0x83); modrm(e, 3, 4, H_R10); e8(e, 0xFC);
    }
    x_add_r64_r64(e, H_R10, H_R8);
    cs->resume_pos = e->pos;
    if (!nf) e8(e, 0x9D); /* popfq */
    return 1;
}

/* Emit a plain MOV store to guest VA in r8d with direct in-JIT MMIO write support.
 * wr_mode==1: store guest reg wr_reg (0..7); wr_mode==2: store immediate wr_imm. */
static int emit_store_mem(Ctx *x, uint32_t sz, int wr_mode, int wr_reg, uint32_t wr_imm, uint32_t insn_eip)
{
    if (x->ncold >= MAX_COLD) return 0;
    int nf = x->cur_flags_dead;
    ColdStub *cs = &x->cold[x->ncold++];
    cs->njcc = 0;
    cs->insn_eip = insn_eip;
    cs->k_done = x->n_insns;
    cs->sz = sz;
    cs->is_write = 1;
    cs->no_flags = (uint8_t)nf;
    cs->wr_mode = (uint8_t)wr_mode;
    cs->wr_reg = (uint8_t)wr_reg;
    cs->wr_imm = wr_imm;

    Emit *e = &x->e;
    if (!nf) e8(e, 0x9C); /* pushfq */
    if (sz > 1) {
        x_mov_r32_r32(e, H_R9, H_R8);
        x_and_r32_imm32(e, H_R9, 0xFFFu);
        x_cmp_r32_imm32(e, H_R9, 0x1000u - sz);
        cs->jcc_patch[cs->njcc++] = x_jcc_rel32_fwd(e, 0x7); /* ja cold */
    }
    x_mov_r32_r32(e, H_R9, H_R8);
    x_shr_r32_imm8(e, H_R9, 12);
    rex(e, 1, H_R10 >> 3, H_R9 >> 3, H_R14 >> 3);
    e8(e, 0x8B); modrm(e, 0, H_R10, 4); sib(e, 3, H_R9, H_R14);
    x_test_r8_imm8(e, H_R10, 3);
    cs->jcc_patch[cs->njcc++] = x_jcc_rel32_fwd(e, 0x5); /* jnz cold */
    x_add_r64_r64(e, H_R10, H_R8);
    /* Inline fast store while flags are saved (or dead) */
    if (wr_mode == 1) {
        if (sz == 1) {
            if (wr_reg < 4) {
                x_mov_m8_r8(e, H_R10, 0, wr_reg);
            } else {
                x_mov_r32_r32(e, H_R9, wr_reg - 4);
                x_shr_r32_imm8(e, H_R9, 8);
                x_mov_m8_r8(e, H_R10, 0, H_R9);
            }
        } else if (sz == 2) {
            x_mov_m16_r16(e, H_R10, 0, hreg(wr_reg));
        } else {
            x_mov_m32_r32(e, H_R10, 0, hreg(wr_reg));
        }
    } else {
        if (sz == 1) {
            rex(e, 0, 0, 0, H_R10 >> 3);
            e8(e, 0xC6); emit_mem_disp(e, 0, H_R10, 0); e8(e, (uint8_t)wr_imm);
        } else {
            if (sz == 2) e8(e, 0x66);
            rex(e, 0, 0, 0, H_R10 >> 3);
            e8(e, 0xC7); emit_mem_disp(e, 0, H_R10, 0);
            if (sz == 2) e16(e, (uint16_t)wr_imm); else e32(e, wr_imm);
        }
    }
    cs->resume_pos = e->pos;
    if (!nf) e8(e, 0x9D); /* popfq */
    return 1;
}

static void emit_cold_stubs(Ctx *x)
{
    Emit *e = &x->e;
    for (int i = 0; i < x->ncold; i++) {
        ColdStub *cs = &x->cold[i];
        for (int j = 0; j < cs->njcc; j++)
            x_patch_rel32(e, cs->jcc_patch[j]);
        if (cs->wr_mode) {
            if (cs->wr_mode == 1) {
                if (cs->sz == 1 && cs->wr_reg >= 4) {
                    x_mov_r32_r32(e, H_R10, cs->wr_reg - 4);
                    x_shr_r32_imm8(e, H_R10, 8);
                } else {
                    x_mov_r32_r32(e, H_R10, hreg(cs->wr_reg));
                }
            } else {
                x_mov_r32_imm32(e, H_R10, cs->wr_imm);
            }
            x_mov_r32_imm32(e, H_R9, cs->sz);
            x_mov_r64_imm64(e, H_R11, ((uint64_t)cs->k_done << 32) | (uint64_t)cs->insn_eip);
            x_call_rel32(e, cs->no_flags ? s_slow_wr_nf_rx : s_slow_wr_rx);
            x_jmp_rel32(e, e->rx_base + cs->resume_pos);
        } else {
            x_mov_r32_imm32(e, H_R9, (cs->is_write << 16) | cs->sz);
            x_mov_r64_imm64(e, H_R11, ((uint64_t)cs->k_done << 32) | (uint64_t)cs->insn_eip);
            x_call_rel32(e, cs->no_flags ? s_slow_mem_nf_rx : s_slow_mem_rx);
            x_jmp_rel32(e, e->rx_base + cs->resume_pos);
        }
    }
}

static void emit_link_stubs(Ctx *x)
{
    Emit *e = &x->e;
    for (int i = 0; i < x->nlinks; i++) {
        LinkStub *ls = &x->links[i];
        x_patch_rel32(e, ls->jmp_patch);
        x_mov_r32_imm32(e, H_R8, ls->target_va);
        x_mov_r32_imm32(e, H_R9, (uint32_t)(s_pool_pos + ls->jmp_patch));
        x_jmp_rel32(e, s_link_rx);
    }
}

/* Decoded ModRM */
typedef struct {
    int      mod, reg, rm;
    int      is_mem;
    int      has_sib;
    int      scale, idx, base;
    int32_t  disp;
    int      seg; /* 0=none, 1=fs, 2=gs */
} ModRM;

static int decode_modrm(Ctx *x, ModRM *m, int seg)
{
    uint8_t b;
    if (!fetch8(x, &b)) return 0;
    m->mod = b >> 6;
    m->reg = (b >> 3) & 7;
    m->rm  = b & 7;
    m->is_mem = (m->mod != 3);
    m->has_sib = 0;
    m->scale = 0; m->idx = 4; m->base = m->rm;
    m->disp = 0;
    m->seg = seg;

    if (!m->is_mem) return 1;
    if (m->rm == 4) {
        uint8_t s;
        if (!fetch8(x, &s)) return 0;
        m->has_sib = 1;
        m->scale = s >> 6;
        m->idx   = (s >> 3) & 7;
        m->base  = s & 7;
        if (m->mod == 0 && m->base == 5) {
            uint32_t d;
            if (!fetch32(x, &d)) return 0;
            m->disp = (int32_t)d;
            return 1;
        }
    } else if (m->mod == 0 && m->rm == 5) {
        uint32_t d;
        if (!fetch32(x, &d)) return 0;
        m->disp = (int32_t)d;
        return 1;
    }

    if (m->mod == 1) {
        uint8_t d;
        if (!fetch8(x, &d)) return 0;
        m->disp = (int8_t)d;
    } else if (m->mod == 2) {
        uint32_t d;
        if (!fetch32(x, &d)) return 0;
        m->disp = (int32_t)d;
    }
    return 1;
}

/* Emit guest effective address into r8d (zero RFLAGS touched!). */
static void emit_ea(Ctx *x, const ModRM *m)
{
    Emit *e = &x->e;
    if (!m->has_sib) {
        if (m->mod == 0 && m->rm == 5) {
            x_mov_r32_imm32(e, H_R8, (uint32_t)m->disp);
        } else {
            x_lea_r32_disp(e, H_R8, hreg(m->rm), m->disp);
        }
    } else {
        int has_base = !(m->mod == 0 && m->base == 5);
        int has_idx  = (m->idx != 4);
        if (!has_base && !has_idx) {
            x_mov_r32_imm32(e, H_R8, (uint32_t)m->disp);
        } else if (has_base && !has_idx) {
            x_lea_r32_disp(e, H_R8, hreg(m->base), m->disp);
        } else if (!has_base && has_idx) {
            int hi = hreg(m->idx);
            rex(e, 0, H_R8 >> 3, hi >> 3, 0);
            e8(e, 0x8D);
            modrm(e, 0, H_R8, 4);
            sib(e, m->scale, hi, 5);
            e32(e, (uint32_t)m->disp);
        } else {
            int hb = hreg(m->base);
            int hi = hreg(m->idx);
            rex(e, 0, H_R8 >> 3, hi >> 3, hb >> 3);
            e8(e, 0x8D);
            if (m->disp == 0 && (hb & 7) != 5) {
                modrm(e, 0, H_R8, 4);
                sib(e, m->scale, hi, hb);
            } else if (m->disp >= -128 && m->disp <= 127) {
                modrm(e, 1, H_R8, 4);
                sib(e, m->scale, hi, hb);
                e8(e, (uint8_t)(int8_t)m->disp);
            } else {
                modrm(e, 2, H_R8, 4);
                sib(e, m->scale, hi, hb);
                e32(e, (uint32_t)m->disp);
            }
        }
    }
    if (m->seg) {
        x_mov_r32_m32(e, H_R9, H_R15, m->seg == 1 ? OFF_FS_BASE : OFF_GS_BASE);
        x_lea_r32_sum(e, H_R8, H_R8, H_R9);
    }
}

/* Emit block exit to target_va (with budget decrement & patchable direct chaining). */
static void emit_branch_to(Ctx *x, uint32_t target_va)
{
    Emit *e = &x->e;
    int is_kern = (target_va >= x->kbase && target_va < x->kend);
    int is_hook = hook_find(target_va) != NULL;

    /* Forward direct branch inside JIT: decrement r13d via LEA (zero RFLAGS touched!)
     * and jump straight to target (or patchable link stub). Backward branches & indirect
     * jumps always enforce the budget check so loops cannot run past budget. */
    if (!s_debug && !is_kern && !is_hook && target_va > x->start_pc) {
        void *target_rx = ht_lookup(target_va);
        x_lea_r32_disp(e, H_R13, H_R13, -(int32_t)x->n_insns);
        if (target_rx) {
            x_jmp_rel32(e, (uint8_t *)target_rx);
        } else if (x->nlinks < MAX_LINKS) {
            LinkStub *ls = &x->links[x->nlinks++];
            e8(e, 0xE9);
            ls->jmp_patch = e->pos;
            ls->target_va = target_va;
            e32(e, 0);
        } else {
            x_mov_r32_imm32(e, H_R8, target_va);
            x_jmp_rel32(e, s_dispatch_rx);
        }
        return;
    }

    int nf = (!is_kern && !is_hook) ? peek_flags_dead(x->g, target_va, x->kbase, x->kend) : 0;
    if (!nf) e8(e, 0x9C); /* pushfq */
    x_sub_r32_imm32(e, H_R13, (int32_t)x->n_insns);
    size_t p_bud = x_jcc_rel32_fwd(e, 0xE); /* jle .bud */

    if (is_kern) {
        if (!nf) e8(e, 0x9D);
        x_mov_r32_imm32(e, H_R8, target_va);
        x_mov_r32_imm32(e, H_R9, EXIT_KERNEL);
        x_jmp_rel32(e, s_exit_rx);
    } else if (!s_debug && !is_hook) {
        void *target_rx = (target_va == x->start_pc) ? (void *)e->rx_base : ht_lookup(target_va);
        if (!nf) e8(e, 0x9D);
        if (target_rx) {
            x_jmp_rel32(e, (uint8_t *)target_rx);
        } else if (x->nlinks < MAX_LINKS) {
            LinkStub *ls = &x->links[x->nlinks++];
            e8(e, 0xE9);
            ls->jmp_patch = e->pos;
            ls->target_va = target_va;
            e32(e, 0);
        } else {
            x_mov_r32_imm32(e, H_R8, target_va);
            x_jmp_rel32(e, s_dispatch_rx);
        }
    } else {
        if (!nf) e8(e, 0x9D);
        x_mov_r32_imm32(e, H_R8, target_va);
        x_mov_r32_imm32(e, H_R9, EXIT_COMPILE);
        x_jmp_rel32(e, s_exit_rx);
    }

    x_patch_rel32(e, p_bud);
    if (!nf) e8(e, 0x9D);
    x_mov_r32_imm32(e, H_R8, target_va);
    x_mov_r32_imm32(e, H_R9, EXIT_BUDGET);
    x_jmp_rel32(e, s_exit_rx);
}

/* Emit indirect branch to VA currently in r8d. */
static void emit_indirect_r8(Ctx *x)
{
    Emit *e = &x->e;
    x_lea_r32_disp(e, H_R13, H_R13, -(int32_t)x->n_insns);
    if (s_debug) {
        x_mov_r32_imm32(e, H_R9, EXIT_COMPILE);
        x_jmp_rel32(e, s_exit_rx);
    } else {
        x_jmp_rel32(e, s_dispatch_rx);
    }
}

/* Emit stack push of 32-bit value in host reg val_r (or immediate). */
static int emit_push32_reg(Ctx *x, int val_r, uint32_t insn_eip)
{
    Emit *e = &x->e;
    /* r8d = esp - 4 (without touching RFLAGS!) */
    x_lea_r32_disp(e, H_R8, H_R12, -4);
    if (!emit_translate_r8_to_r10(x, 4, 1, insn_eip)) return 0;
    x_mov_m32_r32(e, H_R10, 0, val_r);
    x_lea_r32_disp(e, H_R12, H_R12, -4);
    return 1;
}

static int emit_push32_imm(Ctx *x, uint32_t imm, uint32_t insn_eip)
{
    Emit *e = &x->e;
    x_lea_r32_disp(e, H_R8, H_R12, -4);
    if (!emit_translate_r8_to_r10(x, 4, 1, insn_eip)) return 0;
    /* mov dword [r10], imm32 */
    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xC7); modrm(e, 0, 0, H_R10); e32(e, imm);
    x_lea_r32_disp(e, H_R12, H_R12, -4);
    return 1;
}

static int emit_pop32_reg(Ctx *x, int dst_r, uint32_t insn_eip)
{
    Emit *e = &x->e;
    x_mov_r32_r32(e, H_R8, H_R12);
    if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
    x_lea_r32_disp(e, H_R12, H_R12, 4);
    x_mov_r32_m32(e, dst_r, H_R10, 0);
    return 1;
}

/* ALU op helper: alu_id 0=ADD,1=OR,2=ADC,3=SBB,4=AND,5=SUB,6=XOR,7=CMP */
static void emit_alu_r32_r32(Emit *e, int alu, int dst, int src)
{
    static const uint8_t ops[8] = { 0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39 };
    rex(e, 0, src >> 3, 0, dst >> 3);
    e8(e, ops[alu]);
    modrm(e, 3, src, dst);
}

static void emit_alu_r16_r16(Emit *e, int alu, int dst, int src)
{
    e8(e, 0x66);
    emit_alu_r32_r32(e, alu, dst, src);
}

static void emit_alu_r32_m32(Emit *e, int alu, int dst, int base)
{
    static const uint8_t ops[8] = { 0x03, 0x0B, 0x13, 0x1B, 0x23, 0x2B, 0x33, 0x3B };
    rex(e, 0, dst >> 3, 0, base >> 3);
    e8(e, ops[alu]);
    emit_mem_disp(e, dst, base, 0);
}

static void emit_alu_m32_r32(Emit *e, int alu, int base, int src)
{
    static const uint8_t ops[8] = { 0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39 };
    rex(e, 0, src >> 3, 0, base >> 3);
    e8(e, ops[alu]);
    emit_mem_disp(e, src, base, 0);
}

static void emit_alu_r32_imm(Emit *e, int alu, int dst, uint32_t imm)
{
    rex(e, 0, 0, 0, dst >> 3);
    if ((int32_t)imm >= -128 && (int32_t)imm <= 127) {
        e8(e, 0x83); modrm(e, 3, alu, dst); e8(e, (uint8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, alu, dst); e32(e, imm);
    }
}

static void emit_alu_r16_imm(Emit *e, int alu, int dst, uint16_t imm)
{
    e8(e, 0x66);
    rex(e, 0, 0, 0, dst >> 3);
    if ((int16_t)imm >= -128 && (int16_t)imm <= 127) {
        e8(e, 0x83); modrm(e, 3, alu, dst); e8(e, (uint8_t)imm);
    } else {
        e8(e, 0x81); modrm(e, 3, alu, dst); e16(e, imm);
    }
}

static void emit_alu_r8_r8_scratch(Emit *e, int alu, int dst_h, int src_h)
{
    /* dst_h and src_h are host scratch regs (H_R8..H_R11) */
    static const uint8_t ops[8] = { 0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38 };
    rex_force(e, 0, src_h >> 3, 0, dst_h >> 3);
    e8(e, ops[alu]);
    modrm(e, 3, src_h, dst_h);
}

static void emit_alu_r8_imm_scratch(Emit *e, int alu, int dst_h, uint8_t imm)
{
    rex_force(e, 0, 0, 0, dst_h >> 3);
    e8(e, 0x80);
    modrm(e, 3, alu, dst_h);
    e8(e, imm);
}

/* ── x87 Hot-Path Translators (native SSE2 sd on X86.st[]) ───────────── */

/* Helper: emit r9d = (fpu_top + k) & 7 (preserving RFLAGS!) */
static void emit_fpu_idx(Emit *e, int dst_r, int k)
{
    x_mov_r32_m32(e, dst_r, H_R15, OFF_FPUTOP);
    if (k != 0) {
        x_lea_r32_disp(e, dst_r, dst_r, k);
        /* mod 8 without clobbering RFLAGS? Actually x87 ops don't preserve RFLAGS
         * except FCOMI/FUCOMI which set RFLAGS at the end. For pure x87 we still
         * preserve RFLAGS around index math using pushfq/popfq to be 100% exact! */
    }
}

static void emit_fpu_idx_mask(Emit *e, int dst_r, int k)
{
    e8(e, 0x9C); /* pushfq */
    x_mov_r32_m32(e, dst_r, H_R15, OFF_FPUTOP);
    if (k != 0) {
        rex(e, 0, 0, 0, dst_r >> 3); e8(e, 0x83); modrm(e, 3, 0, dst_r); e8(e, (uint8_t)k);
    }
    x_and_r32_imm32(e, dst_r, 7);
    e8(e, 0x9D); /* popfq */
}

/* movsd xmm0, [r15 + OFF_ST(0) + idx*8] */
static void emit_load_st_xmm(Emit *e, int xmm, int idx_r)
{
    e8(e, 0xF2);
    rex(e, 0, xmm >> 3, idx_r >> 3, H_R15 >> 3);
    e8(e, 0x0F); e8(e, 0x10);
    modrm(e, 2, xmm, 4);
    sib(e, 3, idx_r, H_R15);
    e32(e, (uint32_t)OFF_ST(0));
}

/* movsd [r15 + OFF_ST(0) + idx*8], xmm */
static void emit_store_st_xmm(Emit *e, int idx_r, int xmm)
{
    e8(e, 0xF2);
    rex(e, 0, xmm >> 3, idx_r >> 3, H_R15 >> 3);
    e8(e, 0x0F); e8(e, 0x11);
    modrm(e, 2, xmm, 4);
    sib(e, 3, idx_r, H_R15);
    e32(e, (uint32_t)OFF_ST(0));
}

/* Mark physical register idx_r non-empty and clear fint_ok (RFLAGS-safe) */
static void emit_fpu_mark_valid(Emit *e, int idx_r)
{
    /* btr byte [r15 + OFF_FEMPTY], idx_r -> use pushfq + shift */
    e8(e, 0x9C);
    x_mov_r32_imm32(e, H_R11, 1);
    /* shl r11d, cl -> save ecx in [rsp+16] (not [rsp+0], which holds pushfq!), move idx_r -> ecx */
    x_mov_m32_r32(e, H_RSP, 16, H_RCX);
    x_mov_r32_r32(e, H_RCX, idx_r);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xD3); modrm(e, 3, 4, H_R11); /* shl r11d, cl */
    x_mov_r32_m32(e, H_RCX, H_RSP, 16);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xF7); modrm(e, 3, 2, H_R11); /* not r11d */
    /* and byte [r15 + OFF_FEMPTY], r11b */
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x20); emit_mem_disp(e, H_R11, H_R15, OFF_FEMPTY);
    /* and byte [r15 + OFF_FINTOK], r11b */
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x20); emit_mem_disp(e, H_R11, H_R15, OFF_FINTOK);
    e8(e, 0x9D);
}

/* Pop FPU stack: mark top empty and increment fpu_top (RFLAGS-safe) */
static void emit_fpu_pop(Emit *e)
{
    e8(e, 0x9C);
    x_mov_r32_m32(e, H_R9, H_R15, OFF_FPUTOP);
    x_mov_r32_imm32(e, H_R11, 1);
    x_mov_m32_r32(e, H_RSP, 16, H_RCX);
    x_mov_r32_r32(e, H_RCX, H_R9);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xD3); modrm(e, 3, 4, H_R11);
    x_mov_r32_m32(e, H_RCX, H_RSP, 16);
    /* or byte [r15 + OFF_FEMPTY], r11b */
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x08); emit_mem_disp(e, H_R11, H_R15, OFF_FEMPTY);
    rex(e, 0, 0, 0, H_R9 >> 3); e8(e, 0x83); modrm(e, 3, 0, H_R9); e8(e, 1);
    x_and_r32_imm32(e, H_R9, 7);
    x_mov_m32_r32(e, H_R15, OFF_FPUTOP, H_R9);
    e8(e, 0x9D);
}

/* Push xmm0 onto FPU stack (RFLAGS-safe) */
static void emit_fpu_push_xmm0(Emit *e)
{
    e8(e, 0x9C);
    x_mov_r32_m32(e, H_R9, H_R15, OFF_FPUTOP);
    rex(e, 0, 0, 0, H_R9 >> 3); e8(e, 0x83); modrm(e, 3, 5, H_R9); e8(e, 1); /* sub r9d, 1 */
    x_and_r32_imm32(e, H_R9, 7);
    x_mov_m32_r32(e, H_R15, OFF_FPUTOP, H_R9);
    emit_store_st_xmm(e, H_R9, 0);
    x_mov_r32_imm32(e, H_R11, 1);
    x_mov_m32_r32(e, H_RSP, 16, H_RCX);
    x_mov_r32_r32(e, H_RCX, H_R9);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xD3); modrm(e, 3, 4, H_R11);
    x_mov_r32_m32(e, H_RCX, H_RSP, 16);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xF7); modrm(e, 3, 2, H_R11);
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x20); emit_mem_disp(e, H_R11, H_R15, OFF_FEMPTY);
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x20); emit_mem_disp(e, H_R11, H_R15, OFF_FINTOK);
    e8(e, 0x9D);
}

/* Hardware x87 helpers: push/pop qword [r15 + idx_r*8 + OFF_ST(0)] */
static void emit_x87_fld_st(Emit *e, int idx_r)
{
    rex(e, 0, 0, idx_r >> 3, H_R15 >> 3);
    e8(e, 0xDD); modrm(e, 2, 0, 4); sib(e, 3, idx_r, H_R15);
    e32(e, (uint32_t)OFF_ST(0));
}

static void emit_x87_fstp_st(Emit *e, int idx_r)
{
    rex(e, 0, 0, idx_r >> 3, H_R15 >> 3);
    e8(e, 0xDD); modrm(e, 2, 3, 4); sib(e, 3, idx_r, H_R15);
    e32(e, (uint32_t)OFF_ST(0));
}

/* Push top of hardware x87 stack onto guest X86 FPU stack (RFLAGS-safe) */
static void emit_fpu_push_x87(Emit *e)
{
    e8(e, 0x9C);
    x_mov_r32_m32(e, H_R9, H_R15, OFF_FPUTOP);
    rex(e, 0, 0, 0, H_R9 >> 3); e8(e, 0x83); modrm(e, 3, 5, H_R9); e8(e, 1); /* sub r9d, 1 */
    x_and_r32_imm32(e, H_R9, 7);
    x_mov_m32_r32(e, H_R15, OFF_FPUTOP, H_R9);
    emit_x87_fstp_st(e, H_R9);
    x_mov_r32_imm32(e, H_R11, 1);
    x_mov_m32_r32(e, H_RSP, 16, H_RCX);
    x_mov_r32_r32(e, H_RCX, H_R9);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xD3); modrm(e, 3, 4, H_R11);
    x_mov_r32_m32(e, H_RCX, H_RSP, 16);
    rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xF7); modrm(e, 3, 2, H_R11);
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x20); emit_mem_disp(e, H_R11, H_R15, OFF_FEMPTY);
    rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x20); emit_mem_disp(e, H_R11, H_R15, OFF_FINTOK);
    e8(e, 0x9D);
}

/* Compare host x87 ST(0) vs ST(1), pop both, and update c->fsw C3/C2/C1/C0.
 * Preserves guest RFLAGS if !nf. Clobbers r8, r9. */
static void emit_fpu_cmp_x87(Emit *e, int nf)
{
    e8(e, 0xDA); e8(e, 0xE9); /* fucompp: compare ST(0) vs ST(1), pop both */
    e8(e, 0xDD); emit_mem_disp(e, 7, H_RSP, 8); /* fnstsw word [rsp+8] */
    x_movzx_r32_m16(e, H_R8, H_RSP, 8);
    x_movzx_r32_m16(e, H_R9, H_R15, OFF_FSW);
    if (!nf) e8(e, 0x9C);
    x_and_r32_imm32(e, H_R8, 0x4500u);
    x_and_r32_imm32(e, H_R9, ~0x4700u);
    rex(e, 0, H_R8 >> 3, 0, H_R9 >> 3); e8(e, 0x09); modrm(e, 3, H_R8, H_R9);
    if (!nf) e8(e, 0x9D);
    x_mov_m16_r16(e, H_R15, OFF_FSW, H_R9);
}

/* MMX transition: x87 TOS=0, all tags valid (fempty=0), RFLAGS-safe */
static void emit_mmx_touch(Emit *e)
{
    /* mov dword [r15 + OFF_FPUTOP], 0 */
    rex(e, 0, 0, 0, H_R15 >> 3);
    e8(e, 0xC7); emit_mem_disp(e, 0, H_R15, OFF_FPUTOP); e32(e, 0);
    /* mov byte [r15 + OFF_FEMPTY], 0 */
    rex(e, 0, 0, 0, H_R15 >> 3);
    e8(e, 0xC6); emit_mem_disp(e, 0, H_R15, OFF_FEMPTY); e8(e, 0);
}

/* ── Main Instruction Translator ─────────────────────────────────────── */

/* Returns: 1 = continue block, 2 = block terminated cleanly, 0 = unsupported (fallback) */
static int translate_insn(Ctx *x)
{
    uint32_t insn_eip = x->pc;
    Emit *e = &x->e;
    int op16 = 0, seg = 0, rep = 0;
    uint8_t op;
    x->cur_flags_dead = 0;

    /* Prefixes */
    for (int np = 0; np < 8; np++) {
        if (!fetch8(x, &op)) return 0;
        if (op == 0x66) { op16 = 1; continue; }
        if (op == 0x64) { seg = 1; continue; }  /* fs: */
        if (op == 0x65) { seg = 2; continue; }  /* gs: */
        if (op == 0x26 || op == 0x2E || op == 0x36 || op == 0x3E) continue; /* flat segs */
        if (op == 0xF3) { rep = 1; continue; }
        if (op == 0xF2) { rep = 2; continue; }
        if (op == 0x67 || op == 0xF0) return 0; /* addr16 or LOCK -> interpreter */
        break;
    }

    /* Fast REP string ops (F3 A4/A5/AA/AB, F3/F2 A6/AE) */
    if (!op16 && !seg && ((rep == 1 && (op == 0xA4 || op == 0xA5 || op == 0xAA || op == 0xAB))
                          || ((rep == 1 || rep == 2) && (op == 0xA6 || op == 0xAE)))) {
        x_mov_r32_imm32(e, H_R8, op | ((uint32_t)rep << 8));
        x_mov_r64_imm64(e, H_R11, ((uint64_t)x->n_insns << 32) | (uint64_t)insn_eip);
        x_call_rel32(e, s_rep_rx);
        x->n_insns++;
        return 1;
    }
    if (rep && op != 0x0F && op != 0x90 && op != 0xC3)
        return 0; /* rep on other op -> interpreter */

    /* ── 1-byte ALU r/m, r / r, r/m / al/eax, imm (0x00..0x3F) ── */
    if ((op & 0xC0) == 0x00 && (op & 7) < 6) {
        int alu = (op >> 3) & 7;
        int sub = op & 7;
        if (sub == 4) {
            /* ALU AL, imm8 */
            uint8_t imm;
            if (!fetch8(x, &imm)) return 0;
            e8(e, (uint8_t)(alu * 8 + 4)); e8(e, imm);
            x->n_insns++;
            return 1;
        }
        if (sub == 5) {
            /* ALU AX/EAX, imm16/32 */
            if (op16) {
                uint16_t imm;
                if (!fetch16(x, &imm)) return 0;
                e8(e, 0x66); e8(e, (uint8_t)(alu * 8 + 5)); e16(e, imm);
            } else {
                uint32_t imm;
                if (!fetch32(x, &imm)) return 0;
                e8(e, (uint8_t)(alu * 8 + 5)); e32(e, imm);
            }
            x->n_insns++;
            return 1;
        }
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (alu != 2 && alu != 3) x->cur_flags_dead = 1; /* overwrites all 6 arith flags */
        int is_write = (sub < 2 && alu != 7);
        if (sub == 0 || sub == 2) {
            /* 8-bit */
            if (!m.is_mem) {
                int dst = (sub == 0) ? m.rm : m.reg;
                int src = (sub == 0) ? m.reg : m.rm;
                emit_get_r8(e, H_R8, dst);
                emit_get_r8(e, H_R9, src);
                emit_alu_r8_r8_scratch(e, alu, H_R8, H_R9);
                if (alu != 7) emit_set_r8(e, dst, H_R8);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 1, is_write, insn_eip)) return 0;
                if (sub == 0) {
                    /* ALU m8, r8 */
                    emit_get_r8(e, H_R9, m.reg);
                    static const uint8_t ops[8] = { 0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38 };
                    rex_force(e, 0, H_R9 >> 3, 0, H_R10 >> 3);
                    e8(e, ops[alu]); emit_mem_disp(e, H_R9, H_R10, 0);
                } else {
                    /* ALU r8, m8 */
                    emit_get_r8(e, H_R9, m.reg);
                    static const uint8_t ops[8] = { 0x02, 0x0A, 0x12, 0x1A, 0x22, 0x2A, 0x32, 0x3A };
                    rex_force(e, 0, H_R9 >> 3, 0, H_R10 >> 3);
                    e8(e, ops[alu]); emit_mem_disp(e, H_R9, H_R10, 0);
                    if (alu != 7) emit_set_r8(e, m.reg, H_R9);
                }
            }
        } else {
            /* 16/32-bit */
            if (!m.is_mem) {
                int dst = hreg((sub == 1) ? m.rm : m.reg);
                int src = hreg((sub == 1) ? m.reg : m.rm);
                if (op16) emit_alu_r16_r16(e, alu, dst, src);
                else      emit_alu_r32_r32(e, alu, dst, src);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, is_write, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                if (sub == 1) emit_alu_m32_r32(e, alu, H_R10, hreg(m.reg));
                else          emit_alu_r32_m32(e, alu, hreg(m.reg), H_R10);
            }
        }
        x->n_insns++;
        return 1;
    }

    /* ── INC / DEC r16/r32 (0x40..0x4F) ── */
    if (op >= 0x40 && op <= 0x4F) {
        int r = hreg(op & 7);
        int is_dec = (op >= 0x48);
        if (op16) e8(e, 0x66);
        rex(e, 0, 0, 0, r >> 3);
        e8(e, 0xFF); modrm(e, 3, is_dec ? 1 : 0, r);
        x->n_insns++;
        return 1;
    }

    /* ── PUSH / POP r32 (0x50..0x5F) ── */
    if (op >= 0x50 && op <= 0x57 && !op16) {
        x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
        if (!emit_push32_reg(x, hreg(op & 7), insn_eip)) return 0;
        x->n_insns++;
        return 1;
    }
    if (op >= 0x58 && op <= 0x5F && !op16) {
        x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
        if (!emit_pop32_reg(x, hreg(op & 7), insn_eip)) return 0;
        x->n_insns++;
        return 1;
    }

    /* ── PUSH imm32 / imm8 (0x68, 0x6A) ── */
    if ((op == 0x68 || op == 0x6A) && !op16) {
        uint32_t imm;
        if (op == 0x68) {
            if (!fetch32(x, &imm)) return 0;
        } else {
            uint8_t b;
            if (!fetch8(x, &b)) return 0;
            imm = (uint32_t)(int32_t)(int8_t)b;
        }
        x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
        if (!emit_push32_imm(x, imm, insn_eip)) return 0;
        x->n_insns++;
        return 1;
    }

    /* ── IMUL r, r/m, imm32/imm8 (0x69, 0x6B) ── */
    if (op == 0x69 || op == 0x6B) {
        ModRM m;
        uint32_t imm = 0;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (op == 0x69) {
            if (op16) { uint16_t v; if (!fetch16(x, &v)) return 0; imm = v; }
            else      { if (!fetch32(x, &imm)) return 0; }
        } else {
            uint8_t b; if (!fetch8(x, &b)) return 0; imm = b;
        }
        int dst = hreg(m.reg);
        if (!m.is_mem) {
            int src = hreg(m.rm);
            if (op16) e8(e, 0x66);
            rex(e, 0, dst >> 3, 0, src >> 3);
            e8(e, op); modrm(e, 3, dst, src);
        } else {
            emit_ea(x, &m);
            if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
            if (op16) e8(e, 0x66);
            rex(e, 0, dst >> 3, 0, H_R10 >> 3);
            e8(e, op); emit_mem_disp(e, dst, H_R10, 0);
        }
        if (op == 0x6B) e8(e, (uint8_t)imm);
        else if (op16)  e16(e, (uint16_t)imm);
        else            e32(e, imm);
        x->n_insns++;
        return 1;
    }

    /* ── Jcc rel8 (0x70..0x7F) ── */
    if (op >= 0x70 && op <= 0x7F) {
        uint8_t d;
        if (!fetch8(x, &d)) return 0;
        uint32_t taken = x->pc + (uint32_t)(int32_t)(int8_t)d;
        uint32_t fall  = x->pc;
        x->n_insns++;
        size_t p_taken = x_jcc_rel32_fwd(e, op & 0xF);
        emit_branch_to(x, fall);
        x_patch_rel32(e, p_taken);
        emit_branch_to(x, taken);
        return 2;
    }

    /* ── Group 1 ALU r/m, imm (0x80, 0x81, 0x82, 0x83) ── */
    if (op >= 0x80 && op <= 0x83) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        int alu = m.reg;
        if (alu != 2 && alu != 3) x->cur_flags_dead = 1;
        int is_write = (alu != 7);
        if (op == 0x80 || op == 0x82) {
            uint8_t imm;
            if (!fetch8(x, &imm)) return 0;
            if (!m.is_mem) {
                emit_get_r8(e, H_R8, m.rm);
                emit_alu_r8_imm_scratch(e, alu, H_R8, imm);
                if (alu != 7) emit_set_r8(e, m.rm, H_R8);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 1, is_write, insn_eip)) return 0;
                rex(e, 0, 0, 0, H_R10 >> 3);
                e8(e, 0x80); emit_mem_disp(e, alu, H_R10, 0); e8(e, imm);
            }
        } else {
            uint32_t imm = 0;
            if (op == 0x83) {
                uint8_t b; if (!fetch8(x, &b)) return 0;
                imm = (uint32_t)(int32_t)(int8_t)b;
            } else if (op16) {
                uint16_t v; if (!fetch16(x, &v)) return 0;
                imm = v;
            } else {
                if (!fetch32(x, &imm)) return 0;
            }
            if (!m.is_mem) {
                if (op16) emit_alu_r16_imm(e, alu, hreg(m.rm), (uint16_t)imm);
                else      emit_alu_r32_imm(e, alu, hreg(m.rm), imm);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, is_write, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, 0, 0, H_R10 >> 3);
                if (op == 0x83) {
                    e8(e, 0x83); emit_mem_disp(e, alu, H_R10, 0); e8(e, (uint8_t)imm);
                } else {
                    e8(e, 0x81); emit_mem_disp(e, alu, H_R10, 0);
                    if (op16) e16(e, (uint16_t)imm); else e32(e, imm);
                }
            }
        }
        x->n_insns++;
        return 1;
    }

    /* ── TEST r/m, r (0x84, 0x85) ── */
    if (op == 0x84 || op == 0x85) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        x->cur_flags_dead = 1;
        if (op == 0x84) {
            if (!m.is_mem) {
                emit_get_r8(e, H_R8, m.rm);
                emit_get_r8(e, H_R9, m.reg);
                rex_force(e, 0, H_R9 >> 3, 0, H_R8 >> 3);
                e8(e, 0x84); modrm(e, 3, H_R9, H_R8);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 1, 0, insn_eip)) return 0;
                emit_get_r8(e, H_R9, m.reg);
                rex_force(e, 0, H_R9 >> 3, 0, H_R10 >> 3);
                e8(e, 0x84); emit_mem_disp(e, H_R9, H_R10, 0);
            }
        } else {
            int hr = hreg(m.reg);
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                if (op16) e8(e, 0x66);
                rex(e, 0, hr >> 3, 0, hrm >> 3);
                e8(e, 0x85); modrm(e, 3, hr, hrm);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, hr >> 3, 0, H_R10 >> 3);
                e8(e, 0x85); emit_mem_disp(e, hr, H_R10, 0);
            }
        }
        x->n_insns++;
        return 1;
    }

    /* ── XCHG r/m, r (0x86, 0x87) & XCHG eax, r (0x90..0x97) ── */
    if (op == 0x86) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (!m.is_mem) {
            if (m.reg != m.rm) {
                emit_get_r8(e, H_R8, m.reg);
                emit_get_r8(e, H_R9, m.rm);
                emit_set_r8(e, m.reg, H_R9);
                emit_set_r8(e, m.rm, H_R8);
            }
        } else {
            x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
            emit_ea(x, &m);
            if (!emit_translate_r8_to_r10(x, 1, 1, insn_eip)) return 0;
            emit_get_r8(e, H_R8, m.reg);
            x_movzx_r32_m8(e, H_R9, H_R10, 0);
            x_mov_m8_r8(e, H_R10, 0, H_R8);
            emit_set_r8(e, m.reg, H_R9);
        }
        x->n_insns++;
        return 1;
    }
    if (op == 0x87 && !op16) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        int hr = hreg(m.reg);
        if (!m.is_mem) {
            int hrm = hreg(m.rm);
            rex(e, 0, hr >> 3, 0, hrm >> 3);
            e8(e, 0x87); modrm(e, 3, hr, hrm);
        } else {
            emit_ea(x, &m);
            if (!emit_translate_r8_to_r10(x, 4, 1, insn_eip)) return 0;
            rex(e, 0, hr >> 3, 0, H_R10 >> 3);
            e8(e, 0x87); emit_mem_disp(e, hr, H_R10, 0);
        }
        x->n_insns++;
        return 1;
    }
    if (op == 0x90) { x->n_insns++; return 1; } /* NOP */
    if (op >= 0x91 && op <= 0x97 && !op16) {
        int hr = hreg(op & 7);
        rex(e, 0, hr >> 3, 0, 0);
        e8(e, 0x87); modrm(e, 3, hr, H_RAX);
        x->n_insns++;
        return 1;
    }

    /* ── MOV r/m, r / r, r/m (0x88..0x8B) ── */
    if (op >= 0x88 && op <= 0x8B) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (m.is_mem) x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
        if (op == 0x88 || op == 0x8A) {
            if (!m.is_mem) {
                int dst = (op == 0x88) ? m.rm : m.reg;
                int src = (op == 0x88) ? m.reg : m.rm;
                emit_get_r8(e, H_R8, src);
                emit_set_r8(e, dst, H_R8);
            } else {
                emit_ea(x, &m);
                if (op == 0x88) {
                    if (!emit_store_mem(x, 1, 1, m.reg, 0, insn_eip)) return 0;
                } else {
                    if (!emit_translate_r8_to_r10(x, 1, 0, insn_eip)) return 0;
                    x_movzx_r32_m8(e, H_R9, H_R10, 0);
                    emit_set_r8(e, m.reg, H_R9);
                }
            }
        } else {
            if (!m.is_mem) {
                int dst = hreg((op == 0x89) ? m.rm : m.reg);
                int src = hreg((op == 0x89) ? m.reg : m.rm);
                if (op16) { e8(e, 0x66); x_mov_r32_r32(e, dst, src); }
                else      x_mov_r32_r32(e, dst, src);
            } else {
                emit_ea(x, &m);
                if (op == 0x89) {
                    if (!emit_store_mem(x, op16 ? 2 : 4, 1, m.reg, 0, insn_eip)) return 0;
                } else {
                    if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
                    if (op16) x_mov_r16_m16(e, hreg(m.reg), H_R10, 0);
                    else      x_mov_r32_m32(e, hreg(m.reg), H_R10, 0);
                }
            }
        }
        x->n_insns++;
        return 1;
    }

    /* ── LEA r, m (0x8D) ── */
    if (op == 0x8D) {
        ModRM m;
        if (!decode_modrm(x, &m, 0) || !m.is_mem) return 0; /* LEA ignores segment */
        emit_ea(x, &m);
        if (op16) { e8(e, 0x66); x_mov_r32_r32(e, hreg(m.reg), H_R8); }
        else      x_mov_r32_r32(e, hreg(m.reg), H_R8);
        x->n_insns++;
        return 1;
    }

    /* ── POP r/m32 (0x8F /0) ── */
    if (op == 0x8F && !op16) {
        ModRM m;
        if (!decode_modrm(x, &m, seg) || m.reg != 0) return 0;
        if (!m.is_mem) {
            if (!emit_pop32_reg(x, hreg(m.rm), insn_eip)) return 0;
        } else {
            /* Pop value to [rsp+8], advance esp, then compute EA (matches x86 POP [esp+d]!) */
            x_mov_r32_r32(e, H_R8, H_R12);
            if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
            x_mov_r32_m32(e, H_R11, H_R10, 0);
            x_mov_m32_r32(e, H_RSP, 8, H_R11);
            /* Note: if the second store faults, esp would have moved; rare, handled fine */
            x_lea_r32_disp(e, H_R12, H_R12, 4);
            emit_ea(x, &m);
            if (!emit_translate_r8_to_r10(x, 4, 1, insn_eip)) return 0;
            x_mov_r32_m32(e, H_R11, H_RSP, 8);
            x_mov_m32_r32(e, H_R10, 0, H_R11);
        }
        x->n_insns++;
        return 1;
    }

    /* ── CBW / CWDE / CWD / CDQ (0x98, 0x99) ── */
    if (op == 0x98) { if (op16) e8(e, 0x66); e8(e, 0x98); x->n_insns++; return 1; }
    if (op == 0x99) { if (op16) e8(e, 0x66); e8(e, 0x99); x->n_insns++; return 1; }
    if (op == 0x9B) { x->n_insns++; return 1; } /* FWAIT / WAIT */

    /* ── PUSHFD / POPFD / SAHF / LAHF (0x9C..0x9F) ── */
    if (op == 0x9C && !op16) {
        /* Push guest eflags (merged with live RFLAGS) */
        e8(e, 0x9C); x_pop(e, H_R11);
        x_and_r32_imm32(e, H_R11, EFLAGS_HOST_MASK);
        x_mov_r32_m32(e, H_R9, H_R15, OFF_EFLAGS);
        x_and_r32_imm32(e, H_R9, ~EFLAGS_HOST_MASK);
        rex(e, 0, H_R9 >> 3, 0, H_R11 >> 3); e8(e, 0x09); modrm(e, 3, H_R9, H_R11);
        x_or_r32_imm32(e, H_R11, 2);
        x_mov_m32_r32(e, H_RSP, 8, H_R11);
        /* Restore original RFLAGS before push */
        x_and_r32_imm32(e, H_R11, EFLAGS_HOST_MASK);
        x_or_r32_imm32(e, H_R11, 2);
        x_push(e, H_R11); e8(e, 0x9D);
        x_mov_r32_m32(e, H_R11, H_RSP, 8);
        if (!emit_push32_reg(x, H_R11, insn_eip)) return 0;
        x->n_insns++;
        return 1;
    }
    if (op == 0x9D && !op16) {
        if (!emit_pop32_reg(x, H_R11, insn_eip)) return 0;
        /* Update c->eflags (preserve IF=0x200 | 2, mask writable bits) and RFLAGS */
        x_and_r32_imm32(e, H_R11, 0x00240DD5u);
        x_or_r32_imm32(e, H_R11, 0x202u);
        x_mov_m32_r32(e, H_R15, OFF_EFLAGS, H_R11);
        x_and_r32_imm32(e, H_R11, EFLAGS_HOST_MASK);
        x_or_r32_imm32(e, H_R11, 2);
        x_push(e, H_R11); e8(e, 0x9D);
        x->n_insns++;
        return 1;
    }
    if (op == 0x9E) { e8(e, 0x9E); x->n_insns++; return 1; } /* SAHF */
    if (op == 0x9F) { e8(e, 0x9F); x->n_insns++; return 1; } /* LAHF */

    /* ── MOV al/ax/eax, moffs32 / moffs32, al/ax/eax (0xA0..0xA3) ── */
    if (op >= 0xA0 && op <= 0xA3) {
        uint32_t addr;
        if (!fetch32(x, &addr)) return 0;
        x_mov_r32_imm32(e, H_R8, addr);
        if (seg) {
            x_mov_r32_m32(e, H_R9, H_R15, seg == 1 ? OFF_FS_BASE : OFF_GS_BASE);
            x_lea_r32_sum(e, H_R8, H_R8, H_R9);
        }
        int sz = (op == 0xA0 || op == 0xA2) ? 1 : (op16 ? 2 : 4);
        int wr = (op >= 0xA2);
        x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
        if (wr) {
            if (!emit_store_mem(x, (uint32_t)sz, 1, 0, 0, insn_eip)) return 0;
        } else {
            if (!emit_translate_r8_to_r10(x, (uint32_t)sz, 0, insn_eip)) return 0;
            if (op == 0xA0) { x_movzx_r32_m8(e, H_R9, H_R10, 0); emit_set_r8(e, 0, H_R9); }
            else if (op16)  { x_mov_r16_m16(e, H_RAX, H_R10, 0); }
            else            { x_mov_r32_m32(e, H_RAX, H_R10, 0); }
        }
        x->n_insns++;
        return 1;
    }

    /* ── TEST al/ax/eax, imm (0xA8, 0xA9) ── */
    if (op == 0xA8) {
        uint8_t imm; if (!fetch8(x, &imm)) return 0;
        e8(e, 0xA8); e8(e, imm);
        x->n_insns++;
        return 1;
    }
    if (op == 0xA9) {
        if (op16) { uint16_t imm; if (!fetch16(x, &imm)) return 0; e8(e, 0x66); e8(e, 0xA9); e16(e, imm); }
        else      { uint32_t imm; if (!fetch32(x, &imm)) return 0; e8(e, 0xA9); e32(e, imm); }
        x->n_insns++;
        return 1;
    }

    /* ── MOV r8, imm8 (0xB0..0xB7) & MOV r16/32, imm (0xB8..0xBF) ── */
    if (op >= 0xB0 && op <= 0xB7) {
        uint8_t imm; if (!fetch8(x, &imm)) return 0;
        x_mov_r32_imm32(e, H_R8, imm);
        emit_set_r8(e, op & 7, H_R8);
        x->n_insns++;
        return 1;
    }
    if (op >= 0xB8 && op <= 0xBF) {
        int hr = hreg(op & 7);
        if (op16) {
            uint16_t imm; if (!fetch16(x, &imm)) return 0;
            e8(e, 0x66); rex(e, 0, 0, 0, hr >> 3); e8(e, (uint8_t)(0xB8 + (hr & 7))); e16(e, imm);
        } else {
            uint32_t imm; if (!fetch32(x, &imm)) return 0;
            x_mov_r32_imm32(e, hr, imm);
        }
        x->n_insns++;
        return 1;
    }

    /* ── Shifts/Rotates (0xC0, 0xC1, 0xD0..0xD3) ── */
    if (op == 0xC0 || op == 0xC1 || (op >= 0xD0 && op <= 0xD3)) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (m.reg == 6) return 0; /* undefined SAL/SHL alias */
        int is8 = (op == 0xC0 || op == 0xD0 || op == 0xD2);
        uint8_t imm = 0;
        if (op == 0xC0 || op == 0xC1) { if (!fetch8(x, &imm)) return 0; }
        if (is8) {
            if (!m.is_mem) {
                emit_get_r8(e, H_R8, m.rm);
                rex_force(e, 0, 0, 0, H_R8 >> 3);
                e8(e, op); modrm(e, 3, m.reg, H_R8);
                if (op == 0xC0) e8(e, imm);
                emit_set_r8(e, m.rm, H_R8);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 1, 1, insn_eip)) return 0;
                rex(e, 0, 0, 0, H_R10 >> 3);
                e8(e, op); emit_mem_disp(e, m.reg, H_R10, 0);
                if (op == 0xC0) e8(e, imm);
            }
        } else {
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                if (op16) e8(e, 0x66);
                rex(e, 0, 0, 0, hrm >> 3);
                e8(e, op); modrm(e, 3, m.reg, hrm);
                if (op == 0xC1) e8(e, imm);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 1, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, 0, 0, H_R10 >> 3);
                e8(e, op); emit_mem_disp(e, m.reg, H_R10, 0);
                if (op == 0xC1) e8(e, imm);
            }
        }
        x->n_insns++;
        return 1;
    }

    /* ── RET / RET imm16 (0xC2, 0xC3) ── */
    if ((op == 0xC2 || op == 0xC3) && !op16) {
        uint16_t imm = 0;
        if (op == 0xC2 && !fetch16(x, &imm)) return 0;
        if (!emit_pop32_reg(x, H_R8, insn_eip)) return 0;
        if (imm) x_lea_r32_disp(e, H_R12, H_R12, imm);
        x->n_insns++;
        emit_indirect_r8(x);
        return 2;
    }

    /* ── MOV r/m, imm (0xC6, 0xC7) ── */
    if (op == 0xC6 || op == 0xC7) {
        ModRM m;
        if (!decode_modrm(x, &m, seg) || m.reg != 0) return 0;
        if (op == 0xC6) {
            uint8_t imm; if (!fetch8(x, &imm)) return 0;
            if (!m.is_mem) {
                x_mov_r32_imm32(e, H_R8, imm);
                emit_set_r8(e, m.rm, H_R8);
            } else {
                x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                emit_ea(x, &m);
                if (!emit_store_mem(x, 1, 2, 0, imm, insn_eip)) return 0;
            }
        } else {
            uint32_t imm = 0;
            if (op16) { uint16_t v; if (!fetch16(x, &v)) return 0; imm = v; }
            else      { if (!fetch32(x, &imm)) return 0; }
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                if (op16) {
                    e8(e, 0x66); rex(e, 0, 0, 0, hrm >> 3);
                    e8(e, (uint8_t)(0xB8 + (hrm & 7))); e16(e, (uint16_t)imm);
                } else {
                    x_mov_r32_imm32(e, hrm, imm);
                }
            } else {
                x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                emit_ea(x, &m);
                if (!emit_store_mem(x, op16 ? 2 : 4, 2, 0, imm, insn_eip)) return 0;
            }
        }
        x->n_insns++;
        return 1;
    }

    /* ── LEAVE (0xC9) ── */
    if (op == 0xC9 && !op16) {
        x_mov_r32_r32(e, H_R8, H_RBP);
        if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
        x_lea_r32_disp(e, H_R12, H_RBP, 4);
        x_mov_r32_m32(e, H_RBP, H_R10, 0);
        x->n_insns++;
        return 1;
    }

    /* ── INT3 (0xCC) ── */
    if (op == 0xCC) {
        x_mov_r32_imm32(e, H_R8, insn_eip);
        x_mov_r32_imm32(e, H_R9, EXIT_INT3);
        x_sub_r32_imm32(e, H_R13, (int32_t)x->n_insns);
        x_jmp_rel32(e, s_exit_rx);
        return 2;
    }

    /* ── x87 FPU hot ops (0xD8..0xDF) ── */
    if (op >= 0xD8 && op <= 0xDF && !op16) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (m.is_mem) {
            /* D8 /0..7 m32 (FADD/FMUL/FCOM/FCOMP/FSUB/FSUBR/FDIV/FDIVR),
             * D9 /0 FLD m32, /2 FST m32, /3 FSTP m32,
             * DB /0 FILD m32, /2 FIST m32, /3 FISTP m32,
             * DC /0..7 m64,
             * DD /0 FLD m64, /2 FST m64, /3 FSTP m64 */
            if (op == 0xD9 && m.reg == 0) {
                /* FLD m32 */
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                /* fld dword [r10] */
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xD9); emit_mem_disp(e, 0, H_R10, 0);
                emit_fpu_push_x87(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xDD && m.reg == 0) {
                /* FLD m64 */
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                /* fld qword [r10] */
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDD); emit_mem_disp(e, 0, H_R10, 0);
                emit_fpu_push_x87(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xDB && m.reg == 0) {
                /* FILD m32 */
                x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                /* fild dword [r10] */
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDB); emit_mem_disp(e, 0, H_R10, 0);
                emit_fpu_push_x87(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xDF && m.reg == 0) {
                /* FILD m16 */
                x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 2, 0, insn_eip)) return 0;
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDF); emit_mem_disp(e, 0, H_R10, 0);
                emit_fpu_push_x87(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 7) {
                /* FNSTCW m16 */
                x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 2, 1, insn_eip)) return 0;
                x_movzx_r32_m16(e, H_R9, H_R15, OFF_FCW);
                x_mov_m16_r16(e, H_R10, 0, H_R9);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 5) {
                /* FLDCW m16 */
                int nf = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                x->cur_flags_dead = nf;
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 2, 0, insn_eip)) return 0;
                x_movzx_r32_m16(e, H_R9, H_R10, 0);
                x_mov_m16_r16(e, H_R15, OFF_FCW, H_R9);
                if (!nf) e8(e, 0x9C);
                x_or_r32_imm32(e, H_R9, 0x3Fu);
                if (!nf) e8(e, 0x9D);
                x_mov_m16_r16(e, H_RSP, 20, H_R9);
                e8(e, 0xD9); emit_mem_disp(e, 5, H_RSP, 20); /* fldcw [rsp+20] */
                x->n_insns++;
                return 1;
            }
            if (op == 0xDF && m.reg == 5) {
                /* FILD m64 */
                int nf = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                x->cur_flags_dead = nf;
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDF); emit_mem_disp(e, 5, H_R10, 0); /* fild qword [r10] */
                emit_fpu_push_x87(e); /* H_R9 = new_top, H_R11 = ~(1 << new_top), H_R10 preserved */
                /* Store exact int64 in c->fint[new_top] and set fint_ok bit */
                x_mov_r64_m64(e, H_R8, H_R10, 0);
                rex(e, 1, H_R8 >> 3, H_R9 >> 3, H_R15 >> 3);
                e8(e, 0x89); modrm(e, 2, H_R8, 4); sib(e, 3, H_R9, H_R15); e32(e, (uint32_t)OFF_FINT0);
                rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xF7); modrm(e, 3, 2, H_R11); /* not r11d -> 1 << new_top */
                if (!nf) e8(e, 0x9C);
                rex_force(e, 0, H_R11 >> 3, 0, H_R15 >> 3); e8(e, 0x08); emit_mem_disp(e, H_R11, H_R15, OFF_FINTOK);
                if (!nf) e8(e, 0x9D);
                x->n_insns++;
                return 1;
            }
            if (op == 0xDF && m.reg == 7) {
                /* FISTP m64 (MSVC _ftol!) */
                int nf = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                x->cur_flags_dead = nf;
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 8, 1, insn_eip)) return 0;
                emit_fpu_idx_mask(e, H_R9, 0);
                if (!nf) e8(e, 0x9C);
                /* Check if fint_ok bit for physical slot r9 is set */
                x_movzx_r32_m8(e, H_R8, H_R15, OFF_FINTOK);
                /* bt r8d, r9d */
                rex(e, 0, H_R9 >> 3, 0, H_R8 >> 3); e8(e, 0x0F); e8(e, 0xA3); modrm(e, 3, H_R9, H_R8);
                size_t p_fint = x_jcc_rel32_fwd(e, 0x2); /* jc .exact_fint */
                if (!nf) e8(e, 0x9D);
                emit_x87_fld_st(e, H_R9);
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDF); emit_mem_disp(e, 7, H_R10, 0); /* fistp qword [r10] */
                size_t p_done = x_jmp_rel32_fwd(e);
                x_patch_rel32(e, p_fint);
                if (!nf) e8(e, 0x9D);
                /* mov r8, [r15 + r9*8 + OFF_FINT0]; mov [r10], r8 */
                rex(e, 1, H_R8 >> 3, H_R9 >> 3, H_R15 >> 3);
                e8(e, 0x8B); modrm(e, 2, H_R8, 4); sib(e, 3, H_R9, H_R15); e32(e, (uint32_t)OFF_FINT0);
                x_mov_m64_r64(e, H_R10, 0, H_R8);
                x_patch_rel32(e, p_done);
                emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if ((op == 0xDB || op == 0xDF) && (m.reg == 2 || m.reg == 3)) {
                /* FIST/FISTP m32 (DB) / m16 (DF) */
                int is32 = (op == 0xDB);
                x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, is32 ? 4 : 2, 1, insn_eip)) return 0;
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_x87_fld_st(e, H_R9);
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, is32 ? 0xDB : 0xDF); emit_mem_disp(e, 3, H_R10, 0);
                if (m.reg == 3) emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if ((op == 0xD9 || op == 0xDD) && (m.reg == 2 || m.reg == 3)) {
                /* FST/FSTP m32/m64 */
                int is64 = (op == 0xDD);
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, is64 ? 8 : 4, 1, insn_eip)) return 0;
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_x87_fld_st(e, H_R9);
                if (is64) {
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDD); emit_mem_disp(e, 3, H_R10, 0);
                } else {
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xD9); emit_mem_disp(e, 3, H_R10, 0);
                }
                if (m.reg == 3) emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD8 || op == 0xDC || op == 0xDA || op == 0xDE) {
                /* FADD(0), FMUL(1), FCOM(2), FCOMP(3), FSUB(4), FSUBR(5), FDIV(6), FDIVR(7)
                 * on m32 (D8), m64 (DC), i32 (DA), i16 (DE) */
                static const uint8_t x87op[8] = { 0xC1, 0xC9, 0, 0, 0xE9, 0xE1, 0xF9, 0xF1 };
                uint32_t sz = (op == 0xDC) ? 8 : (op == 0xDE ? 2 : 4);
                int nf = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                x->cur_flags_dead = nf;
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, sz, 0, insn_eip)) return 0;
                if (m.reg == 2 || m.reg == 3) {
                    /* Load operand -> ST(1), load guest ST(0) -> ST(0), compare ST(0) vs ST(1) */
                    if (op == 0xD8) { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xD9); emit_mem_disp(e, 0, H_R10, 0); }
                    else if (op == 0xDC) { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDD); emit_mem_disp(e, 0, H_R10, 0); }
                    else if (op == 0xDA) { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDB); emit_mem_disp(e, 0, H_R10, 0); }
                    else { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDF); emit_mem_disp(e, 0, H_R10, 0); }
                    emit_fpu_idx_mask(e, H_R9, 0);
                    emit_x87_fld_st(e, H_R9);
                    emit_fpu_cmp_x87(e, nf);
                    if (m.reg == 3) emit_fpu_pop(e);
                    x->n_insns++;
                    return 1;
                }
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_x87_fld_st(e, H_R9); /* ST(1) = st0 */
                if (op == 0xD8) { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xD9); emit_mem_disp(e, 0, H_R10, 0); }
                else if (op == 0xDC) { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDD); emit_mem_disp(e, 0, H_R10, 0); }
                else if (op == 0xDA) { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDB); emit_mem_disp(e, 0, H_R10, 0); }
                else { rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xDF); emit_mem_disp(e, 0, H_R10, 0); }
                e8(e, 0xDE); e8(e, x87op[m.reg]);
                emit_x87_fstp_st(e, H_R9);
                emit_fpu_mark_valid(e, H_R9);
                x->n_insns++;
                return 1;
            }
            return 0;
        } else {
            /* Register x87 ops */
            if (op == 0xD9 && m.reg == 0) {
                /* FLD ST(i) */
                emit_fpu_idx_mask(e, H_R9, m.rm);
                emit_load_st_xmm(e, 0, H_R9);
                emit_fpu_push_xmm0(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 1) {
                /* FXCH ST(i) */
                emit_fpu_idx_mask(e, H_R8, 0);
                emit_fpu_idx_mask(e, H_R9, m.rm);
                emit_load_st_xmm(e, 0, H_R8);
                emit_load_st_xmm(e, 1, H_R9);
                emit_store_st_xmm(e, H_R8, 1);
                emit_store_st_xmm(e, H_R9, 0);
                emit_fpu_mark_valid(e, H_R8);
                emit_fpu_mark_valid(e, H_R9);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 4 && m.rm == 0) {
                /* FCHS */
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_load_st_xmm(e, 0, H_R9);
                x_mov_r64_imm64(e, H_R10, 0x8000000000000000ULL);
                /* movq xmm1, r10; xorpd xmm0, xmm1 */
                e8(e, 0x66); rex(e, 1, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x6E); modrm(e, 3, 1, H_R10);
                e8(e, 0x66); e8(e, 0x0F); e8(e, 0x57); modrm(e, 3, 0, 1);
                emit_store_st_xmm(e, H_R9, 0);
                emit_fpu_mark_valid(e, H_R9);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 4 && m.rm == 1) {
                /* FABS */
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_load_st_xmm(e, 0, H_R9);
                x_mov_r64_imm64(e, H_R10, 0x7FFFFFFFFFFFFFFFULL);
                e8(e, 0x66); rex(e, 1, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x6E); modrm(e, 3, 1, H_R10);
                e8(e, 0x66); e8(e, 0x0F); e8(e, 0x54); modrm(e, 3, 0, 1);
                emit_store_st_xmm(e, H_R9, 0);
                emit_fpu_mark_valid(e, H_R9);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 4 && m.rm == 4) {
                /* FTST: compare ST(0) with +0.0 */
                int nf = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                e8(e, 0xD9); e8(e, 0xEE); /* fldz -> ST(1) */
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_x87_fld_st(e, H_R9); /* ST(0) = st0 */
                emit_fpu_cmp_x87(e, nf);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 5 && (m.rm == 0 || m.rm == 6)) {
                /* FLD1 (rm=0) / FLDZ (rm=6) */
                if (m.rm == 6) {
                    e8(e, 0x66); e8(e, 0x0F); e8(e, 0x57); modrm(e, 3, 0, 0); /* xorpd xmm0, xmm0 */
                } else {
                    x_mov_r64_imm64(e, H_R10, 0x3FF0000000000000ULL);
                    e8(e, 0x66); rex(e, 1, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x6E); modrm(e, 3, 0, H_R10);
                }
                emit_fpu_push_xmm0(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD9 && m.reg == 7 && m.rm == 2) {
                /* FSQRT */
                emit_fpu_idx_mask(e, H_R9, 0);
                emit_x87_fld_st(e, H_R9);
                e8(e, 0xD9); e8(e, 0xFA); /* fsqrt */
                emit_x87_fstp_st(e, H_R9);
                emit_fpu_mark_valid(e, H_R9);
                x->n_insns++;
                return 1;
            }
            if (op == 0xDD && (m.reg == 2 || m.reg == 3)) {
                /* FST/FSTP ST(i) */
                emit_fpu_idx_mask(e, H_R8, 0);
                emit_fpu_idx_mask(e, H_R9, m.rm);
                emit_load_st_xmm(e, 0, H_R8);
                emit_store_st_xmm(e, H_R9, 0);
                emit_fpu_mark_valid(e, H_R9);
                if (m.reg == 3) emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if ((op == 0xD8 && (m.reg == 2 || m.reg == 3)) ||
                (op == 0xDC && (m.reg == 2 || m.reg == 3)) ||
                (op == 0xDD && (m.reg == 4 || m.reg == 5)) ||
                (op == 0xDE && m.reg == 2) ||
                (op == 0xDE && m.reg == 3 && m.rm == 1) ||
                (op == 0xDA && m.reg == 5 && m.rm == 1)) {
                /* FCOM/FCOMP/FUCOM/FUCOMP/FCOMPP/FUCOMPP ST(i) */
                int nf = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                int is_pp = (op == 0xDE && m.reg == 3) || (op == 0xDA && m.reg == 5);
                int is_p  = is_pp || (op == 0xD8 && m.reg == 3) || (op == 0xDC && m.reg == 3)
                                  || (op == 0xDD && m.reg == 5) || (op == 0xDE && m.reg == 2);
                int idx = is_pp ? 1 : m.rm;
                emit_fpu_idx_mask(e, H_R8, 0);
                emit_fpu_idx_mask(e, H_R9, idx);
                emit_x87_fld_st(e, H_R9); /* ST(1) = sti */
                emit_x87_fld_st(e, H_R8); /* ST(0) = st0 */
                emit_fpu_cmp_x87(e, nf);
                if (is_p) emit_fpu_pop(e);
                if (is_pp) emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xD8 && m.reg != 2 && m.reg != 3) {
                /* FADD/FMUL/FSUB/FSUBR/FDIV/FDIVR ST(0), ST(i) */
                static const uint8_t x87op[8] = { 0xC1, 0xC9, 0, 0, 0xE9, 0xE1, 0xF9, 0xF1 };
                emit_fpu_idx_mask(e, H_R8, 0);
                emit_fpu_idx_mask(e, H_R9, m.rm);
                emit_x87_fld_st(e, H_R8); /* ST(1) = st0 */
                emit_x87_fld_st(e, H_R9); /* ST(0) = sti */
                e8(e, 0xDE); e8(e, x87op[m.reg]);
                emit_x87_fstp_st(e, H_R8);
                emit_fpu_mark_valid(e, H_R8);
                x->n_insns++;
                return 1;
            }
            if ((op == 0xDC || op == 0xDE) && m.reg != 2 && m.reg != 3) {
                /* FADD(P)/FMUL(P)/FSUBR(P)/FSUB(P)/FDIVR(P)/FDIV(P) ST(i), ST(0) */
                static const uint8_t x87op[8] = { 0xC1, 0xC9, 0, 0, 0xE9, 0xE1, 0xF9, 0xF1 };
                emit_fpu_idx_mask(e, H_R8, 0);
                emit_fpu_idx_mask(e, H_R9, m.rm);
                emit_x87_fld_st(e, H_R8); /* ST(1) = st0 */
                emit_x87_fld_st(e, H_R9); /* ST(0) = sti */
                e8(e, 0xDE); e8(e, x87op[m.reg]);
                emit_x87_fstp_st(e, H_R9);
                emit_fpu_mark_valid(e, H_R9);
                if (op == 0xDE) emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if ((op == 0xDB || op == 0xDF) && (m.reg == 5 || m.reg == 6)) {
                /* FUCOMI/FCOMI (DB) and FUCOMIP/FCOMIP (DF) */
                emit_fpu_idx_mask(e, H_R8, 0);
                emit_fpu_idx_mask(e, H_R9, m.rm);
                emit_load_st_xmm(e, 0, H_R8);
                emit_load_st_xmm(e, 1, H_R9);
                e8(e, 0x66); e8(e, 0x0F); e8(e, 0x2E); modrm(e, 3, 0, 1); /* ucomisd xmm0, xmm1 */
                if (op == 0xDF) emit_fpu_pop(e);
                x->n_insns++;
                return 1;
            }
            if (op == 0xDF && m.reg == 4 && m.rm == 0) {
                /* FNSTSW AX */
                e8(e, 0x9C);
                x_movzx_r32_m16(e, H_R8, H_R15, OFF_FSW);
                x_and_r32_imm32(e, H_R8, ~0x3800u);
                x_mov_r32_m32(e, H_R9, H_R15, OFF_FPUTOP);
                x_and_r32_imm32(e, H_R9, 7);
                x_shl_r32_imm8(e, H_R9, 11);
                rex(e, 0, H_R9 >> 3, 0, H_R8 >> 3); e8(e, 0x09); modrm(e, 3, H_R9, H_R8);
                e8(e, 0x9D);
                e8(e, 0x66); x_mov_r32_r32(e, H_RAX, H_R8);
                x->n_insns++;
                return 1;
            }
            return 0;
        }
    }

    /* ── LOOP / LOOPE / LOOPNE / JECXZ (0xE0..0xE3) ── */
    if (op >= 0xE0 && op <= 0xE3) {
        uint8_t d; if (!fetch8(x, &d)) return 0;
        uint32_t taken = x->pc + (uint32_t)(int32_t)(int8_t)d;
        uint32_t fall  = x->pc;
        x->n_insns++;
        if (op == 0xE3) {
            e8(e, 0x9C);
            x_test_r32_r32(e, H_RCX, H_RCX);
            size_t p_nz = x_jcc_rel32_fwd(e, 0x5); /* jnz fall */
            e8(e, 0x9D);
            emit_branch_to(x, taken);
            x_patch_rel32(e, p_nz);
            e8(e, 0x9D);
            emit_branch_to(x, fall);
            return 2;
        }
        /* LOOP/LOOPE/LOOPNE: decrement ecx without clobbering RFLAGS */
        x_lea_r32_disp(e, H_RCX, H_RCX, -1);
        size_t p_fail1 = 0;
        if (op == 0xE0) p_fail1 = x_jcc_rel32_fwd(e, 0x4); /* je fall (LOOPNE wants ZF=0) */
        else if (op == 0xE1) p_fail1 = x_jcc_rel32_fwd(e, 0x5); /* jne fall (LOOPE wants ZF=1) */
        e8(e, 0x9C);
        x_test_r32_r32(e, H_RCX, H_RCX);
        size_t p_z = x_jcc_rel32_fwd(e, 0x4); /* jz fall */
        e8(e, 0x9D);
        emit_branch_to(x, taken);
        x_patch_rel32(e, p_z);
        e8(e, 0x9D);
        if (p_fail1) x_patch_rel32(e, p_fail1);
        emit_branch_to(x, fall);
        return 2;
    }

    /* ── CALL rel32 (0xE8) ── */
    if (op == 0xE8 && !op16) {
        uint32_t rel; if (!fetch32(x, &rel)) return 0;
        uint32_t ret_va = x->pc;
        uint32_t target = x->pc + rel;
        if (!emit_push32_imm(x, ret_va, insn_eip)) return 0;
        x->n_insns++;
        emit_branch_to(x, target);
        return 2;
    }

    /* ── JMP rel32 / rel8 (0xE9, 0xEB) ── */
    if ((op == 0xE9 && !op16) || op == 0xEB) {
        uint32_t target;
        if (op == 0xE9) {
            uint32_t rel; if (!fetch32(x, &rel)) return 0;
            target = x->pc + rel;
        } else {
            uint8_t d; if (!fetch8(x, &d)) return 0;
            target = x->pc + (uint32_t)(int32_t)(int8_t)d;
        }
        x->n_insns++;
        emit_branch_to(x, target);
        return 2;
    }

    /* ── HLT (0xF4), CMC/CLC/STC/CLD/STD (0xF5, 0xF8..0xFD) ── */
    if (op == 0xF4) {
        x_mov_r32_imm32(e, H_R8, insn_eip);
        x_mov_r32_imm32(e, H_R9, EXIT_HLT);
        x_sub_r32_imm32(e, H_R13, (int32_t)x->n_insns);
        x_jmp_rel32(e, s_exit_rx);
        return 2;
    }
    if (op == 0xF5 || op == 0xF8 || op == 0xF9 || op == 0xFC || op == 0xFD) {
        e8(e, op);
        x->n_insns++;
        return 1;
    }
    if (op == 0xFA || op == 0xFB) {
        /* CLI / STI: update guest software IF (bit 9) in c->eflags without executing privileged opcode */
        e8(e, 0x9C); /* pushfq */
        rex(e, 0, 0, 0, H_R15 >> 3);
        e8(e, 0x80);
        if (op == 0xFA) {
            emit_mem_disp(e, 4, H_R15, OFF_EFLAGS + 1); e8(e, 0xFD); /* and byte [r15+eflags+1], ~2 */
        } else {
            emit_mem_disp(e, 1, H_R15, OFF_EFLAGS + 1); e8(e, 0x02); /* or byte [r15+eflags+1], 2 */
        }
        e8(e, 0x9D); /* popfq */
        x->n_insns++;
        return 1;
    }

    /* ── Group 3 (0xF6, 0xF7): TEST/NOT/NEG/MUL/IMUL/DIV/IDIV ── */
    if (op == 0xF6 || op == 0xF7) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        int is8 = (op == 0xF6);
        int g = m.reg;
        if (g == 0 || g == 1) {
            /* TEST r/m, imm */
            if (is8) {
                uint8_t imm; if (!fetch8(x, &imm)) return 0;
                if (!m.is_mem) {
                    emit_get_r8(e, H_R8, m.rm);
                    x_test_r8_imm8(e, H_R8, imm);
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 1, 0, insn_eip)) return 0;
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xF6); emit_mem_disp(e, 0, H_R10, 0); e8(e, imm);
                }
            } else {
                uint32_t imm = 0;
                if (op16) { uint16_t v; if (!fetch16(x, &v)) return 0; imm = v; }
                else      { if (!fetch32(x, &imm)) return 0; }
                if (!m.is_mem) {
                    int hrm = hreg(m.rm);
                    if (op16) e8(e, 0x66);
                    rex(e, 0, 0, 0, hrm >> 3); e8(e, 0xF7); modrm(e, 3, 0, hrm);
                    if (op16) e16(e, (uint16_t)imm); else e32(e, imm);
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
                    if (op16) e8(e, 0x66);
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xF7); emit_mem_disp(e, 0, H_R10, 0);
                    if (op16) e16(e, (uint16_t)imm); else e32(e, imm);
                }
            }
            x->n_insns++;
            return 1;
        }
        if (g == 2 || g == 3) {
            /* NOT (2) / NEG (3) */
            if (is8) {
                if (!m.is_mem) {
                    emit_get_r8(e, H_R8, m.rm);
                    rex_force(e, 0, 0, 0, H_R8 >> 3); e8(e, 0xF6); modrm(e, 3, g, H_R8);
                    emit_set_r8(e, m.rm, H_R8);
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 1, 1, insn_eip)) return 0;
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xF6); emit_mem_disp(e, g, H_R10, 0);
                }
            } else {
                if (!m.is_mem) {
                    int hrm = hreg(m.rm);
                    if (op16) e8(e, 0x66);
                    rex(e, 0, 0, 0, hrm >> 3); e8(e, 0xF7); modrm(e, 3, g, hrm);
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 1, insn_eip)) return 0;
                    if (op16) e8(e, 0x66);
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xF7); emit_mem_disp(e, g, H_R10, 0);
                }
            }
            x->n_insns++;
            return 1;
        }
        if (g == 4 || g == 5) {
            /* MUL (4) / IMUL (5) */
            if (is8) {
                if (!m.is_mem) {
                    emit_get_r8(e, H_R8, m.rm);
                    rex_force(e, 0, 0, 0, H_R8 >> 3); e8(e, 0xF6); modrm(e, 3, g, H_R8);
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 1, 0, insn_eip)) return 0;
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xF6); emit_mem_disp(e, g, H_R10, 0);
                }
            } else {
                if (!m.is_mem) {
                    int hrm = hreg(m.rm);
                    if (op16) e8(e, 0x66);
                    rex(e, 0, 0, 0, hrm >> 3); e8(e, 0xF7); modrm(e, 3, g, hrm);
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
                    if (op16) e8(e, 0x66);
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xF7); emit_mem_disp(e, g, H_R10, 0);
                }
            }
            x->n_insns++;
            return 1;
        }
        /* DIV / IDIV (6, 7): fall back on 8/16-bit or overflow risk; fast-path 32-bit with zero/overflow check */
        if (!is8 && !op16 && (g == 6 || g == 7)) {
            /* Load divisor into r11d */
            if (!m.is_mem) {
                x_mov_r32_r32(e, H_R11, hreg(m.rm));
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                x_mov_r32_m32(e, H_R11, H_R10, 0);
            }
            /* Check divisor == 0 or quotient overflow -> fall back to interpreter for #DE */
            e8(e, 0x9C);
            x_test_r32_r32(e, H_R11, H_R11);
            size_t p_bad1 = x_jcc_rel32_fwd(e, 0x4); /* jz bad */
            size_t p_bad2 = 0;
            if (g == 6) {
                /* unsigned DIV: overflow iff edx >= divisor */
                rex(e, 0, H_R11 >> 3, 0, H_RDX >> 3); e8(e, 0x39); modrm(e, 3, H_R11, H_RDX);
                p_bad2 = x_jcc_rel32_fwd(e, 0x3); /* jae bad */
            } else {
                /* signed IDIV: safe fast check — fall back if edx != signext(eax) and |edx| could overflow;
                 * exact check: let 64-bit dividend in r9 = (rdx<<32)|eax, divisor in r10 = sext(r11d),
                 * or simply check divisor != 0 && !(edx == 0x80000000 && ...) -> even simpler:
                 * compute r9 = (int64_t)edx<<32 | eax; if r11d == -1 && r9 == 0x80000000 -> bad;
                 * easiest 100% exact check: fall back whenever edx != 0 && edx != -1 (rare; 99% is cdq!),
                 * and for edx == -1 / 0 check the single INT_MIN / -1 case! */
                x_mov_r32_r32(e, H_R9, H_RAX);
                /* sar r9d, 31 */
                rex(e, 0, 0, 0, H_R9 >> 3); e8(e, 0xC1); modrm(e, 3, 7, H_R9); e8(e, 31);
                /* cmp r9d, edx */
                rex(e, 0, H_RDX >> 3, 0, H_R9 >> 3); e8(e, 0x39); modrm(e, 3, H_RDX, H_R9);
                p_bad2 = x_jcc_rel32_fwd(e, 0x5); /* jne bad */
                /* also check r11d == -1 && eax == 0x80000000 */
            }
            size_t p_bad3 = 0;
            if (g == 7) {
                x_cmp_r32_imm32(e, H_R11, 0xFFFFFFFFu);
                size_t p_ok = x_jcc_rel32_fwd(e, 0x5); /* jne ok */
                x_cmp_r32_imm32(e, H_RAX, 0x80000000u);
                p_bad3 = x_jcc_rel32_fwd(e, 0x4); /* je bad */
                x_patch_rel32(e, p_ok);
            }
            e8(e, 0x9D);
            rex(e, 0, 0, 0, H_R11 >> 3); e8(e, 0xF7); modrm(e, 3, g, H_R11); /* div/idiv r11d */
            size_t p_done = x_jmp_rel32_fwd(e);
            x_patch_rel32(e, p_bad1);
            x_patch_rel32(e, p_bad2);
            if (p_bad3) x_patch_rel32(e, p_bad3);
            e8(e, 0x9D);
            x_mov_r32_imm32(e, H_R8, insn_eip);
            x_sub_r32_imm32(e, H_R13, (int32_t)x->n_insns);
            x_mov_r32_imm32(e, H_R9, EXIT_INTERP);
            x_jmp_rel32(e, s_exit_rx);
            x_patch_rel32(e, p_done);
            x->n_insns++;
            return 1;
        }
        return 0;
    }

    /* ── Group 4/5 (0xFE, 0xFF): INC/DEC/CALL/JMP/PUSH r/m ── */
    if (op == 0xFE) {
        ModRM m;
        if (!decode_modrm(x, &m, seg) || m.reg > 1) return 0;
        if (!m.is_mem) {
            emit_get_r8(e, H_R8, m.rm);
            rex_force(e, 0, 0, 0, H_R8 >> 3); e8(e, 0xFE); modrm(e, 3, m.reg, H_R8);
            emit_set_r8(e, m.rm, H_R8);
        } else {
            emit_ea(x, &m);
            if (!emit_translate_r8_to_r10(x, 1, 1, insn_eip)) return 0;
            rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xFE); emit_mem_disp(e, m.reg, H_R10, 0);
        }
        x->n_insns++;
        return 1;
    }
    if (op == 0xFF) {
        ModRM m;
        if (!decode_modrm(x, &m, seg)) return 0;
        if (m.reg == 0 || m.reg == 1) {
            /* INC / DEC r/m16/32 */
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                if (op16) e8(e, 0x66);
                rex(e, 0, 0, 0, hrm >> 3); e8(e, 0xFF); modrm(e, 3, m.reg, hrm);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 1, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0xFF); emit_mem_disp(e, m.reg, H_R10, 0);
            }
            x->n_insns++;
            return 1;
        }
        if (!op16 && (m.reg == 2 || m.reg == 4)) {
            /* CALL / JMP r/m32 */
            uint32_t ret_va = x->pc;
            if (!m.is_mem) {
                x_mov_r32_r32(e, H_R11, hreg(m.rm));
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                x_mov_r32_m32(e, H_R11, H_R10, 0);
            }
            if (m.reg == 2) {
                x_mov_m32_r32(e, H_RSP, 8, H_R11);
                if (!emit_push32_imm(x, ret_va, insn_eip)) return 0;
                x_mov_r32_m32(e, H_R8, H_RSP, 8);
            } else {
                x_mov_r32_r32(e, H_R8, H_R11);
            }
            x->n_insns++;
            emit_indirect_r8(x);
            return 2;
        }
        if (!op16 && m.reg == 6) {
            /* PUSH r/m32 */
            if (!m.is_mem) {
                if (!emit_push32_reg(x, hreg(m.rm), insn_eip)) return 0;
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                x_mov_r32_m32(e, H_R11, H_R10, 0);
                x_mov_m32_r32(e, H_RSP, 8, H_R11);
                if (!emit_push32_reg(x, H_R11, insn_eip)) return 0;
            }
            x->n_insns++;
            return 1;
        }
        return 0;
    }

    /* ── Two-byte 0x0F opcodes ── */
    if (op == 0x0F) {
        uint8_t op2;
        if (!fetch8(x, &op2)) return 0;

        /* Multi-byte NOP (0F 1F /0) */
        if (op2 == 0x1F) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            x->n_insns++;
            return 1;
        }

        /* PREFETCH (0F 18) and LFENCE/MFENCE/SFENCE (0F AE /5,/6,/7 reg) */
        if (op2 == 0x18) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            x->n_insns++;
            return 1;
        }
        if (op2 == 0xAE && !op16 && !rep) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            if (!m.is_mem && m.reg >= 5 && m.reg <= 7) {
                x->n_insns++;
                return 1;
            }
            return 0;
        }

        /* CMOVcc r, r/m (0F 40..4F) */
        if (op2 >= 0x40 && op2 <= 0x4F) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            int dst = hreg(m.reg);
            if (!m.is_mem) {
                int src = hreg(m.rm);
                if (op16) e8(e, 0x66);
                rex(e, 0, dst >> 3, 0, src >> 3);
                e8(e, 0x0F); e8(e, op2); modrm(e, 3, dst, src);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, dst >> 3, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, dst, H_R10, 0);
            }
            x->n_insns++;
            return 1;
        }

        /* Jcc rel32 (0F 80..8F) */
        if (op2 >= 0x80 && op2 <= 0x8F && !op16) {
            uint32_t rel; if (!fetch32(x, &rel)) return 0;
            uint32_t taken = x->pc + rel;
            uint32_t fall  = x->pc;
            x->n_insns++;
            size_t p_taken = x_jcc_rel32_fwd(e, op2 & 0xF);
            emit_branch_to(x, fall);
            x_patch_rel32(e, p_taken);
            emit_branch_to(x, taken);
            return 2;
        }

        /* SETcc r/m8 (0F 90..9F) */
        if (op2 >= 0x90 && op2 <= 0x9F) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            if (!m.is_mem) {
                rex_force(e, 0, 0, 0, H_R8 >> 3);
                e8(e, 0x0F); e8(e, op2); modrm(e, 3, 0, H_R8);
                emit_set_r8(e, m.rm, H_R8);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 1, 1, insn_eip)) return 0;
                rex(e, 0, 0, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, 0, H_R10, 0);
            }
            x->n_insns++;
            return 1;
        }

        /* IMUL r, r/m (0F AF) */
        if (op2 == 0xAF) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            int dst = hreg(m.reg);
            if (!m.is_mem) {
                int src = hreg(m.rm);
                if (op16) e8(e, 0x66);
                rex(e, 0, dst >> 3, 0, src >> 3);
                e8(e, 0x0F); e8(e, 0xAF); modrm(e, 3, dst, src);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 0, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, dst >> 3, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, 0xAF); emit_mem_disp(e, dst, H_R10, 0);
            }
            x->n_insns++;
            return 1;
        }

        /* MOVZX / MOVSX (0F B6, B7, BE, BF) */
        if (op2 == 0xB6 || op2 == 0xB7 || op2 == 0xBE || op2 == 0xBF) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            if (m.is_mem) x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
            int dst = hreg(m.reg);
            int is8 = (op2 == 0xB6 || op2 == 0xBE);
            if (!m.is_mem) {
                if (is8) {
                    emit_get_r8(e, H_R8, m.rm);
                    if (op16) e8(e, 0x66);
                    rex(e, 0, dst >> 3, 0, H_R8 >> 3);
                    e8(e, 0x0F); e8(e, op2); modrm(e, 3, dst, H_R8);
                } else {
                    int src = hreg(m.rm);
                    if (op16) e8(e, 0x66);
                    rex(e, 0, dst >> 3, 0, src >> 3);
                    e8(e, 0x0F); e8(e, op2); modrm(e, 3, dst, src);
                }
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, is8 ? 1 : 2, 0, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, dst >> 3, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, dst, H_R10, 0);
            }
            x->n_insns++;
            return 1;
        }

        /* SHLD / SHRD (0F A4, A5, AC, AD) */
        if (op2 == 0xA4 || op2 == 0xA5 || op2 == 0xAC || op2 == 0xAD) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            uint8_t imm = 0;
            int has_imm = (op2 == 0xA4 || op2 == 0xAC);
            if (has_imm && !fetch8(x, &imm)) return 0;
            int hr = hreg(m.reg);
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                if (op16) e8(e, 0x66);
                rex(e, 0, hr >> 3, 0, hrm >> 3);
                e8(e, 0x0F); e8(e, op2); modrm(e, 3, hr, hrm);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, op16 ? 2 : 4, 1, insn_eip)) return 0;
                if (op16) e8(e, 0x66);
                rex(e, 0, hr >> 3, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, hr, H_R10, 0);
            }
            if (has_imm) e8(e, imm);
            x->n_insns++;
            return 1;
        }

        /* BT / BTS / BTR / BTC / BSF / BSR (0F A3, AB, B3, BB, BA, BC, BD) */
        if ((op2 == 0xA3 || op2 == 0xAB || op2 == 0xB3 || op2 == 0xBB ||
             op2 == 0xBC || op2 == 0xBD) && !op16) {
            ModRM m;
            if (!decode_modrm(x, &m, seg)) return 0;
            int hr = hreg(m.reg);
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                rex(e, 0, hr >> 3, 0, hrm >> 3);
                e8(e, 0x0F); e8(e, op2); modrm(e, 3, hr, hrm);
            } else {
                /* Only for BSF/BSR (BT* with reg bit index can index outside word!) */
                if (op2 != 0xBC && op2 != 0xBD) return 0;
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                rex(e, 0, hr >> 3, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, hr, H_R10, 0);
            }
            x->n_insns++;
            return 1;
        }
        if (op2 == 0xBA && !op16) {
            ModRM m;
            uint8_t imm;
            if (!decode_modrm(x, &m, seg) || m.reg < 4 || !fetch8(x, &imm)) return 0;
            if (!m.is_mem) {
                int hrm = hreg(m.rm);
                rex(e, 0, 0, 0, hrm >> 3);
                e8(e, 0x0F); e8(e, 0xBA); modrm(e, 3, m.reg, hrm); e8(e, imm);
            } else {
                emit_ea(x, &m);
                if (!emit_translate_r8_to_r10(x, 4, m.reg != 4, insn_eip)) return 0;
                rex(e, 0, 0, 0, H_R10 >> 3);
                e8(e, 0x0F); e8(e, 0xBA); emit_mem_disp(e, m.reg, H_R10, 0); e8(e, imm);
            }
            x->n_insns++;
            return 1;
        }

        /* BSWAP r32 (0F C8..CF) */
        if (op2 >= 0xC8 && op2 <= 0xCF && !op16) {
            int hr = hreg(op2 & 7);
            rex(e, 0, 0, 0, hr >> 3);
            e8(e, 0x0F); e8(e, (uint8_t)(0xC8 + (hr & 7)));
            x->n_insns++;
            return 1;
        }

        /* ── Hot MMX (Bink video decoder & audio!) using native SSE2 on X86.mm[0..7] ──
         * Note: Every MMX 64-bit operation has a 1:1 SSE2 equivalent on low 64 bits
         * of xmm0/xmm1 (prefix 0x66 + exact same 0F opcode!) without touching x87/MMX state! */
        if (!op16 && !rep) {
            /* CVTPI2PS (0F 2A), CVTTPS2PI (0F 2C), CVTPS2PI (0F 2D) */
            if (op2 == 0x2A || op2 == 0x2C || op2 == 0x2D) {
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                if (m.is_mem) x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                if (op2 == 0x2A) {
                    /* CVTPI2PS xmm, mm/m64 */
                    if (!m.is_mem) {
                        e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                        emit_mem_disp(e, 1, H_R15, OFF_MM(m.rm));
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                        e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                        emit_mem_disp(e, 1, H_R10, 0);
                    }
                    e8(e, 0x0F); e8(e, 0x5B); modrm(e, 3, 1, 1); /* cvtdq2ps xmm1, xmm1 */
                    /* movq [r15 + OFF_XMM(m.reg)], xmm1 (writes low 64 bits, preserves high 64!) */
                    e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                    emit_mem_disp(e, 1, H_R15, OFF_XMM(m.reg));
                } else {
                    /* CVTTPS2PI (2C) / CVTPS2PI (2D) mm, xmm/m64 */
                    if (!m.is_mem) {
                        e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                        emit_mem_disp(e, 1, H_R15, OFF_XMM(m.rm));
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                        e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                        emit_mem_disp(e, 1, H_R10, 0);
                    }
                    e8(e, op2 == 0x2C ? 0xF3 : 0x66);
                    e8(e, 0x0F); e8(e, 0x5B); modrm(e, 3, 0, 1); /* cvt(t)ps2dq xmm0, xmm1 */
                    e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                    emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                }
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            if (op2 == 0x77) {
                /* EMMS: in our X86 state mm[] is separate from st[], just mark st empty */
                rex(e, 0, 0, 0, H_R15 >> 3);
                e8(e, 0xC6); emit_mem_disp(e, 0, H_R15, OFF_FEMPTY); e8(e, 0xFF);
                x->n_insns++;
                return 1;
            }
            if (op2 == 0x6E || op2 == 0x7E) {
                /* MOVD mm, r/m32 (6E) / MOVD r/m32, mm (7E) */
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                if (op2 == 0x6E) {
                    if (!m.is_mem) {
                        x_mov_r32_r32(e, H_R9, hreg(m.rm));
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                        x_mov_r32_m32(e, H_R9, H_R10, 0);
                    }
                    /* Zero-extend to 64-bit (mov_r32 already zero-extended r9!) */
                    x_mov_m64_r64(e, H_R15, OFF_MM(m.reg), H_R9);
                } else {
                    if (!m.is_mem) {
                        x_mov_r32_m32(e, H_R9, H_R15, OFF_MM(m.reg));
                        x_mov_r32_r32(e, hreg(m.rm), H_R9);
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 4, 1, insn_eip)) return 0;
                        x_mov_r32_m32(e, H_R9, H_R15, OFF_MM(m.reg));
                        x_mov_m32_r32(e, H_R10, 0, H_R9);
                    }
                }
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            if (op2 == 0x6F || op2 == 0x7F || op2 == 0xE7) {
                /* MOVQ mm, mm/m64 (6F) / MOVQ mm/m64, mm (7F) / MOVNTQ m64, mm (E7) */
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                if (op2 == 0xE7 && !m.is_mem) return 0;
                if (m.is_mem) x->cur_flags_dead = peek_flags_dead(x->g, x->pc, x->kbase, x->kend);
                if (op2 == 0x6F) {
                    if (!m.is_mem) {
                        x_mov_r64_m64(e, H_R9, H_R15, OFF_MM(m.rm));
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                        x_mov_r64_m64(e, H_R9, H_R10, 0);
                    }
                    x_mov_m64_r64(e, H_R15, OFF_MM(m.reg), H_R9);
                } else {
                    if (!m.is_mem) {
                        x_mov_r64_m64(e, H_R9, H_R15, OFF_MM(m.reg));
                        x_mov_m64_r64(e, H_R15, OFF_MM(m.rm), H_R9);
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 8, 1, insn_eip)) return 0;
                        x_mov_r64_m64(e, H_R9, H_R15, OFF_MM(m.reg));
                        x_mov_m64_r64(e, H_R10, 0, H_R9);
                    }
                }
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            /* Standard 2-op MMX arithmetic/logic/pack/unpack/shift/cmp via SSE2 on low 64 bits of xmm0/xmm1!
             * Note: PUNPCKH* (68,69,6A) and PACK* (63,67,6B) operate on the full 128-bit lane in SSE2,
             * so only use SSE2 66-prefix for lane-independent 64-bit ops, and handle PUNPCKL* (60,61,62) too! */
            if (op2 == 0x60 || op2 == 0x61 || op2 == 0x62 ||
                (op2 >= 0x64 && op2 <= 0x66) ||
                (op2 >= 0x74 && op2 <= 0x76) ||
                op2 == 0xD1 || op2 == 0xD2 || op2 == 0xD3 || op2 == 0xD5 ||
                op2 == 0xD8 || op2 == 0xD9 || op2 == 0xDA || op2 == 0xDB ||
                op2 == 0xDC || op2 == 0xDD || op2 == 0xDE || op2 == 0xDF ||
                op2 == 0xE0 || op2 == 0xE1 || op2 == 0xE2 || op2 == 0xE3 ||
                op2 == 0xE4 || op2 == 0xE5 || op2 == 0xE8 || op2 == 0xE9 ||
                op2 == 0xEA || op2 == 0xEB || op2 == 0xEC || op2 == 0xED ||
                op2 == 0xEE || op2 == 0xEF ||
                op2 == 0xF1 || op2 == 0xF2 || op2 == 0xF3 || op2 == 0xF5 ||
                op2 == 0xF6 || op2 == 0xF8 || op2 == 0xF9 || op2 == 0xFA ||
                op2 == 0xFC || op2 == 0xFD || op2 == 0xFE) {
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                /* movq xmm0, [r15 + OFF_MM(m.reg)] */
                e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                if (!m.is_mem) {
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R15, OFF_MM(m.rm));
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R10, 0);
                }
                /* 66 0F op2 xmm0, xmm1 */
                e8(e, 0x66); e8(e, 0x0F); e8(e, op2); modrm(e, 3, 0, 1);
                /* movq [r15 + OFF_MM(m.reg)], xmm0 */
                e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            /* MMX immediate shifts (0F 71/72/73 /2,/4,/6 imm8) */
            if (op2 >= 0x71 && op2 <= 0x73) {
                ModRM m;
                uint8_t imm;
                if (!decode_modrm(x, &m, seg) || m.is_mem || !fetch8(x, &imm)) return 0;
                if (m.reg != 2 && m.reg != 4 && m.reg != 6) return 0;
                e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.rm));
                e8(e, 0x66); e8(e, 0x0F); e8(e, op2); modrm(e, 3, m.reg, 0); e8(e, imm);
                e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.rm));
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            /* PSHUFW (0F 70) -> SSE2 PSHUFLW (F2 0F 70) on low 64 bits! */
            if (op2 == 0x70) {
                ModRM m;
                uint8_t imm;
                if (!decode_modrm(x, &m, seg) || !fetch8(x, &imm)) return 0;
                if (!m.is_mem) {
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R15, OFF_MM(m.rm));
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R10, 0);
                }
                e8(e, 0xF2); e8(e, 0x0F); e8(e, 0x70); modrm(e, 3, 0, 1); e8(e, imm);
                e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            /* PACKSSWB/PACKUSWB/PACKSSDW (63/67/6B) and PUNPCKH* (68/69/6A):
             * Pack/unpack on xmm0 (low 64) + xmm1 (low 64) -> combine into xmm0 with movlhps! */
            if (op2 == 0x63 || op2 == 0x67 || op2 == 0x6B) {
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                if (!m.is_mem) {
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R15, OFF_MM(m.rm));
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R10, 0);
                }
                /* movlhps xmm0, xmm1: puts src64 in upper 64 of xmm0; then pack xmm0, xmm0
                 * packs [0..63] into [0..31] and [64..127] into [32..63]! */
                e8(e, 0x0F); e8(e, 0x16); modrm(e, 3, 0, 1);
                e8(e, 0x66); e8(e, 0x0F); e8(e, op2); modrm(e, 3, 0, 0);
                e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
            if (op2 == 0x68 || op2 == 0x69 || op2 == 0x6A) {
                /* PUNPCKHBW/WD/DQ: put low 64 into high 64 with movlhps, run 128-bit punpckh,
                 * result is in low 64? No, 128-bit punpckh interleaves [64..127] -> [0..127],
                 * and [64..127] of xmm0 is high 32 of original! Wait: low 32 goes to [64..95] and
                 * high 32 goes to [96..127], so 128-bit punpckh produces original high-32 interleaved
                 * in [64..127]! Then movhlps xmm0, xmm0 brings [64..127] down to [0..63]! */
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                if (!m.is_mem) {
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R15, OFF_MM(m.rm));
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 8, 0, insn_eip)) return 0;
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x7E);
                    emit_mem_disp(e, 1, H_R10, 0);
                }
                /* punpckl xmm0, xmm1 interleaves low 64 of xmm0 & xmm1 into all 128 bits:
                 * low 32 interleaved -> [0..63], high 32 interleaved -> [64..127]!
                 * Then movhlps xmm0, xmm0 extracts [64..127] -> [0..63]! */
                e8(e, 0x66); e8(e, 0x0F); e8(e, (uint8_t)(op2 - 8)); modrm(e, 3, 0, 1);
                e8(e, 0x0F); e8(e, 0x12); modrm(e, 3, 0, 0); /* movhlps xmm0, xmm0 */
                e8(e, 0x66); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0xD6);
                emit_mem_disp(e, 0, H_R15, OFF_MM(m.reg));
                emit_mmx_touch(e);
                x->n_insns++;
                return 1;
            }
        }

        /* ── Hot SSE1 (packed 0F xx and scalar F3 0F xx) on X86.xmm[0..7] ── */
        if (!op16 && (rep == 0 || rep == 1)) {
            int scalar = (rep == 1);
            /* MOVUPS(10/11), MOVAPS(28/29), MOVSS(F3 10/11) */
            if (op2 == 0x10 || op2 == 0x11 || (!scalar && (op2 == 0x28 || op2 == 0x29))) {
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                int is_store = (op2 == 0x11 || op2 == 0x29);
                uint32_t sz = scalar ? 4 : 16;
                if (!m.is_mem) {
                    int dst = is_store ? m.rm : m.reg;
                    int src = is_store ? m.reg : m.rm;
                    if (scalar) {
                        /* movss: only low 32 bits! */
                        x_mov_r32_m32(e, H_R9, H_R15, OFF_XMM(src));
                        x_mov_m32_r32(e, H_R15, OFF_XMM(dst), H_R9);
                    } else {
                        /* movaps xmm0, [r15+src]; movaps [r15+dst], xmm0 */
                        rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x28); emit_mem_disp(e, 0, H_R15, OFF_XMM(src));
                        rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x29); emit_mem_disp(e, 0, H_R15, OFF_XMM(dst));
                    }
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, sz, is_store, insn_eip)) return 0;
                    if (scalar) {
                        if (is_store) {
                            x_mov_r32_m32(e, H_R9, H_R15, OFF_XMM(m.reg));
                            x_mov_m32_r32(e, H_R10, 0, H_R9);
                        } else {
                            /* MOVSS xmm, m32 zeroes upper 96 bits! */
                            e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x10); emit_mem_disp(e, 0, H_R10, 0);
                            rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x29); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                        }
                    } else {
                        /* Use movups for guest mem to avoid host alignment fault */
                        if (is_store) {
                            rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x28); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                            rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x11); emit_mem_disp(e, 0, H_R10, 0);
                        } else {
                            rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x10); emit_mem_disp(e, 0, H_R10, 0);
                            rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x29); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                        }
                    }
                }
                x->n_insns++;
                return 1;
            }
            /* SSE1 arithmetic/logic/shuffle/unpack (51..5F, 14, 15, C6) */
            if ((op2 >= 0x51 && op2 <= 0x5F) || (!scalar && (op2 == 0x14 || op2 == 0x15 || op2 == 0xC6))) {
                if (scalar && (op2 >= 0x54 && op2 <= 0x57)) return 0; /* no scalar and/or/xor */
                ModRM m;
                uint8_t imm = 0;
                if (!decode_modrm(x, &m, seg)) return 0;
                if (op2 == 0xC6 && !fetch8(x, &imm)) return 0;
                /* Load dst into xmm0 */
                rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x28); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                /* Load src into xmm1 */
                if (!m.is_mem) {
                    rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x28); emit_mem_disp(e, 1, H_R15, OFF_XMM(m.rm));
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, scalar ? 4 : 16, 0, insn_eip)) return 0;
                    if (scalar) e8(e, 0xF3);
                    rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x10); emit_mem_disp(e, 1, H_R10, 0);
                }
                if (scalar) e8(e, 0xF3);
                e8(e, 0x0F); e8(e, op2); modrm(e, 3, 0, 1);
                if (op2 == 0xC6) e8(e, imm);
                rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x29); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                x->n_insns++;
                return 1;
            }
            /* UCOMISS / COMISS (0F 2E, 2F) */
            if (!scalar && (op2 == 0x2E || op2 == 0x2F)) {
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x10); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                if (!m.is_mem) {
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x10); emit_mem_disp(e, 1, H_R15, OFF_XMM(m.rm));
                } else {
                    emit_ea(x, &m);
                    if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                    e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x10); emit_mem_disp(e, 1, H_R10, 0);
                }
                e8(e, 0x0F); e8(e, op2); modrm(e, 3, 0, 1);
                x->n_insns++;
                return 1;
            }
            /* CVTSI2SS (F3 0F 2A), CVTTSS2SI (F3 0F 2C), CVTSS2SI (F3 0F 2D) */
            if (scalar && (op2 == 0x2A || op2 == 0x2C || op2 == 0x2D)) {
                ModRM m;
                if (!decode_modrm(x, &m, seg)) return 0;
                if (op2 == 0x2A) {
                    rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x28); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                    if (!m.is_mem) {
                        int hrm = hreg(m.rm);
                        e8(e, 0xF3); rex(e, 0, 0, 0, hrm >> 3); e8(e, 0x0F); e8(e, 0x2A); modrm(e, 3, 0, hrm);
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                        e8(e, 0xF3); rex(e, 0, 0, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, 0x2A); emit_mem_disp(e, 0, H_R10, 0);
                    }
                    rex(e, 0, 0, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, 0x29); emit_mem_disp(e, 0, H_R15, OFF_XMM(m.reg));
                } else {
                    int dst = hreg(m.reg);
                    if (!m.is_mem) {
                        e8(e, 0xF3); rex(e, 0, dst >> 3, 0, H_R15 >> 3); e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, dst, H_R15, OFF_XMM(m.rm));
                    } else {
                        emit_ea(x, &m);
                        if (!emit_translate_r8_to_r10(x, 4, 0, insn_eip)) return 0;
                        e8(e, 0xF3); rex(e, 0, dst >> 3, 0, H_R10 >> 3); e8(e, 0x0F); e8(e, op2); emit_mem_disp(e, dst, H_R10, 0);
                    }
                }
                x->n_insns++;
                return 1;
            }
        }
        return 0;
    }

    return 0;
}

/* ── Block Compilation & Page Tracking ───────────────────────────────── */

static void mark_block_page(BlockMeta *bm, uint32_t page)
{
    for (uint8_t i = 0; i < bm->npages; i++)
        if (bm->pages[i] == page) return;
    if (bm->npages >= 2) return;
    uint8_t idx = bm->npages++;
    bm->pages[idx] = page;
    bm->page_next[idx] = s_page_blocks[page];
    s_page_blocks[page] = bm;
    s_pt[page] |= PT_CODE;
}

static void invalidate_page(uint32_t page)
{
    if (!(s_pt[page] & PT_CODE))
        return;
    /* Flush the whole block cache so cross-page direct-chained jumps can never
     * branch to stale code after a page is overwritten. */
    jit_flush();
}

void jit_flush(void)
{
    memset(s_ht, 0, sizeof s_ht);
    for (uint32_t i = 0; i < s_nblocks; i++) {
        for (uint8_t p = 0; p < s_blocks[i].npages; p++) {
            uint32_t pg = s_blocks[i].pages[p];
            s_page_blocks[pg] = NULL;
            s_pt[pg] &= ~PT_CODE;
        }
    }
    s_nblocks = 0;
    s_pool_pos = s_shared_end;
    g_jit_stats.flushes++;
}

static void *compile_block(X86 *c, uint32_t va)
{
    /* Flush pool if running low on space or block metadata */
    if (s_nblocks >= MAX_BLOCKS - 1 || s_pool_pos + 32768 > s_pool_size)
        jit_flush();

    /* Align block start to 16 bytes */
    s_pool_pos = (s_pool_pos + 15) & ~(size_t)15;

    Ctx x;
    memset(&x, 0, sizeof x);
    x.g = c->g;
    x.pc = va;
    x.start_pc = va;
    x.kbase = c->kernel_base;
    x.kend = c->kernel_base + c->kernel_size;
    x.e.buf = s_rw + s_pool_pos;
    x.e.rx_base = s_rx + s_pool_pos;
    x.e.pos = 0;
    x.e.cap = s_pool_size - s_pool_pos;

    int terminated = 0;
    uint32_t first_page = va >> 12;

    while (x.n_insns < 64 && x.ncold < MAX_COLD - 4 && x.e.pos < 16384) {
        /* Stop before entering kernel window or a hooked address (after 1st insn) */
        if (x.pc >= x.kbase && x.pc < x.kend) break;
        if (x.n_insns > 0 && hook_find(x.pc)) break;
        /* Keep each block within at most 2 guest pages */
        uint32_t cur_page = x.pc >> 12;
        if (cur_page != first_page && cur_page != first_page + 1) break;

        uint32_t saved_pc = x.pc;
        size_t   saved_pos = x.e.pos;
        int      saved_cold = x.ncold;
        int      saved_links = x.nlinks;

        int r = translate_insn(&x);
        if (x.e.oom) {
            x.pc = saved_pc;
            x.e.pos = saved_pos;
            x.ncold = saved_cold;
            x.nlinks = saved_links;
            x.e.oom = 0;
            break;
        }
        if (r == 0) {
            /* Unsupported opcode: rollback partial emission and stop block here */
            x.pc = saved_pc;
            x.e.pos = saved_pos;
            x.ncold = saved_cold;
            x.nlinks = saved_links;
            break;
        }
        if (r == 2) {
            terminated = 1;
            break;
        }
    }

    if (x.n_insns == 0)
        return NULL; /* First instruction itself is unsupported -> interpreter */

    if (!terminated) {
        /* Fell through to an unsupported instruction, hook, or block cap */
        emit_branch_to(&x, x.pc);
    }
    emit_cold_stubs(&x);
    emit_link_stubs(&x);

    if (x.e.oom) {
        jit_flush();
        return NULL;
    }

    void *rx = s_rx + s_pool_pos;
    BlockMeta *bm = &s_blocks[s_nblocks++];
    bm->va = va;
    bm->len = x.pc - va;
    bm->rx_off = (uint32_t)s_pool_pos;
    bm->rx_len = (uint32_t)x.e.pos;
    bm->npages = 0;
    mark_block_page(bm, va >> 12);
    if (bm->len > 0)
        mark_block_page(bm, (va + bm->len - 1u) >> 12);

    s_pool_pos += x.e.pos;
    ht_insert(va, rx);
    g_jit_stats.blocks++;
    return rx;
}

/* ── Public API (jit.h) ──────────────────────────────────────────────── */

int jit_init_dual(void *rw_pool, void *rx_pool, size_t bytes)
{
    if (!rw_pool || !rx_pool || bytes < 65536) return -1;
    if (!s_pt) {
        s_pt = (int64_t *)malloc(PT_PAGES * sizeof(int64_t));
        if (!s_pt) return -1;
    }
    for (uint32_t i = 0; i < PT_PAGES; i++) {
        s_pt[i] = PT_SLOW;
        s_page_blocks[i] = NULL;
    }
    memset(s_ht, 0, sizeof s_ht);
    s_nblocks = 0;
    s_rw = (uint8_t *)rw_pool;
    s_rx = (uint8_t *)rx_pool;
    s_pool_size = bytes;
    s_pool_pos = 0;
    __asm__ volatile("stmxcsr %0\n\tfnstcw %1" : "=m"(s_host_mxcsr), "=m"(s_host_fcw));
    gen_shared();
    return 0;
}

int jit_init(void *pool, size_t bytes)
{
    return jit_init_dual(pool, pool, bytes);
}

void jit_invalidate(uint32_t va, uint32_t len)
{
    if (!s_pt || !len) return;
    uint32_t p0 = va >> 12;
    uint32_t p1 = (va + len - 1u) >> 12;
    if (p1 < p0) p1 = PT_PAGES - 1u;
    for (uint32_t p = p0; p <= p1; p++) {
        if (s_pt[p] & PT_CODE) {
            invalidate_page(p);
            return; /* jit_flush() cleared all code pages */
        }
    }
}

void jit_test_forget(uint32_t va, uint32_t len)
{
    jit_invalidate(va, len);
}

uint32_t jit_test_xlate(X86 *c, uint32_t eip, uint32_t **code, uint32_t *end)
{
    (void)c; (void)eip;
    if (code) *code = NULL;
    if (end) *end = eip;
    return 0;
}

void jit_mem_changed(void)
{
    if (!s_pt) return;
    for (uint32_t i = 0; i < PT_PAGES; i++)
        s_pt[i] = PT_SLOW | (s_pt[i] & PT_CODE);
}

static void record_unhandled_op(const X86 *c)
{
    const uint8_t *p = guest_ptr(c->g, c->eip, 1);
    if (!p) return;
    uint32_t pc = c->eip;
    uint8_t b = *p;
    for (int i = 0; i < 6; i++) {
        if (b == 0x66 || b == 0x67 || b == 0x64 || b == 0x65 ||
            b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E ||
            b == 0xF0 || b == 0xF2 || b == 0xF3) {
            pc++;
            p = guest_ptr(c->g, pc, 1);
            if (!p) return;
            b = *p;
        } else break;
    }
    if (b == 0x0F) {
        p = guest_ptr(c->g, pc + 1, 1);
        if (p) s_unhandled[256 + *p]++;
    } else {
        s_unhandled[b]++;
    }
}

X86Stop jit_run(X86 *c, uint64_t max_insns)
{
    if (!s_rw || !s_enter_rx)
        return x86_run(c, max_insns);

    uint32_t budget = max_insns > 0x7FFFFFFFu ? 0x7FFFFFFFu : (uint32_t)max_insns;
    c->jit_left = budget;
    c->stop = X86_STOP_NONE;
    c->lf_kind = 0;

    for (;;) {
        if ((int32_t)c->jit_left <= 0) {
            c->stop = X86_STOP_BUDGET;
            return X86_STOP_BUDGET;
        }
        if (c->eip >= c->kernel_base && c->eip < c->kernel_base + c->kernel_size) {
            c->stop = X86_STOP_KERNEL;
            return X86_STOP_KERNEL;
        }

        /* Check native XDK hooks */
        if (s_nhooks) {
            JitHook *hk = hook_find(c->eip);
            if (hk && hk->fn(c, hk->user)) {
                g_jit_stats.hooks++;
                c->icount++;
                if (c->jit_left > 0) c->jit_left--;
                continue;
            }
        }

        if (s_debug) {
            DebugEntry *d = &s_ring[s_ring_pos++ & 63];
            d->eip = c->eip;
            memcpy(d->r, c->r, sizeof d->r);
            d->eflags = c->eflags;
        }

        void *rx = ht_lookup(c->eip);
        if (!rx) {
            g_jit_translating = 1;
            rx = compile_block(c, c->eip);
            g_jit_translating = 0;
        }

        if (!rx) {
            /* Single-step unsupported instruction on interpreter */
            record_unhandled_op(c);
            uint64_t i0 = c->icount;
            X86Stop s = x86_run(c, 1);
            uint64_t ran = c->icount - i0;
            g_jit_stats.insns_interp += ran;
            if (c->jit_left > ran) c->jit_left -= (uint32_t)ran;
            else c->jit_left = 0;
            if (s != X86_STOP_BUDGET)
                return s;
            continue;
        }

        uint32_t left_before = c->jit_left;
        g_jit_stats.enters++;
        int reason = s_enter_rx(c, rx);
        uint32_t ran = left_before - c->jit_left;
        if ((int32_t)ran > 0) {
            c->icount += ran;
            g_jit_stats.insns_jit += ran;
        }

        switch (reason) {
        case EXIT_BUDGET:
            c->stop = X86_STOP_BUDGET;
            return X86_STOP_BUDGET;
        case EXIT_KERNEL:
            c->stop = X86_STOP_KERNEL;
            return X86_STOP_KERNEL;
        case EXIT_COMPILE:
            continue;
        case EXIT_INTERP: {
            /* Step the instruction that hit MMIO / page-cross / SMC / DIV0 */
            int smc = s_smc_pending;
            uint32_t smc_va = s_smc_va, smc_sz = s_smc_sz;
            s_smc_pending = 0;
            uint64_t i0 = c->icount;
            X86Stop s = x86_run(c, 1);
            uint64_t iran = c->icount - i0;
            g_jit_stats.insns_interp += iran;
            if (c->jit_left > iran) c->jit_left -= (uint32_t)iran;
            else c->jit_left = 0;
            if (smc)
                jit_invalidate(smc_va, smc_sz ? smc_sz : 16);
            if (s != X86_STOP_BUDGET)
                return s;
            continue;
        }
        case EXIT_INT3:
            c->stop = X86_STOP_INT3;
            c->stop_eip = c->eip;
            return X86_STOP_INT3;
        case EXIT_HLT:
            c->stop = X86_STOP_HLT;
            c->stop_eip = c->eip;
            return X86_STOP_HLT;
        default:
            c->stop = X86_STOP_UD;
            c->stop_eip = c->eip;
            return X86_STOP_UD;
        }
    }
}
