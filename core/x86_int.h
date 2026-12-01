/* Internal to the interpreter: the per-instruction decode context and the
 * memory, register and ModRM helpers shared by x86.c, x86_fpu.c, x86_sse.c. */
#ifndef XB360_X86_INT_H
#define XB360_X86_INT_H

#include <setjmp.h>
#include <string.h>

#include "le.h"
#include "x86.h"

/* ── Per-run context ───────────────────────────────────────── */

typedef struct Ctx {
    X86 *c;
    jmp_buf bail;
    /* the instruction being decoded */
    uint32_t start;
    int opsize;        /* 2 or 4 */
    int rep;           /* 0, 0xF2, 0xF3 */
    uint32_t seg;      /* segment base to add (fs/gs), 0 flat */
    /* modrm */
    int mod, reg, rm;
    uint32_t ea;
    int host_rc;       /* x86 rounding control the host FPU is set to */
    /* lock prefix (or xchg with memory): the read-modify-write commits with a
     * compare-and-swap against the value read, so it is atomic against every
     * other host thread running guest code; a lost race reruns the
     * instruction (X86_STOP_RETRY, internal). */
    int lock;
    int lk_valid, lk_sz;
    uint32_t lk_ea, lk_raw;
    /* register state at the start of the instruction (fault / retry) */
    uint32_t save_r[8], save_f;
} Ctx;

/* internal stop code: rerun the instruction (lost a locked compare-and-swap) */
#define X86_STOP_RETRY ((X86Stop)100)

static inline void bail(Ctx *x, X86Stop why, uint32_t info)
{
    x->c->stop = why;
    x->c->stop_info = info;
    longjmp(x->bail, 1);
}

/* ── Memory ────────────────────────────────────────────────── */

static inline uint8_t *mem(Ctx *x, uint32_t va, uint32_t len)
{
    uint8_t *p = guest_ptr(x->c->g, va, len);
    if (!p) {
        x->c->fault_addr = va;
        bail(x, X86_STOP_FAULT, va);
    }
    return p;
}

static inline uint32_t mmio_rd(Ctx *x, uint32_t a, int sz)
{
    uint32_t v = 0;
    if (x->c->g->mmio_read && x->c->g->mmio_read(x->c->g->mmio_user, a, sz, &v))
        return v;
    x->c->fault_addr = a;
    bail(x, X86_STOP_FAULT, a);
    return 0;
}

static inline void mmio_wr(Ctx *x, uint32_t a, int sz, uint32_t v)
{
    if (x->c->g->mmio_write && x->c->g->mmio_write(x->c->g->mmio_user, a, sz, v))
        return;
    x->c->fault_addr = a;
    bail(x, X86_STOP_FAULT, a);
}

static inline uint32_t rd8(Ctx *x, uint32_t a)
{
    const uint8_t *p = guest_ptr(x->c->g, a, 1);
    return p ? *p : (mmio_rd(x, a, 1) & 0xFFu);
}
static inline uint32_t rd16(Ctx *x, uint32_t a)
{
    const uint8_t *p = guest_ptr(x->c->g, a, 2);
    return p ? le16(p) : (mmio_rd(x, a, 2) & 0xFFFFu);
}
static inline uint32_t rd32(Ctx *x, uint32_t a)
{
    const uint8_t *p = guest_ptr(x->c->g, a, 4);
    return p ? le32(p) : mmio_rd(x, a, 4);
}
static inline void wr8(Ctx *x, uint32_t a, uint32_t v)
{
    uint8_t *p = guest_ptr(x->c->g, a, 1);
    if (p) *p = (uint8_t)v;
    else mmio_wr(x, a, 1, v & 0xFFu);
}
static inline void wr16(Ctx *x, uint32_t a, uint32_t v)
{
    uint8_t *p = guest_ptr(x->c->g, a, 2);
    if (p) st_le16(p, (uint16_t)v);
    else mmio_wr(x, a, 2, v & 0xFFFFu);
}
static inline void wr32(Ctx *x, uint32_t a, uint32_t v)
{
    uint8_t *p = guest_ptr(x->c->g, a, 4);
    if (p) st_le32(p, v);
    else mmio_wr(x, a, 4, v);
}

static inline uint32_t rdn(Ctx *x, uint32_t a, int sz)
{
    return sz == 1 ? rd8(x, a) : sz == 2 ? rd16(x, a) : rd32(x, a);
}

static inline void wrn(Ctx *x, uint32_t a, int sz, uint32_t v)
{
    if (sz == 1) wr8(x, a, v);
    else if (sz == 2) wr16(x, a, v);
    else wr32(x, a, v);
}

static inline uint32_t fetch8(Ctx *x) { return rd8(x, x->c->eip++); }
static inline uint32_t fetch16(Ctx *x) { uint32_t v = rd16(x, x->c->eip); x->c->eip += 2; return v; }
static inline uint32_t fetch32(Ctx *x) { uint32_t v = rd32(x, x->c->eip); x->c->eip += 4; return v; }
static inline uint32_t fetchn(Ctx *x, int sz) { return sz == 1 ? fetch8(x) : sz == 2 ? fetch16(x) : fetch32(x); }
static inline uint32_t fetch_s8(Ctx *x) { return (uint32_t)(int32_t)(int8_t)fetch8(x); }

/* ── Registers ─────────────────────────────────────────────── */

#define R(i) (x->c->r[i])

static inline uint32_t mask_of(int sz) { return sz == 1 ? 0xFFu : sz == 2 ? 0xFFFFu : 0xFFFFFFFFu; }
static inline uint32_t msb_of(int sz) { return sz == 1 ? 0x80u : sz == 2 ? 0x8000u : 0x80000000u; }
static inline uint32_t sext(uint32_t v, int sz)
{
    return sz == 1 ? (uint32_t)(int32_t)(int8_t)v : sz == 2 ? (uint32_t)(int32_t)(int16_t)v : v;
}

/* 8-bit registers: 0-3 = AL CL DL BL, 4-7 = AH CH DH BH */
static inline uint32_t getreg(Ctx *x, int i, int sz)
{
    if (sz == 1)
        return i < 4 ? R(i) & 0xFF : (R(i - 4) >> 8) & 0xFF;
    return sz == 2 ? R(i) & 0xFFFF : R(i);
}

static inline void setreg(Ctx *x, int i, int sz, uint32_t v)
{
    if (sz == 1) {
        if (i < 4) R(i) = (R(i) & ~0xFFu) | (v & 0xFF);
        else R(i - 4) = (R(i - 4) & ~0xFF00u) | ((v & 0xFF) << 8);
    } else if (sz == 2) {
        R(i) = (R(i) & ~0xFFFFu) | (v & 0xFFFF);
    } else {
        R(i) = v;
    }
}

static inline void push32(Ctx *x, uint32_t v) { wr32(x, R(X86_ESP) - 4, v); R(X86_ESP) -= 4; }
static inline uint32_t pop32(Ctx *x) { uint32_t v = rd32(x, R(X86_ESP)); R(X86_ESP) += 4; return v; }
static inline void pushn(Ctx *x, int sz, uint32_t v)
{
    if (sz == 2) { wr16(x, R(X86_ESP) - 2, v); R(X86_ESP) -= 2; }
    else push32(x, v);
}
static inline uint32_t popn(Ctx *x, int sz)
{
    if (sz == 2) { uint32_t v = rd16(x, R(X86_ESP)); R(X86_ESP) += 2; return v; }
    return pop32(x);
}

/* ── ModRM ─────────────────────────────────────────────────── */

static inline void modrm(Ctx *x)
{
    uint32_t m = fetch8(x), ea = 0;
    x->mod = m >> 6;
    x->reg = (m >> 3) & 7;
    x->rm = m & 7;
    if (x->mod == 3)
        return;
    if (x->rm == 4) {
        uint32_t sib = fetch8(x);
        int scale = sib >> 6, index = (sib >> 3) & 7, base = sib & 7;
        if (base == 5 && x->mod == 0)
            ea = fetch32(x);
        else
            ea = R(base);
        if (index != 4)
            ea += R(index) << scale;
    } else if (x->rm == 5 && x->mod == 0) {
        ea = fetch32(x);
    } else {
        ea = R(x->rm);
    }
    if (x->mod == 1)
        ea += fetch_s8(x);
    else if (x->mod == 2)
        ea += fetch32(x);
    x->ea = ea + x->seg;
}

/* Locked access: the raw (guest byte order) word, read atomically. Only for
 * naturally aligned RAM; anything else takes the plain path. */
static inline int lk_read(Ctx *x, int sz, uint32_t *out)
{
    uint8_t *p;
    uint32_t raw;
    if ((x->ea & (uint32_t)(sz - 1)) || !(p = guest_ptr(x->c->g, x->ea, (uint32_t)sz)))
        return 0;
    if (sz == 1) { uint8_t b = __atomic_load_n(p, __ATOMIC_SEQ_CST); raw = b; *out = b; }
    else if (sz == 2) { uint16_t h = __atomic_load_n((uint16_t *)p, __ATOMIC_SEQ_CST); raw = h; *out = le16(&h); }
    else { uint32_t w = __atomic_load_n((uint32_t *)p, __ATOMIC_SEQ_CST); raw = w; *out = le32(&w); }
    x->lk_valid = 1;
    x->lk_sz = sz;
    x->lk_ea = x->ea;
    x->lk_raw = raw;
    return 1;
}

static inline void lk_write(Ctx *x, int sz, uint32_t v)
{
    uint8_t *p = guest_ptr(x->c->g, x->ea, (uint32_t)sz);
    int ok;
    if (sz == 1) {
        uint8_t e = (uint8_t)x->lk_raw, d = (uint8_t)v;
        ok = __atomic_compare_exchange_n(p, &e, d, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    } else if (sz == 2) {
        uint16_t e = (uint16_t)x->lk_raw, d;
        st_le16(&d, (uint16_t)v);
        ok = __atomic_compare_exchange_n((uint16_t *)p, &e, d, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    } else {
        uint32_t e = x->lk_raw, d;
        st_le32(&d, v);
        ok = __atomic_compare_exchange_n((uint32_t *)p, &e, d, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    x->lk_valid = 0;
    if (!ok)
        bail(x, X86_STOP_RETRY, 0);
}

static inline uint32_t rm_read(Ctx *x, int sz)
{
    uint32_t v;
    if (x->mod == 3)
        return getreg(x, x->rm, sz);
    if (x->lock && lk_read(x, sz, &v))
        return v;
    return rdn(x, x->ea, sz);
}

static inline void rm_write(Ctx *x, int sz, uint32_t v)
{
    if (x->mod == 3) setreg(x, x->rm, sz, v);
    else if (x->lock && x->lk_valid && x->lk_ea == x->ea && x->lk_sz == sz) lk_write(x, sz, v);
    else wrn(x, x->ea, sz, v);
}


#define F (x->c->eflags)

/* Sets the host FPU's rounding to an x86 rounding control (0 nearest, 1
 * down, 2 up, 3 toward zero); x86_run puts it back to nearest on exit. */
void x86i_host_round(Ctx *x, int rc);

void x86i_x87(Ctx *x, uint32_t op);          /* D8-DF */
void x86i_sse(Ctx *x, uint32_t op, int pfx); /* 0F xx: MMX/SSE; pfx 0, 0x66, 0xF2, 0xF3 */
void x86i_fxsave(Ctx *x, int restore);       /* 0F AE /0 /1 */
void x86i_fpu_init(X86 *c);

#endif
