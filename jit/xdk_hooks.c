/* Native C replacements for shared XDK library routines (wmadec.lib, xgraphics.lib).
 * Matched purely by position-independent x86 code signatures. */
#include "xdk_hooks.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ── Little-endian guest RAM helpers ───────────────────────── */

static inline uint16_t h_le16(const uint8_t *p)
{
    uint16_t v;
    memcpy(&v, p, 2);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap16(v);
#endif
    return v;
}

static inline void h_st16(uint8_t *p, uint16_t v)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap16(v);
#endif
    memcpy(p, &v, 2);
}

static inline uint32_t h_le32(const uint8_t *p)
{
    uint32_t v;
    memcpy(&v, p, 4);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}

static inline void h_st32(uint8_t *p, uint32_t v)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    memcpy(p, &v, 4);
}

static inline float h_f32(const uint8_t *p)
{
    uint32_t u = h_le32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void h_stf32(uint8_t *p, float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    h_st32(p, u);
}

static inline uint8_t *guest_span(const Guest *g, uint32_t va, size_t len)
{
    uint8_t *p0;
    uint32_t end, cur;
    if (!len || va + (uint32_t)len < va)
        return NULL;
    p0 = guest_ptr(g, va, (uint32_t)len);
    if (!p0)
        return NULL;
    end = va + (uint32_t)len - 1u;
    if ((va >> 20) != (end >> 20)) {
        for (cur = (va & ~0xFFFFFu) + 0x100000u; cur <= end; cur += 0x100000u) {
            uint8_t *p1 = guest_ptr(g, cur, 1);
            if (!p1 || (size_t)(p1 - p0) != (size_t)(cur - va))
                return NULL;
            if (cur >= 0xFFF00000u)
                break;
        }
    }
    return p0;
}

static inline int rd_stack(const Guest *g, uint32_t esp, int nwords, uint32_t *out)
{
    const uint8_t *p = guest_span(g, esp, (size_t)nwords * 4);
    int i;
    if (!p)
        return 0;
    for (i = 0; i < nwords; i++)
        out[i] = h_le32(p + i * 4);
    return 1;
}

/* ── Shared context discovered by signature scan ───────────── */

typedef struct XdkCtx {
    uint32_t fft_va;
    uint32_t mdct_va;
    uint32_t mdct_tbl_va;
    uint32_t look1_va;
    uint32_t look2_va;
    uint32_t flush_va;
    uint32_t getbits_va;
    uint32_t huff_va;
    uint32_t runlvl_va;
    uint32_t runlvl_loop_va;
    uint32_t swiz32_va;
} XdkCtx;

static XdkCtx s_ctx;

/* ── 1. wmadec.lib: auFFT_SSE & auInvDCT ───────────────────── */

static void fft_sse_native(float *a, int log2n)
{
    int n_floats = 2 << log2n;
    int m = n_floats;

    if (m > 4) {
        double theta = M_PI / (double)(int16_t)(n_floats >> 1);
        double s_cur = -sin(theta);
        double c_cur = cos(theta);
        double s2 = 2.0 * s_cur;

        while (m > 4) {
            double s2_sq = s2 * s_cur;
            int half = m >> 1;
            int i, j;
            float wc1, ws1, step_s;
            float w_c0, w_c1, w_s0, w_s1;

            s_cur = s2 * c_cur;
            c_cur = 1.0 - s2_sq;
            s2 = 2.0 * s_cur;

            wc1 = (float)c_cur;
            ws1 = (float)s_cur;
            step_s = (float)s2;

            /* j == 0 butterfly (W^0 = 1, W^1 = wc1 + i*ws1) */
            for (i = 0; i < n_floats; i += m) {
                float u0 = a[i],     u1 = a[i + 1],     u2 = a[i + 2],     u3 = a[i + 3];
                float v0 = a[i + half], v1 = a[i + half + 1], v2 = a[i + half + 2], v3 = a[i + half + 3];
                float d2 = u2 - v2, d3 = u3 - v3;
                a[i]     = u0 + v0;
                a[i + 1] = u1 + v1;
                a[i + 2] = u2 + v2;
                a[i + 3] = u3 + v3;
                a[i + half]     = u0 - v0;
                a[i + half + 1] = u1 - v1;
                a[i + half + 2] = d2 * wc1 - d3 * ws1;
                a[i + half + 3] = d3 * wc1 + d2 * ws1;
            }

            w_c0 = 1.0f;
            w_c1 = wc1;
            w_s0 = 0.0f;
            w_s1 = ws1;

            for (j = 4; j < half; j += 4) {
                int t;
                for (t = 0; t < 2; t++) {
                    float nc = w_c0 - step_s * w_s1;
                    float ns = w_s0 + step_s * w_c1;
                    w_c0 = w_c1; w_c1 = nc;
                    w_s0 = w_s1; w_s1 = ns;
                }
                for (i = j; i < n_floats; i += m) {
                    float u0 = a[i],     u1 = a[i + 1],     u2 = a[i + 2],     u3 = a[i + 3];
                    float v0 = a[i + half], v1 = a[i + half + 1], v2 = a[i + half + 2], v3 = a[i + half + 3];
                    float d0 = u0 - v0, d1 = u1 - v1, d2 = u2 - v2, d3 = u3 - v3;
                    a[i]     = u0 + v0;
                    a[i + 1] = u1 + v1;
                    a[i + 2] = u2 + v2;
                    a[i + 3] = u3 + v3;
                    a[i + half]     = d0 * w_c0 - d1 * w_s0;
                    a[i + half + 1] = d1 * w_c0 + d0 * w_s0;
                    a[i + half + 2] = d2 * w_c1 - d3 * w_s1;
                    a[i + half + 3] = d3 * w_c1 + d2 * w_s1;
                }
            }
            m = half;
        }
        if (m > 2) {
            int i;
            for (i = 0; i < n_floats; i += 4) {
                float u0 = a[i], u1 = a[i + 1], v0 = a[i + 2], v1 = a[i + 3];
                a[i]     = u0 + v0;
                a[i + 1] = u1 + v1;
                a[i + 2] = u0 - v0;
                a[i + 3] = u1 - v1;
            }
        }
    }

    if (n_floats > 4) {
        int half = n_floats >> 1;
        int i = 0, j = 0;
        while (i < half) {
            if (i < j) {
                float t0 = a[i], t1 = a[i + 1];
                a[i] = a[j]; a[i + 1] = a[j + 1];
                a[j] = t0;   a[j + 1] = t1;
                t0 = a[half + i + 2]; t1 = a[half + i + 3];
                a[half + i + 2] = a[half + j + 2]; a[half + i + 3] = a[half + j + 3];
                a[half + j + 2] = t0;              a[half + j + 3] = t1;
            }
            {
                float t0 = a[i + 2], t1 = a[i + 3];
                a[i + 2] = a[half + j]; a[i + 3] = a[half + j + 1];
                a[half + j] = t0;       a[half + j + 1] = t1;
            }
            {
                int k = half >> 1;
                while (k <= j) {
                    j -= k;
                    k >>= 1;
                }
                j += k;
            }
            i += 4;
        }
    }
}

/* void __stdcall auFFT_SSE(float *p, int log2n)  [ret 8] */
static int hook_auFFT_SSE(X86 *c, void *user)
{
    uint32_t st[3];
    uint32_t p_va;
    int32_t log2n;
    int n_floats, i;
    uint8_t *p;
    float buf[2048];
    (void)user;

    if (!rd_stack(c->g, c->r[4], 3, st))
        return 0;
    p_va = st[1];
    log2n = (int32_t)st[2];
    if ((p_va & 0xFu) || log2n < 1 || log2n > 10)
        return 0;
    n_floats = 2 << log2n;
    p = guest_span(c->g, p_va, (size_t)n_floats * 4);
    if (!p)
        return 0;

    for (i = 0; i < n_floats; i++)
        buf[i] = h_f32(p + i * 4);
    fft_sse_native(buf, log2n);
    for (i = 0; i < n_floats; i++)
        h_stf32(p + i * 4, buf[i]);

    c->r[4] += 12;
    c->eip = st[0];
    return 1;
}

/* int __stdcall auInvDCT(void *pau, float *pCoef, float fltScale, int *pOut)  [ret 0x10] */
static int hook_auInvDCT(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[5];
    uint32_t pau_va, pcoef_va, pout_va, tbl_va, fft_va;
    int32_t n, quarter, log2n, i;
    float scale;
    const uint8_t *pau, *tbl_ptr, *tbl;
    uint8_t *pcoef, *pout = NULL;
    float a[2048];
    float t0, t1, t2, t3, t4, t5, step;
    float c_cur, c_prev, s_cur, s_prev;

    if (!rd_stack(c->g, c->r[4], 5, st))
        return 0;
    pau_va = st[1];
    pcoef_va = st[2];
    memcpy(&scale, &st[3], 4);
    pout_va = st[4];

    pau = guest_span(c->g, pau_va, 0x404);
    if (!pau)
        return 0;
    n = (int32_t)h_le32(pau + 0x60);
    fft_va = h_le32(pau + 0x400);
    if (n < 64 || n > 2048 || (n & (n - 1)) != 0 || (pcoef_va & 0xFu) != 0)
        return 0;
    if (!ctx->fft_va || fft_va != ctx->fft_va || !ctx->mdct_tbl_va)
        return 0;

    pcoef = guest_span(c->g, pcoef_va, (size_t)n * 4);
    if (!pcoef)
        return 0;
    tbl_ptr = guest_span(c->g, ctx->mdct_tbl_va + (uint32_t)(n >> 7) * 4u, 4);
    if (!tbl_ptr)
        return 0;
    tbl_va = h_le32(tbl_ptr);
    tbl = guest_span(c->g, tbl_va, 0x2c);
    if (!tbl)
        return 0;
    if (pout_va) {
        pout = guest_span(c->g, pout_va, 4);
        if (!pout)
            return 0;
    }

    log2n = 0;
    while (((uint32_t)n >> log2n) > 1u)
        log2n++;
    quarter = n >> 2;

    t0 = h_f32(tbl + 0x00);
    t1 = h_f32(tbl + 0x04);
    t2 = h_f32(tbl + 0x08);
    t3 = h_f32(tbl + 0x0c);
    t4 = h_f32(tbl + 0x10);
    t5 = h_f32(tbl + 0x14);
    step = -h_f32(tbl + 0x28);

    for (i = 0; i < n; i++)
        a[i] = h_f32(pcoef + i * 4);

    /* Loop 1: pre-twiddle first half while copying odd elements to upper half */
    c_cur  = scale * t1;
    s_cur  = -scale * t0;
    c_prev = scale * t3;
    s_prev = scale * t2;
    for (i = 0; i < quarter; i++) {
        int fi = 2 * i;
        int bi = n - 1 - 2 * i;
        float v_back = a[bi];
        float v_front = a[fi];
        float c_next, s_next;
        a[bi] = a[fi + 1];
        a[fi]     = v_front * c_cur - v_back * s_cur;
        a[fi + 1] = v_front * s_cur + v_back * c_cur;
        c_next = c_prev - step * s_cur;
        s_next = step * c_cur + s_prev;
        c_prev = c_cur;
        c_cur  = c_next;
        s_prev = s_cur;
        s_cur  = s_next;
    }

    /* Loop 2: pre-twiddle second half */
    for (i = 0; i < quarter; i++) {
        int fi = (n >> 1) + 2 * i;
        float v0 = a[fi], v1 = a[fi + 1];
        float c_next, s_next;
        a[fi]     = v0 * c_cur - v1 * s_cur;
        a[fi + 1] = v1 * c_cur + v0 * s_cur;
        c_next = c_prev - step * s_cur;
        s_next = step * c_cur + s_prev;
        c_prev = c_cur;
        c_cur  = c_next;
        s_prev = s_cur;
        s_cur  = s_next;
    }

    /* In-place FFT */
    fft_sse_native(a, log2n - 1);

    /* Loop 3: post-twiddle */
    c_cur  = 1.0f;
    s_cur  = 0.0f;
    c_prev = t5;
    s_prev = t4;
    for (i = 0; i < quarter; i++) {
        int fi = 2 * i;
        int bi = n - 2 - 2 * i;
        float a0 = a[fi], a1 = a[fi + 1];
        float b0 = a[bi], b1 = a[bi + 1];
        float c_next, s_next;
        a[fi]     = a0 * c_cur - a1 * s_cur;
        a[bi + 1] = -s_cur * a0 - c_cur * a1;
        c_next = c_prev - step * s_cur;
        s_next = step * c_cur + s_prev;
        c_prev = c_cur;
        c_cur  = c_next;
        s_prev = s_cur;
        s_cur  = s_next;
        a[fi + 1] = b0 * c_cur + b1 * s_cur;
        a[bi]     = -s_cur * b0 + c_cur * b1;
    }

    for (i = 0; i < n; i++)
        h_stf32(pcoef + i * 4, a[i]);
    if (pout)
        h_st32(pout, 0);

    c->r[0] = 0;
    c->r[4] += 20;
    c->eip = st[0];
    return 1;
}

/* ── 2. wmadec.lib: bitstream + Huffman + run-level ────────── */

typedef struct FastBs {
    uint32_t p_va;
    const uint8_t *p;
    int32_t cb;
    uint32_t dot;
    uint32_t ttl;
} FastBs;

static inline int bs_load(const Guest *g, const uint8_t *ib, FastBs *bs, int min_bytes)
{
    bs->p_va = h_le32(ib + 0x18);
    bs->cb   = (int32_t)h_le32(ib + 0x1c);
    bs->dot  = h_le32(ib + 0x20);
    bs->ttl  = h_le32(ib + 0x24);
    if (bs->ttl > 32)
        return 0;
    if (bs->cb < min_bytes)
        return 0;
    if (bs->cb > 0) {
        bs->p = guest_span(g, bs->p_va, (size_t)bs->cb);
        if (!bs->p)
            return 0;
    } else {
        bs->p = NULL;
    }
    return 1;
}

static inline void bs_store(uint8_t *ib, const FastBs *bs)
{
    h_st32(ib + 0x18, bs->p_va);
    h_st32(ib + 0x1c, (uint32_t)bs->cb);
    h_st32(ib + 0x20, bs->dot);
    h_st32(ib + 0x24, bs->ttl);
}

static inline void bs_refill(FastBs *bs)
{
    while (bs->ttl <= 24 && bs->cb > 0) {
        bs->dot = (bs->dot << 8) | *bs->p++;
        bs->p_va++;
        bs->cb--;
        bs->ttl += 8;
    }
}

static inline uint32_t bs_mask(uint32_t n)
{
    return n >= 32 ? 0xFFFFFFFFu : ((1u << n) - 1u);
}

/* Fast Huffman walk (exact match of wmadec huffDecGet 0x74EFE).
 * Returns 1 on success, 0 if table memory isn't mapped. */
static inline int huff_walk(const Guest *g, uint32_t tbl_va, uint32_t bits,
                            uint32_t *out_nbits, uint32_t *out_sym)
{
    /* Huffman tables in WMA are compact (typically <= 8 KB); look up per-node
     * via a fast contiguous pointer if possible, falling back to guest_ptr. */
    uint32_t cur_va = tbl_va;
    uint32_t edi = bits;
    uint32_t entry = 0;
    int i;

    for (i = 0; i < 5; i++) {
        uint32_t idx = edi >> 30;
        const uint8_t *ep;
        cur_va += idx * 2u;
        ep = guest_ptr(g, cur_va, 2);
        if (!ep) return 0;
        entry = h_le16(ep);
        if (entry & 0x8000u) goto done;
        edi <<= 2;
        cur_va += entry * 2u;
    }
    for (i = 0; i < 3; i++) {
        uint32_t idx = edi >> 30;
        const uint8_t *ep;
        cur_va += idx * 2u;
        ep = guest_ptr(g, cur_va, 2);
        if (!ep) return 0;
        entry = h_le16(ep);
        if (entry & 0x8000u) goto done;
        edi <<= 2;
        cur_va += entry * 2u;
    }
    for (i = 0; i < 6; i++) {
        uint32_t idx = edi >> 31;
        const uint8_t *ep;
        cur_va += idx * 2u;
        ep = guest_ptr(g, cur_va, 2);
        if (!ep) return 0;
        entry = h_le16(ep);
        if (entry & 0x8000u) goto done;
        edi <<= 1;
        cur_va += entry * 2u;
    }
done:
    *out_nbits = (entry >> 10) & 0x1Fu;
    {
        uint32_t sym = entry & 0x3FFu;
        if (sym >= 0x3FCu) {
            const uint8_t *ep = guest_ptr(g, cur_va + ((sym & 3u) + 1u) * 2u, 2);
            if (!ep) return 0;
            sym = h_le16(ep);
        }
        *out_sym = sym;
    }
    return 1;
}

/* int __stdcall ibstrmLookForBits1(void *ib, uint32_t nbits, uint32_t *out)  [ret 0xc] */
static int hook_ibstrmLook1(X86 *c, void *user)
{
    uint32_t st[4];
    uint8_t *ib, *out;
    uint32_t nbits, d, res;
    FastBs bs;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 4, st))
        return 0;
    nbits = st[2];
    if (nbits == 0 || nbits > 31)
        return 0;
    ib = guest_span(c->g, st[1], 0x28);
    out = guest_span(c->g, st[3], 4);
    if (!ib || !out)
        return 0;
    if (!bs_load(c->g, ib, &bs, 0))
        return 0;
    if (bs.ttl <= 24 && bs.cb < 4)
        return 0;

    bs_refill(&bs);
    bs_store(ib, &bs);

    d = (bs.ttl < nbits) ? bs.ttl : nbits;
    if (d == 0)
        res = bs.dot >> (bs.ttl & 31);
    else
        res = (bs.dot >> ((bs.ttl - d) & 31)) << ((32 - d) & 31);
    h_st32(out, res);

    c->r[0] = 0;
    c->r[4] += 16;
    c->eip = st[0];
    return 1;
}

/* int __stdcall ibstrmLookForBits2(void *ib, uint32_t nbits, uint32_t *out)  [ret 0xc] */
static int hook_ibstrmLook2(X86 *c, void *user)
{
    uint32_t st[4];
    uint8_t *ib, *out;
    uint32_t nbits, res;
    FastBs bs;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 4, st))
        return 0;
    nbits = st[2];
    if (nbits == 0 || nbits > 31)
        return 0;
    ib = guest_span(c->g, st[1], 0x28);
    out = guest_span(c->g, st[3], 4);
    if (!ib || !out)
        return 0;
    if (!bs_load(c->g, ib, &bs, 0))
        return 0;
    if (bs.ttl <= 24 && bs.cb < 4)
        return 0;

    bs_refill(&bs);
    bs_store(ib, &bs);

    if (bs.ttl < nbits) {
        c->r[0] = 0x80040004u;
    } else {
        res = (bs.dot >> ((bs.ttl - nbits) & 31)) << ((32 - nbits) & 31);
        h_st32(out, res);
        c->r[0] = 0;
    }
    c->r[4] += 16;
    c->eip = st[0];
    return 1;
}

/* int __stdcall ibstrmFlushBits(void *ib, uint32_t nbits)  [ret 8] */
static int hook_ibstrmFlush(X86 *c, void *user)
{
    uint32_t st[3];
    uint8_t *ib;
    uint32_t nbits;
    FastBs bs;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 3, st))
        return 0;
    nbits = st[2];
    ib = guest_span(c->g, st[1], 0x28);
    if (!ib)
        return 0;
    if (!bs_load(c->g, ib, &bs, 0))
        return 0;
    if (bs.ttl <= 24 && bs.cb < 4)
        return 0;

    bs_refill(&bs);
    if (nbits > bs.ttl) {
        bs_store(ib, &bs);
        c->r[0] = 0x80040004u;
    } else {
        bs.ttl -= nbits;
        bs_store(ib, &bs);
        c->r[0] = 0;
    }
    c->r[4] += 12;
    c->eip = st[0];
    return 1;
}

/* int __stdcall ibstrmGetBits(void *ib, uint32_t nbits, uint32_t *out)  [ret 0xc] */
static int hook_ibstrmGetBits(X86 *c, void *user)
{
    uint32_t st[4];
    uint8_t *ib, *out;
    uint32_t nbits;
    FastBs bs;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 4, st))
        return 0;
    nbits = st[2];
    if (nbits > 32)
        return 0;
    ib = guest_span(c->g, st[1], 0x28);
    out = guest_span(c->g, st[3], 4);
    if (!ib || !out)
        return 0;
    if (!bs_load(c->g, ib, &bs, 0))
        return 0;
    if (bs.ttl <= 24 && bs.cb <= 0)
        return 0;
    if (nbits > bs.ttl && bs.cb < 4)
        return 0;

    if (nbits <= bs.ttl) {
        uint32_t sh = bs.ttl - nbits;
        uint32_t val = (bs.dot >> (sh & 31)) & bs_mask(nbits);
        bs.ttl = sh;
        h_st32(ib + 0x24, bs.ttl);
        h_st32(out, val);
    } else {
        uint32_t hi = bs.dot & bs_mask(bs.ttl);
        uint32_t need = nbits - bs.ttl;
        uint32_t ndot = ((uint32_t)bs.p[0] << 24) | ((uint32_t)bs.p[1] << 16)
                      | ((uint32_t)bs.p[2] << 8)  | (uint32_t)bs.p[3];
        uint32_t nttl = 32 - need;
        uint32_t val = (hi << (need & 31)) | (ndot >> (nttl & 31));
        bs.p += 4;
        bs.p_va += 4;
        bs.cb -= 4;
        bs.dot = ndot;
        bs.ttl = nttl;
        bs_store(ib, &bs);
        h_st32(out, val);
    }

    c->r[0] = 0;
    c->r[4] += 16;
    c->eip = st[0];
    return 1;
}

/* int __stdcall huffDecGet(u16 *tbl, void *ib, u32 *pLen, u32 *pSym, u32 *pRem)  [ret 0x14] */
static int hook_huffDecGet(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[6];
    uint8_t *ib, *pLen, *pSym, *pRem = NULL;
    uint32_t look_fn, bits, nbits, sym;
    FastBs bs;

    if (!rd_stack(c->g, c->r[4], 6, st))
        return 0;
    ib = guest_span(c->g, st[2], 0x138);
    pLen = guest_span(c->g, st[3], 4);
    pSym = guest_span(c->g, st[4], 4);
    if (!ib || !pLen || !pSym)
        return 0;
    if (st[5]) {
        pRem = guest_span(c->g, st[5], 4);
        if (!pRem)
            return 0;
    }
    look_fn = h_le32(ib + 0x134);
    if (look_fn != ctx->look1_va && look_fn != ctx->look2_va)
        return 0;
    if (!bs_load(c->g, ib, &bs, 0))
        return 0;
    if (bs.ttl <= 24 && bs.cb < 4)
        return 0;

    bs_refill(&bs);
    if (bs.ttl < 23)
        return 0;
    bits = (bs.dot >> (bs.ttl - 23)) << 9;
    if (!huff_walk(c->g, st[1], bits, &nbits, &sym))
        return 0;

    bs_store(ib, &bs);
    h_st32(pLen, nbits);
    h_st32(pSym, sym);
    if (pRem)
        h_st32(pRem, bits << (nbits & 31));

    c->r[0] = 0;
    c->r[4] += 24;
    c->eip = st[0];
    return 1;
}

/* Fast core of prvDecodeRunLevel (0x71F22).
 * Preconditions: dec_state == 0, bs->cb >= 8, ib->look_fn verified.
 * Returns 1 on success, 0 if fallback needed (leaving *bs untouched on 0). */
static inline int runlvl_step(const Guest *g, uint8_t *dec, uint8_t *pau,
                              const uint8_t *pci, FastBs *bs)
{
    FastBs saved = *bs;
    uint32_t tbl_va = h_le32(pci + 0x14);
    uint32_t bits, nbits, sym;

    bs_refill(bs);
    if (bs->ttl < 23) { *bs = saved; return 0; }
    bits = (bs->dot >> (bs->ttl - 23)) << 9;
    if (!huff_walk(g, tbl_va, bits, &nbits, &sym)) { *bs = saved; return 0; }
    if (nbits > bs->ttl) { *bs = saved; return 0; }
    bs->ttl -= nbits;

    if (sym == 0) {
        /* Escape: read (pau+0x314) + (pau+0x3c) + 1 bits */
        uint32_t n = (uint16_t)(h_le16(pau + 0x314) + h_le16(pau + 0x3c) + 1u);
        uint32_t val, run_bits, mask_run, run;
        uint16_t lvl;
        int32_t sign;
        if (n == 0 || n > 32) { *bs = saved; return 0; }
        if (n <= bs->ttl) {
            uint32_t sh = bs->ttl - n;
            val = (bs->dot >> (sh & 31)) & bs_mask(n);
            bs->ttl = sh;
        } else {
            uint32_t hi, need, ndot, nttl;
            if (bs->cb < 4) { *bs = saved; return 0; }
            hi = bs->dot & bs_mask(bs->ttl);
            need = n - bs->ttl;
            ndot = ((uint32_t)bs->p[0] << 24) | ((uint32_t)bs->p[1] << 16)
                 | ((uint32_t)bs->p[2] << 8)  | (uint32_t)bs->p[3];
            nttl = 32 - need;
            val = (hi << (need & 31)) | (ndot >> (nttl & 31));
            bs->p += 4;
            bs->p_va += 4;
            bs->cb -= 4;
            bs->dot = ndot;
            bs->ttl = nttl;
        }
        run_bits = (uint16_t)(h_le16(pau + 0x314) + 1u);
        lvl = (uint16_t)(val >> (run_bits & 31));
        sign = (int32_t)(val & 1u) - 1;
        mask_run = (uint32_t)(int32_t)(int16_t)(0xFFFFFFFFu >> ((32u - run_bits) & 31u));
        run = (uint32_t)((((int32_t)mask_run >> 1) & ((int32_t)(int16_t)val >> 1)) & 0x7FFFFFFF);
        h_st16(pau + 0x20, lvl);
        h_st32(pau + 0x24, (uint32_t)sign);
        h_st32(pau + 0x1c, run);
        h_st32(dec + 0x20, 0);
    } else if (sym == 1) {
        /* End of subframe */
        int32_t icoef = (int16_t)h_le16(pau + 0x74);
        int32_t lim = (int32_t)h_le32(pci + 0x20);
        h_st16(pau + 0x20, 0);
        h_st32(pau + 0x28, 0xFFFFFFFFu);
        h_st32(pau + 0x2c, 0xFFFFFFFFu);
        h_st32(pau + 0x1c, (uint32_t)(lim - icoef - 1));
    } else {
        /* Normal Huffman run-level + 1 sign bit */
        uint32_t run_tbl_va = h_le32(pci + 0x18);
        uint32_t lvl_tbl_va = h_le32(pci + 0x1c);
        const uint8_t *rp = guest_ptr(g, run_tbl_va + (sym - 2u) * 2u, 2);
        const uint8_t *lp = guest_ptr(g, lvl_tbl_va + (sym - 2u) * 2u, 2);
        uint32_t rem;
        int32_t sign;
        if (!rp || !lp) { *bs = saved; return 0; }
        bs_refill(bs);
        if (bs->ttl < 1) { *bs = saved; return 0; }
        bs->ttl -= 1;
        rem = bits << (nbits & 31);
        sign = (int32_t)(rem >> 31) - 1;
        h_st32(pau + 0x1c, (uint32_t)h_le16(rp) & 0x7FFFFFFFu);
        h_st16(pau + 0x20, h_le16(lp));
        h_st32(pau + 0x24, (uint32_t)sign);
    }
    return 1;
}

/* int __stdcall prvDecodeRunLevel(void *dec, void *pci, uint32_t unused)  [ret 0xc] */
static int hook_prvDecodeRunLevel(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[4];
    uint8_t *dec, *ib, *pau;
    const uint8_t *pci;
    uint32_t look_fn;
    FastBs bs;

    if (!rd_stack(c->g, c->r[4], 4, st))
        return 0;
    dec = guest_span(c->g, st[1], 0x168);
    pci = guest_span(c->g, st[2], 0x24);
    if (!dec || !pci)
        return 0;
    if (h_le32(dec + 0x20) != 0)
        return 0;
    pau = guest_span(c->g, h_le32(dec), 0x318);
    if (!pau)
        return 0;
    ib = dec + 0x30;
    look_fn = h_le32(ib + 0x134);
    if (look_fn != ctx->look1_va && look_fn != ctx->look2_va)
        return 0;
    if (!bs_load(c->g, ib, &bs, 8))
        return 0;

    if (!runlvl_step(c->g, dec, pau, pci, &bs))
        return 0;
    bs_store(ib, &bs);

    c->r[0] = 0;
    c->r[4] += 16;
    c->eip = st[0];
    return 1;
}

/* int __stdcall auDecodeRunLevel(void *dec, void *pci, u32 a2, int32_t limit, u32 a4)  [ret 0x14] */
static int hook_auDecodeRunLevel(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[6];
    uint8_t *dec, *ib, *pau, *out_buf;
    const uint8_t *pci;
    uint32_t look_fn;
    int32_t limit;
    FastBs bs;

    if (!rd_stack(c->g, c->r[4], 6, st))
        return 0;
    dec = guest_span(c->g, st[1], 0x168);
    pci = guest_span(c->g, st[2], 0x24);
    limit = (int32_t)st[4];
    if (!dec || !pci || limit <= 0 || limit > 4096)
        return 0;
    pau = guest_span(c->g, h_le32(dec), 0x318);
    out_buf = guest_span(c->g, h_le32(pci), (size_t)limit * 2);
    if (!pau || !out_buf)
        return 0;
    ib = dec + 0x30;
    look_fn = h_le32(ib + 0x134);
    if (look_fn != ctx->look1_va && look_fn != ctx->look2_va)
        return 0;
    if (!bs_load(c->g, ib, &bs, 8))
        return 0;

    while ((int16_t)h_le16(pau + 0x74) < limit) {
        uint16_t sign16, lvl16, slvl;
        int16_t icoef, ncoef;
        int32_t pos;

        if (h_le32(dec + 0x20) != 0 || bs.cb < 8) {
            /* Resumable: flush bitstream state and fall back to x86 at current iCoef */
            bs_store(ib, &bs);
            return 0;
        }
        if (!runlvl_step(c->g, dec, pau, pci, &bs)) {
            bs_store(ib, &bs);
            return 0;
        }
        sign16 = h_le16(pau + 0x24);
        lvl16  = h_le16(pau + 0x20);
        slvl   = (uint16_t)((lvl16 ^ sign16) - sign16);
        h_st16(pau + 0x20, slvl);

        icoef = (int16_t)h_le16(pau + 0x74);
        pos = (int32_t)icoef + (int32_t)h_le32(pau + 0x1c);
        if (pos >= limit) {
            bs_store(ib, &bs);
            c->r[0] = 0x80040002u;
            c->r[4] += 24;
            c->eip = st[0];
            return 1;
        }
        if (pos < 0) {
            /* Should never happen; let x86 handle any weird negative index */
            bs_store(ib, &bs);
            return 0;
        }
        ncoef = (int16_t)(icoef + (int16_t)h_le16(pau + 0x1c));
        h_st16(pau + 0x74, (uint16_t)ncoef);
        h_st16(out_buf + (int32_t)ncoef * 2, slvl);
        h_st16(pau + 0x74, (uint16_t)(ncoef + 1));
        h_st32(dec + 0x20, 0);
    }

    bs_store(ib, &bs);
    c->r[0] = 0;
    c->r[4] += 24;
    c->eip = st[0];
    return 1;
}

/* ── 3. xgraphics.lib: XGSwizzle32_4x4 ─────────────────────── */

static void compute_swizzle_masks(uint32_t w, uint32_t h, uint32_t *u_mask, uint32_t *v_mask)
{
    uint32_t lw = (uint32_t)__builtin_ctz(w);
    uint32_t lh = (uint32_t)__builtin_ctz(h);
    uint32_t ml = lw < lh ? lw : lh;
    uint32_t sq = (1u << (2u * ml)) - 1u;
    uint32_t uf = (lw > lh) ? (~sq | 0x55555555u) : (sq & 0x55555555u);
    uint32_t vf = (lw < lh) ? (~sq | 0xAAAAAAAAu) : (sq & 0xAAAAAAAAu);
    uint32_t tot = (1u << (lw + lh)) - 1u;
    *u_mask = uf & tot;
    *v_mask = vf & tot;
}

/* void __stdcall XGSwizzle32_4x4(const void *src, void *dst, u32 w, u32 h)  [ret 0x10] */
static int hook_XGSwizzle32_4x4(X86 *c, void *user)
{
    uint32_t st[5];
    uint32_t src_va, dst_va, w, h, total_bytes;
    uint32_t u_mask, v_mask, u_step, v_step, u, v, stride;
    const uint8_t *src;
    uint8_t *dst;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 5, st))
        return 0;
    src_va = st[1];
    dst_va = st[2];
    w = st[3];
    h = st[4];
    if (w < 8 || h < 4 || w > 4096 || h > 4096)
        return 0;
    if ((w & (w - 1)) != 0 || (h & (h - 1)) != 0)
        return 0;
    total_bytes = w * h * 4u;
    src = guest_span(c->g, src_va, total_bytes);
    dst = guest_span(c->g, dst_va, total_bytes);
    if (!src || !dst)
        return 0;
    /* Guard against overlapping src/dst */
    if (src + total_bytes > dst && dst + total_bytes > src)
        return 0;

    compute_swizzle_masks(w, h, &u_mask, &v_mask);
    u_step = u_mask & 0xFFFFFFC0u;
    v_step = v_mask & 0xFFFFFFE0u;
    stride = w * 4u;
    u = 0;
    v = 0;

    do {
        do {
            uint8_t *d = dst + (u | v) * 4u;
            const uint8_t *r0 = src;
            const uint8_t *r1 = src + stride;
            const uint8_t *r2 = src + stride * 2u;
            const uint8_t *r3 = src + stride * 3u;
            memcpy(d + 0x00, r0 + 0x00, 8);
            memcpy(d + 0x08, r1 + 0x00, 8);
            memcpy(d + 0x10, r0 + 0x08, 8);
            memcpy(d + 0x18, r1 + 0x08, 8);
            memcpy(d + 0x20, r2 + 0x00, 8);
            memcpy(d + 0x28, r3 + 0x00, 8);
            memcpy(d + 0x30, r2 + 0x08, 8);
            memcpy(d + 0x38, r3 + 0x08, 8);
            memcpy(d + 0x40, r0 + 0x10, 8);
            memcpy(d + 0x48, r1 + 0x10, 8);
            memcpy(d + 0x50, r0 + 0x18, 8);
            memcpy(d + 0x58, r1 + 0x18, 8);
            memcpy(d + 0x60, r2 + 0x10, 8);
            memcpy(d + 0x68, r3 + 0x10, 8);
            memcpy(d + 0x70, r2 + 0x18, 8);
            memcpy(d + 0x78, r3 + 0x18, 8);
            src += 32;
            u = (u - u_step) & u_mask;
        } while (u != 0);
        src += stride * 3u;
        v = (v - v_step) & v_mask;
    } while (v != 0);

    c->r[4] += 20;
    c->eip = st[0];
    return 1;
}

/* ── Position-independent XDK byte signatures ──────────────── */
/* Wildcard bytes are encoded as -1 (int16_t) for clarity. */

static uint32_t sig_find(const uint8_t *buf, size_t len, uint32_t base_va,
                         const int16_t *pat, size_t plen)
{
    size_t i, j;
    uint8_t b0;
    if (len < plen || plen < 4)
        return 0;
    b0 = (uint8_t)pat[0];
    for (i = 0; i <= len - plen; ) {
        const uint8_t *hit = (const uint8_t *)memchr(buf + i, b0, len - plen - i + 1);
        if (!hit)
            return 0;
        i = (size_t)(hit - buf);
        for (j = 1; j < plen; j++) {
            if (pat[j] >= 0 && buf[i + j] != (uint8_t)pat[j])
                break;
        }
        if (j == plen)
            return base_va + (uint32_t)i;
        i++;
    }
    return 0;
}

#define W (-1)

/* auFFT_SSE (64 bytes, wildcarding call rel32 at +23..+26) */
static const int16_t SIG_FFT_SSE[] = {
    0x55, 0x8b, 0xec, 0x53, 0x56, 0x57, 0x8b, 0x75, 0x08, 0x8b, 0x4d, 0x0c, 0xf7, 0xc6, 0x0f, 0x00,
    0x00, 0x00, 0x74, 0x0c, 0x51, 0x56, 0xe8, W,    W,    W,    W,    0xe9, 0xd5, 0x01, 0x00, 0x00,
    0xbf, 0x02, 0x00, 0x00, 0x00, 0xd3, 0xe7, 0x8b, 0xcf, 0x83, 0xf9, 0x04, 0x0f, 0x8e, 0x66, 0x01,
    0x00, 0x00, 0x8b, 0xc7, 0xd1, 0xf8, 0x50, 0xdf, 0x04, 0x24, 0x58, 0xd9, 0xeb, 0xde, 0xf1, 0xd9
};

/* auInvDCT (112 bytes, wildcarding table pointer at +0x5e..+0x61) */
static const int16_t SIG_INV_DCT[] = {
    0x55, 0x8b, 0xec, 0x83, 0xec, 0x30, 0x8b, 0x45, 0x08, 0x83, 0x65, 0xf0, 0x00, 0x53, 0x56, 0x57,
    0x8b, 0x78, 0x60, 0x8b, 0xc7, 0x99, 0x2b, 0xc2, 0xd1, 0xf8, 0x83, 0xff, 0x01, 0x89, 0x7d, 0xdc,
    0x76, 0x0f, 0xff, 0x45, 0xf0, 0x8b, 0x4d, 0xf0, 0x8b, 0xd7, 0xd3, 0xea, 0x83, 0xfa, 0x01, 0x77,
    0xf1, 0x83, 0xff, 0x40, 0xd9, 0x45, 0x10, 0x8b, 0x5d, 0x0c, 0xdd, 0x55, 0xe0, 0x8d, 0x4c, 0xbb,
    0xfc, 0x8b, 0xf3, 0x89, 0x4d, 0xd4, 0x89, 0x4d, 0xec, 0x7c, 0x4c, 0x81, 0xff, 0x00, 0x08, 0x00,
    0x00, 0x7f, 0x44, 0xd9, 0x55, 0x10, 0x8b, 0xcf, 0xc1, 0xf9, 0x07, 0x8b, 0x14, 0x8d, W,    W,
    W,    W,    0xd8, 0x4a, 0x04, 0x8b, 0x4a, 0x14, 0xd9, 0x45, 0x10, 0x89, 0x4d, 0xe8, 0xd8, 0x0a
};

/* ibstrmLookForBits1 (128 bytes, wildcarding call rel32 at +0x50..+0x53) */
static const int16_t SIG_LOOK1[] = {
    0x55, 0x8b, 0xec, 0x56, 0x8b, 0x75, 0x08, 0x33, 0xc0, 0x83, 0x7e, 0x24, 0x18, 0x77, 0x49, 0x53,
    0x57, 0x8b, 0x56, 0x1c, 0x85, 0xd2, 0x7e, 0x24, 0xc1, 0x66, 0x20, 0x08, 0x8b, 0x4e, 0x18, 0x0f,
    0xb6, 0x19, 0x8b, 0x7e, 0x20, 0x83, 0x46, 0x24, 0x08, 0x0b, 0xdf, 0x41, 0x4a, 0x89, 0x5e, 0x20,
    0x89, 0x4e, 0x18, 0x89, 0x56, 0x1c, 0x83, 0x7e, 0x24, 0x18, 0x76, 0xd5, 0x83, 0x7e, 0x24, 0x18,
    0x5f, 0x5b, 0x77, 0x14, 0x83, 0x7e, 0x1c, 0x00, 0x7f, 0x0e, 0x8d, 0x45, 0x08, 0x50, 0x56, 0xe8,
    W,    W,    W,    W,    0x85, 0xc0, 0x7c, 0x24, 0x8b, 0x4e, 0x24, 0x8b, 0x55, 0x0c, 0x3b, 0xca,
    0x73, 0x02, 0x8b, 0xd1, 0x33, 0xc9, 0x8a, 0x4e, 0x24, 0x8b, 0x76, 0x20, 0x2a, 0xca, 0xd3, 0xee,
    0x6a, 0x20, 0x59, 0x2b, 0xca, 0xd3, 0xe6, 0x8b, 0x4d, 0x10, 0x89, 0x31, 0x5e, 0x5d, 0xc2, 0x0c
};

/* ibstrmLookForBits2 (132 bytes, wildcarding call rel32 at +0x50..+0x53) */
static const int16_t SIG_LOOK2[] = {
    0x55, 0x8b, 0xec, 0x56, 0x8b, 0x75, 0x08, 0x33, 0xc0, 0x83, 0x7e, 0x24, 0x18, 0x77, 0x49, 0x53,
    0x57, 0x8b, 0x56, 0x1c, 0x85, 0xd2, 0x7e, 0x24, 0xc1, 0x66, 0x20, 0x08, 0x8b, 0x4e, 0x18, 0x0f,
    0xb6, 0x19, 0x8b, 0x7e, 0x20, 0x83, 0x46, 0x24, 0x08, 0x0b, 0xdf, 0x41, 0x4a, 0x89, 0x5e, 0x20,
    0x89, 0x4e, 0x18, 0x89, 0x56, 0x1c, 0x83, 0x7e, 0x24, 0x18, 0x76, 0xd5, 0x83, 0x7e, 0x24, 0x18,
    0x5f, 0x5b, 0x77, 0x14, 0x83, 0x7e, 0x1c, 0x00, 0x7f, 0x0e, 0x8d, 0x45, 0x08, 0x50, 0x56, 0xe8,
    W,    W,    W,    W,    0x85, 0xc0, 0x7c, 0x27, 0x8b, 0x55, 0x0c, 0x39, 0x56, 0x24, 0x73, 0x07,
    0xb8, 0x04, 0x00, 0x04, 0x80, 0xeb, 0x18, 0x33, 0xc9, 0x8a, 0x4e, 0x24, 0x8b, 0x76, 0x20, 0x2a,
    0xca, 0xd3, 0xee, 0x6a, 0x20, 0x59, 0x2b, 0xca, 0xd3, 0xe6, 0x8b, 0x4d, 0x10, 0x89, 0x31, 0x5e,
    0x5d, 0xc2, 0x0c, 0x00
};

/* ibstrmFlushBits (112 bytes, wildcarding call rel32 at +0x50..+0x53) */
static const int16_t SIG_FLUSH[] = {
    0x55, 0x8b, 0xec, 0x56, 0x8b, 0x75, 0x08, 0x33, 0xc0, 0x83, 0x7e, 0x24, 0x18, 0x77, 0x49, 0x53,
    0x57, 0x8b, 0x56, 0x1c, 0x85, 0xd2, 0x7e, 0x24, 0xc1, 0x66, 0x20, 0x08, 0x8b, 0x4e, 0x18, 0x0f,
    0xb6, 0x19, 0x8b, 0x7e, 0x20, 0x83, 0x46, 0x24, 0x08, 0x0b, 0xdf, 0x41, 0x4a, 0x89, 0x5e, 0x20,
    0x89, 0x4e, 0x18, 0x89, 0x56, 0x1c, 0x83, 0x7e, 0x24, 0x18, 0x76, 0xd5, 0x83, 0x7e, 0x24, 0x18,
    0x5f, 0x5b, 0x77, 0x14, 0x83, 0x7e, 0x1c, 0x00, 0x7f, 0x0e, 0x8d, 0x45, 0x08, 0x50, 0x56, 0xe8,
    W,    W,    W,    W,    0x85, 0xc0, 0x7c, 0x15, 0x8b, 0x4e, 0x24, 0x39, 0x4d, 0x0c, 0x77, 0x08,
    0x2b, 0x4d, 0x0c, 0x89, 0x4e, 0x24, 0xeb, 0x05, 0xb8, 0x04, 0x00, 0x04, 0x80, 0x5e, 0x5d, 0xc2
};

/* ibstrmGetBits (112 bytes, wildcarding call rel32 at +0x19..+0x1c and mask table at +0x64..+0x67) */
static const int16_t SIG_GETBITS[] = {
    0x55, 0x8b, 0xec, 0x56, 0x8b, 0x75, 0x08, 0x83, 0x7e, 0x24, 0x18, 0x77, 0x18, 0x83, 0x7e, 0x1c,
    0x00, 0x7f, 0x12, 0x8d, 0x45, 0x08, 0x50, 0x56, 0xe8, W,    W,    W,    W,    0x85, 0xc0, 0x0f,
    0x8c, 0xb4, 0x00, 0x00, 0x00, 0x8b, 0x4e, 0x1c, 0x8b, 0x45, 0x0c, 0x8b, 0xd1, 0xc1, 0xe2, 0x03,
    0x3b, 0xd0, 0x73, 0x1a, 0x8b, 0x56, 0x24, 0x8d, 0x14, 0xca, 0x3b, 0xd0, 0x73, 0x10, 0x8b, 0x45,
    0x10, 0x83, 0x20, 0x00, 0xb8, 0x04, 0x00, 0x04, 0x80, 0xe9, 0x8b, 0x00, 0x00, 0x00, 0x8b, 0x56,
    0x24, 0x3b, 0xc2, 0x77, 0x1c, 0x8b, 0xca, 0x8b, 0x56, 0x20, 0x2b, 0xc8, 0xd3, 0xea, 0x89, 0x4e,
    0x24, 0x23, 0x14, 0x85, W,    W,    W,    W,    0x8b, 0x45, 0x10, 0x89, 0x10, 0x33, 0xc0, 0xeb
};

/* huffDecGet (64 bytes, no relocations) */
static const int16_t SIG_HUFF_DEC[] = {
    0x55, 0x8b, 0xec, 0x56, 0x8b, 0x75, 0x08, 0x8d, 0x45, 0x08, 0x50, 0x8b, 0x45, 0x0c, 0x6a, 0x17,
    0x50, 0xff, 0x90, 0x34, 0x01, 0x00, 0x00, 0x85, 0xc0, 0x89, 0x45, 0x0c, 0x0f, 0x8c, 0x9b, 0x00,
    0x00, 0x00, 0x8b, 0x45, 0x08, 0x53, 0x57, 0x6a, 0x05, 0x8b, 0xf8, 0x5b, 0xba, 0x00, 0x80, 0x00,
    0x00, 0x8b, 0xcf, 0xc1, 0xe9, 0x1e, 0x8d, 0x34, 0x4e, 0x0f, 0xb7, 0x0e, 0x85, 0xca, 0x75, 0x44
};

/* prvDecodeRunLevel (64 bytes, no relocations in first 64 bytes) */
static const int16_t SIG_RUN_LVL[] = {
    0x55, 0x8b, 0xec, 0x83, 0xec, 0x0c, 0x53, 0x56, 0x57, 0x8b, 0x7d, 0x08, 0x8b, 0x4f, 0x20, 0x8b,
    0x37, 0x33, 0xc0, 0x3b, 0xc8, 0x89, 0x45, 0xf4, 0x89, 0x45, 0xfc, 0x74, 0x0a, 0x83, 0xf9, 0x03,
    0x74, 0x48, 0xe9, 0x29, 0x01, 0x00, 0x00, 0x8b, 0x5d, 0x0c, 0x8d, 0x4d, 0xf4, 0x51, 0x8d, 0x4d,
    0xfc, 0x51, 0x8d, 0x4d, 0x08, 0x8d, 0x47, 0x30, 0x51, 0x50, 0xff, 0x73, 0x14, 0x89, 0x45, 0xf8
};

/* auDecodeRunLevel (64 bytes, wildcarding call rel32 at +0x1c..+0x1f) */
static const int16_t SIG_RUN_LVL_LOOP[] = {
    0x55, 0x8b, 0xec, 0x8b, 0x45, 0x0c, 0x53, 0x8b, 0x18, 0x56, 0x57, 0x8b, 0x7d, 0x08, 0x8b, 0x37,
    0x33, 0xc0, 0xeb, 0x52, 0xff, 0x75, 0x18, 0xff, 0x75, 0x0c, 0x57, 0xe8, W,    W,    W,    W,
    0x85, 0xc0, 0x7c, 0x52, 0x33, 0xc9, 0x66, 0x8b, 0x4e, 0x24, 0x33, 0xd2, 0x66, 0x8b, 0x56, 0x20,
    0x66, 0x33, 0xd1, 0x2b, 0xd1, 0x66, 0x89, 0x56, 0x20, 0x66, 0x8b, 0x56, 0x74, 0x0f, 0xbf, 0xca
};

/* XGSwizzle32_4x4 (112 bytes; +0x06..+0x1b wildcarded for ComputeSwizzleMasks calling conv & rel32) */
static const int16_t SIG_SWIZ32[] = {
    0x55, 0x8b, 0xec, 0x83, 0xec, 0x0c, W,    W,    W,    W,    W,    W,    W,    W,    W,    W,
    W,    W,    W,    W,    W,    W,    W,    W,    W,    W,    W,    W,    0x8b, 0x45, 0xfc, 0x83,
    0xe0, 0xc0, 0x89, 0x45, 0xf4, 0x8b, 0x45, 0x14, 0x83, 0xe0, 0xe0, 0x89, 0x45, 0xf8, 0x8b, 0x75,
    0x08, 0x8b, 0x7d, 0x0c, 0x8b, 0x55, 0x10, 0x33, 0xdb, 0x33, 0xc9, 0xc1, 0xe2, 0x02, 0x8b, 0xff,
    0x8b, 0xc3, 0x0f, 0x10, 0x06, 0x0f, 0x10, 0x66, 0x10, 0x0f, 0x10, 0x14, 0x16, 0x0f, 0x10, 0x74,
    0x16, 0x10, 0x0f, 0x28, 0xc8, 0x0f, 0x28, 0xec, 0x8d, 0x34, 0x56, 0x0b, 0xc1, 0x0f, 0x16, 0xc2,
    0x0f, 0x12, 0xd1, 0x0f, 0x16, 0xe6, 0x0f, 0x12, 0xf5, 0x0f, 0x10, 0x0e, 0x0f, 0x10, 0x6e, 0x10
};

#undef W

#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

int xdk_hooks_scan_xbe(const Guest *g, int (*add_hook)(uint32_t eip, JitHookFn fn, void *user))
{
    const uint8_t *hdr;
    uint32_t nsec, sh_va, i;
    int installed = 0;

    memset(&s_ctx, 0, sizeof s_ctx);
    hdr = guest_span(g, 0x00010000u, 0x180);
    if (!hdr || memcmp(hdr, "XBEH", 4) != 0)
        return 0;
    nsec = h_le32(hdr + 0x11C);
    sh_va = h_le32(hdr + 0x120);
    if (nsec == 0 || nsec > 256)
        return 0;

    for (i = 0; i < nsec; i++) {
        const uint8_t *sh = guest_span(g, sh_va + i * 56u, 56);
        uint32_t flags, va, vsz, rsz, scan_sz;
        const uint8_t *sec;
        if (!sh)
            continue;
        flags = h_le32(sh + 0);
        va    = h_le32(sh + 4);
        vsz   = h_le32(sh + 8);
        rsz   = h_le32(sh + 16);
        if (!(flags & 4u)) /* executable sections only */
            continue;
        scan_sz = rsz && rsz < vsz ? rsz : vsz;
        if (scan_sz < 64)
            continue;
        sec = guest_span(g, va, scan_sz);
        if (!sec)
            continue;

        if (!s_ctx.fft_va)
            s_ctx.fft_va = sig_find(sec, scan_sz, va, SIG_FFT_SSE, ARRAY_LEN(SIG_FFT_SSE));
        if (!s_ctx.mdct_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_INV_DCT, ARRAY_LEN(SIG_INV_DCT));
            if (m) {
                s_ctx.mdct_va = m;
                s_ctx.mdct_tbl_va = h_le32(sec + (m - va) + 0x5e);
            }
        }
        if (!s_ctx.look1_va)
            s_ctx.look1_va = sig_find(sec, scan_sz, va, SIG_LOOK1, ARRAY_LEN(SIG_LOOK1));
        if (!s_ctx.look2_va)
            s_ctx.look2_va = sig_find(sec, scan_sz, va, SIG_LOOK2, ARRAY_LEN(SIG_LOOK2));
        if (!s_ctx.flush_va)
            s_ctx.flush_va = sig_find(sec, scan_sz, va, SIG_FLUSH, ARRAY_LEN(SIG_FLUSH));
        if (!s_ctx.getbits_va)
            s_ctx.getbits_va = sig_find(sec, scan_sz, va, SIG_GETBITS, ARRAY_LEN(SIG_GETBITS));
        if (!s_ctx.huff_va)
            s_ctx.huff_va = sig_find(sec, scan_sz, va, SIG_HUFF_DEC, ARRAY_LEN(SIG_HUFF_DEC));
        if (!s_ctx.runlvl_va)
            s_ctx.runlvl_va = sig_find(sec, scan_sz, va, SIG_RUN_LVL, ARRAY_LEN(SIG_RUN_LVL));
        if (!s_ctx.runlvl_loop_va)
            s_ctx.runlvl_loop_va = sig_find(sec, scan_sz, va, SIG_RUN_LVL_LOOP, ARRAY_LEN(SIG_RUN_LVL_LOOP));
        if (!s_ctx.swiz32_va)
            s_ctx.swiz32_va = sig_find(sec, scan_sz, va, SIG_SWIZ32, ARRAY_LEN(SIG_SWIZ32));
    }

#define REG(va_field, fn) do { \
    if (s_ctx.va_field && add_hook(s_ctx.va_field, fn, &s_ctx) >= 0) \
        installed++; \
} while (0)

    REG(fft_va, hook_auFFT_SSE);
    if (s_ctx.fft_va && s_ctx.mdct_tbl_va)
        REG(mdct_va, hook_auInvDCT);
    REG(look1_va, hook_ibstrmLook1);
    REG(look2_va, hook_ibstrmLook2);
    REG(flush_va, hook_ibstrmFlush);
    REG(getbits_va, hook_ibstrmGetBits);
    if (s_ctx.look1_va || s_ctx.look2_va) {
        REG(huff_va, hook_huffDecGet);
        REG(runlvl_va, hook_prvDecodeRunLevel);
        REG(runlvl_loop_va, hook_auDecodeRunLevel);
    }
    REG(swiz32_va, hook_XGSwizzle32_4x4);
#undef REG

    if (installed) {
        fprintf(stderr, "[xdk-hooks] installed %d native hooks: "
                "fft=%08X mdct=%08X(tbl=%08X) look=%08X/%08X flush=%08X getb=%08X "
                "huff=%08X runlvl=%08X/%08X swiz32=%08X\n",
                installed, s_ctx.fft_va, s_ctx.mdct_va, s_ctx.mdct_tbl_va,
                s_ctx.look1_va, s_ctx.look2_va, s_ctx.flush_va, s_ctx.getbits_va,
                s_ctx.huff_va, s_ctx.runlvl_va, s_ctx.runlvl_loop_va, s_ctx.swiz32_va);
    }
    return installed;
}
