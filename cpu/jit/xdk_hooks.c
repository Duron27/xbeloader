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
    uint32_t bink_yuv32_va;
    uint32_t bink_dst0_va, bink_dst1_va;
    uint32_t bink_y0_va, bink_y1_va, bink_u_va, bink_v_va;
    uint32_t bink_bu_va, bink_gu_va, bink_gv_va, bink_rv_va;
    uint32_t bink_ksub_va, bink_kmul_va, bink_ksat_va;
    uint32_t bink_skip_va, bink_skip_loop_va, bink_skip_done_va;
    uint32_t bink_idct_put_va, bink_idct_put2x_va, bink_idct_add_va;
    uint32_t bink_qintra_va, bink_qinter_va;
    uint32_t wma_save_hist_va, wma_stereo_va;
    uint32_t wma_invquant_va, wma_iq_tbl_va, wma_recon_stereo_va;
    uint32_t d3d_push_transp_va, d3d_matmul_va, d3dx_matmul_va;
    uint32_t d3d_inv4x4_va, d3d_flush_vtx_va, d3d_stream_tbl_va;
    uint32_t crt_ftol2_va, crt_stricmp_va;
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

#if defined(__XSDK__)   /* 360 only for now: not yet checked on PS4/desktop */
/* ── 4. binkxbox.lib: YUV420 -> 32-bit XRGB MMX blitter ────── */

static inline uint32_t bink_clamp_u8(int32_t v)
{
    return v <= 0 ? 0u : (v >= 255 ? 255u : (uint32_t)v);
}

/* void __stdcall BinkYUV32(u32 n_quads)  [ret 4] */
static int hook_BinkYUV32(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[2];
    uint32_t n_quads, n_pairs;
    uint8_t *p_dst0, *p_dst1, *p_y0, *p_y1, *p_u, *p_v;
    uint32_t dst0_va, dst1_va, y0_va, y1_va, u_va, v_va;
    uint8_t *dst0, *dst1;
    const uint8_t *y0, *y1, *u, *v;
    const uint8_t *bu_lut, *gu_lut, *gv_lut, *rv_lut;
    const uint8_t *pk_sub, *pk_mul, *pk_sat;
    uint16_t ksub;
    int16_t kmul, ksat;
    static uint16_t s_ksub = 0xFFFFu;
    static int16_t s_kmul = 0;
    static int16_t s_ylut[256];
    uint32_t j;

    if (!rd_stack(c->g, c->r[4], 2, st))
        return 0;
    n_quads = st[1];
    if (n_quads == 0 || n_quads > 4096u)
        return 0;

    p_dst0 = guest_span(c->g, ctx->bink_dst0_va, 4);
    p_dst1 = guest_span(c->g, ctx->bink_dst1_va, 4);
    p_y0   = guest_span(c->g, ctx->bink_y0_va, 4);
    p_y1   = guest_span(c->g, ctx->bink_y1_va, 4);
    p_u    = guest_span(c->g, ctx->bink_u_va, 4);
    p_v    = guest_span(c->g, ctx->bink_v_va, 4);
    pk_sub = guest_span(c->g, ctx->bink_ksub_va, 8);
    pk_mul = guest_span(c->g, ctx->bink_kmul_va, 8);
    pk_sat = guest_span(c->g, ctx->bink_ksat_va, 8);
    bu_lut = guest_span(c->g, ctx->bink_bu_va, 1024);
    gu_lut = guest_span(c->g, ctx->bink_gu_va, 1024);
    gv_lut = guest_span(c->g, ctx->bink_gv_va, 1024);
    rv_lut = guest_span(c->g, ctx->bink_rv_va, 1024);
    if (!p_dst0 || !p_dst1 || !p_y0 || !p_y1 || !p_u || !p_v
        || !pk_sub || !pk_mul || !pk_sat || !bu_lut || !gu_lut || !gv_lut || !rv_lut)
        return 0;

    ksub = h_le16(pk_sub);
    kmul = (int16_t)h_le16(pk_mul);
    ksat = (int16_t)h_le16(pk_sat);
    if (ksat != 32512)
        return 0;
    if (ksub != s_ksub || kmul != s_kmul) {
        int yv;
        for (yv = 0; yv < 256; yv++) {
            uint16_t ys = (uint16_t)(yv > (int)ksub ? (yv - (int)ksub) : 0);
            int16_t ysh = (int16_t)(ys << 2);
            s_ylut[yv] = (int16_t)(((int32_t)ysh * (int32_t)kmul) >> 16);
        }
        s_ksub = ksub;
        s_kmul = kmul;
    }

    dst0_va = h_le32(p_dst0);
    dst1_va = h_le32(p_dst1);
    y0_va   = h_le32(p_y0);
    y1_va   = h_le32(p_y1);
    u_va    = h_le32(p_u);
    v_va    = h_le32(p_v);

    n_pairs = n_quads * 2u;
    dst0 = guest_span(c->g, dst0_va, (size_t)n_quads * 16u);
    dst1 = guest_span(c->g, dst1_va, (size_t)n_quads * 16u);
    y0   = guest_span(c->g, y0_va, (size_t)n_quads * 4u);
    y1   = guest_span(c->g, y1_va, (size_t)n_quads * 4u);
    u    = guest_span(c->g, u_va, (size_t)n_pairs);
    v    = guest_span(c->g, v_va, (size_t)n_pairs);
    if (!dst0 || !dst1 || !y0 || !y1 || !u || !v)
        return 0;

    for (j = 0; j < n_pairs; j++) {
        uint32_t uv = (uint32_t)u[j] * 4u;
        uint32_t vv = (uint32_t)v[j] * 4u;
        int32_t bu0 = (int16_t)h_le16(bu_lut + uv);
        int32_t bu1 = (int16_t)h_le16(bu_lut + uv + 2u);
        int32_t g0  = (int16_t)((uint16_t)h_le16(gu_lut + uv) + (uint16_t)h_le16(gv_lut + vv));
        int32_t g1  = (int16_t)((uint16_t)h_le16(gu_lut + uv + 2u) + (uint16_t)h_le16(gv_lut + vv + 2u));
        int32_t rv0 = (int16_t)h_le16(rv_lut + vv);
        int32_t rv1 = (int16_t)h_le16(rv_lut + vv + 2u);
        int32_t ya, yb;
        uint32_t p0, p1;

        ya = s_ylut[y0[2u * j]];
        yb = s_ylut[y0[2u * j + 1u]];
        p0 = bink_clamp_u8(ya + bu0) | (bink_clamp_u8(ya + g0) << 8) | (bink_clamp_u8(ya + rv0) << 16);
        p1 = bink_clamp_u8(yb + bu1) | (bink_clamp_u8(yb + g1) << 8) | (bink_clamp_u8(yb + rv1) << 16);
        h_st32(dst0 + 8u * j, p0);
        h_st32(dst0 + 8u * j + 4u, p1);

        ya = s_ylut[y1[2u * j]];
        yb = s_ylut[y1[2u * j + 1u]];
        p0 = bink_clamp_u8(ya + bu0) | (bink_clamp_u8(ya + g0) << 8) | (bink_clamp_u8(ya + rv0) << 16);
        p1 = bink_clamp_u8(yb + bu1) | (bink_clamp_u8(yb + g1) << 8) | (bink_clamp_u8(yb + rv1) << 16);
        h_st32(dst1 + 8u * j, p0);
        h_st32(dst1 + 8u * j + 4u, p1);
    }

    h_st32(p_dst0, dst0_va + n_quads * 16u);
    h_st32(p_dst1, dst1_va + n_quads * 16u);
    h_st32(p_y0,   y0_va   + n_quads * 4u);
    h_st32(p_y1,   y1_va   + n_quads * 4u);
    h_st32(p_u,    u_va    + n_pairs);
    h_st32(p_v,    v_va    + n_pairs);

    c->fempty = 0xFF;
    c->r[0] = dst1_va + n_quads * 16u;
    c->r[2] = y1_va + n_quads * 4u;
    c->r[4] += 8;
    c->eip = st[0];
    return 1;
}

/* ── 5. binkxbox.lib: DecodePlane skipped 8x8 block run & IDCT ─ */

/* Mid-loop hook at DecodePlane case 0 (8x8 previous-plane copy). Coalesces any
 * consecutive type-0 (skip) blocks in the current block row into 8 memcpy calls
 * and jumps directly to the next non-zero block or row epilogue. */
static int hook_BinkSkipRun(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t ebp = c->r[5];
    uint8_t *frm;
    uint32_t bt_va, prev_va, bx, dst_va, step, rem;
    int32_t stride;
    uint32_t max_extra, extra = 0, count, nbytes, rem_new, bx_new;
    size_t span;
    uint8_t *dst;
    const uint8_t *prev;

    if (ebp < 0x190u)
        return 0;
    frm = guest_span(c->g, ebp - 0x190u, 0x1c0u);
    if (!frm)
        return 0;

    bt_va   = h_le32(frm + 0x000);          /* [ebp - 0x190] */
    prev_va = h_le32(frm + 0x174);          /* [ebp - 0x1c]  */
    bx      = h_le32(frm + 0x17c);          /* [ebp - 0x14]  */
    dst_va  = h_le32(frm + 0x198);          /* [ebp + 0x08]  */
    stride  = (int32_t)h_le32(frm + 0x1a8); /* [ebp + 0x18]  */
    step    = h_le32(frm + 0x1b4);          /* [ebp + 0x24]  */
    rem     = h_le32(frm + 0x1bc);          /* [ebp + 0x2c]  */

    if (rem < 8u || (rem & 7u) != 0 || rem > 4096u || stride <= 0 || stride > 4096)
        return 0;

    max_extra = (rem >> 3) - 1u;
    if (max_extra > 0) {
        const uint8_t *bt = guest_span(c->g, bt_va, max_extra);
        if (bt) {
            while (extra < max_extra && bt[extra] == 0)
                extra++;
        }
    }

    count  = 1u + extra;
    nbytes = count * 8u;
    span   = (size_t)stride * 7u + nbytes;
    dst    = guest_span(c->g, dst_va, span);
    prev   = guest_span(c->g, prev_va, span);
    if (!dst || !prev)
        return 0;

    if (dst != prev) {
        uint32_t r;
        int overlap = (dst > prev && (size_t)(dst - prev) < span)
                   || (prev > dst && (size_t)(prev - dst) < span);
        if (overlap) {
            for (r = 0; r < 8u; r++)
                memmove(dst + (size_t)r * (uint32_t)stride,
                        prev + (size_t)r * (uint32_t)stride, nbytes);
        } else {
            for (r = 0; r < 8u; r++)
                memcpy(dst + (size_t)r * (uint32_t)stride,
                       prev + (size_t)r * (uint32_t)stride, nbytes);
        }
    }

    rem_new = rem - nbytes;
    bx_new  = bx + count * step;

    h_st32(frm + 0x000, bt_va + extra);
    h_st32(frm + 0x174, prev_va + nbytes);
    h_st32(frm + 0x17c, bx_new);
    h_st32(frm + 0x198, dst_va + nbytes);
    h_st32(frm + 0x1b8, prev_va + (count - 1u) * 8u);
    h_st32(frm + 0x1bc, rem_new);

    c->r[0] = h_le32(frm + 0x140);          /* eax = [ebp - 0x50] */
    c->r[1] = 8u;                           /* ecx = 8 */
    c->r[2] = rem_new;                      /* edx = rem_new */
    c->r[3] = bx_new;                       /* ebx = bx_new */
    c->r[6] = (uint32_t)stride;             /* esi = [ebp + 0x18] */
    c->r[7] = h_le32(frm + 0x188);          /* edi = [ebp - 0x08] */
    c->eip  = rem_new ? ctx->bink_skip_loop_va : ctx->bink_skip_done_va;
    return 1;
}

/* Exact Bink AAN integer 8x8 2D IDCT (11-bit fixed-point dequant + col/row). */
static void bink_idct_cols(const uint8_t *blk_le, const uint8_t *q_le, int32_t tmp[64])
{
    int col;
    for (col = 0; col < 8; col++) {
        int16_t s0 = (int16_t)h_le16(blk_le + (0 * 8 + col) * 2);
        int16_t s1 = (int16_t)h_le16(blk_le + (1 * 8 + col) * 2);
        int16_t s2 = (int16_t)h_le16(blk_le + (2 * 8 + col) * 2);
        int16_t s3 = (int16_t)h_le16(blk_le + (3 * 8 + col) * 2);
        int16_t s4 = (int16_t)h_le16(blk_le + (4 * 8 + col) * 2);
        int16_t s5 = (int16_t)h_le16(blk_le + (5 * 8 + col) * 2);
        int16_t s6 = (int16_t)h_le16(blk_le + (6 * 8 + col) * 2);
        int16_t s7 = (int16_t)h_le16(blk_le + (7 * 8 + col) * 2);
        int32_t a0 = ((int32_t)s0 * (int32_t)h_le32(q_le + (0 * 8 + col) * 4)) >> 11;
        if ((s1 | s2 | s3 | s4 | s5 | s6 | s7) == 0) {
            tmp[0 * 8 + col] = a0; tmp[1 * 8 + col] = a0;
            tmp[2 * 8 + col] = a0; tmp[3 * 8 + col] = a0;
            tmp[4 * 8 + col] = a0; tmp[5 * 8 + col] = a0;
            tmp[6 * 8 + col] = a0; tmp[7 * 8 + col] = a0;
        } else {
            int32_t a1 = ((int32_t)s1 * (int32_t)h_le32(q_le + (1 * 8 + col) * 4)) >> 11;
            int32_t a2 = ((int32_t)s2 * (int32_t)h_le32(q_le + (2 * 8 + col) * 4)) >> 11;
            int32_t a3 = ((int32_t)s3 * (int32_t)h_le32(q_le + (3 * 8 + col) * 4)) >> 11;
            int32_t a4 = ((int32_t)s4 * (int32_t)h_le32(q_le + (4 * 8 + col) * 4)) >> 11;
            int32_t a5 = ((int32_t)s5 * (int32_t)h_le32(q_le + (5 * 8 + col) * 4)) >> 11;
            int32_t a6 = ((int32_t)s6 * (int32_t)h_le32(q_le + (6 * 8 + col) * 4)) >> 11;
            int32_t a7 = ((int32_t)s7 * (int32_t)h_le32(q_le + (7 * 8 + col) * 4)) >> 11;

            int32_t b0 = a0 + a4;
            int32_t b1 = a0 - a4;
            int32_t b2 = a2 + a6;
            int32_t b3 = (((a2 - a6) * 2896) >> 11) - b2;

            int32_t t0 = b0 + b2;
            int32_t t3 = b0 - b2;
            int32_t t1 = b1 + b3;
            int32_t t2 = b1 - b3;

            int32_t z1 = a5 + a3;
            int32_t z2 = a5 - a3;
            int32_t z3 = a1 + a7;
            int32_t z4 = a1 - a7;

            int32_t u0 = z1 + z3;
            int32_t u1 = ((z4 + z2) * 3784) >> 11;
            int32_t u2 = ((z2 * -5352) >> 11) - u0 + u1;
            int32_t u3 = (((z3 - z1) * 2896) >> 11) - u2;
            int32_t u4 = ((z4 * 2217) >> 11) - u1 + u3;

            tmp[0 * 8 + col] = t0 + u0;
            tmp[7 * 8 + col] = t0 - u0;
            tmp[1 * 8 + col] = t1 + u2;
            tmp[6 * 8 + col] = t1 - u2;
            tmp[2 * 8 + col] = t2 + u3;
            tmp[5 * 8 + col] = t2 - u3;
            tmp[3 * 8 + col] = t3 - u4;
            tmp[4 * 8 + col] = t3 + u4;
        }
    }
}

static inline void bink_idct_row(const int32_t *r, uint8_t out[8])
{
    int32_t b0 = r[0] + r[4];
    int32_t b1 = r[0] - r[4];
    int32_t b2 = r[2] + r[6];
    int32_t b3 = (((r[2] - r[6]) * 2896) >> 11) - b2;

    int32_t t0 = b0 + b2;
    int32_t t3 = b0 - b2;
    int32_t t1 = b1 + b3;
    int32_t t2 = b1 - b3;

    int32_t z1 = r[5] + r[3];
    int32_t z2 = r[5] - r[3];
    int32_t z3 = r[1] + r[7];
    int32_t z4 = r[1] - r[7];

    int32_t u0 = z1 + z3;
    int32_t u1 = ((z4 + z2) * 3784) >> 11;
    int32_t u2 = ((z2 * -5352) >> 11) - u0 + u1;
    int32_t u3 = (((z3 - z1) * 2896) >> 11) - u2;
    int32_t u4 = ((z4 * 2217) >> 11) - u1 + u3;

    out[0] = (uint8_t)((t0 + u0 + 0x7f) >> 8);
    out[1] = (uint8_t)((t1 + u2 + 0x7f) >> 8);
    out[2] = (uint8_t)((t2 + u3 + 0x7f) >> 8);
    out[3] = (uint8_t)((t3 - u4 + 0x7f) >> 8);
    out[4] = (uint8_t)((t3 + u4 + 0x7f) >> 8);
    out[5] = (uint8_t)((t2 - u3 + 0x7f) >> 8);
    out[6] = (uint8_t)((t1 - u2 + 0x7f) >> 8);
    out[7] = (uint8_t)((t0 - u0 + 0x7f) >> 8);
}

/* void __stdcall BinkIDCT_put(u8 *dst, i32 pitch, i16 *blk, u32 qidx) [ret 16] */
static int hook_BinkIDCT_put(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[5];
    int32_t pitch, tmp[64];
    uint8_t *dst;
    const uint8_t *blk, *q;
    int row;

    if (!rd_stack(c->g, c->r[4], 5, st))
        return 0;
    pitch = (int32_t)st[2];
    if (pitch <= 0 || pitch > 4096 || st[4] >= 32u)
        return 0;
    dst = guest_span(c->g, st[1], (size_t)pitch * 7u + 8u);
    blk = guest_span(c->g, st[3], 128u);
    q   = guest_span(c->g, ctx->bink_qintra_va + (st[4] << 8), 256u);
    if (!dst || !blk || !q)
        return 0;

    bink_idct_cols(blk, q, tmp);
    for (row = 0; row < 8; row++)
        bink_idct_row(tmp + row * 8, dst + (size_t)row * (uint32_t)pitch);

    c->r[4] += 20;
    c->eip = st[0];
    return 1;
}

/* void __stdcall BinkIDCT_put2x(u8 *dst, i32 pitch, i16 *blk, u32 qidx) [ret 16] */
static int hook_BinkIDCT_put2x(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[5];
    int32_t pitch, tmp[64];
    uint8_t *dst;
    const uint8_t *blk, *q;
    int row;

    if (!rd_stack(c->g, c->r[4], 5, st))
        return 0;
    pitch = (int32_t)st[2];
    if (pitch <= 0 || pitch > 4096 || st[4] >= 32u)
        return 0;
    dst = guest_span(c->g, st[1], (size_t)pitch * 15u + 16u);
    blk = guest_span(c->g, st[3], 128u);
    q   = guest_span(c->g, ctx->bink_qintra_va + (st[4] << 8), 256u);
    if (!dst || !blk || !q)
        return 0;

    bink_idct_cols(blk, q, tmp);
    for (row = 0; row < 8; row++) {
        uint8_t p[8], d16[16];
        int k;
        bink_idct_row(tmp + row * 8, p);
        for (k = 0; k < 8; k++) {
            d16[2 * k]     = p[k];
            d16[2 * k + 1] = p[k];
        }
        memcpy(dst + (size_t)(2 * row)     * (uint32_t)pitch, d16, 16);
        memcpy(dst + (size_t)(2 * row + 1) * (uint32_t)pitch, d16, 16);
    }

    c->r[4] += 20;
    c->eip = st[0];
    return 1;
}

/* void __stdcall BinkIDCT_add(u8 *dst, i32 pitch, i16 *blk, u32 qidx, u8 *pred) [ret 20] */
static int hook_BinkIDCT_add(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[6];
    int32_t pitch, tmp[64];
    uint8_t *dst;
    const uint8_t *blk, *q, *pred;
    int row;

    if (!rd_stack(c->g, c->r[4], 6, st))
        return 0;
    pitch = (int32_t)st[2];
    if (pitch <= 0 || pitch > 4096 || st[4] >= 32u)
        return 0;
    dst  = guest_span(c->g, st[1], (size_t)pitch * 7u + 8u);
    blk  = guest_span(c->g, st[3], 128u);
    q    = guest_span(c->g, ctx->bink_qinter_va + (st[4] << 8), 256u);
    pred = guest_span(c->g, st[5], 64u);
    if (!dst || !blk || !q || !pred)
        return 0;

    bink_idct_cols(blk, q, tmp);
    for (row = 0; row < 8; row++) {
        uint8_t p[8];
        uint8_t *d = dst + (size_t)row * (uint32_t)pitch;
        const uint8_t *pr = pred + row * 8;
        int k;
        bink_idct_row(tmp + row * 8, p);
        for (k = 0; k < 8; k++)
            d[k] = (uint8_t)(p[k] + pr[k]);
    }

    c->r[4] += 24;
    c->eip = st[0];
    return 1;
}

/* ── 6. wmadec.lib: auSaveHistoryMono & auStereoLoop ───────── */

/* HRESULT __stdcall auSaveHistoryMono(CAudioObject *pau, PerChannelInfo *ppcinfo, Bool) [ret 12] */
static int hook_auSaveHistoryMono(X86 *c, void *user)
{
    uint32_t st[4];
    const uint8_t *pau;
    uint8_t *ppcinfo;
    uint32_t c_chan, stride_bytes, esi_va, edi_va, edx_va, psign_va;
    int32_t half_len, limit2, c_saved, n1, n2, q1, q2, ntot;
    const uint8_t *win_base, *src1_base = NULL, *src2_base = NULL;
    uint8_t *out, *psign;
    uint32_t mask = 0;
    int g, k;
    (void)user;

    if (((c->fcw >> 10) & 3u) != 0)
        return 0;
    if (!rd_stack(c->g, c->r[4], 4, st))
        return 0;
    pau     = guest_span(c->g, st[1], 0x430u);
    ppcinfo = guest_span(c->g, st[2], 0x48u);
    if (!pau || !ppcinfo)
        return 0;

    c_chan   = h_le16(pau + 0x58);
    half_len = (int32_t)h_le32(pau + 0xa0);
    limit2   = (int32_t)h_le32(pau + 0x398);
    esi_va   = h_le32(pau + 0x42c);
    c_saved  = (int16_t)h_le16(ppcinfo + 0x38);
    edi_va   = h_le32(ppcinfo + 0x3c);
    edx_va   = h_le32(ppcinfo + 0x40);
    psign_va = h_le32(ppcinfo + 0x44);

    if (c_chan == 0 || c_chan > 8u)
        return 0;
    stride_bytes = c_chan * 2u;

    n1 = half_len * 3 - c_saved;
    if (n1 < 0) n1 = 0;
    if (n1 & 15)
        return 0;
    q1 = n1 >> 4;
    c_saved += n1;

    n2 = limit2 - c_saved;
    if (n2 < 0) n2 = 0;
    if (n2 & 15)
        return 0;
    q2 = n2 >> 4;
    c_saved += q2; /* matches wmadec.lib 0x703c4 (adds q2, not n2) */

    ntot = n1 + n2;
    if (ntot > 16384)
        return 0;

    if (ntot > 0) {
        if (esi_va < (uint32_t)ntot * 4u || edi_va < (uint32_t)n1 * 4u)
            return 0;
        win_base = guest_span(c->g, esi_va - (uint32_t)ntot * 4u, (size_t)ntot * 4u);
        if (n1 > 0)
            src1_base = guest_span(c->g, edi_va - (uint32_t)n1 * 4u, (size_t)n1 * 4u);
        if (n2 > 0)
            src2_base = guest_span(c->g, edi_va - (uint32_t)n1 * 4u, (size_t)n2 * 4u);
        out   = guest_span(c->g, edx_va, (size_t)(ntot - 1) * stride_bytes + 2u);
        psign = guest_span(c->g, psign_va, (size_t)(q1 + q2) * 2u);
        if (!win_base || (n1 > 0 && !src1_base) || (n2 > 0 && !src2_base) || !out || !psign)
            return 0;

        {
            const uint8_t *wp = win_base + (size_t)ntot * 4u;
            const uint8_t *sp1 = src1_base ? src1_base + (size_t)n1 * 4u : NULL;
            const uint8_t *sp2 = src2_base;
            for (g = 0; g < q1; g++) {
                for (k = 0; k < 16; k++) {
                    float prod;
                    int32_t v;
                    wp -= 4;
                    sp1 -= 4;
                    prod = h_f32(wp) * h_f32(sp1);
                    if (prod >= 65535.0f) v = 65535;
                    else if (prod <= -65536.0f) v = -65536;
                    else {
                        v = (int32_t)lrintf(prod);
                        if (v < -65536) v = -65536;
                        else if (v > 65535) v = 65535;
                    }
                    h_st16(out, (uint16_t)(v & 0xFFFF));
                    out += stride_bytes;
                    mask = (mask << 1) | ((uint32_t)v >> 31);
                }
                h_st16(psign, (uint16_t)mask);
                psign += 2;
            }
            for (g = 0; g < q2; g++) {
                for (k = 0; k < 16; k++) {
                    float prod;
                    int32_t v;
                    wp -= 4;
                    prod = (-h_f32(wp)) * h_f32(sp2);
                    sp2 += 4;
                    if (prod >= 65535.0f) v = 65535;
                    else if (prod <= -65536.0f) v = -65536;
                    else {
                        v = (int32_t)lrintf(prod);
                        if (v < -65536) v = -65536;
                        else if (v > 65535) v = 65535;
                    }
                    h_st16(out, (uint16_t)(v & 0xFFFF));
                    out += stride_bytes;
                    mask = (mask << 1) | ((uint32_t)v >> 31);
                }
                h_st16(psign, (uint16_t)mask);
                psign += 2;
            }
        }
    }

    h_st16(ppcinfo + 0x38, (uint16_t)c_saved);
    c->r[0] = 0;
    c->r[4] += 16;
    c->eip = st[0];
    return 1;
}

/* Mid-function hook for wmadec.lib M/S stereo sum-diff loop (L=L+R, R=L-R). */
static int hook_auStereoLoop(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    const uint8_t *pau, *pch;
    int32_t n, i;
    uint32_t l_va, r_va;
    uint8_t *lp, *rp;

    if (c->r[7] != 0)
        return 0;
    pau = guest_span(c->g, c->r[6], 0x32cu);
    pch = guest_span(c->g, c->r[0], 0xa4u);
    if (!pau || !pch)
        return 0;
    n    = (int32_t)h_le32(pau + 0x328);
    l_va = h_le32(pch + 0x30);
    r_va = h_le32(pch + 0xa0);
    if (n > 8192)
        return 0;
    if (n > 0) {
        lp = guest_span(c->g, l_va, (size_t)n * 4u);
        rp = guest_span(c->g, r_va, (size_t)n * 4u);
        if (!lp || !rp)
            return 0;
        for (i = 0; i < n; i++) {
            float l = h_f32(lp + (size_t)i * 4u);
            float r = h_f32(rp + (size_t)i * 4u);
            h_stf32(lp + (size_t)i * 4u, l + r);
            h_stf32(rp + (size_t)i * 4u, l - r);
        }
        c->r[0] = r_va + (uint32_t)n * 4u;
        c->r[1] = l_va + (uint32_t)n * 4u;
        c->r[2] = 0;
    } else {
        c->r[0] = r_va;
        c->r[1] = l_va;
        c->r[2] = (uint32_t)n;
    }
    c->eip = ctx->wma_stereo_va + 0x30u;
    return 1;
}

/* Helper matching wmadec.lib 0x6EBFD: weight factor scale for band `band`. */
static inline int wma_iq_weight(float quant_step, const uint8_t *wf, int32_t max_wf,
                                const uint8_t *iq_tbl, int32_t band, float *out_w)
{
    int32_t idx = max_wf - (int32_t)h_le32(wf + (size_t)band * 4u);
    int32_t d;
    if (idx < 0)
        return 0;
    if (idx >= 72)
        idx = 71;
    d = 1 << (idx >> 2);
    *out_w = (h_f32(iq_tbl + (size_t)idx * 4u) / (float)d) * quant_step;
    return 1;
}

/* HRESULT __stdcall prvInverseQuantizeHighRate(CAudioObject *pau, void *dec,
 *                                              PerChannelInfo *ppcinfo, u32 a3) [ret 16] */
static int hook_prvInverseQuantizeHighRate(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[5];
    uint8_t *pau, *dec, *ib, *out_buf;
    const uint8_t *ppcinfo, *bark, *wf, *iq_tbl, *nbands_p;
    uint32_t look_fn, out_va, sf_idx, bark_va, wf_va;
    int32_t edi_sz, denom, scale, shift, ratio, rlog, nbands, lim_m1, band_end;
    int32_t subframe_len, max_wf, band, low_cut, high_cut;
    int16_t icoef;
    float quant_step, w = 0.0f;
    FastBs bs;

    if (!rd_stack(c->g, c->r[4], 5, st))
        return 0;
    pau     = guest_span(c->g, st[1], 0x3f8u);
    dec     = guest_span(c->g, st[2], 0x168u);
    ppcinfo = guest_span(c->g, st[3], 0x38u);
    if (!pau || !dec || !ppcinfo)
        return 0;

    /* Must use the standard prvDecodeRunLevel callback and clean decoder state. */
    if (h_le32(pau + 0x3f4) != ctx->runlvl_va || h_le32(dec + 0x20) != 0)
        return 0;
    ib = dec + 0x30;
    look_fn = h_le32(ib + 0x134);
    if (look_fn != ctx->look1_va && look_fn != ctx->look2_va)
        return 0;
    if (!bs_load(c->g, ib, &bs, 8))
        return 0;

    edi_sz = (int32_t)h_le32(pau + 0x7c);
    sf_idx = h_le32(pau + 0x70);
    if (sf_idx >= 32u)
        return 0;
    denom = (int32_t)h_le32(pau + 0x178 + sf_idx * 4u);
    if (edi_sz <= 0 || denom <= 0) {
        c->r[0] = 0x80040002u;
        c->r[4] += 20;
        c->eip = st[0];
        return 1;
    }

    subframe_len = (int32_t)h_le32(pau + 0x60);
    if (subframe_len <= 0 || subframe_len > 4096)
        return 0;
    out_va = h_le32(ppcinfo + 0x30);
    out_buf = guest_span(c->g, out_va, (size_t)subframe_len * 4u);
    iq_tbl = guest_span(c->g, ctx->wma_iq_tbl_va, 72u * 4u);
    if (!out_buf || !iq_tbl)
        return 0;

    scale = (int32_t)((uint32_t)edi_sz << 12) / denom;
    shift = 0;
    if ((uint32_t)scale > 1u) {
        do { shift++; } while (((uint32_t)scale >> (shift & 31)) > 1u);
    }

    ratio = (int32_t)h_le32(pau + 0x31c) / edi_sz;
    rlog = 0;
    if ((uint32_t)ratio > 1u) {
        do { rlog++; } while (((uint32_t)ratio >> (rlog & 31)) > 1u);
    }
    if (rlog < 0 || rlog > 16)
        return 0;

    nbands_p = guest_span(c->g, h_le32(pau + 0x3ac) + (uint32_t)rlog * 4u, 4u);
    if (!nbands_p)
        return 0;
    nbands = (int32_t)h_le32(nbands_p);
    if (nbands <= 0 || nbands > 26)
        return 0;
    bark_va = h_le32(pau + 0x3b0) + (uint32_t)rlog * 0x68u;
    bark = guest_span(c->g, bark_va, (size_t)(nbands + 1) * 4u);
    wf_va = h_le32(ppcinfo + 0x04);
    wf = guest_span(c->g, wf_va, (size_t)(nbands + 1) * 4u);
    if (!bark || !wf)
        return 0;

    quant_step = h_f32(pau);
    max_wf = (int32_t)h_le32(ppcinfo + 0x34);
    h_st16(pau + 0x20, 0);
    lim_m1 = (int32_t)h_le32(ppcinfo + 0x20) - 1;
    h_st32(pau + 0x28, (uint32_t)lim_m1);
    band_end = -1;
    h_st32(pau + 0x2c, 0xFFFFFFFFu);

    band = 0;
    icoef = (int16_t)h_le16(pau + 0x74);
    {
        int32_t sc = ((int32_t)icoef * scale) >> 12;
        while (band < nbands && sc >= (int32_t)h_le32(bark + (size_t)(band + 1) * 4u))
            band++;
    }

    if (bs.cb < 8 || !runlvl_step(c->g, dec, pau, ppcinfo, &bs)) {
        bs_store(ib, &bs);
        return 0;
    }
    icoef = (int16_t)(icoef + (int16_t)h_le16(pau + 0x1c) + 1);
    h_st16(pau + 0x74, (uint16_t)icoef);
    lim_m1 = (int32_t)h_le32(pau + 0x28);

    while ((int32_t)icoef < lim_m1 && band < nbands) {
        int32_t sc = ((int32_t)icoef * scale) >> 12;
        float val;
        while (band < nbands && sc >= (int32_t)h_le32(bark + (size_t)(band + 1) * 4u))
            band++;
        if (band >= nbands)
            break;

        band_end = (int32_t)h_le32(pau + 0x2c);
        if ((int32_t)icoef == band_end) {
            val = (float)(int16_t)h_le16(pau + 0x20) * w;
            if (!wma_iq_weight(quant_step, wf, max_wf, iq_tbl, band, &w)) {
                bs_store(ib, &bs);
                return 0;
            }
        } else {
            if (!wma_iq_weight(quant_step, wf, max_wf, iq_tbl, band, &w)) {
                bs_store(ib, &bs);
                return 0;
            }
            val = (float)(int16_t)h_le16(pau + 0x20) * w;
        }

        {
            int32_t bnext = (int32_t)h_le32(bark + (size_t)(band + 1) * 4u);
            if (shift > 12)
                band_end = ((1 << (shift - 13)) + bnext) >> (shift - 12);
            else
                band_end = bnext << (12 - shift);
            band_end--;
            if (band_end > lim_m1)
                band_end = lim_m1;
            h_st32(pau + 0x2c, (uint32_t)band_end);
        }

        for (;;) {
            if ((uint32_t)(int32_t)icoef >= (uint32_t)subframe_len) {
                bs_store(ib, &bs);
                return 0;
            }
            if (h_le32(pau + 0x24) != 0)
                val = -val;
            h_stf32(out_buf + (size_t)(int32_t)icoef * 4u, val);

            if (h_le32(dec + 0x20) != 0 || bs.cb < 8 || !runlvl_step(c->g, dec, pau, ppcinfo, &bs)) {
                bs_store(ib, &bs);
                return 0;
            }
            icoef = (int16_t)(icoef + (int16_t)h_le16(pau + 0x1c) + 1);
            h_st16(pau + 0x74, (uint16_t)icoef);
            band_end = (int32_t)h_le32(pau + 0x2c);
            if ((int32_t)icoef >= band_end)
                break;
            val = (float)(int16_t)h_le16(pau + 0x20) * w;
        }
        band++;
        lim_m1 = (int32_t)h_le32(pau + 0x28);
    }

    if ((int32_t)icoef == (int32_t)h_le32(pau + 0x28)) {
        float val;
        if ((int32_t)icoef >= (int32_t)h_le32(pau + 0x2c)) {
            int32_t sc = ((int32_t)icoef * scale) >> 12;
            while (band - 1 < nbands && band >= 0 && band <= nbands
                   && sc >= (int32_t)h_le32(bark + (size_t)band * 4u))
                band++;
            band--;
            if (band >= 0 && band <= nbands) {
                if (!wma_iq_weight(quant_step, wf, max_wf, iq_tbl, band, &w)) {
                    bs_store(ib, &bs);
                    return 0;
                }
            }
        }
        if ((uint32_t)(int32_t)icoef >= (uint32_t)subframe_len) {
            bs_store(ib, &bs);
            return 0;
        }
        val = (float)(int16_t)h_le16(pau + 0x20) * w;
        if (h_le32(pau + 0x24) != 0)
            val = -val;
        h_stf32(out_buf + (size_t)(int32_t)icoef * 4u, val);
    }

    low_cut = (int32_t)h_le32(pau + 0x324);
    if (low_cut > 0) {
        if (low_cut > subframe_len) low_cut = subframe_len;
        memset(out_buf, 0, (size_t)low_cut * 4u);
    }
    high_cut = (int32_t)h_le32(pau + 0x328);
    if (high_cut >= 0 && high_cut < subframe_len)
        memset(out_buf + (size_t)high_cut * 4u, 0, (size_t)(subframe_len - high_cut) * 4u);

    bs_store(ib, &bs);
    c->r[0] = 0;
    c->r[4] += 20;
    c->eip = st[0];
    return 1;
}

static inline int16_t wma_sat16(int32_t v)
{
    if (v < -32768) return -32768;
    if (v >  32767) return  32767;
    return (int16_t)v;
}

/* HRESULT __stdcall auReconStereo_SSE(CAudioObject *pau, int16_t *dst,
 *                                     int16_t *pcSampleGet, u32 a3) [ret 16] */
static int hook_auReconStereo_SSE(X86 *c, void *user)
{
    uint32_t st[5];
    uint8_t *pau, *pc0, *pc_get, *dst = NULL;
    uint32_t pc0_va, srcL_va, srcR_va, hist_va, dst_va, win_va;
    uint32_t hist0_base, psignL_base, hist1_base, psignR_base;
    int32_t half_len, lim1, lim2, c_recon, req, target;
    int32_t n1, n2, n3, ntot, c1, c2, idxL = 0, idxR = 0;
    const uint8_t *win = NULL, *hist = NULL, *psignL = NULL, *psignR = NULL;
    const uint8_t *srcL1 = NULL, *srcR1 = NULL, *srcL23 = NULL, *srcR23 = NULL;
    (void)user;

    if (((c->fcw >> 10) & 3u) != 0 || ((c->mxcsr >> 13) & 3u) != 0)
        return 0;
    if (!rd_stack(c->g, c->r[4], 5, st))
        return 0;
    pau    = guest_span(c->g, st[1], 0x430u);
    pc_get = guest_span(c->g, st[3], 2u);
    if (!pau || !pc_get)
        return 0;
    if (h_le16(pau + 0x58) != 2u)
        return 0;

    pc0_va = h_le32(pau + 0x3a0);
    pc0 = guest_span(c->g, pc0_va, 0xc0u);
    if (!pc0)
        return 0;

    half_len = (int32_t)h_le32(pau + 0xa0);
    lim1     = (int32_t)h_le32(pau + 0x390);
    lim2     = (int32_t)h_le32(pau + 0x394);
    win_va   = h_le32(pau + 0x428);
    srcL_va  = h_le32(pc0 + 0x3c);
    srcR_va  = h_le32(pc0 + 0xac);
    c_recon  = (int16_t)h_le16(pc0 + 0x38);
    hist_va  = h_le32(pc0 + 0x48);
    dst_va   = st[2];
    req      = (int16_t)h_le16(pc_get);
    if (req < 0 || req > 8192)
        return 0;
    target = c_recon + req;

    n1 = 0;
    if (c_recon < half_len) {
        int32_t end1 = half_len < target ? half_len : target;
        if (end1 > c_recon) n1 = end1 - c_recon;
    }
    c1 = c_recon + n1;
    n2 = 0;
    if (c1 < lim1) {
        int32_t end2 = lim1 < target ? lim1 : target;
        if (end2 > c1) n2 = end2 - c1;
    }
    c2 = c1 + n2;
    n3 = 0;
    if (c2 < lim2) {
        int32_t end3 = lim2 < target ? lim2 : target;
        if (end3 > c2) n3 = end3 - c2;
    }
    if ((n1 & 15) != 0 || (n2 & 15) != 0)
        return 0;
    ntot = n1 + n2 + n3;

    if (n1 + n2 > 0) {
        int32_t q12 = (n1 + n2) >> 4;
        hist0_base  = h_le32(pc0 + 0x40);
        psignL_base = h_le32(pc0 + 0x44);
        hist1_base  = h_le32(pc0 + 0xb0);
        psignR_base = h_le32(pc0 + 0xb4);
        idxL = (int32_t)(hist_va - hist0_base) >> 2;
        idxR = ((int32_t)(hist_va - hist1_base) + 2) >> 2;
        if (idxL < 0 || idxR < 0 || (idxL & 15) != 0 || (idxR & 15) != 0)
            return 0;
        win    = guest_span(c->g, win_va, (size_t)(n1 + n2) * 4u);
        hist   = guest_span(c->g, hist_va, (size_t)(n1 + n2) * 4u);
        psignL = guest_span(c->g, psignL_base + (uint32_t)(idxL >> 4) * 2u, (size_t)q12 * 2u);
        psignR = guest_span(c->g, psignR_base + (uint32_t)(idxR >> 4) * 2u, (size_t)q12 * 2u);
        if (!win || !hist || !psignL || !psignR)
            return 0;
    }
    if (n1 > 0) {
        srcL1 = guest_span(c->g, srcL_va, (size_t)n1 * 4u);
        srcR1 = guest_span(c->g, srcR_va, (size_t)n1 * 4u);
        if (!srcL1 || !srcR1)
            return 0;
    }
    if (n2 + n3 > 0) {
        uint32_t sL_after1 = srcL_va + (uint32_t)n1 * 4u;
        uint32_t sR_after1 = srcR_va + (uint32_t)n1 * 4u;
        uint32_t back = (uint32_t)(n2 + n3) * 4u;
        if (sL_after1 < back || sR_after1 < back)
            return 0;
        srcL23 = guest_span(c->g, sL_after1 - back, back);
        srcR23 = guest_span(c->g, sR_after1 - back, back);
        if (!srcL23 || !srcR23)
            return 0;
    }
    if (ntot > 0) {
        dst = guest_span(c->g, dst_va, (size_t)ntot * 4u);
        if (!dst)
            return 0;
    }

    {
        uint8_t *dp = dst;
        const uint8_t *wp = win;
        const uint8_t *hp = hist;
        const uint8_t *pSL = psignL;
        const uint8_t *pSR = psignR;
        const uint8_t *sL = srcL1;
        const uint8_t *sR = srcR1;
        int g, k;

        /* Phase 1: forward window + forward src + history */
        for (g = 0; g < (n1 >> 4); g++) {
            uint32_t mL = h_le16(pSL); pSL += 2;
            uint32_t mR = h_le16(pSR); pSR += 2;
            for (k = 0; k < 16; k++) {
                float wf = h_f32(wp); wp += 4;
                int32_t hL = (int32_t)((uint32_t)h_le16(hp)     | ((mL & 0x8000u) ? 0xFFFF0000u : 0u));
                int32_t hR = (int32_t)((uint32_t)h_le16(hp + 2) | ((mR & 0x8000u) ? 0xFFFF0000u : 0u));
                int32_t vL = (int32_t)lrintf(wf * h_f32(sL)) + hL;
                int32_t vR = (int32_t)lrintf(wf * h_f32(sR)) + hR;
                mL <<= 1; mR <<= 1;
                hp += 4; sL += 4; sR += 4;
                h_st16(dp,     (uint16_t)wma_sat16(vL));
                h_st16(dp + 2, (uint16_t)wma_sat16(vR));
                dp += 4;
            }
        }

        /* Phase 2: forward window + backward src + history */
        if (n2 + n3 > 0) {
            sL = srcL23 + (size_t)(n2 + n3) * 4u;
            sR = srcR23 + (size_t)(n2 + n3) * 4u;
        }
        for (g = 0; g < (n2 >> 4); g++) {
            uint32_t mL = h_le16(pSL); pSL += 2;
            uint32_t mR = h_le16(pSR); pSR += 2;
            for (k = 0; k < 16; k++) {
                float wf = h_f32(wp); wp += 4;
                int32_t hL = (int32_t)((uint32_t)h_le16(hp)     | ((mL & 0x8000u) ? 0xFFFF0000u : 0u));
                int32_t hR = (int32_t)((uint32_t)h_le16(hp + 2) | ((mR & 0x8000u) ? 0xFFFF0000u : 0u));
                int32_t vL, vR;
                sL -= 4; sR -= 4;
                vL = (int32_t)lrintf(wf * h_f32(sL)) + hL;
                vR = (int32_t)lrintf(wf * h_f32(sR)) + hR;
                mL <<= 1; mR <<= 1;
                hp += 4;
                h_st16(dp,     (uint16_t)wma_sat16(vL));
                h_st16(dp + 2, (uint16_t)wma_sat16(vR));
                dp += 4;
            }
        }

        /* Phase 3: backward src, no window, no history */
        for (k = 0; k < n3; k++) {
            int32_t vL, vR;
            sL -= 4; sR -= 4;
            vL = (int32_t)lrintf(h_f32(sL));
            vR = (int32_t)lrintf(h_f32(sR));
            h_st16(dp,     (uint16_t)wma_sat16(vL));
            h_st16(dp + 2, (uint16_t)wma_sat16(vR));
            dp += 4;
        }
    }

    srcL_va = srcL_va + (uint32_t)n1 * 4u - (uint32_t)(n2 + n3) * 4u;
    srcR_va = srcR_va + (uint32_t)n1 * 4u - (uint32_t)(n2 + n3) * 4u;
    hist_va += (uint32_t)(n1 + n2) * 4u;
    win_va  += (uint32_t)(n1 + n2) * 4u;
    c_recon += ntot;

    h_st16(pc_get, (uint16_t)ntot);
    h_st32(pc0 + 0x3c, srcL_va);
    h_st16(pc0 + 0x38, (uint16_t)c_recon);
    h_st32(pc0 + 0x48, hist_va);
    h_st32(pc0 + 0xac, srcR_va);
    h_st16(pc0 + 0xa8, (uint16_t)c_recon);
    h_st32(pc0 + 0xb8, hist_va + 2u);
    h_st32(pau + 0x428, win_va);

    /* auReconStereo_SSE executes emms before returning */
    c->fempty = 0xFF;
    c->fint_ok = 0;
    c->fpu_top = 0;
    c->r[0] = 0;
    c->r[4] += 20;
    c->eip = st[0];
    return 1;
}

/* ── 5. d3d8.lib / d3dx8.lib: matrix & pushbuffer hot helpers ─ */

/* void D3D::PushTranspose4x4(eax=dst_pb, edx=method_hdr, ecx=src_mat) [ret] */
static int hook_D3D_PushTranspose4x4(X86 *c, void *user)
{
    uint32_t retaddr;
    uint32_t dst_va = c->r[0], hdr = c->r[2], src_va = c->r[1];
    const uint8_t *src;
    uint8_t *dst;
    uint32_t m[16];
    int i;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 1, &retaddr))
        return 0;
    src = guest_span(c->g, src_va, 64);
    dst = guest_span(c->g, dst_va, 68);
    if (!src || !dst)
        return 0;

    /* Copy raw 32-bit LE guest words directly (no endian swap needed). */
    memcpy(m, src, 64);
    h_st32(dst, hdr);
    for (i = 0; i < 4; i++) {
        memcpy(dst + 4 + i * 16 + 0,  &m[0 + i],  4);
        memcpy(dst + 4 + i * 16 + 4,  &m[4 + i],  4);
        memcpy(dst + 4 + i * 16 + 8,  &m[8 + i],  4);
        memcpy(dst + 4 + i * 16 + 12, &m[12 + i], 4);
    }

    c->r[2] = h_le32(src + 0x2c);
    c->r[1] = h_le32(src + 0x3c);
    c->r[4] += 4;
    c->eip = retaddr;
    return 1;
}

/* Shared core for D3D::MatrixProduct4x4 (void) and D3DXMatrixMultiply (returns dst).
 * Signature: __stdcall(float *dst, const float *A, const float *B) [ret 12] */
static inline int d3d_matmul4x4_core(X86 *c, int ret_dst)
{
    uint32_t st[4];
    const uint8_t *pa, *pb;
    uint8_t *pd;
    union { uint32_t u[32]; float f[32]; } in;
    union { uint32_t u[16]; float f[16]; } out;
    int i, r, col;

    if (!rd_stack(c->g, c->r[4], 4, st))
        return 0;
    if ((st[1] | st[2] | st[3]) & 15u) /* original uses movaps */
        return 0;
    pd = guest_span(c->g, st[1], 64);
    pa = guest_span(c->g, st[2], 64);
    pb = guest_span(c->g, st[3], 64);
    if (!pd || !pa || !pb)
        return 0;

    /* Batch all integer loads/swaps before float reads to avoid Xenon LHS stalls. */
    for (i = 0; i < 16; i++)
        in.u[i] = h_le32(pa + i * 4);
    for (i = 0; i < 16; i++)
        in.u[16 + i] = h_le32(pb + i * 4);

    for (r = 0; r < 4; r++) {
        float a0 = in.f[r * 4 + 0];
        float a1 = in.f[r * 4 + 1];
        float a2 = in.f[r * 4 + 2];
        float a3 = in.f[r * 4 + 3];
        for (col = 0; col < 4; col++) {
            out.f[r * 4 + col] = a0 * in.f[16 + 0 + col]
                               + a1 * in.f[16 + 4 + col]
                               + a2 * in.f[16 + 8 + col]
                               + a3 * in.f[16 + 12 + col];
        }
    }

    for (i = 0; i < 16; i++)
        h_st32(pd + i * 4, out.u[i]);

    c->r[0] = ret_dst ? st[1] : st[2];
    c->r[1] = st[1];
    c->r[4] += 16;
    c->eip = st[0];
    return 1;
}

static int hook_D3D_MatrixProduct4x4(X86 *c, void *user)
{
    (void)user;
    return d3d_matmul4x4_core(c, 0);
}

static int hook_D3DXMatrixMultiply(X86 *c, void *user)
{
    (void)user;
    return d3d_matmul4x4_core(c, 1);
}

/* int D3D::Inverse4x4(eax=src, edx=dst, [esp+4]=bDivideByDet) [ret 4]
 * Returns 0 on success, -1 if det == 0.
 * When bDivideByDet != 0: dst = M^-1.
 * When bDivideByDet == 0: dst = sign(det) * adj(M) = |det| * M^-1. */
static int hook_D3D_Inverse4x4(X86 *c, void *user)
{
    uint32_t st[2];
    const uint8_t *ps;
    uint8_t *pd;
    union { uint32_t u[16]; float f[16]; } in, out;
    const float *a = in.f;
    float s0, s1, s2, s3, s4, s5, c0, c1, c2, c3, c4, c5, det;
    int i;
    (void)user;

    if (!rd_stack(c->g, c->r[4], 2, st))
        return 0;
    ps = guest_span(c->g, c->r[0], 64);
    pd = guest_span(c->g, c->r[2], 64);
    if (!ps || !pd)
        return 0;

    for (i = 0; i < 16; i++)
        in.u[i] = h_le32(ps + i * 4);

    s0 = a[0] * a[5]  - a[1] * a[4];
    s1 = a[0] * a[6]  - a[2] * a[4];
    s2 = a[0] * a[7]  - a[3] * a[4];
    s3 = a[1] * a[6]  - a[2] * a[5];
    s4 = a[1] * a[7]  - a[3] * a[5];
    s5 = a[2] * a[7]  - a[3] * a[6];

    c5 = a[10] * a[15] - a[11] * a[14];
    c4 = a[9]  * a[15] - a[11] * a[13];
    c3 = a[9]  * a[14] - a[10] * a[13];
    c2 = a[8]  * a[15] - a[11] * a[12];
    c1 = a[8]  * a[14] - a[10] * a[12];
    c0 = a[8]  * a[13] - a[9]  * a[12];

    det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    if (det == 0.0f) {
        c->r[0] = 0xFFFFFFFFu;
        c->r[4] += 8;
        c->eip = st[0];
        return 1;
    }

    out.f[0]  =  a[5] * c5 - a[6] * c4 + a[7] * c3;
    out.f[1]  = -a[1] * c5 + a[2] * c4 - a[3] * c3;
    out.f[2]  =  a[13] * s5 - a[14] * s4 + a[15] * s3;
    out.f[3]  = -a[9]  * s5 + a[10] * s4 - a[11] * s3;

    out.f[4]  = -a[4] * c5 + a[6] * c2 - a[7] * c1;
    out.f[5]  =  a[0] * c5 - a[2] * c2 + a[3] * c1;
    out.f[6]  = -a[12] * s5 + a[14] * s2 - a[15] * s1;
    out.f[7]  =  a[8]  * s5 - a[10] * s2 + a[11] * s1;

    out.f[8]  =  a[4] * c4 - a[5] * c2 + a[7] * c0;
    out.f[9]  = -a[0] * c4 + a[1] * c2 - a[3] * c0;
    out.f[10] =  a[12] * s4 - a[13] * s2 + a[15] * s0;
    out.f[11] = -a[8]  * s4 + a[9]  * s2 - a[11] * s0;

    out.f[12] = -a[4] * c3 + a[5] * c1 - a[6] * c0;
    out.f[13] =  a[0] * c3 - a[1] * c1 + a[2] * c0;
    out.f[14] = -a[12] * s3 + a[13] * s1 - a[14] * s0;
    out.f[15] =  a[8]  * s3 - a[9]  * s1 + a[10] * s0;

    if (st[1] != 0) {
        float inv_det = 1.0f / det;
        for (i = 0; i < 16; i++)
            out.f[i] *= inv_det;
        for (i = 0; i < 16; i++)
            h_st32(pd + i * 4, out.u[i]);
    } else {
        uint32_t det_u;
        memcpy(&det_u, &det, 4);
        det_u &= 0x80000000u;
        for (i = 0; i < 16; i++)
            h_st32(pd + i * 4, out.u[i] ^ det_u);
    }

    c->r[0] = 0;
    c->r[4] += 8;
    c->eip = st[0];
    return 1;
}

/* d3d8.lib: vertex array offset push loop (BaseVertexIndex == 0 fast path) + epilogue [ret 8] */
static int hook_D3D_FlushVtxOffsets(X86 *c, void *user)
{
    const XdkCtx *ctx = (const XdkCtx *)user;
    uint32_t st[8];
    uint32_t out[32];
    const uint8_t *slot_map, *stream_tbl;
    uint8_t *dev, *pb = NULL;
    uint32_t vdecl_va, dev_va, pb_va = c->r[1];
    int i, n = 0;

    if (c->r[3] != 0) /* ebx must be 0 */
        return 0;
    if (!rd_stack(c->g, c->r[4], 8, st))
        return 0;
    vdecl_va = st[4]; /* [esp + 0x10] */
    dev_va   = st[7]; /* [esp + 0x1c] */

    slot_map   = guest_span(c->g, c->r[5], 16);
    stream_tbl = guest_span(c->g, ctx->d3d_stream_tbl_va, 16u * 12u);
    dev        = guest_span(c->g, dev_va, 4);
    if (!slot_map || !stream_tbl || !dev)
        return 0;

    for (i = 0; i < 16; i++) {
        uint32_t d_va = vdecl_va + ((uint32_t)slot_map[i] << 4);
        const uint8_t *d = guest_span(c->g, d_va, 0x20);
        if (!d)
            return 0;
        if (h_le32(d + 0x1c) != 2u) {
            uint32_t strm = h_le32(d + 0x14);
            const uint8_t *se;
            uint32_t vb_va;
            if (strm >= 16u)
                return 0;
            se = stream_tbl + strm * 12u;
            vb_va = h_le32(se + 8);
            if (vb_va != 0) {
                const uint8_t *vb = guest_span(c->g, vb_va, 8);
                if (!vb)
                    return 0;
                out[n++] = 0x41720u + ((uint32_t)i << 2);
                out[n++] = h_le32(vb + 4) + h_le32(d + 0x18) + h_le32(se + 4);
            }
        }
    }

    if (n > 0) {
        pb = guest_span(c->g, pb_va, (size_t)n * 4u);
        if (!pb)
            return 0;
        for (i = 0; i < n; i++)
            h_st32(pb + i * 4, out[i]);
        pb_va += (uint32_t)n * 4u;
    }

    h_st32(dev, pb_va);
    c->r[6] = st[0]; /* pop esi */
    c->r[5] = st[1]; /* pop ebp */
    c->r[7] = st[2]; /* pop edi */
    c->r[3] = st[3]; /* pop ebx */
    c->r[0] = dev_va;
    c->r[1] = pb_va;
    c->r[4] += 36u;
    c->eip = st[6];  /* [esp + 0x18] */
    return 1;
}

/* Standard MSVC 7.0 CRT _ftol2: pops ST(0) and truncates toward zero into EDX:EAX. */
static int hook_CRT_ftol2(X86 *c, void *user)
{
    uint32_t ret, top = c->fpu_top & 7u;
    double v;
    int64_t r;
    (void)user;
    if ((c->fcw & 0x0C00u) != 0u)
        return 0;
    if (c->fempty & (1u << top))
        return 0;
    v = c->st[top];
    if (!(v >= -9223372036854774784.0 && v <= 9223372036854774784.0))
        return 0;
    if (!rd_stack(c->g, c->r[4], 1, &ret))
        return 0;
    r = (int64_t)v;
    c->fempty |= (uint8_t)(1u << top);
    c->fint_ok &= (uint8_t)~(1u << top);
    c->fpu_top = (top + 1u) & 7u;
    c->r[0] = (uint32_t)(uint64_t)r;
    c->r[2] = (uint32_t)((uint64_t)r >> 32);
    c->r[4] += 4u;
    c->eip = ret;
    return 1;
}

/* Standard MSVC 7.0 CRT _stricmp(s1, s2): ASCII case-insensitive string compare. */
static int hook_CRT_stricmp(X86 *c, void *user)
{
    uint32_t st[3], va1, va2;
    (void)user;
    if (!rd_stack(c->g, c->r[4], 3, st))
        return 0;
    va1 = st[1];
    va2 = st[2];
    for (;;) {
        const uint8_t *p1 = guest_ptr(c->g, va1, 1);
        const uint8_t *p2 = guest_ptr(c->g, va2, 1);
        uint32_t r1 = 4096u - (va1 & 4095u);
        uint32_t r2 = 4096u - (va2 & 4095u);
        uint32_t n = r1 < r2 ? r1 : r2;
        if (!p1 || !p2)
            return 0;
        if (va1 + n < va1 || va2 + n < va2)
            return 0;
        va1 += n;
        va2 += n;
        while (n--) {
            uint8_t c1 = *p1++, c2 = *p2++;
            if (c1 != c2) {
                uint8_t l1 = (c1 >= 'A' && c1 <= 'Z') ? (uint8_t)(c1 + 32u) : c1;
                uint8_t l2 = (c2 >= 'A' && c2 <= 'Z') ? (uint8_t)(c2 + 32u) : c2;
                if (l1 != l2) {
                    c->r[0] = (l1 < l2) ? 0xFFFFFFFFu : 1u;
                    c->r[4] += 4u;
                    c->eip = st[0];
                    return 1;
                }
            } else if (c1 == 0u) {
                c->r[0] = 0u;
                c->r[4] += 4u;
                c->eip = st[0];
                return 1;
            }
        }
    }
}
#endif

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

#if defined(__XSDK__)   /* 360 only for now: not yet checked on PS4/desktop */
/* binkxbox.lib YUV420 -> 32-bit XRGB MMX blitter (312 bytes, wildcarded globals/LUTs) */
static const int16_t SIG_BINK_YUV32[] = {
    0x53, 0x55, 0x56, 0x57, 0x8b, 0x3d, W,    W,    W,    W,    0x8b, 0x15, W,    W,    W,    W,
    0x8b, 0x2d, W,    W,    W,    W,    0x8b, 0x1d, W,    W,    W,    W,    0x8b, 0x44, 0x24, 0x14,
    0xc1, 0xe0, 0x04, 0x03, 0xc7, 0xa3, W,    W,    W,    W,    0x0f, 0x6f, 0x3d, W,    W,    W,
    W,    0x0f, 0x6e, 0x22, 0x0f, 0xef, 0xc0, 0x33, 0xc0, 0x83, 0xc2, 0x04, 0x8a, 0x45, 0x00, 0x0f,
    0x60, 0xe0, 0x0f, 0x6e, 0x14, 0x85, W,    W,    W,    W,    0x0f, 0x6e, 0x0c, 0x85, W,    W,
    W,    W,    0x8a, 0x45, 0x01, 0x83, 0xc5, 0x02, 0x0f, 0xd9, 0x25, W,    W,    W,    W,    0x0f,
    0x6e, 0x34, 0x85, W,    W,    W,    W,    0x0f, 0x62, 0x0c, 0x85, W,    W,    W,    W,    0x8a,
    0x03, 0x0f, 0x71, 0xf4, 0x02, 0x0f, 0xe5, 0x25, W,    W,    W,    W,    0x0f, 0x6e, 0x2c, 0x85,
    W,    W,    W,    W,    0x0f, 0x6e, 0x1c, 0x85, W,    W,    W,    W,    0x0f, 0xfd, 0xd5, 0x8a,
    0x43, 0x01, 0x83, 0xc3, 0x02, 0x0f, 0x6e, 0x2c, 0x85, W,    W,    W,    W,    0x0f, 0x62, 0x1c,
    0x85, W,    W,    W,    W,    0x0f, 0xfd, 0xf5, 0x0f, 0x62, 0xd6, 0x0f, 0xfd, 0xcc, 0x0f, 0xfd,
    0xd4, 0x0f, 0xed, 0xcf, 0x0f, 0xfd, 0xdc, 0x0f, 0xd9, 0xcf, 0x0f, 0xed, 0xd7, 0x0f, 0x7f, 0xcc,
    0x0f, 0xd9, 0xd7, 0x0f, 0x61, 0xc8, 0x0f, 0x7f, 0xd5, 0x0f, 0x61, 0xd0, 0x0f, 0xed, 0xdf, 0x0f,
    0x72, 0xf2, 0x08, 0x0f, 0xd9, 0xdf, 0x0f, 0x69, 0xe0, 0x0f, 0x7f, 0xde, 0x0f, 0x61, 0xd8, 0x0f,
    0x72, 0xf3, 0x10, 0x0f, 0xeb, 0xca, 0x0f, 0xeb, 0xcb, 0x0f, 0x69, 0xe8, 0x0f, 0x69, 0xf0, 0x0f,
    0x72, 0xf5, 0x08, 0x0f, 0x7f, 0x0f, 0x0f, 0x72, 0xf6, 0x10, 0x0f, 0xeb, 0xe5, 0x83, 0xc7, 0x10,
    0x0f, 0xeb, 0xe6, 0xa1, W,    W,    W,    W,    0x0f, 0x7f, 0x67, 0xf8, 0x3b, 0xf8, 0x0f, 0x82,
    0x1d, 0xff, 0xff, 0xff, 0x89, 0x15, W,    W,    W,    W,    0x8b, 0x3d, W,    W,    W,    W,
    0x8b, 0x15, W,    W,    W,    W,    0x8b, 0x2d, W,    W,    W,    W,    0x8b, 0x1d, W,    W,
    W,    W,    0x8b, 0x44, 0x24, 0x14, 0xc1, 0xe0
};

/* binkxbox.lib: DecodePlane case-0 (8x8 skip copy) */
static const int16_t SIG_BINK_SKIP8X8[] = {
    0x8b, 0x55, 0xe4, 0x89, 0x55, 0x28, 0x56, 0x57, 0x55, 0x53, 0x8b, 0x75, 0x28, 0x8b, 0x7d, 0x08,
    0x8b, 0x6d, 0x18, 0x8b, 0x06, 0x8b, 0x5e, 0x04, 0x8b, 0x0c, 0x2e, 0x8b, 0x54, 0x2e, 0x04, 0x8d,
    0x34, 0x6e, 0x89, 0x07, 0x89, 0x5f, 0x04, 0x89, 0x0c, 0x2f, 0x89, 0x54, 0x2f, 0x04, 0x8d, 0x3c,
    0x6f, 0x8b, 0x06, 0x8b, 0x5e, 0x04, 0x8b, 0x0c, 0x2e, 0x8b, 0x54, 0x2e, 0x04, 0x8d, 0x34, 0x6e,
};

/* binkxbox.lib: BinkIDCT_put (wrapper -> 8x8 AAN IDCT store) */
static const int16_t SIG_BINK_IDCT_PUT[] = {
    0x8b, 0x44, 0x24, 0x08, 0x8b, 0x54, 0x24, 0x10, 0x8b, 0x4c, 0x24, 0x04, 0x50, 0x8b, 0x44, 0x24,
    0x10, 0xc1, 0xe2, 0x08, 0x81, 0xc2, W,    W,    W,    W,    0x51, 0xe8, W,    W,    W,    W,
    0x83, 0xc4, 0x08, 0xc2, 0x10, 0x00,
};

/* binkxbox.lib: BinkIDCT_put2x (wrapper -> 8x8 AAN IDCT 2x2 store) */
static const int16_t SIG_BINK_IDCT_PUT2X[] = {
    0x8b, 0x54, 0x24, 0x10, 0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x08, 0xc1, 0xe2, 0x08, 0x50,
    0x8b, 0x44, 0x24, 0x10, 0x81, 0xc2, W,    W,    W,    W,    0xe8, W,    W,    W,    W,    0x59,
    0xc2, 0x10, 0x00,
};

/* binkxbox.lib: BinkIDCT_add (8x8 AAN IDCT + 8x8 pred block add) */
static const int16_t SIG_BINK_IDCT_ADD[] = {
    0x81, 0xec, 0x2c, 0x01, 0x00, 0x00, 0x8b, 0x94, 0x24, 0x3c, 0x01, 0x00, 0x00, 0x53, 0x8b, 0x9c,
    0x24, 0x3c, 0x01, 0x00, 0x00, 0x55, 0x56, 0xc1, 0xe2, 0x08, 0x57, 0x81, 0xc2, W,    W,    W,
    W,    0x89, 0x5c, 0x24, 0x10, 0x8d, 0x4c, 0x24, 0x3c, 0xc7, 0x44, 0x24, 0x38, 0x08, 0x00, 0x00,
    0x00, 0x66, 0x8b, 0x7b, 0x40, 0x33, 0xc0, 0x66, 0x8b, 0x43, 0x20, 0x33, 0xf6, 0x66, 0x8b, 0x73,
};

/* wmadec.lib: auSaveHistoryMono (64 bytes, 0 wildcards) */
static const int16_t SIG_WMA_SAVE_HIST[] = {
    0x55, 0x8d, 0x6c, 0x24, 0x94, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0x8b, 0x45, 0x74, 0x0f, 0xb7,
    0x48, 0x58, 0x83, 0x65, 0x74, 0x00, 0x83, 0x65, 0x58, 0x00, 0x89, 0x4d, 0x64, 0x8b, 0x88, 0x98,
    0x03, 0x00, 0x00, 0x53, 0x56, 0x8b, 0xb0, 0x2c, 0x04, 0x00, 0x00, 0x8b, 0x80, 0xa0, 0x00, 0x00,
    0x00, 0x89, 0x4d, 0x4c, 0x8b, 0x4d, 0x78, 0x0f, 0xbf, 0x59, 0x38, 0x8b, 0x51, 0x44, 0x8d, 0x04,
};

/* wmadec.lib: M/S stereo sum-diff loop (48 bytes, 0 wildcards) */
static const int16_t SIG_WMA_STEREO_LOOP[] = {
    0x8b, 0x96, 0x28, 0x03, 0x00, 0x00, 0x3b, 0xd7, 0x8b, 0x48, 0x30, 0x8b, 0x80, 0xa0, 0x00, 0x00,
    0x00, 0x7e, 0x1d, 0xd9, 0x01, 0xd9, 0x00, 0xd9, 0xc0, 0xd8, 0xc2, 0xd9, 0x19, 0x83, 0xc1, 0x04,
    0xd9, 0xc1, 0xd8, 0xe1, 0xd9, 0x18, 0x83, 0xc0, 0x04, 0x4a, 0xdd, 0xd8, 0xdd, 0xd8, 0x75, 0xe3,
};

/* wmadec.lib: prvInverseQuantizeHighRate (64 bytes, 0 wildcards) */
static const int16_t SIG_WMA_INVQUANT[] = {
    0x55, 0x8b, 0xec, 0x83, 0xec, 0x18, 0x8b, 0x45, 0x10, 0x8b, 0x40, 0x30, 0x56, 0x8b, 0x75, 0x08,
    0x57, 0x8b, 0x7e, 0x7c, 0x85, 0xff, 0x89, 0x45, 0xf0, 0x7e, 0x0e, 0x8b, 0x46, 0x70, 0x8b, 0x8c,
    0x86, 0x78, 0x01, 0x00, 0x00, 0x85, 0xc9, 0x7f, 0x0c, 0xc7, 0x45, 0xec, 0x02, 0x00, 0x04, 0x80,
    0xe9, 0x82, 0x02, 0x00, 0x00, 0x8b, 0xc7, 0xc1, 0xe0, 0x0c, 0x99, 0xf7, 0xf9, 0x83, 0x65, 0xf4,
};

/* wmadec.lib: auReconStereo_SSE (64 bytes, 0 wildcards) */
static const int16_t SIG_WMA_RECON_STEREO[] = {
    0x55, 0x8b, 0xec, 0x83, 0xec, 0x4c, 0x53, 0x8b, 0x5d, 0x10, 0x56, 0x8b, 0x75, 0x08, 0x8b, 0x86,
    0xa0, 0x00, 0x00, 0x00, 0x89, 0x45, 0xcc, 0x8b, 0x86, 0x90, 0x03, 0x00, 0x00, 0x89, 0x45, 0xc0,
    0x8b, 0x86, 0x94, 0x03, 0x00, 0x00, 0x89, 0x45, 0xb8, 0x8b, 0x86, 0x28, 0x04, 0x00, 0x00, 0x89,
    0x45, 0xd4, 0x8b, 0x86, 0xa0, 0x03, 0x00, 0x00, 0x8b, 0x48, 0x3c, 0x0f, 0xbf, 0x50, 0x38, 0x89,
};

/* d3d8.lib: D3D::PushTranspose4x4 (64 bytes, 0 wildcards) */
static const int16_t SIG_D3D_PUSH_TRANSPOSE[] = {
    0x89, 0x10, 0x8b, 0x11, 0x89, 0x50, 0x04, 0x8b, 0x51, 0x10, 0x89, 0x50, 0x08, 0x8b, 0x51, 0x20,
    0x89, 0x50, 0x0c, 0x8b, 0x51, 0x30, 0x89, 0x50, 0x10, 0x8b, 0x51, 0x04, 0x89, 0x50, 0x14, 0x8b,
    0x51, 0x14, 0x89, 0x50, 0x18, 0x8b, 0x51, 0x24, 0x89, 0x50, 0x1c, 0x8b, 0x51, 0x34, 0x89, 0x50,
    0x20, 0x8b, 0x51, 0x08, 0x89, 0x50, 0x24, 0x8b, 0x51, 0x18, 0x89, 0x50, 0x28, 0x8b, 0x51, 0x28,
};

/* d3d8.lib / d3dx8.lib: MatrixProduct4x4 / D3DXMatrixMultiply (64 bytes, 0 wildcards) */
static const int16_t SIG_D3D_MATMUL[] = {
    0x8b, 0x44, 0x24, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0x0f, 0x28, 0x10, 0x0f, 0xc6, 0xd2, 0x00, 0x0f,
    0x59, 0x11, 0x0f, 0x28, 0x08, 0x0f, 0xc6, 0xc9, 0x55, 0x0f, 0x59, 0x49, 0x10, 0x0f, 0x28, 0x00,
    0x0f, 0xc6, 0xc0, 0xaa, 0x0f, 0x59, 0x41, 0x20, 0x0f, 0x58, 0xd1, 0x0f, 0x28, 0x08, 0x0f, 0xc6,
    0xc9, 0xff, 0x0f, 0x59, 0x49, 0x30, 0x0f, 0x58, 0xd0, 0x0f, 0x28, 0x58, 0x10, 0x0f, 0xc6, 0xdb,
};

/* d3d8.lib: D3D::Inverse4x4 (64 bytes, 0 wildcards) */
static const int16_t SIG_D3D_INVERSE4X4[] = {
    0x83, 0xec, 0x58, 0x8b, 0x48, 0x10, 0xd9, 0x00, 0xd9, 0x40, 0x04, 0x89, 0x4c, 0x24, 0x28, 0x8b,
    0x48, 0x14, 0x89, 0x4c, 0x24, 0x08, 0xd9, 0x44, 0x24, 0x08, 0x8b, 0x48, 0x20, 0xd8, 0xca, 0x89,
    0x4c, 0x24, 0x24, 0xd9, 0x44, 0x24, 0x28, 0x8b, 0x48, 0x24, 0xd8, 0xca, 0x89, 0x4c, 0x24, 0x0c,
    0x8b, 0x48, 0x30, 0x89, 0x0c, 0x24, 0xde, 0xe9, 0x8b, 0x48, 0x34, 0x89, 0x4c, 0x24, 0x04, 0x8b,
};

/* d3d8.lib: vertex array offset push loop + epilogue (100 bytes, stream table VAs wildcarded) */
static const int16_t SIG_D3D_FLUSH_VTX_OFFSETS[] = {
    0xbf, 0x20, 0x17, 0x04, 0x00, 0x8d, 0xa4, 0x24, 0x00, 0x00, 0x00, 0x00, 0x0f, 0xb6, 0x04, 0x2b,
    0x8b, 0x54, 0x24, 0x10, 0xc1, 0xe0, 0x04, 0x03, 0xd0, 0x83, 0x7a, 0x1c, 0x02, 0x74, 0x29, 0x8b,
    0x42, 0x14, 0x8d, 0x34, 0x40, 0x8b, 0x04, 0xb5, W,    W,    W,    W,    0x85, 0xc0, 0x8d, 0x34,
    0xb5, W,    W,    W,    W,    0x74, 0x11, 0x8b, 0x40, 0x04, 0x03, 0x42, 0x18, 0x03, 0x46, 0x04,
    0x89, 0x39, 0x89, 0x41, 0x04, 0x83, 0xc1, 0x08, 0x83, 0xc7, 0x04, 0x43, 0x81, 0xff, 0x60, 0x17,
    0x04, 0x00, 0x72, 0xb8, 0x8b, 0x44, 0x24, 0x1c, 0x5e, 0x5d, 0x5f, 0x89, 0x08, 0x5b, 0x83, 0xc4,
    0x08, 0xc2, 0x08, 0x00,
};

static const int16_t SIG_CRT_FTOL2[117] = {
    0x55, 0x8b, 0xec, 0x83, 0xec, 0x20, 0x83, 0xe4, 0xf0, 0xd9, 0xc0, 0xd9, 0x54, 0x24, 0x18, 0xdf,
    0x7c, 0x24, 0x10, 0xdf, 0x6c, 0x24, 0x10, 0x8b, 0x54, 0x24, 0x18, 0x8b, 0x44, 0x24, 0x10, 0x85,
    0xc0, 0x74, 0x3c, 0xde, 0xe9, 0x85, 0xd2, 0x79, 0x1e, 0xd9, 0x1c, 0x24, 0x8b, 0x0c, 0x24, 0x81,
    0xf1, 0x00, 0x00, 0x00, 0x80, 0x81, 0xc1, 0xff, 0xff, 0xff, 0x7f, 0x83, 0xd0, 0x00, 0x8b, 0x54,
    0x24, 0x14, 0x83, 0xd2, 0x00, 0xeb, 0x2c, 0xd9, 0x1c, 0x24, 0x8b, 0x0c, 0x24, 0x81, 0xc1, 0xff,
    0xff, 0xff, 0x7f, 0x83, 0xd8, 0x00, 0x8b, 0x54, 0x24, 0x14, 0x83, 0xda, 0x00, 0xeb, 0x14, 0x8b,
    0x54, 0x24, 0x14, 0xf7, 0xc2, 0xff, 0xff, 0xff, 0x7f, 0x75, 0xb8, 0xd9, 0x5c, 0x24, 0x18, 0xd9,
    0x5c, 0x24, 0x18, 0xc9, 0xc3,
};

static const int16_t SIG_CRT_STRICMP[78] = {
    0x55, 0x8b, 0xec, 0x57, 0x56, 0x53, 0x8b, 0x75, 0x0c, 0x8b, 0x7d, 0x08, 0xb0, 0xff, 0x8b, 0xff,
    0x0a, 0xc0, 0x74, 0x32, 0x8a, 0x06, 0x83, 0xc6, 0x01, 0x8a, 0x27, 0x83, 0xc7, 0x01, 0x38, 0xc4,
    0x74, 0xee, 0x2c, 0x41, 0x3c, 0x1a, 0x1a, 0xc9, 0x80, 0xe1, 0x20, 0x02, 0xc1, 0x04, 0x41, 0x86,
    0xe0, 0x2c, 0x41, 0x3c, 0x1a, 0x1a, 0xc9, 0x80, 0xe1, 0x20, 0x02, 0xc1, 0x04, 0x41, 0x38, 0xe0,
    0x74, 0xce, 0x1a, 0xc0, 0x1c, 0xff, 0x0f, 0xbe, 0xc0, 0x5b, 0x5e, 0x5f, 0xc9, 0xc3,
};

#endif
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
#if defined(__XSDK__)   /* 360 only for now: not yet checked on PS4/desktop */
        if (!s_ctx.bink_yuv32_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_BINK_YUV32, ARRAY_LEN(SIG_BINK_YUV32));
            if (m) {
                const uint8_t *p = sec + (m - va);
                s_ctx.bink_yuv32_va = m;
                s_ctx.bink_dst0_va  = h_le32(p + 0x006);
                s_ctx.bink_y0_va    = h_le32(p + 0x00c);
                s_ctx.bink_u_va     = h_le32(p + 0x012);
                s_ctx.bink_v_va     = h_le32(p + 0x018);
                s_ctx.bink_ksat_va  = h_le32(p + 0x02d);
                s_ctx.bink_gu_va    = h_le32(p + 0x046);
                s_ctx.bink_bu_va    = h_le32(p + 0x04e);
                s_ctx.bink_ksub_va  = h_le32(p + 0x05b);
                s_ctx.bink_kmul_va  = h_le32(p + 0x078);
                s_ctx.bink_gv_va    = h_le32(p + 0x080);
                s_ctx.bink_rv_va    = h_le32(p + 0x088);
                s_ctx.bink_dst1_va  = h_le32(p + 0x11c);
                s_ctx.bink_y1_va    = h_le32(p + 0x122);
            }
        }
        if (!s_ctx.bink_skip_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_BINK_SKIP8X8, ARRAY_LEN(SIG_BINK_SKIP8X8));
            if (m && (m - va) + 0x9Au <= scan_sz) {
                const uint8_t *p = sec + (m - va);
                if (p[0x95] == 0xE9) {
                    uint32_t tail_va = m + 0x9Au + (uint32_t)(int32_t)h_le32(p + 0x96);
                    if (tail_va >= va && (tail_va - va) + 0x26u <= scan_sz) {
                        const uint8_t *tp = sec + (tail_va - va);
                        static const uint8_t tail_hdr[6] = { 0x8b, 0x4d, 0x24, 0x8b, 0x55, 0x08 };
                        if (memcmp(tp, tail_hdr, 6) == 0 && tp[0x20] == 0x0F && tp[0x21] == 0x85) {
                            uint32_t loop_va = tail_va + 0x26u + (uint32_t)(int32_t)h_le32(tp + 0x22);
                            if (loop_va >= va && (loop_va - va) + 6u <= scan_sz) {
                                static const uint8_t loop_hdr[6] = { 0x8b, 0x95, 0x70, 0xfe, 0xff, 0xff };
                                if (memcmp(sec + (loop_va - va), loop_hdr, 6) == 0) {
                                    s_ctx.bink_skip_va      = m;
                                    s_ctx.bink_skip_loop_va = loop_va;
                                    s_ctx.bink_skip_done_va = tail_va + 0x26u;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!s_ctx.bink_idct_put_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_BINK_IDCT_PUT, ARRAY_LEN(SIG_BINK_IDCT_PUT));
            if (m) {
                s_ctx.bink_idct_put_va = m;
                s_ctx.bink_qintra_va   = h_le32(sec + (m - va) + 22);
            }
        }
        if (!s_ctx.bink_idct_put2x_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_BINK_IDCT_PUT2X, ARRAY_LEN(SIG_BINK_IDCT_PUT2X));
            if (m) {
                s_ctx.bink_idct_put2x_va = m;
                if (!s_ctx.bink_qintra_va)
                    s_ctx.bink_qintra_va = h_le32(sec + (m - va) + 22);
            }
        }
        if (!s_ctx.bink_idct_add_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_BINK_IDCT_ADD, ARRAY_LEN(SIG_BINK_IDCT_ADD));
            if (m) {
                s_ctx.bink_idct_add_va = m;
                s_ctx.bink_qinter_va   = h_le32(sec + (m - va) + 29);
            }
        }
        if (!s_ctx.wma_save_hist_va)
            s_ctx.wma_save_hist_va = sig_find(sec, scan_sz, va, SIG_WMA_SAVE_HIST, ARRAY_LEN(SIG_WMA_SAVE_HIST));
        if (!s_ctx.wma_stereo_va)
            s_ctx.wma_stereo_va = sig_find(sec, scan_sz, va, SIG_WMA_STEREO_LOOP, ARRAY_LEN(SIG_WMA_STEREO_LOOP));
        if (!s_ctx.wma_invquant_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_WMA_INVQUANT, ARRAY_LEN(SIG_WMA_INVQUANT));
            if (m && (m - va) >= 0x3au) {
                const uint8_t *hp = sec + (m - va) - 0x3au;
                if (hp[0] == 0x55 && hp[1] == 0x8b && hp[2] == 0xec
                    && hp[42] == 0xd8 && hp[43] == 0x3c && hp[44] == 0x85) {
                    s_ctx.wma_invquant_va = m;
                    s_ctx.wma_iq_tbl_va   = h_le32(hp + 45);
                }
            }
        }
        if (!s_ctx.wma_recon_stereo_va)
            s_ctx.wma_recon_stereo_va = sig_find(sec, scan_sz, va, SIG_WMA_RECON_STEREO, ARRAY_LEN(SIG_WMA_RECON_STEREO));
        if (!s_ctx.d3d_push_transp_va)
            s_ctx.d3d_push_transp_va = sig_find(sec, scan_sz, va, SIG_D3D_PUSH_TRANSPOSE, ARRAY_LEN(SIG_D3D_PUSH_TRANSPOSE));
        if (!s_ctx.d3d_matmul_va || !s_ctx.d3dx_matmul_va) {
            static const uint8_t mm_tail[15] = {
                0x0f, 0x29, 0x11, 0x0f, 0x29, 0x59, 0x10, 0x0f, 0x29, 0x61, 0x20, 0x0f, 0x29, 0x69, 0x30
            };
            size_t off = 0;
            while (off + 0xfeu <= scan_sz) {
                uint32_t m = sig_find(sec + off, scan_sz - off, va + (uint32_t)off,
                                      SIG_D3D_MATMUL, ARRAY_LEN(SIG_D3D_MATMUL));
                const uint8_t *p;
                if (!m) break;
                off = (size_t)(m - va) + 1u;
                if ((m - va) + 0xfau > scan_sz) break;
                p = sec + (m - va);
                if (memcmp(p + 0xe8, mm_tail, 15) == 0) {
                    if (!s_ctx.d3d_matmul_va && p[0xf7] == 0xc2 && p[0xf8] == 0x0c && p[0xf9] == 0x00)
                        s_ctx.d3d_matmul_va = m;
                    else if (!s_ctx.d3dx_matmul_va && (m - va) + 0xfeu <= scan_sz
                             && p[0xf7] == 0x8b && p[0xf8] == 0x44 && p[0xf9] == 0x24 && p[0xfa] == 0x04
                             && p[0xfb] == 0xc2 && p[0xfc] == 0x0c && p[0xfd] == 0x00)
                        s_ctx.d3dx_matmul_va = m;
                }
            }
        }
        if (!s_ctx.d3d_inv4x4_va)
            s_ctx.d3d_inv4x4_va = sig_find(sec, scan_sz, va, SIG_D3D_INVERSE4X4, ARRAY_LEN(SIG_D3D_INVERSE4X4));
        if (!s_ctx.d3d_flush_vtx_va) {
            uint32_t m = sig_find(sec, scan_sz, va, SIG_D3D_FLUSH_VTX_OFFSETS, ARRAY_LEN(SIG_D3D_FLUSH_VTX_OFFSETS));
            if (m) {
                const uint8_t *p = sec + (m - va);
                uint32_t vb_tbl = h_le32(p + 40);
                uint32_t st_tbl = h_le32(p + 49);
                if (vb_tbl == st_tbl + 8u) {
                    s_ctx.d3d_flush_vtx_va  = m;
                    s_ctx.d3d_stream_tbl_va = st_tbl;
                }
            }
        }
        if (!s_ctx.crt_ftol2_va)
            s_ctx.crt_ftol2_va = sig_find(sec, scan_sz, va, SIG_CRT_FTOL2, ARRAY_LEN(SIG_CRT_FTOL2));
        if (!s_ctx.crt_stricmp_va)
            s_ctx.crt_stricmp_va = sig_find(sec, scan_sz, va, SIG_CRT_STRICMP, ARRAY_LEN(SIG_CRT_STRICMP));
#endif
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
#if defined(__XSDK__)   /* 360 only for now: not yet checked on PS4/desktop */
    REG(bink_yuv32_va, hook_BinkYUV32);
    REG(bink_skip_va, hook_BinkSkipRun);
    if (s_ctx.bink_qintra_va) {
        REG(bink_idct_put_va, hook_BinkIDCT_put);
        REG(bink_idct_put2x_va, hook_BinkIDCT_put2x);
    }
    if (s_ctx.bink_qinter_va)
        REG(bink_idct_add_va, hook_BinkIDCT_add);
    REG(wma_save_hist_va, hook_auSaveHistoryMono);
    REG(wma_stereo_va, hook_auStereoLoop);
    if (s_ctx.wma_iq_tbl_va && s_ctx.runlvl_va && (s_ctx.look1_va || s_ctx.look2_va))
        REG(wma_invquant_va, hook_prvInverseQuantizeHighRate);
    REG(wma_recon_stereo_va, hook_auReconStereo_SSE);
    REG(d3d_push_transp_va, hook_D3D_PushTranspose4x4);
    REG(d3d_matmul_va, hook_D3D_MatrixProduct4x4);
    REG(d3dx_matmul_va, hook_D3DXMatrixMultiply);
    REG(d3d_inv4x4_va, hook_D3D_Inverse4x4);
    if (s_ctx.d3d_stream_tbl_va)
        REG(d3d_flush_vtx_va, hook_D3D_FlushVtxOffsets);
    if (s_ctx.crt_ftol2_va && jit_hook_add_x87(s_ctx.crt_ftol2_va, hook_CRT_ftol2, &s_ctx) >= 0)
        installed++;
    REG(crt_stricmp_va, hook_CRT_stricmp);
#endif
#undef REG

    if (installed) {
        fprintf(stderr, "[xdk-hooks] installed %d native hooks: "
                "fft=%08X mdct=%08X(tbl=%08X) look=%08X/%08X flush=%08X getb=%08X "
                "huff=%08X runlvl=%08X/%08X swiz32=%08X binkyuv32=%08X "
                "binkskip=%08X idct=%08X/%08X/%08X wmahist=%08X wmastereo=%08X "
                "wmaiq=%08X(tbl=%08X) wmarecon=%08X "
                "d3dpt=%08X d3dmm=%08X/%08X d3dinv=%08X d3dvtx=%08X(tbl=%08X) ftol2=%08X stricmp=%08X\n",
                installed, s_ctx.fft_va, s_ctx.mdct_va, s_ctx.mdct_tbl_va,
                s_ctx.look1_va, s_ctx.look2_va, s_ctx.flush_va, s_ctx.getbits_va,
                s_ctx.huff_va, s_ctx.runlvl_va, s_ctx.runlvl_loop_va, s_ctx.swiz32_va,
                s_ctx.bink_yuv32_va, s_ctx.bink_skip_va,
                s_ctx.bink_idct_put_va, s_ctx.bink_idct_put2x_va, s_ctx.bink_idct_add_va,
                s_ctx.wma_save_hist_va, s_ctx.wma_stereo_va,
                s_ctx.wma_invquant_va, s_ctx.wma_iq_tbl_va, s_ctx.wma_recon_stereo_va,
                s_ctx.d3d_push_transp_va, s_ctx.d3d_matmul_va, s_ctx.d3dx_matmul_va,
                s_ctx.d3d_inv4x4_va, s_ctx.d3d_flush_vtx_va, s_ctx.d3d_stream_tbl_va,
                s_ctx.crt_ftol2_va, s_ctx.crt_stricmp_va);
    }
    return installed;
}
