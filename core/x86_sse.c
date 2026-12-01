/* SSE1 and MMX (with the SSE integer additions) for the interpreter: what a
 * Pentium III has. No SSE2: 66-prefixed forms are #UD as on the real CPU.
 *
 * Float lanes are raw bits; NaN rules are applied here, not left to the
 * host (x86's default NaN is negative, PowerPC's positive; the first
 * operand's NaN wins). Arithmetic rounds to nearest; MXCSR.RC drives the
 * conversions, FTZ flushes tiny results. The core must be compiled with
 * -ffp-contract=off so the host never fuses a multiply and an add. */
#include <math.h>

#include "x86_int.h"

#define C (x->c)

static float bf(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t fb(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static int fnan(uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu); }
enum { QNAN_BIT = 0x00400000u, DEFAULT_NAN = 0xFFC00000u };

static uint64_t ld64(Ctx *x, uint32_t a) { const uint8_t *p = mem(x, a, 8); return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32; }
static void st64(Ctx *x, uint32_t a, uint64_t v) { uint8_t *p = mem(x, a, 8); st_le32(p, (uint32_t)v); st_le32(p + 4, (uint32_t)(v >> 32)); }

/* ── SSE float lanes ──────────────────────────────────────── */

static uint32_t ftz(Ctx *x, uint32_t r)
{
    if ((C->mxcsr & 0x8000) && (r & 0x7F800000u) == 0 && (r & 0x007FFFFFu))
        return r & 0x80000000u;
    return r;
}

/* op: 0x51 sqrt 0x52 rsqrt 0x53 rcp 0x58 add 0x59 mul 0x5C sub 0x5D min 0x5E div 0x5F max */
static uint32_t lane(Ctx *x, int op, uint32_t a, uint32_t b)
{
    float fa = bf(a), fbv = bf(b), r;
    if (op == 0x5D || op == 0x5F) {     /* min/max: NaN or equal -> second operand */
        if (fnan(a) || fnan(b)) return b;
        if (op == 0x5D) return fa < fbv ? a : b;
        return fa > fbv ? a : b;
    }
    if (op >= 0x51 && op <= 0x53) {     /* unary on the source */
        if (fnan(b)) return b | QNAN_BIT;
        if (op == 0x51) {
            r = sqrtf(fbv);
            return isnan(r) ? DEFAULT_NAN : ftz(x, fb(r));
        }
        if ((b & 0x7F800000u) == 0) fbv = (b & 0x80000000u) ? -0.0f : 0.0f;
        r = op == 0x52 ? 1.0f / sqrtf(fbv) : 1.0f / fbv;
        if (isnan(r)) return DEFAULT_NAN;
        if ((fb(r) & 0x7F800000u) == 0) return fb(r) & 0x80000000u;
        return fb(r);
    }
    if (fnan(a)) return a | QNAN_BIT;
    if (fnan(b)) return b | QNAN_BIT;
    switch (op) {
    case 0x58: r = fa + fbv; break;
    case 0x59: r = fa * fbv; break;
    case 0x5C: r = fa - fbv; break;
    default:   r = fa / fbv; break;
    }
    if (isnan(r)) return DEFAULT_NAN;
    return ftz(x, fb(r));
}

static uint32_t cmp_lane(int pred, uint32_t a, uint32_t b)
{
    float fa = bf(a), fbv = bf(b);
    int un = fnan(a) || fnan(b), r;
    switch (pred & 7) {
    case 0: r = !un && fa == fbv; break;
    case 1: r = !un && fa < fbv; break;
    case 2: r = !un && fa <= fbv; break;
    case 3: r = un; break;
    case 4: r = un || fa != fbv; break;
    case 5: r = un || !(fa < fbv); break;
    case 6: r = un || !(fa <= fbv); break;
    default: r = !un; break;
    }
    return r ? 0xFFFFFFFFu : 0;
}

/* float -> int32 per rounding control (0 nearest 1 down 2 up 3 chop) */
static uint32_t f2i(uint32_t b, int rc)
{
    double d = (double)bf(b), r;
    if (fnan(b)) return 0x80000000u;
    switch (rc) {
    case 1: r = floor(d); break;
    case 2: r = ceil(d); break;
    case 3: r = trunc(d); break;
    default: {  /* ties to even, whatever the host mode */
        double f = floor(d);
        r = d - f > 0.5 ? f + 1 : d - f < 0.5 ? f : (fmod(f, 2.0) == 0 ? f : f + 1);
    }
    }
    if (r >= 2147483648.0 || r < -2147483648.0) return 0x80000000u;
    return (uint32_t)(int32_t)r;
}

/* int32 -> float per rounding control */
static uint32_t i2f(int32_t i, int rc)
{
    double d = (double)i;
    float f = (float)d;
    if (rc && (double)f != d) {
        int up = rc == 2 || (rc == 3 && d < 0);
        if (up && (double)f < d) f = nextafterf(f, INFINITY);
        else if (!up && (double)f > d) f = nextafterf(f, -INFINITY);
    }
    return fb(f);
}

/* ── MMX lanes ────────────────────────────────────────────── */

static int64_t sx(uint64_t v, int bits) { return (int64_t)(v << (64 - bits)) >> (64 - bits); }
static uint64_t sat_s(int64_t v, int bits)
{
    int64_t hi = ((int64_t)1 << (bits - 1)) - 1, lo = -hi - 1;
    return (uint64_t)(v > hi ? hi : v < lo ? lo : v) & ((bits == 64) ? ~0ull : ((1ull << bits) - 1));
}
static uint64_t sat_u(int64_t v, int bits)
{
    int64_t hi = (int64_t)((1ull << bits) - 1);
    return (uint64_t)(v > hi ? hi : v < 0 ? 0 : v);
}

/* element-wise op on two 64-bit values, element width bits */
static uint64_t simd(int op, uint64_t a, uint64_t b, int bits)
{
    uint64_t r = 0, m = bits == 64 ? ~0ull : (1ull << bits) - 1;
    int i;
    for (i = 0; i < 64; i += bits) {
        uint64_t ea = (a >> i) & m, eb = (b >> i) & m, e;
        int64_t sa = sx(ea, bits), sb = sx(eb, bits);
        switch (op) {
        case 0xFC: case 0xFD: case 0xFE: e = ea + eb; break;
        case 0xF8: case 0xF9: case 0xFA: e = ea - eb; break;
        case 0xEC: case 0xED: e = sat_s(sa + sb, bits); break;
        case 0xE8: case 0xE9: e = sat_s(sa - sb, bits); break;
        case 0xDC: case 0xDD: e = sat_u((int64_t)(ea + eb), bits); break;
        case 0xD8: case 0xD9: e = sat_u((int64_t)ea - (int64_t)eb, bits); break;
        case 0x74: case 0x75: case 0x76: e = ea == eb ? m : 0; break;
        case 0x64: case 0x65: case 0x66: e = sa > sb ? m : 0; break;
        case 0xDA: e = ea < eb ? ea : eb; break;       /* pminub */
        case 0xDE: e = ea > eb ? ea : eb; break;       /* pmaxub */
        case 0xEA: e = (uint64_t)(sa < sb ? sa : sb); break;
        case 0xEE: e = (uint64_t)(sa > sb ? sa : sb); break;
        case 0xE0: case 0xE3: e = (ea + eb + 1) >> 1; break;
        case 0xD5: e = (uint64_t)(sa * sb); break;
        case 0xE5: e = (uint64_t)((sa * sb) >> 16); break;
        case 0xE4: e = (ea * eb) >> 16; break;
        default: e = 0; break;
        }
        r |= (e & m) << i;
    }
    return r;
}

static uint64_t mmx_shift(int kind, uint64_t v, uint64_t cnt, int bits)
{
    uint64_t r = 0, m = bits == 64 ? ~0ull : (1ull << bits) - 1;
    int i;
    for (i = 0; i < 64; i += bits) {
        uint64_t e = (v >> i) & m;
        if (kind == 0)      e = cnt >= (uint64_t)bits ? 0 : (e >> cnt);              /* srl */
        else if (kind == 1) e = (uint64_t)(sx(e, bits) >> (cnt >= (uint64_t)bits ? bits - 1 : (int)cnt)); /* sra */
        else                e = cnt >= (uint64_t)bits ? 0 : (e << cnt);              /* sll */
        r |= (e & m) << i;
    }
    return r;
}

static uint64_t unpack(uint64_t a, uint64_t b, int bits, int high)
{
    uint64_t r = 0, m = bits == 64 ? ~0ull : (1ull << bits) - 1;
    int i, n = 32 / bits, base = high ? 32 : 0;
    for (i = 0; i < n; i++) {
        r |= ((a >> (base + i * bits)) & m) << (2 * i * bits);
        r |= ((b >> (base + i * bits)) & m) << ((2 * i + 1) * bits);
    }
    return r;
}

static uint64_t pack(uint64_t a, uint64_t b, int from, int sgn_out)
{
    int to = from / 2, n = 64 / from, i;
    uint64_t r = 0, m = (1ull << from) - 1;
    for (i = 0; i < 2 * n; i++) {
        uint64_t src = i < n ? a : b;
        int64_t e = sx((src >> ((i % n) * from)) & m, from);
        r |= (sgn_out ? sat_s(e, to) : sat_u(e, to)) << (i * to);
    }
    return r;
}

uint64_t x86_mmx_op(uint32_t op, uint32_t sub, uint32_t imm, uint64_t a, uint64_t b)
{
    uint64_t r = 0;
    int k;
    switch (op) {
    case 0x60: case 0x61: case 0x62: case 0x68: case 0x69: case 0x6A:
        return unpack(a, b, 8 << (op & 3), op >= 0x68);
    case 0x63: return pack(a, b, 16, 1);
    case 0x67: return pack(a, b, 16, 0);
    case 0x6B: return pack(a, b, 32, 1);
    case 0x70:
        for (k = 0; k < 4; k++) r |= ((b >> (16 * ((imm >> (2 * k)) & 3))) & 0xFFFF) << (16 * k);
        return r;
    case 0x71: case 0x72: case 0x73:
        return mmx_shift(sub == 2 ? 0 : sub == 4 ? 1 : 2, a, imm, op == 0x71 ? 16 : op == 0x72 ? 32 : 64);
    case 0xD1: case 0xD2: case 0xD3: case 0xE1: case 0xE2: case 0xF1: case 0xF2: case 0xF3:
        return mmx_shift(op < 0xE0 ? 0 : op < 0xF0 ? 1 : 2, a, b, 8 << (op & 3));
    case 0xDB: return a & b;
    case 0xDF: return ~a & b;
    case 0xEB: return a | b;
    case 0xEF: return a ^ b;
    case 0xFC: case 0xF8: case 0xEC: case 0xE8: case 0xDC: case 0xD8: case 0x74: case 0x64:
    case 0xDA: case 0xDE: case 0xE0:
        return simd((int)op, a, b, 8);
    case 0xFD: case 0xF9: case 0xED: case 0xE9: case 0xDD: case 0xD9: case 0x75: case 0x65:
    case 0xEA: case 0xEE: case 0xE3: case 0xD5: case 0xE5: case 0xE4:
        return simd((int)op, a, b, 16);
    case 0xFE: case 0xFA: case 0x76: case 0x66:
        return simd((int)op, a, b, 32);
    case 0xF5:
        for (k = 0; k < 2; k++) {
            int32_t p = (int32_t)sx(a >> (32 * k), 16) * (int32_t)sx(b >> (32 * k), 16)
                      + (int32_t)sx(a >> (32 * k + 16), 16) * (int32_t)sx(b >> (32 * k + 16), 16);
            r |= (uint64_t)(uint32_t)p << (32 * k);
        }
        return r;
    case 0xF6:
        for (k = 0; k < 64; k += 8) {
            int da = (int)((a >> k) & 0xFF) - (int)((b >> k) & 0xFF);
            r += (uint64_t)(da < 0 ? -da : da);
        }
        return r;
    }
    return a;
}

/* ── Decode ───────────────────────────────────────────────── */

static void mmx_touch(Ctx *x) { C->fpu_top = 0; C->fempty = 0; }

static uint64_t mm_rm(Ctx *x) { return x->mod == 3 ? C->mm[x->rm] : ld64(x, x->ea); }

static void xmm_rm(Ctx *x, uint32_t out[4])
{
    if (x->mod == 3) {
        memcpy(out, C->xmm[x->rm], 16);
    } else {
        const uint8_t *p = mem(x, x->ea, 16);
        int k;
        for (k = 0; k < 4; k++) out[k] = le32(p + 4 * k);
    }
}

static uint32_t xmm_rm32(Ctx *x) { return x->mod == 3 ? C->xmm[x->rm][0] : rd32(x, x->ea); }

static void xmm_store(Ctx *x, const uint32_t v[4])
{
    if (x->mod == 3) memcpy(C->xmm[x->rm], v, 16);
    else {
        uint8_t *p = mem(x, x->ea, 16);
        int k;
        for (k = 0; k < 4; k++) st_le32(p + 4 * k, v[k]);
    }
}

static void sse_float(Ctx *x, uint32_t op, int pfx)
{
    uint32_t *d = C->xmm[x->reg], s[4];
    int k;
    if (pfx == 0xF3) {
        uint32_t b = xmm_rm32(x);
        if (op == 0xC2) d[0] = cmp_lane((int)fetch8(x), d[0], b);
        else d[0] = lane(x, (int)op, d[0], b);
        return;
    }
    xmm_rm(x, s);
    if (op == 0xC2) {
        int pred = (int)fetch8(x);
        for (k = 0; k < 4; k++) d[k] = cmp_lane(pred, d[k], s[k]);
        return;
    }
    for (k = 0; k < 4; k++) d[k] = lane(x, (int)op, d[k], s[k]);
}

void x86i_sse(Ctx *x, uint32_t op, int pfx)
{
    uint32_t *d, s[4], t[4];
    uint64_t a, b;
    int k;

    if (pfx == 0x66 || (pfx == 0xF2) || (pfx == 0xF3 && !(op == 0x10 || op == 0x11 || op == 0x2A
            || op == 0x2C || op == 0x2D || (op >= 0x51 && op <= 0x53) || (op >= 0x58 && op <= 0x5F && op != 0x5A && op != 0x5B)
            || op == 0xC2)))
        bail(x, X86_STOP_UD, 0x0F00 | op);

    x86i_host_round(x, (int)((C->mxcsr >> 13) & 3));
    if (op == 0x77) {                       /* EMMS */
        C->fempty = 0xFF;
        return;
    }
    modrm(x);
    d = C->xmm[x->reg];
    switch (op) {
    /* ── SSE moves ── */
    case 0x10:
        if (pfx == 0xF3) {
            if (x->mod == 3) d[0] = C->xmm[x->rm][0];
            else { d[0] = rd32(x, x->ea); d[1] = d[2] = d[3] = 0; }
        } else {
            xmm_rm(x, s); memcpy(d, s, 16);
        }
        return;
    case 0x11:
        if (pfx == 0xF3) {
            if (x->mod == 3) C->xmm[x->rm][0] = d[0];
            else wr32(x, x->ea, d[0]);
        } else {
            memcpy(t, d, 16); xmm_store(x, t);
        }
        return;
    case 0x28: xmm_rm(x, s); memcpy(d, s, 16); return;          /* MOVAPS */
    case 0x29: case 0x2B: memcpy(t, d, 16); xmm_store(x, t); return;   /* MOVAPS store, MOVNTPS */
    case 0x12:
        if (x->mod == 3) { d[0] = C->xmm[x->rm][2]; d[1] = C->xmm[x->rm][3]; }   /* MOVHLPS */
        else { a = ld64(x, x->ea); d[0] = (uint32_t)a; d[1] = (uint32_t)(a >> 32); }
        return;
    case 0x13:
        if (x->mod == 3) bail(x, X86_STOP_UD, 0x0F13);
        st64(x, x->ea, (uint64_t)d[1] << 32 | d[0]);
        return;
    case 0x16:
        if (x->mod == 3) { d[2] = C->xmm[x->rm][0]; d[3] = C->xmm[x->rm][1]; }   /* MOVLHPS */
        else { a = ld64(x, x->ea); d[2] = (uint32_t)a; d[3] = (uint32_t)(a >> 32); }
        return;
    case 0x17:
        if (x->mod == 3) bail(x, X86_STOP_UD, 0x0F17);
        st64(x, x->ea, (uint64_t)d[3] << 32 | d[2]);
        return;
    case 0x14: xmm_rm(x, s); t[0] = d[0]; t[1] = s[0]; t[2] = d[1]; t[3] = s[1]; memcpy(d, t, 16); return;
    case 0x15: xmm_rm(x, s); t[0] = d[2]; t[1] = s[2]; t[2] = d[3]; t[3] = s[3]; memcpy(d, t, 16); return;
    case 0xC6: {                            /* SHUFPS */
        uint32_t imm;
        xmm_rm(x, s);
        imm = fetch8(x);
        t[0] = d[imm & 3]; t[1] = d[(imm >> 2) & 3]; t[2] = s[(imm >> 4) & 3]; t[3] = s[(imm >> 6) & 3];
        memcpy(d, t, 16);
        return;
    }
    case 0x50:                              /* MOVMSKPS */
        if (x->mod != 3) bail(x, X86_STOP_UD, 0x0F50);
        R(x->reg) = (C->xmm[x->rm][0] >> 31) | (C->xmm[x->rm][1] >> 31) << 1
                    | (C->xmm[x->rm][2] >> 31) << 2 | (C->xmm[x->rm][3] >> 31) << 3;
        return;
    case 0x54: case 0x55: case 0x56: case 0x57:
        xmm_rm(x, s);
        for (k = 0; k < 4; k++)
            d[k] = op == 0x54 ? d[k] & s[k] : op == 0x55 ? ~d[k] & s[k] : op == 0x56 ? d[k] | s[k] : d[k] ^ s[k];
        return;
    case 0x51: case 0x52: case 0x53: case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F:
    case 0xC2:
        sse_float(x, op, pfx);
        return;
    case 0x2E: case 0x2F: {                 /* UCOMISS / COMISS */
        uint32_t av = d[0], bv = xmm_rm32(x), fl;
        if (fnan(av) || fnan(bv)) fl = X86_ZF | X86_PF | X86_CF;
        else if (bf(av) > bf(bv)) fl = 0;
        else if (bf(av) < bf(bv)) fl = X86_CF;
        else fl = X86_ZF;
        F = (F & ~X86_STATUS) | fl | 2;
        return;
    }
    case 0x2A:
        if (pfx == 0xF3) { d[0] = i2f((int32_t)(x->mod == 3 ? R(x->rm) : rd32(x, x->ea)), (C->mxcsr >> 13) & 3); return; }
        a = mm_rm(x);
        if (x->mod == 3) mmx_touch(x);
        d[0] = i2f((int32_t)a, (C->mxcsr >> 13) & 3);
        d[1] = i2f((int32_t)(a >> 32), (C->mxcsr >> 13) & 3);
        return;
    case 0x2C: case 0x2D: {
        int rc = op == 0x2C ? 3 : (int)((C->mxcsr >> 13) & 3);
        if (pfx == 0xF3) { R(x->reg) = f2i(xmm_rm32(x), rc); return; }
        if (x->mod == 3) { s[0] = C->xmm[x->rm][0]; s[1] = C->xmm[x->rm][1]; }
        else { a = ld64(x, x->ea); s[0] = (uint32_t)a; s[1] = (uint32_t)(a >> 32); }
        mmx_touch(x);
        C->mm[x->reg] = (uint64_t)f2i(s[1], rc) << 32 | f2i(s[0], rc);
        return;
    }
    }

    /* ── MMX ── */
    mmx_touch(x);
    switch (op) {
    case 0x6E: C->mm[x->reg] = x->mod == 3 ? R(x->rm) : rd32(x, x->ea); return;
    case 0x7E:
        if (x->mod == 3) R(x->rm) = (uint32_t)C->mm[x->reg];
        else wr32(x, x->ea, (uint32_t)C->mm[x->reg]);
        return;
    case 0x6F: C->mm[x->reg] = mm_rm(x); return;
    case 0x7F: case 0xE7:
        if (x->mod == 3) { if (op == 0xE7) bail(x, X86_STOP_UD, 0x0FE7); C->mm[x->rm] = C->mm[x->reg]; }
        else st64(x, x->ea, C->mm[x->reg]);
        return;
    case 0x60: case 0x61: case 0x62: case 0x68: case 0x69: case 0x6A:
        b = mm_rm(x);
        C->mm[x->reg] = unpack(C->mm[x->reg], b, 8 << (op & 3), op >= 0x68);
        return;
    case 0x63: C->mm[x->reg] = pack(C->mm[x->reg], mm_rm(x), 16, 1); return;
    case 0x67: C->mm[x->reg] = pack(C->mm[x->reg], mm_rm(x), 16, 0); return;
    case 0x6B: C->mm[x->reg] = pack(C->mm[x->reg], mm_rm(x), 32, 1); return;
    case 0x71: case 0x72: case 0x73: {
        int bits = op == 0x71 ? 16 : op == 0x72 ? 32 : 64, kind;
        uint64_t cnt;
        if (x->mod != 3) bail(x, X86_STOP_UD, 0x0F00 | op);
        cnt = fetch8(x);
        kind = x->reg == 2 ? 0 : x->reg == 4 ? 1 : x->reg == 6 ? 2 : -1;
        if (kind < 0 || (kind == 1 && bits == 64)) bail(x, X86_STOP_UD, 0x0F00 | op);
        C->mm[x->rm] = mmx_shift(kind, C->mm[x->rm], cnt, bits);
        return;
    }
    case 0xD1: case 0xD2: case 0xD3: case 0xE1: case 0xE2: case 0xF1: case 0xF2: case 0xF3: {
        int bits = 8 << (op & 3), kind = op < 0xE0 ? 0 : op < 0xF0 ? 1 : 2;
        if ((op & 3) == 0) bail(x, X86_STOP_UD, 0x0F00 | op);
        C->mm[x->reg] = mmx_shift(kind, C->mm[x->reg], mm_rm(x), bits);
        return;
    }
    case 0xDB: C->mm[x->reg] &= mm_rm(x); return;
    case 0xDF: C->mm[x->reg] = ~C->mm[x->reg] & mm_rm(x); return;
    case 0xEB: C->mm[x->reg] |= mm_rm(x); return;
    case 0xEF: C->mm[x->reg] ^= mm_rm(x); return;
    case 0xFC: case 0xF8: case 0xEC: case 0xE8: case 0xDC: case 0xD8: case 0x74: case 0x64:
    case 0xDA: case 0xDE: case 0xE0:
        C->mm[x->reg] = simd((int)op, C->mm[x->reg], mm_rm(x), 8); return;
    case 0xFD: case 0xF9: case 0xED: case 0xE9: case 0xDD: case 0xD9: case 0x75: case 0x65:
    case 0xEA: case 0xEE: case 0xE3: case 0xD5: case 0xE5: case 0xE4:
        C->mm[x->reg] = simd((int)op, C->mm[x->reg], mm_rm(x), 16); return;
    case 0xFE: case 0xFA: case 0x76: case 0x66:
        C->mm[x->reg] = simd((int)op, C->mm[x->reg], mm_rm(x), 32); return;
    case 0xF5: {                            /* PMADDWD */
        uint64_t av = C->mm[x->reg], bv = mm_rm(x), r = 0;
        for (k = 0; k < 2; k++) {
            int32_t p = (int32_t)sx(av >> (32 * k), 16) * (int32_t)sx(bv >> (32 * k), 16)
                      + (int32_t)sx(av >> (32 * k + 16), 16) * (int32_t)sx(bv >> (32 * k + 16), 16);
            r |= (uint64_t)(uint32_t)p << (32 * k);
        }
        C->mm[x->reg] = r;
        return;
    }
    case 0xF6: {                            /* PSADBW */
        uint64_t av = C->mm[x->reg], bv = mm_rm(x), sum = 0;
        for (k = 0; k < 64; k += 8) {
            int da = (int)((av >> k) & 0xFF) - (int)((bv >> k) & 0xFF);
            sum += (uint64_t)(da < 0 ? -da : da);
        }
        C->mm[x->reg] = sum;
        return;
    }
    case 0x70: {                            /* PSHUFW */
        uint64_t v = mm_rm(x), r = 0;
        uint32_t imm = fetch8(x);
        for (k = 0; k < 4; k++) r |= ((v >> (16 * ((imm >> (2 * k)) & 3))) & 0xFFFF) << (16 * k);
        C->mm[x->reg] = r;
        return;
    }
    case 0xC4: {                            /* PINSRW */
        uint32_t v = x->mod == 3 ? R(x->rm) : rd16(x, x->ea), sh = 16 * (fetch8(x) & 3);
        C->mm[x->reg] = (C->mm[x->reg] & ~(0xFFFFull << sh)) | ((uint64_t)(v & 0xFFFF) << sh);
        return;
    }
    case 0xC5:                              /* PEXTRW */
        if (x->mod != 3) bail(x, X86_STOP_UD, 0x0FC5);
        R(x->reg) = (uint32_t)(C->mm[x->rm] >> (16 * (fetch8(x) & 3))) & 0xFFFF;
        return;
    case 0xD7: {                            /* PMOVMSKB */
        uint32_t r = 0;
        if (x->mod != 3) bail(x, X86_STOP_UD, 0x0FD7);
        for (k = 0; k < 8; k++) r |= (uint32_t)((C->mm[x->rm] >> (8 * k + 7)) & 1) << k;
        R(x->reg) = r;
        return;
    }
    case 0xF7: {                            /* MASKMOVQ to [edi] */
        uint64_t v = C->mm[x->reg], msk;
        if (x->mod != 3) bail(x, X86_STOP_UD, 0x0FF7);
        msk = C->mm[x->rm];
        for (k = 0; k < 8; k++)
            if ((msk >> (8 * k + 7)) & 1) wr8(x, R(X86_EDI) + x->seg + (uint32_t)k, (uint32_t)(v >> (8 * k)));
        return;
    }
    }
    bail(x, X86_STOP_UNSUPPORTED, 0x0F00 | op);
}
