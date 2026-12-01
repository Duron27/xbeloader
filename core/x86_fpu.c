/* x87 floating point for the interpreter (escape opcodes D8-DF), plus
 * FXSAVE/FXRSTOR. Registers are host doubles: precision control rounds
 * arithmetic results to single when the title asks for 24 bits (Xbox D3D
 * does), and the rounding field drives integer conversions and frndint.
 * Exceptions stay masked and unrecorded; NaNs follow the x87's rules, not
 * the host's (the default NaN is negative, a NaN operand propagates). */
#include <math.h>

#include "x86_int.h"

#define C (x->c)

static uint64_t dbits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
static double bitsd(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
static const uint64_t INDEF64 = 0xFFF8000000000000ull;

static void st_le64(uint8_t *p, uint64_t v) { st_le32(p, (uint32_t)v); st_le32(p + 4, (uint32_t)(v >> 32)); }
static uint64_t le64(const uint8_t *p) { return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32; }

/* ── Stack ────────────────────────────────────────────────── */

static int phys(Ctx *x, int k) { return (int)((C->fpu_top + (uint32_t)k) & 7); }

static double ST(Ctx *x, int k)
{
    int p = phys(x, k);
    if (C->fempty & (1 << p))
        return bitsd(INDEF64);      /* stack underflow, masked: the indefinite */
    return C->st[p];
}

static void set_st(Ctx *x, int k, double v)
{
    int p = phys(x, k);
    C->st[p] = v;
    C->fempty &= (uint8_t)~(1 << p);
    C->fint_ok &= (uint8_t)~(1 << p);
}

static void fpush(Ctx *x, double v)
{
    C->fpu_top = (C->fpu_top - 1) & 7;
    set_st(x, 0, v);
}

static void fpop(Ctx *x)
{
    C->fempty |= (uint8_t)(1 << phys(x, 0));
    C->fpu_top = (C->fpu_top + 1) & 7;
}

/* ── Rounding and NaNs ────────────────────────────────────── */

static double quiet(double v) { return bitsd(dbits(v) | 0x0008000000000000ull); }

static double fix2(Ctx *x, double r, double a, double b);

/* Rounds a double to a 24-bit significand the way the x87 does at single
 * precision: once, from the exact result (err = exact - r, sign is all that
 * matters), keeping the double's exponent range. */
static double round24(Ctx *x, double r, double err)
{
    uint64_t b = dbits(r), low = b & 0x1FFFFFFFull, base = b & ~0x1FFFFFFFull;
    uint32_t e = (uint32_t)(b >> 52) & 0x7FF;
    int neg = (int)(b >> 63), up;
    if (e == 0 || e == 0x7FF || low == 0)
        return r;
    switch ((C->fcw >> 10) & 3) {
    case 1: up = neg; break;            /* down: magnitude grows when negative */
    case 2: up = !neg; break;
    case 3: up = 0; break;
    default:
        if (low != 0x10000000ull) up = low > 0x10000000ull;
        else if (err != 0) up = (err > 0) != neg;
        else up = (int)((base >> 29) & 1);
        break;
    }
    return bitsd(up ? base + 0x20000000ull : base);
}

/* Result of a two-operand operation: NaN operands propagate (the larger
 * significand if both), an invalid operation gives the indefinite, and
 * precision control rounds the rest. */
static double fix2e(Ctx *x, double r, double a, double b, double err)
{
    if (!isnan(a) && !isnan(b) && !isnan(r) && ((C->fcw >> 8) & 3) == 0)
        return round24(x, r, err);
    return fix2(x, r, a, b);
}

static double fix2(Ctx *x, double r, double a, double b)
{
    int na = isnan(a), nb = isnan(b);
    if (na || nb) {
        if (na && nb) {
            uint64_t ma = dbits(a) & 0x000FFFFFFFFFFFFFull, mb = dbits(b) & 0x000FFFFFFFFFFFFFull;
            return quiet((ma | 0x0008000000000000ull) >= (mb | 0x0008000000000000ull) ? a : b);
        }
        return quiet(na ? a : b);
    }
    if (isnan(r))
        return bitsd(INDEF64);
    if (((C->fcw >> 8) & 3) == 0)
        return round24(x, r, 0);
    return r;
}

static double fix1(Ctx *x, double r, double a)
{
    if (isnan(a)) return quiet(a);
    if (isnan(r)) return bitsd(INDEF64);
    if (((C->fcw >> 8) & 3) == 0) return round24(x, r, 0);
    return r;
}

/* Round to an integer per a rounding-control value (0 nearest-even, 1 down,
 * 2 up, 3 toward zero). */
static double round_rc(double v, int rc)
{
    double f;
    if (isnan(v) || isinf(v)) return v;
    /* the result keeps v's sign (-0.3 -> -0; and libm can give -0 for +0
     * under a directed host rounding mode) */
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

static int64_t to_int(Ctx *x, double v, int bits, int chop)
{
    double r = round_rc(v, chop ? 3 : (C->fcw >> 10) & 3);
    double lim = ldexp(1.0, bits - 1);
    int64_t indef = (int64_t)(-(lim));
    if (isnan(r) || r >= lim || r < -lim)
        return bits == 64 ? INT64_MIN : indef;
    return (int64_t)r;
}

/* ── Memory formats ───────────────────────────────────────── */

static double f32_to_d(uint32_t b)
{
    float f;
    if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu)) {    /* NaN: quiet, keep payload */
        uint64_t d = ((uint64_t)(b >> 31) << 63) | 0x7FF8000000000000ull | ((uint64_t)(b & 0x003FFFFFu) << 29);
        return bitsd(d);
    }
    memcpy(&f, &b, 4);
    return (double)f;
}

static uint32_t d_to_f32(Ctx *x, double d)
{
    float f;
    uint32_t b;
    if (isnan(d)) {
        uint64_t q = dbits(d);
        return (uint32_t)(q >> 63) << 31 | 0x7FC00000u | (uint32_t)((q >> 29) & 0x003FFFFFu);
    }
    (void)x;
    f = (float)d;
    memcpy(&b, &f, 4);
    return b;
}

static double m64_to_d(uint64_t b)
{
    double d = bitsd(b);
    return isnan(d) ? quiet(d) : d;
}

/* 80-bit extended <-> double */
static void d_to_ext(double d, uint8_t *p)
{
    uint64_t b = dbits(d), m = b & 0x000FFFFFFFFFFFFFull, mant;
    uint32_t e = (uint32_t)(b >> 52) & 0x7FF, sign = (uint32_t)(b >> 63);
    uint32_t ex;
    if (e == 0) {
        if (m == 0) { mant = 0; ex = 0; }
        else {
            int sh = 0;
            while (!(m & (1ull << 52))) { m <<= 1; sh++; }
            ex = (uint32_t)(1 - 1023 + 16383 - sh);
            mant = m << 11;
        }
    } else if (e == 0x7FF) {
        ex = 0x7FFF;
        mant = (1ull << 63) | (m << 11);
    } else {
        ex = e - 1023 + 16383;
        mant = (1ull << 63) | (m << 11);
    }
    st_le64(p, mant);
    st_le16(p + 8, (uint16_t)(ex | sign << 15));
}

static double ext_to_d(const uint8_t *p)
{
    uint64_t mant = le64(p);
    uint32_t se = le16(p + 8), ex = se & 0x7FFF;
    int sign = (int)(se >> 15);
    double v;
    if (ex == 0x7FFF) {
        if ((mant << 1) == 0)
            v = INFINITY;
        else
            return bitsd(((uint64_t)sign << 63) | 0x7FF8000000000000ull | ((mant >> 11) & 0x0007FFFFFFFFFFFFull));
    } else if (mant == 0) {
        v = 0.0;
    } else {
        v = ldexp((double)mant, (int)ex - 16383 - 63 + (ex == 0 ? 1 : 0));
    }
    return sign ? -v : v;
}

/* ── Status word, compare ─────────────────────────────────── */

enum { FC0 = 0x0100, FC1 = 0x0200, FC2 = 0x0400, FC3 = 0x4000 };

static uint16_t fsw_full(Ctx *x)
{
    return (uint16_t)((C->fsw & ~0x3800u) | ((C->fpu_top & 7) << 11));
}

static void setcc(Ctx *x, uint16_t cc)
{
    C->fsw = (uint16_t)((C->fsw & ~(FC0 | FC1 | FC2 | FC3)) | cc);
}

static void fcompare(Ctx *x, double a, double b)
{
    if (isnan(a) || isnan(b)) setcc(x, FC0 | FC2 | FC3);
    else if (a > b) setcc(x, 0);
    else if (a < b) setcc(x, FC0);
    else setcc(x, FC3);
}

static void fcomi(Ctx *x, double a, double b)
{
    uint32_t f;
    if (isnan(a) || isnan(b)) f = X86_ZF | X86_PF | X86_CF;
    else if (a > b) f = 0;
    else if (a < b) f = X86_CF;
    else f = X86_ZF;
    F = (F & ~X86_STATUS) | f | 2;
    C->fsw &= (uint16_t)~FC1;
}

static uint16_t ftw_full(Ctx *x)
{
    uint16_t tw = 0;
    int i;
    for (i = 0; i < 8; i++) {
        uint32_t t;
        if (C->fempty & (1 << i)) t = 3;
        else if (C->st[i] == 0) t = 1;
        else if (isnan(C->st[i]) || isinf(C->st[i]) || fpclassify(C->st[i]) == FP_SUBNORMAL) t = 2;
        else t = 0;
        tw |= (uint16_t)(t << (2 * i));
    }
    return tw;
}

static void fxam(Ctx *x)
{
    int p = phys(x, 0);
    double v = C->st[p];
    uint16_t cc = signbit(v) ? FC1 : 0;
    if (C->fempty & (1 << p)) cc |= FC3 | FC0;
    else if (isnan(v)) cc |= FC0;
    else if (isinf(v)) cc |= FC2 | FC0;
    else if (v == 0) cc |= FC3;
    else if (fpclassify(v) == FP_SUBNORMAL) cc |= FC3 | FC2;
    else cc |= FC2;
    setcc(x, cc);
}

static void fninit(X86 *c)
{
    c->fcw = 0x037F;
    c->fsw = 0;
    c->fpu_top = 0;
    c->fempty = 0xFF;
    c->fint_ok = 0;
}

void x86i_fpu_init(X86 *c)
{
    fninit(c);
    c->mxcsr = 0x1F80;
}

/* FNSTENV / FLDENV (32-bit protected layout, 28 bytes) */
static void stenv(Ctx *x, uint32_t a)
{
    uint8_t *p = mem(x, a, 28);
    memset(p, 0, 28);
    st_le16(p + 0, C->fcw); st_le16(p + 2, 0xFFFF);
    st_le16(p + 4, fsw_full(x)); st_le16(p + 6, 0xFFFF);
    st_le16(p + 8, ftw_full(x)); st_le16(p + 10, 0xFFFF);
}

static void ldenv(Ctx *x, uint32_t a)
{
    uint8_t *p = mem(x, a, 28);
    uint16_t tw = le16(p + 8), sw = le16(p + 4);
    int i;
    C->fcw = le16(p);
    C->fsw = (uint16_t)(sw & ~0x3800u);
    C->fpu_top = (sw >> 11) & 7;
    C->fempty = 0;
    for (i = 0; i < 8; i++)
        if (((tw >> (2 * i)) & 3) == 3) C->fempty |= (uint8_t)(1 << i);
}

/* ── Arithmetic ───────────────────────────────────────────── */

/* exact - (p + q) rounded, by TwoSum (valid when rounding to nearest) */
static double sum_err(double p, double q, double s)
{
    double bb = s - p;
    return (p - (s - bb)) + (q - bb);
}

static double div_err(double p, double q, double r)
{
    double rem = fma(-r, q, p);     /* p - r*q exactly */
    return (rem < 0) != (q < 0) ? -1.0 : rem == 0 ? 0.0 : 1.0;
}

/* op: 0 add 1 mul 2 com 3 comp 4 sub 5 subr 6 div 7 divr. Returns a op b. */
static double arith(Ctx *x, int op, double a, double b)
{
    double r;
    switch (op) {
    case 0: r = a + b; return fix2e(x, r, a, b, sum_err(a, b, r));
    case 1: r = a * b; return fix2e(x, r, a, b, fma(a, b, -r));
    case 4: r = a - b; return fix2e(x, r, a, b, sum_err(a, -b, r));
    case 5: r = b - a; return fix2e(x, r, b, a, sum_err(b, -a, r));
    case 6: r = a / b; return fix2e(x, r, a, b, div_err(a, b, r));
    default: r = b / a; return fix2e(x, r, b, a, div_err(b, a, r));
    }
}

static void mem_arith(Ctx *x, int op, double m)
{
    if (op == 2 || op == 3) {
        fcompare(x, ST(x, 0), m);
        if (op == 3) fpop(x);
        return;
    }
    set_st(x, 0, arith(x, op, ST(x, 0), m));
}

static double fprem(Ctx *x, double a, double b, int ieee)
{
    double q, r;
    uint64_t qi;
    if (isnan(a) || isnan(b) || isinf(a) || b == 0) {
        setcc(x, 0);
        return isnan(a) ? quiet(a) : isnan(b) ? quiet(b) : bitsd(INDEF64);
    }
    r = ieee ? remainder(a, b) : fmod(a, b);     /* exact */
    q = round_rc((a - r) / b, 0);                   /* the integer quotient; low bits exact below 2^52 */
    qi = (uint64_t)fabs(q);
    setcc(x, (uint16_t)(((qi & 4) ? FC0 : 0) | ((qi & 1) ? FC1 : 0) | ((qi & 2) ? FC3 : 0)));
    return r;
}

void x86i_x87(Ctx *x, uint32_t op)
{
    int reg, i;
    double a, b, v;
    uint32_t addr;

    x86i_host_round(x, (C->fcw >> 10) & 3);
    modrm(x);
    reg = x->reg;
    if (x->mod != 3) {
        addr = x->ea;
        switch (op) {
        case 0xD8: mem_arith(x, reg, f32_to_d(rd32(x, addr))); return;
        case 0xDA: mem_arith(x, reg, (double)(int32_t)rd32(x, addr)); return;
        case 0xDC: mem_arith(x, reg, m64_to_d(le64(mem(x, addr, 8)))); return;
        case 0xDE: mem_arith(x, reg, (double)(int16_t)rd16(x, addr)); return;
        case 0xD9:
            switch (reg) {
            case 0: fpush(x, f32_to_d(rd32(x, addr))); return;
            case 2: wr32(x, addr, d_to_f32(x, ST(x, 0))); return;
            case 3: wr32(x, addr, d_to_f32(x, ST(x, 0))); fpop(x); return;
            case 4: ldenv(x, addr); return;
            case 5: C->fcw = (uint16_t)rd16(x, addr); return;
            case 6: stenv(x, addr); C->fcw |= 0x3F; return;
            case 7: wr16(x, addr, C->fcw); return;
            default: bail(x, X86_STOP_UD, 0);
            }
            return;
        case 0xDB:
            switch (reg) {
            case 0: fpush(x, (double)(int32_t)rd32(x, addr)); return;
            case 2: wr32(x, addr, (uint32_t)to_int(x, ST(x, 0), 32, 0)); return;
            case 3: wr32(x, addr, (uint32_t)to_int(x, ST(x, 0), 32, 0)); fpop(x); return;
            case 5: fpush(x, ext_to_d(mem(x, addr, 10))); return;
            case 7: d_to_ext(ST(x, 0), mem(x, addr, 10)); fpop(x); return;
            default: bail(x, X86_STOP_UD, 0);
            }
            return;
        case 0xDD:
            switch (reg) {
            case 0: fpush(x, m64_to_d(le64(mem(x, addr, 8)))); return;
            case 2: st_le64(mem(x, addr, 8), dbits(ST(x, 0))); return;
            case 3: st_le64(mem(x, addr, 8), dbits(ST(x, 0))); fpop(x); return;
            case 4: {   /* FRSTOR */
                uint8_t *p = mem(x, addr, 108);
                ldenv(x, addr);
                C->fint_ok = 0;
                for (i = 0; i < 8; i++) {
                    int pr = phys(x, i);
                    C->st[pr] = ext_to_d(p + 28 + 10 * i);
                }
                return;
            }
            case 6: {   /* FNSAVE */
                uint8_t *p = mem(x, addr, 108);
                stenv(x, addr);
                for (i = 0; i < 8; i++)
                    d_to_ext(C->st[phys(x, i)], p + 28 + 10 * i);
                fninit(C);
                return;
            }
            case 7: wr16(x, addr, fsw_full(x)); return;
            default: bail(x, X86_STOP_UD, 0);
            }
            return;
        default:    /* DF */
            switch (reg) {
            case 0: fpush(x, (double)(int16_t)rd16(x, addr)); return;
            case 2: wr16(x, addr, (uint32_t)to_int(x, ST(x, 0), 16, 0)); return;
            case 3: wr16(x, addr, (uint32_t)to_int(x, ST(x, 0), 16, 0)); fpop(x); return;
            case 5: {
                int64_t v = (int64_t)le64(mem(x, addr, 8));
                fpush(x, (double)v);
                C->fint[phys(x, 0)] = v;
                C->fint_ok |= (uint8_t)(1 << phys(x, 0));
                return;
            }
            case 7: {
                int p0 = phys(x, 0);
                uint64_t v = (C->fint_ok & (1 << p0)) && !(C->fempty & (1 << p0))
                             ? (uint64_t)C->fint[p0] : (uint64_t)to_int(x, ST(x, 0), 64, 0);
                st_le64(mem(x, addr, 8), v);
                fpop(x);
                return;
            }
            default: bail(x, X86_STOP_UNSUPPORTED, (op << 8) | (uint32_t)reg);    /* fbld/fbstp */
            }
            return;
        }
    }

    i = x->rm;
    switch (op) {
    case 0xD8:
        if (reg == 2 || reg == 3) { fcompare(x, ST(x, 0), ST(x, i)); if (reg == 3) fpop(x); }
        else set_st(x, 0, arith(x, reg, ST(x, 0), ST(x, i)));
        return;
    case 0xDC:      /* ST(i) = ST(i) op ST(0); the sub/div pairs are swapped */
        if (reg == 2 || reg == 3) { fcompare(x, ST(x, 0), ST(x, i)); if (reg == 3) fpop(x); return; }
        { static const int map[8] = { 0, 1, 2, 3, 5, 4, 7, 6 };
          set_st(x, i, arith(x, map[reg], ST(x, i), ST(x, 0))); }
        return;
    case 0xDE:
        if (reg == 3) {
            if (i != 1) bail(x, X86_STOP_UD, 0);
            fcompare(x, ST(x, 0), ST(x, 1)); fpop(x); fpop(x);          /* FCOMPP */
            return;
        }
        if (reg == 2) { fcompare(x, ST(x, 0), ST(x, i)); fpop(x); return; }
        { static const int map[8] = { 0, 1, 2, 3, 5, 4, 7, 6 };
          set_st(x, i, arith(x, map[reg], ST(x, i), ST(x, 0))); }
        fpop(x);
        return;
    case 0xD9:
        switch (reg) {
        case 0: fpush(x, ST(x, i)); return;
        case 1: a = ST(x, 0); set_st(x, 0, ST(x, i)); set_st(x, i, a); return;   /* FXCH */
        case 2: if (i == 0) return; break;                                         /* FNOP */
        case 3: set_st(x, i, ST(x, 0)); fpop(x); return;                           /* FSTP1 alias */
        case 4:
            switch (i) {
            case 0: set_st(x, 0, -ST(x, 0)); return;
            case 1: set_st(x, 0, fabs(ST(x, 0))); return;
            case 4: fcompare(x, ST(x, 0), 0.0); return;
            case 5: fxam(x); return;
            }
            break;
        case 5: {
            static const double k[7] = { 1.0, 3.321928094887362348, 1.442695040888963407,
                                         3.141592653589793116, 0.301029995663981199,
                                         0.693147180559945286, 0.0 };
            if (i < 7) { fpush(x, k[i]); return; }
            break;
        }
        case 6:
            a = ST(x, 0);
            switch (i) {
            case 0: set_st(x, 0, fix1(x, expm1(a * 0.693147180559945309417), a)); return;                 /* F2XM1 */
            case 1: b = ST(x, 1); set_st(x, 1, fix2(x, b * log2(a), a, b)); fpop(x); return;   /* FYL2X */
            case 2: set_st(x, 0, fix1(x, tan(a), a)); fpush(x, 1.0); setcc(x, 0); return;   /* FPTAN */
            case 3: b = ST(x, 1); set_st(x, 1, fix2(x, atan2(b, a), b, a)); fpop(x); return; /* FPATAN */
            case 4: {   /* FXTRACT */
                int e;
                double m;
                if (a == 0 || isinf(a) || isnan(a)) {
                    set_st(x, 0, a == 0 ? -INFINITY : isinf(a) ? INFINITY : quiet(a));
                    fpush(x, isnan(a) ? quiet(a) : a);
                    return;
                }
                m = frexp(a, &e);
                set_st(x, 0, (double)(e - 1));
                fpush(x, m * 2);
                return;
            }
            case 5: set_st(x, 0, fprem(x, a, ST(x, 1), 1)); return;                   /* FPREM1 */
            case 6: C->fpu_top = (C->fpu_top - 1) & 7; return;                       /* FDECSTP */
            case 7: C->fpu_top = (C->fpu_top + 1) & 7; return;                       /* FINCSTP */
            }
            break;
        default:    /* 7 */
            a = ST(x, 0);
            switch (i) {
            case 0: set_st(x, 0, fprem(x, a, ST(x, 1), 0)); return;                   /* FPREM */
            case 1: b = ST(x, 1); set_st(x, 1, fix2(x, b * (log1p(a) * 1.44269504088896340736), a, b)); fpop(x); return;
            case 2: set_st(x, 0, fix1(x, sqrt(a), a)); return;
            case 3: v = cos(a); set_st(x, 0, fix1(x, sin(a), a)); fpush(x, fix1(x, v, a)); setcc(x, 0); return;
            case 4: set_st(x, 0, round_rc(a, (C->fcw >> 10) & 3)); return;            /* FRNDINT */
            case 5: b = ST(x, 1); set_st(x, 0, fix2(x, ldexp(a, isnan(b) ? 0 : (int)fmax(fmin(trunc(b), 65536), -65536)), a, b)); return;
            case 6: set_st(x, 0, fix1(x, sin(a), a)); setcc(x, 0); return;
            default: set_st(x, 0, fix1(x, cos(a), a)); setcc(x, 0); return;
            }
        }
        bail(x, X86_STOP_UD, 0);
        return;
    case 0xDA:
        if (reg == 5 && i == 1) { fcompare(x, ST(x, 0), ST(x, 1)); fpop(x); fpop(x); return; }   /* FUCOMPP */
        if (reg < 4) {
            static const uint32_t fl[4] = { X86_CF, X86_ZF, X86_CF | X86_ZF, X86_PF };
            if (F & fl[reg]) set_st(x, 0, ST(x, i));            /* FCMOVB/E/BE/U */
            return;
        }
        bail(x, X86_STOP_UD, 0);
        return;
    case 0xDB:
        if (reg < 4) {
            static const uint32_t fl[4] = { X86_CF, X86_ZF, X86_CF | X86_ZF, X86_PF };
            if (!(F & fl[reg])) set_st(x, 0, ST(x, i));         /* FCMOVNB/NE/NBE/NU */
            return;
        }
        if (reg == 4) {
            if (i == 2) { C->fsw &= 0x7F00; return; }           /* FNCLEX */
            if (i == 3) { fninit(C); return; }                  /* FNINIT */
            if (i == 0 || i == 1 || i == 4) return;             /* FENI/FDISI/FSETPM: no-ops */
        }
        if (reg == 5 || reg == 6) { fcomi(x, ST(x, 0), ST(x, i)); return; }   /* FUCOMI / FCOMI */
        bail(x, X86_STOP_UD, 0);
        return;
    case 0xDD:
        switch (reg) {
        case 0: C->fempty |= (uint8_t)(1 << phys(x, i)); return;   /* FFREE */
        case 1: a = ST(x, 0); set_st(x, 0, ST(x, i)); set_st(x, i, a); return;
        case 2: set_st(x, i, ST(x, 0)); return;                     /* FST ST(i) */
        case 3: set_st(x, i, ST(x, 0)); fpop(x); return;            /* FSTP ST(i) */
        case 4: fcompare(x, ST(x, 0), ST(x, i)); return;            /* FUCOM */
        case 5: fcompare(x, ST(x, 0), ST(x, i)); fpop(x); return;   /* FUCOMP */
        }
        bail(x, X86_STOP_UD, 0);
        return;
    default:        /* DF */
        if (reg == 4 && i == 0) { setreg(x, X86_EAX, 2, fsw_full(x)); return; }     /* FNSTSW AX */
        if (reg == 5 || reg == 6) { fcomi(x, ST(x, 0), ST(x, i)); fpop(x); return; } /* FUCOMIP / FCOMIP */
        if (reg == 0) { C->fempty |= (uint8_t)(1 << phys(x, i)); fpop(x); return; }  /* FFREEP */
        if (reg == 1) { a = ST(x, 0); set_st(x, 0, ST(x, i)); set_st(x, i, a); return; }
        if (reg == 2 || reg == 3) { set_st(x, i, ST(x, 0)); fpop(x); return; }
        bail(x, X86_STOP_UD, 0);
        return;
    }
}

/* FXSAVE / FXRSTOR (512 bytes) */
void x86i_fxsave(Ctx *x, int restore)
{
    uint8_t *p = mem(x, x->ea, 512);
    int i;
    if (!restore) {
        uint8_t tw = 0;
        memset(p, 0, 512);
        st_le16(p + 0, C->fcw);
        st_le16(p + 2, fsw_full(x));
        for (i = 0; i < 8; i++) if (!(C->fempty & (1 << i))) tw |= (uint8_t)(1 << i);
        p[4] = tw;
        st_le32(p + 24, C->mxcsr);
        st_le32(p + 28, 0x0000FFBF);
        for (i = 0; i < 8; i++) d_to_ext(C->st[phys(x, i)], p + 32 + 16 * i);
        for (i = 0; i < 8; i++) {
            int k;
            for (k = 0; k < 4; k++) st_le32(p + 160 + 16 * i + 4 * k, C->xmm[i][k]);
        }
    } else {
        uint16_t sw = le16(p + 2);
        C->fcw = le16(p);
        C->fsw = (uint16_t)(sw & ~0x3800u);
        C->fpu_top = (sw >> 11) & 7;
        C->fempty = (uint8_t)~p[4];
        C->fint_ok = 0;
        C->mxcsr = le32(p + 24) & 0xFFBF;
        for (i = 0; i < 8; i++) C->st[phys(x, i)] = ext_to_d(p + 32 + 16 * i);
        for (i = 0; i < 8; i++) {
            int k;
            for (k = 0; k < 4; k++) C->xmm[i][k] = le32(p + 160 + 16 * i + 4 * k);
        }
    }
}
