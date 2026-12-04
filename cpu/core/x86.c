/* x86-32 interpreter: decoder, integer ALU with exact flags, string ops.
 * See x86.h. Flags are computed eagerly; undefined flags follow what a
 * Pentium III-class core leaves where it is cheap, and the PC harness masks
 * the rest. */
#include "x86.h"

#include "x86_int.h"

/* ── Flags ─────────────────────────────────────────────────── */


static uint32_t parity(uint32_t v)
{
    v &= 0xFF;
    v ^= v >> 4; v ^= v >> 2; v ^= v >> 1;
    return (v & 1) ? 0 : X86_PF;
}

static uint32_t szp(uint32_t res, int sz)
{
    uint32_t f = parity(res);
    res &= mask_of(sz);
    if (!res) f |= X86_ZF;
    if (res & msb_of(sz)) f |= X86_SF;
    return f;
}

static void setf(Ctx *x, uint32_t f) { F = (F & ~X86_STATUS) | f | 2; }

enum { OP_ADD, OP_OR, OP_ADC, OP_SBB, OP_AND, OP_SUB, OP_XOR, OP_CMP };

static uint32_t alu(Ctx *x, int op, int sz, uint32_t d, uint32_t s)
{
    uint32_t m = mask_of(sz), msb = msb_of(sz), res, f, cf = F & X86_CF;
    d &= m; s &= m;
    switch (op) {
    case OP_ADD: case OP_ADC: {
        uint64_t wide = (uint64_t)d + s + (op == OP_ADC ? cf : 0);
        res = (uint32_t)wide & m;
        f = szp(res, sz) | ((wide > m) ? X86_CF : 0)
            | (((d ^ res) & (s ^ res) & msb) ? X86_OF : 0) | ((d ^ s ^ res) & X86_AF);
        break;
    }
    case OP_SUB: case OP_SBB: case OP_CMP: {
        uint64_t sub = (uint64_t)s + (op == OP_SBB ? cf : 0);
        res = (uint32_t)(d - sub) & m;
        f = szp(res, sz) | (((uint64_t)d < sub) ? X86_CF : 0)
            | (((d ^ s) & (d ^ res) & msb) ? X86_OF : 0) | ((d ^ s ^ res) & X86_AF);
        break;
    }
    case OP_OR:  res = d | s; f = szp(res, sz); break;
    case OP_AND: res = d & s; f = szp(res, sz); break;
    default:     res = d ^ s; f = szp(res, sz); break;   /* XOR */
    }
    setf(x, f);
    return res;
}

static uint32_t incdec(Ctx *x, int sz, uint32_t d, int dec)
{
    uint32_t m = mask_of(sz), msb = msb_of(sz), res, f;
    d &= m;
    res = (dec ? d - 1 : d + 1) & m;
    f = szp(res, sz) | ((d ^ 1 ^ res) & X86_AF) | (F & X86_CF);
    if (dec ? d == msb : res == msb)
        f |= X86_OF;
    setf(x, f);
    return res;
}

static int cond(Ctx *x, int cc)
{
    uint32_t f = F;
    int r;
    switch (cc >> 1) {
    case 0: r = !!(f & X86_OF); break;
    case 1: r = !!(f & X86_CF); break;
    case 2: r = !!(f & X86_ZF); break;
    case 3: r = !!(f & (X86_CF | X86_ZF)); break;
    case 4: r = !!(f & X86_SF); break;
    case 5: r = !!(f & X86_PF); break;
    case 6: r = !!(f & X86_SF) != !!(f & X86_OF); break;
    default: r = (f & X86_ZF) || (!!(f & X86_SF) != !!(f & X86_OF)); break;
    }
    return (cc & 1) ? !r : r;
}

/* Shifts and rotates (group 2). Count already masked to 5 bits. */
static uint32_t shift(Ctx *x, int op, int sz, uint32_t v, uint32_t cnt)
{
    uint32_t m = mask_of(sz), msb = msb_of(sz), bits = (uint32_t)sz * 8, res = v & m, f = F;
    uint32_t cf;
    v &= m;
    if (cnt == 0)
        return v;
    switch (op) {
    case 0: {   /* ROL */
        uint32_t c = cnt % bits;
        res = c ? ((v << c) | (v >> (bits - c))) & m : v;
        cf = res & 1;
        f = (f & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0) | ((((res & msb) != 0) ^ cf) ? X86_OF : 0);
        break;
    }
    case 1: {   /* ROR */
        uint32_t c = cnt % bits;
        res = c ? ((v >> c) | (v << (bits - c))) & m : v;
        cf = (res & msb) != 0;
        f = (f & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0)
            | ((((res & msb) != 0) ^ ((res & (msb >> 1)) != 0)) ? X86_OF : 0);
        break;
    }
    case 2: case 3: {   /* RCL, RCR: rotate through CF, bits+1 wide */
        uint32_t c = cnt % (bits + 1), i;
        cf = (f & X86_CF) != 0;
        for (i = 0; i < c; i++) {
            if (op == 2) {
                uint32_t out = (res & msb) != 0;
                res = ((res << 1) | cf) & m;
                cf = out;
            } else {
                uint32_t out = res & 1;
                res = (res >> 1) | (cf ? msb : 0);
                cf = out;
            }
        }
        if (op == 2)
            f = (f & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0) | ((((res & msb) != 0) ^ cf) ? X86_OF : 0);
        else
            f = (f & ~(X86_CF | X86_OF)) | (cf ? X86_CF : 0)
                | ((((res & msb) != 0) ^ ((res & (msb >> 1)) != 0)) ? X86_OF : 0);
        break;
    }
    case 4: case 6:     /* SHL (SAL) */
        res = cnt < 32 ? (v << cnt) & m : 0;
        cf = cnt <= bits ? (v >> (bits - cnt)) & 1 : 0;
        f = szp(res, sz) | (cf ? X86_CF : 0) | ((((res & msb) != 0) ^ cf) ? X86_OF : 0);
        f |= (F & X86_AF);
        break;
    case 5:             /* SHR */
        res = cnt < 32 ? v >> cnt : 0;
        cf = cnt <= bits ? (v >> (cnt - 1)) & 1 : 0;
        f = szp(res, sz) | (cf ? X86_CF : 0) | ((v & msb) ? X86_OF : 0);
        f |= (F & X86_AF);
        break;
    default: {          /* SAR */
        uint32_t s = sext(v, sz);
        uint32_t c = cnt < bits ? cnt : bits - 1;
        res = (uint32_t)((int32_t)s >> c) & m;
        cf = cnt < bits ? ((int32_t)s >> (cnt - 1)) & 1 : (s >> 31) & 1;
        f = szp(res, sz) | (cf ? X86_CF : 0);
        f |= (F & X86_AF);
        break;
    }
    }
    if (op < 4)
        F = (F & ~(X86_CF | X86_OF)) | (f & (X86_CF | X86_OF));
    else
        setf(x, f);
    return res;
}

/* SHLD / SHRD (32/16-bit). */
static uint32_t shxd(Ctx *x, int left, int sz, uint32_t d, uint32_t s, uint32_t cnt)
{
    uint32_t bits = (uint32_t)sz * 8, m = mask_of(sz), msb = msb_of(sz), res, cf, f;
    cnt &= 31;
    d &= m; s &= m;
    if (cnt == 0)
        return d;
    /* 16-bit counts above 16 are undefined; the harness masks them. */
    if (left) {
        res = 0;
        if (cnt <= bits) {
            res = (uint32_t)((((uint64_t)d << cnt) | ((uint64_t)s >> (bits - cnt))) & m);
            cf = (d >> (bits - cnt)) & 1;
        } else {
            cf = 0;
        }
    } else {
        if (cnt <= bits) {
            res = (uint32_t)((((uint64_t)d >> cnt) | ((uint64_t)s << (bits - cnt))) & m);
            cf = (d >> (cnt - 1)) & 1;
        } else {
            res = 0;
            cf = 0;
        }
    }
    f = szp(res, sz) | (cf ? X86_CF : 0) | ((((res ^ d) & msb) != 0) ? X86_OF : 0) | (F & X86_AF);
    setf(x, f);
    return res;
}

/* ── Group 3: test/not/neg/mul/imul/div/idiv ───────────────── */

static void grp3(Ctx *x, int sz)
{
    uint32_t v = rm_read(x, sz), m = mask_of(sz);
    switch (x->reg) {
    case 0: case 1:
        alu(x, OP_AND, sz, v, fetchn(x, sz));
        break;
    case 2:
        rm_write(x, sz, ~v & m);
        break;
    case 3: {
        uint32_t res = (0u - v) & m;
        uint32_t f = szp(res, sz) | ((v & m) ? X86_CF : 0) | ((v ^ res) & X86_AF)
                     | ((v & m) == msb_of(sz) ? X86_OF : 0);
        setf(x, f);
        rm_write(x, sz, res);
        break;
    }
    case 4: case 5: {   /* MUL, IMUL */
        int sgn = x->reg == 5;
        uint32_t hi_nonzero;
        if (sz == 1) {
            uint32_t a = R(X86_EAX) & 0xFF;
            uint32_t r = sgn ? (uint32_t)((int32_t)(int8_t)a * (int32_t)(int8_t)v) : a * v;
            R(X86_EAX) = (R(X86_EAX) & ~0xFFFFu) | (r & 0xFFFF);
            hi_nonzero = sgn ? (sext(r & 0xFF, 1) & 0xFFFF) != (r & 0xFFFF) : (r & 0xFF00) != 0;
        } else if (sz == 2) {
            uint32_t a = R(X86_EAX) & 0xFFFF;
            uint32_t r = sgn ? (uint32_t)((int32_t)(int16_t)a * (int32_t)(int16_t)v) : a * v;
            setreg(x, X86_EAX, 2, r);
            setreg(x, X86_EDX, 2, r >> 16);
            hi_nonzero = sgn ? sext(r & 0xFFFF, 2) != r : (r >> 16) != 0;
        } else {
            uint64_t r = sgn ? (uint64_t)((int64_t)(int32_t)R(X86_EAX) * (int64_t)(int32_t)v)
                             : (uint64_t)R(X86_EAX) * v;
            R(X86_EAX) = (uint32_t)r;
            R(X86_EDX) = (uint32_t)(r >> 32);
            hi_nonzero = sgn ? (int64_t)r != (int64_t)(int32_t)(uint32_t)r : (r >> 32) != 0;
        }
        {
            uint32_t low = sz == 1 ? R(X86_EAX) & 0xFF : sz == 2 ? R(X86_EAX) & 0xFFFF : R(X86_EAX);
            setf(x, szp(low, sz) | (hi_nonzero ? (X86_CF | X86_OF) : 0));
        }
        break;
    }
    default: {          /* DIV, IDIV */
        int sgn = x->reg == 7;
        if ((v & m) == 0)
            bail(x, X86_STOP_DIVIDE, 0);
        if (sz == 1) {
            uint32_t a = R(X86_EAX) & 0xFFFF, q, r;
            if (sgn) {
                int32_t qa = (int32_t)(int16_t)a / (int32_t)(int8_t)v;
                int32_t ra = (int32_t)(int16_t)a % (int32_t)(int8_t)v;
                if (qa > 127 || qa < -128) bail(x, X86_STOP_DIVIDE, 0);
                q = (uint32_t)qa; r = (uint32_t)ra;
            } else {
                q = a / v; r = a % v;
                if (q > 0xFF) bail(x, X86_STOP_DIVIDE, 0);
            }
            R(X86_EAX) = (R(X86_EAX) & ~0xFFFFu) | (q & 0xFF) | ((r & 0xFF) << 8);
        } else if (sz == 2) {
            uint32_t a = (R(X86_EDX) & 0xFFFF) << 16 | (R(X86_EAX) & 0xFFFF), q, r;
            if (sgn) {
                int32_t qa, ra;
                if ((int32_t)a == INT32_MIN && (int16_t)v == -1) bail(x, X86_STOP_DIVIDE, 0);
                qa = (int32_t)a / (int32_t)(int16_t)v;
                ra = (int32_t)a % (int32_t)(int16_t)v;
                if (qa > 32767 || qa < -32768) bail(x, X86_STOP_DIVIDE, 0);
                q = (uint32_t)qa; r = (uint32_t)ra;
            } else {
                q = a / v; r = a % v;
                if (q > 0xFFFF) bail(x, X86_STOP_DIVIDE, 0);
            }
            setreg(x, X86_EAX, 2, q);
            setreg(x, X86_EDX, 2, r);
        } else {
            uint64_t a = (uint64_t)R(X86_EDX) << 32 | R(X86_EAX);
            if (sgn) {
                int64_t qa, ra;
                if ((int64_t)a == INT64_MIN && (int32_t)v == -1) bail(x, X86_STOP_DIVIDE, 0);
                qa = (int64_t)a / (int32_t)v;
                ra = (int64_t)a % (int32_t)v;
                if (qa > INT32_MAX || qa < INT32_MIN) bail(x, X86_STOP_DIVIDE, 0);
                R(X86_EAX) = (uint32_t)qa;
                R(X86_EDX) = (uint32_t)ra;
            } else {
                uint64_t q = a / v;
                if (q > 0xFFFFFFFFu) bail(x, X86_STOP_DIVIDE, 0);
                R(X86_EAX) = (uint32_t)q;
                R(X86_EDX) = (uint32_t)(a % v);
            }
        }
        break;
    }
    }
}

/* ── String instructions ───────────────────────────────────── */

static void string_op(Ctx *x, int op, int sz)
{
    int step = (F & X86_DF) ? -sz : sz;
    uint32_t src_seg = x->seg;      /* only the source (esi) honours an override */
    for (;;) {
        if (x->rep && R(X86_ECX) == 0)
            break;
        switch (op) {
        case 0xA4: wrn(x, R(X86_EDI), sz, rdn(x, R(X86_ESI) + src_seg, sz));
                   R(X86_ESI) += step; R(X86_EDI) += step; break;           /* MOVS */
        case 0xAA: wrn(x, R(X86_EDI), sz, getreg(x, X86_EAX, sz));
                   R(X86_EDI) += step; break;                               /* STOS */
        case 0xAC: setreg(x, X86_EAX, sz, rdn(x, R(X86_ESI) + src_seg, sz));
                   R(X86_ESI) += step; break;                               /* LODS */
        case 0xA6: alu(x, OP_CMP, sz, rdn(x, R(X86_ESI) + src_seg, sz), rdn(x, R(X86_EDI), sz));
                   R(X86_ESI) += step; R(X86_EDI) += step; break;           /* CMPS */
        default:   alu(x, OP_CMP, sz, getreg(x, X86_EAX, sz), rdn(x, R(X86_EDI), sz));
                   R(X86_EDI) += step; break;                               /* SCAS */
        }
        if (!x->rep)
            break;
        R(X86_ECX)--;
        if (op == 0xA6 || op == 0xAE) {
            int zf = !!(F & X86_ZF);
            if ((x->rep == 0xF3 && !zf) || (x->rep == 0xF2 && zf))
                break;
        }
    }
}

/* ── The 0F map ────────────────────────────────────────────── */

static void op_0f(Ctx *x)
{
    uint32_t op = fetch8(x), v, s;
    int sz = x->opsize;
    if (op >= 0x80 && op <= 0x8F) {             /* Jcc rel32 */
        uint32_t d = x->opsize == 2 ? sext(fetch16(x), 2) : fetch32(x);
        if (cond(x, (int)op & 15))
            x->c->eip += d;
        return;
    }
    if (op >= 0x90 && op <= 0x9F) {             /* SETcc */
        modrm(x);
        rm_write(x, 1, (uint32_t)cond(x, (int)op & 15));
        return;
    }
    if (op >= 0x40 && op <= 0x4F) {             /* CMOVcc */
        modrm(x);
        v = rm_read(x, sz);                     /* the load happens either way */
        if (cond(x, (int)op & 15))
            setreg(x, x->reg, sz, v);
        else if (sz == 4)
            setreg(x, x->reg, 4, getreg(x, x->reg, 4));
        return;
    }
    if (op >= 0xC8 && op <= 0xCF) {             /* BSWAP */
        uint32_t r = R(op - 0xC8);
        R(op - 0xC8) = (r >> 24) | ((r >> 8) & 0xFF00) | ((r << 8) & 0xFF0000) | (r << 24);
        return;
    }
    if ((op >= 0x10 && op <= 0x17) || (op >= 0x28 && op <= 0x2F) || (op >= 0x50 && op <= 0x7F)
            || op == 0xC2 || (op >= 0xC4 && op <= 0xC6) || (op >= 0xD0 && op <= 0xFE)) {
        x86i_sse(x, op, x->rep ? x->rep : x->opsize == 2 ? 0x66 : 0);
        return;
    }
    switch (op) {
    case 0xAE:                                  /* FXSAVE/FXRSTOR/LDMXCSR/STMXCSR/fences */
        modrm(x);
        if (x->mod == 3) {
            if (x->reg < 5) bail(x, X86_STOP_UD, 0x0FAE);
            return;
        }
        switch (x->reg) {
        case 0: x86i_fxsave(x, 0); return;
        case 1: x86i_fxsave(x, 1); return;
        case 2: x->c->mxcsr = rd32(x, x->ea) & 0xFFBF; return;
        case 3: wr32(x, x->ea, x->c->mxcsr); return;
        case 7: return;                         /* clflush-like hint */
        default: bail(x, X86_STOP_UD, 0x0FAE);
        }
        return;
    case 0xC7: {                                /* CMPXCHG8B */
        uint64_t m, cmp;
        modrm(x);
        if (x->reg != 1 || x->mod == 3) bail(x, X86_STOP_UD, 0x0FC7);
        cmp = (uint64_t)R(X86_EDX) << 32 | R(X86_EAX);
        if (x->lock && !(x->ea & 7)) {
            uint8_t *p = guest_ptr(x->c->g, x->ea, 8);
            if (p) {    /* one 64-bit compare-and-swap in guest byte order */
                uint8_t eb[8], db[8];
                uint64_t e, d;
                st_le32(eb, (uint32_t)cmp); st_le32(eb + 4, (uint32_t)(cmp >> 32));
                st_le32(db, R(X86_EBX)); st_le32(db + 4, R(X86_ECX));
                memcpy(&e, eb, 8); memcpy(&d, db, 8);
                if (__atomic_compare_exchange_n((uint64_t *)p, &e, d, 0,
                                                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
                    F |= X86_ZF;
                } else {
                    memcpy(eb, &e, 8);
                    R(X86_EAX) = le32(eb);
                    R(X86_EDX) = le32(eb + 4);
                    F &= ~X86_ZF;
                }
                return;
            }
        }
        m = (uint64_t)rd32(x, x->ea) | (uint64_t)rd32(x, x->ea + 4) << 32;
        if (m == cmp) {
            wr32(x, x->ea, R(X86_EBX));
            wr32(x, x->ea + 4, R(X86_ECX));
            F |= X86_ZF;
        } else {
            wr32(x, x->ea, (uint32_t)m);        /* always written back */
            wr32(x, x->ea + 4, (uint32_t)(m >> 32));
            R(X86_EAX) = (uint32_t)m;
            R(X86_EDX) = (uint32_t)(m >> 32);
            F &= ~X86_ZF;
        }
        return;
    }
    case 0x08: case 0x09:                       /* INVD / WBINVD */
        return;
    case 0x0B:
        bail(x, X86_STOP_UD, 0);
        break;
    case 0x18: case 0x1F:                       /* prefetch / nop r/m */
        modrm(x);
        return;
    case 0x30:                                  /* WRMSR: ring 0 on the console */
        return;
    case 0x32:                                  /* RDMSR */
        R(X86_EAX) = 0;
        R(X86_EDX) = 0;
        return;
    case 0x01:                                  /* group 7: only INVLPG */
        modrm(x);
        if (x->reg != 7 || x->mod == 3) bail(x, X86_STOP_UNSUPPORTED, 0x0F01);
        return;
    case 0x31: {                                /* RDTSC */
        uint64_t t = x->c->rdtsc ? x->c->rdtsc(x->c->user) : x->c->icount;
        R(X86_EAX) = (uint32_t)t;
        R(X86_EDX) = (uint32_t)(t >> 32);
        return;
    }
    case 0xA2: {                                /* CPUID: the Xbox's Pentium III (Coppermine-class) */
        uint32_t leaf = R(X86_EAX);
        if (leaf == 0) {
            R(X86_EAX) = 2;
            R(X86_EBX) = 0x756E6547; R(X86_EDX) = 0x49656E69; R(X86_ECX) = 0x6C65746E;   /* GenuineIntel */
        } else if (leaf == 1) {
            R(X86_EAX) = 0x0683;                /* family 6, model 8, stepping 3 */
            R(X86_EBX) = 0;
            R(X86_ECX) = 0;
            R(X86_EDX) = 0x0383F9FF;            /* fpu..cmov, mmx, fxsr, sse */
        } else {
            R(X86_EAX) = R(X86_EBX) = R(X86_ECX) = R(X86_EDX) = 0;
        }
        return;
    }
    case 0xA3: case 0xAB: case 0xB3: case 0xBB: /* BT/BTS/BTR/BTC r/m, reg */
    case 0xBA: {                                /* group 8: imm8 */
        int kind;
        uint32_t bit, addr_adj = 0;
        modrm(x);
        if (op == 0xBA) {
            if (x->reg < 4) bail(x, X86_STOP_UD, 0);
            kind = x->reg - 4;
            bit = fetch8(x) & (sz * 8 - 1);
        } else {
            kind = op == 0xA3 ? 0 : op == 0xAB ? 1 : op == 0xB3 ? 2 : 3;
            bit = getreg(x, x->reg, sz);
            if (x->mod == 3) {
                bit &= (uint32_t)(sz * 8 - 1);
            } else {
                /* a register bit offset reaches outside the operand */
                int32_t off = sz == 2 ? (int16_t)bit : (int32_t)bit;
                addr_adj = (uint32_t)((off >> (sz == 2 ? 4 : 5)) * sz);
                bit = (uint32_t)off & (uint32_t)(sz * 8 - 1);
            }
        }
        x->ea += addr_adj;
        v = rm_read(x, sz);
        F = (F & ~X86_CF) | ((v >> bit) & 1);
        if (kind == 1) rm_write(x, sz, v | (1u << bit));
        else if (kind == 2) rm_write(x, sz, v & ~(1u << bit));
        else if (kind == 3) rm_write(x, sz, v ^ (1u << bit));
        return;
    }
    case 0xA4: case 0xA5: case 0xAC: case 0xAD: {   /* SHLD / SHRD */
        uint32_t cnt;
        modrm(x);
        cnt = (op & 1) ? R(X86_ECX) & 0xFF : 0;
        if (!(op & 1)) cnt = fetch8(x);
        v = rm_read(x, sz);
        rm_write(x, sz, shxd(x, op < 0xA8, sz, v, getreg(x, x->reg, sz), cnt));
        return;
    }
    case 0xAF: {                                /* IMUL r, r/m */
        modrm(x);
        v = rm_read(x, sz);
        s = getreg(x, x->reg, sz);
        {
            int64_t full = (int64_t)(int32_t)sext(s, sz) * (int64_t)(int32_t)sext(v, sz);
            uint32_t res = (uint32_t)full & mask_of(sz);
            int ovf = full != (int64_t)(int32_t)sext(res, sz);
            setreg(x, x->reg, sz, res);
            setf(x, szp(res, sz) | (ovf ? (X86_CF | X86_OF) : 0));
        }
        return;
    }
    case 0xB0: case 0xB1: {                     /* CMPXCHG */
        int osz = op == 0xB0 ? 1 : sz;
        modrm(x);
        v = rm_read(x, osz);
        alu(x, OP_CMP, osz, getreg(x, X86_EAX, osz), v);
        if (F & X86_ZF)
            rm_write(x, osz, getreg(x, x->reg, osz));
        else {
            rm_write(x, osz, v);    /* the processor always writes back */
            setreg(x, X86_EAX, osz, v);
        }
        return;
    }
    case 0xC0: case 0xC1: {                     /* XADD */
        int osz = op == 0xC0 ? 1 : sz;
        uint32_t sum;
        modrm(x);
        v = rm_read(x, osz);
        sum = alu(x, OP_ADD, osz, v, getreg(x, x->reg, osz));
        setreg(x, x->reg, osz, v);
        rm_write(x, osz, sum);
        return;
    }
    case 0xB6: case 0xB7: case 0xBE: case 0xBF: {   /* MOVZX / MOVSX */
        int ssz = (op & 1) ? 2 : 1;
        modrm(x);
        v = rm_read(x, ssz);
        setreg(x, x->reg, sz, (op & 8) ? sext(v, ssz) : v);
        return;
    }
    case 0xBC: case 0xBD: {                     /* BSF / BSR */
        modrm(x);
        v = rm_read(x, sz);
        if (!v) {
            F |= X86_ZF;            /* destination unchanged (P6 behaviour) */
        } else {
            uint32_t i;
            if (op == 0xBC) for (i = 0; !((v >> i) & 1); i++) ;
            else for (i = (uint32_t)sz * 8 - 1; !((v >> i) & 1); i--) ;
            setreg(x, x->reg, sz, i);
            F &= ~X86_ZF;
        }
        return;
    }
    default:
        bail(x, X86_STOP_UNSUPPORTED, 0x0F00 | op);
    }
}

static uint32_t io_in(Ctx *x, uint32_t port, int size)
{
    return x->c->io_in ? x->c->io_in(x->c->user, port, size) : 0;
}

/* ── One instruction ───────────────────────────────────────── */

static void step(Ctx *x)
{
    X86 *c = x->c;
    uint32_t op, v, s;
    int sz;

    x->start = c->eip;
    x->opsize = 4;
    x->rep = 0;
    x->seg = 0;
    x->lock = 0;
    x->lk_valid = 0;

    for (;;) {
        op = fetch8(x);
        if (op == 0x66) x->opsize = 2;
        else if (op == 0xF2 || op == 0xF3) x->rep = (int)op;
        else if (op == 0x64) x->seg = c->fs_base;
        else if (op == 0x65) x->seg = c->gs_base;
        else if (op == 0xF0) x->lock = 1;
        else if (op == 0x2E || op == 0x36 || op == 0x3E || op == 0x26) { /* flat */ }
        else if (op == 0x67) bail(x, X86_STOP_UNSUPPORTED, 0x67);   /* 16-bit addressing */
        else break;
    }
    sz = x->opsize;

    /* ALU block 00-3F: op = (b >> 3), form = (b & 7) */
    if (op < 0x40 && (op & 7) < 6) {
        int aop = (int)(op >> 3), form = (int)(op & 7);
        int osz = (form & 1) ? sz : 1;
        uint32_t res;
        if (form < 4) {
            modrm(x);
            if (form < 2) {     /* r/m, reg */
                v = rm_read(x, osz);
                res = alu(x, aop, osz, v, getreg(x, x->reg, osz));
                if (aop != OP_CMP) rm_write(x, osz, res);
            } else {            /* reg, r/m */
                v = rm_read(x, osz);
                res = alu(x, aop, osz, getreg(x, x->reg, osz), v);
                if (aop != OP_CMP) setreg(x, x->reg, osz, res);
            }
        } else {                /* AL/eAX, imm */
            s = fetchn(x, osz);
            res = alu(x, aop, osz, getreg(x, X86_EAX, osz), s);
            if (aop != OP_CMP) setreg(x, X86_EAX, osz, res);
        }
        return;
    }

    switch (op) {
    case 0x27: case 0x2F: {                     /* DAA / DAS (Intel SDM) */
        uint32_t al = R(X86_EAX) & 0xFF, old_al = al, cf = F & X86_CF, f = 0;
        if ((al & 0xF) > 9 || (F & X86_AF)) {
            if (op == 0x27) { f |= (cf || old_al > 0xF9) ? X86_CF : 0; al = (al + 6) & 0xFF; }
            else { f |= (cf || old_al < 6) ? X86_CF : 0; al = (al - 6) & 0xFF; }
            f |= X86_AF;
        }
        if (old_al > 0x99 || cf) {
            al = (op == 0x27 ? al + 0x60 : al - 0x60) & 0xFF;
            f |= X86_CF;
        } else if (op == 0x27) {
            f &= ~X86_CF;
        }
        setreg(x, X86_EAX, 1, al);
        setf(x, f | szp(al, 1));
        return;
    }
    case 0x37: case 0x3F: {                     /* AAA / AAS */
        uint32_t ax = R(X86_EAX) & 0xFFFF, f = 0;
        if ((ax & 0xF) > 9 || (F & X86_AF)) {
            if (op == 0x37) ax += 0x106;
            else ax = ((ax - 6) & 0xFF) | ((((ax >> 8) - 1) & 0xFF) << 8);
            f = X86_AF | X86_CF;
        }
        ax &= 0xFF0F;
        setreg(x, X86_EAX, 2, ax);
        setf(x, f | szp(ax & 0xFF, 1));
        return;
    }
    case 0xD4: {                                /* AAM imm8 */
        uint32_t base = fetch8(x), al = R(X86_EAX) & 0xFF;
        if (!base) bail(x, X86_STOP_DIVIDE, 0);
        setreg(x, X86_EAX, 2, ((al / base) << 8) | (al % base));
        setf(x, szp(al % base, 1));
        return;
    }
    case 0xD5: {                                /* AAD imm8 */
        uint32_t base = fetch8(x), ax = R(X86_EAX);
        uint32_t al = ((ax & 0xFF) + ((ax >> 8) & 0xFF) * base) & 0xFF;
        setreg(x, X86_EAX, 2, al);
        setf(x, szp(al, 1));
        return;
    }
    case 0xD6:                                  /* SALC (undocumented) */
        setreg(x, X86_EAX, 1, (F & X86_CF) ? 0xFF : 0);
        return;
    case 0xD7:                                  /* XLAT */
        setreg(x, X86_EAX, 1, rd8(x, R(X86_EBX) + (R(X86_EAX) & 0xFF) + x->seg));
        return;
    case 0x40: case 0x41: case 0x42: case 0x43: case 0x44: case 0x45: case 0x46: case 0x47:
        setreg(x, (int)op & 7, sz, incdec(x, sz, getreg(x, (int)op & 7, sz), 0)); return;
    case 0x48: case 0x49: case 0x4A: case 0x4B: case 0x4C: case 0x4D: case 0x4E: case 0x4F:
        setreg(x, (int)op & 7, sz, incdec(x, sz, getreg(x, (int)op & 7, sz), 1)); return;
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57:
        pushn(x, sz, getreg(x, (int)op & 7, sz)); return;     /* push esp pushes the old value */
    case 0x58: case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F:
        v = popn(x, sz); setreg(x, (int)op & 7, sz, v); return;
    case 0x60: {    /* PUSHAD */
        uint32_t sp = R(X86_ESP);
        int i;
        for (i = 0; i < 8; i++) push32(x, i == X86_ESP ? sp : R(i));
        return;
    }
    case 0x61: {    /* POPAD */
        int i;
        for (i = 7; i >= 0; i--) { v = pop32(x); if (i != X86_ESP) R(i) = v; }
        return;
    }
    case 0x68: pushn(x, sz, fetchn(x, sz)); return;
    case 0x6A: pushn(x, sz, fetch_s8(x)); return;
    case 0x69: case 0x6B: {    /* IMUL r, r/m, imm */
        modrm(x);
        v = rm_read(x, sz);
        s = op == 0x6B ? fetch_s8(x) : fetchn(x, sz);
        {
            int64_t full = (int64_t)(int32_t)sext(v, sz) * (int64_t)(int32_t)sext(s, sz);
            uint32_t res = (uint32_t)full & mask_of(sz);
            int ovf = full != (int64_t)(int32_t)sext(res, sz);
            setreg(x, x->reg, sz, res);
            setf(x, szp(res, sz) | (ovf ? (X86_CF | X86_OF) : 0));
        }
        return;
    }
    case 0x70: case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: case 0x76: case 0x77:
    case 0x78: case 0x79: case 0x7A: case 0x7B: case 0x7C: case 0x7D: case 0x7E: case 0x7F:
        s = fetch_s8(x);
        if (cond(x, (int)op & 15)) c->eip += s;
        return;
    case 0x80: case 0x81: case 0x82: case 0x83: {
        int osz = (op & 1) ? sz : 1;
        uint32_t res;
        modrm(x);
        v = rm_read(x, osz);
        s = op == 0x83 ? fetch_s8(x) : fetchn(x, osz);
        res = alu(x, x->reg, osz, v, s);
        if (x->reg != OP_CMP) rm_write(x, osz, res);
        return;
    }
    case 0x84: case 0x85: {
        int osz = (op & 1) ? sz : 1;
        modrm(x);
        alu(x, OP_AND, osz, rm_read(x, osz), getreg(x, x->reg, osz));
        return;
    }
    case 0x86: case 0x87: {                     /* XCHG: locked with memory */
        int osz = (op & 1) ? sz : 1;
        modrm(x);
        x->lock = 1;
        v = rm_read(x, osz);
        rm_write(x, osz, getreg(x, x->reg, osz));
        setreg(x, x->reg, osz, v);
        return;
    }
    case 0x88: case 0x89: {
        int osz = (op & 1) ? sz : 1;
        modrm(x);
        rm_write(x, osz, getreg(x, x->reg, osz));
        return;
    }
    case 0x8A: case 0x8B: {
        int osz = (op & 1) ? sz : 1;
        modrm(x);
        setreg(x, x->reg, osz, rm_read(x, osz));
        return;
    }
    case 0x8C:      /* MOV r/m, sreg: flat selectors */
        modrm(x);
        rm_write(x, x->mod == 3 ? sz : 2, x->reg == 4 ? 0x3B : 0x23);
        return;
    case 0x8E:      /* MOV sreg, r/m: ignored (flat) */
        modrm(x);
        (void)rm_read(x, 2);
        return;
    case 0x8D:
        modrm(x);
        if (x->mod == 3) bail(x, X86_STOP_UD, 0);
        setreg(x, x->reg, sz, x->ea - x->seg);
        return;
    case 0x8F:
        modrm(x);
        v = popn(x, sz);
        if (x->mod != 3 && x->rm == 4) {
            /* pop [esp+...]: the address uses esp after the pop; modrm ran before */
            x->ea += (uint32_t)sz;
        }
        rm_write(x, sz, v);
        return;
    case 0x90:
        return;
    case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97:
        v = getreg(x, X86_EAX, sz);
        setreg(x, X86_EAX, sz, getreg(x, (int)op & 7, sz));
        setreg(x, (int)op & 7, sz, v);
        return;
    case 0x98:
        if (sz == 2) setreg(x, X86_EAX, 2, sext(R(X86_EAX) & 0xFF, 1));
        else R(X86_EAX) = sext(R(X86_EAX) & 0xFFFF, 2);
        return;
    case 0x99:
        if (sz == 2) setreg(x, X86_EDX, 2, (R(X86_EAX) & 0x8000) ? 0xFFFF : 0);
        else R(X86_EDX) = (R(X86_EAX) & 0x80000000u) ? 0xFFFFFFFFu : 0;
        return;
    case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
        x86i_x87(x, op);
        return;
    case 0x9B:      /* FWAIT */
        return;
    case 0x9C:
        pushn(x, sz, (F & 0x00FCFFFF) | 2);
        return;
    case 0x9D: {
        uint32_t keep = 0x00000002 | X86_IF;
        v = popn(x, sz);
        F = (F & ~(0x00244FD5u) & ~keep) | (v & 0x00244FD5u) | 2 | (F & X86_IF);
        if (sz == 2) F = (F & 0xFFFF0000u) | (F & 0xFFFF);
        return;
    }
    case 0x9E:
        F = (F & ~0xD5u) | ((R(X86_EAX) >> 8) & 0xD5) | 2;
        return;
    case 0x9F:
        R(X86_EAX) = (R(X86_EAX) & ~0xFF00u) | (((F & 0xD5) | 2) << 8);
        return;
    case 0xA0: case 0xA1: {
        int osz = (op & 1) ? sz : 1;
        setreg(x, X86_EAX, osz, rdn(x, fetch32(x) + x->seg, osz));
        return;
    }
    case 0xA2: case 0xA3: {
        int osz = (op & 1) ? sz : 1;
        wrn(x, fetch32(x) + x->seg, osz, getreg(x, X86_EAX, osz));
        return;
    }
    case 0xA4: case 0xA5: case 0xA6: case 0xA7: case 0xAA: case 0xAB:
    case 0xAC: case 0xAD: case 0xAE: case 0xAF:
        string_op(x, (int)(op & ~1u), (op & 1) ? sz : 1);
        return;
    case 0xA8: case 0xA9: {
        int osz = (op & 1) ? sz : 1;
        alu(x, OP_AND, osz, getreg(x, X86_EAX, osz), fetchn(x, osz));
        return;
    }
    case 0xB0: case 0xB1: case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6: case 0xB7:
        setreg(x, (int)op & 7, 1, fetch8(x));
        return;
    case 0xB8: case 0xB9: case 0xBA: case 0xBB: case 0xBC: case 0xBD: case 0xBE: case 0xBF:
        setreg(x, (int)op & 7, sz, fetchn(x, sz));
        return;
    case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
        int osz = (op & 1) ? sz : 1;
        uint32_t cnt;
        modrm(x);
        v = rm_read(x, osz);
        if (op <= 0xC1) cnt = fetch8(x);
        else if (op <= 0xD1) cnt = 1;
        else cnt = R(X86_ECX) & 0xFF;
        rm_write(x, osz, shift(x, x->reg, osz, v, cnt & 31));
        return;
    }
    case 0xC2:
        s = fetch16(x);
        c->eip = pop32(x);
        R(X86_ESP) += s;
        return;
    case 0xC3:
        c->eip = pop32(x);
        return;
    case 0xC6: case 0xC7: {
        int osz = (op & 1) ? sz : 1;
        modrm(x);
        rm_write(x, osz, fetchn(x, osz));
        return;
    }
    case 0xC8: {    /* ENTER imm16, imm8 */
        uint32_t alloc = fetch16(x), level = fetch8(x) & 31, fp;
        push32(x, R(X86_EBP));
        fp = R(X86_ESP);
        if (level) {
            uint32_t i;
            for (i = 1; i < level; i++) { R(X86_EBP) -= 4; push32(x, rd32(x, R(X86_EBP))); }
            push32(x, fp);
        }
        R(X86_EBP) = fp;
        R(X86_ESP) -= alloc;
        return;
    }
    case 0xC9:
        R(X86_ESP) = R(X86_EBP);
        R(X86_EBP) = pop32(x);
        return;
    case 0xCC:
        c->eip = x->start;
        bail(x, X86_STOP_INT3, 3);
        return;
    case 0xCD:
        v = fetch8(x);
        c->eip = x->start;
        bail(x, X86_STOP_INT, v);
        return;
    case 0xE0: case 0xE1: case 0xE2: {
        int take;
        s = fetch_s8(x);
        R(X86_ECX)--;
        take = R(X86_ECX) != 0;
        if (op == 0xE0) take = take && !(F & X86_ZF);
        if (op == 0xE1) take = take && (F & X86_ZF);
        if (take) c->eip += s;
        return;
    }
    case 0xE3:
        s = fetch_s8(x);
        if (R(X86_ECX) == 0) c->eip += s;
        return;
    case 0xE4: v = fetch8(x); setreg(x, X86_EAX, 1, io_in(x, v, 1)); return;
    case 0xE5: v = fetch8(x); setreg(x, X86_EAX, sz, io_in(x, v, sz)); return;
    case 0xE6: case 0xE7: (void)fetch8(x); return;
    case 0xEC: setreg(x, X86_EAX, 1, io_in(x, R(X86_EDX) & 0xFFFF, 1)); return;
    case 0xED: setreg(x, X86_EAX, sz, io_in(x, R(X86_EDX) & 0xFFFF, sz)); return;
    case 0xEE: case 0xEF: return;
    case 0xE8:
        s = fetch32(x);
        push32(x, c->eip);
        c->eip += s;
        return;
    case 0xE9:
        s = fetch32(x);
        c->eip += s;
        return;
    case 0xEB:
        s = fetch_s8(x);
        c->eip += s;
        return;
    case 0xF4:
        c->eip = x->start;
        bail(x, X86_STOP_HLT, 0);
        return;
    case 0xF5: F ^= X86_CF; return;
    case 0xF6: modrm(x); grp3(x, 1); return;
    case 0xF7: modrm(x); grp3(x, sz); return;
    case 0xF8: F &= ~X86_CF; return;
    case 0xF9: F |= X86_CF; return;
    case 0xFA: F &= ~X86_IF; return;
    case 0xFB: F |= X86_IF; return;
    case 0xFC: F &= ~X86_DF; return;
    case 0xFD: F |= X86_DF; return;
    case 0xFE:
        modrm(x);
        if (x->reg > 1) bail(x, X86_STOP_UD, 0);
        rm_write(x, 1, incdec(x, 1, rm_read(x, 1), x->reg));
        return;
    case 0xFF:
        modrm(x);
        switch (x->reg) {
        case 0: case 1: rm_write(x, sz, incdec(x, sz, rm_read(x, sz), x->reg)); return;
        case 2: v = rm_read(x, 4); push32(x, c->eip); c->eip = v; return;
        case 4: c->eip = rm_read(x, 4); return;
        case 6: v = rm_read(x, sz); pushn(x, sz, v); return;
        default: bail(x, X86_STOP_UNSUPPORTED, 0xFF00 | (uint32_t)x->reg);
        }
        return;
    case 0x0F:
        op_0f(x);
        return;
    default:
        bail(x, X86_STOP_UNSUPPORTED, op);
    }
}

#include <fenv.h>

void x86i_host_round(Ctx *x, int rc)
{
    static const int mode[4] = { FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO };
    if (rc != x->host_rc) {
        fesetround(mode[rc & 3]);
        x->host_rc = rc;
    }
}

/* ── Public ────────────────────────────────────────────────── */

void x86_init(X86 *c, const Guest *g)
{
    memset(c, 0, sizeof *c);
    c->g = g;
    c->eflags = 0x202;
    c->kernel_base = 0xFE000000u;
    c->kernel_size = 0x00001000u;
    x86i_fpu_init(c);
}

X86Stop x86_run(X86 *c, uint64_t max_insns)
{
    Ctx x;
    uint64_t end = c->icount + max_insns;

    memset(&x, 0, sizeof x);
    x.c = c;
    c->stop = X86_STOP_NONE;
    /* setjmp once per bail, not per instruction; the registers saved per
     * instruction live in x (memory), so they survive the longjmp. */
    if (setjmp(x.bail)) {
        c->stop_eip = x.start;
        if (c->stop == X86_STOP_FAULT || c->stop == X86_STOP_UNSUPPORTED
                || c->stop == X86_STOP_UD || c->stop == X86_STOP_DIVIDE
                || c->stop == X86_STOP_RETRY) {
            memcpy(c->r, x.save_r, sizeof x.save_r);
            c->eflags = x.save_f;
            c->eip = x.start;
        }
        if (c->stop != X86_STOP_RETRY) {
            x86i_host_round(&x, 0);
            return c->stop;
        }
        c->stop = X86_STOP_NONE;    /* lost a locked race: run it again */
    }
    while (c->icount < end) {
        if (c->eip - c->kernel_base < c->kernel_size) {
            x86i_host_round(&x, 0);
            c->stop = X86_STOP_KERNEL;
            c->stop_eip = c->eip;
            return c->stop;
        }
        memcpy(x.save_r, c->r, sizeof x.save_r);
        x.save_f = c->eflags;
        step(&x);
        c->icount++;
        if (c->stop != X86_STOP_NONE)
            break;
    }
    x86i_host_round(&x, 0);
    if (c->stop == X86_STOP_NONE)
        c->stop = X86_STOP_BUDGET;
    c->stop_eip = c->eip;
    return c->stop;
}

const char *x86_stop_name(X86Stop s)
{
    static const char *const names[] = { "none", "budget", "kernel", "fault", "unsupported",
                                         "ud", "divide", "int3", "int", "hlt" };
    return (unsigned)s < sizeof names / sizeof names[0] ? names[s] : "?";
}
